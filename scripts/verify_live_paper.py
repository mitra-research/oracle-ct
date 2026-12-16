#!/usr/bin/env python3
"""
Cryptographic Live Paper Verification for ORACLE-CT on Stanford MERLIN (n = 5,082 Official Test Split).

Verifies the locked test split SHA-256 hash and evaluates any published ORACLE-CT safetensors checkpoint
against the official MERLIN test cohort via `oracle_ct.inference` (single-GPU or multi-GPU torchrun).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oracle_ct.hub import DEFAULT_HF_REPO, load_oracle_ct_safetensors

OFFICIAL_TEST_SPLIT_SHA256 = "65c040c828c0008f6902496e30da63a9588a62cc2cd6eef6d0a89fce495c84b2"

VARIANT_TO_EXPERIMENT = {
    "dinov3-masked-attn": ("dinov3_masked_unary_attn", []),
    "dinov3-masked-attn-scalar": ("dinov3_masked_unary_attn_scalar", []),
    "dinov3-unary-attn": ("dinov3_unary_attn_pool", []),
    "dinov3-gap": ("dinov3_baseline_gap", []),
    "pillar-masked-attn": ("pillar_masked_attn", []),
    "pillar-masked-attn-scalar": ("pillar_masked_attn_scalar", []),
    "pillar-unary-attn": ("pillar_unary_attn", []),
    "pillar-gap": ("pillar_gap", []),
    "merlin-masked-attn": ("merlin_masked_unary_attn", []),
    "merlin-unary-attn": ("merlin_unary_attn_pool", []),
    "merlin-gap": ("merlin_baseline_gap", []),
    "resnet3d-masked-attn": ("resnet3d_masked_unary_attn", ["model.backbone=resnet152"]),
    "resnet3d-gap": ("resnet3d_baseline_gap", ["model.backbone=resnet152"]),
}

VERIFIED_TEST_MACRO_AUROC = {
    "pillar-masked-attn-scalar": 0.857870,
    "pillar-masked-attn": 0.857786,
    "dinov3-masked-attn": 0.857575,
    "merlin-masked-attn": 0.854078,
    "resnet3d-masked-attn": 0.848180,
    "dinov3-gap": 0.837984,
    "resnet3d-gap": 0.828779,
    "merlin-gap": 0.822865,
    "pillar-gap": 0.800280,
}


def _score_predictions(pred_csv: Path, labels_csv: Path, test_ids: list[str]) -> dict:
    preds = pd.read_csv(pred_csv)
    pid_col = "case_id" if "case_id" in preds.columns else preds.columns[0]
    preds = preds.set_index(pid_col)

    labels = pd.read_csv(labels_csv)
    lid_col = "case_id" if "case_id" in labels.columns else "study id"
    labels = labels.set_index(lid_col)

    common = [cid for cid in test_ids if cid in preds.index and cid in labels.index]
    per_dis = {}
    for col in preds.columns:
        if col not in labels.columns:
            continue
        y = labels.loc[common, col].to_numpy()
        p = preds.loc[common, col].to_numpy()
        valid = np.isin(y, [0, 1]) & np.isfinite(p)
        if valid.sum() > 0 and len(np.unique(y[valid])) == 2:
            per_dis[col] = float(roc_auc_score(y[valid], p[valid]))
    return {
        "n_test_cases": len(common),
        "n_diseases": len(per_dis),
        "macro_auroc": round(float(np.mean(list(per_dis.values()))), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify ORACLE-CT Live Paper MERLIN n=5,082 test benchmark")
    ap.add_argument("--variant", type=str, default="dinov3-masked-attn", choices=list(VARIANT_TO_EXPERIMENT))
    ap.add_argument("--pack-root", type=Path, required=True, help="Directory of prepacked MERLIN .pt test packs")
    ap.add_argument("--labels-csv", type=Path, required=True, help="MERLIN zero_shot_findings_disease_cls.csv")
    ap.add_argument("--features-parquet", type=Path, default=None, help="Required only for *-scalar variants")
    ap.add_argument("--feature-stats", type=Path, default=None, help="Required only for *-scalar variants")
    ap.add_argument("--model-source", type=str, default=DEFAULT_HF_REPO,
                    help=f"HuggingFace repo ID (default: {DEFAULT_HF_REPO}) or local bundle directory")
    ap.add_argument("--test-ids", type=Path, default=REPO_ROOT / "splits" / "test_ids.txt")
    ap.add_argument("--nproc-per-node", type=int, default=1, help="Number of GPUs for torchrun DDP evaluation")
    ap.add_argument("--output-dir", type=Path, default=Path("./live_verification_out"))
    args = ap.parse_args()

    split_sha = hashlib.sha256(args.test_ids.read_bytes()).hexdigest()
    if split_sha != OFFICIAL_TEST_SPLIT_SHA256:
        raise SystemExit(f"Test split SHA-256 mismatch: got {split_sha}, expected {OFFICIAL_TEST_SPLIT_SHA256}")
    test_ids = [line.strip() for line in args.test_ids.read_text().splitlines() if line.strip()]

    # Resolve safetensors checkpoint path locally or via HF cache
    p = Path(args.model_source)
    if p.is_dir():
        ckpt_path = (p / args.variant / "model.safetensors") if (p / args.variant).is_dir() else (p / "model.safetensors")
    else:
        from huggingface_hub import hf_hub_download

        load_oracle_ct_safetensors(args.model_source, variant=args.variant)
        ckpt_path = Path(hf_hub_download(repo_id=args.model_source, filename=f"{args.variant}/model.safetensors"))

    exp_name, extra_overrides = VARIANT_TO_EXPERIMENT[args.variant]
    is_pillar = args.variant.startswith("pillar-")
    pack_key = "paths.pillar_pack_root" if is_pillar else "paths.pack_root"
    run_dir = args.output_dir / args.variant

    launcher = (
        ["torchrun", "--standalone", "--nnodes=1", f"--nproc_per_node={args.nproc_per_node}"]
        if args.nproc_per_node > 1
        else [sys.executable]
    )
    cmd = launcher + [
        str(REPO_ROOT / "src" / "oracle_ct" / "inference.py"),
        "dataset=merlin",
        f"experiment={exp_name}",
        f"{pack_key}={args.pack_root}",
        f"paths.labels_csv={args.labels_csv}",
        f"paths.checkpoint={ckpt_path}",
        "logging.use_wandb=false",
        f"training.use_ddp={'true' if args.nproc_per_node > 1 else 'false'}",
        f"hydra.run.dir={run_dir}",
    ] + extra_overrides
    if args.features_parquet:
        cmd.append(f"paths.features_parquet={args.features_parquet}")
    if args.feature_stats:
        cmd.append(f"paths.feature_stats={args.feature_stats}")

    subprocess.run(cmd, check=True)
    pred_csv = run_dir / "merlin" / "test_predictions.csv"
    summary = _score_predictions(pred_csv, args.labels_csv, test_ids)
    summary["project"] = "ORACLE-CT"
    summary["variant"] = args.variant
    summary["test_split_sha256"] = split_sha
    if args.variant in VERIFIED_TEST_MACRO_AUROC:
        summary["published_test_macro_auroc"] = VERIFIED_TEST_MACRO_AUROC[args.variant]
        summary["delta"] = round(summary["macro_auroc"] - VERIFIED_TEST_MACRO_AUROC[args.variant], 6)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
