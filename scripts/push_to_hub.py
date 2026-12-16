#!/usr/bin/env python3
"""
Stage and/or push ORACLE-CT checkpoints (DINOv3, Pillar-0, Merlin, ResNet3D) to HuggingFace Hub (`lavsendahal/oracle-ct`).

Usage:
  # Stage clean inference-only safetensors + config.json locally (no token needed):
  python scripts/push_to_hub.py --export-dir /scratch/railabs/ld258/hf_releases/oracle-ct

  # Upload to HuggingFace Hub:
  HF_TOKEN=... python scripts/push_to_hub.py --push
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file

HF_REPO = "lavsendahal/oracle-ct"
RUNS = Path("/scratch/railabs/ld258/output/ct_triage/oracle-ct/runs")

MODELS = {
    # --- Pillar-0 3D Foundation Backbone (384^3 11-window RAVE) ---
    "pillar-gap": {
        "arch": "OracleCT_Pillar_GAP",
        "backbone": "Pillar0-AbdomenCT",
        "ckpt": RUNS / "OracleCT_Pillar_GAP/2026-03-03_09-51-47_seed25/checkpoints/pillar_gap_best_macro_auc0.8078.pt",
        "macro_auc": 0.8078,
        "requires_masks": False,
        "requires_scalars": False,
    },
    "pillar-unary-attn": {
        "arch": "OracleCT_Pillar_UnaryAttnPool",
        "backbone": "Pillar0-AbdomenCT",
        "ckpt": RUNS / "OracleCT_Pillar_UnaryAttnPool/2026-03-06_13-57-37_seed25/checkpoints/pillar_unary_attn_pool_best_macro_auc0.8528.pt",
        "macro_auc": 0.8528,
        "requires_masks": False,
        "requires_scalars": False,
    },
    "pillar-masked-attn": {
        "arch": "OracleCT_Pillar_MaskedAttn",
        "backbone": "Pillar0-AbdomenCT",
        "ckpt": RUNS / "OracleCT_Pillar_MaskedAttn/2026-03-02_11-45-00_seed25/checkpoints/pillar_masked_attn_best_macro_auc0.8627.pt",
        "macro_auc": 0.8627,
        "requires_masks": True,
        "requires_scalars": False,
    },
    "pillar-masked-attn-scalar": {
        "arch": "OracleCT_Pillar_MaskedAttnScalar",
        "backbone": "Pillar0-AbdomenCT",
        "ckpt": RUNS / "OracleCT_Pillar_MaskedAttnScalar/2026-03-06_13-57-55_seed25/checkpoints/pillar_masked_attn_scalar_best_macro_auc0.8628.pt",
        "macro_auc": 0.8628,
        "requires_masks": True,
        "requires_scalars": True,
    },
    # --- DINOv3 ViT Backbone (2.5D Tri-Slice) ---
    "dinov3-gap": {
        "arch": "OracleCT_DINOv3_GAP",
        "backbone": "DINOv3",
        "ckpt": RUNS / "OracleCT_DINOv3_GAP/2026-02-28_06-53-52_seed25/checkpoints/gap_best_macro_auc0.8477.pt",
        "macro_auc": 0.8477,
        "requires_masks": False,
        "requires_scalars": False,
    },
    "dinov3-unary-attn": {
        "arch": "OracleCT_DINOv3_UnaryAttnPool",
        "backbone": "DINOv3",
        "ckpt": RUNS / "OracleCT_DINOv3_UnaryAttnPool/2026-02-28_06-48-47_seed25/checkpoints/unary_attn_pool_best_macro_auc0.8496.pt",
        "macro_auc": 0.8496,
        "requires_masks": False,
        "requires_scalars": False,
    },
    "dinov3-masked-attn": {
        "arch": "OracleCT_DINOv3_MaskedUnaryAttn",
        "backbone": "DINOv3",
        "ckpt": RUNS / "OracleCT_DINOv3_MaskedUnaryAttn/2026-02-27_19-38-13_seed25/checkpoints/masked_unary_attn_best_macro_auc0.8642.pt",
        "macro_auc": 0.8642,
        "requires_masks": True,
        "requires_scalars": False,
    },
    "dinov3-masked-attn-scalar": {
        "arch": "OracleCT_DINOv3_MaskedUnaryAttnScalar",
        "backbone": "DINOv3",
        "ckpt": RUNS / "OracleCT_DINOv3_MaskedUnaryAttnScalar/2026-02-27_19-31-58_seed25/checkpoints/masked_unary_attn_scalar_best_macro_auc0.8607.pt",
        "macro_auc": 0.8607,
        "requires_masks": True,
        "requires_scalars": True,
    },
    # --- Merlin I3D-ResNet Backbone ---
    "merlin-gap": {
        "arch": "OracleCT_Merlin_GAP",
        "backbone": "Merlin-I3D",
        "ckpt": RUNS / "OracleCT_Merlin_GAP/2026-03-22_23-02-00_seed25/checkpoints/oraclect_merlin_gap_best_macro_auc0.8338.pt",
        "macro_auc": 0.8338,
        "requires_masks": False,
        "requires_scalars": False,
    },
    "merlin-unary-attn": {
        "arch": "OracleCT_Merlin_UnaryAttnPool",
        "backbone": "Merlin-I3D",
        "ckpt": RUNS / "OracleCT_Merlin_UnaryAttnPool/2026-03-22_23-02-33_seed25/checkpoints/oraclect_merlin_unaryattnpool_best_macro_auc0.8419.pt",
        "macro_auc": 0.8419,
        "requires_masks": False,
        "requires_scalars": False,
    },
    "merlin-masked-attn": {
        "arch": "OracleCT_Merlin_MaskedUnaryAttn",
        "backbone": "Merlin-I3D",
        "ckpt": RUNS / "OracleCT_Merlin_MaskedUnaryAttn/2026-03-22_23-02-39_seed25/checkpoints/oraclect_merlin_maskedunaryattn_best_macro_auc0.8601.pt",
        "macro_auc": 0.8601,
        "requires_masks": True,
        "requires_scalars": False,
    },
    # --- ResNet3D Backbone ---
    "resnet3d-gap": {
        "arch": "OracleCT_ResNet3D_GAP",
        "backbone": "ResNet3D",
        "ckpt": RUNS / "OracleCT_ResNet3D_GAP/2026-02-28_06-55-30_seed25/checkpoints/resnet_gap_best_macro_auc0.8356.pt",
        "macro_auc": 0.8356,
        "requires_masks": False,
        "requires_scalars": False,
    },
    "resnet3d-masked-attn": {
        "arch": "OracleCT_ResNet3D_MaskedUnaryAttn",
        "backbone": "ResNet3D",
        "ckpt": RUNS / "OracleCT_ResNet3D_MaskedUnaryAttn/2026-02-28_06-59-33_seed25/checkpoints/resnet_masked_unary_attn_best_macro_auc0.8545.pt",
        "macro_auc": 0.8545,
        "requires_masks": True,
        "requires_scalars": False,
    },
}


def build_readme(staged: dict[str, dict]) -> str:
    rows = []
    for k, v in staged.items():
        rows.append(
            f"| `{k}` | {v['backbone']} | `{v['architecture_class']}` | **{v['best_macro_auc']:.4f}** | "
            f"{'Yes' if v['requires_segmentation_masks'] else 'No'} |"
        )
    table = "\n".join(rows)
    return f"""---
license: apache-2.0
tags:
  - medical-imaging
  - ct-scan
  - multi-label-classification
  - organ-attention
  - pillar
  - dinov3
  - radiology
---

# ORACLE-CT: Organ-Aware Attention & Anatomically Informed Feature Aggregation

Official pretrained weights for **ORACLE-CT** across four 3D/2.5D CT backbones (**Pillar-0**, **DINOv3**, **Merlin I3D**, and **ResNet3D**), evaluated on MERLIN (`n = 5,082` test), Duke (`n = 2,000` external), and AMOS (`n = 1,107` external).

## Available Variants

| Variant Folder | Backbone | Model Class | Val/Test Macro AUROC | Organ Masks |
| :--- | :--- | :--- | ---: | :---: |
{table}
"""


def stage_all(export_dir: Path, selected: list[str]) -> dict[str, dict]:
    export_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, dict] = {}

    for vname in selected:
        info = MODELS[vname]
        ckpt_p = info["ckpt"]
        if not ckpt_p.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt_p}")
            continue
        vdir = export_dir / vname
        vdir.mkdir(parents=True, exist_ok=True)

        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        # Clone shared tensors cleanly if any weight tying exists before saving safetensors
        clean_sd = {k: v.detach().cpu().contiguous().clone() for k, v in sd.items()}
        cfg_raw = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
        model_cfg = cfg_raw.get("model", {}) if isinstance(cfg_raw, dict) else {}
        val_m = ckpt.get("val_metrics", {}) if isinstance(ckpt, dict) else {}
        labels = list(val_m.get("per_disease_auc", {}).keys())

        inf_cfg = {
            "model_family": "oracle-ct",
            "variant": vname,
            "architecture_class": info["arch"],
            "backbone": info["backbone"],
            "backbone_variant": str(model_cfg.get("variant", "S")).upper(),
            "n_labels": len(labels) or 30,
            "labels": labels if labels else None,
            "image_size": int(model_cfg.get("image_size", 224)),
            "tri_stride": int(model_cfg.get("tri_stride", 1)),
            "best_macro_auc": round(float(ckpt.get("best_metric", info["macro_auc"])), 4),
            "epoch": ckpt.get("epoch"),
            "requires_segmentation_masks": info["requires_masks"],
            "requires_scalar_features": info["requires_scalars"],
        }

        sf_path = vdir / "model.safetensors"
        save_file(clean_sd, str(sf_path))
        (vdir / "config.json").write_text(json.dumps(inf_cfg, indent=2))
        staged[vname] = inf_cfg
        print(f"[ORACLE-CT HF Bundle] Staged {vname} ({sf_path.stat().st_size / 1e6:.1f} MB, AUC={inf_cfg['best_macro_auc']}) -> {vdir}")

    (export_dir / "README.md").write_text(build_readme(staged))
    return staged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, default=Path("/scratch/railabs/ld258/hf_releases/oracle-ct"))
    ap.add_argument("--variants", nargs="+", default=list(MODELS.keys()))
    ap.add_argument("--repo-id", type=str, default=HF_REPO)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
    args = ap.parse_args()

    stage_all(args.export_dir, args.variants)

    if args.push:
        if not args.token:
            raise SystemExit("ERROR: Provide --token or set HF_TOKEN to upload to HuggingFace Hub.")
        from huggingface_hub import HfApi, create_repo

        create_repo(args.repo_id, token=args.token, exist_ok=True, private=False)
        HfApi().upload_folder(folder_path=str(args.export_dir), repo_id=args.repo_id, token=args.token)
        print(f"Uploaded ORACLE-CT release -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
