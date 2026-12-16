#!/usr/bin/env python3
"""
Unified ORACLE-CT Inference CLI across all 13 published variants (DINOv3, Pillar-0, Merlin-I3D, ResNet3D).

Supports:
  1. CT-only inference (`--ct scan.nii.gz --variant dinov3-gap`)
  2. Organ-masked inference (`--ct scan.nii.gz --seg seg.nii.gz [--body body.nii.gz] --variant dinov3-masked-attn`)
  3. Prepacked tensor inference (`--pack case_001.pt --variant dinov3-masked-attn`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import zoom as scipy_zoom

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oracle_ct.configs.disease_config import get_all_diseases
from oracle_ct.datamodules.dataset import _align_spatial_3d, janus_collate_fn
from oracle_ct.datamodules.packing import JanusPacker
from oracle_ct.hub import DEFAULT_HF_REPO, build_and_load_oracle_ct, list_available_models


def _load_ct_only(ct_path: Path, is_pillar: bool = False) -> torch.Tensor:
    nii = nib.as_closest_canonical(nib.load(str(ct_path)))
    vol = nii.get_fdata(dtype=np.float32)
    spacing = np.abs(np.diag(nii.affine)[:3])
    target_spacing = np.array([1.5, 1.5, 1.5] if is_pillar else [1.5, 1.5, 3.0])
    target_shape_xyz = np.array([384, 384, 384] if is_pillar else [224, 224, 160])

    z1 = spacing / target_spacing
    if not np.allclose(z1, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z1, order=1, mode="nearest")
    z2 = target_shape_xyz / np.array(vol.shape)
    if not np.allclose(z2, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z2, order=1, mode="nearest")

    vol = np.transpose(vol, (2, 1, 0))  # [X, Y, Z] -> [D, H, W]
    if is_pillar:
        from oracle_ct.datamodules.pillar_dataset import apply_pillar_windows

        vol_i16 = torch.from_numpy(np.clip(np.rint(vol), -2048, 3071).astype(np.int16))
        return apply_pillar_windows(vol_i16).unsqueeze(0)  # [1, 11, 384, 384, 384]

    vol = (np.clip(vol, -1000.0, 1000.0) + 1000.0) / 2000.0
    return torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)  # [1, 1, 160, 224, 224]


def _build_batch(args: argparse.Namespace, cfg: dict, device: torch.device) -> dict:
    is_pillar = str(cfg.get("architecture_class", "")).startswith("OracleCT_Pillar_")
    needs_masks = bool(cfg.get("requires_segmentation_masks", False))

    if args.pack is not None:
        pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    elif needs_masks:
        if args.ct is None or args.seg is None:
            raise SystemExit(
                f"Variant '{args.variant}' requires organ masks: pass (--ct and --seg) or --pack."
            )
        packer = JanusPacker(
            target_spacing=(1.5, 1.5, 1.5) if is_pillar else (1.5, 1.5, 3.0),
            target_shape=(384, 384, 384) if is_pillar else (224, 224, 160),
            hu_range=(-1000.0, 1000.0),
        )
        pack = packer.build_pack(
            image_path=args.ct,
            seg_path=args.seg,
            case_id=args.case_id,
            body_mask_path=args.body,
            kidney_cyst_path=args.cysts,
        )
    else:
        if args.ct is None:
            raise SystemExit("Provide --ct (NIfTI) or --pack (.pt).")
        img = _load_ct_only(args.ct, is_pillar=is_pillar).to(device)
        return {"image": img}

    if is_pillar:
        from oracle_ct.datamodules.pillar_dataset import apply_pillar_windows

        img_raw = pack["image"]
        if img_raw.shape[0] == 11:
            img = img_raw.float().unsqueeze(0)
        else:
            img_zyx = img_raw.permute(0, 3, 2, 1).contiguous()[0].float()
            hu_i16 = (img_zyx * 2000.0 - 1000.0).round().to(torch.int16)
            img = apply_pillar_windows(hu_i16).unsqueeze(0)
        masks = pack["masks"].permute(0, 3, 2, 1).contiguous().float().unsqueeze(0)
        return {"image": img.to(device), "masks": masks.to(device), "disease_rois": {}}

    image = _align_spatial_3d(pack["image"].permute(0, 3, 2, 1).contiguous().float())
    masks = _align_spatial_3d(pack["masks"].permute(0, 3, 2, 1).contiguous().float())
    meta = dict(pack.get("meta", {}))
    sp = meta.get("spacing_final_mm", [1.5, 1.5, 3.0])
    meta["spacing_final_mm"] = [sp[2], sp[1], sp[0]]
    item = {
        "image": image,
        "masks": masks,
        "features_row": None,
        "labels": torch.zeros(int(cfg.get("n_labels", 30)), dtype=torch.float32),
        "meta": meta,
        "case_id": args.case_id,
    }
    batch = janus_collate_fn([item])
    batch["image"] = batch["image"].to(device)
    batch["masks"] = batch["masks"].to(device)
    if "disease_rois" in batch:
        batch["disease_rois"] = {k: v.to(device) for k, v in batch["disease_rois"].items()}
    return batch


def main() -> None:
    ap = argparse.ArgumentParser(description="Run ORACLE-CT 30-disease CT prediction")
    ap.add_argument("--ct", type=Path, default=None, help="Input CT NIfTI (.nii or .nii.gz)")
    ap.add_argument("--seg", type=Path, default=None, help="Organ segmentation NIfTI (.nii.gz)")
    ap.add_argument("--body", type=Path, default=None, help="Optional body envelope NIfTI (.nii.gz)")
    ap.add_argument("--cysts", type=Path, default=None, help="Optional kidney cysts NIfTI (.nii.gz)")
    ap.add_argument("--pack", type=Path, default=None, help="Prepacked .pt volume (alternative to --ct/--seg)")
    ap.add_argument("--case-id", type=str, default="case_001")
    ap.add_argument("--variant", type=str, default=None, choices=list_available_models(),
                    help="ORACLE-CT variant (defaults to dinov3-masked-attn if --seg/--pack given, else dinov3-gap)")
    ap.add_argument("--model-source", type=str, default=DEFAULT_HF_REPO,
                    help=f"HuggingFace repo ID (default: {DEFAULT_HF_REPO}) or local bundle directory")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, default=None, help="Optional output .csv or .json path")
    ap.add_argument("--top", type=int, default=10, help="Number of top findings to display (0 = all)")
    args = ap.parse_args()

    if args.variant is None:
        args.variant = "dinov3-masked-attn" if (args.seg is not None or args.pack is not None) else "dinov3-gap"

    device = torch.device(args.device)
    model, cfg = build_and_load_oracle_ct(
        variant=args.variant,
        repo_or_dir=args.model_source,
        device=device,
        strict=True,
    )
    batch = _build_batch(args, cfg, device)

    with torch.no_grad():
        out = model(batch)
        logits = out[0] if isinstance(out, tuple) else out
        probs = torch.sigmoid(logits)[0].detach().cpu().tolist()

    diseases = cfg.get("labels") or get_all_diseases()[: len(probs)]
    preds = dict(zip(diseases, probs))

    ranked = sorted(preds.items(), key=lambda kv: -kv[1])
    shown = ranked[: args.top] if args.top > 0 else ranked
    print(f"\nORACLE-CT ({args.variant}) — {args.case_id}")
    print("-" * 52)
    for d, p in shown:
        print(f"  {d:<38} {p:.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if str(args.output).endswith(".json"):
            args.output.write_text(json.dumps({"case_id": args.case_id, "variant": args.variant, "probabilities": preds}, indent=2))
        else:
            import pandas as pd

            pd.DataFrame([{"case_id": args.case_id, **preds}]).to_csv(args.output, index=False)
        print(f"\nSaved predictions -> {args.output}")


if __name__ == "__main__":
    main()
