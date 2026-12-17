"""
Unified single-scan inference API for all 13 published ORACLE-CT models
(Pillar-0, DINOv3 ViT-B/16, Merlin-I3ResNet152, and ResNet3D I3ResNet152).

Supports:
  - Mask-free CT-only variants (`pillar-gap`, `pillar-unary-attn`, `dinov3-gap`,
    `dinov3-unary-attn`, `merlin-gap`, `merlin-unary-attn`, `resnet3d-gap`)
  - Organ-masked attention variants (`pillar-masked-attn`, `dinov3-masked-attn`,
    `merlin-masked-attn`, `resnet3d-masked-attn`)
  - Organ-masked + scalar-fusion variants (`pillar-masked-attn-scalar`,
    `dinov3-masked-attn-scalar`)
  - Optional automatic real-time `TotalSegmentator` execution (`auto_segment=True`)
    when organ masks are required and not pre-supplied.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom as scipy_zoom

from .configs.disease_config import get_all_diseases
from .datamodules.dataset import _align_spatial_3d, janus_collate_fn
from .datamodules.packing import JanusPacker
from .datamodules.pillar_dataset import apply_pillar_windows, pillar_collate_fn
from .hub import DEFAULT_HF_REPO, build_and_load_oracle_ct

HU_CLIP_MIN_PILLAR = -1024
HU_CLIP_MAX_PILLAR = 3071


def _crop_or_pad_3d(vol: np.ndarray, target: Tuple[int, int, int], pad_value: float) -> np.ndarray:
    out = np.full(target, pad_value, dtype=vol.dtype)
    src_s, dst_s = [], []
    for dim in range(3):
        s, t = vol.shape[dim], target[dim]
        if s >= t:
            st = (s - t) // 2
            src_s.append(slice(st, st + t))
            dst_s.append(slice(0, t))
        else:
            off = (t - s) // 2
            src_s.append(slice(0, s))
            dst_s.append(slice(off, off + s))
    out[tuple(dst_s)] = vol[tuple(src_s)]
    return out


def prepare_pillar_384_tensor(ct_path: Union[str, Path]) -> torch.Tensor:
    """
    Reproduce `scripts/repack_pillar384.py` + `apply_pillar_windows`:
    Resample CT to `1.5 mm` isotropic, clip HU to `[-1024, 3071]`, center-crop/pad to `384^3`,
    and apply the 11 Pillar-0 CT windows -> `[1, 11, 384, 384, 384]` float32 tensor.
    """
    try:
        import SimpleITK as sitk

        sitk_img = sitk.ReadImage(str(ct_path))
        orig_sp = sitk_img.GetSpacing()
        orig_sz = sitk_img.GetSize()
        new_sz = [max(1, int(round(orig_sz[i] * orig_sp[i] / 1.5))) for i in range(3)]
        rs = sitk.ResampleImageFilter()
        rs.SetOutputSpacing((1.5, 1.5, 1.5))
        rs.SetSize(new_sz)
        rs.SetOutputDirection(sitk_img.GetDirection())
        rs.SetOutputOrigin(sitk_img.GetOrigin())
        rs.SetTransform(sitk.Transform())
        rs.SetDefaultPixelValue(HU_CLIP_MIN_PILLAR)
        rs.SetInterpolator(sitk.sitkLinear)
        vol_dhw = sitk.GetArrayFromImage(rs.Execute(sitk_img)).astype(np.int16)
    except ImportError:
        nii = nib.as_closest_canonical(nib.load(str(ct_path)))
        vol_xyz = nii.get_fdata(dtype=np.float32)
        sp = np.abs(np.diag(nii.affine)[:3])
        zf = sp / np.array([1.5, 1.5, 1.5])
        if not np.allclose(zf, 1.0, atol=0.01):
            vol_xyz = scipy_zoom(vol_xyz, zf, order=1, mode="nearest")
        # Convert RAS (X, Y, Z) -> LPS (Z, -Y, -X) matching SimpleITK GetArrayFromImage
        vol_dhw = np.transpose(vol_xyz[::-1, ::-1, :], (2, 1, 0)).astype(np.int16)

    vol_dhw = np.clip(vol_dhw, HU_CLIP_MIN_PILLAR, HU_CLIP_MAX_PILLAR).astype(np.int16)
    vol_384 = _crop_or_pad_3d(vol_dhw, (384, 384, 384), pad_value=HU_CLIP_MIN_PILLAR)
    return apply_pillar_windows(torch.from_numpy(vol_384)).unsqueeze(0)


def prepare_standard_ct_only_tensor(
    ct_path: Union[str, Path],
    body_path: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """
    Prepare mask-free `[1, 1, 160, 224, 224]` normalized CT tensor matching `PackBuilder`
    (`1.5 x 1.5 x 3.0 mm` -> `224 x 224 x 160`, `[-1000, 1000]` HU, body-masked background = `0.0`).
    """
    nii = nib.as_closest_canonical(nib.load(str(ct_path)))
    vol = nii.get_fdata(dtype=np.float32)
    sp = np.abs(np.diag(nii.affine)[:3])

    bmask: Optional[np.ndarray] = None
    if body_path is not None and Path(body_path).is_file():
        b_nii = nib.as_closest_canonical(nib.load(str(body_path)))
        b_arr = np.asarray(b_nii.dataobj)
        if b_arr.shape == vol.shape:
            bmask = (b_arr > 0).astype(np.uint8)

    z1 = sp / np.array([1.5, 1.5, 3.0])
    if not np.allclose(z1, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z1, order=1, mode="nearest")
        if bmask is not None:
            bmask = scipy_zoom(bmask, z1, order=0, mode="nearest")
    z2 = np.array([224, 224, 160]) / np.array(vol.shape)
    if not np.allclose(z2, 1.0, atol=0.01):
        vol = scipy_zoom(vol, z2, order=1, mode="nearest")
        if bmask is not None:
            bmask = scipy_zoom(bmask, z2, order=0, mode="nearest")

    if bmask is None:
        bmask = (vol > -500.0).astype(np.uint8)

    vol_norm = ((np.clip(vol, -1000.0, 1000.0) + 1000.0) / 2000.0).astype(np.float32)
    vol_norm[bmask == 0] = 0.0
    vol_dhw = np.transpose(vol_norm, (2, 1, 0)).copy()
    return torch.from_numpy(vol_dhw).unsqueeze(0).unsqueeze(0)


def extract_ct_idp_features_row(
    ct_path: Union[str, Path],
    seg_path: Union[str, Path],
    body_path: Optional[Union[str, Path]] = None,
    cysts_path: Optional[Union[str, Path]] = None,
    case_id: str = "case_001",
) -> pd.Series:
    """Extract physical CT-IDP phenotypes required by scalar-fusion ORACLE-CT variants."""
    try:
        from ct_idp.extraction.batch import process_single_case
        from ct_idp.extraction.constants import get_mapping
        from ct_idp.extraction.extractors import (
            AppendixExtractor,
            BoneExtractor,
            BowelExtractor,
            CardiothoracicExtractor,
            FluidGasExtractor,
            HepatobiliaryExtractor,
            KidneyExtractor,
            OrganMorphologyExtractor,
            VascularExtractor,
        )
    except ImportError as exc:
        raise ImportError(
            "Scalar-fusion ORACLE-CT variants require `ct-idp` to extract quantitative phenotypes "
            "from (--ct and --seg), or a precomputed `--features` CSV/Parquet file."
        ) from exc

    masks = {"organ_seg": str(seg_path)}
    if body_path and Path(body_path).is_file():
        masks["body"] = str(body_path)
    if cysts_path and Path(cysts_path).is_file():
        masks["cyst"] = str(cysts_path)

    res = process_single_case(
        case_id=case_id,
        image_path=str(ct_path),
        mask_paths=masks,
        extractors=[
            OrganMorphologyExtractor(),
            CardiothoracicExtractor(),
            HepatobiliaryExtractor(),
            VascularExtractor(fast_mode=True),
            BowelExtractor(fast_mode=True),
            FluidGasExtractor(fast_mode=True),
            BoneExtractor(fast_mode=True),
            KidneyExtractor(),
            AppendixExtractor(),
        ],
        mapping=get_mapping("totalsegmentator"),
    )
    if res.get("status") != "success":
        raise RuntimeError(f"CT-IDP scalar extraction failed: {res.get('error')}")
    return pd.Series(res["features"])


def predict_single_ct(
    ct_path: Optional[Union[str, Path]] = None,
    *,
    variant: str = "dinov3-masked-attn",
    seg_path: Optional[Union[str, Path]] = None,
    body_path: Optional[Union[str, Path]] = None,
    cysts_path: Optional[Union[str, Path]] = None,
    pack_path: Optional[Union[str, Path]] = None,
    features_row: Optional[Union[pd.Series, Dict[str, Any]]] = None,
    features_path: Optional[Union[str, Path]] = None,
    auto_segment: bool = False,
    totalseg_fast: bool = False,
    case_id: str = "case_001",
    model_source: Union[str, Path] = DEFAULT_HF_REPO,
    device: Optional[Union[str, torch.device]] = None,
    loaded_model_and_cfg: Optional[Tuple[torch.nn.Module, Dict[str, Any]]] = None,
    work_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Run single-scan inference for any of the 13 published ORACLE-CT models.
    Returns disease probabilities, model metadata, and per-stage execution timings.
    """
    t0 = time.perf_counter()
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    timings: Dict[str, float] = {}

    t_load = time.perf_counter()
    if loaded_model_and_cfg is not None:
        model, cfg = loaded_model_and_cfg
        model = model.to(dev).eval()
    else:
        model, cfg = build_and_load_oracle_ct(
            variant=variant,
            repo_or_dir=model_source,
            device=dev,
            strict=True,
        )
    timings["model_load_s"] = round(time.perf_counter() - t_load, 3)

    arch = str(cfg.get("architecture_class", ""))
    is_pillar = arch.startswith("OracleCT_Pillar_")
    needs_masks = bool(cfg.get("requires_segmentation_masks", False))
    needs_scalars = bool(cfg.get("requires_scalar_features", False))

    seg_p = Path(seg_path) if seg_path else None
    body_p = Path(body_path) if body_path else None
    cysts_p = Path(cysts_path) if cysts_path else None
    ct_p = Path(ct_path) if ct_path else None

    temp_ctx = tempfile.TemporaryDirectory(prefix="oracle_ct_seg_") if (needs_masks and seg_p is None and pack_path is None and auto_segment and work_dir is None) else None
    try:
        if needs_masks and seg_p is None and pack_path is None:
            if not auto_segment or ct_p is None:
                raise ValueError(
                    f"ORACLE-CT variant '{variant}' requires organ segmentation masks. "
                    "Pass `seg_path` (TotalSegmentator multilabel NIfTI) or set `auto_segment=True`."
                )
            from ct_idp import run_totalsegmentator_for_ct_idp

            seg_out_dir = Path(work_dir) if work_dir is not None else Path(temp_ctx.name)  # type: ignore[union-attr]
            ts_dev = "gpu" if dev.type == "cuda" else "cpu"
            ts_info = run_totalsegmentator_for_ct_idp(
                ct_path=ct_p,
                output_dir=seg_out_dir,
                device=ts_dev,
                fast=bool(totalseg_fast),
                resample_mm=3.0 if totalseg_fast else 1.5,
                quiet=True,
            )
            ct_p = Path(ts_info["effective_ct_path"])
            seg_p = Path(ts_info["organ_seg_path"])
            body_p = Path(ts_info["body_mask_path"])
            cysts_p = Path(ts_info["kidney_cyst_mask_path"])
            timings["segmentation_s"] = ts_info["task_timings_s"]["segmentation_total_s"]

        # Resolve optional scalar features row
        resolved_row: Optional[pd.Series] = None
        if isinstance(features_row, pd.Series):
            resolved_row = features_row
        elif isinstance(features_row, dict):
            resolved_row = pd.Series(features_row)
        elif features_path is not None and Path(features_path).is_file():
            fp = Path(features_path)
            df = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
            if "case_id" in df.columns:
                df = df.set_index("case_id")
            resolved_row = df.loc[case_id] if case_id in df.index else df.iloc[0]
            if isinstance(resolved_row, pd.DataFrame):
                resolved_row = resolved_row.iloc[0]
        elif needs_scalars:
            if ct_p is None or seg_p is None:
                raise ValueError(f"Scalar variant '{variant}' requires (`ct_path` and `seg_path`) or `features_path`.")
            t_sc = time.perf_counter()
            resolved_row = extract_ct_idp_features_row(ct_p, seg_p, body_p, cysts_p, case_id=case_id)
            timings["scalar_extraction_s"] = round(time.perf_counter() - t_sc, 3)

        t_prep = time.perf_counter()
        if not needs_masks and pack_path is None:
            if ct_p is None:
                raise ValueError("Provide `ct_path` or `pack_path`.")
            img_t = prepare_pillar_384_tensor(ct_p) if is_pillar else prepare_standard_ct_only_tensor(ct_p, body_p)
            batch: Dict[str, Any] = {"image": img_t.to(dev)}
        else:
            if pack_path is not None:
                pack = torch.load(str(pack_path), map_location="cpu", weights_only=False)
            else:
                assert ct_p is not None and seg_p is not None
                packer = JanusPacker(
                    target_spacing=(1.5, 1.5, 3.0),
                    target_shape=(224, 224, 160),
                    hu_range=(-1000.0, 1000.0),
                )
                pack = packer.build_pack(
                    image_path=ct_p,
                    seg_path=seg_p,
                    case_id=case_id,
                    body_mask_path=body_p,
                    kidney_cyst_path=cysts_p,
                )

            meta = dict(pack.get("meta", {}))
            sp = meta.get("spacing_final_mm", [1.5, 1.5, 3.0])
            meta["spacing_final_mm"] = [sp[2], sp[1], sp[0]]

            if is_pillar:
                if ct_p is not None:
                    img_t = prepare_pillar_384_tensor(ct_p).squeeze(0)
                else:
                    img_raw = pack["image"]
                    if img_raw.shape[0] == 11:
                        img_t = img_raw.float()
                    else:
                        img_zyx = img_raw.permute(0, 3, 2, 1).contiguous()[0].float()
                        hu_i16 = (img_zyx * 2000.0 - 1000.0).round().to(torch.int16)
                        hu_384 = _crop_or_pad_3d(hu_i16.numpy(), (384, 384, 384), pad_value=HU_CLIP_MIN_PILLAR)
                        img_t = apply_pillar_windows(torch.from_numpy(hu_384))
                masks_t = pack["masks"].permute(0, 3, 2, 1).contiguous().float()
                item = {
                    "image": img_t,
                    "masks": masks_t,
                    "features_row": resolved_row,
                    "labels": torch.zeros(int(cfg.get("n_labels", 30)), dtype=torch.float32),
                    "meta": meta,
                    "case_id": case_id,
                }
                batch = pillar_collate_fn([item])
                batch["image"] = batch["image"].to(dev)
                batch["masks"] = batch["masks"].to(dev)
            else:
                image_t = _align_spatial_3d(pack["image"].permute(0, 3, 2, 1).contiguous().float())
                masks_t = _align_spatial_3d(pack["masks"].permute(0, 3, 2, 1).contiguous().float())
                item = {
                    "image": image_t,
                    "masks": masks_t,
                    "features_row": resolved_row,
                    "labels": torch.zeros(int(cfg.get("n_labels", 30)), dtype=torch.float32),
                    "meta": meta,
                    "case_id": case_id,
                }
                batch = janus_collate_fn([item])
                batch["image"] = batch["image"].to(dev)
                batch["masks"] = batch["masks"].to(dev)
        timings["preprocess_s"] = round(time.perf_counter() - t_prep, 3)

        t_fwd = time.perf_counter()
        with torch.no_grad():
            out = model(batch)
            if isinstance(out, dict):
                logits = out["logits"]
            elif isinstance(out, tuple):
                logits = out[0]
            else:
                logits = out
            probs_list = torch.sigmoid(logits)[0].detach().cpu().tolist()
        timings["forward_s"] = round(time.perf_counter() - t_fwd, 3)
        timings["total_s"] = round(time.perf_counter() - t0, 3)

        diseases = cfg.get("labels") or get_all_diseases()[: len(probs_list)]
        probs = {str(d): round(float(p), 6) for d, p in zip(diseases, probs_list)}

        return {
            "project": "oracle-ct",
            "case_id": case_id,
            "variant": variant,
            "architecture_class": arch,
            "backbone": cfg.get("backbone", ""),
            "requires_segmentation_masks": needs_masks,
            "requires_scalar_features": needs_scalars,
            "n_diseases": len(probs),
            "probabilities": probs,
            "organ_seg_path": str(seg_p) if (seg_p and seg_p.is_file()) else None,
            "body_mask_path": str(body_p) if (body_p and body_p.is_file()) else None,
            "kidney_cyst_mask_path": str(cysts_p) if (cysts_p and cysts_p.is_file()) else None,
            "effective_ct_path": str(ct_p) if (ct_p and ct_p.is_file()) else None,
            "timings_s": timings,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
