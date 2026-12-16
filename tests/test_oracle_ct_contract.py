"""Automated verification of ORACLE-CT package structure, Pillar-0 + RAVE integration, and safetensors checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_core_and_pillar_imports() -> None:
    import oracle_ct
    from oracle_ct.datamodules.pillar_dataset import PillarDataset, apply_pillar_windows
    from oracle_ct.hub import build_and_load_oracle_ct, list_available_models, load_oracle_ct_safetensors
    from oracle_ct.models import (
        OracleCT_DINOv3_MaskedUnaryAttn,
        OracleCT_Merlin_MaskedUnaryAttn,
        OracleCT_Pillar_GAP,
        OracleCT_Pillar_MaskedAttn,
        OracleCT_Pillar_MaskedAttnScalar,
        OracleCT_Pillar_UnaryAttnPool,
        OracleCT_ResNet3D_MaskedUnaryAttn,
    )
    from oracle_ct.models.pillar_oracle_ct import MultimodalAtlas

    assert MultimodalAtlas is not None
    assert OracleCT_Pillar_MaskedAttn is not None
    assert OracleCT_Merlin_MaskedUnaryAttn is not None
    assert PillarDataset is not None
    assert len(list_available_models()) == 13


def test_staged_safetensors_and_strict_loading() -> None:
    from oracle_ct.hub import build_and_load_oracle_ct, load_oracle_ct_safetensors

    bundle = Path(os.environ.get("ORACLE_CT_RELEASE_DIR", str(ROOT / "releases" / "oracle-ct")))
    if not (bundle / "dinov3-masked-attn" / "model.safetensors").exists():
        pytest.skip(f"Local ORACLE-CT release bundle not staged at {bundle}")

    for var in (
        "pillar-masked-attn",
        "pillar-masked-attn-scalar",
        "dinov3-masked-attn",
        "merlin-masked-attn",
        "resnet3d-masked-attn",
    ):
        sd, cfg = load_oracle_ct_safetensors(bundle, variant=var)
        assert len(sd) > 10, f"Empty state_dict for {var}"
        assert cfg["variant"] == var

    m_res, cfg_res = build_and_load_oracle_ct("resnet3d-masked-attn", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_res["best_macro_auc"] > 0.85

    m_mer, cfg_mer = build_and_load_oracle_ct("merlin-masked-attn", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_mer["best_macro_auc"] > 0.85

    if os.environ.get("PILLAR0_LOCAL_DIR") or os.environ.get("RUN_ONLINE_HF_TESTS"):
        m_pil, cfg_pil = build_and_load_oracle_ct("pillar-masked-attn", repo_or_dir=bundle, device="cpu", strict=True)
        assert cfg_pil["best_macro_auc"] > 0.86
