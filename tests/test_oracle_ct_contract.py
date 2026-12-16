"""Automated verification of ORACLE-CT package structure, Pillar-0 + RAVE integration, and safetensors checkpoints."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_core_and_pillar_imports() -> None:
    import oracle_ct
    from oracle_ct.models.dinov3_oracle_ct import OracleCT_DINOv3_MaskedUnaryAttn
    from oracle_ct.models.pillar_oracle_ct import (
        MultimodalAtlas,
        OracleCT_Pillar_GAP,
        OracleCT_Pillar_MaskedAttn,
        OracleCT_Pillar_MaskedAttnScalar,
    )
    from oracle_ct.models.resnet3d_oracle_ct import OracleCT_ResNet3D_MaskedUnaryAttn
    from oracle_ct.datamodules.pillar_dataset import PillarDataset, apply_pillar_windows
    from oracle_ct.hub import build_and_load_oracle_ct, load_oracle_ct_safetensors

    assert MultimodalAtlas is not None
    assert OracleCT_Pillar_MaskedAttn is not None
    assert PillarDataset is not None


def test_staged_safetensors_and_strict_loading() -> None:
    from oracle_ct.hub import build_and_load_oracle_ct, load_oracle_ct_safetensors

    bundle = Path("/scratch/railabs/ld258/hf_releases/oracle-ct")
    for var in ("pillar-masked-attn", "pillar-masked-attn-scalar", "dinov3-masked-attn", "merlin-masked-attn", "resnet3d-masked-attn"):
        sd, cfg = load_oracle_ct_safetensors(bundle, variant=var)
        assert len(sd) > 10, f"Empty state_dict for {var}"
        assert cfg["variant"] == var

    # Verify strict=True PyTorch model instantiation + weight loading on both ResNet3D and Pillar-0!
    m_res, cfg_res = build_and_load_oracle_ct("resnet3d-masked-attn", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_res["best_macro_auc"] > 0.85

    m_pil, cfg_pil = build_and_load_oracle_ct("pillar-masked-attn", repo_or_dir=bundle, device="cpu", strict=True)
    assert cfg_pil["best_macro_auc"] > 0.86
