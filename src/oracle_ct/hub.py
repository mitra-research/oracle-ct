"""
MITRA & HuggingFace Hub model loader for ORACLE-CT (DINOv3, Pillar-0, Merlin-I3D, ResNet3D).

Loads inference-only `model.safetensors` + `config.json` either from HuggingFace Hub
(`lavsendahal/oracle-ct`) or a local release directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
from safetensors.torch import load_file

DEFAULT_HF_REPO = "mitra-research/oracle-ct"


def _resolve_repo_or_dir(repo_or_dir: Union[str, Path]) -> Union[str, Path]:
    if str(repo_or_dir) == DEFAULT_HF_REPO and os.environ.get("ORACLE_CT_RELEASE_DIR"):
        env_dir = Path(os.environ["ORACLE_CT_RELEASE_DIR"])
        if env_dir.is_dir():
            return env_dir
    return repo_or_dir


def load_oracle_ct_safetensors(
    repo_or_dir: Union[str, Path] = DEFAULT_HF_REPO,
    variant: str = "dinov3-masked-attn",
    token: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Return `(state_dict, config_dict)` for any published ORACLE-CT variant."""
    repo_or_dir = _resolve_repo_or_dir(repo_or_dir)
    p = Path(repo_or_dir)
    if p.is_dir():
        sub = p / variant if (p / variant / "model.safetensors").exists() else p
        weights_path = sub / "model.safetensors"
        cfg_path = sub / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        repo_id = str(repo_or_dir)
        weights_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/model.safetensors", token=token))
        cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{variant}/config.json", token=token))

    state_dict = load_file(str(weights_path))
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"variant": variant}
    return state_dict, cfg


def build_and_load_oracle_ct(
    variant: str = "dinov3-masked-attn",
    repo_or_dir: Union[str, Path] = DEFAULT_HF_REPO,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
    token: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Instantiate the exact ORACLE-CT architecture (DINOv3, Pillar-0, Merlin, or ResNet3D) and load weights."""
    state_dict, cfg = load_oracle_ct_safetensors(repo_or_dir=repo_or_dir, variant=variant, token=token)
    arch = cfg.get("architecture_class", "")
    n_labels = int(cfg.get("n_labels", 30))
    labels = cfg.get("labels")

    if arch.startswith("OracleCT_Pillar_"):
        from .models import pillar_oracle_ct as m_pil

        cls = getattr(m_pil, arch)
        model = cls(num_diseases=n_labels, disease_names=labels, pretrained=False)
    elif arch.startswith("OracleCT_DINOv3_"):
        from .models import dinov3_oracle_ct as m_dino

        cls = getattr(m_dino, arch)
        b_var = cfg.get("backbone_variant", "B")
        img_sz = int(cfg.get("image_size", 224))
        tri_st = int(cfg.get("tri_stride", 1))
        if arch == "OracleCT_DINOv3_GAP":
            model = cls(num_diseases=n_labels, variant=b_var, image_size=img_sz, tri_stride=tri_st, pretrained=False)
        else:
            model = cls(num_diseases=n_labels, disease_names=labels, variant=b_var, image_size=img_sz, tri_stride=tri_st, pretrained=False)
    elif arch.startswith("OracleCT_ResNet3D_"):
        from .models import resnet3d_oracle_ct as m_res

        cls = getattr(m_res, arch)
        if "trunk.layer3.35.conv1.weight" in state_dict:
            res_backbone = "resnet152"
        elif "trunk.layer3.22.conv1.weight" in state_dict:
            res_backbone = "resnet101"
        else:
            res_backbone = str(cfg.get("backbone_variant", "resnet50"))
        if arch == "OracleCT_ResNet3D_GAP":
            model = cls(num_diseases=n_labels, backbone=res_backbone, pretrained=False)
        else:
            model = cls(num_diseases=n_labels, disease_names=labels, backbone=res_backbone, pretrained=False)
    elif arch.startswith("OracleCT_Merlin_"):
        from .models import merlin_oracle_ct as m_mer

        cls = getattr(m_mer, arch)
        if arch == "OracleCT_Merlin_GAP":
            model = cls(num_diseases=n_labels, pretrained=False)
        else:
            model = cls(num_diseases=n_labels, disease_names=labels, pretrained=False)
    else:
        raise ValueError(f"Unsupported architecture_class '{arch}' in {variant}/config.json")

    model_keys = set(model.state_dict().keys())
    if any(k.startswith("backbone.model.layer.") for k in model_keys) and any(
        k.startswith("backbone.layer.") for k in state_dict
    ):
        state_dict = {
            ("backbone.model.layer." + k[len("backbone.layer.") :] if k.startswith("backbone.layer.") else k): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=strict)
    model.to(device).eval()
    return model, cfg


def list_available_models() -> list[str]:
    """Return canonical published ORACLE-CT variant identifiers across all 4 backbones."""
    return [
        "dinov3-masked-attn",
        "dinov3-masked-attn-scalar",
        "dinov3-unary-attn",
        "dinov3-gap",
        "pillar-masked-attn",
        "pillar-masked-attn-scalar",
        "pillar-unary-attn",
        "pillar-gap",
        "merlin-masked-attn",
        "merlin-unary-attn",
        "merlin-gap",
        "resnet3d-masked-attn",
        "resnet3d-gap",
    ]


def load_pretrained(
    variant: str = "dinov3-masked-attn",
    local_dir: Optional[Union[str, Path]] = None,
    repo_id: str = DEFAULT_HF_REPO,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
    token: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Unified loader matching ct_idp.hub and janus.hub."""
    target: Union[str, Path] = Path(local_dir) if local_dir is not None else repo_id
    return build_and_load_oracle_ct(variant=variant, repo_or_dir=target, device=device, strict=strict, token=token)
