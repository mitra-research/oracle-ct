"""
ORACLE-CT: Organ-Routed Attention for 3D CT Disease Classification.

Provides 13 pretrained variants across four 3D and 2.5D CT backbones:
  - Pillar-0 (`384^3`, 11-window): `pillar-masked-attn-scalar`, `pillar-masked-attn`, `pillar-unary-attn`, `pillar-gap`
  - DINOv3 (`ViT-B/16`, 2.5D): `dinov3-masked-attn`, `dinov3-masked-attn-scalar`, `dinov3-unary-attn`, `dinov3-gap`
  - Merlin-I3D (`I3ResNet152`): `merlin-masked-attn`, `merlin-unary-attn`, `merlin-gap`
  - ResNet3D (`I3ResNet152`): `resnet3d-masked-attn`, `resnet3d-gap`
"""

from .hub import (
    DEFAULT_HF_REPO,
    build_and_load_oracle_ct,
    list_available_models,
    load_oracle_ct_safetensors,
    load_pretrained,
)
from .single_scan import predict_single_ct

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DEFAULT_HF_REPO",
    "build_and_load_oracle_ct",
    "list_available_models",
    "load_oracle_ct_safetensors",
    "load_pretrained",
    "predict_single_ct",
]
