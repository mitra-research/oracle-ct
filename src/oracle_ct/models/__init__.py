"""ORACLE-CT Multi-Backbone Organ-Routed Attention Models."""

from .dinov3_oracle_ct import (
    OracleCT_DINOv3_GAP,
    OracleCT_DINOv3_UnaryAttnPool,
    OracleCT_DINOv3_MaskedUnaryAttn,
    OracleCT_DINOv3_MaskedUnaryAttnScalar,
    build_model_from_config,
)

from .resnet3d_oracle_ct import (
    OracleCT_ResNet3D_GAP,
    OracleCT_ResNet3D_UnaryAttnPool,
    OracleCT_ResNet3D_MaskedUnaryAttn,
    OracleCT_ResNet3D_MaskedUnaryAttnScalar,
)

from .pillar_oracle_ct import (
    OracleCT_Pillar_GAP,
    OracleCT_Pillar_UnaryAttnPool,
    OracleCT_Pillar_MaskedAttn,
    OracleCT_Pillar_MaskedAttnScalar,
)

from .merlin_oracle_ct import (
    OracleCT_Merlin_GAP,
    OracleCT_Merlin_UnaryAttnPool,
    OracleCT_Merlin_MaskedUnaryAttn,
)

__all__ = [
    "OracleCT_DINOv3_GAP",
    "OracleCT_DINOv3_UnaryAttnPool",
    "OracleCT_DINOv3_MaskedUnaryAttn",
    "OracleCT_DINOv3_MaskedUnaryAttnScalar",
    "build_model_from_config",
    "OracleCT_ResNet3D_GAP",
    "OracleCT_ResNet3D_UnaryAttnPool",
    "OracleCT_ResNet3D_MaskedUnaryAttn",
    "OracleCT_ResNet3D_MaskedUnaryAttnScalar",
    "OracleCT_Pillar_GAP",
    "OracleCT_Pillar_UnaryAttnPool",
    "OracleCT_Pillar_MaskedAttn",
    "OracleCT_Pillar_MaskedAttnScalar",
    "OracleCT_Merlin_GAP",
    "OracleCT_Merlin_UnaryAttnPool",
    "OracleCT_Merlin_MaskedUnaryAttn",
]
