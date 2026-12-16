# Copyright 2026 LAVSEN DAHAL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Merlin-backbone oracle-ct variants.

Merlin (Blankemeier et al. 2024) is a CLIP-pretrained I3ResNet152 trained on
25 k abdominal CT scans paired with radiology reports. We strip its contrastive
and phenotype heads and keep only the 3D feature trunk, then attach the same
organ-masked attention pooling heads used in the ResNet3D and Pillar-0 models.

Three ablation variants (mirrors resnet3d_oracle_ct.py):
  1. OracleCT_Merlin_GAP              — f4 global average pool (baseline)
  2. OracleCT_Merlin_UnaryAttnPool    — f3+f4 full-volume learned attention
  3. OracleCT_Merlin_MaskedUnaryAttn  — f3+f4 organ-masked learned attention

Key differences vs OracleCT_ResNet3D:
  - Backbone: ResNet152 pretrained on CT (Merlin) instead of ImageNet
  - Checkpoint: loaded from stanfordmimi/Merlin via MERLIN_CKPT_PATH
  - freeze_backbone default: False (fine-tune from CT-pretrained weights)
  - Trunk weights: extracted from encode_image.i3_resnet.* prefix in ckpt

Checkpoint path (set via env var or constructor arg):
  /scratch/railabs/ld258/models/merlin/
      i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt
"""

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch.nn import Parameter

from ..configs.disease_config import get_all_diseases
from ..configs.disease_config_oracle_ct import DISEASE_CONFIGS as ORACLE_SCALAR_CONFIGS
from .dinov3_oracle_ct import (
    get_attention_mask_for_disease,
    to_logit,
    inv_sigmoid_temp,
)
from .resnet3d_oracle_ct import (
    I3ResNetTrunk,
    masked_attention_pool_3d,
    IMN_MEAN,
    IMN_STD,
)

# ---------------------------------------------------------------------------
# Default checkpoint path (override via constructor or env var)
# ---------------------------------------------------------------------------
_DEFAULT_CKPT = (
    "/scratch/railabs/ld258/models/merlin/"
    "i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt"
)

# ResNet152 channel dims (fixed — Merlin only ships ResNet152)
_CH3 = 1024   # layer3 output channels
_CH4 = 2048   # layer4 output channels


# ---------------------------------------------------------------------------
# Trunk builder: load Merlin pretrained weights into I3ResNetTrunk
# ---------------------------------------------------------------------------

def _build_merlin_trunk(
    ckpt_path: str,
    use_checkpoint: bool = True,
) -> I3ResNetTrunk:
    """
    Build an I3ResNetTrunk (ResNet152) and load Merlin CT-pretrained weights.

    The Merlin checkpoint stores the image encoder under:
        encode_image.i3_resnet.*
    We strip that prefix, skip the extra heads (classifier, contrastive_head,
    avgpool, fc), and load the trunk weights with strict=False.
    """
    from torchvision import models as tvm

    # Build trunk from ResNet152 (ImageNet init — will be overwritten)
    r2d = tvm.resnet152(weights=tvm.ResNet152_Weights.IMAGENET1K_V1)
    trunk = I3ResNetTrunk(r2d, use_checkpoint=use_checkpoint)

    # Load Merlin checkpoint
    ckpt = Path(ckpt_path)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Merlin checkpoint not found at {ckpt_path}.\n"
            f"Download with:\n"
            f"  python -c \"from huggingface_hub import hf_hub_download; "
            f"hf_hub_download('stanfordmimi/Merlin', "
            f"'i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt', "
            f"local_dir='/scratch/railabs/ld258/models/merlin')\""
        )

    print(f"  Loading Merlin checkpoint from {ckpt_path} ...")
    state = torch.load(str(ckpt), map_location="cpu")

    # Strip encode_image.i3_resnet. prefix; skip heads
    _SKIP_PREFIXES = ("classifier", "contrastive_head", "avgpool", "fc")
    prefix = "encode_image.i3_resnet."
    trunk_state: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not k.startswith(prefix):
            continue
        new_key = k[len(prefix):]
        if any(new_key.startswith(s) for s in _SKIP_PREFIXES):
            continue
        trunk_state[new_key] = v

    missing, unexpected = trunk.load_state_dict(trunk_state, strict=False)
    n_loaded = len(trunk_state)
    print(f"  Merlin trunk: {n_loaded} keys loaded  |  "
          f"missing={len(missing)}  unexpected={len(unexpected)}")
    if missing:
        print(f"  Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    return trunk


# =============================================================================
# MODEL 1 — GLOBAL AVERAGE POOLING (BASELINE)
# =============================================================================

class OracleCT_Merlin_GAP(nn.Module):
    """
    Merlin I3ResNet152 backbone + 3D Global Average Pooling.

    Baseline ablation: no attention, no masking.
    Uses only f4 (2048-dim) with 3D GAP → per-disease linear head.
    """

    def __init__(
        self,
        num_diseases:    int   = 30,
        freeze_backbone: bool  = False,
        use_checkpoint:  bool  = True,
        merlin_ckpt:     str   = "",
    ):
        super().__init__()
        self.num_diseases    = num_diseases
        self.freeze_backbone = freeze_backbone
        self.hidden_dim      = _CH4   # 2048

        ckpt = merlin_ckpt or os.environ.get("MERLIN_CKPT", _DEFAULT_CKPT)
        self.trunk = _build_merlin_trunk(ckpt, use_checkpoint=use_checkpoint)

        if freeze_backbone:
            for p in self.trunk.parameters():
                p.requires_grad = False
            self.trunk.eval()

        self.head = nn.Linear(self.hidden_dim, num_diseases)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.head.bias, 0.0)

        self.register_buffer("_mean", torch.tensor(IMN_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("_std",  torch.tensor(IMN_STD).view(1, 3, 1, 1, 1))

        print(f"✓ OracleCT_Merlin_GAP: Merlin-I3ResNet152 → f4({_CH4}d) GAP → head")

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / self._std

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.trunk.eval()
        return self

    def forward(self, batch: Dict[str, Any], **kwargs) -> torch.Tensor:
        image = batch["image"]          # [B, 1, D, H, W]
        image_3ch = image.expand(-1, 3, -1, -1, -1).contiguous()
        image_3ch = self._normalize(image_3ch)

        _f3, f4 = self.trunk(image_3ch)
        pooled   = F.adaptive_avg_pool3d(f4, 1).flatten(1)   # [B, 2048]
        return self.head(pooled)


# =============================================================================
# MODEL 2 — FULL-VOLUME LEARNED ATTENTION (no organ mask)
# =============================================================================

class OracleCT_Merlin_UnaryAttnPool(nn.Module):
    """
    Merlin I3ResNet152 + Full-Volume 3D Learned Attention Pooling.

    Each disease has its own Conv3d(C,1,1) scorer applied to both f3 and f4,
    with a learned temperature but NO organ mask constraint.
    Intermediate between GAP and MaskedUnaryAttn.
    """

    def __init__(
        self,
        num_diseases:    int   = 30,
        disease_names:   Optional[List[str]] = None,
        freeze_backbone: bool  = False,
        use_checkpoint:  bool  = True,
        learn_tau:       bool  = True,
        init_tau:        float = 0.7,
        fixed_tau:       float = 1.0,
        merlin_ckpt:     str   = "",
    ):
        super().__init__()
        self.num_diseases    = num_diseases
        self.disease_names   = disease_names or get_all_diseases()[:num_diseases]
        self.learn_tau       = learn_tau
        self.fixed_tau       = fixed_tau
        self.freeze_backbone = freeze_backbone
        self.hidden_dim      = _CH3 + _CH4   # 3072

        ckpt = merlin_ckpt or os.environ.get("MERLIN_CKPT", _DEFAULT_CKPT)
        self.trunk = _build_merlin_trunk(ckpt, use_checkpoint=use_checkpoint)

        if freeze_backbone:
            for p in self.trunk.parameters():
                p.requires_grad = False
            self.trunk.eval()

        self.score_convs_f3 = nn.ModuleDict()
        self.score_convs_f4 = nn.ModuleDict()
        self.heads          = nn.ModuleDict()
        if learn_tau:
            self.temp_logit = nn.ParameterDict()

        for disease in self.disease_names:
            self.score_convs_f3[disease] = nn.Conv3d(_CH3, 1, kernel_size=1, bias=True)
            self.score_convs_f4[disease] = nn.Conv3d(_CH4, 1, kernel_size=1, bias=True)
            self.heads[disease]          = nn.Linear(self.hidden_dim, 1)
            if learn_tau:
                self.temp_logit[disease] = nn.Parameter(
                    torch.tensor(inv_sigmoid_temp(init_tau))
                )

        self.register_buffer("_mean", torch.tensor(IMN_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("_std",  torch.tensor(IMN_STD).view(1, 3, 1, 1, 1))

        print(f"✓ OracleCT_Merlin_UnaryAttnPool: Merlin-I3ResNet152 → "
              f"f3({_CH3})+f4({_CH4})={self.hidden_dim}d full-volume attention")

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / self._std

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.trunk.eval()
        return self

    def forward(self, batch: Dict[str, Any], **kwargs) -> torch.Tensor:
        image  = batch["image"]
        B      = image.size(0)
        device = image.device

        image_3ch = image.expand(-1, 3, -1, -1, -1).contiguous()
        image_3ch = self._normalize(image_3ch)
        f3, f4    = self.trunk(image_3ch)

        ones_f3 = torch.ones(B, 1, *f3.shape[2:], device=device)
        ones_f4 = torch.ones(B, 1, *f4.shape[2:], device=device)

        logits_list = []
        for disease in self.disease_names:
            tau = (0.2 + 1.8 * torch.sigmoid(self.temp_logit[disease])
                   if self.learn_tau else self.fixed_tau)

            p3 = masked_attention_pool_3d(
                f3, ones_f3, self.score_convs_f3[disease],
                tau=tau, bias_in=None, bias_out=None,
            )
            p4 = masked_attention_pool_3d(
                f4, ones_f4, self.score_convs_f4[disease],
                tau=tau, bias_in=None, bias_out=None,
            )
            visual = torch.cat([p3, p4], dim=1)   # [B, 3072]

            logit = self.heads[disease](visual)
            if torch.isnan(logit).any():
                logit = torch.where(torch.isnan(logit), torch.zeros_like(logit), logit)
            logits_list.append(logit)

        return torch.cat(logits_list, dim=1)


# =============================================================================
# MODEL 3 — ORGAN-MASKED ATTENTION (main proposed variant)
# =============================================================================

class OracleCT_Merlin_MaskedUnaryAttn(nn.Module):
    """
    Merlin I3ResNet152 + 3D Organ-Masked Attention Pooling.

    Per-disease organ mask restricts attention to the anatomically relevant
    region. Learnable inside/outside bias priors and temperature.
    Uses f3 (1024) + f4 (2048) = 3072-dim visual features.

    This is the primary proposed variant: CT-foundation-model backbone +
    anatomically grounded pooling.
    """

    def __init__(
        self,
        num_diseases:    int   = 30,
        disease_names:   Optional[List[str]] = None,
        freeze_backbone: bool  = False,
        use_checkpoint:  bool  = True,
        learn_tau:       bool  = True,
        init_tau:        float = 0.7,
        fixed_tau:       float = 1.0,
        use_mask_bias:   bool  = True,
        init_inside:     float = 0.8,
        init_outside:    float = 0.2,
        merlin_ckpt:     str   = "",
    ):
        super().__init__()
        self.num_diseases    = num_diseases
        self.disease_names   = disease_names or get_all_diseases()[:num_diseases]
        self.learn_tau       = learn_tau
        self.fixed_tau       = fixed_tau
        self.use_mask_bias   = use_mask_bias
        self.freeze_backbone = freeze_backbone
        self.hidden_dim      = _CH3 + _CH4   # 3072

        ckpt = merlin_ckpt or os.environ.get("MERLIN_CKPT", _DEFAULT_CKPT)
        self.trunk = _build_merlin_trunk(ckpt, use_checkpoint=use_checkpoint)

        if freeze_backbone:
            for p in self.trunk.parameters():
                p.requires_grad = False
            self.trunk.eval()

        self.score_convs_f3 = nn.ModuleDict()
        self.score_convs_f4 = nn.ModuleDict()
        self.heads          = nn.ModuleDict()

        if use_mask_bias:
            self.inside_logit  = nn.ParameterDict()
            self.outside_logit = nn.ParameterDict()
        if learn_tau:
            self.temp_logit = nn.ParameterDict()

        for disease in self.disease_names:
            self.score_convs_f3[disease] = nn.Conv3d(_CH3, 1, kernel_size=1, bias=True)
            self.score_convs_f4[disease] = nn.Conv3d(_CH4, 1, kernel_size=1, bias=True)
            self.heads[disease]          = nn.Linear(self.hidden_dim, 1)

            if use_mask_bias:
                self.inside_logit[disease]  = nn.Parameter(
                    torch.tensor(to_logit(init_inside))
                )
                self.outside_logit[disease] = nn.Parameter(
                    torch.tensor(to_logit(init_outside))
                )
            if learn_tau:
                self.temp_logit[disease] = nn.Parameter(
                    torch.tensor(inv_sigmoid_temp(init_tau))
                )

        self.register_buffer("_mean", torch.tensor(IMN_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("_std",  torch.tensor(IMN_STD).view(1, 3, 1, 1, 1))

        print(f"✓ OracleCT_Merlin_MaskedUnaryAttn: Merlin-I3ResNet152 → "
              f"f3({_CH3})+f4({_CH4})={self.hidden_dim}d organ-masked attention")

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / self._std

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.trunk.eval()
        return self

    def forward(self, batch: Dict[str, Any], **kwargs) -> torch.Tensor:
        image        = batch["image"]
        masks        = batch["masks"]
        disease_rois = batch.get("disease_rois", [{}] * image.size(0))
        meta         = batch.get("meta",         [{}] * image.size(0))

        B      = image.size(0)
        device = image.device

        image_3ch = image.expand(-1, 3, -1, -1, -1).contiguous()
        image_3ch = self._normalize(image_3ch)
        f3, f4    = self.trunk(image_3ch)

        logits_list = []
        for disease in self.disease_names:
            tau      = (0.2 + 1.8 * torch.sigmoid(self.temp_logit[disease])
                        if self.learn_tau else self.fixed_tau)
            bias_in  = self.inside_logit[disease]  if self.use_mask_bias else None
            bias_out = self.outside_logit[disease] if self.use_mask_bias else None

            attn_mask = get_attention_mask_for_disease(
                disease, masks, disease_rois, meta, device,
                allow_comparative=False,
            )

            p3 = masked_attention_pool_3d(
                f3, attn_mask, self.score_convs_f3[disease],
                tau=tau, bias_in=bias_in, bias_out=bias_out,
            )
            p4 = masked_attention_pool_3d(
                f4, attn_mask, self.score_convs_f4[disease],
                tau=tau, bias_in=bias_in, bias_out=bias_out,
            )
            visual = torch.cat([p3, p4], dim=1)   # [B, 3072]

            logit = self.heads[disease](visual)
            if torch.isnan(logit).any():
                logit = torch.where(torch.isnan(logit), torch.zeros_like(logit), logit)
            logits_list.append(logit)

        return torch.cat(logits_list, dim=1)
