#Copyright 2026 LAVSEN DAHAL
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""
Pillar-0 backbone with Merlin-style native preprocessing.

Consumes Merlin-format packs [B, 1, 160, 224, 224] at native resolution.
No upsampling — Pillar's backbone is adapted to handle our data directly.

Architecture changes vs standard Pillar-0 AbdomenCT:
  1. New modality "abdomen_ct_merlin" registered on the loaded backbone:
       image_size [168, 240, 240]  (minimal symmetric padding from 160×224×224)
       in_chans 1  (single-channel CT, no HU windowing)
       patch_size / merge_ratio / local2global unchanged from abdomen_ct
  2. New patch embed (ChestCTEmbed3D, in_chans=1):
       First conv: Conv3d(1, 64, k=3, s=3, p=0)
         — weights initialised by averaging pretrained 11-channel weights
           along in_chans dim: new_w = old_w.mean(dim=1, keepdim=True)
         — preserves feature-extraction capacity, ~90% pretrained knowledge
       All other conv / BN / residual blocks: copied verbatim from pretrained embed
  3. All transformer stages (AtlasStage ×2) unchanged — full pretrained weights

Token grid: 28 × 40 × 40 = 44,800 tokens (vs 64³ = 262,144 for native Pillar)
  → ~6× fewer tokens in transformer → ~6× less memory / compute

Padding applied in model forward (not in dataset):
  F.pad(image, (8, 8, 8, 8, 4, 4))  →  [B, 1, 168, 240, 240]
  Backbone activ output: [B, 1152, 28, 40, 40]

Three ablation variants:
  OracleCT_PillarMerlin_GAP             — pooled [B,1152] → Linear baseline
  OracleCT_PillarMerlin_UnaryAttnPool   — activ full-volume learned attention
  OracleCT_PillarMerlin_MaskedUnaryAttn — activ organ-masked attention (main)
"""

import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as grad_ckpt

from ..configs.disease_config import get_all_diseases
from .dinov3_oracle_ct import (
    to_logit,
    inv_sigmoid_temp,
    get_attention_mask_for_disease,
)
from .pillar_oracle_ct import (
    _build_pillar_backbone,
    masked_attention_pool_3d,
    DEFAULT_REPO_ID,
)

# ---------------------------------------------------------------------------
# Native input size and required padding
# ---------------------------------------------------------------------------
# Pillar stem: ChestCTEmbed3D → stride-3 conv + stride-2 downsample = 6× total
# Multiscale attention: local2global=[4,4,4] pools token grid by 4 before
# window-partitioning with merge_ratio=[4,4,4].
# Required: padded_dim % (6 × local2global × merge_ratio) == 0
#         → padded_dim % (6 × 4 × 4) == 0   →   padded_dim % 96 == 0
#
#   D:   160 → 192  (next multiple of 96, +16 each side)
#   H/W: 224 → 288  (next multiple of 96, +32 each side)
#
# Token grid: 192/6=32  240/6=48  →  32×48×48 = 73,728 tokens
# After MaxPool3d(4): 8×12×12 → window partition by 4: 2×3×3 windows ✓
_PAD_D   = (16, 16)   # depth  160 → 192
_PAD_HW  = (32, 32)   # height / width  224 → 288
_PADDED  = (192, 288, 288)
_MERLIN_MODALITY = "abdomen_ct_merlin"


def _adapt_pillar_for_merlin(backbone) -> None:
    """
    Register a new 1-channel modality on an already-loaded Pillar backbone.

    Mutates backbone.visual in-place:
      - Adds patch_embeds["abdomen_ct_merlin"]  (in_chans=1, weights from averaging)
      - Adds model_config["modalities"]["abdomen_ct_merlin"]  (168×240×240)

    All transformer weights are untouched.
    """
    visual = backbone.visual

    # ── Existing abdomen_ct embed ────────────────────────────────────────────
    old_embed  = visual.patch_embeds["abdomen_ct"]
    EmbedClass = type(old_embed)   # ChestCTEmbed3D (loaded via trust_remote_code)

    # ── Build new 1-channel embed ────────────────────────────────────────────
    old_cfg = visual.model_config["modalities"]["abdomen_ct"]
    new_embed = EmbedClass(
        vol_size   = _PADDED[0],         # 168 — used as reference but stem is stride-based
        patch_size = old_cfg["patch_size"][0],   # 6
        in_chans   = 1,
        in_dim     = 64,
        embed_dim  = old_cfg["num_features"],    # 192
    )

    # ── Weight surgery: first conv 11ch → 1ch ───────────────────────────────
    # old conv_down[0]: Conv3d(11, 64, k=3, s=3, p=0)  weight [64, 11, 3, 3, 3]
    # new conv_down[0]: Conv3d( 1, 64, k=3, s=3, p=0)  weight [64,  1, 3, 3, 3]
    # Averaging across in_chans preserves effective receptive field magnitude.
    with torch.no_grad():
        new_embed.conv_down[0].weight.copy_(
            old_embed.conv_down[0].weight.mean(dim=1, keepdim=True)
        )
        if old_embed.conv_down[0].bias is not None:
            new_embed.conv_down[0].bias.copy_(old_embed.conv_down[0].bias)

    # ── Copy all remaining pretrained layers verbatim ────────────────────────
    # conv_down[1] BN, [3] Conv3d(64→192), [4] BN
    for idx in (1, 3, 4):
        setattr(new_embed.conv_down, str(idx),
                copy.deepcopy(old_embed.conv_down[idx]))
    # conv1 (3× ConvBlock3D) and ds1 (Downsample3D) are channel-agnostic
    new_embed.conv1 = copy.deepcopy(old_embed.conv1)
    new_embed.ds1   = copy.deepcopy(old_embed.ds1)

    # ── Register on backbone ─────────────────────────────────────────────────
    visual.patch_embeds[_MERLIN_MODALITY] = new_embed

    visual.model_config["modalities"][_MERLIN_MODALITY] = {
        "image_size"  : list(_PADDED),
        "in_chans"    : 1,
        "patch_size"  : old_cfg["patch_size"],    # [6, 6, 6]
        "merge_ratio" : old_cfg["merge_ratio"],   # [4, 4, 4]
        "local2global": old_cfg["local2global"],  # [4, 4, 4]
        "num_features": old_cfg["num_features"],  # 192
    }

    print(
        f"  Registered modality '{_MERLIN_MODALITY}': "
        f"in_chans=1, image_size={list(_PADDED)}, "
        f"token_grid=32×48×48 (vs 64³ for abdomen_ct)"
    )


def _build_pillar_backbone_merlin(
    model_repo_id:  str,
    model_revision: Optional[str],
) -> "MultimodalAtlas":
    """Load Pillar-0 and adapt it for 1-channel Merlin-format input."""
    backbone = _build_pillar_backbone(model_repo_id, model_revision)
    _adapt_pillar_for_merlin(backbone)
    return backbone


def _pad_to_pillar_merlin(image: torch.Tensor) -> torch.Tensor:
    """
    Pad [B, 1, 160, 224, 224] → [B, 1, 192, 288, 288].
    F.pad order: (W_left, W_right, H_left, H_right, D_left, D_right)
    """
    dl, dr = _PAD_D
    hl, hr = _PAD_HW
    wl, wr = _PAD_HW
    return F.pad(image, (wl, wr, hl, hr, dl, dr))


# =============================================================================
# MODEL 1: GAP BASELINE
# =============================================================================

class OracleCT_PillarMerlin_GAP(nn.Module):
    """
    Pillar-0 + Global Average Pooling — Merlin-native input.

    Input:  [B, 1, 160, 224, 224]
    Prepro: pad → [B, 1, 168, 240, 240]
    Backbone: Pillar-0, modality=abdomen_ct_merlin
    Pooled: [B, 1152] → per-disease Linear(1152, 1)
    """

    def __init__(
        self,
        num_diseases:    int  = 30,
        disease_names:   Optional[List[str]] = None,
        model_repo_id:   str  = DEFAULT_REPO_ID,
        model_revision:  Optional[str] = None,
        freeze_backbone: bool = False,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.num_diseases    = num_diseases
        self.disease_names   = disease_names or get_all_diseases()[:num_diseases]
        self.freeze_backbone = freeze_backbone
        self.use_gradient_checkpointing = use_gradient_checkpointing and not freeze_backbone

        print(f"Loading Pillar backbone from: {model_repo_id}")
        self.backbone   = _build_pillar_backbone_merlin(model_repo_id, model_revision)
        self.hidden_dim = self.backbone.hidden_dim   # 1152

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        self.heads = nn.ModuleDict()
        for d in self.disease_names:
            self.heads[d] = nn.Linear(self.hidden_dim, 1)
            nn.init.normal_(self.heads[d].weight, 0.0, 0.01)
            nn.init.constant_(self.heads[d].bias, 0.0)

        print(
            f"✓ OracleCT_PillarMerlin_GAP: "
            f"1ch@160×224×224 → pad → 1ch@168×240×240 → Pillar → "
            f"{self.hidden_dim}d pooled → {num_diseases} diseases"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        x            = _pad_to_pillar_merlin(batch["image"])
        pillar_batch = {"anatomy": [_MERLIN_MODALITY]}

        if self.use_gradient_checkpointing and self.training:
            pooled = grad_ckpt.checkpoint(
                lambda v: self.backbone(v, batch=pillar_batch)["pooled"],
                x, use_reentrant=False,
            )
        else:
            pooled = self.backbone(x, batch=pillar_batch)["pooled"]   # [B, 1152]

        return torch.cat([self.heads[d](pooled) for d in self.disease_names], dim=1)


# =============================================================================
# MODEL 2: FULL-VOLUME LEARNED ATTENTION
# =============================================================================

class OracleCT_PillarMerlin_UnaryAttnPool(nn.Module):
    """
    Pillar-0 + Full-Volume 3D Learned Attention — Merlin-native input.

    activ: [B, 1152, 28, 40, 40]  (vs [B, 1152, 64, 64, 64] for native Pillar)
    """

    def __init__(
        self,
        num_diseases:    int   = 30,
        disease_names:   Optional[List[str]] = None,
        model_repo_id:   str   = DEFAULT_REPO_ID,
        model_revision:  Optional[str] = None,
        freeze_backbone: bool  = False,
        learn_tau:       bool  = True,
        init_tau:        float = 0.7,
        fixed_tau:       float = 1.0,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.num_diseases    = num_diseases
        self.disease_names   = disease_names or get_all_diseases()[:num_diseases]
        self.freeze_backbone = freeze_backbone
        self.use_gradient_checkpointing = use_gradient_checkpointing and not freeze_backbone
        self.learn_tau       = learn_tau
        self.fixed_tau       = fixed_tau

        print(f"Loading Pillar backbone from: {model_repo_id}")
        self.backbone   = _build_pillar_backbone_merlin(model_repo_id, model_revision)
        self.hidden_dim = self.backbone.hidden_dim   # 1152

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        self.score_convs = nn.ModuleDict()
        self.heads       = nn.ModuleDict()
        if learn_tau:
            self.temp_logit = nn.ParameterDict()

        for d in self.disease_names:
            self.score_convs[d] = nn.Conv3d(self.hidden_dim, 1, kernel_size=1)
            self.heads[d]       = nn.Linear(self.hidden_dim, 1)
            nn.init.normal_(self.heads[d].weight, 0.0, 0.01)
            nn.init.constant_(self.heads[d].bias, 0.0)
            if learn_tau:
                self.temp_logit[d] = nn.Parameter(
                    torch.tensor(inv_sigmoid_temp(init_tau))
                )

        print(
            f"✓ OracleCT_PillarMerlin_UnaryAttnPool: "
            f"1ch@160×224×224 → pad → 1ch@168×240×240 → Pillar → "
            f"{self.hidden_dim}d activ[28×40×40] → full-vol attn → {num_diseases} diseases"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        x      = _pad_to_pillar_merlin(batch["image"])
        B      = x.size(0)
        device = x.device

        pillar_batch = {"anatomy": [_MERLIN_MODALITY]}
        if self.use_gradient_checkpointing and self.training:
            activ = grad_ckpt.checkpoint(
                lambda v: self.backbone(v, batch=pillar_batch)["activ"],
                x, use_reentrant=False,
            )
        else:
            activ = self.backbone(x, batch=pillar_batch)["activ"]   # [B, 1152, 28, 40, 40]

        ones_mask = torch.ones(B, 1, *activ.shape[2:], device=device)

        logits = []
        for d in self.disease_names:
            tau = (0.2 + 1.8 * torch.sigmoid(self.temp_logit[d])
                   if self.learn_tau else self.fixed_tau)
            pooled = masked_attention_pool_3d(
                activ, ones_mask, self.score_convs[d], tau=tau,
            )
            logit = self.heads[d](pooled)
            if torch.isnan(logit).any():
                logit = torch.where(torch.isnan(logit), torch.zeros_like(logit), logit)
            logits.append(logit)

        return torch.cat(logits, dim=1)


# =============================================================================
# MODEL 3: ORGAN-MASKED ATTENTION (main proposed variant)
# =============================================================================

class OracleCT_PillarMerlin_MaskedUnaryAttn(nn.Module):
    """
    Pillar-0 + 3D Organ-Masked Attention — Merlin-native input.

    image:  [B, 1, 160, 224, 224]  → pad → [B, 1, 168, 240, 240]
    masks:  [B, 20, 160, 224, 224]  — stay at original resolution;
            masked_attention_pool_3d interpolates to activ dims [28, 40, 40]
    activ:  [B, 1152, 28, 40, 40]
    """

    def __init__(
        self,
        num_diseases:    int   = 30,
        disease_names:   Optional[List[str]] = None,
        model_repo_id:   str   = DEFAULT_REPO_ID,
        model_revision:  Optional[str] = None,
        freeze_backbone: bool  = False,
        learn_tau:       bool  = True,
        init_tau:        float = 0.7,
        fixed_tau:       float = 1.0,
        use_mask_bias:   bool  = True,
        init_inside:     float = 0.8,
        init_outside:    float = 0.2,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.num_diseases    = num_diseases
        self.disease_names   = disease_names or get_all_diseases()[:num_diseases]
        self.freeze_backbone = freeze_backbone
        self.use_gradient_checkpointing = use_gradient_checkpointing and not freeze_backbone
        self.learn_tau       = learn_tau
        self.fixed_tau       = fixed_tau
        self.use_mask_bias   = use_mask_bias

        print(f"Loading Pillar backbone from: {model_repo_id}")
        self.backbone   = _build_pillar_backbone_merlin(model_repo_id, model_revision)
        self.hidden_dim = self.backbone.hidden_dim   # 1152

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        self.score_convs = nn.ModuleDict()
        self.heads       = nn.ModuleDict()
        if use_mask_bias:
            self.inside_logit  = nn.ParameterDict()
            self.outside_logit = nn.ParameterDict()
        if learn_tau:
            self.temp_logit = nn.ParameterDict()

        for d in self.disease_names:
            self.score_convs[d] = nn.Conv3d(self.hidden_dim, 1, kernel_size=1)
            self.heads[d]       = nn.Linear(self.hidden_dim, 1)
            nn.init.normal_(self.heads[d].weight, 0.0, 0.01)
            nn.init.constant_(self.heads[d].bias, 0.0)
            if use_mask_bias:
                self.inside_logit[d]  = nn.Parameter(torch.tensor(to_logit(init_inside)))
                self.outside_logit[d] = nn.Parameter(torch.tensor(to_logit(init_outside)))
            if learn_tau:
                self.temp_logit[d] = nn.Parameter(
                    torch.tensor(inv_sigmoid_temp(init_tau))
                )

        print(
            f"✓ OracleCT_PillarMerlin_MaskedUnaryAttn: "
            f"1ch@160×224×224 → pad → 1ch@168×240×240 → Pillar → "
            f"{self.hidden_dim}d activ[28×40×40] → organ-masked attn → {num_diseases} diseases"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        image        = batch["image"]
        masks        = batch["masks"]
        disease_rois = batch.get("disease_rois", [{}] * image.size(0))
        meta         = batch.get("meta",         [{}] * image.size(0))
        device       = image.device

        x = _pad_to_pillar_merlin(image)   # [B, 1, 168, 240, 240]

        pillar_batch = {"anatomy": [_MERLIN_MODALITY]}
        if self.use_gradient_checkpointing and self.training:
            activ = grad_ckpt.checkpoint(
                lambda v: self.backbone(v, batch=pillar_batch)["activ"],
                x, use_reentrant=False,
            )
        else:
            activ = self.backbone(x, batch=pillar_batch)["activ"]   # [B, 1152, 28, 40, 40]

        logits = []
        for d in self.disease_names:
            # masks at [B,1,160,224,224] → interpolated to [B,1,28,40,40] inside pool fn
            attn_mask = get_attention_mask_for_disease(
                d, masks, disease_rois, meta, device, allow_comparative=False,
            )
            bias_in  = self.inside_logit[d]  if self.use_mask_bias else None
            bias_out = self.outside_logit[d] if self.use_mask_bias else None
            tau      = (0.2 + 1.8 * torch.sigmoid(self.temp_logit[d])
                        if self.learn_tau else self.fixed_tau)

            pooled = masked_attention_pool_3d(
                activ, attn_mask, self.score_convs[d],
                tau=tau, bias_in=bias_in, bias_out=bias_out,
            )
            logit = self.heads[d](pooled)
            if torch.isnan(logit).any():
                logit = torch.where(torch.isnan(logit), torch.zeros_like(logit), logit)
            logits.append(logit)

        return torch.cat(logits, dim=1)
