"""Self-contained Pillar-0 MultimodalAtlas wrapper (ECL-2.0, YalaLab).

Supports both:
- `pretrained=False`: 100% offline architecture instantiation from bundled `config.json`
  (used when loading fine-tuned ORACLE-CT `model.safetensors` weights).
- `pretrained=True`: upstream `AutoModel.from_pretrained("YalaLab/Pillar0-AbdomenCT", trust_remote_code=True)`
  (used when training from scratch).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .config_clip_mmatlas import CLIPMultimodalAtlasConfig
from .modeling_clip_mmatlas import CLIPMultimodalAtlas

_BUNDLED_CFG_PATH = Path(__file__).resolve().parent / "config.json"


class MultimodalAtlas(nn.Module):
    """Vision-tower feature & spatial-activation wrapper matching `pillar.models.backbones.mmatlas.MultimodalAtlas`."""

    def __init__(
        self,
        args=None,
        device: str = "cpu",
        model_repo_id: Optional[str] = "YalaLab/Pillar0-AbdomenCT",
        model_revision: Optional[str] = None,
        pretrained: bool = False,
    ):
        super().__init__()
        self.args = args
        self.device = torch.device(device)
        self.model_repo_id = model_repo_id
        self.model_revision = model_revision
        self.pretrained = pretrained

        if pretrained and model_repo_id:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(
                model_repo_id,
                revision=model_revision,
                trust_remote_code=True,
            )
        else:
            cfg_dict = json.loads(_BUNDLED_CFG_PATH.read_text(encoding="utf-8"))
            cfg = CLIPMultimodalAtlasConfig(**{
                k: v for k, v in cfg_dict.items()
                if k not in {"architectures", "auto_map", "model_type", "transformers_version"}
            })
            self.model = CLIPMultimodalAtlas(cfg)

        self.visual = self.model.model.visual if hasattr(self.model.model, "visual") else self.model.model
        self.model.to(self.device)
        self.hidden_dim = getattr(self.visual, "embed_dim", 1152)

    def eval(self):
        super().eval()
        if hasattr(self, "model"):
            self.model.eval()
        return self

    def forward(self, x: torch.Tensor, batch=None) -> dict:
        visual = self.visual
        modality = batch["anatomy"][0] if (batch and "anatomy" in batch) else "abdomen_ct"
        bsz = x.shape[0]
        x, grid_sizes = visual.build_scales({modality: x}, batch)

        modal_config = visual.model_config["modalities"][modality]
        image_size = modal_config["image_size"]
        merge_ratio = modal_config["merge_ratio"]
        local2global = modal_config["local2global"]
        patch_size = modal_config["patch_size"]
        multiscale_layout = visual.prepare_multiscale_layout(
            img_size=image_size,
            merge_ratio=merge_ratio,
            local2global=local2global,
            patch_size=patch_size,
        )
        grid_sizes = [layout["grid_size"] for layout in multiscale_layout]

        multiscale_feats = []
        for level, atlas_model in enumerate(visual.atlas_models):
            is_last = len(x) == 1 or level == len(visual.atlas_models) - 1
            x = atlas_model(
                x,
                grid_sizes=grid_sizes[level:],
                multiscale_layout=multiscale_layout[level:],
                merge_ratio=merge_ratio,
                local2global=local2global,
                modality=modality,
            )
            if not is_last:
                multiscale_feats.append(x[0])
                x = x[1:]
        multiscale_feats.append(x[0])

        feats_for_head = []
        for i, scale_tokens in enumerate(multiscale_feats):
            if math.prod(grid_sizes[i]) > 1 and len(scale_tokens.shape) == 3:
                feats_for_head.append(rearrange(scale_tokens, "(b nw) k c -> b (nw k) c", b=bsz))
            elif len(scale_tokens.shape) == 3 and scale_tokens.shape[0] == bsz:
                feats_for_head.append(scale_tokens)
            else:
                feats_for_head.append(rearrange(scale_tokens, "(b nw) k c -> b (nw k) c", b=bsz))

        if visual.multiscale_feats:
            pooled_parts = [visual.maxpool(scale.transpose(1, 2)).squeeze(2) for scale in feats_for_head]
            pooled_cat = torch.cat(pooled_parts, dim=1)
        else:
            pooled_cat = visual.maxpool(feats_for_head[0].transpose(1, 2)).squeeze(2)

        res = [image_size[i] // patch_size[i] for i in range(3)]
        outs = []
        for idx, layout in enumerate(multiscale_layout):
            scale = feats_for_head[idx]
            m0, m1, m2 = layout["window_dims"]
            g0, g1, g2 = layout["grid_size"]
            scale = rearrange(
                scale,
                "b (g2 g0 g1 m2 m0 m1) c -> b c (g2 m2) (g0 m0) (g1 m1)",
                g2=g2, g1=g1, g0=g0, m2=m2, m1=m1, m0=m0,
            )
            outs.append(F.interpolate(scale, size=res, mode="nearest"))

        return {
            "activ": torch.cat(outs, dim=1),
            "pooled": F.normalize(pooled_cat, dim=-1),
        }
