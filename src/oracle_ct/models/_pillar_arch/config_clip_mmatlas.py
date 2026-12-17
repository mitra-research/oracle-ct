import json
from transformers import PretrainedConfig


class CLIPMultimodalAtlasConfig(PretrainedConfig):
    model_type = "clip_multimodal_atlas"

    def __init__(
        self,
        clip_config=None,
        embed_dim=1152,
        vision_cfg=None,
        text_cfg=None,
        model_kwargs=None,
        **kwargs,
    ):
        if clip_config is not None:
            with open(clip_config, "r") as f:
                cfg = json.load(f)
            embed_dim = cfg.get("embed_dim", embed_dim)
            vision_cfg = cfg.get("vision_cfg", vision_cfg)
            text_cfg = cfg.get("text_cfg", text_cfg)
        self.embed_dim = embed_dim
        self.vision_cfg = vision_cfg if vision_cfg is not None else {}
        self.text_cfg = text_cfg if text_cfg is not None else {}
        self.model_kwargs = model_kwargs if model_kwargs is not None else {}
        super().__init__(**kwargs)
