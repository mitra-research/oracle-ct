from transformers import PreTrainedModel
from .config_clip_mmatlas import CLIPMultimodalAtlasConfig
from .modeling_clip import CustomTextCLIP


class CLIPMultimodalAtlas(PreTrainedModel):
    config_class = CLIPMultimodalAtlasConfig
    base_model_prefix = "clip_multimodal_atlas"

    def __init__(self, config: CLIPMultimodalAtlasConfig):
        super().__init__(config)

        self.model = CustomTextCLIP(
            embed_dim=config.embed_dim,
            vision_cfg=config.vision_cfg,
            text_cfg=config.text_cfg,
            **config.model_kwargs
        )
    
    def forward(self, image=None, text=None, info=None, batch=None):
        """
        Forward pass for the CLIP multimodal atlas model.

        Args:
            image: Input image tensor.
            text: Input text tensor.
            info: Additional information (not used in this implementation).
            batch: Batch information (not used in this implementation).

        Returns:
            A dictionary containing the image and text embeddings.
        """
        return self.model(image=image, text=text, info=info, batch=batch)


    def extract_vision_feats(self, image=None, info=None, batch=None):
        """
        Extract vision features from the model.

        Args:
            image: Input image tensor.
            info: Additional information (not used in this implementation).
            batch: Batch information (not used in this implementation).

        Returns:
            The vision features extracted from the input image.
        """
        return self.model.encode_image(image=image, normalize=True, info=info)
    
    def load_state_dict(self, state_dict, strict=True):
        """
        Load the state dictionary into the model.

        Args:
            state_dict: The state dictionary to load.
            strict: Whether to enforce that the keys in the state_dict match the model's keys.

        Returns:
            None
        """
        return self.model.load_state_dict(state_dict, strict=strict)