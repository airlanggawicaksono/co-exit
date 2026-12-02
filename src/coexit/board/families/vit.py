"""ViT family adapter: google/vit-base-patch16-224 (12 layers) through the shared vision encoder loader.

transformers ViTModel: layers at ``layers`` (transformers 5.13) or ``encoder.layer`` (5.8 and older), final norm
``layernorm``. A layer is called as ``layer(hidden_states)``. The pooler is not used: the checkpoint is a
classification model, so AutoModel builds the pooler with random weights. torch and transformers are imported
inside functions only.
"""

from __future__ import annotations

from coexit.board.families.vision_encoder import VisionEncoderAdapter


class VitAdapter(VisionEncoderAdapter):
    """ViT behind the exit server (FamilyAdapter)."""

    family = "vit"
    layer_paths = ("layers", "encoder.layer")
    final_norm = "layernorm"
