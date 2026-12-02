"""DINOv2 family adapter: facebook/dinov2-base (12 layers) through the shared vision encoder loader.

transformers Dinov2Model: layers at ``encoder.layer``, final norm ``layernorm``, one class token and no register
tokens. A layer is called as ``layer(hidden_states)``. torch and transformers are imported inside functions only.
"""

from __future__ import annotations

from coexit.board.families.vision_encoder import VisionEncoderAdapter


class Dinov2Adapter(VisionEncoderAdapter):
    """DINOv2 behind the exit server (FamilyAdapter)."""

    family = "dinov2"
    layer_paths = ("encoder.layer",)
    final_norm = "layernorm"
