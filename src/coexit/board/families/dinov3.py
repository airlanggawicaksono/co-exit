"""DINOv3 family adapter: facebook/dinov3-vitb16-pretrain-lvd1689m (12 layers) through the shared loader.

transformers DINOv3ViTModel: layers at ``model.layer`` (transformers 5.x) or ``layer`` (older), final norm
``norm``. The class token is token 0, followed by the register tokens and the patches. Every layer takes the
rotary position embeddings of the image: ``layer(hidden_states, position_embeddings=(cos, sin))`` with
``(cos, sin) = model.rope_embeddings(pixel_values)``, computed once per request with the embeddings. The pixels
are already in the dtype of the model weights (begin and make_inputs copy them so), as the model forward requires.
torch and transformers are imported inside functions only.
"""

from __future__ import annotations

from typing import Any

from coexit.board.families.vision_encoder import VisionEncoderAdapter, find_attribute


class Dinov3Adapter(VisionEncoderAdapter):
    """DINOv3 behind the exit server (FamilyAdapter)."""

    family = "dinov3"
    layer_paths = ("model.layer", "layer", "encoder.layer")
    final_norm = "norm"

    def _layer_kwargs(self, pixels: Any) -> dict[str, Any]:
        """Return the rotary position embeddings (cos, sin) of the image, passed to every layer."""
        return {"position_embeddings": find_attribute(self._model, ("rope_embeddings",))(pixels)}
