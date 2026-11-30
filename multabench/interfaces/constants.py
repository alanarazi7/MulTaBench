"""The interfaces, by the name of their cached embeddings, and the model each one embeds with."""
from enum import StrEnum

from multabench.encoders.constants import Encoder
from multabench.encoders.dino.constants import DINOV3_LARGE, DINOV3_SMALL
from multabench.encoders.e5.constants import E5_LARGE_V2, E5_SMALL_V2
from multabench.interfaces.case.constants import CASE_MODEL
from multabench.interfaces.tile.constants import LLAMA_3_1_8B


class Interface(StrEnum):
    TILE = "tile"
    CASE = "case"


INTERFACES = {
    Interface.TILE: Encoder(encoder_name=LLAMA_3_1_8B, tune_encoder=False),
    # Not fine-tuned, but cached per fold like the tuned encoders, as its context is the fold's training rows.
    Interface.CASE: Encoder(encoder_name=CASE_MODEL, tune_encoder=True),
}


class MMViewCache(StrEnum):
    """MMView's caches (interfaces/mmview.py): an encoder's last layers, frozen, once per dataset, (inputs, layers,
    hidden); and its 8 LoRA copies, tuned per fold, (inputs, 8, hidden)."""
    E5_SMALL_LAYERS = "e5-small-layers"
    E5_LARGE_LAYERS = "e5-large-layers"
    DINO_SMALL_LAYERS = "dino-small-layers"
    DINO_LARGE_LAYERS = "dino-large-layers"
    E5_SMALL_MMVIEW = "e5-small-mmview"
    E5_LARGE_MMVIEW = "e5-large-mmview"
    DINO_SMALL_MMVIEW = "dino-small-mmview"
    DINO_LARGE_MMVIEW = "dino-large-mmview"


_MODELS = {"e5-small": E5_SMALL_V2, "e5-large": E5_LARGE_V2, "dino-small": DINOV3_SMALL, "dino-large": DINOV3_LARGE}
MMVIEW_CACHES = {cache: Encoder(_MODELS[cache.rsplit("-", 1)[0]], tune_encoder=cache.endswith("-mmview"))
                 for cache in MMViewCache}
MMVIEW_TEXT = tuple(cache for cache in MMViewCache if cache.startswith("e5-"))
# The hidden states a layer cache holds, in view order (0 being the embeddings): the last 8 of E5, the last 2 of DINO,
# pooled as their frozen caches: E5's L2-normalized mean, DINO's CLS token after its final norm.
MMVIEW_LAYERS = {MMViewCache.E5_SMALL_LAYERS: tuple(range(12, 4, -1)),
                 MMViewCache.E5_LARGE_LAYERS: tuple(range(24, 16, -1)),
                 MMViewCache.DINO_SMALL_LAYERS: (12, 11), MMViewCache.DINO_LARGE_LAYERS: (24, 23)}
