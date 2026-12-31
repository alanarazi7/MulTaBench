"""The text and image encoders a run can choose, and the model each one uses."""
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from typing import NamedTuple

from multabench.encoders.dino.constants import DINOV3_LARGE, DINOV3_SMALL
from multabench.encoders.e5.constants import E5_LARGE_V2, E5_SMALL_V2

TF_IDF = "tf-idf"  # skrub StringEncoder (TF-IDF + TruncatedSVD), CPU-only


class Encoder(NamedTuple):
    encoder_name: str
    tune_encoder: bool


# TODO: LightTAR-MMView (the -lighttar-023 encoders under MMView) is tentative, pending confirmation by Yandex Research,
# MMView's authors: don't upload its results without their consent. If they agree, link both papers and logos:
# LightTAR (https://arxiv.org/abs/2611.17600, technion.svg) and MMView (https://arxiv.org/abs/2612.40043, yandex.png).
class TextEncoder(StrEnum):
    TFIDF = "tfidf"
    E5_SMALL = "e5-small"
    E5_SMALL_TAR = "e5-small-tar"
    E5_LARGE = "e5-large"
    E5_LARGE_TAR = "e5-large-tar"
    E5_SMALL_LIGHTTAR_LEGACY = "e5-small-lighttar-legacy"
    E5_LARGE_LIGHTTAR_LEGACY = "e5-large-lighttar-legacy"
    E5_SMALL_LIGHTTAR_020 = "e5-small-lighttar-020"
    E5_SMALL_LIGHTTAR = "e5-small-lighttar"
    E5_LARGE_LIGHTTAR = "e5-large-lighttar"
    E5_SMALL_LIGHTTAR_023 = "e5-small-lighttar-023"
    E5_LARGE_LIGHTTAR_023 = "e5-large-lighttar-023"


class ImageEncoder(StrEnum):
    DINO_SMALL = "dino-small"
    DINO_SMALL_TAR = "dino-small-tar"
    DINO_LARGE = "dino-large"
    DINO_LARGE_TAR = "dino-large-tar"
    DINO_SMALL_LIGHTTAR_LEGACY = "dino-small-lighttar-legacy"
    DINO_LARGE_LIGHTTAR_LEGACY = "dino-large-lighttar-legacy"
    DINO_SMALL_LIGHTTAR_020 = "dino-small-lighttar-020"
    DINO_SMALL_LIGHTTAR = "dino-small-lighttar"
    DINO_LARGE_LIGHTTAR = "dino-large-lighttar"
    DINO_SMALL_LIGHTTAR_023 = "dino-small-lighttar-023"
    DINO_LARGE_LIGHTTAR_023 = "dino-large-lighttar-023"


DEFAULT_TEXT_ENCODER = TextEncoder.E5_SMALL
DEFAULT_IMAGE_ENCODER = ImageEncoder.DINO_SMALL

TEXT_ENCODERS = {
    TextEncoder.TFIDF: Encoder(encoder_name=TF_IDF, tune_encoder=False),
    TextEncoder.E5_SMALL: Encoder(encoder_name=E5_SMALL_V2, tune_encoder=False),
    TextEncoder.E5_SMALL_TAR: Encoder(encoder_name=E5_SMALL_V2, tune_encoder=True),
    TextEncoder.E5_LARGE: Encoder(encoder_name=E5_LARGE_V2, tune_encoder=False),
    TextEncoder.E5_LARGE_TAR: Encoder(encoder_name=E5_LARGE_V2, tune_encoder=True),
    TextEncoder.E5_SMALL_LIGHTTAR_LEGACY: Encoder(encoder_name=E5_SMALL_V2, tune_encoder=False),
    TextEncoder.E5_LARGE_LIGHTTAR_LEGACY: Encoder(encoder_name=E5_LARGE_V2, tune_encoder=False),
    # Not fine-tuned, but cached per fold like the tuned encoders, as LightTAR fits the fold's training rows and target.
    TextEncoder.E5_SMALL_LIGHTTAR_020: Encoder(encoder_name=E5_SMALL_V2, tune_encoder=True),
    TextEncoder.E5_SMALL_LIGHTTAR: Encoder(encoder_name=E5_SMALL_V2, tune_encoder=True),
    TextEncoder.E5_LARGE_LIGHTTAR: Encoder(encoder_name=E5_LARGE_V2, tune_encoder=True),
    TextEncoder.E5_SMALL_LIGHTTAR_023: Encoder(encoder_name=E5_SMALL_V2, tune_encoder=True),
    TextEncoder.E5_LARGE_LIGHTTAR_023: Encoder(encoder_name=E5_LARGE_V2, tune_encoder=True),
}
# Legacy LightTAR reads the last layer from its frozen encoder's cache; its own cache has only the middle layer.
LEGACY_LAST_LAYER = {TextEncoder.E5_SMALL_LIGHTTAR_LEGACY: TextEncoder.E5_SMALL,
                     TextEncoder.E5_LARGE_LIGHTTAR_LEGACY: TextEncoder.E5_LARGE}

IMAGE_ENCODERS = {
    ImageEncoder.DINO_SMALL: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=False),
    ImageEncoder.DINO_SMALL_TAR: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=True),
    ImageEncoder.DINO_LARGE: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=False),
    ImageEncoder.DINO_LARGE_TAR: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=True),
    ImageEncoder.DINO_SMALL_LIGHTTAR_LEGACY: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=False),
    ImageEncoder.DINO_LARGE_LIGHTTAR_LEGACY: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=False),
    ImageEncoder.DINO_SMALL_LIGHTTAR_020: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=True),
    ImageEncoder.DINO_SMALL_LIGHTTAR: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=True),
    ImageEncoder.DINO_LARGE_LIGHTTAR: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=True),
    ImageEncoder.DINO_SMALL_LIGHTTAR_023: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=True),
    ImageEncoder.DINO_LARGE_LIGHTTAR_023: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=True),
}
# DINO's frozen cache has its last layer after the final norm, so legacy LightTAR's image cache has both its layers.
LEGACY_IMAGE_ENCODERS = (ImageEncoder.DINO_SMALL_LIGHTTAR_LEGACY, ImageEncoder.DINO_LARGE_LIGHTTAR_LEGACY)
# LightTAR 0.2 fits text and image columns separately, so each kind is its own encoder: -lighttar runs 0.2.2 with its
# gate, on the small or the large encoders (it reads layers by relative depth), -lighttar-023 0.2.3 without one, and
# -lighttar-020 0.2.0 without one.
GATED_LIGHTTAR_ENCODERS = (TextEncoder.E5_SMALL_LIGHTTAR, ImageEncoder.DINO_SMALL_LIGHTTAR,
                           TextEncoder.E5_LARGE_LIGHTTAR, ImageEncoder.DINO_LARGE_LIGHTTAR)
# Each LightTAR 0.2 encoder's release and the extra that installs it.
LIGHTTAR_RELEASES = {**{encoder: ("0.2.2", "lighttar") for encoder in GATED_LIGHTTAR_ENCODERS},
                     TextEncoder.E5_SMALL_LIGHTTAR_023: ("0.2.3", "lighttar-023"),
                     ImageEncoder.DINO_SMALL_LIGHTTAR_023: ("0.2.3", "lighttar-023"),
                     TextEncoder.E5_LARGE_LIGHTTAR_023: ("0.2.3", "lighttar-023"),
                     ImageEncoder.DINO_LARGE_LIGHTTAR_023: ("0.2.3", "lighttar-023"),
                     TextEncoder.E5_SMALL_LIGHTTAR_020: ("0.2.0", "lighttar-020"),
                     ImageEncoder.DINO_SMALL_LIGHTTAR_020: ("0.2.0", "lighttar-020")}
LIGHTTAR_ENCODERS = tuple(LIGHTTAR_RELEASES)


def require_lighttar(expected: str, extra: str):
    """LIGHTTAR_RELEASES' for the LightTAR 0.2 encoders, 0.1.0 (the lighttar-legacy extra) for -lighttar-legacy."""
    try:
        installed = version("lighttar")
    except PackageNotFoundError:
        installed = None
    if installed != expected:
        raise ImportError(f"The encoder needs lighttar=={expected}, not {installed}: pip install 'multabench[{extra}]'")
