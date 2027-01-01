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


class TextEncoder(StrEnum):
    TFIDF = "tfidf"
    E5_SMALL = "e5-small"
    E5_SMALL_TAR = "e5-small-tar"
    E5_LARGE = "e5-large"
    E5_LARGE_TAR = "e5-large-tar"
    E5_SMALL_LIGHTTAR_023 = "e5-small-lighttar-023"
    E5_LARGE_LIGHTTAR_023 = "e5-large-lighttar-023"


class ImageEncoder(StrEnum):
    DINO_SMALL = "dino-small"
    DINO_SMALL_TAR = "dino-small-tar"
    DINO_LARGE = "dino-large"
    DINO_LARGE_TAR = "dino-large-tar"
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
    # Not fine-tuned, but cached per fold like the tuned encoders, as LightTAR fits the fold's training rows and target.
    TextEncoder.E5_SMALL_LIGHTTAR_023: Encoder(encoder_name=E5_SMALL_V2, tune_encoder=True),
    TextEncoder.E5_LARGE_LIGHTTAR_023: Encoder(encoder_name=E5_LARGE_V2, tune_encoder=True),
}

IMAGE_ENCODERS = {
    ImageEncoder.DINO_SMALL: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=False),
    ImageEncoder.DINO_SMALL_TAR: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=True),
    ImageEncoder.DINO_LARGE: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=False),
    ImageEncoder.DINO_LARGE_TAR: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=True),
    ImageEncoder.DINO_SMALL_LIGHTTAR_023: Encoder(encoder_name=DINOV3_SMALL, tune_encoder=True),
    ImageEncoder.DINO_LARGE_LIGHTTAR_023: Encoder(encoder_name=DINOV3_LARGE, tune_encoder=True),
}
# LightTAR 0.2.3 fits text and image columns separately, so each kind is its own encoder.
LIGHTTAR_ENCODERS = (TextEncoder.E5_SMALL_LIGHTTAR_023, ImageEncoder.DINO_SMALL_LIGHTTAR_023,
                     TextEncoder.E5_LARGE_LIGHTTAR_023, ImageEncoder.DINO_LARGE_LIGHTTAR_023)
LIGHTTAR_VERSION = "0.2.3"


def require_lighttar():
    """Raises unless the installed LightTAR is LIGHTTAR_VERSION, as its features change between releases."""
    try:
        installed = version("lighttar")
    except PackageNotFoundError:
        installed = None
    if installed != LIGHTTAR_VERSION:
        raise ImportError(f"The encoder needs lighttar=={LIGHTTAR_VERSION}, not {installed}: "
                          "pip install 'multabench[lighttar]'")
