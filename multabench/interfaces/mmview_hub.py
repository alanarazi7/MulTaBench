"""MMView's cache names and how runs read them, apart from mmview_caches so that reading them needs no torch."""
import os
from enum import StrEnum
from os.path import join
from typing import Optional, Tuple

from huggingface_hub import snapshot_download

from multabench.benchmark.splits import Size
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.datasets.revisions import revision
from multabench.embeddings.hub import EMBEDDINGS_NPZ, META_JSON, embeddings_dir, embeddings_repo_id, repo_name
from multabench.encoders.constants import ImageEncoder, TextEncoder

# If set, runs read the caches from this directory, in --output_dir's layout, instead of the Hub.
CACHE_DIR_ENV = "MULTABENCH_MMVIEW_CACHES"


class MMViewCache(StrEnum):
    E5_SMALL_LAYERS = "e5-small-layers"
    E5_LARGE_LAYERS = "e5-large-layers"
    DINO_SMALL_LAYERS = "dino-small-layers"
    DINO_LARGE_LAYERS = "dino-large-layers"
    E5_SMALL_MMVIEW = "e5-small-mmview"
    E5_LARGE_MMVIEW = "e5-large-mmview"
    DINO_SMALL_MMVIEW = "dino-small-mmview"
    DINO_LARGE_MMVIEW = "dino-large-mmview"


# The encoder each cache is built as: its model, its keys, its datasets, and whether it is tuned per fold.
ENCODERS = {MMViewCache.E5_SMALL_LAYERS: TextEncoder.E5_SMALL, MMViewCache.E5_LARGE_LAYERS: TextEncoder.E5_LARGE,
            MMViewCache.DINO_SMALL_LAYERS: ImageEncoder.DINO_SMALL,
            MMViewCache.DINO_LARGE_LAYERS: ImageEncoder.DINO_LARGE,
            MMViewCache.E5_SMALL_MMVIEW: TextEncoder.E5_SMALL_TAR,
            MMViewCache.E5_LARGE_MMVIEW: TextEncoder.E5_LARGE_TAR,
            MMViewCache.DINO_SMALL_MMVIEW: ImageEncoder.DINO_SMALL_TAR,
            MMViewCache.DINO_LARGE_MMVIEW: ImageEncoder.DINO_LARGE_TAR}


def cache_path(cache: MMViewCache, dataset: MulTaBenchDatasetID, size: Optional[Size] = None,
               fold: Optional[int] = None) -> str:
    return join(repo_name(cache), embeddings_dir(dataset, size=size, fold=fold))


def download_mmview_cache(cache: MMViewCache, dataset: MulTaBenchDatasetID, size: Optional[Size] = None,
                          fold: Optional[int] = None, files: Tuple[str, ...] = (EMBEDDINGS_NPZ, META_JSON)) -> str:
    """The directory of one cache: under CACHE_DIR_ENV if set, else from the Hub at its pinned revision."""
    if (local := os.environ.get(CACHE_DIR_ENV)) is not None:
        return join(local, cache_path(cache, dataset, size=size, fold=fold))
    path_in_repo, repo_id = embeddings_dir(dataset, size=size, fold=fold), embeddings_repo_id(cache)
    root = snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision(repo_id),
                             allow_patterns=[f"{path_in_repo}/{f}" for f in files])
    return join(root, path_in_repo)
