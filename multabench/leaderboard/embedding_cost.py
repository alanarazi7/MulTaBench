"""Seconds per 1,000 rows each cached encoder took on each dataset, from its meta.json on the Hub.

A frozen encoder has one cache per dataset; a tuned (-tar) one has one per fold, with the time fine-tuning took on the
fold's training rows. The encoding time estimates what a run would pay to embed its rows live: the small frozen caches
were computed on A100s, the tuned, large and TILE ones on H100s, and the image time includes reading the files. A
LightTAR cache's fine-tuning time is its whole fit and transform, which embeds the rows itself. The board charges small
frozen runs the tuned caches' time, and LightTAR runs their frozen twin's, see `with_tar_encode_times`. MMView's caches
(interfaces/mmview_caches.py), built on A100s, keep their own time.
"""
import json
import os

import pandas as pd

from multabench.benchmark.splits import DEFAULT_SIZE, SPLITS
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.encoders.constants import LIGHTTAR_ENCODERS, ImageEncoder, TextEncoder
from multabench.embeddings.hub import CACHED_ENCODERS, META_JSON, download_embeddings, embeds_dataset, is_tuned
from multabench.interfaces.mmview_caches import ENCODERS as MMVIEW_CACHES, MMViewCache, download_mmview_cache

EMBEDDING_COST_CSV = os.path.join(os.path.dirname(__file__), "embedding_cost.csv")
TAR_SUFFIX = "-tar"
# A LightTAR encoder's frozen twin is its name without this suffix.
LIGHTTAR_SUFFIX = r"-lighttar(-legacy|-020)?$"
SMALL_TAR_ENCODERS = (str(TextEncoder.E5_SMALL_TAR), str(ImageEncoder.DINO_SMALL_TAR))
# MMView's caches on the leaderboard: the small ones, whose runs are in.
MMVIEW_COST_CACHES = (MMViewCache.E5_SMALL_LAYERS, MMViewCache.DINO_SMALL_LAYERS, MMViewCache.E5_SMALL_MMVIEW,
                      MMViewCache.DINO_SMALL_MMVIEW)


def embedding_cost(encoders=(*CACHED_ENCODERS, *MMVIEW_COST_CACHES)) -> pd.DataFrame:
    rows = []
    for encoder in encoders:
        built_as = MMVIEW_CACHES.get(encoder, encoder)
        download = download_mmview_cache if encoder in MMVIEW_CACHES else download_embeddings
        for dataset in MulTaBenchDatasetID:
            if not embeds_dataset(built_as, dataset):
                continue
            for fold in range(SPLITS) if is_tuned(built_as) else [None]:
                split = dict(size=DEFAULT_SIZE, fold=fold) if fold is not None else {}
                path = download(encoder, dataset, **split, files=(META_JSON,))
                with open(os.path.join(path, META_JSON)) as f:
                    meta = json.load(f)
                tuning = meta["total_seconds"] if encoder in LIGHTTAR_ENCODERS else meta.get("finetune_seconds", 0.0)
                finetune = float(tuning) / int(meta.get("n_train", 1)) * 1000
                rows.append({"dataset": dataset.name, "encoder": str(encoder), "fold": fold,
                             "encode_s_per_1k": sum(meta["encode_seconds"].values()) / int(meta["n_rows"]) * 1000,
                             "finetune_s_per_1k": finetune if fold is not None else 0.0, "gpu": meta["gpu_type"]})
    return pd.DataFrame(rows).astype({"fold": "Int64"})


def with_tar_encode_times(caches: pd.DataFrame) -> pd.DataFrame:
    """A hack: each small frozen cache takes its tuned twin's mean encoding time over the folds, on the same dataset.

    Frozen and tuned encoders embed with the same model, but the small frozen caches were timed on A100s and the tuned
    ones on H100s, so frozen looked about twice as slow. The large caches were all timed on H100s and keep their own
    time, as does a small frozen encoder with no tuned twin on a dataset.
    LightTAR caches, timed on A100s too, take their frozen twin's time after the above, so LightTAR never looks cheaper
    than Frozen-S; a LightTAR run pays its own fit, gate and transform on top, as fine-tuning. Once the small frozen
    and LightTAR encoders are re-timed on an H100, this can go.
    """
    tuned = caches[caches["encoder"].isin(SMALL_TAR_ENCODERS)]
    tar_time = tuned.groupby([tuned["encoder"].str.removesuffix(TAR_SUFFIX), "dataset"])["encode_s_per_1k"].mean()
    twin = tar_time.reindex(pd.MultiIndex.from_frame(caches[["encoder", "dataset"]])).set_axis(caches.index)
    caches = caches.assign(encode_s_per_1k=twin.fillna(caches["encode_s_per_1k"]))
    frozen = caches[caches["fold"].isna()].set_index(["encoder", "dataset"])["encode_s_per_1k"]
    twin = caches["encoder"].str.replace(LIGHTTAR_SUFFIX, "", regex=True)
    keys = pd.MultiIndex.from_arrays([twin, caches["dataset"]])
    lighttar = twin != caches["encoder"]
    return caches.assign(encode_s_per_1k=caches["encode_s_per_1k"].mask(lighttar, frozen.reindex(keys).to_numpy()))


if __name__ == "__main__":
    embedding_cost().round(4).to_csv(EMBEDDING_COST_CSV, index=False)
    print(f"Wrote {EMBEDDING_COST_CSV}")
