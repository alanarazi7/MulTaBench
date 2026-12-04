"""LightTAR 0.2.0 (Shapira et al., 2026, https://arxiv.org/abs/2611.17600) as released, on all text columns together:
each column's PCA of frozen E5 and its five default feature groups, some read from all columns at once (see its README).
Its features depend on the fold's training rows and target, not on the model, so they are cached per fold: the training
rows' out-of-fold features and the test rows' from its fit on all training rows. Needs the lighttar extra."""
from typing import Dict, List, Optional, Tuple

import numpy as np
from pandas import DataFrame, Series

from multabench.constants import SEED
from multabench.embeddings.hub import CachedEmbeddings
from multabench.encoders.abstract_encoder import EmbeddingEncoder
from multabench.encoders.column_encoders import ColumnEncoder, column_texts
from multabench.encoders.constants import require_lighttar
from multabench.utils.timing import embedding_step


def lighttar_row_keys(x: DataFrame, columns: List[str]) -> List[str]:
    """A row's cache key: its index, as each row has its own out-of-fold features, then its sorted columns' cells."""
    cells = zip(*(column_texts(x[col]) for col in sorted(columns)))
    return ["\t".join([str(i), *row]) for i, row in zip(x.index, cells)]


@embedding_step
def fit_lighttar(x: DataFrame, y: Series, columns: List[str], is_cls: bool, model_name: str, device) -> Tuple:
    """LightTAR fitted on the training rows (columns sorted, as their order matters), and their out-of-fold features."""
    require_lighttar("0.2.0", extra="lighttar")
    columns = sorted(columns)
    from lighttar import LightTAR
    lighttar = LightTAR(columns=columns, task="classification" if is_cls else "regression", model_name=model_name,
                        device=str(device), random_state=SEED)
    train = lighttar.fit_transform(x[columns], y.to_numpy()).to_numpy(dtype=np.float32)
    if lighttar.image_columns_:
        raise ValueError(f"LightTAR took the text columns {lighttar.image_columns_} for image paths")
    return lighttar, train


@embedding_step
def transform_lighttar(lighttar, x: DataFrame, columns: List[str]) -> np.ndarray:
    return lighttar.transform(x[columns]).to_numpy(dtype=np.float32)


class LightTARBlock(ColumnEncoder):
    """A text column's share of LightTAR's features: all of them for the first column, none for the others, as some
    groups read all columns at once. Its "embeddings" are already the features, read from the fold's cache or computed
    by the fitted LightTAR."""

    def __init__(self, col: str, columns: Optional[List[str]] = None, names: Tuple[str, ...] = (), lighttar=None,
                 cache: Optional[CachedEmbeddings] = None):
        super().__init__(col, cache=cache)
        self.columns, self.names, self.lighttar = columns, [str(n) for n in names], lighttar

    def embed(self, x: DataFrame) -> np.ndarray:
        """New rows: transform_columns replaces the first column first, so x still has every text column."""
        if not self.names:
            return np.zeros((len(x), 0), dtype=np.float32)
        if self.cache is not None:
            return self.cache.lookup(lighttar_row_keys(x, self.columns), feature="rows").astype(np.float32)
        return transform_lighttar(self.lighttar, x, self.columns)

    def fit(self, embeddings: np.ndarray) -> "LightTARBlock":
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        return embeddings

    @property
    def features(self) -> List[str]:
        return self.names


class LightTAR2Encoder(EmbeddingEncoder):
    """LightTAR's features of the text columns: from the fold's cache in a benchmark run, else fitted on (x, y)."""

    def fit(self, x: DataFrame, columns: List[str], y: Optional[Series] = None,
            is_cls: bool = True) -> Tuple[Dict[str, ColumnEncoder], Dict[str, np.ndarray]]:
        if not columns:
            return {}, {}
        columns = sorted(columns)
        caches = self.caches(columns)
        if caches:
            cache = caches[columns[0]]
            first = LightTARBlock(columns[0], columns, names=cache.meta["names"], cache=cache)
        else:
            lighttar, train = fit_lighttar(x, y, columns, is_cls, self.spec.encoder_name, self.device)
            first = LightTARBlock(columns[0], columns, names=lighttar.get_feature_names_out(), lighttar=lighttar)
        encoders = {col: LightTARBlock(col) for col in columns}
        encoders[columns[0]] = first
        embeddings = {col: np.zeros((len(x), 0), dtype=np.float32) for col in columns}
        embeddings[columns[0]] = first.embed(x) if caches else train
        return encoders, embeddings
