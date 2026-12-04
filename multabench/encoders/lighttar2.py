"""LightTAR 0.2.0 (Shapira et al., 2026, https://arxiv.org/abs/2611.17600) as released, on all text columns together:
each column's PCA of frozen E5 and its five default feature groups, some read from all columns at once (see its README).
It encodes the text itself, so it reads no cache. Needs the lighttar extra."""
from typing import Dict, List, Optional, Tuple

import numpy as np
from pandas import DataFrame, Series

from multabench.constants import SEED
from multabench.encoders.abstract_encoder import EmbeddingEncoder
from multabench.encoders.column_encoders import ColumnEncoder
from multabench.encoders.constants import require_lighttar


class LightTARBlock(ColumnEncoder):
    """A text column's share of LightTAR's output: all of it for the first column, nothing for the others, as some
    groups read all columns at once. Its "embeddings" are already the features."""

    def __init__(self, col: str, lighttar=None, columns: Optional[List[str]] = None):
        super().__init__(col)
        self.lighttar, self.columns = lighttar, columns
        self.names = [] if lighttar is None else [str(name) for name in lighttar.get_feature_names_out()]

    def embed(self, x: DataFrame) -> np.ndarray:
        """New rows: transform_columns replaces the first column first, so x still has every text column."""
        if self.lighttar is None:
            return np.zeros((len(x), 0), dtype=np.float32)
        return self.lighttar.transform(x[self.columns]).to_numpy(dtype=np.float32)

    def fit(self, embeddings: np.ndarray) -> "LightTARBlock":
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        return embeddings

    @property
    def features(self) -> List[str]:
        return self.names


class LightTAR2Encoder(EmbeddingEncoder):
    """LightTAR fitted on the training rows' text columns and target; the training rows get its out-of-fold features."""

    def fit(self, x: DataFrame, columns: List[str], y: Optional[Series] = None,
            is_cls: bool = True) -> Tuple[Dict[str, ColumnEncoder], Dict[str, np.ndarray]]:
        if not columns:
            return {}, {}
        require_lighttar("0.2.0", extra="lighttar")
        from lighttar import LightTAR
        columns = sorted(columns)
        lighttar = LightTAR(columns=columns, task="classification" if is_cls else "regression",
                            model_name=self.spec.encoder_name, device=str(self.device), random_state=SEED)
        train = lighttar.fit_transform(x[columns], y.to_numpy()).to_numpy(dtype=np.float32)
        if lighttar.image_columns_:
            raise ValueError(f"LightTAR took the text columns {lighttar.image_columns_} for image paths")
        encoders = {col: LightTARBlock(col) for col in columns}
        encoders[columns[0]] = LightTARBlock(columns[0], lighttar=lighttar, columns=columns)
        embeddings = {col: np.zeros((len(x), 0), dtype=np.float32) for col in columns}
        embeddings[columns[0]] = train
        return encoders, embeddings
