"""LightTAR 0.2 (Shapira et al., 2026, https://arxiv.org/abs/2611.17600) as released, on all text columns together
(each column's PCA of frozen E5 and its five default feature groups, some read from all columns at once), or on the
image column (PCA of frozen DINO, neighbors, attention and PLS); it fits the two kinds separately (see its README).
The -lighttar encoders run 0.2.1's GatedLightTAR, which keeps LightTAR's features or only the frozen PCA, as a small
LightGBM prefers on inner folds of the training rows; -lighttar-020 runs 0.2.0 without the gate. Their features
depend on the fold's training rows and target, not on the model, so they are cached per fold: the training rows'
out-of-fold features and the test rows' from the fit on all training rows. Needs the lighttar or lighttar-020 extra."""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from pandas import DataFrame, Series
from sklearn.base import BaseEstimator

from multabench.constants import SEED
from multabench.embeddings.hub import CachedEmbeddings
from multabench.encoders.abstract_encoder import EmbeddingEncoder
from multabench.encoders.column_encoders import ColumnEncoder, column_texts
from multabench.encoders.constants import GATED_LIGHTTAR_ENCODERS, ImageEncoder, require_lighttar
from multabench.utils.timing import embedding_step


def lighttar_row_keys(x: DataFrame, columns: List[str]) -> List[str]:
    """A row's cache key: its index, as each row has its own out-of-fold features, then its sorted columns' cells."""
    cells = zip(*(column_texts(x[col]) for col in sorted(columns)))
    return ["\t".join([str(i), *row]) for i, row in zip(x.index, cells)]


@embedding_step
def fit_lighttar(x: DataFrame, y: Series, columns: List[str], is_cls: bool, model_name: str, device,
                 image_folder: Optional[str] = None, gated: bool = False) -> Tuple:
    """LightTAR fitted on the training rows (columns sorted, as their order matters), their out-of-fold features, and
    the gate's decision (empty unless gated). With an image_folder the columns are image paths, else texts."""
    require_lighttar("0.2.1", extra="lighttar") if gated else require_lighttar("0.2.0", extra="lighttar-020")
    from lighttar import LightTAR
    columns = sorted(columns)
    images = dict(image_model_name=model_name, image_folder=image_folder)
    model = images if image_folder else dict(model_name=model_name)
    lighttar = LightTAR(columns=columns, task="classification" if is_cls else "regression", device=str(device),
                        random_state=SEED, **model)
    image_columns = columns if image_folder else []
    if gated:
        if str(device).startswith("cuda"):
            import torch
            # Loads CUDA's linalg library here: the gate's threads race to load it lazily (PyTorch 2.7).
            torch.linalg.cholesky_ex(torch.eye(2, device=device))
        lighttar, train, gate = gate_lighttar(lighttar, x[columns], y, is_cls)
    else:
        train, gate = lighttar.fit_transform(x[columns], y.to_numpy()), {}
    if lighttar.image_columns_ != image_columns:
        raise ValueError(f"LightTAR took {lighttar.image_columns_} of {columns} for image columns, not {image_columns}")
    return lighttar, train.to_numpy(dtype=np.float32), gate


class _TrainFeatures(BaseEstimator):
    """GatedLightTAR's final model: it keeps the chosen arm's out-of-fold features of the training rows."""

    def fit(self, x: DataFrame, y) -> "_TrainFeatures":
        self.features_ = x
        return self


def gate_lighttar(lighttar, x: DataFrame, y: Series, is_cls: bool) -> Tuple:
    """GatedLightTAR on the embedded columns, scored by a small LightGBM: (the chosen arm, its training features, the
    gate's decision, wins, per-fold errors of the frozen arm and LightTAR, and seconds)."""
    from lightgbm import LGBMClassifier, LGBMRegressor
    from lighttar import GatedLightTAR
    lgbm = (LGBMClassifier if is_cls else LGBMRegressor)(n_estimators=100, num_leaves=7, random_state=SEED, verbose=-1)
    gated = GatedLightTAR(_TrainFeatures(), gate_predictor=lgbm, lighttar=lighttar, random_state=SEED)
    gated.fit(x, y.to_numpy())
    scores = [[None if math.isnan(e) else float(e) for e in fold] for fold in gated.gate_scores_]
    gate = dict(gate_decision=gated.gate_decision_, gate_wins=gated.gate_wins_, gate_scores=scores,
                gate_note=gated.gate_note_, gate_seconds=gated.gate_seconds_)
    print(f"Gated LightTAR chose {gated.gate_decision_} ({gated.gate_wins_} folds won by LightTAR)")
    return gated.transformer_, gated.estimator_.features_, gate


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


class LightTAREncoder(EmbeddingEncoder):
    """LightTAR's (or the gate's chosen) features of the text or image columns: from the fold's cache, else fitted."""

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
            if isinstance(self.name, ImageEncoder) and self.image_folder is None:
                raise ValueError(f"Image columns {columns} need an image_folder")
            image_folder = self.image_folder if isinstance(self.name, ImageEncoder) else None
            gated = self.name in GATED_LIGHTTAR_ENCODERS
            lighttar, train, _ = fit_lighttar(x, y, columns, is_cls, self.spec.encoder_name, self.device, image_folder,
                                              gated=gated)
            first = LightTARBlock(columns[0], columns, names=lighttar.get_feature_names_out(), lighttar=lighttar)
        encoders = {col: LightTARBlock(col) for col in columns}
        encoders[columns[0]] = first
        embeddings = {col: np.zeros((len(x), 0), dtype=np.float32) for col in columns}
        embeddings[columns[0]] = first.embed(x) if caches else train
        return encoders, embeddings
