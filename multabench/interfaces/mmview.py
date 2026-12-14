"""MMView: a tabular model whose ensemble members each read their own view of the text and image columns.

MMView's caches (interfaces/mmview_caches.py) hold an encoder's last frozen layers L, once per dataset, and 8 LoRA
copies of it, tuned per fold on the training rows as TAR tunes one, with packed cached LoRA. In view v, the tuned
columns (a text dataset's text columns, or an image dataset's image column, as TAR tunes them) read copy v if v < K,
else layer L[v - K]; the others read the last layer if v < K, else L[v - K]. Each view reaches the model as its own
embeddings do, reduced by PCA per column. The run's --text_encoder and --image_encoder (e5-small and dino-small, or
e5-large and dino-large) set the encoders' size.

The models keep their default ensembles, member m reading view m mod 8. Kumo-Tabular takes a table per member, through
its own estimator here, so the baseline is unchanged. TabPFN-3.5 fits once per view, each fit building TabPFN's whole
default ensemble (estimator count, configurations, seeds, feature subsets) and keeping the estimators of its view, then
averages all estimators' predictions, as TabPFN does.
"""
import copy
import os
from contextlib import contextmanager
from os.path import join
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import torch
from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.baselines.kumo_tabular import TARGET, KumoEstimator, KumoTabular
from multabench.baselines.preprocessing.target import transform_preprocess_y
from multabench.baselines.tabpfn import TabPFN3p5
from multabench.baselines.training.metrics import calculate_metric
from multabench.datasets.all_datasets import Modality, dataset_modality
from multabench.embeddings.hub import CachedEmbeddings, read_embeddings
from multabench.encoders.abstract_encoder import EmbeddingEncoder
from multabench.encoders.constants import ImageEncoder, TextEncoder
from multabench.interfaces.mmview_caches import N_VIEWS, MMViewCache, cache_path

# Runs read MMView's caches from here, in the Hub's layout: <dir>/embeddings-<cache>/<dataset>/...
CACHE_DIR_ENV = "MULTABENCH_MMVIEW_CACHES"
# A run's frozen encoder sets MMView's: (its layer cache, its adapter cache).
CACHES = {TextEncoder.E5_SMALL: (MMViewCache.E5_SMALL_LAYERS, MMViewCache.E5_SMALL_MMVIEW),
          TextEncoder.E5_LARGE: (MMViewCache.E5_LARGE_LAYERS, MMViewCache.E5_LARGE_MMVIEW),
          ImageEncoder.DINO_SMALL: (MMViewCache.DINO_SMALL_LAYERS, MMViewCache.DINO_SMALL_MMVIEW),
          ImageEncoder.DINO_LARGE: (MMViewCache.DINO_LARGE_LAYERS, MMViewCache.DINO_LARGE_MMVIEW)}


def view_slot(v: int, k: int, tuned: bool, n_layers: int) -> Tuple[bool, int]:
    """Where view v of a column comes from: (True, copy v) of the adapters, or (False, slot) of the layer cache."""
    if v < k:
        return (True, v) if tuned else (False, 0)
    return False, (v - k) % n_layers


def read_view(encoder: EmbeddingEncoder, views: Dict[str, CachedEmbeddings], tuned: Optional[List[str]]):
    """The run's own encoder, reading one view's caches instead of its own, so never embedding live."""

    def caches(columns: List[str]) -> Dict[str, CachedEmbeddings]:
        # As column_caches: adapters tuned on all the columns together must be tuned on exactly the run's.
        if tuned is not None and sorted(tuned) != sorted(columns):
            raise ValueError(f"The adapters were tuned on {tuned}, but the run's columns are {columns}")
        if missing := sorted(set(columns) - set(views)):
            raise ValueError(f"MMView's caches have no {missing}")
        return views

    encoder.caches = caches


class MMView(TabularModel):
    """TABULAR_MODEL with K adapter views."""

    TABULAR_MODEL: type
    K: int
    USE_VAL_SPLIT = USE_MEDIAN_FILLING = USE_CATEGORICAL_ENCODING = USE_TARGET_ENCODER = False
    USE_TEXT_EMBEDDINGS = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "K"):
            model = cls.TABULAR_MODEL
            cls.MODEL_NAME, cls.SHORT_NAME = f"MMView{cls.K}-{model.MODEL_NAME}", f"mmview{cls.K}{model.SHORT_NAME}"
            cls.NEEDS_GPU, cls.ENV, cls.REQUIRED_ENV = model.NEEDS_GPU, model.ENV, (*model.REQUIRED_ENV, CACHE_DIR_ENV)

    @classmethod
    def env_error(cls) -> Optional[str]:
        return cls.TABULAR_MODEL.env_error() or super().env_error()

    def __init__(self, problem_type, device: torch.device, **kwargs):
        super().__init__(problem_type=problem_type, device=device, **kwargs)
        self.kwargs = dict(kwargs, problem_type=problem_type, device=device)
        self.size, self.fold = kwargs.get("size"), kwargs.get("fold")

    def initialize_model(self) -> None:
        return None

    def fit(self, x: DataFrame, y: Series):
        self.views = self._views()
        self.fit_views(x, y)

    def fit_views(self, x: DataFrame, y: Series):
        raise NotImplementedError

    def score_all_metrics(self, X: DataFrame, y: Series) -> Dict:
        y_true = transform_preprocess_y(y=y.copy(), scaler=self.views[0].target_transformer)
        return calculate_metric(y_true=y_true, y_pred=self.predict(X.copy()), d_output=self.views[0].d_output)

    def _views(self) -> List[TabularModel]:
        """One TABULAR_MODEL per view, its text and image encoders reading the view's caches."""
        if self.dataset is None or self.fold is None:
            raise ValueError("MMView reads its caches per dataset and fold; give the run's dataset, size and fold")
        modality = dataset_modality(self.dataset)
        views, tuned_columns = [{"text": {}, "image": {}} for _ in range(N_VIEWS)], {}
        for kind, encoder, present in (("text", self.text_encoder, modality.has_text),
                                       ("image", self.image_encoder, modality.has_images)):
            if not present:
                continue
            if encoder not in CACHES:
                raise ValueError(f"MMView runs with e5-small and dino-small, or e5-large and dino-large; got {encoder}")
            tuned = (kind == "text") == (modality == Modality.TEXT)
            layers = self._read(CACHES[encoder][0])
            adapters = self._read(CACHES[encoder][1], per_fold=True) if tuned and self.K > 0 else None
            if adapters is not None:
                tuned_columns[kind] = adapters.meta["features"]
            for v, view in enumerate(views):
                is_adapter, slot = view_slot(v, self.K, tuned, n_layers=layers.embeddings.shape[1])
                cache = copy.copy(adapters if is_adapter else layers)  # shares the input index
                cache.embeddings = cache.embeddings[:, slot]
                view[kind] = {col: cache for col in (adapters or layers).meta["features"]}
        models = [self.TABULAR_MODEL(**self.kwargs) for _ in views]
        for model, view in zip(models, views):
            read_view(model.text_embedder, view["text"], tuned_columns.get("text"))
            read_view(model.image_embedder, view["image"], tuned_columns.get("image"))
        return models

    def _read(self, cache: MMViewCache, per_fold: bool = False) -> CachedEmbeddings:
        if (data_dir := os.environ.get(CACHE_DIR_ENV)) is None:
            raise ValueError(f"Set {CACHE_DIR_ENV} to the directory of MMView's caches")
        split = dict(size=self.size, fold=self.fold) if per_fold else {}
        return read_embeddings(join(data_dir, cache_path(cache, self.dataset, **split)))


@contextmanager
def default_estimators(view: int, n_views: int):
    """Inside, a TabPFN fit builds its default ensemble, all configurations, seeds and feature subsets drawn as for the
    whole ensemble, and keeps estimators view, view + n_views, ..."""
    from tabpfn.preprocessing.ensemble import TabPFNEnsemblePreprocessor
    init = TabPFNEnsemblePreprocessor.__init__

    def keep_view(self, *args, **kwargs):
        init(self, *args, **kwargs)
        keep = list(range(view, len(self.configs), n_views))
        self.configs, self.pipeline_seeds = [self.configs[i] for i in keep], self.pipeline_seeds[keep]
        self.pipelines = [self.pipelines[i] for i in keep]
        self.subsample_feature_indices = [self.subsample_feature_indices[i] for i in keep]
        if isinstance(self.subsample_row_indices, list):
            self.subsample_row_indices = [self.subsample_row_indices[i] for i in keep]

    TabPFNEnsemblePreprocessor.__init__ = keep_view
    try:
        yield
    finally:
        TabPFNEnsemblePreprocessor.__init__ = init


class MMViewTabPFN(MMView):
    TABULAR_MODEL = TabPFN3p5

    def fit_views(self, x: DataFrame, y: Series):
        self.estimators = []
        for v, model in enumerate(self.views):
            with default_estimators(v, N_VIEWS):
                model.fit(x.copy(), y.copy())
            self.estimators.append(len(model.model_.ensemble_preprocessor_.configs))
            if not self.estimators[-1]:
                raise ValueError(f"TabPFN's default ensemble has fewer than {N_VIEWS} estimators: view {v} got none")

    def predict(self, x: DataFrame) -> np.ndarray:
        """TabPFN averages its estimators' probabilities and regression means, so each view weighs as many."""
        return np.average([model.predict(x.copy()) for model in self.views], axis=0, weights=self.estimators)


class ViewsKumoEstimator(KumoEstimator):
    """KumoEstimator on one frame per view, ensemble member m reading frame m mod the views."""

    def _table(self, frames: List[DataFrame]):
        import sdm
        tables = [sdm.TableTensor.from_pandas(df=frame, stypes=self.stypes, device=self.device) for frame in frames]
        return sdm.EnsembleTable.from_tables(tables, member_table_ids=[m % len(frames)
                                                                       for m in range(self.num_estimators)])

    def fit(self, frames: List[DataFrame], y: Series):
        import sdm
        from sdm.cache import Cache
        self.model = sdm.models.KumoTabular(task=self.task, size=self.size, device=self.device)
        self.stypes = sdm.infer_stypes(frames[0], _low_cardinality="infer")
        x_context = self._table(frames)
        target_stype = "numerical" if self.task == "regression" else "categorical"
        y_context = sdm.TableTensor.from_pandas(df=y.rename(TARGET).to_frame(), stypes={TARGET: target_stype},
                                                device=self.device)
        rows, cols = frames[0].shape
        self.batch_size = 1 if rows > 2_000 or rows * cols >= 50_000 else self.num_estimators
        self.context = None
        try:
            with torch.inference_mode(), self._inference(), patch.object(Cache, "_apply_tensor", lambda c, fn: c):
                self.model.fit(x=x_context, y=y_context, num_estimators=self.num_estimators,
                               estimator_batch_size=self.batch_size, generator=self._generator())
        except torch.OutOfMemoryError:
            self.context = (x_context, y_context)
        if self.context is not None:
            self.model.clear()
            torch.cuda.empty_cache()
        return self

    def _forward(self, frames: List[DataFrame]):
        x_query = self._table(frames)
        with torch.inference_mode(), self._inference():
            if self.context is None:
                return self.model.predict(x_query)
            return self.model(*self.context, x_query, num_estimators=self.num_estimators,
                              estimator_batch_size=self.batch_size, generator=self._generator())

    def predict_proba(self, frames: List[DataFrame]) -> np.ndarray:
        import sdm
        out = self._forward(frames)
        probs = np.zeros((len(frames[0]), self.n_classes), dtype=np.float32)
        probs[:, [int(label) for label in out.columns[sdm.Stype.numerical]]] = out.numerical.float().cpu().numpy()
        return probs


class MMViewKumo(MMView):
    TABULAR_MODEL = KumoTabular

    def fit_views(self, x: DataFrame, y: Series):
        frames = []
        for model in self.views:
            model.fit_preprocessor(x_train=x.copy(), y_train=y.copy())
            frame, y_train = model.transform_preprocessor(x=x.copy(), y=y.copy(),
                                                          train_embeddings=model._train_embeddings)
            model._train_embeddings = {}
            frames.append(frame)
        inner = self.views[0]
        self.estimator = ViewsKumoEstimator(task="classification" if self.is_cls else "regression", size=inner.SIZE,
                                       num_estimators=inner.NUM_ESTIMATORS, n_classes=inner.d_output,
                                       device=self.device)
        self.estimator.fit(frames, y_train)

    def predict(self, x: DataFrame) -> np.ndarray:
        frames = [model.transform_preprocessor(x=x.copy(), y=None)[0] for model in self.views]
        if not self.is_cls:
            return self.estimator.predict(frames)
        probs = self.estimator.predict_proba(frames)
        return probs[:, 1] if self.views[0].d_output == 2 else probs


class MMView0TabPFN3p5(MMViewTabPFN):
    K = 0


class MMView4TabPFN3p5(MMViewTabPFN):
    K = 4


class MMView8TabPFN3p5(MMViewTabPFN):
    K = 8


class MMView0KumoTabular(MMViewKumo):
    K = 0


class MMView4KumoTabular(MMViewKumo):
    K = 4


class MMView8KumoTabular(MMViewKumo):
    K = 8


MMVIEW_MODELS = [MMView0TabPFN3p5, MMView4TabPFN3p5, MMView8TabPFN3p5,
                 MMView0KumoTabular, MMView4KumoTabular, MMView8KumoTabular]
