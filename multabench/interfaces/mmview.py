"""MMView (Sergazinov et al., 2026, https://arxiv.org/abs/2612.40043): a tabular model whose ensemble members each
read their own view of the text and image columns.

MMView's caches (interfaces/mmview_caches.py) hold an encoder's last frozen layers L, once per dataset, and K = 4 LoRA
copies of it, tuned per fold on the training rows as TAR tunes one, with packed cached LoRA. In view v, the tuned
columns (a text dataset's text columns, or an image dataset's image column, as TAR tunes them) read copy v if v < K,
else layer L[v - K]; the others read the last layer if v < K, else L[v - K]. Each view reaches the model as its own
embeddings do, reduced by PCA per column. The run's --text_encoder and --image_encoder (e5-small and dino-small, or
e5-large and dino-large) set the encoders' size.

With a LightTAR encoder (LIGHTTAR_FROZEN) for the tuned columns, LightTAR's features take the place of the K LoRA
copies: views v < K all read the fold's one LightTAR cache, and views v >= K layer L[v - K] of its frozen encoder. So
nothing is fine-tuned, and MMView's adapter caches are not read.

The models keep their default ensembles, member m reading view m mod 8. Kumo-Tabular takes a table per member, through
its own estimator in mmview_models.py, so the baseline is unchanged. TabPFN-3.5 fits once per view, each fit building
TabPFN's whole default ensemble (estimator count, configurations, seeds, feature subsets) and keeping the estimators of
its view, then averages all estimators' predictions, as TabPFN does.
"""
import copy
from typing import Dict, List, Optional, Tuple

import torch
from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.baselines.preprocessing.target import transform_preprocess_y
from multabench.baselines.training.metrics import calculate_metric
from multabench.datasets.all_datasets import Modality, dataset_modality
from multabench.embeddings.hub import CachedEmbeddings, read_embeddings
from multabench.encoders.abstract_encoder import EmbeddingEncoder
from multabench.encoders.constants import ImageEncoder, TextEncoder
from multabench.interfaces.mmview_caches import K, N_VIEWS
from multabench.interfaces.mmview_hub import MMViewCache, download_mmview_cache

# A run's frozen encoder sets MMView's: (its layer cache, its adapter cache).
CACHES = {TextEncoder.E5_SMALL: (MMViewCache.E5_SMALL_LAYERS, MMViewCache.E5_SMALL_MMVIEW),
          TextEncoder.E5_LARGE: (MMViewCache.E5_LARGE_LAYERS, MMViewCache.E5_LARGE_MMVIEW),
          ImageEncoder.DINO_SMALL: (MMViewCache.DINO_SMALL_LAYERS, MMViewCache.DINO_SMALL_MMVIEW),
          ImageEncoder.DINO_LARGE: (MMViewCache.DINO_LARGE_LAYERS, MMViewCache.DINO_LARGE_MMVIEW)}

# TODO: LightTAR-MMView, MMView with the encoders below, is tentative, pending confirmation by Yandex Research, MMView's
# authors: don't upload its results without their consent. If they agree, link both papers and logos:
# LightTAR (https://arxiv.org/abs/2611.17600, technion.svg) and MMView (https://arxiv.org/abs/2612.40043, yandex.png).
# LightTAR's encoders without the gate, and the frozen encoder each one runs on.
LIGHTTAR_FROZEN = {TextEncoder.E5_SMALL_LIGHTTAR_023: TextEncoder.E5_SMALL,
                   TextEncoder.E5_LARGE_LIGHTTAR_023: TextEncoder.E5_LARGE,
                   ImageEncoder.DINO_SMALL_LIGHTTAR_023: ImageEncoder.DINO_SMALL,
                   ImageEncoder.DINO_LARGE_LIGHTTAR_023: ImageEncoder.DINO_LARGE}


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
    USE_VAL_SPLIT = USE_MEDIAN_FILLING = USE_CATEGORICAL_ENCODING = USE_TARGET_ENCODER = False
    USE_TEXT_EMBEDDINGS = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "TABULAR_MODEL"):
            model = cls.TABULAR_MODEL
            cls.MODEL_NAME, cls.SHORT_NAME = f"MMView-{model.MODEL_NAME}", f"mmview{model.SHORT_NAME}"
            cls.NEEDS_GPU, cls.ENV, cls.REQUIRED_ENV = model.NEEDS_GPU, model.ENV, model.REQUIRED_ENV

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
        encoders = [{} for _ in views]  # the encoders of a view that differ from the run's
        for kind, encoder, present in (("text", self.text_encoder, modality.has_text),
                                       ("image", self.image_encoder, modality.has_images)):
            if not present:
                continue
            tuned = (kind == "text") == (modality == Modality.TEXT)
            lighttar = tuned and encoder in LIGHTTAR_FROZEN
            frozen = LIGHTTAR_FROZEN[encoder] if lighttar else encoder
            if frozen not in CACHES:
                raise ValueError(f"MMView runs with e5-small and dino-small, or e5-large and dino-large, or LightTAR "
                                 f"0.2.3 on them for the tuned columns; got {encoder}")
            layers = self._read(CACHES[frozen][0])
            adapters = self._read(CACHES[frozen][1], per_fold=True) if tuned and not lighttar else None
            if adapters is not None:
                tuned_columns[kind] = adapters.meta["features"]
            for v, view in enumerate(views):
                is_adapter, slot = view_slot(v, K, tuned, n_layers=layers.embeddings.shape[1])
                if is_adapter and lighttar:
                    view[kind] = None  # the run's own LightTAR encoder reads its own cache
                    continue
                encoders[v][f"{kind}_encoder"] = frozen
                cache = copy.copy(adapters if is_adapter else layers)  # shares the input index
                cache.embeddings = cache.embeddings[:, slot]
                view[kind] = {col: cache for col in (adapters or layers).meta["features"]}
        models = [self.TABULAR_MODEL(**{**self.kwargs, **of_view}) for of_view in encoders]
        for model, view in zip(models, views):
            for kind, embedder in (("text", model.text_embedder), ("image", model.image_embedder)):
                if view[kind] is not None:
                    read_view(embedder, view[kind], tuned_columns.get(kind))
        return models

    def _read(self, cache: MMViewCache, per_fold: bool = False) -> CachedEmbeddings:
        split = dict(size=self.size, fold=self.fold) if per_fold else {}
        return read_embeddings(download_mmview_cache(cache, self.dataset, **split))
