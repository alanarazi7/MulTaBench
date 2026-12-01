"""MMView: a tabular model whose ensemble members each read their own view of the text and image columns.

MMView's caches (MMViewCache) hold an encoder's last frozen layers L, once per dataset, and 8 LoRA copies of it, tuned
per fold on the training rows as upstream's TAR tunes one, with packed cached LoRA (finetune/packed_lora.py). In view
v, the tuned columns (a text dataset's text columns, or an image dataset's image column, as TAR tunes them) read copy v
if v < K, else layer L[v - K]; the others read the last layer if v < K, else L[v - K]. Each view reaches the model as
its own embeddings do, reduced by PCA per column. The run's --text_encoder and --image_encoder (e5-small and
dino-small, or e5-large and dino-large) set the encoders' size.

The models keep their default ensembles, member m reading view m mod 8. Kumo-Tabular takes a table per member.
TabPFN-3.5 fits once per view, each fit building TabPFN's whole default ensemble (estimator count, configurations,
seeds, feature subsets) and keeping the estimators of its view, then averages all estimators' predictions, as TabPFN
does.
"""
import copy
import os
from contextlib import contextmanager
from os.path import join
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from pandas import DataFrame, Series
from sklearn.preprocessing import LabelEncoder
from transformers import AutoImageProcessor, AutoTokenizer

from multabench.baselines.abstract_model import TabularModel
from multabench.baselines.kumo_tabular import KumoEstimator, KumoTabular
from multabench.baselines.preprocessing.feature_types import transform_feature_types
from multabench.baselines.preprocessing.target import transform_preprocess_y
from multabench.baselines.tabpfn import TabPFN3p5
from multabench.baselines.training.metrics import calculate_metric
from multabench.constants import SEED
from multabench.datasets.all_datasets import Modality, dataset_modality
from multabench.datasets.objects import MultimodalDataset
from multabench.embeddings.hub import (CachedEmbeddings, download_embeddings, embeds_text, encoder_inputs,
                                       input_values, read_embeddings)
from multabench.encoders.abstract_encoder import EmbeddingEncoder
from multabench.encoders.constants import ImageEncoder, TextEncoder
from multabench.encoders.dino.constants import DINO_LORA, LORA_IMAGE_TARGET_MODULES
from multabench.encoders.dino.dino_finetune import _load_fresh_dino
from multabench.encoders.dino.image_loading import load_images
from multabench.encoders.e5.constants import E5_LORA, E5_PASSAGE_PREFIX, LORA_TEXT_TARGET_MODULES
from multabench.encoders.e5.e5_finetune import _load_fresh_e5
from multabench.finetune import packed_lora as packed
from multabench.finetune.lora import TunableEncoder, finetuning_split
from multabench.interfaces.constants import MMVIEW_CACHES, MMViewCache
from multabench.utils.timing import embedding_step
from multabench.utils.warnings import suppress_channel_dimension_warning

N_VIEWS = 8
# Copy k is TAR's fine-tune with seed SEED + k, so copy 0 is TAR's own.
SEEDS = tuple(SEED + k for k in range(N_VIEWS))
# Runs read MMView's caches from here, in the Hub's layout: <dir>/embeddings-<cache>/<dataset>/...
CACHE_DIR_ENV = "MULTABENCH_MMVIEW_CACHES"
# A run's frozen encoder sets MMView's: (its layer cache, its adapter cache).
CACHES = {TextEncoder.E5_SMALL: (MMViewCache.E5_SMALL_LAYERS, MMViewCache.E5_SMALL_MMVIEW),
          TextEncoder.E5_LARGE: (MMViewCache.E5_LARGE_LAYERS, MMViewCache.E5_LARGE_MMVIEW),
          ImageEncoder.DINO_SMALL: (MMViewCache.DINO_SMALL_LAYERS, MMViewCache.DINO_SMALL_MMVIEW),
          ImageEncoder.DINO_LARGE: (MMViewCache.DINO_LARGE_LAYERS, MMViewCache.DINO_LARGE_MMVIEW)}


class Adapters:
    """The 8 fine-tuned copies, as compute_embeddings uses a tuned encoder: saved, then embedding each column."""

    def __init__(self, model: packed.PackedEncoder, cache: packed.PrefixCache, items: Dict[str, int]):
        self.model, self.cache, self.items = model, cache, items

    def save_pretrained(self, path: str):
        os.makedirs(path, exist_ok=True)
        torch.save({name: p.detach().cpu() for name, p, _ in self.model.trainable()}, join(path, "adapters.pt"))

    @embedding_step
    def embed(self, keys: List[str]) -> np.ndarray:
        items = np.array([self.items[key] for key in keys], dtype=np.int64)
        return packed.embed_packed(self.model, self.cache, items, l2_normalize=self.model.kind == packed.TEXT)


@embedding_step
def finetune_mmview(encoder: MMViewCache, x_train: DataFrame, y_train: Series, x: DataFrame, features: List[str],
                    dataset: MultimodalDataset, device: torch.device) -> Tuple[Adapters, None, dict]:
    """The 8 copies tuned together on the training rows' examples, as finetune_e5 and finetune_dino build them, then
    embedding x's inputs (the fold's train and test rows). x's test rows only go through the frozen layers, in eval
    mode, in the one frozen pass done before training, so they need no second one; training and validation read the
    training rows only, and no test label reaches this function."""
    packed.enable_tf32()
    packed.limit_gpu_memory(device)
    model_name = MMVIEW_CACHES[encoder].encoder_name
    keys = {col: encoder_inputs(encoder, col, list(dict.fromkeys(input_values(x, encoder, col)))) for col in features}
    if embeds_text(encoder):
        texts = transform_feature_types(x_train[features], numerical_features=set(), image_features=set())
        x_tr, x_val, y_tr, y_val = finetuning_split(x=texts, y=y_train, is_cls=dataset.is_cls)
        tokenizer, sequences = AutoTokenizer.from_pretrained(model_name), {}

        def items(texts: List[str]) -> np.ndarray:
            ids = tokenizer(texts, truncation=True, max_length=512)["input_ids"]
            return np.array([sequences.setdefault(tuple(seq), len(sequences)) for seq in ids], dtype=np.int64)

        def examples(rows: DataFrame, labels: Series) -> Tuple[np.ndarray, np.ndarray]:
            texts = [f"{col}: {str(rows.at[idx, col]).strip()}" for idx in rows.index for col in features]
            return (items([E5_PASSAGE_PREFIX + (t.strip() or " ") for t in texts]),
                    np.repeat(labels.loc[rows.index].to_numpy(), len(features)))

        (items_tr, lab_tr), (items_val, lab_val) = examples(x_tr, y_tr), examples(x_val, y_val)
        embed = {key: i for col in features for key, i in zip(keys[col], items(keys[col]))}
        seqs = list(sequences)
        lengths = np.array([len(seq) for seq in seqs], dtype=np.int64)

        def inputs(ids: np.ndarray) -> Dict[str, torch.Tensor]:
            tokens = torch.full((len(ids), int(lengths[ids].max())), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            for j, i in enumerate(ids):
                tokens[j, :lengths[i]], mask[j, :lengths[i]] = torch.as_tensor(seqs[i]), 1
            return {"input_ids": tokens.to(device), "attention_mask": mask.to(device)}

        tunable = TunableEncoder(lambda: _load_fresh_e5(device, model_name=model_name)[0],
                                 lambda l: [f"encoder.layer.{l}.{m}" for m in LORA_TEXT_TARGET_MODULES], None, None)
        kind, args = packed.TEXT, E5_LORA
    else:
        col, lengths = features[0], None
        x_tr, x_val, y_tr, y_val = finetuning_split(x=x_train[[col]], y=y_train, is_cls=dataset.is_cls)
        files, processor = keys[col], AutoImageProcessor.from_pretrained(model_name, use_fast=True)
        embed = {f: i for i, f in enumerate(files)}
        items_tr, items_val = (np.array([embed[f] for f in rows[col].astype(str)]) for rows in (x_tr, x_val))
        lab_tr, lab_val = y_tr.to_numpy(), y_val.to_numpy()

        def inputs(ids: np.ndarray) -> Dict[str, torch.Tensor]:
            with suppress_channel_dimension_warning():
                images = load_images([files[i] for i in ids], image_folder=dataset.image_folder)
                return {"pixel_values": processor(images=images, return_tensors="pt")["pixel_values"].to(device)}

        tunable = TunableEncoder(lambda: _load_fresh_dino(device, model_name=model_name),
                                 lambda l: [f"layer.{l}.{m}" for m in LORA_IMAGE_TARGET_MODULES], None, None)
        kind, args = packed.IMAGE, DINO_LORA
    labels = LabelEncoder().fit(lab_tr.ravel().astype(str))
    encode = lambda y: torch.tensor(labels.transform(y.ravel().astype(str)), dtype=torch.long)
    print(f"Packed LoRA: {N_VIEWS} copies of {model_name}, {len(items_tr)} train and {len(items_val)} validation "
          f"examples, {len(labels.classes_)} classes")
    model = packed.build_packed(tunable, kind, SEEDS, args, d_output=len(labels.classes_), device=device)
    cache = packed.PrefixCache(model, inputs, len(embed) if lengths is None else len(lengths), device, lengths)
    stats = packed.fit_packed(model, cache, items_tr, encode(lab_tr), items_val, encode(lab_val), args,
                              shuffle_seed=SEEDS[0])
    return Adapters(model, cache, embed), None, {**stats, "seeds": list(SEEDS)}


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
        return read_embeddings(download_embeddings(cache, self.dataset, data_dir=data_dir, **split))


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

    def predict(self, x: DataFrame) -> np.ndarray:
        """TabPFN averages its estimators' probabilities and regression means, so each view weighs as many."""
        return np.average([model.predict(x.copy()) for model in self.views], axis=0, weights=self.estimators)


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
        self.estimator = KumoEstimator(task="classification" if self.is_cls else "regression", size=inner.SIZE,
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
