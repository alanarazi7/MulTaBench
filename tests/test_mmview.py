import copy
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.datasets.objects import SupervisedTask
from multabench.embeddings.hub import CACHED_ENCODERS, CachedEmbeddings, encoder_inputs, is_tuned
from multabench.encoders import column_encoders
from multabench.encoders.constants import ImageEncoder, TextEncoder
from multabench.encoders.lighttar_encoder import lighttar_row_keys
from multabench.finetune.lora import TunableEncoder
from multabench.finetune.packed_lora import IMAGE, TEXT, PrefixCache, build_packed, embed_packed, fit_packed
from multabench.finetune.train_args import LoraArgs
from multabench.interfaces.mmview import MMView, view_slot
from multabench.interfaces.mmview_models import (MMVIEW_MODELS, MMViewKumoTabular, MMViewTabPOINT, patched_init,
                                                  view_members)
from multabench.interfaces.mmview_caches import LAYERS, SEEDS, list_mmview_jobs
from multabench.interfaces.mmview_hub import CACHE_DIR_ENV, ENCODERS, MMViewCache, download_mmview_cache

TEXT_DATASET, IMAGE_TEXT = MulTaBenchDatasetID.BIN_TEXT_FAKE_JOB_POSTING, MulTaBenchDatasetID.MUL_IMAGE_PETFINDER
CPU = torch.device("cpu")
ENCODERS_LAYERS = {encoder: cache for cache, encoder in ENCODERS.items() if cache.endswith("-layers")}


def test_systems_and_caches():
    assert {m.SHORT_NAME: m.MODEL_NAME for m in MMVIEW_MODELS}["mmviewtabpfn3p5"] == "MMView-TabPFN-3.5"
    assert len({m.SHORT_NAME for m in MMVIEW_MODELS}) == len(MMVIEW_MODELS) and SEEDS == (42, 43, 44, 45)
    assert {m.SHORT_NAME for m in MMVIEW_MODELS} >= {"mmviewcausilo15", "mmviewlimix2", "mmviewtabfm", "mmviewiclv2",
                                                     "mmviewtabpfn4", "mmviewtabpoint"}
    assert all(c not in CACHED_ENCODERS and is_tuned(ENCODERS[c]) == c.endswith("-mmview") for c in MMViewCache)
    jobs = {(job.encoder, job.dataset, job.fold) for job in list_mmview_jobs(datasets=[TEXT_DATASET, IMAGE_TEXT])}
    assert (MMViewCache.E5_SMALL_MMVIEW, TEXT_DATASET, 0) in jobs
    assert not any(c == MMViewCache.E5_SMALL_MMVIEW and d == IMAGE_TEXT for c, d, _ in jobs)
    assert {(MMViewCache.E5_LARGE_LAYERS, IMAGE_TEXT, None), (MMViewCache.DINO_SMALL_MMVIEW, IMAGE_TEXT, 4)} <= jobs
    assert encoder_inputs(ENCODERS[MMViewCache.E5_SMALL_LAYERS], "title", ["a"]) == ["passage: title: a"]
    assert LAYERS[MMViewCache.E5_LARGE_LAYERS] == tuple(range(24, 16, -1))


@pytest.mark.parametrize("k", [0, 4, 8])
def test_views_take_k_adapters_then_layers(k):
    assert [view_slot(v, k, True, 8) for v in range(8)] == [(True, v) for v in range(k)] + [(False, i) for i in
                                                                                             range(8 - k)]
    assert [view_slot(v, k, True, 2) for v in range(8)][k:] == [(False, i % 2) for i in range(8 - k)]
    assert [view_slot(v, k, False, 8) for v in range(8)][:k] == [(False, 0)] * k


class _Table(TabularModel):
    """A model that only keeps the table it is given."""
    MODEL_NAME, SHORT_NAME = "Table", "table"
    USE_VAL_SPLIT = USE_MEDIAN_FILLING = USE_CATEGORICAL_ENCODING = USE_TARGET_ENCODER = False
    USE_TEXT_EMBEDDINGS = True

    def initialize_model(self):
        return None

    def fit_internal(self, x_train, y_train, x_val=None, y_val=None):
        self.table = x_train


class _MMViewTable(MMView):
    TABULAR_MODEL = _Table

    def fit_views(self, x, y):
        for model in self.views:
            model.fit(x.copy(), y.copy())


@pytest.mark.parametrize("dataset, column, kind, encoder, n_layers", [
    (TEXT_DATASET, "title", "text", TextEncoder.E5_SMALL_LIGHTTAR_023, 8),
    (IMAGE_TEXT, "photo", "image", ImageEncoder.DINO_SMALL_LIGHTTAR_023, 2)])
def test_lighttar_takes_the_place_of_the_adapters(monkeypatch, dataset, column, kind, encoder, n_layers):
    """Views 0 to 3 read LightTAR's features, the others the frozen layers; no adapter cache is read."""
    rng = np.random.default_rng(0)
    cells = [f"{kind} number {i} of a column of its own" for i in range(60)]
    x, y = DataFrame({column: cells, "n": np.arange(60.0)}), Series(rng.integers(0, 2, size=60))
    names, features = [f"{column}__pca_0", f"{column}__pls_0"], rng.normal(size=(60, 2)).astype(np.float32)
    lighttar = CachedEmbeddings(inputs=lighttar_row_keys(x, [column]), embeddings=features,
                                meta={"features": [column], "names": names})
    frozen = TextEncoder.E5_SMALL if kind == "text" else ImageEncoder.DINO_SMALL
    layers = CachedEmbeddings(inputs=encoder_inputs(frozen, column, cells), meta={"features": [column]},
                              embeddings=rng.normal(size=(60, n_layers, 40)).astype(np.float32))
    monkeypatch.setattr(column_encoders, "cached_embeddings", lambda name, dataset, size, fold: {encoder: lighttar}[name])
    text_layers = CachedEmbeddings(inputs=[], embeddings=layers.embeddings[:0], meta={"features": []})
    caches = {ENCODERS_LAYERS[frozen]: layers, MMViewCache.E5_SMALL_LAYERS: layers if kind == "text" else text_layers}
    monkeypatch.setattr(MMView, "_read", lambda self, cache, per_fold=False: caches[cache])
    model = _MMViewTable(problem_type=SupervisedTask.BINARY, device=CPU, dataset=dataset, size="10k", fold=0, image_folder="images",
                         image_column=column if kind == "image" else None, **{f"{kind}_encoder": encoder})
    views = model._views()
    own = [getattr(view, f"{kind}_encoder") for view in views]
    assert own == [encoder] * 4 + [frozen] * 4
    fitted = []
    for view in views:
        blocks, embeddings = getattr(view, f"{kind}_embedder").fit(x, columns=[column], y=y)
        fitted.append(embeddings[column])
    for v in range(4):
        np.testing.assert_array_equal(fitted[v], features)
        np.testing.assert_array_equal(fitted[4 + v], layers.embeddings[:, v % n_layers])


def test_patched_init_changes_the_arguments_then_restores():
    from sklearn.base import BaseEstimator, clone

    class Ensemble(BaseEstimator):
        def __init__(self, n_estimators=8, random_state=42):
            self.n_estimators, self.random_state = n_estimators, random_state

    with patched_init([Ensemble], lambda kwargs: {**kwargs, "n_estimators": 1, "random_state": 45}):
        model = Ensemble(random_state=0)
        assert model.get_params() == {"n_estimators": 1, "random_state": 45} == clone(model).get_params()
    assert Ensemble().get_params() == {"n_estimators": 8, "random_state": 42}


@pytest.mark.parametrize("total, expected", [(4, [1, 0, 1, 0, 1, 0, 1, 0]), (8, [1] * 8), (32, [4] * 8)])
def test_views_never_add_members(total, expected):
    assert view_members(total) == expected


def _fake_tabpoint(monkeypatch):
    package, predict, protocol = (ModuleType(f"tabpoint{part}") for part in ("", "._impl.predict", "._impl.protocol"))
    package._impl = impl = ModuleType("tabpoint._impl")
    impl.predict, impl.protocol = predict, protocol
    for module in (package, impl, predict, protocol):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return predict, protocol


def _tabpoint_views(protocol, n_classes):
    """Eight views predicting through the package, again when it runs out of memory."""
    def view_predict(view):
        try:
            return protocol.diffusion_predict(view)
        except MemoryError:
            return protocol.diffusion_predict(view)

    return SimpleNamespace(is_cls=n_classes > 0, views=[SimpleNamespace(
        d_output=n_classes or 1, predict=lambda x, view=view: view_predict(view)) for view in range(8)])


PASS_VIEWS = pytest.mark.parametrize("n_passes, views", [(8, range(8)), (4, (0, 2, 4, 6))])


@PASS_VIEWS
def test_tabpoint_regression_passes_read_their_own_view(monkeypatch, n_passes, views):
    predict, protocol = _fake_tabpoint(monkeypatch)
    computed, failures = [], [3]

    def compute(view, i):
        if i in failures:
            failures.remove(i)
            raise MemoryError
        computed.append((view, i))
        return 10. ** i * (view + 1)

    predict.regress_validated = compute
    protocol.diffusion_predict = lambda view: sum(predict.regress_validated(view, i) for i in range(n_passes))
    pooled = MMViewTabPOINT.predict(_tabpoint_views(protocol, 0), np.zeros(1))
    assert computed == [(view, i) for i, view in enumerate(views)] and not failures
    assert pooled == sum(10. ** i * (view + 1) for i, view in enumerate(views))


@PASS_VIEWS
@pytest.mark.parametrize("n_classes, name", [(3, "classify"), (12, "classify_ecoc")])
def test_tabpoint_class_order_follows_each_views_columns(monkeypatch, n_passes, views, n_classes, name):
    predict, protocol = _fake_tabpoint(monkeypatch)
    owner = protocol if name == "classify_ecoc" else predict
    computed, failures = [], [3]
    probabilities = np.random.default_rng(0).dirichlet(np.ones(n_classes), size=(8, 5))  # of each view, for 5 rows
    order = lambda view, i: np.random.default_rng([10 + view, i]).permutation(n_classes)  # view has 10 + view columns

    def compute(view, support, query, i, k):
        if i in failures:
            failures.remove(i)
            raise MemoryError
        computed.append((view, i))
        return probabilities[view][:, np.argsort(order(view, i))]

    def diffusion_predict(view):
        passes = [getattr(owner, name)(view, None, np.zeros(5), i, n_classes)[:, order(view, i)]
                  for i in range(n_passes)]
        return _pool(passes)

    setattr(owner, name, compute)
    protocol.diffusion_predict = diffusion_predict
    pooled = MMViewTabPOINT.predict(_tabpoint_views(protocol, n_classes), np.zeros(1))
    assert computed == [(view, i) for i, view in enumerate(views)] and not failures
    np.testing.assert_allclose(pooled, _pool([probabilities[view] for view in views]))


def _pool(passes):
    """TabPOINT's pool of classification passes: the normalized mean of their log-probabilities."""
    p = np.exp(np.mean(np.log(passes), axis=0))
    return p / p.sum(-1, keepdims=True)


def test_runs_read_the_cache_directory_if_set(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    path = download_mmview_cache(MMViewCache.E5_SMALL_MMVIEW, TEXT_DATASET, size="10k", fold=2)
    assert path == str(tmp_path / "embeddings-e5-small-mmview" / TEXT_DATASET.value / "10k" / "fold_2")
    assert CACHE_DIR_ENV not in MMViewKumoTabular.REQUIRED_ENV


def _packed(kind):
    from transformers import BertConfig, BertModel, DINOv3ViTConfig, DINOv3ViTModel
    torch.manual_seed(0)
    if kind == TEXT:
        base = BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
                                    intermediate_size=32, max_position_embeddings=32)).eval()
        modules = lambda l: [f"encoder.layer.{l}.attention.self.query", f"encoder.layer.{l}.output.dense"]
    else:
        base = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
                                              intermediate_size=32, image_size=32, patch_size=8,
                                              num_register_tokens=2)).eval()
        modules = lambda l: [f"layer.{l}.attention.q_proj", f"layer.{l}.mlp.up_proj"]
    encoder = TunableEncoder(lambda: copy.deepcopy(base), modules, None, None)
    model = build_packed(encoder, kind, [42, 43, 44], LoraArgs(learning_rate=1e-2, epochs=5, layers=2, batch_size=16),
                         d_output=3, device=CPU)
    with torch.no_grad():  # non-zero B, so the adapters matter
        for name in model.adapted:
            model.backbone.get_submodule(name).lora_B.normal_()
    return model, base


def _text_inputs(sequences):
    lengths = np.array([len(s) for s in sequences])

    def inputs(ids):
        tokens = torch.zeros(len(ids), int(lengths[ids].max()), dtype=torch.long)
        for j, i in enumerate(ids):
            tokens[j, :lengths[i]] = torch.tensor(sequences[i])
        return {"input_ids": tokens, "attention_mask": (tokens > 0).long()}
    return inputs, lengths


@pytest.mark.parametrize("kind", [TEXT, IMAGE])
def test_packed_copies_equal_their_own_lora_model(kind):
    from peft import LoraConfig, get_peft_model
    model, base = _packed(kind)
    if kind == TEXT:
        inputs, lengths = _text_inputs([[1, 5, 7, 2], [1, 9, 2], [1, 3, 4, 6, 8, 2]])
    else:
        pixels, lengths = torch.randn(5, 3, 32, 32), None
        inputs = lambda ids: {"pixel_values": pixels[ids]}
    n, ids = (5, np.arange(5)) if lengths is None else (3, np.arange(3))
    cache = PrefixCache(model, inputs, n, CPU, lengths, rows_per_batch=3)
    with torch.no_grad():
        packed = model.features(cache.captured(ids), torch.arange(3))
    for k in range(3):
        peft = get_peft_model(copy.deepcopy(base), LoraConfig(r=16, lora_alpha=32, target_modules=model.adapted)).eval()
        with torch.no_grad():
            for name in model.adapted:
                peft.base_model.model.get_submodule(name).lora_A["default"].weight.copy_(
                    model.backbone.get_submodule(name).lora_A[k])
                peft.base_model.model.get_submodule(name).lora_B["default"].weight.copy_(
                    model.backbone.get_submodule(name).lora_B[k])
            last = peft(**inputs(ids)).last_hidden_state
        mask = inputs(ids)["attention_mask"].unsqueeze(-1).float() if kind == TEXT else None
        expected = last[:, 0] if kind == IMAGE else (last * mask).sum(1) / mask.sum(1)
        torch.testing.assert_close(packed[k], expected, atol=1e-5, rtol=1e-4)


def test_fine_tune_is_the_same_with_the_frozen_layers_rerun():
    rng = np.random.default_rng(0)
    inputs, lengths = _text_inputs([[1, *rng.integers(3, 50, size=rng.integers(2, 8)), 2] for _ in range(60)])
    labels, items, out = torch.from_numpy(lengths % 3), np.arange(60), []
    for rerun in (False, True):
        model, _ = _packed(TEXT)
        cache = PrefixCache(model, inputs, 60, CPU, lengths)
        if rerun:
            cache.store = None
        stats = fit_packed(model, cache, items[:45], labels[:45], items[45:], labels[45:],
                           LoraArgs(learning_rate=1e-2, epochs=5, layers=2, batch_size=16), 42, log=lambda s: None)
        assert all(np.isfinite(stats["best_val_loss"]))
        out.append(embed_packed(model, cache, items, l2_normalize=True))
    assert out[0].shape == (60, 3, 16)
    np.testing.assert_allclose(out[0], out[1], atol=1e-4)
