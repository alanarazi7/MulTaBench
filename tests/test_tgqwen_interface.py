from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from pandas import DataFrame, Series

from multabench.benchmark.splits import Size
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.datasets.objects import SupervisedTask
from multabench.embeddings import compute
from multabench.embeddings.hub import CACHED_ENCODERS, DEFAULT_ENCODERS, embeds_dataset, is_tuned, read_embeddings, \
    write_embeddings
from multabench.interfaces.case import case_interface
from multabench.interfaces.case.models import CASE_MODELS
from multabench.interfaces.constants import Interface
from multabench.interfaces.tgqwen import rows
from multabench.interfaces.tgqwen.models import TGQWEN_MODELS, TgQwenKumoTabular
from multabench.interfaces.tgqwen.rows import tgqwen_row_keys, tgqwen_rows

TEXT = MulTaBenchDatasetID.BIN_TEXT_FAKE_JOB_POSTING


def table(n=40):
    rng = np.random.default_rng(0)
    return DataFrame({"title": [f"title {i}" for i in range(n)],
                      "city": pd.Categorical(rng.choice(["Paris", "Lyon", "Nice"], n)),
                      "price": rng.normal(size=n)}, index=np.arange(100, 100 + n))


def test_keys_are_the_cells_as_text_and_missing_ones_null():
    x = DataFrame({"title": ["a\tb", None], "city": pd.Categorical(["P", None]), "n": [1.5, None]})
    assert tgqwen_row_keys(x) == ['["a\\tb", "P", "1.5"]', "[null, null, null]"]


def test_tgqwen_is_cached_per_fold_on_text_datasets_only():
    assert Interface.TGQWEN in CACHED_ENCODERS and Interface.TGQWEN not in DEFAULT_ENCODERS
    assert is_tuned(Interface.TGQWEN) and embeds_dataset(Interface.TGQWEN, TEXT)
    assert not embeds_dataset(Interface.TGQWEN, MulTaBenchDatasetID.MUL_IMAGE_PETFINDER)


def test_the_prefix_cache_is_copied_per_row_and_the_original_kept():
    layer = SimpleNamespace(keys=torch.ones(1, 2, 5, 3), state=torch.zeros(1, 4, 4), offset=torch.arange(5), seen=5)
    cache = SimpleNamespace(layers=[layer], name="hybrid")
    copied = rows._repeat_cache(cache, 3)
    assert copied.layers[0].keys.shape == (3, 2, 5, 3) and copied.layers[0].state.shape == (3, 4, 4)
    assert copied.layers[0].offset.shape == (5,) and copied.layers[0].seen == 5 and copied.name == "hybrid"
    assert cache.layers[0].keys.shape == (1, 2, 5, 3)


class Recorder:
    """Stands in for the wrapped model: keeps the input TG-Qwen gives it."""

    def __init__(self, **kwargs):
        self.inputs = []

    def fit(self, x, y):
        self.inputs.append(x)

    def predict(self, x):
        self.inputs.append(x)
        return np.zeros(len(x))


@pytest.fixture
def cached(monkeypatch, tmp_path):
    def embed(tg, x):
        return np.column_stack([x["price"], x["title"].str.len(), np.random.default_rng(0).normal(size=(len(x), 38))])
    monkeypatch.setattr(compute, "embed_tgqwen_rows", embed)
    inputs, embeddings, _ = compute._encode_tgqwen_rows(table(), tg=None)
    write_embeddings(str(tmp_path), inputs=inputs, embeddings=embeddings, meta={}, dtype=np.float16)
    cache, calls = read_embeddings(str(tmp_path)), []

    def cached_embeddings(encoder, dataset, size=None, fold=None):
        calls.append((encoder, dataset, size, fold))
        return cache
    monkeypatch.setattr(case_interface, "cached_embeddings", cached_embeddings)
    return calls


def test_the_wrapped_model_gets_its_own_input_and_32_tgqwen_components(cached, monkeypatch):
    x, y = table(), Series(np.tile(["no", "yes"], 20), index=table().index)
    monkeypatch.setattr(TgQwenKumoTabular, "TABULAR_MODEL", Recorder)
    tg = TgQwenKumoTabular(problem_type=SupervisedTask.BINARY, device="cpu", image_column=None, dataset=TEXT,
                           size=Size.TEN_K, fold=3)
    tg.fit(x.iloc[:36], y.iloc[:36])
    tg.predict(x.iloc[36:])
    train, test = tg.tabular_model.inputs
    assert list(train.columns) == list(x.columns) + [f"lm_pca_{i}" for i in range(32)]
    assert list(test.columns) == list(train.columns) and list(test.index) == list(x.index[36:])
    assert cached == [(Interface.TGQWEN, TEXT, Size.TEN_K, 3)]
    assert np.allclose(tgqwen_rows(tg.cache, x.iloc[[1, 0]])[:, 0], x["price"].iloc[[1, 0]], atol=1e-2)


def test_tgqwen_wraps_the_models_case_wraps():
    assert [m.TABULAR_MODEL for m in TGQWEN_MODELS] == [m.TABULAR_MODEL for m in CASE_MODELS]
    assert (TgQwenKumoTabular.MODEL_NAME, TgQwenKumoTabular.SHORT_NAME) == ("TGQwen-Kumo-Tabular", "tgqwenkumo")
    assert all(m.ENV == m.TABULAR_MODEL.ENV and m.NEEDS_GPU == m.TABULAR_MODEL.NEEDS_GPU for m in TGQWEN_MODELS)
