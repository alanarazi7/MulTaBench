import os

import numpy as np
import pandas as pd
import pytest

from multabench.benchmark.selected import END_TO_END_MODELS, ON_REQUEST_ENCODINGS, SELECTED_MODELS
from multabench.leaderboard.export import (ENCODINGS, ENTRY, FROZEN_ONLY, NOT_RUN, RAW_IMAGE_MODELS, SPACE_DATA_DIR,
                                           WRAPS_SOME, _encoding_board, cost, encoding_leaderboards, leaderboards,
                                           load_entries, missing, per_dataset)
from multabench.result_keys import ResultKey, RunStatus


@pytest.fixture(scope="module")
def runs():
    return load_entries()


@pytest.fixture(scope="module")
def boards(runs):
    return leaderboards(runs, bootstraps=2)


@pytest.fixture(scope="module")
def costs(runs):
    return cost(runs)


def test_the_space_leaderboards_follow_the_results(boards):
    shown = pd.read_csv(os.path.join(SPACE_DATA_DIR, "leaderboards.csv"))
    assert len(boards.groupby(["tier", "task", "modality"])) == 3 * 3 * 3
    # Entries whose Elo ties can sort either way from one machine to another, so the boards are compared by entry.
    key = ["tier", "task", "modality", ENTRY]
    shown, boards = shown.set_index(key).sort_index(), boards.set_index(key).sort_index()
    assert shown.index.equals(boards.index)
    for column in [ResultKey.MODEL, "encoding", "datasets"]:
        assert (shown[column] == boards[column]).all()
    assert np.allclose(shown["elo"], boards["elo"], atol=1e-3)


def test_the_space_encoding_boards_follow_the_results(runs):
    shown = pd.read_csv(os.path.join(SPACE_DATA_DIR, "encodings.csv"))
    boards = encoding_leaderboards(runs, bootstraps=2)
    assert len(boards.groupby(["tier", "task", "modality"])) == 3 * 3 * 3
    # Tied encodings can sort either way from one machine to another, so the boards are compared by encoding.
    key = ["tier", "task", "modality", "encoding"]
    shown, boards = shown.set_index(key).sort_index(), boards.set_index(key).sort_index()
    assert shown.index.equals(boards.index)
    for column in ["datasets", "models"]:
        assert (shown[column] == boards[column]).all()
    assert np.allclose(shown["elo"], boards["elo"], atol=1e-3)


def test_a_model_without_the_on_request_encodings_stays_on_the_encoding_board(runs):
    sub = runs[runs[ResultKey.MODEL].isin(["LightGBM", "TabPOINT"]) & (runs[ResultKey.STATUS] == RunStatus.OK)
               & ~runs["encoding"].isin(WRAPS_SOME)]
    lacking = sub[(sub[ResultKey.MODEL] != "TabPOINT") | ~sub["encoding"].isin(ON_REQUEST_ENCODINGS)]
    assert (_encoding_board(lacking, bootstraps=2)["models"] == 2).all()


def test_each_model_reading_embeddings_has_an_entry_per_encoding(runs):
    encodings = runs.groupby(ResultKey.MODEL)["encoding"].unique().map(sorted)
    end_to_end = sorted(END_TO_END_MODELS)
    assert set(encodings[end_to_end].map(tuple)) == {("end-to-end",)}
    encodings = encodings.drop(end_to_end)
    not_run = missing(runs).query("reason in [@NOT_RUN, @FROZEN_ONLY]").groupby(ResultKey.MODEL)["encoding"].unique()
    for model, found in encodings.items():
        expected = [e for e in ENCODINGS if e not in {*WRAPS_SOME, *ON_REQUEST_ENCODINGS} or e in found]
        assert sorted([*found, *not_run.get(model, [])]) == sorted(expected), model


def test_the_space_marks_the_selected_models():
    models = pd.read_csv(os.path.join(SPACE_DATA_DIR, "models.csv"))
    assert set(models[models["selected"] == "yes"]["model"]) == SELECTED_MODELS


def test_the_space_per_dataset_results_follow_the_results(runs):
    shown = pd.read_csv(os.path.join(SPACE_DATA_DIR, "per_dataset.csv"))
    assert np.allclose(shown[ResultKey.TEST_ERROR], per_dataset(runs)[ResultKey.TEST_ERROR], rtol=1e-5, atol=1e-6)


def test_the_space_missing_runs_follow_the_results(runs):
    shown = pd.read_csv(os.path.join(SPACE_DATA_DIR, "missing.csv"))
    assert shown.fillna("").equals(missing(runs).fillna(""))


def test_the_space_cost_follows_the_results(costs):
    key = ["tier", "task", "modality", ENTRY]
    shown = pd.read_csv(os.path.join(SPACE_DATA_DIR, "cost.csv")).set_index(key).sort_index()
    computed = costs.set_index(key).sort_index()
    assert len(computed.groupby(["tier", "task", "modality"])) == 3 * 3 * 3
    assert shown.index.equals(computed.index)
    for column in ["train_s_per_1k", "inference_s_per_1k", "finetune_s_per_1k", "text_encode_s_per_1k",
                   "image_encode_s_per_1k"]:
        assert np.allclose(shown[column], computed[column], atol=1e-3)


def test_raw_text_models_pay_no_text_encoding(costs):
    encode = costs.query("tier == 'all' and task == 'all' and modality == 'all'").set_index(ENTRY)
    assert (encode.loc[["ConTextTab", "TabSTAR-v1.1"], "text_encode_s_per_1k"] == 0).all()
    assert (encode.drop(["ConTextTab", "TabSTAR-v1.1"])["text_encode_s_per_1k"] > 0).all()
    assert (encode["image_encode_s_per_1k"] > 0).all()


def test_raw_image_models_are_rated_only_on_image_boards_and_pay_no_image_encoding(boards, costs):
    assert set(boards[boards[ENTRY].isin(RAW_IMAGE_MODELS)]["modality"]) == {"image"}
    encode = costs.query("tier == 'all' and task == 'all'").set_index(ENTRY).loc[RAW_IMAGE_MODELS]
    assert (encode["image_encode_s_per_1k"] == 0).all() and (encode["text_encode_s_per_1k"] > 0).all()


def test_the_text_boards_pay_no_image_encoding(costs):
    assert (costs[costs["modality"] == "text"]["image_encode_s_per_1k"] == 0).all()


def test_every_model_has_a_developer_logo_and_link(runs):
    from benchmark import BASELINES

    models = pd.read_csv(os.path.join(SPACE_DATA_DIR, "models.csv"))
    assert models[ResultKey.MODEL].is_unique
    assert set(runs[ResultKey.MODEL]) <= set(models[ResultKey.MODEL]) <= {m.MODEL_NAME for m in BASELINES}
    logos = os.path.join(os.path.dirname(SPACE_DATA_DIR), "assets", "logos")
    assert all(os.path.isfile(os.path.join(logos, logo)) for logo in models["logo"])
    assert models["link"].str.startswith("https://").all()


def test_only_tar_lighttar_and_mmview_entries_pay_fine_tuning(costs):
    """LightTAR pays its fit and transform as fine-tuning, see with_tar_encode_times; MMView its copies' fine-tuning."""
    finetune = costs.set_index("encoding")["finetune_s_per_1k"]
    tar = [e for e in ENCODINGS if e.endswith("tar") or e in WRAPS_SOME]
    assert (finetune.loc[tar] > 0).all() and (finetune.drop(tar) == 0).all()
