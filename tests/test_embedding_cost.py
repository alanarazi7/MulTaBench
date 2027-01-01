import pandas as pd

from multabench.leaderboard.embedding_cost import EMBEDDING_COST_CSV, with_tar_encode_times
from multabench.leaderboard.export import ENCODING, ENTRY, cost
from multabench.result_keys import ResultKey, RunStatus


def test_frozen_caches_take_the_tuned_caches_mean_encoding_time():
    caches = pd.DataFrame({"dataset": ["A", "A", "A", "B"], "encoder": ["e5-small", "e5-small-tar", "e5-small-tar",
                                                                        "e5-small"],
                           "fold": [None, 0, 1, None], "encode_s_per_1k": [9.0, 2.0, 4.0, 7.0]})
    assert with_tar_encode_times(caches)["encode_s_per_1k"].tolist() == [3.0, 2.0, 4.0, 7.0]


def test_large_frozen_caches_keep_their_own_encoding_time():
    caches = pd.DataFrame({"dataset": ["A", "A"], "encoder": ["e5-large", "e5-large-tar"], "fold": [None, 0],
                           "encode_s_per_1k": [9.0, 2.0]})
    assert with_tar_encode_times(caches)["encode_s_per_1k"].tolist() == [9.0, 2.0]


def test_small_and_large_lighttar_caches_take_their_frozen_twins_time():
    encoders = ["e5-small", "e5-small-tar", "e5-small-lighttar-023", "e5-large", "e5-large-lighttar-023"]
    caches = pd.DataFrame({"dataset": ["A"] * 5, "encoder": encoders,
                           "fold": [None, 0, None, None, None], "encode_s_per_1k": [9.0, 2.0, 5.0, 3.0, 8.0]})
    assert with_tar_encode_times(caches)["encode_s_per_1k"].tolist() == [2.0, 2.0, 2.0, 3.0, 3.0]


def test_lighttar_caches_take_their_frozen_twins_time_and_keep_their_fit():
    caches = pd.DataFrame({"dataset": ["A"] * 3, "encoder": ["dino-small", "dino-small-tar", "dino-small-lighttar-023"],
                           "fold": [None, 0, 0], "encode_s_per_1k": [9.0, 2.0, 0.5],
                           "finetune_s_per_1k": [0.0, 30.0, 8.0]})
    out = with_tar_encode_times(caches)
    assert out["encode_s_per_1k"].tolist() == [2.0, 2.0, 2.0]
    assert out["finetune_s_per_1k"].tolist() == [0.0, 30.0, 8.0]


def test_every_frozen_image_cache_has_a_tuned_twin():
    caches = with_tar_encode_times(pd.read_csv(EMBEDDING_COST_CSV))
    frozen = caches[caches["encoder"] == "dino-small"].set_index("dataset")["encode_s_per_1k"]
    tuned = caches[caches["encoder"] == "dino-small-tar"].groupby("dataset")["encode_s_per_1k"].mean()
    assert frozen.sort_index().equals(tuned.loc[frozen.index].sort_index())


def test_mmview_on_lighttar_pays_the_frozen_layers_encoding_and_lighttars_fit(tmp_path):
    caches = pd.DataFrame([("e5-small-layers", None, 3.0, 0.0), ("e5-small-mmview", 0, 0.5, 90.0),
                           ("e5-small-lighttar-023", 0, 0.7, 5.0), ("e5-small", None, 2.0, 0.0)],
                          columns=["encoder", "fold", "encode_s_per_1k", "finetune_s_per_1k"])
    path = tmp_path / "embedding_cost.csv"
    caches.assign(dataset="BIN_TEXT_IMDB_GENRE", gpu="A100").to_csv(path, index=False)
    run = {ResultKey.STATUS: RunStatus.OK, ResultKey.DATASET: "BIN_TEXT_IMDB_GENRE", ResultKey.FOLD: 0,
           ResultKey.IMAGE_ENCODER: None, ResultKey.N_TRAIN: 533, ResultKey.N_TEST: 267,
           ResultKey.TRAIN_TIME_PER_1K: 1.0, ResultKey.INFERENCE_TIME_PER_1K: 1.0,
           ResultKey.TRAIN_EMBEDDING_TIME_PER_1K: 0.0, ResultKey.INFERENCE_EMBEDDING_TIME_PER_1K: 0.0,
           ResultKey.GPU_TYPE: "H100", ResultKey.CPU_NAME: "Xeon", ResultKey.MODEL: "TabICLv2", ENCODING: "mmview"}
    runs = pd.DataFrame([{**run, ResultKey.TEXT_ENCODER: "e5-small", ENTRY: "LoRA views"},
                         {**run, ResultKey.TEXT_ENCODER: "e5-small-lighttar-023", ENTRY: "LightTAR views"}])
    paid = cost(runs, str(path)).query("tier == 'all' and task == 'all' and modality == 'text'").set_index(ENTRY)
    assert paid.loc["LoRA views", ["text_encode_s_per_1k", "finetune_s_per_1k"]].tolist() == [3.5, 90.0]
    assert paid.loc["LightTAR views", ["text_encode_s_per_1k", "finetune_s_per_1k"]].tolist() == [3.0, 5.0]
