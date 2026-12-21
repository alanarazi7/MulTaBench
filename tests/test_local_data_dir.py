import json
import os
import stat
from os.path import join

import numpy as np
import pandas as pd
import pytest

from multabench.benchmark import load
from multabench.benchmark.load import data_dir_files, load_embeddings, load_split, load_target
from multabench.benchmark.splits import SPLITS, Size
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.encoders.constants import ImageEncoder, TextEncoder
from multabench.embeddings import hub
from multabench.embeddings.hub import embeddings_dir, encoder_inputs, input_values, repo_name, write_embeddings

TEXT = MulTaBenchDatasetID.BIN_TEXT_FAKE_JOB_POSTING
IMAGE = MulTaBenchDatasetID.BIN_IMAGE_OASIS_ALZHEIMERS


def _write_dataset(data_dir, dataset_id=TEXT, images=False):
    """A text dataset with a title column, or an image dataset with an img column of file names."""
    is_image = dataset_id == IMAGE
    col = "img" if is_image else "title"
    values = [f"images/{i % 7}.jpg" if is_image else (f"t{i % 7}" if i % 9 else None) for i in range(60)]
    x = pd.DataFrame({col: values, "label": [i % 2 for i in range(60)]})
    path = join(data_dir, dataset_id.value)
    os.makedirs(path)
    x.to_parquet(join(path, "data.parquet"))
    with open(join(path, "metadata.json"), "w") as f:
        json.dump({"target": "label", "image_col": col if is_image else None}, f)
    if images:
        os.makedirs(join(path, "images"))
    return x


def _write_embeddings(data_dir, x, encoder, size=None, fold=None, dataset_id=TEXT):
    col = "img" if dataset_id == IMAGE else "title"
    inputs = sorted(set(encoder_inputs(encoder, col, input_values(x, encoder, col))))
    vectors = np.random.default_rng(0).normal(size=(len(inputs), 4)).astype(np.float32)
    path = join(data_dir, repo_name(encoder), embeddings_dir(dataset_id, size=size, fold=fold))
    write_embeddings(path, inputs=inputs, embeddings=vectors, meta={"features": [col]})


@pytest.fixture
def data_dir(tmp_path):
    x = _write_dataset(str(tmp_path))
    _write_embeddings(str(tmp_path), x, TextEncoder.E5_SMALL)
    _write_embeddings(str(tmp_path), x, TextEncoder.E5_SMALL_TAR, size=Size.TEN_K, fold=2)
    return str(tmp_path)


def _hub_serves(monkeypatch, data_dir):
    """snapshot_download returns the local repo folder, as if the Hub held the same files."""
    serve = lambda repo_id, **kwargs: join(data_dir, repo_id.split("/")[-1])
    monkeypatch.setattr(load, "snapshot_download", serve)
    monkeypatch.setattr(hub, "snapshot_download", serve)


def _no_hub(monkeypatch):
    def offline(**kwargs):
        raise AssertionError("downloaded from the Hub")
    monkeypatch.setattr(load, "snapshot_download", offline)
    monkeypatch.setattr(hub, "snapshot_download", offline)


def test_a_local_copy_gives_the_hubs_split(monkeypatch, data_dir):
    _hub_serves(monkeypatch, data_dir)
    expected = load_split(TEXT, fold=1)
    _no_hub(monkeypatch)
    split = load_split(TEXT.name, fold=1, data_dir=data_dir)
    pd.testing.assert_frame_equal(split.x_train, expected.x_train)
    pd.testing.assert_series_equal(split.y_test, expected.y_test)
    assert split.task_type == expected.task_type
    y, task_type = load_target(TEXT, data_dir=data_dir)
    pd.testing.assert_series_equal(y, pd.concat([expected.y_train, expected.y_test]).sort_index())
    assert task_type == expected.task_type


@pytest.mark.parametrize("encoder, fold", [("e5-small", 1), ("e5-small-tar", 2)])
def test_a_local_copy_gives_the_hubs_embeddings(monkeypatch, data_dir, encoder, fold):
    _hub_serves(monkeypatch, data_dir)
    expected = load_embeddings(TEXT, fold=fold, encoder=encoder)
    _no_hub(monkeypatch)
    embeddings = load_embeddings(TEXT, fold=fold, encoder=encoder, data_dir=data_dir)
    np.testing.assert_array_equal(embeddings.train["title"], expected.train["title"])
    np.testing.assert_array_equal(embeddings.test["title"], expected.test["title"])


def test_a_missing_file_names_its_path(monkeypatch, data_dir):
    _no_hub(monkeypatch)
    with pytest.raises(FileNotFoundError, match=join("embeddings-e5-small-tar", TEXT.value, "10k", "fold_0")):
        load_embeddings(TEXT, fold=0, encoder="e5-small-tar", data_dir=data_dir)
    os.remove(join(data_dir, TEXT.value, "metadata.json"))
    with pytest.raises(FileNotFoundError, match=join(TEXT.value, "metadata.json")):
        load_split(TEXT, fold=0, data_dir=data_dir)


def test_an_image_dataset_needs_its_images_extracted(monkeypatch, tmp_path):
    _no_hub(monkeypatch)
    _write_dataset(str(tmp_path), dataset_id=IMAGE)
    with pytest.raises(FileNotFoundError, match=join(IMAGE.value, "images")):
        load_split(IMAGE, fold=0, data_dir=str(tmp_path))


def test_a_read_only_copy_loads(monkeypatch, data_dir):
    _no_hub(monkeypatch)
    for root, dirs, files in os.walk(data_dir):
        for name in files:
            os.chmod(join(root, name), stat.S_IRUSR)
        os.chmod(root, stat.S_IRUSR | stat.S_IXUSR)
    try:
        load_split(TEXT, fold=0, data_dir=data_dir)
        load_embeddings(TEXT, fold=0, encoder="e5-small", data_dir=data_dir)
    finally:
        for root, dirs, files in os.walk(data_dir):
            os.chmod(root, stat.S_IRWXU)


def test_without_images_the_hub_serves_only_the_table(monkeypatch, tmp_path):
    _write_dataset(str(tmp_path), dataset_id=IMAGE)
    asked = []

    def serve(repo_id, **kwargs):
        asked.append(kwargs.get("allow_patterns"))
        return join(str(tmp_path), repo_id.split("/")[-1])
    monkeypatch.setattr(load, "snapshot_download", serve)
    monkeypatch.setattr(load, "extract_images", lambda dir_path: pytest.fail("extracted the images"))
    split = load_split(IMAGE, fold=0, with_image_files=False)
    assert split.image_folder is None and split.image_column == "img"
    assert all(patterns == ["data.parquet", "metadata.json"] for patterns in asked)


def test_an_image_dataset_loads_without_its_images(monkeypatch, tmp_path):
    _no_hub(monkeypatch)
    without, with_images = str(tmp_path / "without"), str(tmp_path / "with")
    x = _write_dataset(without, dataset_id=IMAGE)
    _write_dataset(with_images, dataset_id=IMAGE, images=True)
    _write_embeddings(without, x, ImageEncoder.DINO_SMALL, dataset_id=IMAGE)
    split = load_split(IMAGE, fold=0, data_dir=without, with_image_files=False)
    expected = load_split(IMAGE, fold=0, data_dir=with_images)
    assert split.image_folder is None and expected.image_folder == join(with_images, IMAGE.value)
    pd.testing.assert_frame_equal(split.x_train, expected.x_train)
    pd.testing.assert_series_equal(split.y_test, expected.y_test)
    with pytest.raises(FileNotFoundError, match=join(IMAGE.value, "images")):
        load_split(IMAGE, fold=0, data_dir=without)
    embeddings = load_embeddings(IMAGE, fold=0, encoder="dino-small", data_dir=without)
    assert embeddings.train["img"].shape == (len(split.x_train), 4)


def _files(data_dir):
    return sorted(os.path.relpath(join(root, f), data_dir) for root, dirs, files in os.walk(data_dir) for f in files)


def test_data_dir_files_lists_what_the_loaders_read(monkeypatch, tmp_path):
    _no_hub(monkeypatch)
    data_dir = str(tmp_path)
    x = _write_dataset(data_dir)
    _write_embeddings(data_dir, x, TextEncoder.E5_SMALL)
    for fold in range(SPLITS):
        _write_embeddings(data_dir, x, TextEncoder.E5_SMALL_TAR, size=Size.TEN_K, fold=fold)
        load_embeddings(TEXT, fold=fold, encoder="e5-small-tar", data_dir=data_dir)
    assert sorted(data_dir_files(TEXT.name, encoders=["e5-small", "e5-small-tar"])) == _files(data_dir)


def test_data_dir_files_skips_encoders_the_dataset_does_not_use():
    files = data_dir_files(IMAGE, encoders=["e5-small-tar", "dino-small"])
    assert files == [join(IMAGE.value, "data.parquet"), join(IMAGE.value, "metadata.json"), join(IMAGE.value, "images"),
                     join("embeddings-dino-small", IMAGE.value, "embeddings.npz"),
                     join("embeddings-dino-small", IMAGE.value, "meta.json")]
    assert join(IMAGE.value, "images") not in data_dir_files(IMAGE, encoders=[], with_image_files=False)


@pytest.mark.parametrize("image_encoder, reads_files, with_images", [(ImageEncoder.DINO_SMALL_LIGHTTAR, False, False),
                                                                     (None, False, True),
                                                                     (ImageEncoder.DINO_SMALL_LIGHTTAR, True, True)])
def test_the_benchmark_fetches_image_files_only_when_needed(monkeypatch, image_encoder, reads_files, with_images):
    from multabench.baselines.benchmarks import evaluate
    asked = []

    def stop(dataset_id, with_image_files=True):
        asked.append(with_image_files)
        raise StopIteration
    monkeypatch.setattr(evaluate, "load_multabench_dataset", stop)
    with pytest.raises(StopIteration):
        model = type("M", (), {"MODEL_NAME": "m", "READS_IMAGE_FILES": reads_files})
        evaluate.evaluate_on_dataset(model, IMAGE, fold=0, device=None, image_encoder=image_encoder)
    assert asked == [with_images]
