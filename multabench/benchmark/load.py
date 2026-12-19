"""
Load a MulTaBench dataset from the Hugging Face Hub: a typed data.parquet, metadata.json and, for image datasets,
images-*.zip shards. With data_dir, read the same files from a local copy instead, without downloading or writing.

Usage:
    from multabench import Size, load_embeddings, load_split
    split = load_split("MUL_IMAGE_PETFINDER", fold=0, size=Size.TEN_K)
    split.x_train, split.y_train, split.x_test, split.y_test
    embeddings = load_embeddings("MUL_TEXT_WINE_REVIEW", fold=0, size=Size.TEN_K, encoder="e5-small")
    embeddings.train["description"], embeddings.test["description"]
"""
import json
from dataclasses import dataclass
from os.path import join
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from multabench.benchmark.splits import DEFAULT_SIZE, SPLITS, Size, get_split
from multabench.baselines.preprocessing.feature_types import transform_feature_types
from multabench.datasets.all_datasets import Modality, MulTaBenchDatasetID, dataset_modality
from multabench.datasets.hub import DATA_PARQUET, IMAGES_DIR, extract_images, hf_repo_id, local_repo_dir
from multabench.datasets.revisions import revision
from multabench.datasets.objects import DatasetSplit, MultimodalDataset, SupervisedTask
from multabench.encoders.constants import DEFAULT_TEXT_ENCODER, LIGHTTAR_ENCODERS, ImageEncoder
from multabench.interfaces.constants import Interface
from multabench.embeddings.hub import (DEFAULT_ENCODERS, EMBEDDINGS_NPZ, META_JSON, CachedEmbeddings, CachedEncoder,
                                       download_embeddings, embeddings_dir, embeds_dataset, encoder_inputs,
                                       input_values, is_tuned, parse_encoder, read_embeddings, repo_name)
from multabench.benchmark.utils.constants import METADATA_JSON
from multabench.benchmark.utils.curation import TASK_REG, task_type_from_name


def _parse_task_type(meta: dict, dataset_id, y: pd.Series) -> SupervisedTask:
    task_str = meta.get("task_type") or task_type_from_name(dataset_id.name)
    if task_str == TASK_REG:
        return SupervisedTask.REGRESSION
    return SupervisedTask.BINARY if y.nunique() == 2 else SupervisedTask.MULTICLASS


def _missing_as_nan(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == object:
            # Parquet reads missing strings as None; the CSV reader gave NaN.
            df[col] = df[col].where(df[col].notna(), np.nan)
    return df


def download_dataset(dataset_id: MulTaBenchDatasetID, data_dir: Optional[str] = None,
                     with_image_files: bool = True) -> str:
    """The dataset's folder, downloaded at its pinned revision or under data_dir; without image files if asked."""
    if not with_image_files:
        return _download_table(dataset_id, data_dir=data_dir)
    repo_id = hf_repo_id(dataset_id)
    if data_dir is not None:
        files = [DATA_PARQUET, METADATA_JSON] + ([IMAGES_DIR] if _has_images(dataset_id) else [])
        return local_repo_dir(data_dir, repo_id, files)
    print(f"Downloading {repo_id} from Hugging Face...")
    dir_path = snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision(repo_id))
    extract_images(dir_path)
    return dir_path


def data_dir_files(dataset: str | MulTaBenchDatasetID, encoders: Sequence[str | CachedEncoder] = DEFAULT_ENCODERS,
                   size: Size = DEFAULT_SIZE, with_image_files: bool = True) -> List[str]:
    """The paths, relative to a data_dir, that the dataset's splits and its cached embeddings by each encoder read."""
    if isinstance(dataset, str):
        dataset = MulTaBenchDatasetID[dataset]
    table = hf_repo_id(dataset).split("/")[-1]
    paths = [join(table, DATA_PARQUET), join(table, METADATA_JSON)]
    if with_image_files and _has_images(dataset):
        paths.append(join(table, IMAGES_DIR))
    for encoder in map(parse_encoder, encoders):
        if not embeds_dataset(encoder, dataset):
            continue
        folds = [dict(size=size, fold=k) for k in range(SPLITS)] if is_tuned(encoder) else [{}]
        paths += [join(repo_name(encoder), embeddings_dir(dataset, **fold), f)
                  for fold in folds for f in (EMBEDDINGS_NPZ, META_JSON)]
    return paths


def _has_images(dataset_id: MulTaBenchDatasetID) -> bool:
    return dataset_modality(dataset_id) != Modality.TEXT


def load_multabench_dataset(dataset_id, data_dir: Optional[str] = None,
                            with_image_files: bool = True) -> MultimodalDataset:
    dir_path = download_dataset(dataset_id, data_dir=data_dir, with_image_files=with_image_files)
    df = _missing_as_nan(pd.read_parquet(join(dir_path, DATA_PARQUET)))

    with open(join(dir_path, METADATA_JSON)) as f:
        meta = json.load(f)

    target_col = meta["target"]
    # Image paths already include the "images/" prefix; without the images, image_col still holds their file names.
    image_folder = dir_path if with_image_files or not _has_images(dataset_id) else None

    y = df[target_col]
    x = df.drop(columns=[target_col])

    return MultimodalDataset(x=x, y=y, task_type=_parse_task_type(meta, dataset_id, y), dataset_id=dataset_id,
                             image_folder=image_folder, image_column=meta["image_col"])


def load_split(dataset: str | MulTaBenchDatasetID, fold: int, size: Size = DEFAULT_SIZE,
               data_dir: Optional[str] = None, with_image_files: bool = True) -> DatasetSplit:
    """The fold's train and test rows, from the Hub or data_dir (see README), with or without the image files."""
    if isinstance(dataset, str):
        dataset = MulTaBenchDatasetID[dataset]
    dataset = load_multabench_dataset(dataset, data_dir=data_dir, with_image_files=with_image_files)
    return split_dataset(dataset, fold=fold, size=size)


def split_dataset(dataset: MultimodalDataset, fold: int, size: Size = DEFAULT_SIZE) -> DatasetSplit:
    train_idx, test_idx = get_split(dataset.y.to_numpy(), is_cls=dataset.is_cls, split=fold, size=size)
    return DatasetSplit(x_train=dataset.x.iloc[train_idx],
                        y_train=dataset.y.iloc[train_idx],
                        x_test=dataset.x.iloc[test_idx],
                        y_test=dataset.y.iloc[test_idx],
                        task_type=dataset.task_type,
                        image_folder=dataset.image_folder,
                        image_column=dataset.image_column)


@dataclass
class SplitEmbeddings:
    """Raw encoder output per feature, (n_rows, dim) and aligned with the split's x_train and x_test rows."""
    train: Dict[str, np.ndarray]
    test: Dict[str, np.ndarray]
    meta: dict


def load_embeddings(dataset: str | MulTaBenchDatasetID, fold: int, size: Size = DEFAULT_SIZE,
                    encoder: str | CachedEncoder = DEFAULT_TEXT_ENCODER,
                    data_dir: Optional[str] = None) -> SplitEmbeddings:
    """The split's cached embeddings, from the Hub, or from data_dir if given (see README)."""
    if isinstance(dataset, str):
        dataset = MulTaBenchDatasetID[dataset]
    encoder = parse_encoder(encoder)
    y, task_type = load_target(dataset, data_dir=data_dir)
    train_idx, test_idx = get_split(y.to_numpy(), is_cls=task_type != SupervisedTask.REGRESSION, split=fold, size=size)
    split = dict(size=size, fold=fold) if is_tuned(encoder) else {}
    cache = read_embeddings(download_embeddings(encoder, dataset, **split, data_dir=data_dir))
    if encoder == Interface.TILE:
        return SplitEmbeddings(**_lookup_tile(cache, dataset, train_idx, test_idx, data_dir=data_dir), meta=cache.meta)
    if encoder == Interface.CASE:
        from multabench.interfaces.case.rows import case_rows
        x = _load_columns(dataset, columns=cache.meta["features"], data_dir=data_dir)
        return SplitEmbeddings(train={"rows": case_rows(cache, x.iloc[train_idx])},
                               test={"rows": case_rows(cache, x.iloc[test_idx])}, meta=cache.meta)
    if encoder == Interface.TGQWEN:
        from multabench.interfaces.tgqwen.rows import tgqwen_rows
        x = _load_columns(dataset, columns=cache.meta["features"], data_dir=data_dir)
        return SplitEmbeddings(train={"rows": tgqwen_rows(cache, x.iloc[train_idx])},
                               test={"rows": tgqwen_rows(cache, x.iloc[test_idx])}, meta=cache.meta)
    x = _load_columns(dataset, columns=cache.meta["features"], data_dir=data_dir)
    if encoder in LIGHTTAR_ENCODERS:
        return SplitEmbeddings(**_lookup_lighttar(cache, x, encoder, train_idx, test_idx), meta=cache.meta)
    return SplitEmbeddings(train=_lookup(cache, x.iloc[train_idx], encoder), test=_lookup(cache, x.iloc[test_idx], encoder),
                           meta=cache.meta)


def _lookup(cache: CachedEmbeddings, x: pd.DataFrame, encoder: CachedEncoder) -> Dict[str, np.ndarray]:
    return {col: cache.lookup(encoder_inputs(encoder, col, input_values(x, encoder, col)), feature=col)
            for col in cache.meta["features"]}


def _lookup_lighttar(cache: CachedEmbeddings, x: pd.DataFrame, encoder: CachedEncoder, train_idx: np.ndarray,
                     test_idx: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
    """LightTAR 0.2.0's features of each row, keyed by its index and cells (texts after the missing-text fill)."""
    from multabench.encoders.lighttar_encoder import lighttar_row_keys
    features = cache.meta["features"]
    images = set(features) if isinstance(encoder, ImageEncoder) else set()
    x = transform_feature_types(x, numerical_features=set(), image_features=images)
    return {part: {"rows": cache.lookup(lighttar_row_keys(x.iloc[idx], features), feature="rows").astype(np.float32)}
            for part, idx in (("train", train_idx), ("test", test_idx))}


def _lookup_tile(cache: CachedEmbeddings, dataset: MulTaBenchDatasetID, train_idx: np.ndarray, test_idx: np.ndarray,
                 data_dir: Optional[str] = None) -> Dict[str, Dict[str, np.ndarray]]:
    """TILE's cache is keyed by the serialized row, so the lookup reads every column but the target."""
    from multabench.interfaces.tile.rows import TileRows
    loaded = load_multabench_dataset(dataset, data_dir=data_dir, with_image_files=False)
    rows = TileRows(image_column=loaded.image_column, device="cpu")
    rows.add(loaded.x)
    rows.string_columns, rows.cache = cache.meta["features"], cache
    return {part: dict(zip(rows.string_columns, rows.cells(loaded.x.index[idx]).astype(np.float32)))
            for part, idx in (("train", train_idx), ("test", test_idx))}


def load_target(dataset_id: MulTaBenchDatasetID, data_dir: Optional[str] = None) -> tuple[pd.Series, SupervisedTask]:
    """The target column alone, without downloading the images."""
    dir_path = _download_table(dataset_id, data_dir=data_dir)
    with open(join(dir_path, METADATA_JSON)) as f:
        meta = json.load(f)
    y = _load_columns(dataset_id, columns=[meta["target"]], data_dir=data_dir)[meta["target"]]
    return y, _parse_task_type(meta, dataset_id, y)


def _load_columns(dataset_id: MulTaBenchDatasetID, columns: List[str], data_dir: Optional[str] = None) -> pd.DataFrame:
    path = join(_download_table(dataset_id, data_dir=data_dir), DATA_PARQUET)
    return _missing_as_nan(pd.read_parquet(path, columns=columns))


def _download_table(dataset_id: MulTaBenchDatasetID, data_dir: Optional[str] = None) -> str:
    repo_id = hf_repo_id(dataset_id)
    if data_dir is not None:
        return local_repo_dir(data_dir, repo_id, [DATA_PARQUET, METADATA_JSON])
    return snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision(repo_id),
                             allow_patterns=[DATA_PARQUET, METADATA_JSON])
