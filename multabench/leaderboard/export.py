"""Writes the CSVs the leaderboard Space shows, computed from the per-model run CSVs."""
import argparse
import itertools
import os
from collections import Counter

import pandas as pd
from joblib import Parallel, delayed

from multabench.benchmark.maintained import MAINTAINED_MODELS, ON_REQUEST_ENCODINGS
from multabench.benchmark.splits import SPLITS
from multabench.datasets.all_datasets import Modality, MulTaBenchDatasetID, dataset_modality
from multabench.datasets.info import Tier, dataset_info
from multabench.leaderboard.elo import (ANCHOR, CASE_RESULTS_DIR, LARGE_LEGACY_LIGHTTAR_RESULTS_DIR,
                                        LARGE_LIGHTTAR_RESULTS_DIR, LARGE_MMVIEW_LIGHTTAR_RESULTS_DIR,
                                        LARGE_MMVIEW_RESULTS_DIR, LARGE_RESULTS_DIR, LARGE_TAR_RESULTS_DIR,
                                        LEGACY_LIGHTTAR_RESULTS_DIR, LIGHTTAR_RESULTS_DIR,
                                        MMVIEW_LIGHTTAR_RESULTS_DIR, MMVIEW_RESULTS_DIR, RESULTS_DIR, TAR_RESULTS_DIR,
                                        TFIDF_RESULTS_DIR, TILE_RESULTS_DIR, error_table, leaderboard, load_runs)
from multabench.embeddings.hub import CACHED_ENCODERS, is_tuned
from multabench.interfaces.mmview_hub import ENCODERS as MMVIEW_CACHES
from multabench.leaderboard.embedding_cost import EMBEDDING_COST_CSV, LIGHTTAR_SUFFIX, with_tar_encode_times
from multabench.result_keys import ResultKey, RunStatus

SPACE_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "space", "data")
TIERS = [t.value for t in Tier]
TASKS = ["classification", "regression"]
# The board knows two modalities: a dataset with images counts as image, whether or not it also has text.
MODALITIES = [Modality.TEXT.value, Modality.IMAGE.value]
ENCODING, ENTRY = "encoding", "entry"
# How a model reads text and images: small or large encoders, frozen or fine-tuned (TAR), TF-IDF, TILE's or CASE's
# row-aware embeddings, LightTAR's target-aware features on small or large encoders, gated in LegacyLightTAR, MMView's
# 8 views of the small or large encoders, 4 of them LightTAR's features in MMView-LightTAR, or end-to-end on raw text.
ENCODINGS = {"frozen": "Frozen-S", "tar": "TAR-S", "large": "Frozen-L", "large-tar": "TAR-L", "tfidf": "TF-IDF",
             "tile": "TILE", "case": "CASE", "legacy-lighttar": "LegacyLightTAR",
             "large-legacy-lighttar": "LegacyLightTAR-L", "lighttar": "LightTAR", "large-lighttar": "LightTAR-L",
             "mmview": "MMView-S", "large-mmview": "MMView-L", "mmview-lighttar": "MMView-LightTAR",
             "large-mmview-lighttar": "MMView-LightTAR-L"}
# Each encoding's runs; the end-to-end models are among the frozen ones.
ENCODING_DIRS = {"frozen": RESULTS_DIR, "tar": TAR_RESULTS_DIR, "large": LARGE_RESULTS_DIR,
                 "large-tar": LARGE_TAR_RESULTS_DIR, "tfidf": TFIDF_RESULTS_DIR, "tile": TILE_RESULTS_DIR,
                 "case": CASE_RESULTS_DIR, "legacy-lighttar": LEGACY_LIGHTTAR_RESULTS_DIR,
                 "large-legacy-lighttar": LARGE_LEGACY_LIGHTTAR_RESULTS_DIR, "lighttar": LIGHTTAR_RESULTS_DIR,
                 "large-lighttar": LARGE_LIGHTTAR_RESULTS_DIR, "mmview": MMVIEW_RESULTS_DIR,
                 "large-mmview": LARGE_MMVIEW_RESULTS_DIR, "mmview-lighttar": MMVIEW_LIGHTTAR_RESULTS_DIR,
                 "large-mmview-lighttar": LARGE_MMVIEW_LIGHTTAR_RESULTS_DIR}
END_TO_END = "end-to-end"
# Encoders cached per fold, whose cost is looked up by the run's fold.
PER_FOLD_ENCODERS = [str(e) for e in [*CACHED_ENCODERS, *MMVIEW_CACHES] if is_tuned(MMVIEW_CACHES.get(e, e))]
TFIDF, TILE, CASE = "tfidf", "tile", "case"
MMVIEWS = ["mmview", "large-mmview", "mmview-lighttar", "large-mmview-lighttar"]
# An interface's runs name the model it wraps after its prefix.
PREFIXES = {TILE: "TILE-", CASE: "CASE-", **{encoding: "MMView-" for encoding in MMVIEWS}}
# MMView wraps a few models only, so its entries are listed, and its runs required, only for the models it ran.
WRAPS_SOME = MMVIEWS
# Encodings only some of the active models have run so far, left out of the encodings' own board until all have.
PARTLY_RUN = ["lighttar", "large-lighttar"]
# TF-IDF, TILE and CASE run on the text datasets only, so they are rated only where the board shows no image datasets.
TEXT_ONLY_ENCODINGS = [TFIDF, TILE, CASE]
# Models that read the image files themselves, run on the image datasets only: end-to-end, rated only on image boards.
RAW_IMAGE_MODELS = ["TI-Adapter", "TIMF"]
# Entries whose image runs are not finished, rated like the text-only encodings until they are.
TEXT_ONLY_ENTRIES = [f"TabDPT-1.3 ({ENCODINGS[encoding]})" for encoding in PARTLY_RUN]
NOT_RUN = "Not run yet"
FROZEN_ONLY = "Frozen-S only"
# Why an entry has no result on a dataset, by encoding, model and dataset; an entry with none at all is not run yet,
# or for a model outside MAINTAINED_MODELS, Frozen-S only.
MISSING_REASONS: dict[tuple[str, str, str], str] = {
    **{(encoding, "LimiX-2", "MUL_TEXT_SPOTIFY_GENRES"): "Still running after 13 hours" for encoding in WRAPS_SOME},
    **{(encoding, "TabDPT-1.3", d.name): "Image runs not finished" for encoding in PARTLY_RUN
       for d in MulTaBenchDatasetID if dataset_modality(d).has_images}}


def dataset_tier(dataset: str) -> str:
    return dataset_info(dataset).tier.value


def dataset_task(dataset: str) -> str:
    return "regression" if dataset.startswith("REG_") else "classification"


def _subset_key(picked: list[str], values: list[str]) -> str:
    return "all" if len(picked) == len(values) else "+".join(picked)


def subsets(values: list[str]) -> list[list[str]]:
    return [list(c) for n in range(1, len(values) + 1) for c in itertools.combinations(values, n)]


def load_entries(dirs: dict[str, str] = ENCODING_DIRS) -> pd.DataFrame:
    return entries({encoding: load_runs(results_dir) for encoding, results_dir in dirs.items()})


def entries(runs_by_encoding: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every run with its encoding and leaderboard entry, e.g. "LimiX-2 (TAR-S)"; an end-to-end model is its own entry."""
    runs = pd.concat([r.assign(**{ENCODING: e}) for e, r in runs_by_encoding.items()], ignore_index=True)
    frozen = runs[runs[ENCODING] == "frozen"]
    raw_text = frozen.groupby(ResultKey.MODEL)[ResultKey.TEXT_ENCODER].transform(lambda e: e.isna().all())
    runs.loc[raw_text[raw_text].index, ENCODING] = END_TO_END
    runs.loc[runs[ResultKey.MODEL].isin(RAW_IMAGE_MODELS), ENCODING] = END_TO_END
    for encoding, prefix in PREFIXES.items():
        wrapped = runs[ENCODING] == encoding
        runs.loc[wrapped, ResultKey.MODEL] = runs.loc[wrapped, ResultKey.MODEL].str.removeprefix(prefix)
    names = zip(runs[ResultKey.MODEL], runs[ENCODING])
    runs[ENTRY] = [m if e == END_TO_END else f"{m} ({ENCODINGS[e]})" for m, e in names]
    return runs


def encoding_datasets(encoding: str) -> list[str]:
    return [d.name for d in MulTaBenchDatasetID
            if encoding not in TEXT_ONLY_ENCODINGS or dataset_modality(d) == Modality.TEXT]


def board_modality(dataset: str) -> str:
    """The dataset's modality on the board: image if it has images, else text."""
    return (Modality.IMAGE if dataset_modality(MulTaBenchDatasetID[dataset]).has_images else Modality.TEXT).value


def _filters(runs: pd.DataFrame):
    """Each combination of tiers, tasks and modalities: its keys and the runs on its datasets."""
    datasets = runs[ResultKey.DATASET]
    tier, task = datasets.map(dataset_tier), datasets.map(dataset_task)
    modality = datasets.map(board_modality)
    for tiers, tasks, modalities in itertools.product(subsets(TIERS), subsets(TASKS), subsets(MODALITIES)):
        keep = tier.isin(tiers) & task.isin(tasks) & modality.isin(modalities)
        if modalities != [Modality.TEXT.value]:
            keep &= ~runs[ENCODING].isin(TEXT_ONLY_ENCODINGS) & ~runs[ENTRY].isin(TEXT_ONLY_ENTRIES)
        if modalities != [Modality.IMAGE.value]:
            keep &= ~runs[ResultKey.MODEL].isin(RAW_IMAGE_MODELS)
        keys = {"tier": _subset_key(tiers, TIERS), "task": _subset_key(tasks, TASKS),
                "modality": _subset_key(modalities, MODALITIES)}
        yield keys, runs[keep]


def _by_entry(runs: pd.DataFrame) -> pd.DataFrame:
    return runs.assign(**{ResultKey.MODEL: runs[ENTRY]})


def _with_model_and_encoding(df: pd.DataFrame, runs: pd.DataFrame, at: int) -> pd.DataFrame:
    """Renames the entry column and puts its model and encoding after it."""
    of = runs.drop_duplicates(ENTRY).set_index(ENTRY)
    df = df.rename(columns={ResultKey.MODEL: ENTRY})
    df.insert(at + 1, ResultKey.MODEL, df[ENTRY].map(of[ResultKey.MODEL]))
    df.insert(at + 2, ENCODING, df[ENTRY].map(of[ENCODING]))
    return df


def _with_keys(board: pd.DataFrame, keys: dict[str, str]) -> pd.DataFrame:
    for i, (k, v) in enumerate(keys.items()):
        board.insert(i, k, v)
    return board


def _in_parallel(board, filters, bootstraps: int, n_jobs: int) -> pd.DataFrame:
    """The boards of every filter, computed in parallel processes, as they are independent."""
    boards = Parallel(n_jobs=n_jobs)(delayed(board)(sub, bootstraps) for _, sub in filters)
    return pd.concat([_with_keys(b, keys) for b, (keys, _) in zip(boards, filters)], ignore_index=True)


def _entry_board(sub: pd.DataFrame, bootstraps: int) -> pd.DataFrame:
    board = leaderboard(error_table(_by_entry(sub)), bootstraps=bootstraps, anchor=f"{ANCHOR} ({ENCODINGS['frozen']})")
    return _with_model_and_encoding(board, sub, at=0)


def leaderboards(runs: pd.DataFrame, bootstraps: int = 1000, n_jobs: int = -1) -> pd.DataFrame:
    """One Elo leaderboard per combination of tiers, tasks and modalities, with every entry; the Space shows a slice of
    it for the encodings picked, so an entry's Elo doesn't depend on which others are shown."""
    return _in_parallel(_entry_board, list(_filters(runs)), bootstraps, n_jobs)


def _encoding_board(sub: pd.DataFrame, bootstraps: int) -> pd.DataFrame:
    table = sub.groupby([ResultKey.DATASET, ResultKey.MODEL, ResultKey.FOLD, ENCODING])[ResultKey.TEST_ERROR].mean()
    table = table.unstack(ENCODING)
    # A pair needs every encoding but the text-only ones, which lack the image datasets and some folds or models, and
    # those run only on request, which newer models lack.
    optional = [*TEXT_ONLY_ENCODINGS, *ON_REQUEST_ENCODINGS]
    table = table.dropna(subset=table.columns.difference(optional)).rename(columns=ENCODINGS)
    pairs = table.index.droplevel(ResultKey.FOLD).unique()
    level = table.index.get_level_values
    table.index = pd.MultiIndex.from_arrays([level(0) + "|" + level(1), level(2)])
    board = leaderboard(table, bootstraps=bootstraps, anchor=ENCODINGS["frozen"])
    board = board.rename(columns={ResultKey.MODEL: ENCODING}).drop(columns=["avg_rank", "normalized_error"])
    board["datasets"] = pairs.get_level_values(0).nunique()
    board.insert(board.columns.get_loc("datasets") + 1, "models", pairs.get_level_values(1).nunique())
    return board


def encoding_leaderboards(runs: pd.DataFrame, bootstraps: int = 1000, n_jobs: int = -1) -> pd.DataFrame:
    """Elo of the encodings themselves: each battle is one model's two runs on a dataset fold, end-to-end models aside.

    Bootstrapping draws dataset-model pairs, so the intervals are narrower than if they drew datasets. Encodings that
    cover only some models are left out, as a board of their few models would not compare with the others'."""
    ok = runs[(runs[ResultKey.STATUS] == RunStatus.OK) & ~runs[ENCODING].isin([END_TO_END, *WRAPS_SOME, *PARTLY_RUN])]
    return _in_parallel(_encoding_board, list(_filters(ok)), bootstraps, n_jobs)


def per_dataset(runs: pd.DataFrame) -> pd.DataFrame:
    ok = _by_entry(runs[runs[ResultKey.STATUS] == RunStatus.OK])
    df = ok.groupby([ResultKey.DATASET, ResultKey.MODEL]).agg(**{
        ResultKey.METRIC: (ResultKey.METRIC, "first"), ResultKey.TEST_ERROR: (ResultKey.TEST_ERROR, "mean"),
        "test_error_std": (ResultKey.TEST_ERROR, "std"), ResultKey.TEST_SCORE: (ResultKey.TEST_SCORE, "mean"),
        "folds": (ResultKey.FOLD, "nunique"), ResultKey.N_TRAIN: (ResultKey.N_TRAIN, "max")}).reset_index()
    df.insert(1, "modality", df[ResultKey.DATASET].map(board_modality))
    df.insert(1, "task", df[ResultKey.DATASET].map(dataset_task))
    df.insert(1, "tier", df[ResultKey.DATASET].map(dataset_tier))
    return _with_model_and_encoding(df, runs, at=4)


def cost(runs: pd.DataFrame, embedding_cost_csv: str = EMBEDDING_COST_CSV) -> pd.DataFrame:
    """Per board, over its datasets: median train and predict time per 1K rows, which leave out reading the cached
    embeddings; the mean time a TAR run's encoders took to fine-tune per 1K training rows; and the mean time its
    encoders would take to embed 1K rows live, from the caches' own encoding time, the tuned caches' for both; TF-IDF,
    fitted in the run, from the run's own; CASE adds its per-fold cache's to the model's own text encoder's; LightTAR
    pays its frozen twin's encoding, and its own fit and transform as fine-tuning; MMView pays both its caches, the
    layers' and the fine-tuned copies', or, where LightTAR's features replace the copies, the frozen layers' and LightTAR's
    fit and transform; models reading raw images pay no image encoding."""
    ok = _by_entry(runs[runs[ResultKey.STATUS] == RunStatus.OK])
    ok[ResultKey.TEXT_ENCODER] = ok[ResultKey.TEXT_ENCODER].mask(ok[ENCODING] == TILE, TILE)
    tfidf_encode = (ok[ResultKey.TRAIN_EMBEDDING_TIME_PER_1K] * ok[ResultKey.N_TRAIN]
                    + ok[ResultKey.INFERENCE_EMBEDDING_TIME_PER_1K] * ok[ResultKey.N_TEST]) / (
                        ok[ResultKey.N_TRAIN] + ok[ResultKey.N_TEST])
    caches = with_tar_encode_times(pd.read_csv(embedding_cost_csv)).astype({"fold": "Int64"}).fillna({"fold": -1})
    caches = caches.set_index(["dataset", "encoder", "fold"])

    def lookup(encoders: pd.Series, field: str) -> pd.Series:
        fold = ok[ResultKey.FOLD].where(encoders.isin(PER_FOLD_ENCODERS), -1)
        keys = zip(ok[ResultKey.DATASET], encoders, fold)
        return pd.Series([caches[field].get(k, 0.0) for k in keys], index=ok.index)

    def per_run(col: str, field: str) -> pd.Series:
        frozen = ok[col].str.replace(LIGHTTAR_SUFFIX, "", regex=True)
        views = lookup(frozen + "-layers", field) + lookup(ok[col] + "-mmview", field)
        if field == "finetune_s_per_1k":
            views += lookup(ok[col], field).where(ok[col] != frozen, 0.0)
        return lookup(ok[col], field).mask(ok[ENCODING].isin(WRAPS_SOME), views)

    text_encode = per_run(ResultKey.TEXT_ENCODER, "encode_s_per_1k").mask(ok[ENCODING] == TFIDF, tfidf_encode)
    case_keys = zip(ok[ResultKey.DATASET], [CASE] * len(ok), ok[ResultKey.FOLD])
    case_encode = pd.Series([caches["encode_s_per_1k"].get(k, 0.0) for k in case_keys], index=ok.index)
    text_encode += case_encode.where(ok[ENCODING] == CASE, 0.0)
    raw_images = ok[ENTRY].isin(RAW_IMAGE_MODELS)
    ok = ok.assign(text_encode=text_encode,
                   image_encode=per_run(ResultKey.IMAGE_ENCODER, "encode_s_per_1k").mask(raw_images, 0.0),
                   finetune=per_run(ResultKey.TEXT_ENCODER, "finetune_s_per_1k")
                   + per_run(ResultKey.IMAGE_ENCODER, "finetune_s_per_1k"))
    boards = []
    for keys, sub in _filters(ok):
        board = sub.groupby(ResultKey.MODEL).agg(
            train_s_per_1k=(ResultKey.TRAIN_TIME_PER_1K, "median"),
            inference_s_per_1k=(ResultKey.INFERENCE_TIME_PER_1K, "median"), finetune_s_per_1k=("finetune", "mean"),
            text_encode_s_per_1k=("text_encode", "mean"), image_encode_s_per_1k=("image_encode", "mean"),
            gpu=(ResultKey.GPU_TYPE, "first"), cpu=(ResultKey.CPU_NAME, "first")).reset_index()
        board = _with_model_and_encoding(board.sort_values("train_s_per_1k", ignore_index=True), runs, at=0)
        for i, (k, v) in enumerate(keys.items()):
            board.insert(i, k, v)
        boards.append(board)
    return pd.concat(boards, ignore_index=True)


def missing(runs: pd.DataFrame) -> pd.DataFrame:
    """The folds each entry of a model that embeds has no result on, per dataset with why, or in one row if none."""
    embedded = runs[runs[ENCODING] != END_TO_END]
    ok = embedded[embedded[ResultKey.STATUS] == RunStatus.OK]
    done = set(zip(ok[ResultKey.MODEL], ok[ENCODING], ok[ResultKey.DATASET], ok[ResultKey.FOLD]))
    ran = set(zip(embedded[ResultKey.MODEL], embedded[ENCODING]))
    rows = []
    for model, encoding in itertools.product(sorted(embedded[ResultKey.MODEL].unique()), ENCODINGS):
        if encoding in {*WRAPS_SOME, *ON_REQUEST_ENCODINGS} and (model, encoding) not in ran:
            continue
        datasets = encoding_datasets(encoding)
        lacking = Counter(d for d in datasets for f in range(SPLITS) if (model, encoding, d, f) not in done)
        if lacking.total() == len(datasets) * SPLITS:
            reason = NOT_RUN if model in MAINTAINED_MODELS or encoding == "frozen" else FROZEN_ONLY
            rows.append((model, encoding, None, lacking.total(), reason))
        else:
            rows += [(model, encoding, d, n, MISSING_REASONS[encoding, model, d]) for d, n in sorted(lacking.items())]
    df = pd.DataFrame(rows, columns=[ResultKey.MODEL, ENCODING, ResultKey.DATASET, "folds", "reason"])
    df.insert(0, ENTRY, [f"{m} ({ENCODINGS[e]})" for m, e in zip(df[ResultKey.MODEL], df[ENCODING])])
    for name, of in [("tier", dataset_tier), ("task", dataset_task), ("modality", board_modality)]:
        df.insert(df.columns.get_loc("folds"), name, df[ResultKey.DATASET].map(of, na_action="ignore"))
    return df


def export(out_dir: str, dirs: dict[str, str] = ENCODING_DIRS, bootstraps: int = 1000, n_jobs: int = -1):
    os.makedirs(out_dir, exist_ok=True)
    runs = load_entries(dirs)
    leaderboards(runs, bootstraps, n_jobs).round(4).to_csv(os.path.join(out_dir, "leaderboards.csv"), index=False)
    encoding_leaderboards(runs, bootstraps, n_jobs).round(4).to_csv(os.path.join(out_dir, "encodings.csv"), index=False)
    per_dataset(runs).round(6).to_csv(os.path.join(out_dir, "per_dataset.csv"), index=False)
    cost(runs).round(4).to_csv(os.path.join(out_dir, "cost.csv"), index=False)
    missing(runs).to_csv(os.path.join(out_dir, "missing.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the CSVs of the leaderboard Space.")
    parser.add_argument('--out_dir', type=str, default=SPACE_DATA_DIR)
    parser.add_argument('--results_dir', type=str, default=RESULTS_DIR)
    parser.add_argument('--tar_results_dir', type=str, default=TAR_RESULTS_DIR)
    parser.add_argument('--large_results_dir', type=str, default=LARGE_RESULTS_DIR)
    parser.add_argument('--large_tar_results_dir', type=str, default=LARGE_TAR_RESULTS_DIR)
    parser.add_argument('--tfidf_results_dir', type=str, default=TFIDF_RESULTS_DIR)
    parser.add_argument('--tile_results_dir', type=str, default=TILE_RESULTS_DIR)
    parser.add_argument('--case_results_dir', type=str, default=CASE_RESULTS_DIR)
    parser.add_argument('--legacy_lighttar_results_dir', type=str, default=LEGACY_LIGHTTAR_RESULTS_DIR)
    parser.add_argument('--large_legacy_lighttar_results_dir', type=str, default=LARGE_LEGACY_LIGHTTAR_RESULTS_DIR)
    parser.add_argument('--lighttar_results_dir', type=str, default=LIGHTTAR_RESULTS_DIR)
    parser.add_argument('--large_lighttar_results_dir', type=str, default=LARGE_LIGHTTAR_RESULTS_DIR)
    parser.add_argument('--mmview_results_dir', type=str, default=MMVIEW_RESULTS_DIR)
    parser.add_argument('--large_mmview_results_dir', type=str, default=LARGE_MMVIEW_RESULTS_DIR)
    parser.add_argument('--mmview_lighttar_results_dir', type=str, default=MMVIEW_LIGHTTAR_RESULTS_DIR)
    parser.add_argument('--large_mmview_lighttar_results_dir', type=str, default=LARGE_MMVIEW_LIGHTTAR_RESULTS_DIR)
    parser.add_argument('--n_jobs', type=int, default=-1, help="processes computing the boards; -1 for every CPU")
    args = parser.parse_args()
    export(args.out_dir, {"frozen": args.results_dir, "tar": args.tar_results_dir, "large": args.large_results_dir,
                          "large-tar": args.large_tar_results_dir, "tfidf": args.tfidf_results_dir,
                          "tile": args.tile_results_dir, "case": args.case_results_dir,
                          "legacy-lighttar": args.legacy_lighttar_results_dir,
                          "large-legacy-lighttar": args.large_legacy_lighttar_results_dir,
                          "lighttar": args.lighttar_results_dir,
                          "large-lighttar": args.large_lighttar_results_dir, "mmview": args.mmview_results_dir,
                          "large-mmview": args.large_mmview_results_dir,
                          "mmview-lighttar": args.mmview_lighttar_results_dir,
                          "large-mmview-lighttar": args.large_mmview_lighttar_results_dir},
           n_jobs=args.n_jobs)
