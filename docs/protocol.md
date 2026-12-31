# Protocol

## Elo

Elo is computed with TabArena's own evaluation package, [bencheval](https://pypi.org/project/bencheval/),
pinned in the `leaderboard` extra. Every fold is its own battle: on each of a dataset's 6 folds, each pair of models
plays one battle, won by the lower test error on that fold (a tie counts half). The battles are fit as a Bradley–Terry
model, with RandomForest (Frozen-S) anchored at 1000. Each board rates every entry at once; picking encodings on the
Space only hides entries, so an entry's Elo doesn't change with what else is shown.
The 95% intervals come from 1,000 bootstrap resamples of the datasets, each
drawn with all 6 of its folds, so the intervals reflect how many datasets there are rather than how many folds. They
are bootstrapped before anchoring, so each model's interval is its own, RandomForest's included, rather than relative
to RandomForest. A model with no result on a fold has no battles there; nothing is imputed. Win rate, average rank, normalized
error and best-on count are per fold as well. Until October 2026 the leaderboard, like the paper, played one battle
per dataset on the mean error over its folds. That makes each dataset winner-take-all, which stretches the scale: on
the then 17 models, Kumo-Tabular was at 2670 rather than 2347, with the same ranking.

## Coverage

Default hyperparameters, `--size 10k`, 6 folds, frozen `e5-small` text and `dino-small` image embeddings
(ConTextTab and TabSTAR-v1.1 read raw text themselves; TabSTAR-v1.1's pretraining left MulTaBench out). Every model
covers all 80 datasets. On the 3 with more than 10 classes, TabFM, LimiX-2, TabPFN-v2 and v2.5 use tabpfn-extensions'
output coding, and Mitra-v2 mitra-finetune's class hierarchy; TabArena leaves these datasets out for TabPFN-v2 and
v2.5 instead. Mitra-v2 halves its context on MUL_TEXT_MELBOURNE_AIRBNB, whose 680 features run it out of GPU memory.
Mitra-v2, TabPFN-v2 and v2.5 failed on these datasets at 1ae2320, and were rerun from b71ecb7.

Every model runs on Frozen-S, the frozen small encoders above. Only the active models, `MAINTAINED_MODELS` in
`multabench/benchmark/maintained.py`, also run on the other encodings below and on any added later. The others are
inactive, and keep the results they have:

- A new model that does not stand out from the existing ones may run on Frozen-S only, and is then inactive.
- A model that ran on every encoding may become inactive later. Some reasons are objective, such as its cost. Others are
  relative to the other models, to keep the active set diverse.

TAR-S and TAR-L, the fine-tuned encoders below, stay on the leaderboard with the results they have, but are no longer
run on new models, active or not, unless specifically asked for (`ON_REQUEST_ENCODINGS`, in the same file). Over all
datasets, TAR-S rates below Frozen-S (987 against 1000 Elo) at about 7 times its time per 1K rows, and TAR-L below
LegacyLightTAR-L (1137 against 1242) at about 6 times its time. `sweep.py --official` refuses their encoders.

The models on the board before TabSil 1.5 that read embeddings, TabPFN-4 and TabPOINT also ran with fine-tuned encoders:
`e5-small-tar` on text datasets and `dino-small-tar` on image datasets, LoRA-tuned on each fold's training rows (see
[embeddings](embeddings.md)). Those runs are in `multabench/leaderboard/models_tar/`, with the same failures. The
leaderboard ranks each such model as two entries, e.g. `LimiX-2 (Frozen-S)` and `LimiX-2 (TAR-S)`, and rates the
encodings against each other.

They also ran with the frozen large encoders, `e5-large` and `dino-large`; image datasets' text uses `e5-large` too.
Those runs are in `multabench/leaderboard/models_large/`, as a third entry, e.g. `LimiX-2 (Frozen-L)`, and with the
large encoders fine-tuned, `e5-large-tar` and `dino-large-tar`, in `multabench/leaderboard/models_large_tar/`, as a
fourth, e.g. `LimiX-2 (TAR-L)`; image datasets' text stays frozen `e5-large`.

On the text datasets, every model that embeds text also ran with `--text_encoder tfidf`: skrub's `StringEncoder`, TF-IDF
reduced to 30 dimensions with SVD, fitted on each fold's training rows. Those runs are in
`multabench/leaderboard/models_tfidf/`, as a fifth entry, e.g. `LimiX-2 (TF-IDF)`, rated only on boards that show no
image datasets.

On the text datasets, every model also ran wrapped by the TILE interface (see [running](running.md)), which builds
the model's input from each string cell embedded in the context of its row. Those runs are in
`multabench/leaderboard/models_tile/`, as a sixth entry, e.g. `LimiX-2 (TILE)`, rated only on boards that show no image
datasets. TILE-LimiX-2 is rated on 39 of the 40 text datasets (see the TODO): on Melbourne Airbnb, whose 41 string
columns give 1,646 features, it runs out of the H100's 80 GB in predict. LimiX-2 passes the whole 10K-row training
context through the model again with every batch of test rows, and that context alone nearly fills the GPU, so its own
fallback halves the batch from 5,000 test rows down to 9 within the first of its 32 ensemble members, still out of
memory. There, TabICLv2 and Xiaomi-TabLDM run one ensemble member at a time. On Spotify Genres, whose 114 classes give
447 features with TILE's target encoding, Kumo-Tabular's fit caches outgrow the GPU, so it predicts without them, to the
same predictions.

On the text datasets, every model also ran wrapped by the CASE interface (see [running](running.md)), which appends
32 PCA components of each row embedded with sampled training rows as context to the model's `e5-small` input. Those runs
are in `multabench/leaderboard/models_case/`, as a seventh entry, e.g. `LimiX-2 (CASE)`, rated only on boards that show
no image datasets.

Every model that embeds text or images, but Mitra-v2 (left out for its cost) and TabSil 1.5, also ran with
`--text_encoder e5-small-lighttar` on the text datasets and `--image_encoder dino-small-lighttar` on the image ones,
whose text stays frozen `e5-small`, as with TAR-S: [LightTAR](https://arxiv.org/abs/2611.17600) 0.2.2's target-aware
features of each column behind its gate, fitted on each fold's training rows and their target (see
[embeddings](embeddings.md)). Those runs are in
`multabench/leaderboard/models_legacy_lighttar/`, as an eighth entry, e.g. `LimiX-2 (LegacyLightTAR)`.

The 22 models then active also ran the same gated LightTAR 0.2.2 on the large encoders, with
`--text_encoder e5-large-lighttar` and `--image_encoder dino-large-lighttar`, whose text stays frozen `e5-large`. Those
runs are in `multabench/leaderboard/models_large_legacy_lighttar/`, as a ninth entry, e.g. `LimiX-2
(LegacyLightTAR-L)`. "Legacy" on the leaderboard means 0.2.2; the `-lighttar-legacy` encoders are 0.1.0, which is no
longer on it.

The active models are being run with LightTAR 0.2.3, which has no gate: `e5-small-lighttar-023` and
`dino-small-lighttar-023`, and their large twins. These entries take the plain names, e.g. `TabPFN-4 (LightTAR)` and
`TabPFN-4 (LightTAR-L)`, with runs in `multabench/leaderboard/models_lighttar/` and `models_large_lighttar/`. A model is
added once it has all 240 runs of the text or the image datasets, and is rated only on text boards until it has both
(`TEXT_ONLY_ENTRIES`). The encodings' own board leaves both out until every active model has them (`PARTLY_RUN`).

TabPFN-3.5, Kumo-Tabular, TabICLv2, Causilo 1.5, TabFM, LimiX-2, TabPFN-4 and TabPOINT also ran wrapped by
[MMView](https://arxiv.org/abs/2612.40043) (see [embeddings](embeddings.md)), whose 8 views of the small encoders are 4
copies of TAR-S fine-tuned with seeds 42 to 45 and 4 frozen layers; each view reads one share of the model's default
ensemble (see Interfaces). Those runs are in `multabench/leaderboard/models_mmview/`, as a tenth entry, e.g. `TabPFN-3.5
(MMView-S)`, listed only for the models MMView wraps. A run pays both MMView caches' encoding, timed on A100s, and the
copies' fine-tuning. They also ran MMView on the large encoders, in `multabench/leaderboard/models_large_mmview/`, as an
eleventh entry, e.g. `TabPFN-3.5 (MMView-L)`.

MMView is also being run with LightTAR 0.2.3's features in place of the 4 fine-tuned copies, in
`models_mmview_lighttar/` and `models_large_mmview_lighttar/`, e.g. `TabPFN-4 (MMView-LightTAR)` and `TabPFN-4 (MMView-LightTAR-L)`.

`MISSING_REASONS` in `multabench/leaderboard/export.py` says why each entry lacks a result on a dataset; the Space lists
these runs, and the entries not run yet, under the board.

## Interfaces

An interface that wraps a model (TILE, CASE, MMView) keeps the model's default hyperparameters and never adds ensemble
members, so a gain over the plain model is the interface's, not more compute's. MMView splits the default ensemble over
its 8 views: each view gets an equal share, and a model with fewer members than views, such as Causilo 1.5 with 4 for
classification, puts one member on each of 4 evenly spaced views and leaves the others out. TabPOINT's members are its
test-time passes, 8 by default: pass v reads view v and is transformed and pooled with the others as in the package.

## Metrics

Test error is lower-is-better: 1 − ROC AUC for binary tasks, log loss for multiclass, RMSE for regression. Normalized
error rescales each dataset to 0 (best model) – 1 (worst).

## Hardware and time

Each run gets 8 CPUs and 32 GB. Tree models run on CPU (Xeon 8581C); the others on one H100 80 GB (Xeon 8481C).
Times are medians per 1,000 rows over successful runs. Runs read cached embeddings, so encoding is left out of them; the
board estimates it from the caches' own encoding time per row (frozen caches on A100s, TAR caches on H100s; image time
includes reading the files), counted on the 1,000 training rows and the 1,000 predicted ones. TAR's LoRA fine-tuning,
per 1,000 training rows, always counts. ConTextTab and TabSTAR-v1.1 encode raw text inside their own time. As in
TabArena, a model's data-independent warm-up, such as TabPOINT's kernel compilation, runs before the timed fit and is
left out.

## Reproducibility

Every model is seeded, and a rerun of the same run on the leaderboard's hardware gives the same test error, except for
four models whose packages aren't deterministic on GPU even with torch's deterministic algorithms. In a check of two
identical runs on six datasets, Mitra-v2 differed by up to 1.5%, TabSTAR-v1.1 by up to 0.25%, and Causilo
by up to 0.04%; TabDPT, TabICLv2 and Xiaomi-TabLDM differ by float rounding only (below 1e-7).

## MulTaBench and TabArena

MulTaBench follows the [TabArena](https://tabarena.ai) protocol where doing so is cheap or affects
correctness, and deliberately keeps its own choices where full parity would multiply the compute.
MulTaBench is not an official TabArena leaderboard.

| | TabArena | MulTaBench | Status |
|---|---|---|---|
| Metrics | ROC AUC (binary), log loss (multiclass), RMSE (regression), via AutoGluon's scorers | Same | ✅ |
| Leaderboard | Elo via `bencheval`, one battle per task fold, RandomForest (default) anchored at 1000, missing results imputed with RandomForest and flagged, bootstrapped confidence intervals | Same Elo, one battle per dataset fold; missing results are left out, neither imputed nor dropping the model, so a model is ranked on the datasets it ran on, which its Datasets column shows | |
| Splits | Fixed and part of the task definition | Same: a seeded function of the data | ✅ |
| Group and time structure | Audited per dataset; group-aware or forward-in-time splits where needed | Not audited: every dataset is split IID. Some datasets may have group or time structure, in which case IID splits can overestimate performance | |
| Runtime | Train and inference time per 1K rows | Same, with the time spent embedding text and images reported separately | ✅ |
| Hardware | Recorded per run; 8 CPU cores and 32 GB of RAM, with one NVIDIA L40S (48 GB) for GPU models | Recorded per run; every run uses 8 CPU cores and 32 GB of RAM, GPU models with one NVIDIA H100 (80 GB), checked by `benchmark.py --official` | |
| Outer splits | 3 folds, repeated 1–10 times depending on dataset size | 3 folds, repeated twice for every size | |
| Dataset size | Full size | `--size 10k` (the default, and the one the leaderboard reports) caps train and test at 10K and 5K rows; `--size full` keeps every row | |
| Inner validation | 8-fold bagging for every model | No bagging: one fit per split, and models that need validation hold out 10% of the training rows (at most 1,000). This favors models that ensemble internally (TabPFN, TabICL, TabDPT, TabM, RandomForest) over single GBDTs and RealMLP | |
| Hyperparameters | Default, tuned, and tuned + ensembled | Default only | |
| Model implementations | TabArena's model registry | MulTaBench's own wrappers, which add image and text embeddings | |

## Reproducing the paper

The paper's code and results are at the tag [`paper_version`](https://github.com/alanarazi7/MulTaBench/tree/paper_version)
and the [`official-paper-version`](https://github.com/alanarazi7/MulTaBench/tree/official-paper-version) branch;
`master` has since moved to the leaderboard protocol.
