# Cached embeddings

The frozen text and image embeddings are cached on Hugging Face, one public dataset repo per
encoder: `multabench/embeddings-e5-small`, `multabench/embeddings-dino-small`, and their large twins
`multabench/embeddings-e5-large` and `multabench/embeddings-dino-large`. A frozen encoder
doesn't depend on the split, so each distinct input of a dataset is embedded once, under
`<dataset>/`, in `embeddings.npz`, which maps every input, exactly as the encoder got it (e5's
`"passage: <column>: <value>"` after a run's missing-text fill, or the image file name), to its raw
encoder output (PCA is fitted per run, on the training rows), and `meta.json`, with the dataset's
rows and columns, the encoding time per feature, the hardware it ran on, the hardware it should run
on (`EMBEDDING_HARDWARE` in `multabench/utils/hardware.py`) and how they differ. A run looks its own
inputs up, so an embedding is never paired with another row's text, and an input missing from the
cache, e.g. after the dataset changed, raises. The cache is optional: `benchmark.py` reads it when
the dataset has embeddings for the encoder, and otherwise embeds live, so new encoders and datasets
need no cache to run.

The fine-tuned encoders, `e5-small-tar` and `dino-small-tar`, are cached in `multabench/embeddings-e5-small-tar` and
`multabench/embeddings-dino-small-tar`, and their large twins in `multabench/embeddings-e5-large-tar` and
`multabench/embeddings-dino-large-tar`. The encoder is fine-tuned with LoRA on a fold's training rows, so each fold
has its own embeddings, under `<dataset>/<size>/fold_<k>/`, with the LoRA adapter beside them and its training
arguments and validation loss in `meta.json`. `e5-small-tar` is tuned on the text datasets and `dino-small-tar` on
the image datasets, on all the dataset's columns of that kind together, so a run with other columns raises. Runs
read these embeddings rather than fine-tuning live, so a tuned encoder needs the cache. The encoder embeds the
training rows it was tuned on, so their embeddings fit the target better than the test rows' do, and the model
fitted on them sees a cleaner signal than it gets at test time. This is kept as is, so all runs share it.

`e5-small-lighttar` runs [LightTAR](https://arxiv.org/abs/2611.17600)
[0.2.2](https://github.com/eilamshapira/LightTAR/releases/tag/v0.2.2) as released, with its defaults and its gate, on
all the text columns together: each column's 30 PCA components of frozen e5-small and its five feature groups, lexical,
neighbors, numeracy, attention and PLS, some fitted on all columns at once. It runs on the text datasets only.
`dino-small-lighttar` runs it on the image column of the image datasets: PCA of frozen DINO, neighbors, attention and
PLS; LightTAR fits text and image columns separately, and like `dino-small-tar` their text stays frozen `e5-small`.
The gate (`GatedLightTAR`) keeps these features or only the frozen arm, each column's 30 PCA components: on five inner
folds of the fold's training rows, a small LightGBM (100 trees of 7 leaves) scores both, and the arm that wins most
folds is kept. The gate does not depend on the model, so the chosen features are cached once per fold, with its
decision, per-fold errors and seconds in `meta.json`.
The caches were built with 0.2.1, whose features 0.2.2 keeps: 0.2.2 only fixes a thread race on the GPU.
LightTAR runs the encoder itself, and its features depend on the fold's training rows and target, so its caches,
`multabench/embeddings-<encoder>-lighttar`, are per fold, like a tuned encoder's: the training rows' out-of-fold
features and the test rows' from its fit on all training rows, keyed by each row's index and its text cells or image
path. A model's validation rows are training rows, so they get out-of-fold features too.

`e5-large-lighttar` and `dino-large-lighttar` run the same on frozen e5-large and DINOv3-large, built with 0.2.2,
whose attention and PLS read layers by relative depth (two thirds and half of the encoder's layers); like
`dino-large-tar`, image datasets' text stays frozen `e5-large`.

`e5-small-lighttar-023`, `e5-large-lighttar-023`, `dino-small-lighttar-023` and `dino-large-lighttar-023` run LightTAR
0.2.3 without the gate, cached the same way; they need the `lighttar-023` extra, which replaces 0.2.2. MMView's models
also run with them: LightTAR's features, one fit per fold, take the place of the 4 fine-tuned copies, and the other 4
views read the frozen layers of the same encoder, so nothing is fine-tuned.

> **Tentative: LightTAR-MMView.** This combination is pending confirmation by MMView's authors at Yandex Research. Its
> results will not be uploaded to the leaderboard without their consent. If they agree, its entry will link both papers,
> [LightTAR](https://arxiv.org/abs/2611.17600) and [MMView](https://arxiv.org/abs/2612.40043), and show both logos,
> [Technion](../space/assets/logos/technion.svg) and [Yandex](../space/assets/logos/yandex.png).

`e5-small-lighttar-020` and `dino-small-lighttar-020` are LightTAR
[0.2.0](https://github.com/eilamshapira/LightTAR/releases/tag/v0.2.0) without the gate, cached the same way; they need
the `lighttar-020` extra, which replaces 0.2.2.

LightTAR 0.1.0, `e5-small-lighttar-legacy` and `e5-large-lighttar-legacy`, ran on frozen E5's last and middle layers,
the twelfth of e5-large's 24 and the sixth of e5-small's 12. The frozen E5 cache already has the last layer, so its own,
`multabench/embeddings-e5-<size>-lighttar-legacy`, has only the middle one, keyed and pooled as E5's, and a run reads
both. It projects each column on the training rows and their target to its default 30 PCA and 5 supervised features,
on the text datasets only. `dino-<size>-lighttar-legacy` does the same with DINO's CLS token on the image datasets. The
frozen DINO cache has the last layer after DINO's final norm, while LightTAR reads it before, so its caches have both
the last and the middle layer. These runs need LightTAR 0.1.0 (`lighttar-legacy`).

The TILE interface, `multabench/embeddings-tile`, is frozen and cached once per dataset too, but it embeds each
string cell in the context of its row: the input is the whole row serialized as TILE serializes it, every column but
the target and the image column, and its embedding is the row's string cells, one 4096-dimensional vector per string
column (text or category) in `meta.json`'s `features` order, stored in float16 to halve the cache. A run serializes its own rows as loaded and looks them up, so a
row's cells are never paired with another row.

The CASE interface, `multabench/embeddings-case`, embeds whole rows after a context of the fold's training rows, so it
is cached per fold, like the tuned encoders, under `<dataset>/<size>/fold_<k>/`, for the fold's train and test rows.
The input is the row's cells as CASE reads them, every column but the target, joined by tabs, and its embedding the
3840-dimensional hidden state, in float16. The cache keeps the raw embeddings, so a run fits its own PCA on them.

[MMView](https://arxiv.org/abs/2612.40043) (`multabench/interfaces/mmview.py`) reads two caches per encoder.
`e5-<size>-layers` and `dino-<size>-layers` are frozen, once per dataset: E5's last 8 hidden states, pooled and
normalized as `e5-<size>`, and DINO's last 2 CLS tokens after its final norm, as `dino-<size>`. `e5-<size>-mmview` and
`dino-<size>-mmview` are tuned per fold, on the datasets TAR tunes: 4 LoRA copies of the encoder, each TAR's fine-tune
with seed 42 + k, trained together by packed cached LoRA (`multabench/finetune/packed_lora.py`), with `(inputs, 4,
hidden)` embeddings and the copies in `adapters.pt`. They are built apart from the other caches, by
`multabench/interfaces/mmview_caches.py` (`--jobs_file` lists the missing ones, `--upload` uploads them), and runs read
them from the Hub, or from the directory `MULTABENCH_MMVIEW_CACHES` names.

`load_embeddings` returns the embeddings aligned with `load_split`'s rows:

```python
from multabench import Size, load_embeddings

embeddings = load_embeddings("MUL_TEXT_WINE_REVIEW", fold=0, size=Size.TEN_K, encoder="e5-small")
embeddings.train["description"], embeddings.test["description"], embeddings.meta
```

`python -m multabench.embeddings.embed` embeds one dataset, and `python -m
multabench.embeddings.embed_sweep` runs it over encoders × datasets, with the same `--launcher` and
`--sbatch` options as `sweep.py`, and uploads the result with `--upload`:

```bash
python -m multabench.embeddings.embed_sweep --launcher slurm --sbatch="--partition=a100 --gres=gpu:1 --cpus-per-task=6 --mem=32G" --submit
python -m multabench.embeddings.embed_sweep --upload
```

## Pinned revisions

Each package version reads every dataset and embeddings repo at the commit pinned in
`multabench/datasets/revisions.json`, and ships the leaderboard's runs as of its release. After uploading to one of
those repos, `python -m multabench.datasets.revisions` pins them all to their current `main`.
