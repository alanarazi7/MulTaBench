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

[LightTAR](https://arxiv.org/abs/2611.17600) ([code](https://github.com/eilamshapira/LightTAR)), `e5-small-lighttar`
and `e5-large-lighttar`, runs on frozen E5's last and middle layers, the twelfth of e5-large's 24 and the sixth of
e5-small's 12. The frozen E5 cache already has the last layer, so LightTAR's own,
`multabench/embeddings-e5-<size>-lighttar`, has only the middle one, keyed and pooled as E5's, and a run reads both.
LightTAR projects each column on the training rows and their target to its
default 30 PCA and 5 supervised features. Like `e5-small-tar`, it runs on the text datasets only.
`dino-small-lighttar` does the same with DINO's CLS token on the image datasets. The frozen DINO cache has the last
layer after DINO's final norm, while LightTAR reads it before, so `multabench/embeddings-dino-small-lighttar` has both
the last and the middle layer, the sixth of 12; `dino-large-lighttar`'s, the twelfth of 24. Like `dino-small-tar`, their
runs embed the text columns with frozen E5 of the same size.

The TILE interface, `multabench/embeddings-tile`, is frozen and cached once per dataset too, but it embeds each
string cell in the context of its row: the input is the whole row serialized as TILE serializes it, every column but
the target and the image column, and its embedding is the row's string cells, one 4096-dimensional vector per string
column (text or category) in `meta.json`'s `features` order, stored in float16 to halve the cache. A run serializes its own rows as loaded and looks them up, so a
row's cells are never paired with another row.

The CASE interface, `multabench/embeddings-case`, embeds whole rows after a context of the fold's training rows, so it
is cached per fold, like the tuned encoders, under `<dataset>/<size>/fold_<k>/`, for the fold's train and test rows.
The input is the row's cells as CASE reads them, every column but the target, joined by tabs, and its embedding the
3840-dimensional hidden state, in float16. The cache keeps the raw embeddings, so a run fits its own PCA on them.

MMView (`multabench/interfaces/mmview.py`) reads two caches per encoder. `e5-<size>-layers` and `dino-<size>-layers`
are frozen, once per dataset: E5's last 8 hidden states, pooled and normalized as `e5-<size>`, and DINO's last 2 CLS
tokens after its final norm, as `dino-<size>`. `e5-<size>-mmview` and `dino-<size>-mmview` are tuned per fold, on the
datasets TAR tunes: 8 LoRA copies of the encoder, each TAR's fine-tune with seed 42 + k, trained together by packed
cached LoRA (`multabench/finetune/packed_lora.py`), with `(inputs, 8, hidden)` embeddings and the copies in
`adapters.pt`. They are not on the Hub: build them with `embed_sweep --encoders e5-small-layers,...` and point
`MULTABENCH_MMVIEW_CACHES` at the output directory, which the runs read.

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
