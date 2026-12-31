# TODO

Work in progress towards the first release of the living leaderboard. Items are removed from this
file as the PRs that complete them are merged.

## Embedding cache

- [ ] Re-time the frozen encoders on an H100, as the tuned ones were. Until then, `with_tar_encode_times` in
      `multabench/leaderboard/embedding_cost.py` charges frozen runs the tuned caches' encoding time.
- [ ] LightTAR embeds with its own, faster pipeline: DINO-small on Hateful Memes takes it 72 s for 9K rows, with its
      fit, against about 260 s for our frozen cache, both on A100s. The board charges LightTAR Frozen-S's encoding
      time plus its own fit and transform, so it never looks cheaper than Frozen-S. Optimize the frozen encoders'
      embedding (batching, image loading), re-time it on an H100 and charge LightTAR its own time.

## Runs

- [ ] LightTAR 0.2.3: add the other active models once their runs finish, and TabDPT-1.3's image runs.
      Then drop `PARTLY_RUN`, `TEXT_ONLY_ENTRIES` and TabDPT-1.3's `MISSING_REASONS`.
- [ ] Remove LightTAR 0.2.2 (LegacyLightTAR) once every active model has its 0.2.3 entries: its entries and results
      (`models_legacy_lighttar/`, `models_large_legacy_lighttar/`), the four `-lighttar` encoders, the gate
      (`gate_lighttar`, `GATED_LIGHTTAR_ENCODERS`), its pins, costs, docs and tests. Make 0.2.3 the `lighttar` extra
      and update the locks. Inactive models then have no LightTAR entry.
- [ ] TILE: LimiX-2 on Melbourne Airbnb, 6 runs, flagged missing. Its 10K × 1,646 training context nearly fills the
      H100, and LimiX-2 recomputes it for every test batch, which goes out of memory down to 9 rows in the first of 32
      members. Leads: compute the training context once per member and reuse it for every test batch, upstream or
      in the wrapper, or a GPU with more memory, which the official runs' hardware rules out.

- [ ] Move `benchmark.py`, `sweep.py` and `collect_results.py` into the package, like
      `multabench.embeddings.embed`, so they run with `python -m` without a checkout.
- [ ] Split `benchmark.py` into a few functions in `multabench/benchmark/` (argument parsing,
      encoder resolution, running and writing the result), leaving the script a thin entry point.
- [ ] Separate LightTAR-MMView from MMView: today it is only an `mmview*` model run with a `-lighttar-023` encoder,
      through special cases in `MMView._views`. Give it a named encoder that returns its 8 views, and split `_views`.
- [ ] `sweep.py` takes one `--sbatch`, so a sweep mixing CPU and GPU runs has to be split in two by
      hand. Group its runs by `run_hardware` and take a second set of sbatch arguments for CPU runs.
- [ ] AutoGluon multimodal, the last end-to-end model, which takes the raw table without our preprocessing; the paper
      covered it.
- [ ] ConTextTab reads dates natively, but the shared preprocessing expands them first. Add a
      `USE_DATE_TRANSFORMATION` flag that ConTextTab turns off, see the TODO in `abstract_model.py`.

## Datasets

- [ ] Product Sentiment (`MUL_TEXT_PRODUCT_SENTIMENT`) has the class names Positive and No Sentiment swapped against
      the CrowdFlower source, as [TabGym](https://github.com/ShohamGR/tabgym) found. Only models that read label
      names see it (ConTextTab, TabSTAR-v1.1, CASE); in a 6-fold smoke run with a fixed copy every model moved within
      noise, as they train on ~3.4K labelled rows, so it matters mainly for few-shot LLMs. Draft #374 adds the fixed
      copy as a pending dataset; switching the board to it is still to decide.

## Leaderboard

- [ ] Improvability as a secondary column.
- [ ] Time every model the same way: TabPOINT's untimed warm-up and the frozen encoders' charged time leave out
      one-time costs (compiling, loading the weights) that the other models pay inside their timed fit. Give every
      GPU model a warm-up on a fixed synthetic table, as TabArena does, and rerun the board's times with it.
- [ ] Improve the Pareto plot and the cost reporting, as the Elo plot now joins each encoder's dots across the models.
- [ ] Update the Space from `master` with a GitHub Action: rerun `multabench.leaderboard.export` and upload
      `space/` when `multabench/leaderboard/models/` changes. It is uploaded by hand for now.

## Submission policy

Every model runs on Frozen-S, and only the active ones, `MAINTAINED_MODELS`, with the other encoders but TAR (see
`docs/protocol.md`). Still to decide:

- [ ] Check on the original grid how well a model's Frozen-S rank predicts its rank with the other encoders, i.e. what
      running Frozen-S only loses.
- [ ] New encoding methods, such as multi-view ensembles, LLM encoders or interfaces like TILE and CASE: run them on a
      small panel of reference models instead of every model. Pick the panel on the original grid, as the fewest
      models that keep the encodings' ranking.
- [ ] Models that train on each dataset, such as LLMs fine-tuned per fold: a compute cap per run, or a separate tier
      with the cost next to the Elo.

## Core package

- [ ] A public model protocol, any object with `fit` and `predict`, and `evaluate(model, dataset, fold, size)` in the
      core: `load_split`, `fit`, `predict`, `score` and the timings, returning one row in the
      `leaderboard/models/*.csv` schema. `benchmark.py` calls it, and the `TabularModel` baselines implement it.
- [ ] `featurize(split, text_encoder, image_encoder)` in the `bench` extra: the frozen-encoder and per-column PCA
      preprocessing as a standalone step, so a protocol model gets the baselines' features. It builds on the shared
      embedding preprocessing below.

## README

- [ ] A figure of the benchmark near the top, the way the [TabSTAR README](https://github.com/alanarazi7/TabSTAR) has
      one; the badges, quick links and citation are in (#207).

## Later, not needed for the first release

- `--size full` results.
- A time limit per (model, dataset, fold), excluding encoder fine-tuning, with a result row with
  `"status": "timeout"`.
- macOS: torch and LightGBM/XGBoost each bundle their own libomp, and the import order decides
  which one breaks.
