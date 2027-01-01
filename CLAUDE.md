# Protected refs

- Never delete, rename, force-push or rewrite the `official-paper-version` branch or the `paper_version` tag: they pin
  the paper's code. Leave them out of any branch clean-up. `tests/test_paper_version.py` checks they stay in place.

# Keeping the tests green

- Before a merge, read the pull request's checks (`gh pr checks <number>`). Never merge on a failed check, even one that
  looks unrelated. A merge need not wait for a running check, unless the pull request's previous run failed.
- After a merge, check the `master` run. If it fails, fix it before merging anything else: a red `master` hides new
  breaks.
- A change often needs a second file, which the tests check. Update both in the same pull request:

| Change | Also update | Test file |
|---|---|---|
| Result CSVs, or the boards' code in `multabench/leaderboard/` | `space/data/`, with `python -m multabench.leaderboard.export` after the last edit and the last merge of `master` | `test_space_data.py` |
| A model with results | its row in `space/data/models.csv`, and its logo | `test_space_data.py` |
| A dataset or fold without a result | `MISSING_REASONS` in `multabench/leaderboard/export.py`, or `RAW_IMAGE_MODELS` for a model that reads only images | `test_leaderboard_results.py` |
| A results directory | `ENCODING_DIRS` in `export.py`, and the package data in `pyproject.toml` | `test_leaderboard_results.py` |
| A cached encoder | its pin, with `python -m multabench.datasets.revisions` after the upload | `test_datasets_info.py` |

- Keep torch and the other `bench` packages out of the modules that `multabench` itself imports
  (`test_core_imports.py`).
- When a rule gets an exception, such as a model that runs on some datasets only, search `tests/` for the old rule.
- In tests, don't hard-code how many models or encoders there are: each addition breaks the count. Check the property.
- Compare boards by their key columns, not by row order: ties sort differently from one machine to another.
