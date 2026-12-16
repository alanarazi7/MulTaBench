# Protected refs

- Never delete, rename, force-push or rewrite the `official-paper-version` branch or the `paper_version` tag: they pin
  the paper's code. Leave them out of any branch clean-up. `tests/test_paper_version.py` checks they stay in place.
