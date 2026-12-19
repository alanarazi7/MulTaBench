# TG-Qwen-27B as a CASE-like encoder: preview results

Preview runs of TGQwen-Causilo 1.5 (PR #365's interface: Causilo 1.5 on its usual input plus 32 PCA components of
TG-Qwen-27B's row embeddings) on every cached fold. These are branch runs, not leaderboard runs: the official ones
come from `master` with `--official`.

- `TGQwen-Causilo 1.5.csv`: 240 runs, 40 text datasets x 6 folds, 10k, e5-small; the last 25 on cache revision `91ead45` (all 240 folds).
- `embedding_cost.csv`: each cached fold's model load and embedding seconds, all on an RTX PRO 6000 (96 GB), not the
  cache's reference A100: median 844 s a fold (250 s loading), at most 99 minutes (Melbourne Airbnb),
  73 GPU-hours for the 240 folds.
- `smoke/`: TGQwen-RandomForest and TGQwen-TabPFN-v2.5 on fold 0 of Babies prices and Wine review, from the smoke cache
  at `e34554f`; TabPFN-v2.5 ran on CPU for Babies prices.
- `compare.py`: the tables below, against the leaderboard's Causilo 1.5 runs on the same folds
  (`PYTHONPATH=. python analysis/tgqwen_preview/compare.py --elo`).

Ratios are geometric means of the error ratio over folds; below 1 is better.

## Against CASE

| | Folds | TG-Qwen beats CASE | TG-Qwen / CASE | TG-Qwen / e5-small | CASE / e5-small |
|---|---|---|---|---|---|
| All | 240 | 30% | 1.050 | 0.960 | 0.915 |
| Classification | 120 | 28% | 1.032 | 0.916 | 0.887 |
| Regression | 120 | 32% | 1.067 | 1.007 | 0.943 |
| Regression without Video games sales | 114 | 34% | 1.015 | 0.967 | 0.953 |

TG-Qwen's clear win is Jigsaw toxicity (0.824, 6/6 folds); its largest losses are Video games sales (2.76), Fake job
posting (1.35), Spotify genres (1.21) and Kickstarter (1.11).

## Elo against every encoder

Causilo 1.5 with each encoder on the same 240 folds, RandomForest (e5-small) at 1000. Only these setups battle, so the
scale is not the leaderboard's.

| # | Causilo 1.5 + | Elo | 95% CI | Win rate | Elo, classification | Elo, regression |
|---|---|---|---|---|---|---|
| 1 | CASE | 1994 | 1917–2096 | 76% | 2186 | 1875 |
| 2 | MMView e5-large | 1962 | 1921–2012 | 72% | 2120 | 1872 |
| 3 | MMView e5-small | 1869 | 1835–1909 | 61% | 1989 | 1813 |
| 4 | TG-Qwen | 1867 | 1800–1949 | 60% | 2022 | 1779 |
| 5 | LightTAR-L | 1861 | 1797–1929 | 59% | 2075 | 1718 |
| 6 | e5-large-tar | 1833 | 1793–1874 | 56% | 1997 | 1736 |
| 7 | e5-large | 1830 | 1794–1872 | 55% | 1962 | 1762 |
| 8 | LightTAR-S | 1790 | 1725–1855 | 50% | 1986 | 1661 |
| 9 | e5-small | 1733 | 1687–1780 | 43% | 1826 | 1696 |
| 10 | e5-small-tar | 1696 | 1646–1746 | 38% | 1789 | 1656 |
| 11 | tfidf | 1606 | 1530–1669 | 28% | 1697 | 1565 |

TG-Qwen and CASE add their components to the e5-small text embeddings; the other encoders replace them.
