# TG-Qwen-27B as a CASE-like encoder: preview results

Preview runs of TGQwen-Causilo 1.5 (PR #365's interface: Causilo 1.5 on its usual input plus 32 PCA components of
TG-Qwen-27B's row embeddings) on the folds cached so far. These are branch runs, not leaderboard runs: the official ones
come from `master` with `--official`, once the cache is complete.

- `TGQwen-Causilo 1.5.csv`: 215 runs, 40 text datasets, 10k, e5-small, cache revision `7413b5b` (215 of 238 folds).
- `embedding_cost.csv`: each cached fold's model load and embedding seconds, all on an RTX PRO 6000 (96 GB), not the
  cache's reference A100: median 837 s a fold (245 s loading), at most 99 minutes (Melbourne Airbnb, long texts),
  63 GPU-hours for the 215 folds.
- `smoke/`: TGQwen-RandomForest and TGQwen-TabPFN-v2.5 on fold 0 of Babies prices and Wine review, from the smoke cache
  at `e34554f`; TabPFN-v2.5 ran on CPU for Babies prices.
- `compare.py`: the tables below, against the leaderboard's Causilo 1.5 runs on the same folds
  (`PYTHONPATH=. python analysis/tgqwen_preview/compare.py --elo`).

Ratios are geometric means of the error ratio over folds; below 1 is better.

## Against CASE

| | Folds | TG-Qwen beats CASE | TG-Qwen / CASE | TG-Qwen / e5-small | CASE / e5-small |
|---|---|---|---|---|---|
| All | 215 | 27% | 1.052 | 0.956 | 0.909 |
| Classification | 111 | 24% | 1.037 | 0.911 | 0.879 |
| Regression | 104 | 30% | 1.068 | 1.007 | 0.943 |
| Regression without Video games sales | 99 | 31% | 1.017 | 0.968 | 0.952 |

TG-Qwen's clear win is Jigsaw toxicity (0.818, 5/5 folds); its largest losses are Video games sales (2.81), Fake job
posting (1.35), Spotify genres (1.21) and Kickstarter (1.11).

## Elo against every encoder

Causilo 1.5 with each encoder on the same 215 folds, RandomForest (e5-small) at 1000. Only these setups battle, so the
scale is not the leaderboard's.

| # | Causilo 1.5 + | Elo | 95% CI | Win rate | Elo, classification | Elo, regression |
|---|---|---|---|---|---|---|
| 1 | CASE | 2010 | 1934–2113 | 78% | 2191 | 1899 |
| 2 | MMView e5-large | 1964 | 1923–2015 | 72% | 2121 | 1873 |
| 3 | TG-Qwen | 1874 | 1805–1958 | 61% | 2024 | 1788 |
| 4 | MMView e5-small | 1867 | 1834–1906 | 60% | 1983 | 1812 |
| 5 | LightTAR-L | 1862 | 1797–1930 | 59% | 2074 | 1720 |
| 6 | e5-large | 1839 | 1801–1883 | 56% | 1965 | 1774 |
| 7 | e5-large-tar | 1837 | 1795–1881 | 57% | 2001 | 1737 |
| 8 | LightTAR-S | 1795 | 1727–1867 | 50% | 1983 | 1671 |
| 9 | e5-small | 1731 | 1685–1779 | 42% | 1822 | 1693 |
| 10 | e5-small-tar | 1697 | 1644–1750 | 37% | 1785 | 1660 |
| 11 | tfidf | 1607 | 1531–1671 | 28% | 1700 | 1563 |

TG-Qwen and CASE add their components to the e5-small text embeddings; the other encoders replace them.
