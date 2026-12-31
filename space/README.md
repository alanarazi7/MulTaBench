---
title: MulTaBench
emoji: 🧩
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: true
short_description: Elo leaderboard for tabular models on text and image data
---

# MulTaBench leaderboard

The leaderboard of [MulTaBench](https://github.com/alanarazi7/MulTaBench): a static page that reads the CSVs in `data/`,
written by `python -m multabench.leaderboard.export` from `multabench/leaderboard/models/`, `models_tar/`,
`models_large/`, `models_large_tar/`, `models_legacy_lighttar/`, `models_large_legacy_lighttar/`, `models_lighttar/`,
`models_large_lighttar/`, `models_tfidf/`, `models_tile/`, `models_case/`, `models_mmview/`, `models_large_mmview/`,
`models_mmview_lighttar/` and `models_large_mmview_lighttar/`: each model that reads embeddings is an entry with
Frozen-S, one with TAR-S, one with Frozen-L, one with TAR-L, one with LegacyLightTAR and one with LegacyLightTAR-L
encoders, and one each with TF-IDF, TILE and CASE on the text datasets; the models MMView wraps have an MMView-S entry
too, and some an MMView-L one. LightTAR, LightTAR-L and MMView on them are added as each model's runs finish.

To update the Space after the results change:

```bash
python -m multabench.leaderboard.export
huggingface-cli upload multabench/leaderboard space . --repo-type space
```
