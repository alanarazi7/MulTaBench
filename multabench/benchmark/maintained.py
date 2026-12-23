"""The models kept on every encoding; any other model runs on Frozen-S only (docs/protocol.md)."""

# Every model runs on Frozen-S; only these also run on the other encodings and on any added later. A model that leaves
# this set keeps the results it has.
MAINTAINED_MODELS = frozenset({
    "CatBoost", "LightGBM", "RandomForest", "XGBoost", "RealMLP", "TabM",
    "TabPFN-v2", "TabPFN-v2.5", "TabPFN-3", "TabPFN-3.5", "TabPFN-3.5-Fast", "TabICLv2", "TabDPT-1.3",
    "Kumo-Tabular", "Kumo-Tabular-M", "Kumo-Tabular-S", "Causilo", "Causilo 1.5", "TabFM", "LimiX-2",
    "Xiaomi-TabLDM", "EXAONE-Tabular", "TabPFN-4", "TabPOINT",
})
