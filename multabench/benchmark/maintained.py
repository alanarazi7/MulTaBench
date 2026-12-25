"""The models and encodings kept in sweeps (docs/protocol.md)."""

# Every model runs on Frozen-S; only these also run on the other encodings, but ON_REQUEST_ENCODINGS, and on any added
# later. A model that leaves this set keeps the results it has.
MAINTAINED_MODELS = frozenset({
    "CatBoost", "LightGBM", "RandomForest", "XGBoost", "RealMLP", "TabM",
    "TabPFN-v2", "TabPFN-v2.5", "TabPFN-3", "TabPFN-3.5", "TabPFN-3.5-Fast", "TabICLv2", "TabDPT-1.3",
    "Kumo-Tabular", "Kumo-Tabular-M", "Kumo-Tabular-S", "Causilo", "Causilo 1.5", "TabFM", "LimiX-2",
    "Xiaomi-TabLDM", "EXAONE-Tabular", "TabPFN-4", "TabPOINT",
})

# TAR-S and TAR-L keep the results they have, but no model, maintained or not, runs them any more. To run one again,
# take it and its encoders out of these sets.
ON_REQUEST_ENCODINGS = frozenset({"tar", "large-tar"})
ON_REQUEST_ENCODERS = frozenset({"e5-small-tar", "dino-small-tar", "e5-large-tar", "dino-large-tar"})
