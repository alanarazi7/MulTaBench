"""The models and encodings kept in sweeps (docs/protocol.md)."""

# Models that read the raw text or images themselves, so they run once, with no other encodings.
END_TO_END_MODELS = frozenset({"ConTextTab", "TabSTAR-v1.1", "TI-Adapter", "TIMF"})

# The selected models: every model that embeds runs on Frozen-S, but only these also run on the other encodings, except
# ON_REQUEST_ENCODINGS, and on any added later. A model that leaves this set keeps the results it has.
SELECTED_MODELS = END_TO_END_MODELS | frozenset({
    "CatBoost", "LightGBM", "RandomForest", "XGBoost", "RealMLP", "TabM",
    "TabPFN-v2", "TabPFN-v2.5", "TabPFN-3", "TabPFN-3.5", "TabPFN-4", "TabICLv2", "TabDPT-1.3",
    "Kumo-Tabular", "Kumo-Tabular-M", "Kumo-Tabular-S", "Causilo 1.5", "TabFM", "LimiX-2", "TabPOINT",
})

# TAR-S and TAR-L keep the results they have, but no model, selected or not, runs them any more. To run one again,
# take it and its encoders out of these sets.
ON_REQUEST_ENCODINGS = frozenset({"tar", "large-tar"})
ON_REQUEST_ENCODERS = frozenset({"e5-small-tar", "dino-small-tar", "e5-large-tar", "dino-large-tar"})
