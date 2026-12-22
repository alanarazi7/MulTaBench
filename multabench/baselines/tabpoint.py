from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel

# The commit of the gated weights TabArena benchmarked (#829); reading them needs an approved HF token.
WEIGHTS = "kingofabs/tabpoint@a1086a03f8cad284b420938a80de3176525696c0"


class TabPOINT(TabularModel):
    """UofT's TabPOINT at TabArena's default: its fixed protocol, deterministic, with compile and FlashAttention-4."""

    MODEL_NAME = "TabPOINT"
    SHORT_NAME = "tabpoint"
    ENV = "tabpoint"
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    USE_TEXT_EMBEDDINGS = True
    USE_TARGET_ENCODER = True
    USE_CATEGORY_DTYPE = True

    @classmethod
    def warmup(cls, device):
        """TabArena's warm-up: compiles the network's round and FlashAttention-4 on a fixed synthetic table."""
        import tabpoint

        if device.type == "cuda":
            tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
            tabpoint.warm_up(WEIGHTS, str(device))

    def initialize_model(self):
        import tabpoint

        cls = tabpoint.TabPOINTClassifier if self.is_cls else tabpoint.TabPOINTRegressor
        return cls(checkpoint=WEIGHTS, device=str(self.device))

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        self.model_.fit(x_train, y_train)
