from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.constants import SEED

# The pinned Hub commit of the released Bishop 1.0 weights.
HF_REPO = "lec-ai/bishop-1.0"
REVISION = "0884e38a27824f3a1d8afa2fc85f4818c39318cd"


class Bishop1(TabularModel):
    """Bishop 1.0 (LEC AI) at lecai_bishop 1.0.0 defaults: 32 members, no tuning, no validation split.
    Categorical columns reach it as pandas categories, which it encodes itself, and missing values as NaN.
    More than 10 classes go through an output coding inside the package, with the same 32 members.
    It runs on the first visible CUDA GPU."""

    MODEL_NAME = "Bishop 1.0"
    SHORT_NAME = "bishop1"
    ENV = "bishop1"
    NEEDS_GPU = True
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    USE_TEXT_EMBEDDINGS = True
    USE_TARGET_ENCODER = True
    USE_CATEGORY_DTYPE = True

    def initialize_model(self):
        return None

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        from Bishop.estimators import BishopClassifier, BishopRegressor
        from huggingface_hub import hf_hub_download

        model_cls, kind = (BishopClassifier, "cls") if self.is_cls else (BishopRegressor, "reg")
        weights = hf_hub_download(HF_REPO, f"Bishop-1_{kind}.safetensors", revision=REVISION)
        self.model_ = model_cls(model_path=weights, random_state=SEED)
        self.model_.fit(x_train, y_train)
