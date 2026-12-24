from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.constants import SEED

# Thinkcat-Small weights at the 40-char commit that Hub tag v1.0.0 points to.
HF_REPO = "Thinkcat-Labs/Thinkcat"
REVISION = "4c3453c7486e9428a4e7a8ab4f9db71c59a2a890"


class ThinkcatSmall(TabularModel):
    """Thinkcat-Small at thinkcat 1.0.2 defaults (size="small", mode="default").
    Categorical columns reach it as pandas categories, which it encodes natively, and missing
    values as NaN."""

    MODEL_NAME = "Thinkcat-Small"
    SHORT_NAME = "thinkcat"
    ENV = "thinkcat"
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
        from thinkcat import ThinkcatClassifier, ThinkcatRegressor

        model_cls = ThinkcatClassifier if self.is_cls else ThinkcatRegressor
        self.model_ = model_cls(
            size="small",
            mode="default",
            repo_id=HF_REPO,
            revision=REVISION,
            device=str(self.device),
            random_state=SEED,
        )
        self.model_.fit(x_train, y_train)
