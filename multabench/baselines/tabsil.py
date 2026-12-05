from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.constants import SEED

# The TabSil 1.5 weights at the commit the Hub tag v1.5 points to, the tag tabsil 0.2.2 downloads by default; their
# config.json holds the default inference settings, which the estimators read.
WEIGHTS = "aiden-jeon/tabsil-1-5@dc1cdfafecbb6e0483309c3e7cf05f4b39777778"


class TabSil15(TabularModel):
    """TabSil 1.5 at tabsil 0.2.2's defaults: 8 members cycling four numeric transforms, at most 768 columns each,
    count columns for categoricals with more than 20 categories. tabsil needs scikit-learn>=1.7 and torch>=2.11, so it
    has its own lock, requirements-tabsil.txt, and venv. Categorical columns reach it as strings, which it encodes
    itself, and missing values as NaN."""

    MODEL_NAME = "TabSil 1.5"
    SHORT_NAME = "tabsil15"
    ENV = "tabsil"
    NEEDS_GPU = True
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    USE_TEXT_EMBEDDINGS = True
    USE_TARGET_ENCODER = True

    def initialize_model(self):
        return None

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        from tabsil import TabSilClassifier, TabSilRegressor
        model_cls = TabSilClassifier if self.is_cls else TabSilRegressor
        self.model_ = model_cls(WEIGHTS, device=str(self.device), random_state=SEED)
        self.model_.fit(x_train, y_train)
