import os
from typing import List

import numpy as np
from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.constants import SEED

# The package's "auto" checkpoint as of its release; pinned so a newer TabPFN default doesn't change the model.
TABPFN_VERSION = "v3.5"
# DataLoader workers that decode images; a runtime setting, not a model one (the package's default is 0).
NUM_WORKERS = 6


class TIMF(TabularModel):
    """TIMF (Luo et al., Neurocomputing 2026): TabPFN-3.5 row embeddings fused with a fine-tuned ResNet-50.

    End to end: it reads the raw images, so the image encoder of the run is unused. Text goes in as E5 + PCA, as for
    TabPFN. Package defaults throughout; it holds out 20% of the training rows itself to pick the epoch."""

    MODEL_NAME = "TIMF"
    SHORT_NAME = "timf"
    # Needs tabpfn>=10.3 and tabpfn-extensions<0.8: its own lock, requirements-timf.txt, and venv.
    ENV = "timf"
    REQUIRED_ENV = ("TABPFN_TOKEN",)
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = True
    USE_TEXT_EMBEDDINGS = True
    USE_TARGET_ENCODER = True
    READS_IMAGE_FILES = True

    def initialize_model(self):
        return None

    def estimator_cls(self):
        from timf import TIMFClassifier, TIMFRegressor
        return TIMFClassifier if self.is_cls else TIMFRegressor

    def fit(self, x: DataFrame, y: Series):
        if not (self.image_column and self.image_folder):
            raise ValueError(f"{self.MODEL_NAME} needs an image column")
        self._train_images = self.image_paths(x)
        super().fit(x.drop(columns=[self.image_column]), y)
        self._train_images = None

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        cat_features = [i for i, c in enumerate(x_train.columns) if c in self.categorical_features]
        self.model_ = self.estimator_cls()(model_path=None, model_version=TABPFN_VERSION, device=str(self.device),
                                           random_state=SEED, num_workers=NUM_WORKERS, verbose=int(self.verbose),
                                           categorical_features_indices=cat_features or None)
        self.model_.fit(x_train.to_numpy(dtype=np.float32), self._train_images, y_train.to_numpy())

    def predict(self, x: DataFrame) -> np.ndarray:
        images = self.image_paths(x)
        x, _ = self.transform_preprocessor(x=x.drop(columns=[self.image_column]), y=None)
        x = x.to_numpy(dtype=np.float32)
        if not self.is_cls:
            return self.model_.predict(x, images)
        probs = self.model_.predict_proba(x, images)
        return probs[:, 1] if self.d_output == 2 else probs

    def image_paths(self, x: DataFrame) -> List[str]:
        values = x[self.image_column]
        if values.isna().any():
            raise ValueError(f"{self.MODEL_NAME}: {values.isna().sum()} rows have no image")
        return [os.path.join(self.image_folder, v.decode() if isinstance(v, bytes) else str(v)) for v in values]


class TIAdapter(TIMF):
    """TI-Adapter (Luo et al., Neurocomputing 2026): as TIMF, but the ResNet-50 is frozen and adapters are trained."""

    MODEL_NAME = "TI-Adapter"
    SHORT_NAME = "tiadapter"

    def estimator_cls(self):
        from timf import TIAdapterClassifier, TIAdapterRegressor
        return TIAdapterClassifier if self.is_cls else TIAdapterRegressor
