import fcntl
import os
import time
from contextlib import contextmanager
from typing import Callable, TypeVar

import numpy as np
from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel
from multabench.constants import SEED

T = TypeVar("T")
# At most 10 requests in flight at once, to avoid rate limits; every run sharing SLOTS_DIR counts towards it.
MAX_IN_FLIGHT = 10
SLOTS_DIR = os.path.expanduser(os.getenv("TABPFN_API_SLOTS_DIR", "~/.cache/multabench/tabpfn-api-slots"))
ATTEMPTS = 3
TRANSIENT_STATUS = (408, 429, 500, 502, 503, 504)


@contextmanager
def api_slot(slots: int = MAX_IN_FLIGHT, slots_dir: str = SLOTS_DIR, poll_s: float = 1.0):
    """Holds one of `slots` lock files while a request is in flight, waiting while all are taken."""
    os.makedirs(slots_dir, exist_ok=True)
    while True:
        for i in range(slots):
            f = open(os.path.join(slots_dir, f"slot{i}.lock"), "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield
            finally:
                f.close()
            return
        time.sleep(poll_s)


def is_transient(exc: BaseException) -> bool:
    """A timeout, rate limit or server error the client gave up on, as TabArena's Prior Labs backend repeats them."""
    import httpx
    from tabpfn_client.errors import (CappedRetryableServerError, EmptyResponseError, RetryableServerError,
                                      StreamedServerError)
    if isinstance(exc, (RetryableServerError, CappedRetryableServerError, EmptyResponseError, httpx.TransportError)):
        return True
    if isinstance(exc, StreamedServerError):
        return exc.status_code in TRANSIENT_STATUS
    return type(exc) is RuntimeError and any(f"[HTTP {s}]" in str(exc) for s in TRANSIENT_STATUS)


def call_api(call: Callable[[], T]) -> T:
    """One client call inside an API slot, repeated after a transient failure with a growing pause outside it."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with api_slot():
                return call()
        except Exception as e:
            if attempt == ATTEMPTS or not is_transient(e):
                raise
            time.sleep(30 * attempt)


class TabPFN4Plus(TabularModel):
    """TabPFN-4 on Prior Labs' API as create_default_for_version serves it, TabArena's and STRABLE's TabPFN-4-Plus."""

    MODEL_NAME = "TabPFN-4-Plus"
    SHORT_NAME = "tabpfn4plus"
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    USE_TEXT_EMBEDDINGS = True
    USE_TARGET_ENCODER = True
    NEEDS_GPU = False
    ENV = "tabpfn4"
    # An API key from https://ux.priorlabs.ai; every fit and prediction uses its credits.
    REQUIRED_ENV = ("TABPFN_TOKEN",)
    VERSION = "v4"

    def initialize_model(self) -> None:
        # Every table is uploaded, never matched with one the server holds, as TabArena and STRABLE run it.
        os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor, set_access_token
        set_access_token(os.environ["TABPFN_TOKEN"])
        cat_feature = [i for i, c in enumerate(x_train.columns) if c in self.categorical_features]
        model_cls = TabPFNClassifier if self.is_cls else TabPFNRegressor
        self.model_ = model_cls.create_default_for_version(self.VERSION, random_state=SEED,
                                                           categorical_features_indices=cat_feature or None,
                                                           ignore_pretraining_limits=True)
        call_api(lambda: self.model_.fit(x_train, y_train))

    def predict_from_processed(self, x: DataFrame) -> np.ndarray:
        return call_api(lambda: super(TabPFN4Plus, self).predict_from_processed(x))
