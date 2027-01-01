"""MMView's models (interfaces/mmview.py), their baselines unchanged: TabPFN-3.5, Kumo-Tabular and LimiX-2 with each
member of their default ensembles reading its own view; Causilo 1.5, TabFM, TabICLv2 and TabPFN-4 with a share of it
per view; TabPOINT with each of its test-time passes reading its own view.
No wrapper adds members: compute stays that of the plain model."""
import functools
import importlib
from contextlib import contextmanager
from typing import Callable, Dict, Iterable, List, Tuple
from unittest.mock import patch

import numpy as np
import torch
from pandas import DataFrame, Series

from multabench.baselines.causilo15 import Causilo15
from multabench.baselines.kumo_tabular import TARGET, KumoEstimator, KumoTabular
from multabench.baselines.limix2 import LimiX2
from multabench.baselines.tabfm import TabFM
from multabench.baselines.tabicl_v2 import TabICLv2
from multabench.baselines.tabpfn import TabPFN3p5
from multabench.baselines.tabpfn4_api import TabPFN4
from multabench.baselines.tabpoint import TabPOINT
from multabench.constants import SEED
from multabench.interfaces.mmview import MMView
from multabench.interfaces.mmview_caches import N_VIEWS


@contextmanager
def default_estimators(view: int, n_views: int):
    """Inside, a TabPFN fit builds its default ensemble, all configurations, seeds and feature subsets drawn as for the
    whole ensemble, and keeps estimators view, view + n_views, ..."""
    from tabpfn.preprocessing.ensemble import TabPFNEnsemblePreprocessor
    init = TabPFNEnsemblePreprocessor.__init__

    def keep_view(self, *args, **kwargs):
        init(self, *args, **kwargs)
        keep = list(range(view, len(self.configs), n_views))
        self.configs, self.pipeline_seeds = [self.configs[i] for i in keep], self.pipeline_seeds[keep]
        self.pipelines = [self.pipelines[i] for i in keep]
        self.subsample_feature_indices = [self.subsample_feature_indices[i] for i in keep]
        if isinstance(self.subsample_row_indices, list):
            self.subsample_row_indices = [self.subsample_row_indices[i] for i in keep]

    TabPFNEnsemblePreprocessor.__init__ = keep_view
    try:
        yield
    finally:
        TabPFNEnsemblePreprocessor.__init__ = init


class MMViewTabPFN3p5(MMView):
    TABULAR_MODEL = TabPFN3p5

    def fit_views(self, x: DataFrame, y: Series):
        self.estimators = []
        for v, model in enumerate(self.views):
            with default_estimators(v, N_VIEWS):
                model.fit(x.copy(), y.copy())
            self.estimators.append(len(model.model_.ensemble_preprocessor_.configs))
            if not self.estimators[-1]:
                raise ValueError(f"TabPFN's default ensemble has fewer than {N_VIEWS} estimators: view {v} got none")

    def predict(self, x: DataFrame) -> np.ndarray:
        """TabPFN averages its estimators' probabilities and regression means, so each view weighs as many."""
        return np.average([model.predict(x.copy()) for model in self.views], axis=0, weights=self.estimators)


class ViewsKumoEstimator(KumoEstimator):
    """KumoEstimator on one frame per view, ensemble member m reading frame m mod the views."""

    def _table(self, frames: List[DataFrame]):
        import sdm
        tables = [sdm.TableTensor.from_pandas(df=frame, stypes=stypes, device=self.device)
                  for frame, stypes in zip(frames, self.stypes)]
        return sdm.EnsembleTable.from_tables(tables, member_table_ids=[m % len(frames)
                                                                       for m in range(self.num_estimators)])

    def fit(self, frames: List[DataFrame], y: Series):
        import sdm
        from sdm.cache import Cache
        self.model = sdm.models.KumoTabular(task=self.task, size=self.size, device=self.device)
        # Views share their column types, unless their columns differ, as LightTAR's and the frozen layers' do.
        first = sdm.infer_stypes(frames[0], _low_cardinality="infer")
        self.stypes = [first if frame.columns.equals(frames[0].columns)
                       else sdm.infer_stypes(frame, _low_cardinality="infer") for frame in frames]
        x_context = self._table(frames)
        target_stype = "numerical" if self.task == "regression" else "categorical"
        y_context = sdm.TableTensor.from_pandas(df=y.rename(TARGET).to_frame(), stypes={TARGET: target_stype},
                                                device=self.device)
        rows, cols = len(frames[0]), max(frame.shape[1] for frame in frames)
        self.batch_size = 1 if rows > 2_000 or rows * cols >= 50_000 else self.num_estimators
        self.context = None
        try:
            with torch.inference_mode(), self._inference(), patch.object(Cache, "_apply_tensor", lambda c, fn: c):
                self.model.fit(x=x_context, y=y_context, num_estimators=self.num_estimators,
                               estimator_batch_size=self.batch_size, generator=self._generator())
        except torch.OutOfMemoryError:
            self.context = (x_context, y_context)
        if self.context is not None:
            self.model.clear()
            torch.cuda.empty_cache()
        return self

    def _forward(self, frames: List[DataFrame]):
        x_query = self._table(frames)
        with torch.inference_mode(), self._inference():
            if self.context is None:
                return self.model.predict(x_query)
            return self.model(*self.context, x_query, num_estimators=self.num_estimators,
                              estimator_batch_size=self.batch_size, generator=self._generator())

    def predict_proba(self, frames: List[DataFrame]) -> np.ndarray:
        import sdm
        out = self._forward(frames)
        probs = np.zeros((len(frames[0]), self.n_classes), dtype=np.float32)
        probs[:, [int(label) for label in out.columns[sdm.Stype.numerical]]] = out.numerical.float().cpu().numpy()
        return probs


class MMViewKumoTabular(MMView):
    TABULAR_MODEL = KumoTabular

    def fit_views(self, x: DataFrame, y: Series):
        frames = []
        for model in self.views:
            model.fit_preprocessor(x_train=x.copy(), y_train=y.copy())
            frame, y_train = model.transform_preprocessor(x=x.copy(), y=y.copy(),
                                                          train_embeddings=model._train_embeddings)
            model._train_embeddings = {}
            frames.append(frame)
        inner = self.views[0]
        self.estimator = ViewsKumoEstimator(task="classification" if self.is_cls else "regression", size=inner.SIZE,
                                       num_estimators=inner.NUM_ESTIMATORS, n_classes=inner.d_output,
                                       device=self.device)
        self.estimator.fit(frames, y_train)

    def predict(self, x: DataFrame) -> np.ndarray:
        frames = [model.transform_preprocessor(x=x.copy(), y=None)[0] for model in self.views]
        if not self.is_cls:
            return self.estimator.predict(frames)
        probs = self.estimator.predict_proba(frames)
        return probs[:, 1] if self.views[0].d_output == 2 else probs


@contextmanager
def patched_init(classes: Iterable[type], change: Callable[[dict], dict]):
    """Inside, each class is built with change(kwargs) for the keyword arguments its caller gives."""
    inits = {cls: cls.__init__ for cls in classes}
    for cls, init in inits.items():
        cls.__init__ = functools.wraps(init)(lambda self, *args, _init=init, **kwargs: _init(self, *args,
                                                                                               **change(kwargs)))
    try:
        yield
    finally:
        for cls, init in inits.items():
            cls.__init__ = init


def _import(path: str) -> type:
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


def view_members(total: int) -> List[int]:
    """Splits a default ensemble of `total` members over the views, never adding any: few members go one per view."""
    if total < N_VIEWS:
        spread = {i * N_VIEWS // total for i in range(total)}
        return [int(v in spread) for v in range(N_VIEWS)]
    if total % N_VIEWS:
        raise ValueError(f"{total} default members do not split evenly over {N_VIEWS} views")
    return [total // N_VIEWS] * N_VIEWS


class MMViewPerFit(MMView):
    """One TABULAR_MODEL fit per view that gets members, built inside members(view), averaged with equal weights."""

    def view_members(self) -> List[int]:
        return [1] * N_VIEWS

    def members(self, view: int):
        raise NotImplementedError

    def fit_views(self, x: DataFrame, y: Series):
        self.fitted = [v for v, n in enumerate(self.view_members()) if n]
        for v in self.fitted:
            with self.members(v):
                self.views[v].model_ = self.views[v].initialize_model()
                self.views[v].fit(x.copy(), y.copy())

    def predict(self, x: DataFrame) -> np.ndarray:
        return np.mean([self.views[v].predict(x.copy()) for v in self.fitted], axis=0)


class MMViewShare(MMViewPerFit):
    """The default ensemble's MEMBERS split over the views by view_members, view v's estimators seeded SEED + v."""
    ESTIMATORS: Tuple[str, str]
    MEMBERS: Tuple[int, int]

    def view_members(self) -> List[int]:
        return view_members(self.MEMBERS[0 if self.is_cls else 1])

    def members(self, view: int):
        n = self.view_members()[view]
        return patched_init(map(_import, self.ESTIMATORS),
                            lambda kwargs: {**kwargs, "n_estimators": n, "random_state": SEED + view})


class MMViewCausilo15(MMViewShare):
    """Causilo 1.5 resolves n_estimators=None to 4 members for classification, so only views 0, 2, 4 and 6 fit there."""
    TABULAR_MODEL = Causilo15
    ESTIMATORS, MEMBERS = ("causilo.CausiloClassifier", "causilo.CausiloRegressor"), (4, 8)


class MMViewTabFM(MMViewShare):
    TABULAR_MODEL = TabFM
    ESTIMATORS, MEMBERS = ("tabfm.TabFMClassifier", "tabfm.TabFMRegressor"), (32, 32)


class MMViewTabICLv2(MMViewShare):
    TABULAR_MODEL = TabICLv2
    ESTIMATORS, MEMBERS = ("tabicl.TabICLClassifier", "tabicl.TabICLRegressor"), (8, 8)


class MMViewTabPFN4(MMViewShare):
    """The API builds TabPFN-4's ensemble, 4 members by default, so views 0, 2, 4 and 6 each fit one member there."""
    TABULAR_MODEL = TabPFN4
    ESTIMATORS, MEMBERS = ("tabpfn_client.TabPFNClassifier", "tabpfn_client.TabPFNRegressor"), (4, 4)


class MMViewLimiX2(MMViewPerFit):
    TABULAR_MODEL = LimiX2

    def members(self, view: int):
        """LimiX's members are its config's pipelines: view v keeps pipelines v, v + N_VIEWS, ... of the default."""
        def keep(kwargs):
            config = dict(kwargs["inference_config"])
            config["pipelines"] = config["pipelines"][view::N_VIEWS]
            return {**kwargs, "inference_config": config}
        return patched_init([_import("inference.v2_0.predictor.LimiXPredictor")], keep)


@contextmanager
def tabpoint_pass(current: int, outputs: Dict[int, np.ndarray], n_classes: int):
    """Inside, a TabPOINT prediction computes only its pass `current`, into outputs, and returns the pool of the passes
    so far by the package's own rule. Regression passes are pooled by the package. A classification pass shuffles the
    classes by a seed that includes its table's column count, which differs between views, so the package unshuffles
    each pass alone, the others being uniform, and their log-probabilities are averaged here. n_classes is 0 for
    regression. Yields the list of the prediction's passes."""
    from tabpoint._impl import predict, protocol
    if not n_classes:
        owner, name = predict, "regress_validated"
    elif n_classes > 10:  # one pass is then several classify calls, one per sub-task of the output coding
        owner, name = protocol, "classify_ecoc"
    else:
        owner, name = predict, "classify"
    compute, diffusion_predict, passes = getattr(owner, name), protocol.diffusion_predict, []

    def one_pass(*args, **kwargs):
        i = len(passes)
        passes.append(i)
        if n_classes and i != current:
            query, k = args[2], args[4]
            return np.full((len(query), k), 1 / k)
        if i == current:
            outputs[i] = compute(*args, **kwargs)
        return outputs[min(i, current)]

    def pooled(*args, **kwargs):
        passes.clear()  # the package predicts again from the first pass, with smaller batches, when the GPU runs out
        y_pred = diffusion_predict(*args, **kwargs)
        if not n_classes:
            return y_pred
        outputs[current] = np.log(y_pred)  # the pass' log-probabilities over the number of passes, up to a constant
        total = sum(outputs.values())
        p = np.exp(total - total.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True)

    with patch.object(owner, name, one_pass), patch.object(protocol, "diffusion_predict", pooled):
        yield passes


class MMViewTabPOINT(MMView):
    """TabPOINT's default passes, 8, or 4 on a table of 4,000,000 cells or more, each reading the table of its own view,
    evenly spaced views for 4. A pass keeps its own transform, signs, code orders and row or column subset."""
    TABULAR_MODEL = TabPOINT

    @classmethod
    def warmup(cls, device):
        TabPOINT.warmup(device)

    def fit_views(self, x: DataFrame, y: Series):
        for model in self.views:
            model.fit(x.copy(), y.copy())

    def predict(self, x: DataFrame) -> np.ndarray:
        outputs, n_classes = {}, self.views[0].d_output if self.is_cls else 0
        current, n_passes = 0, 1
        while current < n_passes:
            with tabpoint_pass(current, outputs, n_classes) as passes:
                y_pred = self.views[current * N_VIEWS // n_passes].predict(x.copy())
            current, n_passes = current + 1, len(passes)
        return y_pred


MMVIEW_MODELS = [MMViewTabPFN3p5, MMViewKumoTabular, MMViewCausilo15, MMViewLimiX2, MMViewTabFM, MMViewTabICLv2,
                 MMViewTabPFN4, MMViewTabPOINT]
