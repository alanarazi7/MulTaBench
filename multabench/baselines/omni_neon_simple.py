"""Self-contained MulTaBench candidate wrapper for Omni-Neon V6 Simple (edition='commercial').

Targets alanarazi7/MulTaBench@master (TabularModel API, docs/running.md#adding-a-model).
Original code: Copyright 2026 Pavan, Apache-2.0 (legacy Copyright 2025 StableAI notice
and all third-party notices retained in wheel dist-info/licenses/).
Does NOT import model dependencies at module import time (tests/test_registry.py rule).
Self-contained: zero imports from local staging helper modules.

IMPORTANT CONTRACT NOTES:
  - READS_IMAGE_FILES = False: Omni-Neon is a text/tabular model, NOT an image model.
    On MulTaBench image datasets, it receives frozen dino-small PCA numeric columns.
  - USE_CATEGORICAL_ENCODING = False, USE_CATEGORY_DTYPE = True: preserves categorical
    columns as pandas CategoricalDtype so omni_v6/features.py handles them natively.
  - USE_TEXT_EMBEDDINGS = True with enable_text_embeddings=False inside OmniNeonSystemModel:
    uses MulTaBench's frozen e5-small PCA embeddings without double-encoding PCA columns.
  - Dynamic hardware sizing: lazily reads MulTaBench's visible_cpus() and ram_limit_gb()
    (matching GPU_RUN_HARDWARE 8 CPUs / 32 GB on official H100 nodes), with optional
    OMNI_NEON_MEMORY_GB override.
  - Multi-GPU note: OmniNeonSystemModel selects logical GPU 0 (via CUDA_VISIBLE_DEVICES);
    on official single-GPU nodes cuda and cuda:0 match. On multi-GPU hosts, scope
    CUDA_VISIBLE_DEVICES explicitly before launching benchmark.py.
  - Checkpoint provisioning: matches official MulTaBench open-weights baselines
    (tabdpt13.py / limix2.py / thinkcat.py) — REQUIRED_ENV is empty and fit_model()
    lazily fetches all 9 SHA-256-verified Simple checkpoints via hf_hub_download()
    at pinned Hugging Face commit revisions (zero research_only/ weights). Setting
    OMNI_NEON_WEIGHTS_DIR overrides with a local clean simple/ directory.
  - Remaining before merge: Linux requirements-omnineon-simple.txt lockfile (via uv pip compile),
    official Linux benchmark.py smoke runs (1 text + 1 image; Windows fails importing fcntl in
    tabpfn4_api.py), structured-data-models==0.2.0 runtime parity check, legacy StableAI notice
    origin confirmation, and logo publishing approval.
"""
from __future__ import annotations

import atexit
import os
import re
import sys
import weakref
from pathlib import Path
from typing import Any

from multabench.baselines.abstract_model import TabularModel
from multabench.constants import SEED

# All 9 Simple core checkpoints — verified byte-for-byte SHA-256 identical between local
# Omni-Neon-6.0.0-Shipping/omni_v6/weights/simple/ and cached Hugging Face snapshots on 2026-12-30.
# Zero research_only/ checkpoints are listed or permitted.
# Tuple fields: (local_rel_path, hf_repo_id, pinned_commit_sha, remote_filename, sha256_hex)
_PINNED_SIMPLE_CHECKPOINTS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "medium_classification.pt",
        "nvidia/Kumo-Tabular",
        "3c3e10bbdb590ace29e7026847f92db3c603096d",
        "medium/classifier.pt",
        "70d6aee8fd13416300afead71a5145a40edb790952e2417d87f27b3f7e57793d",
    ),
    (
        "medium_regression.pt",
        "nvidia/Kumo-Tabular",
        "3c3e10bbdb590ace29e7026847f92db3c603096d",
        "medium/regressor.pt",
        "daa6a17420b5aed231007e5d2f9c712abe093b4f94b3e1189b178947a95fb725",
    ),
    (
        "large_classification.pt",
        "nvidia/Kumo-Tabular",
        "3c3e10bbdb590ace29e7026847f92db3c603096d",
        "large/classifier.pt",
        "cc21484316949641cc3d65a7bb6c36cdea854cc569435755ff23b850018ec613",
    ),
    (
        "large_regression.pt",
        "nvidia/Kumo-Tabular",
        "3c3e10bbdb590ace29e7026847f92db3c603096d",
        "large/regressor.pt",
        "745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421",
    ),
    (
        "tabicl_classification.ckpt",
        "jingang/TabICL",
        "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
        "tabicl-classifier-v2-20260212.ckpt",
        "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    ),
    (
        "tabicl_regression.ckpt",
        "jingang/TabICL",
        "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
        "tabicl-regressor-v2-20260212.ckpt",
        "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
    ),
    (
        "nori_1_5.pt",
        "Synthefy/Nori-1-5",
        "67cfc16070d439990522e2a394fbb4f19273baaa",
        "nori.pt",
        "8cd053a411fc7e7b2ad348e1d37e09d865b422be05d41ef3c41167d7839d6ab6",
    ),
    (
        "tabsil15/config.json",
        "aiden-jeon/tabsil-1-5",
        "dc1cdfafecbb6e0483309c3e7cf05f4b39777778",
        "config.json",
        "0b8d2571eafd8318fae0cb90cde0ad057946fabb619333bd98cc589288b749ea",
    ),
    (
        "tabsil15/model.safetensors",
        "aiden-jeon/tabsil-1-5",
        "dc1cdfafecbb6e0483309c3e7cf05f4b39777778",
        "model.safetensors",
        "6331968e6d5f6bdf41fe557cab9bc58a2de658cac1aed4ba5ab388d970c932e6",
    ),
)
# Exact required files matching tabarena_omni_neon_simple_lite_candidate/worker_bridge.py.
_REQUIRED_SIMPLE_CORE_FILES: tuple[str, ...] = tuple(entry[0] for entry in _PINNED_SIMPLE_CHECKPOINTS)
_REQUIRED_SIMPLE_TEXT_FILES: tuple[str, ...] = (
    "text_encoder/all-MiniLM-L6-v2/config.json",
    "text_encoder/all-MiniLM-L6-v2/model.safetensors",
)
_DEFAULT_PINNED_CACHE_DIR = Path.home() / ".cache" / "omni_neon_simple" / "weights_pinned"
_CUDA_RE = re.compile(r"^cuda(:\d+)?$")
_LOADED_REAL_CLASS_CACHE: dict[str, type] = {}


def _cleanup_weak(ref: "weakref.ReferenceType[OmniNeonSimple]") -> None:
    obj = ref()
    if obj is not None:
        try:
            obj.cleanup()
        except Exception:
            pass


def _validate_simple_weights_dir(
    weights_dir: str | os.PathLike[str] | None,
    *,
    require_text_encoder: bool = False,
) -> Path:
    """Fail closed if weights_dir is missing, contains research_only/, or lacks simple/ files."""
    raw = str(weights_dir).strip() if weights_dir is not None else ""
    if not raw:
        raw = str(os.environ.get("OMNI_NEON_WEIGHTS_DIR", "")).strip()
    if not raw:
        raise RuntimeError(
            "OMNI_NEON_WEIGHTS_DIR must point to a clean weights root containing simple/ only (no research_only/)."
        )
    root = Path(raw).expanduser().resolve()
    rdir = root / "research_only"
    if rdir.exists():
        raise PermissionError(
            f"Refusing to run OmniNeonSimple with restricted directory present: {rdir}."
        )
    sdir = root / "simple"
    if not sdir.is_dir():
        raise FileNotFoundError(f"Expected simple/ directory under {root}")
    required = list(_REQUIRED_SIMPLE_CORE_FILES)
    if require_text_encoder:
        required.extend(_REQUIRED_SIMPLE_TEXT_FILES)
    missing = [rel for rel in required if not (sdir / rel).is_file() or (sdir / rel).stat().st_size <= 0]
    if missing:
        raise FileNotFoundError(f"Missing or empty Simple weight file(s) under {sdir}: {missing}")
    return root


def _load_omni_neon_simple_class() -> type:
    """Load installed omni_neon_simple (edition='commercial') or opted-in OMNI_SIMPLE_CANDIDATE_ROOT."""
    try:
        import omni_neon_simple  # type: ignore[import-not-found]

        edition = getattr(omni_neon_simple, "EDITION_LOCKED", None)
        cls = getattr(omni_neon_simple, "OmniNeonSystemModel")
        if edition is not None and str(edition).lower() != "commercial":
            raise PermissionError(f"Refusing non-commercial omni_neon_simple edition={edition!r}")
        return cls
    except ModuleNotFoundError as exc:
        if exc.name != "omni_neon_simple":
            raise

    cand_env = str(os.environ.get("OMNI_SIMPLE_CANDIDATE_ROOT", "")).strip()
    if not cand_env:
        raise ModuleNotFoundError(
            "Package 'omni_neon_simple' is not installed. Publish/install the weights-free package, "
            "or set OMNI_SIMPLE_CANDIDATE_ROOT for local staging verification.",
            name="omni_neon_simple",
        )
    cand_root = Path(cand_env).expanduser().resolve()
    mod_file = cand_root / "omni_neon_system.py"
    if not mod_file.is_file():
        raise FileNotFoundError(
            f"OMNI_SIMPLE_CANDIDATE_ROOT={cand_root} does not contain omni_neon_system.py"
        )
    cache_key = str(mod_file)
    if cache_key in _LOADED_REAL_CLASS_CACHE:
        return _LOADED_REAL_CLASS_CACHE[cache_key]

    existing = sys.modules.get("omni_neon_system")
    if existing is not None:
        existing_raw = getattr(existing, "__file__", None)
        if not existing_raw or Path(existing_raw).resolve() != mod_file:
            raise ImportError(
                f"Conflicting 'omni_neon_system' already imported from {existing_raw!r}; expected {mod_file}."
            )
        mod = existing
    else:
        cand_str = str(cand_root)
        if cand_str not in sys.path:
            sys.path.insert(0, cand_str)
        import omni_neon_system as mod  # type: ignore[import-not-found]

        loaded_file = Path(getattr(mod, "__file__", "")).resolve()
        if loaded_file != mod_file:
            raise ImportError(
                f"Imported 'omni_neon_system' from unexpected path {loaded_file}; expected {mod_file}."
            )
    edition = getattr(mod, "EDITION_LOCKED", None)
    if str(edition).lower() != "commercial":
        raise PermissionError(
            f"Refusing non-commercial omni_neon_system.py (EDITION_LOCKED={edition!r}) from {mod_file}"
        )
    cls = getattr(mod, "OmniNeonSystemModel")
    _LOADED_REAL_CLASS_CACHE[cache_key] = cls
    return cls


def _validate_fit_columns(x_df: Any) -> Any:
    import numpy as np

    if len(x_df) == 0:
        raise ValueError("Training feature DataFrame must contain at least one row")
    cols = [str(c) for c in x_df.columns.tolist()]
    if not cols:
        raise ValueError("Training feature DataFrame must contain at least one column")
    if len(cols) != len(set(cols)):
        raise ValueError("Training DataFrame contains duplicate column names after string conversion")
    return np.array(cols, dtype=object)


def _validate_and_align_target(x_df: Any, y: Any, *, is_classifier: bool):
    import numpy as np
    import pandas as pd

    if isinstance(y, pd.DataFrame):
        raise ValueError(f"Expected 1D target, got DataFrame with shape {y.shape}")
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D target array, got shape {y_arr.shape}")
    if len(y_arr) != len(x_df):
        raise ValueError(f"Target length {len(y_arr)} does not match X length {len(x_df)}")
    if isinstance(y, pd.Series) and not y.index.equals(x_df.index):
        raise ValueError("Target alignment mismatch: y.index does not equal X.index")
    if pd.isna(y_arr).any():
        raise ValueError("Target contains missing (NaN/None) values")

    if not is_classifier:
        y_num = pd.to_numeric(pd.Series(y_arr, index=x_df.index), errors="raise").astype(np.float64)
        if not np.isfinite(y_num.to_numpy()).all():
            raise ValueError("Regression target contains non-finite values")
        return y_num, "regression", None

    try:
        classes = np.unique(y_arr)
        sorted_classes = sorted(classes.tolist())
    except TypeError as exc:
        raise ValueError(f"Classification labels must be mutually comparable for sorting: {exc}") from exc
    if len(classes) < 2:
        raise ValueError(f"Classification target must contain at least 2 classes, got {len(classes)}")
    if classes.tolist() != sorted_classes:
        raise ValueError(f"Unexpected class sort order: {classes.tolist()} != {sorted_classes}")
    kind = "binary" if len(classes) == 2 else "multiclass"
    return pd.Series(y_arr, index=x_df.index), kind, classes


def _check_query_columns(x_df: Any, feature_names_in: Any):
    if feature_names_in is None:
        return x_df
    expected = [str(c) for c in feature_names_in.tolist()]
    q_cols = [str(c) for c in x_df.columns.tolist()]
    if len(q_cols) != len(set(q_cols)):
        raise ValueError("Query DataFrame contains duplicate column names after string conversion")
    if set(q_cols) != set(expected):
        raise ValueError(f"Query columns {q_cols} do not match fitted features {expected}")
    out = x_df.copy()
    out.columns = q_cols
    return out.loc[:, expected]


def _reorder_proba_frame(probs: Any, classes: list[int], *, expected_rows: int):
    import numpy as np
    import pandas as pd

    if not isinstance(probs, pd.DataFrame):
        raise TypeError(f"Expected probability DataFrame, got {type(probs).__name__}")
    if not set(classes).issubset(set(probs.columns)):
        raise ValueError(f"Predicted probability columns {list(probs.columns)} do not cover {classes}")
    arr = probs.loc[:, classes].to_numpy(dtype=np.float64)
    if arr.shape != (expected_rows, len(classes)):
        raise ValueError(f"Expected shape {(expected_rows, len(classes))}, got {arr.shape}")
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("Predicted probabilities must be finite and non-negative")
    if not np.allclose(arr.sum(axis=1), 1.0, rtol=1e-4, atol=1e-4):
        raise ValueError("Predicted probabilities must sum to 1 per row")
    return arr


def _resolve_resource_budgets() -> tuple[int, float | None]:
    """Use MulTaBench's hardware helpers when available (e.g., 8 CPUs / 32 GB on official H100 nodes)."""
    num_cpus = max(1, int(os.cpu_count() or 1))
    memory_gb: float | None = None
    try:
        from multabench.utils.hardware import ram_limit_gb, visible_cpus

        num_cpus = max(1, int(visible_cpus()))
        mem_val = float(ram_limit_gb())
        if mem_val > 0.0:
            memory_gb = mem_val
    except ImportError:
        pass
    mem_env = str(os.environ.get("OMNI_NEON_MEMORY_GB", "")).strip()
    if mem_env:
        parsed = float(mem_env)
        if parsed <= 0.0:
            raise ValueError(f"OMNI_NEON_MEMORY_GB must be positive, got {mem_env!r}")
        memory_gb = parsed
    return num_cpus, memory_gb


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _link_or_copy(src: Path, dst: Path) -> None:
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            raise FileExistsError(f"Unexpected directory at checkpoint destination: {dst}")
    try:
        os.symlink(src, dst)
        return
    except OSError:
        pass
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def _resolve_simple_weights_dir(
    weights_dir: str | os.PathLike[str] | None,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    require_text_encoder: bool = False,
) -> Path:
    """Resolve clean simple/ weights: explicit OMNI_NEON_WEIGHTS_DIR override or pinned Hub fetch."""
    raw = str(weights_dir).strip() if weights_dir is not None else ""
    if not raw:
        raw = str(os.environ.get("OMNI_NEON_WEIGHTS_DIR", "")).strip()
    if raw:
        return _validate_simple_weights_dir(raw, require_text_encoder=require_text_encoder)

    from huggingface_hub import hf_hub_download

    root = Path(cache_dir).expanduser().resolve() if cache_dir else _DEFAULT_PINNED_CACHE_DIR.expanduser().resolve()
    rdir = root / "research_only"
    if rdir.exists():
        raise PermissionError(
            f"Refusing to use pinned cache root containing restricted directory: {rdir}."
        )
    sdir = root / "simple"
    sdir.mkdir(parents=True, exist_ok=True)
    for local_rel, repo_id, revision, filename, expected_sha in _PINNED_SIMPLE_CHECKPOINTS:
        fetched = Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)).resolve()
        actual_sha = _sha256_file(fetched)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {repo_id}@{revision}:{filename} ({local_rel}): "
                f"expected {expected_sha}, got {actual_sha}"
            )
        _link_or_copy(fetched, sdir / local_rel)
    return _validate_simple_weights_dir(root, require_text_encoder=require_text_encoder)


class OmniNeonSimple(TabularModel):
    MODEL_NAME = "Omni Neon Simple"
    SHORT_NAME = "omnineon-simple"
    ENV = "omnineon-simple"
    REQUIRED_ENV = ()
    NEEDS_GPU = True
    READS_IMAGE_FILES = False
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    USE_CATEGORY_DTYPE = True
    USE_TEXT_EMBEDDINGS = True
    USE_TARGET_ENCODER = True
    TIME_LIMIT_S = 3600.0

    def initialize_model(self):
        return None

    def fit_model(self, x_train, y_train, x_val, y_val):
        import pandas as pd

        OmniNeonSystemModel = _load_omni_neon_simple_class()

        dev_str = str(self.device).strip().lower()
        if not _CUDA_RE.match(dev_str):
            raise RuntimeError(f"Expected CUDA device (cuda or cuda:<idx>), got {self.device!r}")

        weights_dir = _resolve_simple_weights_dir(
            os.environ.get("OMNI_NEON_WEIGHTS_DIR"),
            require_text_encoder=False,  # MulTaBench supplies frozen e5-small PCA embeddings.
        )
        if not isinstance(x_train, pd.DataFrame):
            x_train = pd.DataFrame(x_train)
        feature_names_in = _validate_fit_columns(x_train)

        y_s, kind, classes = _validate_and_align_target(x_train, y_train, is_classifier=bool(self.is_cls))
        if self.is_cls and classes is not None and list(classes) != list(range(self.d_output)):
            raise ValueError(
                f"Expected LabelEncoder target classes {list(range(self.d_output))}, got {list(classes)}"
            )
        metric = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}[kind]
        num_cpus, memory_gb = _resolve_resource_budgets()

        self.cleanup()
        model = OmniNeonSystemModel(
            mode="simple",
            n_folds=5,
            enable_text_embeddings=False,
            weights_dir=str(weights_dir),
            worker_python=os.environ.get("OMNI_WORKER_PYTHON") or None,
            problem_type=kind,
            eval_metric=metric,
        )
        try:
            model._fit_system(
                x_train,
                y_s,
                problem_type=kind,
                eval_metric=metric,
                num_cpus=num_cpus,
                num_gpus=1,
                memory_limit=memory_gb,
                time_limit=self.TIME_LIMIT_S,
                random_state=SEED,
            )
        except BaseException:
            try:
                model.cleanup()
            except Exception:
                pass
            raise
        self.model_ = model
        self._feature_names_in = feature_names_in
        self._classes_expected = list(range(self.d_output)) if self.is_cls else None
        if not getattr(self, "_atexit_registered", False):
            atexit.register(_cleanup_weak, weakref.ref(self))
            self._atexit_registered = True

    def predict_from_processed(self, x):
        import pandas as pd

        if getattr(self, "model_", None) is None:
            raise RuntimeError("OmniNeonSimple must be fit before calling predict_from_processed")
        x_df = x.copy() if isinstance(x, pd.DataFrame) else pd.DataFrame(x)
        x_df = _check_query_columns(x_df, getattr(self, "_feature_names_in", None))
        if not self.is_cls:
            preds = self.model_._predict(x_df).to_numpy()
            if len(preds) != len(x_df):
                raise ValueError(f"Expected {len(x_df)} predictions, got {len(preds)}")
            return preds
        p = self.model_._predict_proba(x_df)
        arr = _reorder_proba_frame(p, self._classes_expected, expected_rows=len(x_df))
        if list(p.columns) != self._classes_expected:
            raise ValueError(
                f"Unexpected target-encoder class order: {list(p.columns)} != {self._classes_expected}"
            )
        return arr[:, 1] if self.d_output == 2 else arr

    def cleanup(self) -> None:
        model = getattr(self, "model_", None)
        if model is not None:
            try:
                model.cleanup()
            finally:
                self.model_ = None
