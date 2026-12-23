import os

from pandas import DataFrame, Series

from multabench.baselines.abstract_model import TabularModel

# The pinned commit of the released weights (config.json + model.safetensors) on the Hub; the repository is gated.
HF_REPO = "kingofabs/tabpoint"
REVISION = "a1086a03f8cad284b420938a80de3176525696c0"
# Names a local folder with the two files, read in place of the Hub commit.
WEIGHTS_ENV = "TABPOINT_CHECKPOINT"
# Set to 1 to run on a GPU without FlashAttention-4: PyTorch's own attention kernel, the same predictions up to half-precision
# rounding, slower on long tables. Unset, such a fit stops with an error.
ALLOW_PLAIN_ATTENTION_ENV = "TABPOINT_ALLOW_PLAIN_ATTENTION"


def checkpoint() -> str:
    return os.environ.get(WEIGHTS_ENV) or f"{HF_REPO}@{REVISION}"


def require_flash_attention() -> None:
    """Stop a GPU fit that would run without FlashAttention-4. The library reports "on", "not installed" (the flash-attn-4
    package does not import) or "failed" (a call failed on this GPU and the library fell back)."""
    import tabpoint
    import torch
    if not torch.cuda.is_available() or os.environ.get(ALLOW_PLAIN_ATTENTION_ENV) == "1":
        return
    state = tabpoint.speed_status()["flash_attention"]
    if state != "on":
        raise RuntimeError(
            f"TabPOINT: FlashAttention-4 is {state} in this environment, and the model's speed on long tables relies on it. "
            f"Install requirements-tabpoint.txt, which lists flash-attn-4, or set {ALLOW_PLAIN_ATTENTION_ENV}=1 to run on "
            "PyTorch's own attention kernel (the same predictions up to half-precision rounding, slower on long tables).")


class TabPOINT(TabularModel):
    """TabPOINT at its package's fixed protocol, which has no hyperparameters: 8 views of the table are averaged, a table
    wider than 500 columns and above 2,000,000 cells is read in 8 random 500-column subsets, more than 10 classes go
    through an output coding inside the package, and nothing is selected on held-out training rows. The protocol is
    deterministic, so there is no seed to set. Categorical columns reach it as categories, which it ranks itself, and
    missing values as NaN. tabpoint is installed from its repository at a pinned commit and needs torch>=2.10, so it has
    its own lock, requirements-tabpoint.txt, and venv. The wrapper switches on the library's execution options, its
    compiled path (fused Triton kernels) and FlashAttention-4, which change predictions by half-precision rounding
    only. FlashAttention-4 (flash-attn-4, in the lock) is required on a GPU: a fit without it stops with an error that
    names the fix, and TABPOINT_ALLOW_PLAIN_ATTENTION=1 runs on PyTorch's own attention kernel, which is slower on long
    tables."""

    MODEL_NAME = "TabPOINT"
    SHORT_NAME = "tabpoint"
    ENV = "tabpoint"
    NEEDS_GPU = True
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    USE_TEXT_EMBEDDINGS = True
    USE_TARGET_ENCODER = True
    USE_CATEGORY_DTYPE = True

    @classmethod
    def warmup(cls, device):
        """The package's warm-up, as in TabArena: loads the weights and compiles the kernels on fixed synthetic tables."""
        import tabpoint
        if device.type == "cuda":
            tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
            tabpoint.warm_up(checkpoint(), str(device))

    def initialize_model(self):
        return None

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        import tabpoint
        from tabpoint import TabPOINTClassifier, TabPOINTRegressor
        tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
        require_flash_attention()
        model_cls = TabPOINTClassifier if self.is_cls else TabPOINTRegressor
        self.model_ = model_cls(checkpoint=checkpoint(), device=str(self.device))
        self.model_.fit(x_train, y_train)
