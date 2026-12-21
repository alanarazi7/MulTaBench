"""TG-Qwen-27B (TabGym) as a CASE-like interface: the model's usual input plus 32 PCA components of TG-Qwen's row
embeddings, fitted on the training rows, with CASE's defaults, though TG-Qwen was trained to predict, not to embed."""
import numpy as np
from pandas import DataFrame

from multabench.embeddings.hub import CachedEmbeddings
from multabench.interfaces.case.case_interface import CaseInterface
from multabench.interfaces.constants import Interface
from multabench.interfaces.tgqwen.rows import tgqwen_rows


class TgQwenInterface(CaseInterface):
    INTERFACE = Interface.TGQWEN
    PREFIX = "TGQwen"

    @staticmethod
    def rows(cache: CachedEmbeddings, x: DataFrame) -> np.ndarray:
        return tgqwen_rows(cache, x)
