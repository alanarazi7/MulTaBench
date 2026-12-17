"""The models TG-Qwen wraps: the ones CASE wraps, as TGQwen<model>."""
from multabench.interfaces.case.models import CASE_MODELS
from multabench.interfaces.tgqwen.tgqwen_interface import TgQwenInterface

TGQWEN_MODELS = [type(m.__name__.replace("Case", "TgQwen", 1), (TgQwenInterface,), {"TABULAR_MODEL": m.TABULAR_MODEL,
                                                                                    "__module__": __name__})
                 for m in CASE_MODELS]
globals().update({m.__name__: m for m in TGQWEN_MODELS})
