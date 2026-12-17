"""Constants for TG-Qwen-27B (TabGym, Grunblat et al., 2026), without importing its dependencies."""

TGQWEN_MODEL = "TabGym/tg-qwen-27b"
TGQWEN_REVISION = "c1da4c971677cb936d8c921fc47b2c009cc2b61c"
# The base model its two LoRA adapters load on, at the revision its card names.
TGQWEN_BASE = "Qwen/Qwen3.5-27B"
TGQWEN_BASE_REVISION = "fc05daec18b0a78c049392ed2e771dde82bdf654"
# Its prompt writer, which needs only numpy and pandas.
TGQWEN_RENDER = "tg_standalone_render.py"
# As CASE's defaults: up to 128 sampled training rows as the context, within 16,000 tokens.
TGQWEN_CONTEXT_ROWS = 128
TGQWEN_CONTEXT_TOKENS = 16_000
TGQWEN_SEED = 42
# Its answer letters; a task with more classes keeps the most frequent ones in its context.
TGQWEN_MAX_CLASSES = 26
