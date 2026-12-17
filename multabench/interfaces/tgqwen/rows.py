"""TG-Qwen-27B's row embeddings, read CASE's way though it was not trained for it: its prompt holds up to 128 sampled
training rows and their targets as labeled examples, then each row of the fold as the query, and the embedding is the
last layer's hidden state at the query's `Answer:`, from which the model predicts. The classification adapter embeds
the rows of a classification task, the regression adapter those of a regression one. As the context is the fold's
training rows, it is cached per fold."""
import copy
import importlib.util
import json
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any, List

import numpy as np
import torch
from pandas import DataFrame, Series

from multabench.embeddings.hub import CachedEmbeddings
from multabench.interfaces.tgqwen.constants import (TGQWEN_BASE, TGQWEN_BASE_REVISION, TGQWEN_CONTEXT_ROWS,
                                                    TGQWEN_CONTEXT_TOKENS, TGQWEN_MAX_CLASSES, TGQWEN_MODEL,
                                                    TGQWEN_RENDER, TGQWEN_REVISION, TGQWEN_SEED)
from multabench.utils.timing import embedding_step

# Rows whose split into the shared prefix and their own tokens is checked against tokenizing the whole prompt.
CHECKED_ROWS = 8


def tgqwen_row_keys(x: DataFrame) -> List[str]:
    """Each row's cells as text, missing ones as null, so a run looks its rows up without the prompt writer."""
    cells = x.astype(object).where(x.notna(), None)
    return [json.dumps([None if v is None else str(v) for v in row], ensure_ascii=False)
            for row in cells.itertuples(index=False, name=None)]


def tgqwen_rows(cache: CachedEmbeddings, x: DataFrame) -> np.ndarray:
    """(n_rows, hidden), float32: the cached embeddings of these rows."""
    return cache.lookup(tgqwen_row_keys(x), feature="rows").astype(np.float32)


@dataclass
class TgQwen:
    model: Any
    tokenizer: Any
    render: ModuleType
    context: Any
    # The prompt's text up to the last labeled row, as the model reads it, its tokens and their KV cache.
    prefix_text: str
    prefix_ids: List[int]
    prefix_cache: Any
    device: torch.device
    batch_size: int = 8


@embedding_step
def load_tgqwen(x_train: DataFrame, y_train: Series, is_cls: bool, device: torch.device) -> TgQwen:
    """The adapter of the task merged into the base model, at pinned revisions, and the KV cache of its context."""
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    task = "classification" if is_cls else "regression"
    render = _load_render(hf_hub_download(TGQWEN_MODEL, TGQWEN_RENDER, revision=TGQWEN_REVISION))
    tokenizer = AutoTokenizer.from_pretrained(TGQWEN_MODEL, subfolder=task, revision=TGQWEN_REVISION)
    base = AutoModelForCausalLM.from_pretrained(TGQWEN_BASE, revision=TGQWEN_BASE_REVISION, dtype=torch.bfloat16,
                                                device_map={"": device})
    model = PeftModel.from_pretrained(base, TGQWEN_MODEL, subfolder=task, revision=TGQWEN_REVISION)
    model = model.merge_and_unload().eval()
    context, prefix_text = _context(render, tokenizer, x_train, y_train, task)
    prefix_ids = _prefix_ids(render, tokenizer, prefix_text, task)
    print(f"TG-Qwen's context: {context.prefix.count('[Labeled example')} labeled rows, {len(prefix_ids)} tokens")
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([prefix_ids], device=device), use_cache=True, logits_to_keep=1)
    return TgQwen(model=model, tokenizer=tokenizer, render=render, context=context, prefix_text=prefix_text,
                  prefix_ids=prefix_ids, prefix_cache=out.past_key_values, device=device)


@embedding_step
def embed_tgqwen_rows(tg: TgQwen, x: DataFrame) -> np.ndarray:
    """(n_rows, hidden) float32: each row's query tokens after the shared prefix, in batches of rows of similar
    length, the batch halved when out of GPU memory, as the prefix's KV cache is copied once per batch row."""
    suffixes = [_suffix_tokens(tg, row, check=i < CHECKED_ROWS) for i, row in enumerate(_records(x))]
    order = np.argsort([len(s) for s in suffixes], kind="stable")
    embeddings = np.zeros((len(x), tg.model.config.get_text_config().hidden_size), dtype=np.float32)
    start = 0
    while start < len(order):
        batch = order[start:start + tg.batch_size]
        try:
            embeddings[batch] = _embed_batch(tg, [suffixes[i] for i in batch])
        except torch.OutOfMemoryError:
            if tg.batch_size == 1:
                raise
            tg.batch_size //= 2
            torch.cuda.empty_cache()
            print(f"Out of GPU memory: retrying with batch size {tg.batch_size}")
            continue
        start += len(batch)
    return embeddings


def _load_render(path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location("tg_standalone_render", path)
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look their module up while it runs.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _context(render: ModuleType, tokenizer: Any, x_train: DataFrame, y_train: Series, task: str):
    """Up to 128 training rows, sampled with the seed, then fewer until the prompt's prefix fits in 16,000 tokens."""
    labels = y_train.astype(str)
    classes = None
    pool = np.ones(len(y_train), dtype=bool)
    if task == "classification":
        classes = sorted(labels.value_counts().index[:TGQWEN_MAX_CLASSES])
        pool = labels.isin(classes).to_numpy()
    rows = np.random.RandomState(TGQWEN_SEED).permutation(np.flatnonzero(pool))[:TGQWEN_CONTEXT_ROWS]
    x_train = x_train.copy()
    x_train.columns = [str(c) for c in x_train.columns]
    target = str(y_train.name) if y_train.name is not None else "target"
    n = len(rows)
    while True:
        y = labels if task == "classification" else y_train.astype(float)
        context = render.make_context(x_train.iloc[rows[:n]], y.iloc[rows[:n]].tolist(), task=task,
                                      target_name=target, classes=classes, seed=TGQWEN_SEED)
        prefix_text = _prefix_text(render, tokenizer, context)
        tokens = len(_prefix_ids(render, tokenizer, prefix_text, task))
        if tokens <= TGQWEN_CONTEXT_TOKENS or n == 1:
            return context, prefix_text
        n = max(1, min(n - 1, n * TGQWEN_CONTEXT_TOKENS // tokens))


def _prefix_text(render: ModuleType, tokenizer: Any, context: Any) -> str:
    """The model's text up to the end of the last labeled row: the context's prefix, after the chat header if any."""
    text, _ = render.model_text(tokenizer, context.prefix, context.task)
    return text[:text.index(context.prefix) + len(context.prefix)]


def _prefix_ids(render: ModuleType, tokenizer: Any, prefix_text: str, task: str) -> List[int]:
    """As the prompt writer tokenizes: with special tokens for plain text, without for the chat template's."""
    return tokenizer(prefix_text, add_special_tokens=render.PROMPT_FORMATS[task] == "plain")["input_ids"]


def _records(x: DataFrame):
    x = x.copy()
    x.columns = [str(c) for c in x.columns]
    for values in x.astype(object).itertuples(index=False, name=None):
        yield dict(zip(x.columns, values))


def _suffix_tokens(tg: TgQwen, row: dict, check: bool) -> List[int]:
    text, special = tg.render.model_text(tg.tokenizer, tg.context.query_prompt(row), tg.context.task)
    if not text.startswith(tg.prefix_text):
        raise ValueError("The query's prompt doesn't start with the context's prefix")
    suffix = tg.tokenizer(text[len(tg.prefix_text):], add_special_tokens=False)["input_ids"]
    if check:
        whole = tg.tokenizer(text, add_special_tokens=special)["input_ids"]
        if whole != tg.prefix_ids + suffix:
            raise ValueError("Tokenizing the prefix and the query apart differs from tokenizing the whole prompt")
    return suffix


def _embed_batch(tg: TgQwen, suffixes: List[List[int]]) -> np.ndarray:
    """Right-padded queries after copies of the prefix's cache: being causal, a query's tokens never see its padding."""
    lengths = [len(s) for s in suffixes]
    pad = tg.tokenizer.pad_token_id if tg.tokenizer.pad_token_id is not None else 0
    ids = torch.tensor([s + [pad] * (max(lengths) - len(s)) for s in suffixes], device=tg.device)
    with torch.inference_mode():
        out = tg.model(input_ids=ids, past_key_values=_repeat_cache(tg.prefix_cache, len(suffixes)), use_cache=True,
                       output_hidden_states=True, logits_to_keep=1)
    last = torch.tensor(lengths, device=tg.device) - 1
    return out.hidden_states[-1][torch.arange(len(suffixes), device=tg.device), last].float().cpu().numpy()


def _repeat_cache(obj: Any, n: int) -> Any:
    """A copy of the prefix's cache for n rows: each tensor with the batch of one first repeated, the rest shared."""
    if torch.is_tensor(obj):
        return obj.repeat_interleave(n, dim=0) if obj.dim() >= 2 and obj.shape[0] == 1 else obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(_repeat_cache(o, n) for o in obj)
    if isinstance(obj, dict):
        return {k: _repeat_cache(v, n) for k, v in obj.items()}
    if hasattr(obj, "__dict__") and not isinstance(obj, (torch.nn.Module, type)):
        new = copy.copy(obj)
        for k, v in vars(obj).items():
            setattr(new, k, _repeat_cache(v, n))
        return new
    return obj
