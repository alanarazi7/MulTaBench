"""Kronecker-9B (OuterProduct): Qwen3.5-9B fine-tuned with LoRA as a decision model on each fold's training rows.

It runs on MulTaBench's text classification datasets (core and extended). Each row is written as `column: value` lines and the model
is asked to pick one of the classes, listed as options; its prediction is the softmax over the options' key tokens at
the last prompt position, trained with cross-entropy. Seeds are trained one after another on the training rows less the held-out 10%, each kept at its own
evaluation step with the lowest held-out error (1 - AUC on binary tasks, loss otherwise), and their log-probabilities
averaged. Each prompt shows the row's 8 nearest training rows with their answers first (TF-IDF retrieval).

`kron9b` trains from scratch; `kron9b-adapters` downloads the adapters that training kept, from the Hugging Face repo
ADAPTERS at ADAPTERS_REVISION, and predicts with them: the same predictions, without the training time.
"""
import json
import logging
import math
import os
import time
from dataclasses import dataclass, replace
from os.path import join
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from sklearn.metrics import roc_auc_score

from multabench.baselines.abstract_model import TabularModel
from multabench.baselines.preprocessing.target import fit_preprocess_y
from multabench.baselines.preprocessing.validation import split_to_val
from multabench.datasets.all_datasets import Modality
from multabench.datasets.info import Tier, dataset_info

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
# Each (dataset, fold)'s kept adapters, as `kron9b` trained them: <dataset>/fold<k>/seed<s>.safetensors and seeds.json.
ADAPTERS = "outerproduct/kronecker-9b-multabench"
ADAPTERS_REVISION = "6bb5d7feb23e06434bbdc3923a83ade9682cc0fe"
SYSTEM = "Choose exactly one of the listed options. Reply with only its key."
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# transformers' warning that a layer runs its reference PyTorch code, not a fast kernel; on a GPU it is an error.
FALLBACK = "falling back to its reference PyTorch implementation"
PROGRESS_EVERY = 20


@dataclass(frozen=True)
class Recipe:
    """Qwen3.5-9B with 8 seeds, learning rate 8e-5, LoRA rank 64 and 8 retrieved examples per prompt, each seed stopping
    early on validation NLL; the rest is what reading these tables takes."""
    seeds: Sequence[int] = (42, 43, 44, 45, 46, 47, 48, 49)
    learning_rate: float = 8e-5
    batch_size: int = 32
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.1
    weight_decay: float = 0.01
    # Linear warmup over 5% of 3 epochs, then constant.
    warmup_epochs: float = 0.15
    # The validation NLL every max(eval_updates, 1/evals_per_epoch epoch) updates; for the log, a fixed sample of
    # training rows' NLL at every train_every-th evaluation and at the stop.
    eval_updates: int = 10
    evals_per_epoch: int = 8
    train_sample: int = 512
    train_every: int = 2
    # Early stopping: an EMA of the validation NLL, weighing the newest by ema_alpha; a seed stops once it
    # is above its lowest earlier value by more than stop_rise, from min_evals evaluations and max(min_updates,
    # min_epochs) on, and at max_updates or max_minutes regardless.
    ema_alpha: float = 0.3
    stop_rise: float = 0.1
    min_evals: int = 4
    min_updates: int = 300
    min_epochs: float = 2.0
    max_updates: int = 4000
    max_minutes: float = 900.0
    # The validation metric the stop and the checkpoint read: the benchmark's, 1 - AUC on binary tasks ("auc"), NLL
    # otherwise; "nll" reads NLL everywhere.
    binary_metric: str = "nll"
    # The language model, at a pinned revision; activations recomputed in the backward pass, for one too large to keep
    # them on one GPU.
    model: str = MODEL
    revision: str = REVISION
    gradient_checkpointing: bool = False
    # Retrieval: before a row's evidence, its `neighbors` nearest fit rows (never the row itself) as examples with their
    # answer keys, most similar last, each cell cut to example_cell_chars, together at most example_tokens tokens (the
    # least similar dropped first). Nearest by the mean over columns of each column's cosine (Retrieval). 0: off.
    neighbors: int = 8
    example_cell_chars: int = 256
    example_tokens: int = 2048
    # Characters of one cell, and of a row's cells together; past the second, the longest string cells are cut first.
    cell_chars: int = 1000
    row_chars: int = 6000
    train_tokens: int = 2048
    eval_tokens: int = 32768
    # Inference only: each seed's adapter for the run's (dataset, fold) from this Hugging Face repo at
    # adapters_revision, in place of training. None: train.
    adapters: Optional[str] = None
    adapters_revision: Optional[str] = None


def cell_text(value) -> Optional[str]:
    """A cell as the prompt shows it, or None when it's missing."""
    if value is None or (not isinstance(value, (str, list, tuple, np.ndarray)) and pd.isna(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else number_text(float(value))
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d") if value == value.normalize() else value.strftime("%Y-%m-%d %H:%M")
    text = " ".join(str(value).split())
    return text or None


def number_text(value: float) -> str:
    """Integers as such, other numbers to 4 significant digits, never in scientific notation."""
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if abs(value) >= 1000:
        return str(round(value))
    return np.format_float_positional(value, precision=4, unique=False, fractional=False, trim="-")


def cut(text: str, chars: int) -> str:
    return text if len(text) <= chars else text[:max(chars - 1, 0)].rstrip() + "…"


def number(value) -> float:
    return float(pd.Timestamp(value).value) if isinstance(value, (pd.Timestamp, np.datetime64)) else float(value)


def row_evidence(row: dict, recipe: Recipe) -> str:
    """The row's `column: value` lines; when they pass row_chars, its longest string cells are cut to one length."""
    cells = [(str(name), text, isinstance(value, str))
             for name, value in row.items() if (text := cell_text(value)) is not None]
    cells = [(name, cut(text, recipe.cell_chars) if is_str else text, is_str) for name, text, is_str in cells]
    fixed = sum(len(name) + 3 + (0 if is_str else len(text)) for name, text, is_str in cells)
    lengths = sorted(len(text) for _, text, is_str in cells if is_str)
    room = max(recipe.row_chars - fixed, 0)
    if sum(lengths) > room:
        # The longest string cells are cut to one length, the largest at which the row fits.
        for i, length in enumerate(lengths):
            cap = room // (len(lengths) - i)
            if length > cap:
                break
            room -= length
        cells = [(name, cut(text, max(cap, 1)) if is_str else text, is_str) for name, text, is_str in cells]
    return "\n".join(f"{name}: {text}" for name, text, _ in cells)


class Retrieval:
    """Recipe.neighbors: the fit rows as examples, each its evidence (cells cut short) and its answer key. Rows are
    compared column by column, every column counting the same: a text or categorical cell by TF-IDF (word 1-2-grams,
    sublinear tf) of its text, a numeric or datetime cell by its fit-row decile as a token ("d7"), a missing cell as
    zero; each column's vectors are unit length and scaled by 1/sqrt(columns), so the stacked vectors' dot product is
    the mean of the per-column cosines. Every vectorizer and decile is fitted on the fit rows."""

    def __init__(self, x: DataFrame, examples: List[str], answers: List[str], tokenizer, recipe: Recipe):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.columns, self.deciles, self.vectorizers = list(x.columns), {}, {}
        for column in self.columns:
            values = x[column]
            if not pd.api.types.is_bool_dtype(values) and (pd.api.types.is_numeric_dtype(values)
                                                           or pd.api.types.is_datetime64_any_dtype(values)):
                present = [number(v) for v in values.dropna()]
                self.deciles[column] = np.quantile(present, np.arange(1, 10) / 10) if present else None
            # Single-character words count too (a category "A", a decile token is two).
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
            try:
                vectorizer.fit([text for text in self.cells(column, values) if text])
            except ValueError:  # no word in any fit cell: the column counts zero for every row
                continue
            self.vectorizers[column] = vectorizer
        self.pool = self.vectors(x)
        self.items = [dict(evidence=e, answer=a) for e, a in zip(examples, answers)]
        texts = [json.dumps(item, ensure_ascii=False) for item in self.items]
        self.tokens = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
        self.k, self.budget = recipe.neighbors, recipe.example_tokens

    def cells(self, column, values) -> List[str]:
        if column not in self.deciles:
            return [cell_text(v) or "" for v in values]
        edges = self.deciles[column]
        return ["" if edges is None or cell_text(v) is None
                else f"d{np.searchsorted(edges, number(v), 'right')}" for v in values]

    def vectors(self, x: DataFrame):
        from scipy.sparse import csr_matrix, hstack
        blocks = [vectorizer.transform(self.cells(column, x[column])) for column, vectorizer in self.vectorizers.items()]
        stacked = hstack(blocks).tocsr() if blocks else csr_matrix((len(x), 1))
        return stacked / math.sqrt(len(self.columns))

    def examples(self, x: DataFrame, own: bool) -> List[List[dict]]:
        """Each row's examples, most similar last; ties go to the earlier fit row. `own`: the rows are the pool's, in
        its order, and none retrieves itself."""
        query = self.vectors(x)
        out = []
        for start in range(0, query.shape[0], 1024):
            similarity = (query[start:start + 1024] @ self.pool.T).toarray()
            if own:
                rows = np.arange(similarity.shape[0])
                similarity[rows, start + rows] = -np.inf
            for row in similarity:
                nearest = list(np.argsort(-row, kind="stable")[:self.k])
                while nearest and sum(self.tokens[i] for i in nearest) > self.budget:
                    nearest.pop()
                out.append([self.items[i] for i in reversed(nearest)])
        return out


def option_keys(tokenizer, count: int) -> List[str]:
    """`count` option keys that are each one token: A-Z, then two capital letters."""
    keys, seen = [], set()
    for key in [*ALPHABET, *(a + b for a in ALPHABET for b in ALPHABET)]:
        ids = tokenizer.encode(key, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in seen:
            keys.append(key)
            seen.add(ids[0])
            if len(keys) == count:
                return keys
    raise ValueError(f"Only {len(keys)} single-token option keys, {count} needed")


class NoFallback(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if FALLBACK in record.getMessage():
            raise RuntimeError(f"Kronecker-9B runs only on its fast kernels: {record.getMessage()}")
        return True


def fla_causal_conv1d(hidden_states, weight, bias=None, activation=None, **kwargs):
    """transformers' `causal_conv1d_fn`, (batch, channels, time) in and out, on flash-linear-attention's Triton
    kernel: causal-conv1d, its fast path, has no wheel for this torch."""
    from fla.modules.causal_conv1d import causal_conv1d
    out, _ = causal_conv1d(hidden_states.transpose(1, 2), weight=weight, bias=bias, activation=activation,
                           cu_seqlens=kwargs.get("cu_seqlens"))
    return out.transpose(1, 2)


def use_fast_kernels():
    """Qwen3.5's short convolutions on fla's Triton kernel, and any fallback to reference PyTorch code an error."""
    from transformers.models.qwen3_5 import modeling_qwen3_5
    modeling_qwen3_5.causal_conv1d_fn = fla_causal_conv1d
    hub_kernels = logging.getLogger("transformers.integrations.hub_kernels")
    hub_kernels.setLevel(logging.WARNING)  # so a quieter transformers verbosity can't skip the filter
    if not any(isinstance(f, NoFallback) for f in hub_kernels.filters):
        hub_kernels.addFilter(NoFallback())


@dataclass
class Prompt:
    ids: List[int]


class DecisionModel:
    """Qwen3.5-9B with one LoRA per seed, scoring each prompt over its option keys."""

    def __init__(self, recipe: Recipe, device, verbose: bool = True):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.recipe = recipe
        self.device = device
        self.verbose = verbose
        if torch.device(device).type == "cuda":
            use_fast_kernels()
        self.processor = AutoProcessor.from_pretrained(recipe.model, revision=recipe.revision)
        self.tokenizer = self.processor.tokenizer
        # use_kernels=False: the gated delta nets run on the locked flash-linear-attention, not on kernels fetched
        # unpinned from the Hub.
        base = AutoModelForImageTextToText.from_pretrained(recipe.model, revision=recipe.revision,
                                                           dtype=torch.bfloat16, attn_implementation="sdpa",
                                                           use_kernels=False)
        if recipe.gradient_checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        linear = sorted({name.rsplit(".", 1)[-1] for name, module in base.model.language_model.named_modules()
                         if isinstance(module, torch.nn.Linear)})
        target = rf".*language_model\.layers\.\d+\..*\.({'|'.join(linear)})"
        config = LoraConfig(r=recipe.lora_rank, lora_alpha=recipe.lora_alpha, lora_dropout=recipe.lora_dropout,
                            target_modules=target)
        self.model = get_peft_model(base, config).to(device)
        self.inner = self.model.base_model.model.model
        self.pad_token = self.tokenizer.pad_token_id
        self.states: List[dict] = []
        self.key_ids = None
        if torch.device(device).type == "cuda":
            self.log(f"🔧 kernels compiled in {self.warm_up():.0f}s (one short prompt, forward and backward)")

    def warm_up(self) -> float:
        """Seconds for one short prompt's forward and backward, which compiles the Triton kernels and raises if a
        layer falls back to reference PyTorch code."""
        import torch
        start = time.time()
        ids = torch.tensor([self.tokenizer("warm up")["input_ids"]], device=self.device)
        self.model.train()
        self.inner(input_ids=ids).last_hidden_state.float().sum().backward()
        self.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return time.time() - start

    def log(self, message: str):
        if self.verbose:
            print(message, flush=True)

    def set_keys(self, keys: Sequence[str]):
        import torch
        ids = [self.tokenizer.encode(key, add_special_tokens=False)[0] for key in keys]
        self.key_ids = torch.tensor(ids, device=self.device)

    def prompt(self, request: str) -> Prompt:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return Prompt(ids=ids)

    def scores(self, prompts: List[Prompt]):
        """Each prompt's logits over the option keys, (len(prompts), keys), in float32."""
        import torch
        length = max(len(p.ids) for p in prompts)
        ids = torch.full((len(prompts), length), self.pad_token, dtype=torch.long)
        mask = torch.zeros((len(prompts), length), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, :len(p.ids)] = torch.tensor(p.ids)
            mask[i, :len(p.ids)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        out = self.inner(input_ids=ids, attention_mask=mask, use_cache=False)
        last = out.last_hidden_state[torch.arange(len(prompts), device=self.device), mask.sum(1) - 1]
        weight = self.model.get_output_embeddings().weight[self.key_ids]
        return last.float() @ weight.float().T

    def batches(self, order: Sequence[int], prompts: List[Prompt], tokens: int):
        """`order` cut into batches of at most `tokens` padded tokens, longest prompts first, each of a power of two
        rows: fla compiles its cumulative-sum kernel for every batch size it meets, so the sizes are kept to a few."""
        order = sorted(order, key=lambda i: -len(prompts[i].ids))
        while order:
            fit = min(len(order), max(1, tokens // len(prompts[order[0]].ids)))
            size = 1 << (fit.bit_length() - 1)
            yield order[:size]
            order = order[size:]

    def log_probs(self, prompts: List[Prompt]) -> np.ndarray:
        import torch
        out = np.zeros((len(prompts), len(self.key_ids)), dtype=np.float64)
        self.model.eval()
        with torch.no_grad():
            for batch in self.batches(range(len(prompts)), prompts, self.recipe.eval_tokens):
                out[batch] = torch.log_softmax(self.scores([prompts[i] for i in batch]), -1).cpu().numpy()
        return out

    def reset(self, seed: int):
        import torch
        from peft.tuners.lora import LoraLayer
        torch.manual_seed(seed)
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.reset_lora_parameters("default", init_lora_weights=True)

    def trainable(self):
        return [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]

    def nll(self, prompts: List[Prompt], targets: np.ndarray) -> float:
        return float(-self.log_probs(prompts)[np.arange(len(prompts)), targets].mean())

    def checkpoint(self, step: int, error: float, nll: float, auc_error: float) -> dict:
        return dict(step=step, error=error, nll=nll, auc_error=auc_error,
                    state={name: p.detach().to("cpu", copy=True) for name, p in self.trainable()})

    def warmup(self, n: int) -> int:
        """The warmup updates of a run on n training rows."""
        return max(1, math.ceil(self.recipe.warmup_epochs * math.ceil(n / self.recipe.batch_size)))

    def optimizer(self, warmup: int):
        """The trainable parameters, their AdamW, and its linear warmup to a constant learning rate."""
        import torch
        params = [p for _, p in self.trainable()]
        optimizer = torch.optim.AdamW(params, lr=self.recipe.learning_rate, betas=(0.9, 0.999), eps=1e-8,
                                      weight_decay=self.recipe.weight_decay)
        return params, optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))

    def update(self, rows: Sequence[int], prompts: List[Prompt], targets: np.ndarray, params, optimizer,
               schedule) -> int:
        """One update on `rows`, the mean loss over them; returns the tokens read."""
        import torch
        self.model.train()
        seen = 0
        for batch in self.batches(rows, prompts, self.recipe.train_tokens):
            logits = self.scores([prompts[i] for i in batch])
            target = torch.as_tensor(targets[batch], device=self.device)
            loss = torch.nn.functional.cross_entropy(logits, target, reduction="sum") / len(rows)
            loss.backward()
            seen += sum(len(prompts[i].ids) for i in batch)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        return seen

    def fit(self, train: List[Prompt], targets: np.ndarray, val: List[Prompt], val_targets: np.ndarray):
        """Trains one LoRA per seed until early stopping on the validation metric and keeps each at its
        lowest validation error. Targets are option indices."""
        recipe = self.recipe
        n = len(train)
        per_epoch = math.ceil(n / recipe.batch_size)
        warmup = self.warmup(n)
        every = max(recipe.eval_updates, math.ceil(per_epoch / recipe.evals_per_epoch))
        least = max(recipe.min_updates, math.ceil(recipe.min_epochs * per_epoch))
        binary = len(self.key_ids) == 2
        auc = recipe.binary_metric == "auc" and binary
        metric = "1-auc" if auc else "nll"
        rng = np.random.default_rng(0)
        sample = rng.permutation(n)[:recipe.train_sample]
        sample_prompts, sample_targets = [train[i] for i in sample], targets[sample]
        self.history = []
        for seed in recipe.seeds:
            start = time.time()
            self.reset(seed)
            params, optimizer, schedule = self.optimizer(warmup)
            step, seen, epoch, evals, eval_seconds, stop = 0, 0, 0, 0, 0.0, None
            ema, best_ema, lowest = math.inf, math.inf, None
            while not stop:
                order = np.random.default_rng((seed, epoch)).permutation(n)
                for start_row in range(0, n, recipe.batch_size):
                    seen += self.update(order[start_row:start_row + recipe.batch_size], train, targets, params,
                                        optimizer, schedule)
                    step += 1
                    if step % PROGRESS_EVERY == 0 or step == 1:
                        self.progress(seed, step, seen, time.time() - start, eval_seconds)
                    if step % every and step < recipe.max_updates:
                        continue
                    eval_start = time.time()
                    log_probs = self.log_probs(val)
                    val_nll = float(-log_probs[np.arange(len(val)), val_targets].mean())
                    auc_error = 1 - roc_auc_score(val_targets, log_probs[:, 1]) if binary else math.nan
                    error = auc_error if auc else val_nll
                    evals += 1
                    ema = error if evals == 1 else recipe.ema_alpha * error + (1 - recipe.ema_alpha) * ema
                    if lowest is None or error < lowest["error"]:
                        lowest = self.checkpoint(step, error, val_nll, auc_error)
                    stop = (step >= least and evals >= recipe.min_evals and ema > (1 + recipe.stop_rise) * best_ema
                            and f"val {metric} ema {ema:.4f} > {1 + recipe.stop_rise:g} x its lowest {best_ema:.4f}"
                            or step >= recipe.max_updates and f"{recipe.max_updates} updates"
                            or time.time() - start > 60 * recipe.max_minutes and f"{recipe.max_minutes:g} minutes")
                    best_ema = min(best_ema, ema)
                    train_nll = (self.nll(sample_prompts, sample_targets)
                                 if stop or evals % recipe.train_every == 0 else math.nan)
                    eval_seconds += time.time() - eval_start
                    self.history.append(dict(seed=seed, step=step, epoch=step / per_epoch, train_nll=train_nll,
                                             val_nll=val_nll, val_auc_error=auc_error, val_error=error, val_ema=ema,
                                             seconds=time.time() - start,
                                             eval_seconds=eval_seconds, tokens=seen))
                    self.log(f"seed {seed} step {step} (epoch {step / per_epoch:.2f}): val nll {val_nll:.4f}"
                             + (f", val 1-auc {auc_error:.4f}" if binary else "") + f", ema {ema:.4f}"
                             + ("" if math.isnan(train_nll) else f", train-sample nll {train_nll:.4f}")
                             + f" ({len(val)} rows in {time.time() - eval_start:.1f}s)")
                    if stop:
                        self.log(f"seed {seed} stopped because {stop}, at step {step} (epoch {step / per_epoch:.2f}, "
                                 f"{time.time() - start:.0f}s); kept step "
                                 f"{lowest['step']} (val {metric} {lowest['error']:.4f})")
                        break
                epoch += 1
            self.states.append(dict(seed=seed, val_nll=lowest["nll"], val_error=lowest["error"],
                                    val_auc_error=lowest["auc_error"], state=lowest["state"], step=lowest["step"],
                                    stop_step=step, lowest_step=lowest["step"], lowest_error=lowest["error"]))
        return self

    def load(self, repo: str, revision: Optional[str], folder: str) -> "DecisionModel":
        """Each seed's kept adapter, under `folder` of the Hugging Face repo (or a local copy) at `revision`, in place
        of fit."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        def fetch(name: str) -> str:
            # A local copy of the repo, e.g. offline, is read in place.
            if os.path.isdir(repo):
                return join(repo, folder, name)
            return hf_hub_download(repo, f"{folder}/{name}", revision=revision)

        with open(fetch("seeds.json")) as f:
            seeds = json.load(f)
        self.history = []
        self.states = [dict(seed=s["seed"], step=s["step"], val_nll=s["val_nll"], val_error=s["val_error"],
                            state=load_file(fetch(f"seed{s['seed']}.safetensors"))) for s in seeds]
        self.log(f"adapters of seeds {[s['seed'] for s in seeds]} at steps {[s['step'] for s in seeds]} from "
                 f"{repo}/{folder} at {revision or 'main'}")
        return self

    def progress(self, seed: int, step: int, tokens: int, seconds: float, eval_seconds: float):
        import torch
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        self.log(f"seed {seed} step {step}: {tokens / max(seconds - eval_seconds, 1e-9):.0f} train tok/s, "
                 f"peak {peak:.1f} GiB, {seconds:.0f}s ({eval_seconds:.0f}s validating)")

    def predict_log_probs(self, prompts: List[Prompt]) -> np.ndarray:
        """The seeds' mean log-probabilities, renormalized."""
        import torch
        total = np.zeros((len(prompts), len(self.key_ids)))
        params = dict(self.trainable())
        for entry in self.states:
            with torch.no_grad():
                for name, value in entry["state"].items():
                    params[name].copy_(value)
            total += self.log_probs(prompts)
        mean = total / len(self.states)
        return mean - np.logaddexp.reduce(mean, axis=1, keepdims=True)


class Kronecker9B(TabularModel):
    """The rows are read whole, so none of the shared preprocessing applies."""

    MODEL_NAME = "Kronecker-9B"
    SHORT_NAME = "kron9b"
    ENV = "kronecker"
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    USE_TEXT_EMBEDDINGS = False
    USE_TARGET_ENCODER = False
    RECIPE = Recipe()

    def initialize_model(self) -> None:
        info = None if self.dataset is None else dataset_info(self.dataset)
        if info and (info.modality != Modality.TEXT or not self.is_cls):
            raise NotImplementedError(f"Kronecker-9B runs on MulTaBench's text classification datasets only, "
                                      f"not on {info.id.name}")
        return None

    def evidence(self, x: DataFrame) -> List[str]:
        rows = x[[c for c in x.columns if c != self.image_column]].to_dict("records")
        return [row_evidence(row, self.RECIPE) for row in rows]

    def prompts(self, x: DataFrame, fit_rows: bool = False) -> List[Prompt]:
        options = dict(zip(self.keys, self.labels))
        evidence = self.evidence(x)
        shown = (self.retrieval.examples(x[[c for c in x.columns if c != self.image_column]], own=fit_rows)
                 if self.retrieval is not None else [None] * len(evidence))
        prompts = []
        for text, examples in zip(evidence, shown):
            request = json.dumps(dict(evidence=text, criterion=self.criterion, options=options) if examples is None
                                 else dict(examples=examples, evidence=text, criterion=self.criterion, options=options),
                                 ensure_ascii=False)
            prompts.append(self.model_.prompt(request))
        return prompts

    def fit(self, x: DataFrame, y: Series):
        start = time.time()
        self.d_output = y.nunique()
        self.target_transformer = fit_preprocess_y(y=y, is_cls=self.is_cls)
        x_train, x_val, y_train, y_val = split_to_val(x=x, y=y, is_cls=self.is_cls)
        self.model_ = DecisionModel(self.RECIPE, self.device, verbose=self.verbose)
        self.labels = [str(c) for c in self.target_transformer.classes_]
        targets = self.target_transformer.transform(y_train)
        val_targets = self.target_transformer.transform(y_val)
        self.keys = option_keys(self.model_.tokenizer, len(self.labels))
        self.model_.set_keys(self.keys)
        self.criterion = f"Predict {y.name}."
        self.retrieval = None
        if self.RECIPE.neighbors:
            start_retrieval = time.time()
            short = replace(self.RECIPE, cell_chars=self.RECIPE.example_cell_chars)
            pool = x_train[[c for c in x_train.columns if c != self.image_column]]
            rows = pool.to_dict("records")
            self.retrieval = Retrieval(pool, [row_evidence(r, short) for r in rows],
                                       [self.keys[t] for t in targets], self.model_.tokenizer, self.RECIPE)
            self.model_.log(f"🔎 retrieval pool: {len(rows)} fit rows, {self.RECIPE.neighbors} examples per prompt, "
                            f"example tokens median {int(np.median(self.retrieval.tokens))} "
                            f"({time.time() - start_retrieval:.0f}s)")
        if self.RECIPE.adapters:
            # The adapters were trained on --size 10k folds; prompt building keeps no state, so the test prompts are
            # those of a training run.
            context = self.image_embedder
            if str(context.size) != "10k":
                raise ValueError(f"{self.RECIPE.adapters} holds adapters for --size 10k, not {context.size}")
            self.model_.load(self.RECIPE.adapters, self.RECIPE.adapters_revision, f"{self.dataset.name}/fold{context.fold}")
            self.best_val_loss = float(np.mean([s["val_nll"] for s in self.model_.states]))
            return
        train = self.prompts(x_train, fit_rows=True)
        val = self.prompts(x_val)
        lengths = np.array([len(p.ids) for p in train])
        print(f"🔭 {len(train)} train and {len(val)} val prompts, {len(self.keys)} options; tokens median "
              f"{int(np.median(lengths))}, max {lengths.max()} ({time.time() - start:.0f}s)", flush=True)
        self.model_.fit(train, targets, val, val_targets)
        self.best_val_loss = float(np.mean([s["val_nll"] for s in self.model_.states]))

    def predict(self, x: DataFrame) -> np.ndarray:
        probs = np.exp(self.model_.predict_log_probs(self.prompts(x)))
        return probs[:, 1] if self.d_output == 2 else probs


class Kronecker9BAdapters(Kronecker9B):
    """Kronecker-9B with the adapters its training kept, downloaded rather than trained."""
    SHORT_NAME = "kron9b-adapters"
    RECIPE = replace(Recipe(), adapters=ADAPTERS, adapters_revision=ADAPTERS_REVISION)

    def initialize_model(self) -> None:
        super().initialize_model()
        info = None if self.dataset is None else dataset_info(self.dataset)
        if info and info.tier != Tier.CORE:
            raise NotImplementedError(f"Pretrained adapters at {ADAPTERS}@{ADAPTERS_REVISION[:8]} cover core text "
                                      f"classification datasets only; run --model kron9b for {info.id.name}")
        return None
