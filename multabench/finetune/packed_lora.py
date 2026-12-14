"""Packed cached LoRA: K LoRA fine-tunes of one encoder in one pass, MMView's TAR.

Copy k is finetune_with_lora's fine-tune with seed seeds[k]: the same initialization (the same seeded calls to the
backbone loader, get_peft_model and the head), LoRA config, linear head on the pooled last layer, cross-entropy, AdamW
(betas 0.9/0.999, eps 1e-8, no weight decay on the head bias), linear decay without warmup, gradient clipping at 1.0,
and early stopping on the eval loss with patience, restoring the best epoch, all per copy.

Packed: the copies' LoRA matrices are stacked, so each adapted linear applies all of them in one batched matmul.
Cached: the frozen layers below the first adapted one run once per input, in eval mode, and their outputs serve every
epoch and the final embeddings; a text cache too large for the GPU is not kept, and those layers rerun on each batch
instead, to the same outputs. So, unlike K separate fine-tunes, the copies share one batch order, the frozen layers draw
no dropout, the adapted layers reuse the frozen pass's position embeddings (no DINOv3 RoPE rescaling), and matmuls run
in TF32.
"""
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from torch import Tensor

from multabench.finetune.lora import TunableEncoder
from multabench.finetune.train_args import LoraArgs

TEXT, IMAGE = "text", "image"
# A fine-tune uses at most 80 GB of GPU memory; the frozen layers' outputs stay on the GPU up to CACHE_GPU_BYTES.
GPU_MEMORY_BYTES, CACHE_GPU_BYTES, MARGIN_BYTES = 80 * 10 ** 9, 40 * 2 ** 30, 6 * 2 ** 30
# GPU bytes per token through the adapted layers with autograd, per copy, for a 384-wide encoder, scaled by width;
# measured on DINOv3-S, estimated with a margin for E5. Without autograd, a quarter.
BYTES_PER_TOKEN_384 = {IMAGE: 96 * 1024, TEXT: 160 * 1024}


class _Captured(Exception):
    """The first adapted layer's (args, kwargs), raised to stop the frozen pass there."""


class PackedLoRALinear(nn.Module):
    """A frozen linear and K LoRA adapters, PEFT's math per copy, on copy-major input: (copies * rows, ..., d_in)."""

    def __init__(self, base: nn.Linear, n_copies: int, rank: int, scaling: float, dropout: float, copies: dict):
        super().__init__()
        self.base_layer, self.scaling, self.copies = base, scaling, copies
        self.lora_A = nn.Parameter(base.weight.new_zeros(n_copies, rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(n_copies, base.out_features, rank))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        y, idx = self.base_layer(x), self.copies["index"]
        xk = self.dropout(x).reshape(len(idx), -1, x.shape[-1])
        update = torch.bmm(torch.bmm(xk, self.lora_A.index_select(0, idx).transpose(1, 2)),
                           self.lora_B.index_select(0, idx).transpose(1, 2))
        return y + (update * self.scaling).reshape(y.shape)


class PackedEncoder(nn.Module):
    """A frozen encoder with K LoRA adapter sets and K linear heads on its pooled last layer: E5's masked mean over
    tokens (text), or DINO's CLS token after its final norm (image)."""

    def __init__(self, backbone: nn.Module, kind: str, adapted: Sequence[str], n_copies: int, rank: int,
                 scaling: float, dropout: float, d_output: int):
        super().__init__()
        self.backbone, self.kind, self.n_copies, self.adapted = backbone, kind, n_copies, list(adapted)
        self.d_model, self.copies, self._capture = backbone.config.hidden_size, {"index": None}, False
        backbone.requires_grad_(False)
        for name in self.adapted:
            parent, _, attr = name.rpartition(".")
            module = backbone.get_submodule(parent)
            setattr(module, attr, PackedLoRALinear(getattr(module, attr), n_copies, rank, scaling, dropout,
                                                   self.copies))
        self.first = min(int(name.split("layer.")[1].split(".")[0]) for name in self.adapted)
        weight = next(backbone.parameters())
        self.head_weight = nn.Parameter(weight.new_zeros(n_copies, d_output, self.d_model))
        self.head_bias = nn.Parameter(weight.new_zeros(n_copies, d_output))
        self.layers[self.first].register_forward_pre_hook(self._stop, with_kwargs=True)

    @property
    def layers(self) -> nn.ModuleList:
        if self.kind == TEXT:
            return self.backbone.encoder.layer
        # DINOv3ViTModel keeps its layers in .layer up to transformers 4, in .model.layer from 5.
        return self.backbone.layer if hasattr(self.backbone, "layer") else self.backbone.model.layer

    def trainable(self) -> List[Tuple[str, nn.Parameter, bool]]:
        """(name, parameter, weight decay?), as the Trainer decays them: LoRA and head weights, not the head bias."""
        lora = [(f"{name}.lora_{m}", getattr(self.backbone.get_submodule(name), f"lora_{m}"), True)
                for name in self.adapted for m in "AB"]
        return lora + [("head.weight", self.head_weight, True), ("head.bias", self.head_bias, False)]

    def _stop(self, module: nn.Module, args: tuple, kwargs: dict):
        if self._capture:
            raise _Captured(args, kwargs)

    @torch.no_grad()
    def prefix(self, inputs: Dict[str, Tensor]) -> Tuple[tuple, dict]:
        """The first adapted layer's arguments, from the frozen layers in eval mode."""
        training, self._capture = self.training, True
        self.eval()
        try:
            self.backbone(**inputs)
        except _Captured as captured:
            return captured.args
        finally:
            self._capture = False
            self.train(training)
        raise RuntimeError("The first adapted layer was not called")

    def features(self, captured: Tuple[tuple, dict, Optional[Tensor]], copies: Tensor) -> Tensor:
        """The adapted layers of these copies on the captured arguments, pooled: (copies, rows, d_model)."""
        args, kwargs, mask = captured
        rows, n = args[0].shape[0], len(copies)

        def repeat(t: Any) -> Any:
            if isinstance(t, Tensor) and t.dim() >= 1 and t.shape[0] == rows and n > 1:
                return t.repeat(n, *([1] * (t.dim() - 1)))
            return t

        h, rest, kw = repeat(args[0]), [repeat(a) for a in args[1:]], {k: repeat(v) for k, v in kwargs.items()}
        self.copies["index"] = copies
        try:
            for layer in self.layers[self.first:]:
                out = layer(h, *rest, **kw)
                h = out[0] if isinstance(out, tuple) else out
        finally:
            self.copies["index"] = None
        if self.kind == IMAGE:
            pooled = self.backbone.norm(h)[:, 0, :]
        else:
            m = repeat(mask).unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        return pooled.reshape(n, rows, -1)


def build_packed(encoder: TunableEncoder, kind: str, seeds: Sequence[int], args: LoraArgs, d_output: int,
                 device: torch.device) -> PackedEncoder:
    """The packed encoder whose copy k is initialized as finetune_with_lora's with seed seeds[k]."""
    packed = None
    for k, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        backbone = encoder.load_backbone()
        num_layers = backbone.config.num_hidden_layers
        n_layers = min(max(1, args.layers), num_layers)
        targets = [m for layer in range(num_layers - n_layers, num_layers) for m in encoder.layer_modules(layer)]
        peft_model = get_peft_model(backbone, LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank * 2,
                                                         target_modules=targets, lora_dropout=0.1, bias="none"))
        head = nn.Linear(backbone.config.hidden_size, d_output).to(device)
        lora = {n: m for n, m in peft_model.base_model.model.named_modules() if isinstance(m, LoraLayer)}
        if packed is None:
            first = lora[min(lora)]
            packed = PackedEncoder(encoder.load_backbone(), kind, sorted(lora), len(seeds), args.lora_rank,
                                   first.scaling["default"], first.lora_dropout["default"].p, d_output).to(device)
        with torch.no_grad():
            for name in packed.adapted:
                packed.backbone.get_submodule(name).lora_A[k].copy_(lora[name].lora_A["default"].weight)
                packed.backbone.get_submodule(name).lora_B[k].copy_(lora[name].lora_B["default"].weight)
            packed.head_weight[k].copy_(head.weight)
            packed.head_bias[k].copy_(head.bias)
        del peft_model, backbone, head
    torch.cuda.empty_cache()
    return packed


class PrefixCache:
    """The frozen layers' outputs for inputs 0..n-1, float32 on the device: images (n, tokens, d); texts (sum of
    lengths, d) without padding, input i from offsets[i]. inputs(ids) gives the backbone's inputs for some of them,
    texts padded to the longest. A text cache over CACHE_GPU_BYTES on a GPU is not kept: the frozen layers rerun on each
    batch instead."""

    def __init__(self, model: PackedEncoder, inputs: Callable[[np.ndarray], Dict[str, Tensor]], n: int,
                 device: torch.device, lengths: Optional[np.ndarray] = None, rows_per_batch: int = 256,
                 tokens_per_batch: int = 256 * 512):
        self.model, self.inputs, self.device, self.lengths, self.store = model, inputs, device, lengths, None
        model.eval()
        order = np.arange(n)
        if lengths is not None:
            if device.type == "cuda" and int(lengths.sum()) * model.d_model * 4 > CACHE_GPU_BYTES:
                print(f"The frozen layers' outputs, {int(lengths.sum())} tokens, would take over {CACHE_GPU_BYTES} "
                      f"bytes; they rerun on each batch")
                return
            order = np.argsort(-lengths, kind="stable")
            offsets = np.zeros(n, dtype=np.int64)
            offsets[order] = np.concatenate([[0], np.cumsum(lengths[order])[:-1]])
            self.store = torch.empty((int(lengths.sum()), model.d_model), device=device)
            self._lengths, self._offsets = torch.from_numpy(lengths).to(device), torch.from_numpy(offsets).to(device)
        i = 0
        while i < n:
            rows = rows_per_batch if lengths is None else max(1, tokens_per_batch // int(lengths[order[i]]))
            batch, i = order[i:i + rows], i + rows
            batch_inputs = inputs(batch)
            args, kwargs = model.prefix(batch_inputs)
            if lengths is None:
                if self.store is None:
                    # DINOv3's layers get (hidden, position_embeddings=(cos, sin)), the same for every batch in eval.
                    assert len(args) == 1 and kwargs.get("attention_mask") is None, kwargs.keys()
                    self.store, self.template = torch.empty((n, *args[0].shape[1:]), device=device), ((), kwargs)
                self.store[batch[0]:batch[0] + len(batch)].copy_(args[0].float())
            else:
                assert not any(isinstance(v, Tensor) for v in (*args[2:], *kwargs.values())), "per-batch arguments"
                self.template = (tuple(args[2:]), kwargs)
                h = args[0][batch_inputs["attention_mask"].bool()]
                self.store[int(offsets[batch[0]]):int(offsets[batch[0]]) + h.shape[0]].copy_(h.float())

    def tokens(self, ids: np.ndarray) -> int:
        return self.store.shape[1] if self.lengths is None else int(self.lengths[ids].max())

    def captured(self, ids: np.ndarray) -> Tuple[tuple, dict, Optional[Tensor]]:
        """The first adapted layer's (args, kwargs) for these inputs, and the texts' attention mask."""
        if self.store is None:
            inputs = self.inputs(ids)
            return (*self.model.prefix(inputs), inputs["attention_mask"])
        idx = torch.as_tensor(np.asarray(ids, dtype=np.int64)).to(self.device)
        if self.lengths is None:
            return (self.store.index_select(0, idx), *self.template[0]), dict(self.template[1]), None
        steps = torch.arange(self.tokens(ids), device=self.device)
        valid = steps[None, :] < self._lengths.index_select(0, idx)[:, None]
        pos = torch.where(valid, self._offsets.index_select(0, idx)[:, None] + steps[None, :], 0)
        h = self.store.index_select(0, pos.reshape(-1)).reshape(len(idx), len(steps), -1)
        mask = valid.long()
        h = h * mask[..., None].to(h.dtype)
        args = (h, _bert_layer_mask(self.model.backbone, mask, h), *self.template[0])
        return args, dict(self.template[1]), mask


def _bert_layer_mask(backbone: nn.Module, mask: Tensor, h: Tensor) -> Optional[Tensor]:
    """The attention mask BertModel.forward gives its layers for a 2-D mask."""
    if not hasattr(backbone, "get_extended_attention_mask"):  # transformers 5
        from transformers.masking_utils import create_bidirectional_mask
        return create_bidirectional_mask(config=backbone.config, inputs_embeds=h, attention_mask=mask)
    from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask_for_sdpa
    if getattr(backbone, "attn_implementation", None) == "sdpa" and \
            getattr(backbone, "position_embedding_type", "absolute") == "absolute":
        return _prepare_4d_attention_mask_for_sdpa(mask, h.dtype, tgt_len=mask.shape[1])
    return backbone.get_extended_attention_mask(mask, mask.shape)


def limit_gpu_memory(device: torch.device):
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        total = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_MEMORY_BYTES / total), index)


def token_budget(model: PackedEncoder, device: torch.device, factor: int = 1) -> Optional[int]:
    """Copies x rows x tokens per forward that fit in the free GPU memory, within GPU_MEMORY_BYTES; with autograd,
    else factor 4."""
    if device.type != "cuda":
        return None
    free = min(torch.cuda.mem_get_info(device)[0], GPU_MEMORY_BYTES - torch.cuda.memory_reserved(device))
    return factor * max(512 * 32, int((free - MARGIN_BYTES) // (BYTES_PER_TOKEN_384[model.kind] * model.d_model / 384)))


def copy_chunks(copies: Sequence[int], rows: int, tokens: int, budget: Optional[int]) -> List[List[int]]:
    copies = list(copies)
    size = len(copies) if not budget else max(1, min(len(copies), budget // max(1, rows * tokens)))
    return [copies[i:i + size] for i in range(0, len(copies), size)]


def _losses(model: PackedEncoder, cache: PrefixCache, ids: np.ndarray, y: Tensor, copies: List[int],
            budget: Optional[int]):
    """Per chunk of copies: (chunk, each row's cross-entropy for these copies)."""
    captured = cache.captured(ids)
    for chunk in copy_chunks(copies, len(ids), cache.tokens(ids), budget):
        idx = torch.tensor(chunk, device=cache.device)
        w, b = model.head_weight.index_select(0, idx), model.head_bias.index_select(0, idx)
        out = torch.baddbmm(b.unsqueeze(1), model.features(captured, idx), w.transpose(1, 2))
        yield chunk, F.cross_entropy(out.reshape(-1, out.shape[-1]), y.repeat(len(chunk)), reduction="none").reshape(
            len(chunk), -1)


@torch.no_grad()
def _clip_per_copy(params: Sequence[nn.Parameter], max_norm: float = 1.0):
    """clip_grad_norm_ for each copy alone."""
    grads = [p.grad for p in params if p.grad is not None]
    sq = torch.zeros(grads[0].shape[0], device=grads[0].device, dtype=torch.float32)
    for g in grads:
        sq += g.float().pow(2).reshape(g.shape[0], -1).sum(1)
    coef = (max_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coef.to(g.dtype).reshape(-1, *([1] * (g.dim() - 1))))


def fit_packed(model: PackedEncoder, cache: PrefixCache, train_items: np.ndarray, train_labels: Tensor,
               val_items: np.ndarray, val_labels: Tensor, args: LoraArgs, shuffle_seed: int,
               log: Callable[[str], None] = print) -> Dict[str, Any]:
    """The Trainer's loop of finetune_with_lora for all copies at once. A copy that stops early leaves the forward and
    keeps its best weights; the loop ends when every copy stopped, or after args.epochs."""
    named, n = model.trainable(), model.n_copies
    params = [p for _, p, _ in named]
    optimizer = torch.optim.AdamW([{"params": [p for _, p, d in named if d], "weight_decay": args.weight_decay},
                                   {"params": [p for _, p, d in named if not d], "weight_decay": 0.0}],
                                  lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = math.ceil(len(train_items) / args.batch_size)
    total = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, (total - s) / max(1, total)))
    best = [p.detach().clone() for p in params]
    best_loss, best_epoch, waited, epochs = [None] * n, [0] * n, [0] * n, [0] * n
    active, budget = list(range(n)), token_budget(model, cache.device)
    generator = torch.Generator().manual_seed(shuffle_seed)
    torch.manual_seed(shuffle_seed)
    started = time.time()

    @torch.no_grad()
    def restore(copies: List[int]):
        for p, b in zip(params, best):
            if copies:
                p[copies] = b[copies]

    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_items), generator=generator).numpy()
        for start in range(0, len(order), args.batch_size):
            pos = order[start:start + args.batch_size]
            y = train_labels[torch.from_numpy(pos)].to(cache.device)
            for _, ce in _losses(model, cache, train_items[pos], y, active, budget):
                ce.mean(1).sum().backward()
            _clip_per_copy(params)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            restore([k for k in range(n) if k not in active])
        model.eval()
        val_loss, sums = np.full(n, np.nan), np.zeros(n)
        with torch.no_grad():
            for start in range(0, len(val_items), args.batch_size):
                y = val_labels[start:start + args.batch_size].to(cache.device)
                for chunk, ce in _losses(model, cache, val_items[start:start + args.batch_size], y, active,
                                         budget and budget * 4):
                    for j, k in enumerate(chunk):
                        sums[k] += float(ce[j].sum())
        for k in list(active):
            # The Trainer's eval_loss; EarlyStoppingCallback: a strictly lower one resets the patience.
            val_loss[k] = sums[k] / max(1, len(val_items))
            loss, epochs[k] = float(val_loss[k]) if np.isfinite(val_loss[k]) else float("inf"), epoch + 1
            if best_loss[k] is None or loss < best_loss[k]:
                waited[k], best_loss[k], best_epoch[k] = 0, loss, epoch + 1
                with torch.no_grad():
                    for p, b in zip(params, best):
                        b[k] = p[k]
            else:
                waited[k] += 1
            if waited[k] >= args.patience:
                active.remove(k)
        restore([k for k in range(n) if k not in active])
        log(f"Epoch {epoch + 1}: {len(active)} of {n} copies training, {time.time() - started:.0f}s, eval loss "
            f"{np.round(val_loss, 4).tolist()}")
        if not active:
            break
    restore(list(range(n)))
    model.eval()
    return {"best_val_loss": best_loss, "best_epoch": best_epoch, "epochs": epochs, "steps_per_epoch": steps_per_epoch,
            "fit_seconds": time.time() - started}


@torch.no_grad()
def embed_packed(model: PackedEncoder, cache: PrefixCache, items: np.ndarray, l2_normalize: bool,
                 batch_size: int = 256) -> np.ndarray:
    """Every copy's pooled last layer for these inputs: (inputs, copies, d_model), float32."""
    model.eval()
    budget = token_budget(model, cache.device, factor=4)
    out = np.empty((len(items), model.n_copies, model.d_model), np.float32)
    order = np.arange(len(items)) if cache.lengths is None else np.argsort(-cache.lengths[items], kind="stable")
    for start in range(0, len(order), batch_size):
        pos = order[start:start + batch_size]
        captured = cache.captured(items[pos])
        for chunk in copy_chunks(range(model.n_copies), len(pos), cache.tokens(items[pos]), budget):
            feats = model.features(captured, torch.tensor(chunk, device=cache.device))
            if l2_normalize:
                feats = F.normalize(feats, p=2, dim=-1)
            out[np.ix_(pos, chunk)] = feats.float().cpu().numpy().transpose(1, 0, 2)
    return out


def enable_tf32():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
