"""MMView's caches, built here so that the shared embedding code stays as it is.

A layer cache holds a frozen encoder's last hidden states, once per dataset, (inputs, layers, hidden); an adapter cache
K = 4 LoRA copies of the encoder, tuned per fold on the training rows as TAR tunes one, with packed cached LoRA
(finetune/packed_lora.py), (inputs, K, hidden), and the copies in adapters.pt. Both are keyed as the frozen encoder's
own cache, under <output_dir>/embeddings-<cache>/, and uploaded to the Hub as the other caches, where runs read them.
"""
import argparse
import os
import shlex
import sys
import time
from dataclasses import asdict
from enum import StrEnum
from os.path import join
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from pandas import DataFrame, Series
from sklearn.preprocessing import LabelEncoder
from transformers import AutoImageProcessor, AutoTokenizer

from multabench.baselines.preprocessing.feature_types import transform_feature_types
from multabench.benchmark.load import load_multabench_dataset, split_dataset
from multabench.benchmark.splits import DEFAULT_SIZE, SPLITS, Size
from multabench.benchmark.sweep import write_jobs_file
from multabench.constants import SEED
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.datasets.objects import MultimodalDataset
from multabench.datasets.revisions import revision
from multabench.embeddings.compute import _embed_images_in_chunks, _features, _load_frozen
from multabench.embeddings.hub import (EMBEDDINGS_NPZ, META_JSON, embeddings_dir, embeddings_repo_id, embeds_dataset,
                                       encoder_inputs, encoder_spec, input_values, is_tuned, repo_name,
                                       write_embeddings)
from multabench.embeddings.jobs import EmbeddingJob
from multabench.encoders.constants import ImageEncoder, TextEncoder
from multabench.encoders.dino.constants import DINO_LORA, LORA_IMAGE_TARGET_MODULES
from multabench.encoders.dino.dino_finetune import _load_fresh_dino
from multabench.encoders.dino.image_loading import load_images
from multabench.encoders.e5.constants import E5_LORA, E5_PASSAGE_PREFIX, LORA_TEXT_TARGET_MODULES
from multabench.encoders.e5.e5_finetune import _load_fresh_e5, encode_texts_with_e5
from multabench.finetune import packed_lora as packed
from multabench.finetune.lora import TunableEncoder, finetuning_split
from multabench.utils.devices import get_device
from multabench.utils.hardware import EMBEDDING_HARDWARE, get_hardware_dict, hardware_mismatches
from multabench.utils.logging import get_current_commit_hash
from multabench.utils.timing import embedding_step, pop_embedding_seconds
from multabench.utils.warnings import suppress_channel_dimension_warning

N_VIEWS = 8
# If set, runs read the caches from this directory, in --output_dir's layout, instead of the Hub.
CACHE_DIR_ENV = "MULTABENCH_MMVIEW_CACHES"
# Views read from the adapter copies; the other N_VIEWS - K read the frozen layers.
K = 4
# Copy k is TAR's fine-tune with seed SEED + k, so copy 0 is TAR's own.
SEEDS = tuple(SEED + k for k in range(K))


class MMViewCache(StrEnum):
    E5_SMALL_LAYERS = "e5-small-layers"
    E5_LARGE_LAYERS = "e5-large-layers"
    DINO_SMALL_LAYERS = "dino-small-layers"
    DINO_LARGE_LAYERS = "dino-large-layers"
    E5_SMALL_MMVIEW = "e5-small-mmview"
    E5_LARGE_MMVIEW = "e5-large-mmview"
    DINO_SMALL_MMVIEW = "dino-small-mmview"
    DINO_LARGE_MMVIEW = "dino-large-mmview"


# The encoder each cache is built as: its model, its keys, its datasets, and whether it is tuned per fold.
ENCODERS = {MMViewCache.E5_SMALL_LAYERS: TextEncoder.E5_SMALL, MMViewCache.E5_LARGE_LAYERS: TextEncoder.E5_LARGE,
            MMViewCache.DINO_SMALL_LAYERS: ImageEncoder.DINO_SMALL,
            MMViewCache.DINO_LARGE_LAYERS: ImageEncoder.DINO_LARGE,
            MMViewCache.E5_SMALL_MMVIEW: TextEncoder.E5_SMALL_TAR,
            MMViewCache.E5_LARGE_MMVIEW: TextEncoder.E5_LARGE_TAR,
            MMViewCache.DINO_SMALL_MMVIEW: ImageEncoder.DINO_SMALL_TAR,
            MMViewCache.DINO_LARGE_MMVIEW: ImageEncoder.DINO_LARGE_TAR}
# The hidden states a layer cache holds, in view order (0 being the embeddings): the last 8 of E5, the last 2 of DINO,
# pooled as their frozen caches: E5's L2-normalized mean, DINO's CLS token after its final norm.
LAYERS = {MMViewCache.E5_SMALL_LAYERS: tuple(range(12, 4, -1)), MMViewCache.E5_LARGE_LAYERS: tuple(range(24, 16, -1)),
          MMViewCache.DINO_SMALL_LAYERS: (12, 11), MMViewCache.DINO_LARGE_LAYERS: (24, 23)}


def cache_path(cache: MMViewCache, dataset: MulTaBenchDatasetID, size: Optional[Size] = None,
               fold: Optional[int] = None) -> str:
    return join(repo_name(cache), embeddings_dir(dataset, size=size, fold=fold))


def download_mmview_cache(cache: MMViewCache, dataset: MulTaBenchDatasetID, size: Optional[Size] = None,
                          fold: Optional[int] = None, files: Tuple[str, ...] = (EMBEDDINGS_NPZ, META_JSON)) -> str:
    """The directory of one cache: under CACHE_DIR_ENV if set, else from the Hub at its pinned revision."""
    if (local := os.environ.get(CACHE_DIR_ENV)) is not None:
        return join(local, cache_path(cache, dataset, size=size, fold=fold))
    path_in_repo, repo_id = embeddings_dir(dataset, size=size, fold=fold), embeddings_repo_id(cache)
    root = snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision(repo_id),
                             allow_patterns=[f"{path_in_repo}/{f}" for f in files])
    return join(root, path_in_repo)


class Adapters:
    """The K fine-tuned copies, as compute_embeddings uses a tuned encoder: saved, then embedding each column."""

    def __init__(self, model: packed.PackedEncoder, cache: packed.PrefixCache, items: Dict[str, int]):
        self.model, self.cache, self.items = model, cache, items

    def save_pretrained(self, path: str):
        os.makedirs(path, exist_ok=True)
        torch.save({name: p.detach().cpu() for name, p, _ in self.model.trainable()}, join(path, "adapters.pt"))

    @embedding_step
    def embed(self, keys: List[str]) -> np.ndarray:
        items = np.array([self.items[key] for key in keys], dtype=np.int64)
        return packed.embed_packed(self.model, self.cache, items, l2_normalize=self.model.kind == packed.TEXT)


@embedding_step
def finetune_mmview(encoder: TextEncoder | ImageEncoder, x_train: DataFrame, y_train: Series, x: DataFrame,
                    features: List[str], dataset: MultimodalDataset,
                    device: torch.device) -> Tuple[Adapters, None, dict]:
    """The K copies tuned together on the training rows' examples, as finetune_e5 and finetune_dino build them, then
    embedding x's inputs (the fold's train and test rows). x's test rows only go through the frozen layers, in eval
    mode, in the one frozen pass done before training, so they need no second one; training and validation read the
    training rows only, and no test label reaches this function."""
    packed.enable_tf32()
    packed.limit_gpu_memory(device)
    model_name = encoder_spec(encoder).encoder_name
    keys = {col: encoder_inputs(encoder, col, list(dict.fromkeys(input_values(x, encoder, col)))) for col in features}
    if isinstance(encoder, TextEncoder):
        texts = transform_feature_types(x_train[features], numerical_features=set(), image_features=set())
        x_tr, x_val, y_tr, y_val = finetuning_split(x=texts, y=y_train, is_cls=dataset.is_cls)
        tokenizer, sequences = AutoTokenizer.from_pretrained(model_name), {}

        def items(texts: List[str]) -> np.ndarray:
            ids = tokenizer(texts, truncation=True, max_length=512)["input_ids"]
            return np.array([sequences.setdefault(tuple(seq), len(sequences)) for seq in ids], dtype=np.int64)

        def examples(rows: DataFrame, labels: Series) -> Tuple[np.ndarray, np.ndarray]:
            texts = [f"{col}: {str(rows.at[idx, col]).strip()}" for idx in rows.index for col in features]
            return (items([E5_PASSAGE_PREFIX + (t.strip() or " ") for t in texts]),
                    np.repeat(labels.loc[rows.index].to_numpy(), len(features)))

        (items_tr, lab_tr), (items_val, lab_val) = examples(x_tr, y_tr), examples(x_val, y_val)
        embed = {key: i for col in features for key, i in zip(keys[col], items(keys[col]))}
        seqs = list(sequences)
        lengths = np.array([len(seq) for seq in seqs], dtype=np.int64)

        def inputs(ids: np.ndarray) -> Dict[str, torch.Tensor]:
            tokens = torch.full((len(ids), int(lengths[ids].max())), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            for j, i in enumerate(ids):
                tokens[j, :lengths[i]], mask[j, :lengths[i]] = torch.as_tensor(seqs[i]), 1
            return {"input_ids": tokens.to(device), "attention_mask": mask.to(device)}

        tunable = TunableEncoder(lambda: _load_fresh_e5(device, model_name=model_name)[0],
                                 lambda l: [f"encoder.layer.{l}.{m}" for m in LORA_TEXT_TARGET_MODULES], None, None)
        kind, args = packed.TEXT, E5_LORA
    else:
        col, lengths = features[0], None
        x_tr, x_val, y_tr, y_val = finetuning_split(x=x_train[[col]], y=y_train, is_cls=dataset.is_cls)
        files, processor = keys[col], AutoImageProcessor.from_pretrained(model_name, use_fast=True)
        embed = {f: i for i, f in enumerate(files)}
        items_tr, items_val = (np.array([embed[f] for f in rows[col].astype(str)]) for rows in (x_tr, x_val))
        lab_tr, lab_val = y_tr.to_numpy(), y_val.to_numpy()

        def inputs(ids: np.ndarray) -> Dict[str, torch.Tensor]:
            with suppress_channel_dimension_warning():
                images = load_images([files[i] for i in ids], image_folder=dataset.image_folder)
                return {"pixel_values": processor(images=images, return_tensors="pt")["pixel_values"].to(device)}

        tunable = TunableEncoder(lambda: _load_fresh_dino(device, model_name=model_name),
                                 lambda l: [f"layer.{l}.{m}" for m in LORA_IMAGE_TARGET_MODULES], None, None)
        kind, args = packed.IMAGE, DINO_LORA
    labels = LabelEncoder().fit(lab_tr.ravel().astype(str))
    encode = lambda y: torch.tensor(labels.transform(y.ravel().astype(str)), dtype=torch.long)
    print(f"Packed LoRA: {K} copies of {model_name}, {len(items_tr)} train and {len(items_val)} validation "
          f"examples, {len(labels.classes_)} classes")
    model = packed.build_packed(tunable, kind, SEEDS, args, d_output=len(labels.classes_), device=device)
    cache = packed.PrefixCache(model, inputs, len(embed) if lengths is None else len(lengths), device, lengths)
    stats = packed.fit_packed(model, cache, items_tr, encode(lab_tr), items_val, encode(lab_val), args,
                              shuffle_seed=SEEDS[0])
    return Adapters(model, cache, embed), None, {**stats, "seeds": list(SEEDS)}


def compute_mmview_cache(dataset: MultimodalDataset, cache: MMViewCache, path: str, device: torch.device,
                         size: Optional[Size] = None, fold: Optional[int] = None):
    """As compute_embeddings: a layer cache embeds every row with the frozen encoder; an adapter cache tunes its copies
    on the fold's training rows, then embeds the fold's train and test rows."""
    encoder = ENCODERS[cache]
    meta: Dict[str, Any] = {"dataset": dataset.dataset_id.name, "encoder": str(cache),
                            "model": encoder_spec(encoder).encoder_name}
    if is_tuned(encoder):
        split = split_dataset(dataset, fold=fold, size=size)
        x = pd.concat([split.x_train, split.x_test])
        features = _features(split.x_train, dataset, encoder)
        meta.update(size=str(Size(size)), fold=fold, n_train=len(split.x_train), n_test=len(split.x_test))
    else:
        x = dataset.x
        features = _features(x, dataset, encoder)
    if not features:
        raise ValueError(f"{dataset.dataset_id.name} has no columns for {cache}")
    hardware = {**get_hardware_dict(device), "expected_hardware": asdict(EMBEDDING_HARDWARE),
                "official_hardware_mismatches": hardware_mismatches(device, EMBEDDING_HARDWARE)}
    print(f"Embedding {len(features)} of {x.shape[1]} columns, {len(x)} rows, with {cache} on {hardware}")
    pop_embedding_seconds()
    if is_tuned(encoder):
        model, processor, stats = finetune_mmview(encoder, split.x_train, split.y_train, x, features, dataset, device)
        model.save_pretrained(path)
        meta.update(lora=(E5_LORA if isinstance(encoder, TextEncoder) else DINO_LORA).to_dict(), **stats)
    else:
        model, processor = _load_frozen(encoder, device)
    load_seconds = pop_embedding_seconds()
    inputs, embeddings, seconds = [], [], {}
    for col in features:
        values = list(dict.fromkeys(input_values(x, encoder, col)))
        keys = encoder_inputs(encoder, col, values)
        if is_tuned(encoder):
            embedded = model.embed(keys)
        elif isinstance(encoder, TextEncoder):
            embedded = encode_texts_with_e5(texts=values, col_name=str(col), model=model, tokenizer=processor,
                                            device=device, batch_size=128, layers=LAYERS[cache])
        else:
            embedded = _embed_images_in_chunks(Series(values), image_folder=dataset.image_folder, model=model,
                                               processor=processor, layers=LAYERS[cache])
            with torch.no_grad():  # after DINO's final norm, as its frozen cache
                embedded = model.norm(torch.from_numpy(embedded).to(device)).cpu().numpy()
        seconds[col] = pop_embedding_seconds()
        inputs += keys
        embeddings.append(embedded)
        print(f"Embedded {col}: {len(values)} distinct values of {len(x)} rows in {seconds[col]:.0f}s")
    total_seconds = load_seconds + sum(seconds.values())
    meta.update(n_rows=len(x), n_inputs=len(inputs), n_columns=x.shape[1], features=features,
                **{"finetune_seconds" if is_tuned(encoder) else "load_seconds": load_seconds},
                encode_seconds=seconds, total_seconds=total_seconds, git=get_current_commit_hash(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), **hardware)
    write_embeddings(path, inputs=inputs, embeddings=np.concatenate(embeddings), meta=meta)
    print(f"Embedded {dataset.dataset_id.name} with {cache} in {total_seconds:.0f}s")


class MMViewJob(EmbeddingJob):
    """One cache of one dataset, or of one fold for an adapter cache."""

    @property
    def path(self) -> str:
        return cache_path(self.encoder, self.dataset, size=self.size, fold=self.fold)

    def command(self, python: str, output_dir: str) -> str:
        split = [] if self.fold is None else ["--size", self.size, "--fold", str(self.fold)]
        return shlex.join([python, "-m", "multabench.interfaces.mmview_caches", "--cache", self.encoder,
                           "--dataset_name", self.dataset.name, *split, "--output_dir", output_dir])


def list_mmview_jobs(caches=tuple(MMViewCache), datasets=tuple(MulTaBenchDatasetID), size: Size = DEFAULT_SIZE,
                     folds=range(SPLITS)) -> List[MMViewJob]:
    return [job for cache in caches for dataset in datasets if embeds_dataset(ENCODERS[cache], dataset)
            for job in ([MMViewJob(cache, dataset, Size(size), fold) for fold in folds]
                        if is_tuned(ENCODERS[cache]) else [MMViewJob(cache, dataset)])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build one MMView cache, list the missing ones, or upload them.")
    parser.add_argument('--cache', type=MMViewCache, choices=list(MMViewCache))
    parser.add_argument('--dataset_name', type=str, choices=[d.name for d in MulTaBenchDatasetID])
    parser.add_argument('--fold', type=int, default=None, choices=range(SPLITS), help="for an adapter cache")
    parser.add_argument('--size', type=Size, default=DEFAULT_SIZE, choices=list(Size))
    parser.add_argument('--output_dir', type=str, default='mmview_caches')
    parser.add_argument('--jobs_file', type=str, default=None, help="write every missing cache's command here")
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--upload', action='store_true', default=False,
                        help="upload --output_dir to one Hugging Face dataset repo per cache, instead of computing")
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    if args.upload:
        from multabench.embeddings.embed_sweep import upload
        upload(output_dir, list(MMViewCache))
        sys.exit(0)
    if args.jobs_file:
        jobs = [j for j in list_mmview_jobs(size=args.size) if not os.path.exists(join(output_dir, j.path, META_JSON))]
        write_jobs_file(jobs, path=args.jobs_file, python=sys.executable, output_dir=output_dir)
        print(f"Wrote {len(jobs)} jobs to {args.jobs_file}")
        sys.exit(0)
    if args.cache is None or args.dataset_name is None:
        parser.error("--cache and --dataset_name are required without --jobs_file")
    dataset = MulTaBenchDatasetID[args.dataset_name]
    tuned = is_tuned(ENCODERS[args.cache])
    if tuned != (args.fold is not None):
        parser.error(f"--fold is {'required' if tuned else 'only'} for an adapter cache")
    job = MMViewJob(args.cache, dataset, *((args.size, args.fold) if tuned else ()))
    path = join(output_dir, job.path)
    if os.path.exists(join(path, META_JSON)):
        print(f"Skipping: {path} exists")
        sys.exit(0)
    compute_mmview_cache(load_multabench_dataset(dataset), cache=args.cache, path=path,
                         device=get_device(device=args.device), size=job.size, fold=job.fold)
    print(f"Wrote {path}")
