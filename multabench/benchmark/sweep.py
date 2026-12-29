"""Lists the benchmark.py runs of a sweep and runs them, locally or as a Slurm array."""
import argparse
import json
import os
import shlex
import subprocess
from typing import Dict, Iterable, List, Optional, Set, Tuple

from multabench.benchmark.load import download_dataset
from multabench.benchmark.maintained import ON_REQUEST_ENCODERS
from multabench.benchmark.runs import Run
from multabench.benchmark.splits import Size
from multabench.datasets.all_datasets import Modality, MulTaBenchDatasetID, dataset_modality
from multabench.encoders.constants import (DEFAULT_IMAGE_ENCODER, DEFAULT_TEXT_ENCODER, LEGACY_LAST_LAYER,
                                           ImageEncoder, TextEncoder)
from multabench.embeddings.hub import CACHED_ENCODERS, download_embeddings, is_tuned
from multabench.result_keys import ResultKey, RunStatus

SLURM_ARRAY_LIMIT = 1000
DEFAULT_TEXT_ENCODERS = [TextEncoder.TFIDF, TextEncoder.E5_SMALL]
DEFAULT_IMAGE_ENCODERS = [ImageEncoder.DINO_SMALL]
# Image datasets with text columns vary only the image encoder; their text is embedded with frozen E5 of its size.
IMAGE_TEXT_TEXT_ENCODERS = {ImageEncoder.DINO_SMALL: TextEncoder.E5_SMALL,
                            ImageEncoder.DINO_SMALL_TAR: TextEncoder.E5_SMALL,
                            ImageEncoder.DINO_LARGE: TextEncoder.E5_LARGE,
                            ImageEncoder.DINO_LARGE_TAR: TextEncoder.E5_LARGE,
                            ImageEncoder.DINO_SMALL_LIGHTTAR_LEGACY: TextEncoder.E5_SMALL,
                            ImageEncoder.DINO_LARGE_LIGHTTAR_LEGACY: TextEncoder.E5_LARGE,
                            ImageEncoder.DINO_SMALL_LIGHTTAR: TextEncoder.E5_SMALL,
                            ImageEncoder.DINO_SMALL_LIGHTTAR_020: TextEncoder.E5_SMALL,
                            ImageEncoder.DINO_LARGE_LIGHTTAR: TextEncoder.E5_LARGE,
                            ImageEncoder.DINO_SMALL_LIGHTTAR_023: TextEncoder.E5_SMALL,
                            ImageEncoder.DINO_LARGE_LIGHTTAR_023: TextEncoder.E5_LARGE}


def select_datasets(names: Optional[List[str]], modalities: Optional[List[Modality]]) -> List[MulTaBenchDatasetID]:
    datasets = [MulTaBenchDatasetID[d] for d in names] if names else list(MulTaBenchDatasetID)
    return [d for d in datasets if not modalities or dataset_modality(d) in modalities]


def encoder_pairs(modality: Modality, text_encoders: List[TextEncoder], image_encoders: List[ImageEncoder],
                  embeds_text: bool = True) -> List[Tuple[Optional[TextEncoder], Optional[ImageEncoder]]]:
    """A model that reads raw text gets no text encoder, so it runs once per dataset rather than once per encoder."""
    if modality == Modality.TEXT:
        return [(text_encoder, None) for text_encoder in text_encoders] if embeds_text else [(None, None)]
    if modality == Modality.IMAGE:
        return [(None, image_encoder) for image_encoder in image_encoders]
    return [(IMAGE_TEXT_TEXT_ENCODERS[image_encoder] if embeds_text else None, image_encoder)
            for image_encoder in image_encoders]


def list_runs(models: Iterable[str], datasets: Iterable[MulTaBenchDatasetID], text_encoders: List[TextEncoder],
              image_encoders: List[ImageEncoder], folds: Iterable[int], size: Size,
              raw_text_models: Set[str] = frozenset()) -> List[Run]:
    runs = []
    for model in models:
        for dataset in datasets:
            pairs = encoder_pairs(dataset_modality(dataset), text_encoders, image_encoders,
                                  embeds_text=model not in raw_text_models)
            for text_encoder, image_encoder in pairs:
                for fold in folds:
                    runs.append(Run(model, dataset.name, text_encoder, image_encoder, size, fold))
    return runs


def csv_arg(choices=None, cast=str):
    def parse(value: str):
        items = [v for v in value.split(",") if v]
        unknown = [v for v in items if choices is not None and v not in choices]
        if unknown:
            raise argparse.ArgumentTypeError(f"unknown {unknown}; choose from {sorted(map(str, choices))}")
        return [cast(v) for v in items]
    return parse


def unmaintained_runs(runs: List[Run], maintained: Set[str], interfaces: Set[str]) -> List[Run]:
    """Runs off Frozen-S (another encoder or an interface) of a model outside the maintained ones, by short name."""
    return [run for run in runs if run.model not in maintained
            and (run.model in interfaces or run.text_encoder not in (None, DEFAULT_TEXT_ENCODER)
                 or run.image_encoder not in (None, DEFAULT_IMAGE_ENCODER))]


def on_request_encoders(runs: List[Run]) -> Set[str]:
    """The encoders of the runs that official sweeps leave out."""
    return {encoder for run in runs for encoder in (run.text_encoder, run.image_encoder)} & ON_REQUEST_ENCODERS


def pending_runs(runs: List[Run], output_dir: str, rerun_failed: bool = False) -> List[Run]:
    """Runs without a result JSON, and with rerun_failed also those whose result is an error."""
    return [run for run in runs if not keeps_result(os.path.join(output_dir, f"{run.name}.json"), rerun_failed)]


def keeps_result(path: str, rerun_failed: bool) -> bool:
    if not os.path.exists(path):
        return False
    if not rerun_failed:
        return True
    with open(path) as f:
        return json.load(f).get(ResultKey.STATUS) == RunStatus.OK


def prefetch(runs: List[Run]):
    """Downloads the runs' datasets and cached embeddings once, before they start: runs that download the same files
    at once into a Hugging Face cache on NFS fail with stale file handles."""
    for dataset in sorted({run.dataset for run in runs}):
        download_dataset(MulTaBenchDatasetID[dataset])
    caches = {(encoder, run.dataset, *((run.size, run.fold) if is_tuned(encoder) else (None, None)))
              for run in runs for encoder in (run.text_encoder, LEGACY_LAST_LAYER.get(run.text_encoder),
                                              run.image_encoder) if encoder in CACHED_ENCODERS}
    for encoder, dataset, size, fold in sorted(caches, key=str):
        download_embeddings(encoder, MulTaBenchDatasetID[dataset], size=size, fold=fold)


def venv_python(repo_dir: str, env: str) -> str:
    return os.path.join(repo_dir, f".venv-{env}", "bin", "python")


def write_jobs_file(runs: List[Run], path: str, python: str, output_dir: str, official: bool = False,
                    model_pythons: Optional[Dict[str, str]] = None, overwrite: bool = False):
    """One command per line, with python, or a model's own venv's python from model_pythons. Embedding jobs, which
    write the same jobs file, take neither --official nor --overwrite."""
    model_pythons = model_pythons or {}
    flags = {flag: True for flag, on in {"official": official, "overwrite": overwrite}.items() if on}
    with open(path, "w") as f:
        for run in runs:
            run_python = model_pythons.get(getattr(run, "model", None), python)
            f.write(run.command(python=run_python, output_dir=output_dir, **flags) + "\n")


def run_local(jobs_file: str, repo_dir: str) -> int:
    """Runs each line in its own process, one after another; a failed run doesn't stop the others."""
    with open(jobs_file) as f:
        commands = [line.strip() for line in f if line.strip()]
    failed = 0
    for i, command in enumerate(commands, start=1):
        print(f"[{i}/{len(commands)}] {command}", flush=True)
        failed += subprocess.run(shlex.split(command), cwd=repo_dir).returncode != 0
    print(f"Done: {len(commands) - failed} succeeded, {failed} failed")
    return failed


def write_slurm_script(path: str, jobs_file: str, repo_dir: str, log_dir: str):
    """Array task i runs line OFFSET + i + 1 of the jobs file."""
    script = f"""#!/bin/bash
#SBATCH --job-name=multabench
#SBATCH --output={log_dir}/%A_%a.out
set -euo pipefail
cd {shlex.quote(repo_dir)}
LINE=$(( ${{OFFSET:-0}} + SLURM_ARRAY_TASK_ID + 1 ))
COMMAND=$(sed -n "${{LINE}}p" {shlex.quote(jobs_file)})
echo "$COMMAND"
# Slurm may give the job a whole machine: --ntasks=1 runs one copy, --cpus-per-task keeps it to the CPUs asked for.
eval "srun --ntasks=1 ${{SLURM_CPUS_PER_TASK:+--cpus-per-task=$SLURM_CPUS_PER_TASK}} $COMMAND"
"""
    with open(path, "w") as f:
        f.write(script)


def sbatch_commands(n_jobs: int, script: str, sbatch_args: str, max_parallel: int | None) -> List[str]:
    """One array per SLURM_ARRAY_LIMIT jobs, since clusters cap the array size."""
    commands = []
    for offset in range(0, n_jobs, SLURM_ARRAY_LIMIT):
        last = min(SLURM_ARRAY_LIMIT, n_jobs - offset) - 1
        array = f"0-{last}" + (f"%{max_parallel}" if max_parallel else "")
        parts = ["sbatch", f"--array={array}", f"--export=ALL,OFFSET={offset}", sbatch_args, shlex.quote(script)]
        commands.append(" ".join(p for p in parts if p))
    return commands
