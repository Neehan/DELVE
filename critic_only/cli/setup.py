"""Append missing trajectories and critic inputs to a shared local dataset.

Run the same command again as outputs arrive. Existing trajectories and token chunks are checked and retained. Changed sources or processing settings require an explicit rebuild of the model output; preserve splits.parquet to keep problem assignments.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from datasets.utils import disable_progress_bars
from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer

from discovery_execution.audit.constants import GRADING_RULE
from critic_only.constants import DEFAULT_HORIZON, DEFAULT_MAX_LENGTH, CRITIC_PROMPT_PATH, REFERENCE_PROMPT_PATH, CRITIC_TARGET, INPUT_PREFIX_BLOCKS, CRITIC_TRAJECTORY_ARMS
from critic_only.data.models import PreparationConfig
from critic_only.data.critic_input_processor import CriticInputProcessor
from critic_only.data.tokenizer import PrefixTokenizer
from critic_only.data.storage import CriticInputStorage
from critic_only.data.prepared_input_publisher import PreparedInputPublisher
from discovery_execution.processing.checkpoint_reconstructor import CheckpointReconstructor
from discovery_execution.processing.storage import read_manifest, write_json_atomic, write_parquet_atomic, file_digest
from discovery_execution.harness.constants import DATASETS_DIRECTORY, SUPPORTED_MODELS, MAX_BLOCKS
from discovery_execution.processing.constants import (PROCESSED_DIRECTORY, TRAIN_PROBLEMS, CHECKPOINT_INTERVAL_TOKENS,
    CHECKPOINT_RECONSTRUCTION, MANIFEST_FILENAME)
from discovery_execution.processing.trajectory_processor import TrajectoryProcessor
from discovery_execution.processing.problem_splits import ProblemSplits


def download_outputs(repository: str, revision: str, solver: str, directory: Path) -> tuple[Path, str]:
    """Download all seeds of the eligible root arms at one immutable HF revision into directory.

    repository/revision select the dataset snapshot; solver selects the model. Returns the temporary snapshot path and repository@commit provenance.
    """
    resolved = HfApi().dataset_info(repository, revision=revision).sha
    if resolved is None:
        raise ValueError("HF output revision could not be resolved")
    patterns = [f"*/*/{solver}/{arm}/seed_*.parquet" for arm in CRITIC_TRAJECTORY_ARMS]
    root = Path(snapshot_download(repository, repo_type="dataset", revision=resolved, allow_patterns=patterns, local_dir=directory))
    return root, f"{repository}@{resolved}"


def parse_arguments() -> argparse.Namespace:
    """Return validated source, destination and processing settings; reject invalid options before downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--outputs-directory", type=Path)
    source.add_argument("--outputs-repo")
    parser.add_argument("--revision", help="required HF outputs revision; omit for local files")
    parser.add_argument("--datasets-directory", type=Path, default=DATASETS_DIRECTORY)
    parser.add_argument("--destination", type=Path, default=PROCESSED_DIRECTORY)
    parser.add_argument("--solver-model", choices=SUPPORTED_MODELS, required=True)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="final training checkpoint in analysis blocks; later source checkpoints remain saved")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    args = parser.parse_args()
    if not 2 <= args.horizon <= MAX_BLOCKS or args.max_length <= 0:
        parser.error("invalid horizon or maximum input length")
    if args.outputs_repo and not args.revision:
        parser.error("--outputs-repo requires --revision")
    if args.outputs_directory is not None:
        if args.revision is not None:
            parser.error("--revision applies only to --outputs-repo")
        if not args.outputs_directory.is_dir():
            parser.error("outputs directory does not exist")
    if not args.datasets_directory.is_dir():
        parser.error("datasets directory does not exist")
    return args


def tokenization_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Return pinned tokenizer, prompt and checkpoint settings; reject changes to an existing input dataset.

    args supplies the solver and requested processing budgets. Seed availability is data, not an encoding setting, so it does not affect compatibility.
    """
    model = SUPPORTED_MODELS[args.solver_model]
    manifest_path = args.destination / args.solver_model / MANIFEST_FILENAME
    manifest = read_manifest(manifest_path.parent) if manifest_path.exists() else {}
    saved = manifest["tokenization"]["settings"] if "tokenization" in manifest else None
    revision = saved["revision"] if saved is not None else HfApi().model_info(model).sha
    if revision is None:
        raise ValueError("model revision could not be resolved")
    config = AutoConfig.from_pretrained(model, revision=revision).get_text_config()
    if args.max_length > config.max_position_embeddings:
        raise ValueError("maximum input length exceeds the model context limit")
    settings = {"model": model, "revision": revision, "hidden_size": config.hidden_size,
                "checkpoint_interval_tokens": CHECKPOINT_INTERVAL_TOKENS,
                "checkpoint_reconstruction": CHECKPOINT_RECONSTRUCTION,
                "horizon": args.horizon, "max_length": args.max_length,
                "target": CRITIC_TARGET, "grading_rule": GRADING_RULE,
                "prefix_blocks": INPUT_PREFIX_BLOCKS,
                "critic_prompt": CRITIC_PROMPT_PATH.read_text().strip(),
                "reference_prompt": REFERENCE_PROMPT_PATH.read_text().strip()}
    if saved is not None and any(saved[key] != value for key, value in settings.items()):
        raise ValueError("processing settings changed; rebuild the model output and preserve splits.parquet")
    return settings


def prepare_critic_inputs(directory: Path, settings: dict[str, Any]) -> None:
    """Reconstruct and tokenize only trajectories absent from directory's completed input chunks.

    settings pins encoding and grading. New files are staged before publication; a failed preparation leaves existing inputs intact and can be retried with the same command.
    """
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"], padding_side="right")
    checkpoints = CheckpointReconstructor(tokenizer, settings["checkpoint_interval_tokens"])
    processor = CriticInputProcessor(PreparationConfig(source_directory=directory, horizon=settings["horizon"]), checkpoints)
    if not processor.pending:
        if not processor.manifest["tokenization"]["complete"]:
            raise ValueError("no eligible critic inputs")
        print("All eligible trajectories already have critic inputs", flush=True)
        return
    formatter = PrefixTokenizer(tokenizer)
    with TemporaryDirectory(dir=directory) as temporary:
        examples = Dataset.from_generator(processor.iter_inputs, cache_dir=temporary)
        print(f"Preparing {len(examples)} new individual 1× trajectories", flush=True)
        encoded = None
        try:
            encoded = examples.map(formatter.encode, fn_kwargs={"settings": settings},
                                   remove_columns=examples.column_names, load_from_cache_file=False)
            staging = Path(temporary) / "prepared"
            staging.mkdir()
            save_analysis_checkpoints(directory, staging, processor.checkpoint_rows, settings)
            CriticInputStorage(staging).save_inputs(encoded, tokenizer, settings)
            PreparedInputPublisher(directory).publish(staging)
        finally:
            # Close Arrow maps before temporary cleanup, including when processing fails.
            del encoded, examples


def save_analysis_checkpoints(directory: Path, staging: Path, rows: list[dict[str, Any]], settings: dict[str, Any]) -> None:
    """Stage existing plus new checkpoint rows and their manifest, leaving source and old inputs untouched.

    directory owns the existing collection; staging holds new files; rows contains newly reconstructed trajectories. settings identifies the checkpoint rule. Returns None.
    """
    manifest = read_manifest(directory)
    table = pa.Table.from_pylist(rows)
    if "analysis_checkpoints" in manifest:
        section = manifest["analysis_checkpoints"]
        previous = directory / section["path"]
        if file_digest(previous) != section["sha256"]:
            raise ValueError("saved analysis checkpoints changed")
        table = pa.concat_tables([pq.read_table(previous), table])
    identities = table["trajectory_id"].to_pylist()
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate analysis checkpoint trajectories")
    path = staging / "checkpoints.parquet"
    write_parquet_atomic(path, table)
    digest = file_digest(path)
    named = path.with_name(f"checkpoints-{digest}.parquet")
    path.rename(named)
    manifest["analysis_checkpoints"] = {"path": named.name, "sha256": digest,
        "interval_tokens": settings["checkpoint_interval_tokens"], "reconstruction": settings["checkpoint_reconstruction"],
        "tokenizer_model": settings["model"], "tokenizer_revision": settings["revision"]}
    write_json_atomic(staging / MANIFEST_FILENAME, manifest)


def main() -> None:
    """Append missing raw trajectories and token inputs using the saved problem split; never upload anything."""
    load_dotenv()
    disable_progress_bars()
    args = parse_arguments()
    settings = tokenization_settings(args)
    directory = args.destination / args.solver_model
    splits = ProblemSplits(args.datasets_directory, args.destination, TRAIN_PROBLEMS)
    args.destination.mkdir(parents=True, exist_ok=True)
    # Downloads are temporary; the caller's source files and completed outputs remain untouched.
    with TemporaryDirectory(dir=args.destination) as temporary:
        source, revision = args.outputs_directory, None
        if args.outputs_repo:
            source, revision = download_outputs(args.outputs_repo, args.revision, args.solver_model, Path(temporary))
        TrajectoryProcessor(source, directory, args.solver_model, splits).compile_trajectories(revision, None, CRITIC_TRAJECTORY_ARMS)
    manifest = read_manifest(directory)
    if "tokenization" not in manifest:
        manifest["tokenization"] = {"settings": settings, "complete": False, "shards": {}}
        write_json_atomic(directory / MANIFEST_FILENAME, manifest)
    prepare_critic_inputs(directory, settings)
    print(f"Saved trajectories and critic inputs: {directory}", flush=True)


if __name__ == "__main__":
    main()
