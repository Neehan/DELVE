"""Train checkpoint-curve critics for one pass with randomly initialized prediction heads.

Use only reference-containing inputs and their exact future-checkpoint targets. Evaluate on unaided validation trajectories, save resumable checkpoints, and keep the best validation model. The test split is not loaded.
"""

import argparse
import json
import math
from functools import partial
from pathlib import Path
from typing import Any

from datasets import DatasetDict
from datasets.utils import disable_progress_bars
from dotenv import load_dotenv
from transformers import TrainingArguments, set_seed

from transformers.utils.logging import disable_progress_bar

from critic_only.constants import (
    TRAINING_EPOCHS, DEFAULT_LEARNING_RATE,
    DEFAULT_LOGGING_STEPS, DEFAULT_HIDDEN_SIZE, DEFAULT_ORACLE_WEIGHT, DEFAULT_SEED, DEFAULT_RESIDUAL_PENALTY,
    DEFAULT_TRAINING_PROBLEM_FRACTION, DEFAULT_VARIANT, DEFAULT_WARMUP_RATIO, DEFAULT_WEIGHT_DECAY,
    TRAINING_DIRECTORY, VARIANTS, DEFAULT_ORACLE_SUPERVISION_FRACTION,
    TRAINING_MODES, DEFAULT_TRAINING_MODE, DEFAULT_LORA_RANK, DEFAULT_LORA_ALPHA,
    DEFAULT_TOKEN_BATCH_SIZE, DEFAULT_TOKEN_ACCUMULATION_STEPS, DEFAULT_TRAINABLE_LAYERS,
    DEFAULT_FINETUNING_LEARNING_RATE, DEFAULT_TRAINING_LOADER_WORKERS, DEFAULT_CPU_LOADER_WORKERS, DEFAULT_CHECKPOINT_STEPS,
    DEFAULT_CHECKPOINT_LIMIT, TRAJECTORY_SEEDS,
)
from critic_only.data.critic_input_processor import select_training_problems, selection_fraction
from critic_only.data.critic_batcher import CriticBatcher
from critic_only.data.seed_selection import select_seed_cohort, select_evaluation_seeds, validate_seeds
from critic_only.data.storage import CriticInputStorage
from critic_only.data.dataset_loader import load_critic_splits, input_signature
from critic_only.eval.metrics import compute_metrics
from critic_only.models.loader import create_critic
from critic_only.models.models import CriticConfig
from critic_only.trainer.loader import get_critic_trainer


def parse_arguments() -> argparse.Namespace:
    """Read and validate training options before loading data or model weights.

    Returns:
        argparse.Namespace: Validated cache paths, critic variant, training settings, and optional resume checkpoint.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=TRAINING_DIRECTORY)
    parser.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    parser.add_argument("--residual-penalty", type=float, help=f"de-residual-critic only: squared logit-correction weight; default {DEFAULT_RESIDUAL_PENALTY:g}, zero disables the penalty")
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--oracle-supervision-fraction", type=float, default=DEFAULT_ORACLE_SUPERVISION_FRACTION)
    parser.add_argument("--oracle-weight", type=float, default=DEFAULT_ORACLE_WEIGHT)
    parser.add_argument("--training-problem-fraction", type=float, default=DEFAULT_TRAINING_PROBLEM_FRACTION,
                        help="fraction of training problems to retain for ablations; validation/test stay unchanged")
    parser.add_argument("--learning-rate", type=float, help=f"one LR for all trainable parameters; defaults to {DEFAULT_LEARNING_RATE:g} for head, {DEFAULT_FINETUNING_LEARNING_RATE:g} for full/LoRA")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation-steps", type=int)
    parser.add_argument("--logging-steps", type=int, default=DEFAULT_LOGGING_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--unaided-seeds", type=int, nargs="+", default=list(TRAJECTORY_SEEDS),
                        help="training-only unaided sampling seeds; default 0–7; validation stays at unaided 0–7")
    parser.add_argument("--oracle-seeds", type=int, nargs="+", default=list(TRAJECTORY_SEEDS),
                        help="training-only oracle sampling seeds; default 0–7; unused by ppo-critic")
    parser.add_argument("--resume", type=Path, help="resume this run's weights, optimizer, scheduler and RNG state")
    parser.add_argument("--checkpoint-steps", type=int, default=DEFAULT_CHECKPOINT_STEPS, help="validate and save every N optimizer updates")
    parser.add_argument("--cpu", action="store_true", help="use CPU execution for small local checks")
    parser.add_argument("--training-mode", choices=TRAINING_MODES, default=DEFAULT_TRAINING_MODE)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--trainable-layers", type=int,
                        help="train the last N transformer layers, counting backward from the final layer; "
                             f"defaults to {DEFAULT_TRAINABLE_LAYERS}; counts at or above model depth select all blocks")
    args = parser.parse_args()
    args.unaided_seeds = validate_seeds(args.unaided_seeds)
    args.oracle_seeds = validate_seeds(args.oracle_seeds)
    configure_training_mode(args)
    configure_residual_penalty(args)
    if args.checkpoint_steps <= 0:
        parser.error("checkpoint-steps must be positive")
    if not math.isfinite(args.learning_rate) or min(args.batch_size, args.accumulation_steps, args.logging_steps, args.learning_rate) <= 0:
        parser.error("training sizes and learning rate must be positive and finite")
    if args.hidden_size <= 0 or not math.isfinite(args.oracle_weight) or args.oracle_weight < 0 or not 0 <= args.oracle_supervision_fraction <= 1:
        parser.error("invalid MLP size, oracle weight, or oracle-supervision-fraction")
    if not 0 < args.training_problem_fraction <= 1:
        parser.error("--training-problem-fraction must be in (0, 1]")
    return args


def configure_residual_penalty(args: argparse.Namespace) -> None:
    """Resolve and validate the residual variant's penalty before loading data or Qwen.

    Args:
        args: Parsed variant and optional residual_penalty; the coefficient is filled in for residual DE only.

    Returns:
        None. Rejects negative/nonfinite coefficients and use with other variants.
    """
    if args.variant != "de-residual-critic":
        if args.residual_penalty is not None:
            raise ValueError("residual-penalty requires --variant de-residual-critic")
        return
    if args.residual_penalty is None:
        args.residual_penalty = DEFAULT_RESIDUAL_PENALTY
    if not math.isfinite(args.residual_penalty) or args.residual_penalty < 0:
        raise ValueError("residual-penalty must be nonnegative and finite")



def configure_training_mode(args: argparse.Namespace) -> None:
    """Fill in token batch defaults and LoRA-only adapter settings.

    Args:
        args: Parsed CLI settings, updated in place before training validation.

    Returns:
        None. All modes use token batches with gradient accumulation.
    """
    lora = args.training_mode == "lora"
    if not lora and any(value is not None for value in (args.lora_rank, args.lora_alpha)):
        raise ValueError("LoRA options require --training-mode lora")
    if args.training_mode == "head":
        if args.trainable_layers is not None:
            raise ValueError("trainable-layers requires lora or full training")
    else:
        args.trainable_layers = DEFAULT_TRAINABLE_LAYERS if args.trainable_layers is None else args.trainable_layers
        if args.trainable_layers <= 0:
            raise ValueError("trainable-layers must be positive")
    if args.learning_rate is None:
        args.learning_rate = DEFAULT_FINETUNING_LEARNING_RATE if args.training_mode in ("lora", "full") else DEFAULT_LEARNING_RATE
    if args.batch_size is None:
        args.batch_size = DEFAULT_TOKEN_BATCH_SIZE
    if args.accumulation_steps is None:
        args.accumulation_steps = DEFAULT_TOKEN_ACCUMULATION_STEPS
    if lora:
        args.lora_rank = DEFAULT_LORA_RANK if args.lora_rank is None else args.lora_rank
        args.lora_alpha = DEFAULT_LORA_ALPHA if args.lora_alpha is None else args.lora_alpha
        if min(args.lora_rank, args.lora_alpha) <= 0:
            raise ValueError("LoRA rank and alpha must be positive")


def training_arguments(args: argparse.Namespace) -> TrainingArguments:
    """Configure Hugging Face training, validation, logging, and checkpoints.

    Args:
        args: Validated CLI settings for optimization, batching, output, device, and logging.

    Returns:
        TrainingArguments: Hugging Face configuration for periodic validation, best-checkpoint selection, and exact resume.
    """
    workers = DEFAULT_CPU_LOADER_WORKERS if args.cpu else DEFAULT_TRAINING_LOADER_WORKERS
    return TrainingArguments(output_dir=str(args.output), num_train_epochs=TRAINING_EPOCHS,
                             learning_rate=args.learning_rate, per_device_train_batch_size=args.batch_size,
                             per_device_eval_batch_size=args.batch_size, gradient_accumulation_steps=args.accumulation_steps,
                             bf16=not args.cpu, use_cpu=args.cpu, optim="adamw_torch" if args.cpu else "adamw_torch_fused",
                             warmup_steps=DEFAULT_WARMUP_RATIO, weight_decay=DEFAULT_WEIGHT_DECAY,
                             eval_strategy="steps", save_strategy="steps", eval_steps=args.checkpoint_steps,
                             save_steps=args.checkpoint_steps, load_best_model_at_end=True,
                             # HF keeps the best and latest checkpoints; older metrics remain in trainer_state.json.
                             save_total_limit=DEFAULT_CHECKPOINT_LIMIT,
                             metric_for_best_model="terminal_nll", greater_is_better=False,
                             logging_strategy="steps", logging_steps=args.logging_steps, logging_first_step=True,
                             disable_tqdm=True, report_to="none", seed=args.seed, data_seed=args.seed,
                             remove_unused_columns=False, label_names=["labels"],
                             ddp_find_unused_parameters=False, dataloader_num_workers=workers,
                             dataloader_persistent_workers=workers > 0)


def validate_training_run(args: argparse.Namespace, settings: CriticConfig, world_size: int, dataset: DatasetDict) -> dict[str, Any]:
    """Reject an occupied output directory or a resume with changed settings.

    Args:
        args: CLI settings, including the output directory and optional resume checkpoint.
        settings: Critic configuration and selected input-cache identity.
        world_size: Number of distributed training processes.
        dataset: Selected train/validation inputs whose ordered IDs are recorded for replay.

    Returns:
        dict[str, Any]: Reproducibility record to write to training.json; raises if an existing run is incompatible.
    """
    options = {key: value for key, value in vars(args).items() if key not in {"resume", "output", "data"}}
    options["epochs"] = TRAINING_EPOCHS
    options["data"] = str(args.data)
    options["world_size"] = world_size
    record = {"options": options, "critic": settings.model_dump(),
              "selected_prefix_ids": {split: list(rows["prefix_id"]) for split, rows in dataset.items()}}
    path = args.output / "training.json"
    if args.resume is not None:
        if not args.resume.is_dir():
            raise FileNotFoundError(args.resume)
        if json.loads(path.read_text()) != record:
            raise ValueError("saved training settings or cached data differ")
        if args.resume.resolve().parent != args.output.resolve():
            raise ValueError("resume checkpoint must belong to this output directory")
    elif args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output is not empty; use --resume or a new directory: {args.output}")
    return record


def select_training_splits(dataset: DatasetDict, args: argparse.Namespace) -> None:
    """Apply training ablations and retain unaided histories for validation.

    Args:
        dataset: Loaded train/validation splits, updated in place without changing problem assignments.
        args: Critic variant and fractions of training problems and oracle supervision to retain.

    Returns:
        None. PPO trains only on unaided histories; the other critics also require oracle histories.
    """
    if "train" not in dataset or "validation" not in dataset:
        raise ValueError("training requires nonempty problem-disjoint train and validation splits")
    dataset["train"] = select_training_problems(dataset["train"], args.training_problem_fraction)
    problems = set(dataset["train"]["problem_key"])
    oracle_problems = set()
    if args.variant != "ppo-critic":
        oracle_problems = {key for key in problems if
            selection_fraction(f"oracle:{key}", DEFAULT_SEED) < args.oracle_supervision_fraction}
        if not oracle_problems:
            raise ValueError("no training prefix has oracle outcomes under this coverage selection")
    dataset["train"] = select_seed_cohort(dataset["train"], args.unaided_seeds, args.oracle_seeds, oracle_problems)
    dataset["validation"] = select_evaluation_seeds(dataset["validation"])


def main() -> None:
    """Train the selected critic and save the model with the best validation score.

    Returns:
        None. Trains the selected critic, writes metrics and resumable checkpoints, and saves the best validation model.
    """
    load_dotenv()
    disable_progress_bars()
    disable_progress_bar()
    args = parse_arguments()
    set_seed(args.seed)
    dataset, manifest = load_critic_splits(args.data, ("train", "validation"))
    cached = manifest["tokenization"]["settings"]
    settings = CriticConfig(model=cached["model"], revision=cached["revision"], variant=args.variant,
                            horizon=cached["horizon"], input_size=cached["hidden_size"],
                            hidden_size=args.hidden_size, data_signature=input_signature(manifest),
                            training_mode=args.training_mode, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                            trainable_layers=args.trainable_layers, oracle_weight=args.oracle_weight,
                            residual_penalty=args.residual_penalty)
    select_training_splits(dataset, args)
    training = training_arguments(args)
    record = validate_training_run(args, settings, training.world_size, dataset) if training.process_index == 0 else None
    model = create_critic(settings, args.cpu)
    tokenizer = CriticInputStorage(args.data).load_tokenizer()
    batcher = CriticBatcher(tokenizer, manifest["tokenization"]["settings"]["checkpoint_interval_tokens"])
    trainer = get_critic_trainer(settings.variant)(model=model, args=training, data_collator=batcher,
                          train_dataset=dataset["train"],
                          eval_dataset=dataset["validation"],
                          compute_metrics=partial(compute_metrics, problem_keys=list(dataset["validation"]["problem_key"])))
    with trainer.args.main_process_first():
        if trainer.is_world_process_zero():
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(args.output / "best"))
    trainer.save_state()


if __name__ == "__main__":
    main()
