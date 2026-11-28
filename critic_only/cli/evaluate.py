"""Evaluate a saved critic and write metrics.json and predictions.parquet.

Use unaided prefixes from the requested split with reference solutions visible to the critic. All modes read tokens and load Qwen; the loss supervises all solver tokens and reported metrics use the 1× endpoint.
"""

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from accelerate import PartialState
from datasets import Dataset
from datasets.utils import disable_progress_bars
from scipy.special import expit
from transformers import TrainingArguments
from transformers.trainer_utils import PredictionOutput

from transformers.utils.logging import disable_progress_bar

from critic_only.constants import CONFIG_FILENAME, DEFAULT_TOKEN_BATCH_SIZE
from discovery_execution.processing.constants import SPLITS
from critic_only.data.critic_batcher import CriticBatcher
from critic_only.data.storage import CriticInputStorage
from critic_only.data.dataset_loader import load_critic_splits, input_signature
from critic_only.data.critic_input_processor import select_unaided_examples
from critic_only.eval.metrics import evaluation_report
from critic_only.models.loader import create_critic
from critic_only.models.models import CriticConfig
from critic_only.trainer.loader import get_critic_trainer


def save_evaluation(result: PredictionOutput, dataset: Dataset, args: argparse.Namespace) -> None:
    """Save reference-conditioned probabilities and aggregate scores.

    Args:
        result: Trainer predictions: one checkpoint curve per prefix and its exact binary targets.
        dataset: Evaluated examples in prediction order, including IDs, problem keys, and remaining budgets.
        args: CLI settings naming the checkpoint, evaluated split, and report destination.

    Returns:
        None. Writes metrics.json and per-example predictions.parquet to the report directory.
    """
    logits = np.asarray(result.predictions)
    labels = np.asarray(result.label_ids)
    keys = dataset["problem_key"]
    report = {"checkpoint": str(args.checkpoint), "split": args.split, "reference_solution": True,
              **evaluation_report(logits, labels, keys)}
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    Dataset.from_dict({"prefix_id": dataset["prefix_id"], "problem_key": keys,
                       "remaining_blocks": dataset["remaining_blocks"],
                       "checkpoint_probabilities": expit(logits).tolist(),
                       "checkpoint_correctness": labels.tolist(), "branch": dataset["branch"]}).to_parquet(str(args.destination / "predictions.parquet"))


def main() -> None:
    """Load the checkpoint, predict on unaided examples, and save evaluation results.

    Returns:
        None. Loads the trained critic, evaluates the requested prepared split, and writes prediction and metric files.
    """
    disable_progress_bars()
    disable_progress_bar()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    settings = CriticConfig.model_validate_json((args.checkpoint / CONFIG_FILENAME).read_text())
    if args.batch_size is None:
        args.batch_size = DEFAULT_TOKEN_BATCH_SIZE
    if args.batch_size <= 0:
        parser.error("batch-size must be positive")
    distributed = PartialState(cpu=args.cpu)
    if args.destination.exists():
        raise FileExistsError(args.destination)
    # Every rank must finish this check before Trainer can create the output directory.
    distributed.wait_for_everyone()
    datasets, cache = load_critic_splits(args.data, (args.split,))
    if input_signature(cache) != settings.data_signature:
        raise ValueError("evaluation inputs differ from training")
    dataset = select_unaided_examples(datasets[args.split])
    model = create_critic(settings, args.cpu)
    model.load_from_weights(args.checkpoint)
    training = TrainingArguments(output_dir=str(args.destination), use_cpu=args.cpu, bf16=not args.cpu,
                                 per_device_eval_batch_size=args.batch_size, remove_unused_columns=False,
                                 label_names=["labels"], report_to="none", disable_tqdm=True)
    tokenizer = CriticInputStorage(args.data).load_tokenizer()
    batcher = CriticBatcher(tokenizer, cache["tokenization"]["settings"]["checkpoint_interval_tokens"])
    trainer = get_critic_trainer(settings.variant)(model=model, args=training, data_collator=batcher)
    result = trainer.predict(cast(Any, dataset))
    if trainer.is_world_process_zero():
        save_evaluation(result, dataset, args)


if __name__ == "__main__":
    main()
