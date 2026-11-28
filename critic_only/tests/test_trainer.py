"""Exercise HF training, best-model selection, and exact interrupted optimizer/RNG recovery."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from datasets import Dataset
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_pt_utils import find_batch_size

from critic_only.constants import DEFAULT_CHECKPOINT_LIMIT
from critic_only.data.critic_batcher import CriticBatcher
from discovery_execution.processing.constants import CHECKPOINT_INTERVAL_TOKENS
from critic_only.eval.metrics import compute_metrics
from critic_only.models.base_critic import BaseCritic
from critic_only.models.models import CriticConfig
from critic_only.models.loader import create_critic
from critic_only.trainer.base_trainer import BaseTrainer
from critic_only.trainer.loader import get_critic_trainer


class InterruptTraining(TrainerCallback):
    """Stop after a saved step while preserving the original learning-rate schedule."""

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Request a checkpoint before simulating an interruption."""
        if state.global_step == 2:
            control.should_save = True
            control.should_training_stop = True
        return control


def make_trainer(directory: Path, settings: CriticConfig, tokenizer: PreTrainedTokenizerFast,
                 rows: list[dict[str, Any]], callbacks: list[TrainerCallback]) -> BaseTrainer:
    """Use real Trainer accumulation, evaluation, and checkpoint selection on a tiny CPU model."""
    set_seed(17)
    model = create_critic(settings, True)
    data = Dataset.from_list(rows)
    args = TrainingArguments(output_dir=str(directory), max_steps=4, per_device_train_batch_size=1,
                             per_device_eval_batch_size=1, gradient_accumulation_steps=2, learning_rate=1e-3,
                             use_cpu=True, optim="adamw_torch", eval_strategy="steps", eval_steps=2,
                             save_strategy="steps", save_steps=2, load_best_model_at_end=True,
                             save_total_limit=DEFAULT_CHECKPOINT_LIMIT,
                             logging_steps=1, disable_tqdm=True,
                             metric_for_best_model="terminal_nll", greater_is_better=False, seed=17,
                             remove_unused_columns=False, label_names=["labels"], report_to="none")
    return get_critic_trainer(settings.variant)(model=model, args=args, data_collator=CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS), train_dataset=data,
                       eval_dataset=data, compute_metrics=partial(compute_metrics, problem_keys=list(data["problem_key"])),
                       callbacks=callbacks)


@pytest.mark.parametrize("variant", ["ppo-critic", "de-residual-critic"])
@pytest.mark.parametrize("mode", ["head", "lora", "full"])
def test_training_resume(variant: str, mode: str, critic_settings: Callable[[str], CriticConfig], tokenizer: PreTrainedTokenizerFast,
                         reference_token_rows: list[dict[str, Any]], tmp_path: Path) -> None:
    """Resuming an interrupted run must match uninterrupted training under the same schedule."""
    settings = critic_settings(variant).model_copy(update={"training_mode": mode, "trainable_layers": None if mode == "head" else 64,
        "lora_rank": 2 if mode == "lora" else None, "lora_alpha": 4 if mode == "lora" else None})
    full = make_trainer(tmp_path / "full", settings, tokenizer, reference_token_rows, [])
    full.train()
    interrupted = make_trainer(tmp_path / "resumed", settings, tokenizer, reference_token_rows, [InterruptTraining()])
    interrupted.train()
    assert interrupted.state.global_step == 2
    resumed = make_trainer(tmp_path / "resumed", settings, tokenizer, reference_token_rows, [])
    resumed.train(resume_from_checkpoint=str(tmp_path / "resumed" / "checkpoint-2"))
    assert resumed.state.global_step == 4
    history = json.loads((tmp_path / "resumed" / "trainer_state.json").read_text())["log_history"]
    assert [row["step"] for row in history if "loss" in row] == [1, 2, 3, 4]
    assert full.model is not None and resumed.model is not None
    full_weights = dict(full.model.named_parameters())
    for name, parameter in resumed.model.named_parameters():
        torch.testing.assert_close(parameter, full_weights[name], rtol=0, atol=0)
    resumed.save_model(str(tmp_path / "best"))
    assert (tmp_path / "best" / "critic.safetensors").is_file()
    assert "eval_terminal_nll" in resumed.evaluate()


def test_checkpoint_rotation_preserves_best_resume_and_metrics(
    critic_settings: Callable[[str], CriticConfig], tokenizer: PreTrainedTokenizerFast,
    reference_token_rows: list[dict[str, Any]], tmp_path: Path,
) -> None:
    """Keep an early best and the latest resumable checkpoint while retaining every validation record."""
    settings = critic_settings("ppo-oracle-critic").model_copy(update={"training_mode": "head"})
    full = make_trainer(tmp_path / "full", settings, tokenizer, reference_token_rows, [])
    interrupted = make_trainer(tmp_path / "resumed", settings, tokenizer, reference_token_rows, [InterruptTraining()])
    resumed = make_trainer(tmp_path / "resumed", settings, tokenizer, reference_token_rows, [])
    for trainer, scores in ((full, [0.1, 0.2, 0.3, 0.4]), (interrupted, [0.1, 0.2]), (resumed, [0.3, 0.4])):
        trainer.args.eval_steps = trainer.args.save_steps = 1
        trainer.compute_metrics = Mock(side_effect=[{"terminal_nll": score} for score in scores])
    full.train()
    interrupted.train()
    resumed.train(resume_from_checkpoint=str(tmp_path / "resumed/checkpoint-2"))
    for trainer in (full, resumed):
        assert trainer.args.output_dir is not None and trainer.state.best_model_checkpoint is not None
        directory = Path(trainer.args.output_dir)
        assert {path.name for path in directory.glob("checkpoint-*")} == {"checkpoint-1", "checkpoint-4"}
        assert Path(trainer.state.best_model_checkpoint).name == "checkpoint-1"
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
            assert (directory / "checkpoint-4" / name).is_file()
        assert [row["step"] for row in trainer.state.log_history if "eval_terminal_nll" in row] == [1, 2, 3, 4]
    assert full.model is not None and resumed.model is not None
    for name, parameter in resumed.model.named_parameters():
        torch.testing.assert_close(parameter, dict(full.model.named_parameters())[name], rtol=0, atol=0)
    full_latest = load_file(tmp_path / "full/checkpoint-4/critic.safetensors")
    for name, parameter in load_file(tmp_path / "resumed/checkpoint-4/critic.safetensors").items():
        torch.testing.assert_close(parameter, full_latest[name], rtol=0, atol=0)


def test_metrics_persist_before_checkpoint(critic_settings: Callable[[str], CriticConfig], tokenizer: PreTrainedTokenizerFast,
                                          reference_token_rows: list[dict[str, Any]], tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Persist each log before any checkpoint exists, with no duplicate writes from other ranks."""
    trainer = make_trainer(tmp_path / "run", critic_settings("de-critic"), tokenizer, reference_token_rows, [])
    trainer.log({"loss": 0.5, "learning_rate": 0.001})
    path = tmp_path / "run" / "trainer_state.json"
    saved = path.read_bytes()
    assert json.loads(saved)["log_history"][-1]["loss"] == 0.5
    assert not list(path.parent.glob("checkpoint-*"))
    assert '"loss": 0.5' in capsys.readouterr().out
    monkeypatch.setattr(trainer, "is_world_process_zero", lambda: False)
    trainer.log({"loss": 0.4})
    assert path.read_bytes() == saved
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("variant", ["ppo-critic", "ppo-oracle-critic", "de-critic", "de-residual-critic"])
@pytest.mark.parametrize("mode", ["head", "lora", "full"])
def test_reference_loss_and_gradients(variant: str, mode: str,
                                 critic_settings: Callable[[str], CriticConfig], tokenizer: PreTrainedTokenizerFast,
                                 reference_token_rows: list[dict[str, Any]],
                                 tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match independent reference-only losses and gradients for every critic and training mode."""
    settings = critic_settings(variant).model_copy(update={"training_mode": mode, "trainable_layers": None if mode == "head" else 64,
        "lora_rank": 2 if mode == "lora" else None, "lora_alpha": 4 if mode == "lora" else None})
    rows = [{**row, "oracle": variant != "ppo-critic" and index == 1} for index, row in enumerate(reference_token_rows)]
    trainer = make_trainer(tmp_path / "run", settings, tokenizer, rows, [])
    model = cast(BaseCritic, trainer.model)
    model.eval()
    forward = Mock(wraps=model.forward)
    monkeypatch.setattr(model, "forward", forward)
    batcher = CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS)
    batch = batcher(rows)
    assert find_batch_size(batch) == len(rows)
    actual, outputs = trainer.compute_loss(model, batch, return_outputs=True)
    assert forward.call_count == 1
    expected_losses = []
    for row in rows:
        labels = torch.tensor([row["labels"]], dtype=torch.float32)
        selected = row["privileged_input_ids"]
        tokens = torch.tensor([selected])
        inputs = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens),
                  "solver_mask": torch.tensor([row["privileged_solver_mask"]])}
        prediction = model(inputs=inputs, oracle=torch.tensor([row["oracle"]]),
                           remaining_blocks=batcher([row])["remaining_blocks"])["logits"]
        losses = model.loss(prediction, labels, torch.tensor([row["oracle"]]))
        losses = losses.mean(dim=-1)
        mask = inputs["solver_mask"]
        losses = (losses * mask).sum(-1) / mask.sum(-1)
        expected_losses.append(losses.squeeze(0))
    expected = torch.stack(expected_losses).mean()
    torch.testing.assert_close(actual, expected)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for actual_gradient, expected_gradient in zip(torch.autograd.grad(actual, parameters), torch.autograd.grad(expected, parameters)):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-6, rtol=1e-4)
    assert set(outputs) == {"logits"}
    assert outputs["logits"].shape == (len(rows), settings.horizon - 1)


@pytest.mark.parametrize("variant", ["ppo-oracle-critic", "de-critic", "de-residual-critic"])
@pytest.mark.parametrize("mode", ["head", "lora", "full"])
def test_accumulation_matches_full_batch(variant: str, mode: str, critic_settings: Callable[[str], CriticConfig],
    tokenizer: PreTrainedTokenizerFast, reference_token_rows: list[dict[str, Any]], tmp_path: Path) -> None:
    """Uneven microbatches must give each trajectory equal weight in an optimizer update."""
    settings = critic_settings(variant).model_copy(update={"training_mode": mode, "trainable_layers": None if mode == "head" else 64,
        "lora_rank": 2 if mode == "lora" else None, "lora_alpha": 4 if mode == "lora" else None})
    rows = reference_token_rows
    dataset = Dataset.from_list([rows[0], rows[1], {**rows[0], "labels": [0., 1.], "oracle": True}])
    updates = []
    for batch_size, accumulation in ((3, 1), (2, 2), (1, 3)):
        set_seed(17)
        model = create_critic(settings, True)
        if variant == "de-residual-critic":
            with torch.no_grad():
                cast(nn.Linear, model.get_submodule("residual_head")).bias.fill_(0.2)
        args = TrainingArguments(output_dir=str(tmp_path / f"batch-{batch_size}"), max_steps=1,
            per_device_train_batch_size=batch_size, gradient_accumulation_steps=accumulation,
            learning_rate=0.1, optim="sgd", max_grad_norm=0, weight_decay=0,
            use_cpu=True, save_strategy="no", logging_strategy="no", disable_tqdm=True,
            remove_unused_columns=False, label_names=["labels"], report_to="none", seed=17)
        trainer = get_critic_trainer(settings.variant)(model=model, args=args, train_dataset=dataset,
            data_collator=CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS))
        trainer.train()
        updates.append({name: parameter.detach().clone() for name, parameter in model.named_parameters()
                        if parameter.requires_grad})
    for accumulated in updates[1:]:
        for name, expected in updates[0].items():
            torch.testing.assert_close(accumulated[name], expected, atol=1e-6, rtol=1e-5, msg=name)


def test_batcher_uses_only_references(tokenizer: PreTrainedTokenizerFast,
    reference_token_rows: list[dict[str, Any]]) -> None:
    """No-reference inputs can change without affecting model tensors or doubling batch size."""
    rows = reference_token_rows
    batcher = CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS)
    expected = batcher(rows)
    changed = [{**row, "input_ids": None} for row in rows]
    actual = batcher(changed)
    assert set(actual) == {"inputs", "labels", "oracle", "remaining_blocks"}
    for key, tensor in expected["inputs"].items():
        assert tensor.shape[0] == len(rows)
        torch.testing.assert_close(actual["inputs"][key], tensor)
    invalid = [{**rows[0], "privileged_input_ids": None}]
    with pytest.raises(ValueError, match="reference input for every row"):
        batcher(invalid)
