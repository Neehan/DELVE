"""Exercise token-wise MLPs, binary losses, and the DE convolution's limiting cases."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from scipy.special import logit
from transformers import EvalPrediction, PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from critic_only.constants import CONFIG_FILENAME, MODEL_FILENAME
from critic_only.data.critic_batcher import CriticBatcher
from discovery_execution.processing.constants import CHECKPOINT_INTERVAL_TOKENS
from critic_only.eval.metrics import compute_metrics, evaluation_report, outcome_scores
from critic_only.models.de_critic import DECritic
from critic_only.models.ppo_critic import PPOCritic
from critic_only.models.loader import create_critic
from critic_only.models.models import CriticConfig


@pytest.mark.parametrize("variant", ["ppo-critic", "ppo-oracle-critic", "de-critic", "de-residual-critic"])
def test_mlp_backward_and_restore(variant: str, critic_settings: Callable[[str], CriticConfig],
                                   tokenizer: PreTrainedTokenizerFast, reference_token_rows: list[dict[str, Any]], tmp_path: Path) -> None:
    """All MLP and head parameters train; compact checkpoints reproduce predictions exactly."""
    model = create_critic(critic_settings(variant), True)
    assert type(model).__name__ == {"ppo-critic": "PPOCritic", "ppo-oracle-critic": "PPOOracleCritic",
                                  "de-critic": "DECritic", "de-residual-critic": "DEResidualCritic"}[variant]
    batch = CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS)(reference_token_rows)
    labels = batch.pop("labels")
    model.train()
    prediction = model(**batch)["logits"]
    assert prediction.shape == (*batch["inputs"]["input_ids"].shape, model.settings.horizon - 1)
    loss = model.loss(prediction, labels, batch["oracle"]).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in model.parameters() if parameter.requires_grad)
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.language_model.parameters())
    directory = tmp_path / "checkpoint"
    model.eval()
    expected = model(**batch)["logits"].detach()
    model.save(directory)
    restored = create_critic(critic_settings(variant), True)
    restored.load_from_weights(directory)
    restored.eval()
    torch.testing.assert_close(restored(**batch)["logits"], expected)
    assert (directory / "critic.safetensors").is_file()


def test_checkpoint_shape_failure_preserves_model(critic_settings: Callable[[str], CriticConfig], tmp_path: Path) -> None:
    """Reject broadcastable checkpoint tensors before modifying any model parameter."""
    model = PPOCritic(critic_settings("ppo-critic"))
    original = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    directory = tmp_path / "checkpoint"
    model.save(directory)
    weights = {name: tensor + 1 for name, tensor in load_file(str(directory / MODEL_FILENAME)).items()}
    weights["prediction_head.bias"] = torch.ones(1)
    save_file(weights, str(directory / MODEL_FILENAME))
    with pytest.raises(ValueError, match="shape differs for prediction_head.bias"):
        model.load_from_weights(directory)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)


def test_binary_loss_weights_oracle_examples(critic_settings: Callable[[str], CriticConfig]) -> None:
    """Apply the oracle weight to individual binary losses without changing unaided examples."""
    settings = critic_settings("ppo-critic").model_copy(update={"oracle_weight": 0.5})
    model = PPOCritic(settings)
    logits = torch.zeros(2, 1, 2, requires_grad=True)
    labels = torch.tensor([[0., 1.], [1., 0.]])
    loss = model.loss(logits, labels, torch.tensor([False, True]))
    expected = torch.log(torch.tensor(2.)) * torch.tensor([[1., 1.], [0.5, 0.5]])
    torch.testing.assert_close(loss, expected[:, None, :])
    loss.mean().backward()
    assert logits.grad is not None


def test_de_allows_regression(critic_settings: Callable[[str], CriticConfig]) -> None:
    """Immediate discovery reduces DE to execution; later revisions can still spoil a correct answer."""
    model = DECritic(critic_settings("de-critic"))
    assert isinstance(model, DECritic)
    with torch.no_grad():
        model.discovery.weight.zero_()
        model.discovery.bias.fill_(1e6)
        model.execution.weight.zero_()
        model.execution.bias.copy_(torch.tensor([0.0, 2.0, -2.0, 1.0]))
    output = model.predict(torch.zeros(2, model.settings.hidden_size), torch.tensor([False, False]), torch.tensor([2, 2]))["logits"]
    torch.testing.assert_close(output, torch.tensor([[2., -2.], [2., -2.]]), atol=2e-5, rtol=2e-5)
    assert (output[:, 1] < output[:, 0]).all()


def test_direct_head_is_shared_across_history_types(critic_settings: Callable[[str], CriticConfig]) -> None:
    """Condition metadata must not select a separate direct-model head; the actual history provides context."""
    model = create_critic(critic_settings("ppo-oracle-critic"), True)
    hidden = torch.randn(1, model.settings.hidden_size).expand(2, -1)
    prediction = model.predict(hidden, torch.tensor([False, True]), torch.tensor([2, 2]))["logits"]
    assert prediction.shape == (2, 2)
    torch.testing.assert_close(prediction[0], prediction[1])


def test_oracle_de_uses_execution_head(critic_settings: Callable[[str], CriticConfig]) -> None:
    """Sketch-injected histories supervise execution directly without training discovery parameters."""
    model = DECritic(critic_settings("de-critic"))
    hidden = torch.randn(2, model.settings.hidden_size)
    oracle = torch.tensor([True, True])
    prediction = model.predict(hidden, oracle, torch.tensor([2, 2]))["logits"]
    torch.testing.assert_close(prediction, model.execution(hidden)[:, 1:3])
    labels = torch.tensor([[0., 1.], [1., 0.]])
    model.loss(prediction[:, None, :], labels, oracle).mean().backward()
    for parameter in model.discovery.parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))
    assert model.execution.weight.grad is not None and model.execution.weight.grad.abs().sum() > 0


def test_metrics_score_individual_binary_outcomes() -> None:
    """Both outcomes have Brier 0.25 at a predicted probability of one half."""
    nll, brier = outcome_scores(np.array([0., 0.]), np.array([0, 1]))
    np.testing.assert_allclose(nll, np.log(2))
    np.testing.assert_allclose(brier, 0.25)
    report = evaluation_report(np.array([[2.]]), np.array([[0]]), ["problem"])
    assert report["terminal_brier"] > 0.7


def test_metrics_preserve_confident_error_penalties() -> None:
    """Evaluation must match binary training loss even when sigmoid rounds to zero or one."""
    logits = np.array([-1000., 1000., -100., 100.])
    labels = np.array([1, 0, 0, 1])
    nll, brier = outcome_scores(logits, labels)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(labels).double(), reduction="none")
    np.testing.assert_allclose(nll, expected.numpy(), atol=1e-12)
    np.testing.assert_allclose(brier, [1., 1., 0., 0.], atol=1e-12)


def test_checkpoint_selection_matches_problem_macro_report() -> None:
    """Unequal prefix counts must not make checkpoint selection prefer the worse problem-level critic."""
    labels = np.ones((4, 1))
    problem_keys = ["problem-A"] * 3 + ["problem-B"]
    selected_scores = []
    for probabilities in ([0.9, 0.9, 0.9, 0.1], [0.5, 0.5, 0.5, 0.5]):
        logits = logit(probabilities)[:, None]
        metrics = compute_metrics(EvalPrediction(logits, labels), problem_keys)
        report = evaluation_report(logits, labels, problem_keys)
        assert metrics["terminal_nll"] == report["terminal_nll"]
        assert metrics["terminal_brier"] == report["terminal_brier"]
        selected_scores.append(metrics["terminal_nll"])
    assert selected_scores[1] < selected_scores[0]


@pytest.mark.parametrize("confidence", [-1000.0, -30.0, 30.0, 1000.0])
@pytest.mark.parametrize("oracle", [False, True])
@pytest.mark.parametrize("remaining", [2, 3])
def test_de_bfloat16_extremes_remain_finite(confidence: float, oracle: bool, remaining: int,
                                          critic_settings: Callable[[str], CriticConfig]) -> None:
    """Extreme finite logits must retain learning signals without probability clamps, for both history types."""
    model = DECritic(critic_settings("de-critic"))
    with torch.no_grad():
        model.discovery.weight.zero_()
        model.discovery.bias.fill_(confidence)
        model.execution.weight.zero_()
        model.execution.bias.fill_(confidence)
    labels = torch.full((1, 2), 1. if confidence < 0 else 0.)
    condition = torch.tensor([oracle])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        prediction = model.predict(torch.zeros(1, model.settings.hidden_size), condition, torch.tensor([remaining]))["logits"]
        loss = model.loss(prediction[:, None, :], labels, condition).mean()
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    assert model.execution.bias.grad is not None and model.execution.bias.grad.abs().sum() > 0
    if oracle:
        torch.testing.assert_close(prediction, torch.full((1, 2), confidence))


@pytest.mark.parametrize("horizon", [2, 3, 5, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vectorized_de_matches_convolution(horizon: int, dtype: torch.dtype,
                                           critic_settings: Callable[[str], CriticConfig]) -> None:
    """Match independent Gauss-Legendre integration and gradients on every clipped execution segment."""
    settings = critic_settings("de-critic").model_copy(update={"horizon": horizon})
    model = DECritic(settings)
    remaining = torch.tensor([[horizon - 0.35, horizon - 1], [horizon - 0.9, horizon - 0.01]])
    hidden = torch.randn(2, 2, model.settings.hidden_size, requires_grad=True)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
        prediction = model.predict(hidden, torch.zeros(2, dtype=torch.bool), remaining)["logits"]
        rate = torch.nn.functional.softplus(model.discovery(hidden).float()).squeeze(-1)
        epsilon = model.execution(hidden).float().sigmoid()
    budgets = remaining[..., None] - torch.arange(horizon - 2, -1, -1)
    execution_interval_starts = torch.arange(horizon)
    widths = (budgets[..., None] - execution_interval_starts).clamp(0, 1)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    fractions = torch.tensor((nodes + 1) / 2, dtype=torch.float32)
    quadrature_weights = torch.tensor(weights / 2, dtype=torch.float32)
    positions = widths[..., None] * fractions
    execution = epsilon[..., None, :-1, None] + positions * (epsilon[..., None, 1:, None] - epsilon[..., None, :-1, None])
    discovery_delay = budgets[..., None, None] - execution_interval_starts[:, None] - positions
    density = rate[..., None, None, None] * torch.exp(-rate[..., None, None, None] * discovery_delay)
    probabilities = (density * execution * widths[..., None] * quadrature_weights).sum((-1, -2))
    expected = torch.logit(probabilities)
    assert prediction.dtype == torch.float32
    torch.testing.assert_close(prediction, expected, atol=3e-6, rtol=3e-6)
    parameters = (hidden, *model.discovery.parameters(), *model.execution.parameters())
    actual_gradients = torch.autograd.grad(prediction.sum(), parameters, retain_graph=True)
    expected_gradients = torch.autograd.grad(expected.sum(), parameters)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-5, rtol=2e-4)


def test_lora_updates_adapters_only(critic_settings: Callable[[str], CriticConfig],
                                  tokenizer: PreTrainedTokenizerFast, reference_token_rows: list[dict[str, Any]]) -> None:
    """Token inputs train adapters and heads while the pretrained Qwen parameters remain frozen."""
    settings = critic_settings("ppo-critic").model_copy(update={"training_mode": "lora", "lora_rank": 2, "lora_alpha": 4, "trainable_layers": 64})
    model = create_critic(settings, True)
    batch = CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS)(reference_token_rows)
    logits = model(batch["inputs"], batch["oracle"], batch["remaining_blocks"])["logits"]
    labels = batch["labels"]
    model.loss(logits, labels, batch["oracle"]).mean().backward()
    assert model.language_model is not None
    parameters = dict(model.language_model.named_parameters())
    adapters = [parameter for name, parameter in parameters.items() if "lora_" in name]
    assert adapters and all(parameter.requires_grad and parameter.grad is not None for parameter in adapters)
    assert any(torch.count_nonzero(cast(torch.Tensor, parameter.grad)).item() > 0 for parameter in adapters)
    assert all(not parameter.requires_grad and parameter.grad is None
               for name, parameter in parameters.items() if "lora_" not in name)


@pytest.mark.parametrize("layer_count,expected_layers", [(1, {2}), (2, {1, 2}), (3, {0, 1, 2}),
                                                       (10, {0, 1, 2})])
def test_lora_layer_selection(layer_count: int, expected_layers: set[int],
                              critic_settings: Callable[[str], CriticConfig], tokenizer: PreTrainedTokenizerFast,
                              reference_token_rows: list[dict[str, Any]], tmp_path: Path) -> None:
    """Only selected final layers receive adapters; gradients and checkpoint restoration remain correct."""
    settings = critic_settings("ppo-critic")
    config = Qwen3Config.from_pretrained(settings.model)
    config.num_hidden_layers = 3
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    directory = tmp_path / "three-layer-model"
    Qwen3Model(config).save_pretrained(directory)
    settings = settings.model_copy(update={"model": str(directory), "training_mode": "lora",
                                           "lora_rank": 2, "lora_alpha": 4, "trainable_layers": layer_count})
    model = create_critic(settings, True)
    batch = CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS)(reference_token_rows)
    model(batch["inputs"], batch["oracle"], batch["remaining_blocks"])["logits"].sum().backward()
    assert model.language_model is not None
    embedding_layer = model.language_model.get_submodule("base_model.model.embed_tokens")
    embeddings = embedding_layer(batch["inputs"]["input_ids"])
    assert not embeddings.requires_grad
    parameters = dict(model.language_model.named_parameters())
    adapted_layers = {int(name.split("layers.")[1].split(".")[0])
                      for name in parameters if "lora_" in name}
    assert adapted_layers == expected_layers
    for name, parameter in parameters.items():
        assert parameter.requires_grad == ("lora_" in name)
        assert (parameter.grad is not None) == ("lora_" in name)
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    model.eval()
    expected = model(batch["inputs"], batch["oracle"], batch["remaining_blocks"])["logits"]
    checkpoint = tmp_path / "checkpoint"
    model.save(checkpoint)
    saved_settings = CriticConfig.model_validate_json((checkpoint / CONFIG_FILENAME).read_text())
    assert saved_settings.trainable_layers == layer_count
    restored = create_critic(saved_settings, True)
    restored.load_from_weights(checkpoint)
    restored.eval()
    actual = restored(batch["inputs"], batch["oracle"], batch["remaining_blocks"])["logits"]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("layer_count,expected_layers", [(1, {2}), (2, {1, 2}), (3, {0, 1, 2}), (64, {0, 1, 2})])
def test_full_layer_selection_updates_and_restores(layer_count: int, expected_layers: set[int], critic_settings: Callable[[str], CriticConfig],
    tokenizer: PreTrainedTokenizerFast, reference_token_rows: list[dict[str, Any]], tmp_path: Path) -> None:
    """Full tuning changes only selected final blocks and head; a fresh checkpoint reload reproduces its logits."""
    settings = critic_settings("ppo-oracle-critic")
    config = Qwen3Config.from_pretrained(settings.model)
    config.num_hidden_layers = 3
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    directory = tmp_path / "three-layer-model"
    Qwen3Model(config).save_pretrained(directory)
    settings = settings.model_copy(update={"model": str(directory), "training_mode": "full", "trainable_layers": layer_count})
    model = create_critic(settings, True)
    batch = CriticBatcher(tokenizer, CHECKPOINT_INTERVAL_TOKENS)(reference_token_rows)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert all("lora_" not in name for name in before)
    assert trainable == {name for name in before if not name.startswith("language_model.")
                         or any(name.startswith(f"language_model.layers.{index}.") for index in expected_layers)}
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters() if parameter.requires_grad)
    model.train()
    logits = model(batch["inputs"], batch["oracle"], batch["remaining_blocks"])["logits"]
    model.loss(logits, batch["labels"], batch["oracle"]).mean().backward()
    assert all((parameter.grad is not None) == (name in trainable) for name, parameter in model.named_parameters())
    torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4).step()
    changed = {name for name, parameter in model.named_parameters() if not torch.equal(parameter, before[name])}
    assert changed <= trainable
    assert all(any(name.startswith(f"language_model.layers.{index}.") for name in changed) for index in expected_layers)
    model.eval()
    expected = model(batch["inputs"], batch["oracle"], batch["remaining_blocks"])["logits"].detach()
    checkpoint = tmp_path / "full-layer-checkpoint"
    model.save(checkpoint)
    restored = create_critic(CriticConfig.model_validate_json((checkpoint / CONFIG_FILENAME).read_text()), True)
    restored.load_from_weights(checkpoint)
    restored.eval()
    torch.testing.assert_close(restored(batch["inputs"], batch["oracle"], batch["remaining_blocks"])["logits"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("score", [-30., -20.001, -20., -19.999, -5., -2., 0., 5., 1000.])
def test_continuous_de_preserves_missing_discovery_mass(score: float, critic_settings: Callable[[str], CriticConfig]) -> None:
    """Constant execution success gives epsilon*(1-exp(-rate*r)), without conditioning on discovery."""
    model = DECritic(critic_settings("de-critic"))
    with torch.no_grad():
        model.discovery.weight.zero_()
        model.discovery.bias.fill_(score)
        model.execution.weight.zero_()
        model.execution.bias.fill_(float(logit(0.73)))
    budgets = torch.tensor([2., 2.25, 2.999])
    output = model.predict(torch.zeros(3, model.settings.hidden_size), torch.zeros(3, dtype=torch.bool), budgets)["logits"]
    reference_score = torch.tensor(score, dtype=torch.float64, requires_grad=True)
    rate = torch.nn.functional.softplus(reference_score)
    expected = 0.73 * -torch.expm1(-rate * (budgets[:, None].double() - torch.tensor([1., 0.])))
    torch.testing.assert_close(output.sigmoid().double(), expected, atol=2e-7, rtol=2e-5)
    actual_gradient = torch.autograd.grad(output.sum(), model.discovery.bias)[0].squeeze()
    expected_gradient = torch.autograd.grad(torch.logit(expected).sum(), reference_score)[0]
    torch.testing.assert_close(actual_gradient.double(), expected_gradient, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("oracle", [False, True])
def test_continuous_de_has_no_integer_budget_jump(oracle: bool, critic_settings: Callable[[str], CriticConfig]) -> None:
    """Adjacent times around an integer budget stay close for fixed hidden states and learned curves."""
    model = DECritic(critic_settings("de-critic").model_copy(update={"horizon": 5}))
    hidden = torch.randn(1, model.settings.hidden_size).expand(3, -1)
    probabilities = model.predict(hidden, torch.full((3,), oracle), torch.tensor([3.9999, 4., 4.0001]))["logits"].sigmoid()
    torch.testing.assert_close(probabilities[0], probabilities[1], atol=1e-4, rtol=0)
    torch.testing.assert_close(probabilities[2], probabilities[1], atol=1e-4, rtol=0)


def test_near_endpoint_oracle_supervises_one_block_execution(critic_settings: Callable[[str], CriticConfig]) -> None:
    """Fractional times teach epsilon1 before the final token, with no discovery gradient."""
    model = DECritic(critic_settings("de-critic"))
    hidden = torch.zeros(1, model.settings.hidden_size)
    prediction = model.predict(hidden, torch.tensor([True]), torch.tensor([2.25]))["logits"]
    prediction[:, 0].sum().backward()
    assert model.execution.bias.grad is not None
    assert model.execution.bias.grad[1] > 0 and model.execution.bias.grad[2] > 0
    assert model.discovery.bias.grad is not None and model.discovery.bias.grad.count_nonzero() == 0


def test_discovery_interval_stability_at_zero_and_series_boundary(
    critic_settings: Callable[[str], CriticConfig],
) -> None:
    """Check values and derivatives against numerical integration where direct exponential formulas cancel."""
    model = DECritic(critic_settings("de-critic"))
    rate_width = torch.tensor([0., 1e-8, 0.09999, 0.1, 0.10001, 1., 10.], requires_grad=True)
    actual_log_mass, actual_mean = model._compute_discovery_interval_terms(rate_width)
    reference_rate_width = rate_width.detach().double().requires_grad_(True)
    nodes, weights = np.polynomial.legendre.leggauss(32)
    positions = torch.tensor((nodes + 1) / 2, dtype=torch.float64)
    integration_weights = torch.tensor(weights / 2, dtype=torch.float64)
    density = torch.exp(-reference_rate_width[:, None] * (1 - positions))
    mass = (density * integration_weights).sum(-1)
    expected_mean = (density * positions * integration_weights).sum(-1) / mass
    for actual, expected in ((actual_log_mass, mass.log()), (actual_mean, expected_mean)):
        torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-5)
        actual_gradient = torch.autograd.grad(actual.sum(), rate_width, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(expected.sum(), reference_rate_width, retain_graph=True)[0]
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(actual_gradient.double(), expected_gradient, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("variant", ["de-critic", "de-residual-critic"])
def test_discrete_de_weights_are_rejected(variant: str, critic_settings: Callable[[str], CriticConfig], tmp_path: Path) -> None:
    """Old execution heads omit the zero-time execution prediction; reject their shape before changing any weights."""
    model = create_critic(critic_settings(variant), True)
    model.save(tmp_path / "old")
    weights = load_file(tmp_path / "old" / MODEL_FILENAME)
    weights["execution.weight"] = weights["execution.weight"][1:]
    weights["execution.bias"] = weights["execution.bias"][1:]
    save_file(weights, tmp_path / "old" / MODEL_FILENAME)
    original = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    with pytest.raises(ValueError, match="shape differs for execution"):
        model.load_from_weights(tmp_path / "old")
    for name, value in model.named_parameters():
        if value.requires_grad:
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)
