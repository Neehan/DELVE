"""Predict checkpoint correctness by combining time to discover a strategy with time to execute it."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from critic_only.constants import (
    DE_EXPONENTIAL_SERIES_THRESHOLD,
    DE_LOG_DISCOVERY_RATE_THRESHOLD,
    INPUT_PREFIX_BLOCKS,
    VALUE_OUTPUT_SIZE,
)
from critic_only.models.base_critic import BaseCritic
from critic_only.models.models import CriticConfig


class DECritic(BaseCritic):
    """Learn a discovery rate and an execution-correctness curve from each solver token.

    The execution head predicts probabilities at 0, 1, ..., H blocks; straight lines between those values define a continuous curve. Unaided value integrates exponential discovery against that curve analytically, one execution interval at a time. The labeled targets remain the discrete checkpoints 2× through H×.

    predict returns execution alone for oracle histories and the discovery–execution convolution for unaided histories. Helpers map target checkpoints to remaining time, evaluate execution between whole blocks, and integrate over possible discovery times. BaseCritic owns encoding, loss and checkpoint storage; DEResidualCritic reuses predict before adding its correction.
    """

    execution_interval_starts: Tensor
    target_checkpoints: Tensor

    def __init__(self, settings: CriticConfig) -> None:
        """Create the discovery and execution heads and fixed block positions.

        Args:
            settings: Shared MLP width and total horizon H in blocks.
        Returns:
            None. Execution predicts correctness after 0, 1, ..., H execution blocks.
        """
        super().__init__(settings)
        self.discovery = nn.Linear(settings.hidden_size, VALUE_OUTPUT_SIZE, dtype=torch.float32)
        self.execution = nn.Linear(settings.hidden_size, settings.horizon + 1, dtype=torch.float32)
        # Both buffers store fixed positions, not learned values; PyTorch moves them with the model.
        # Execution intervals are [0,1], [1,2], ..., [H-1,H]; store their starting blocks.
        self.register_buffer(
            "execution_interval_starts", torch.arange(settings.horizon, dtype=torch.float32), persistent=False
        )
        # These are absolute targets: [2,3,4,5] when the input ends at 1× and H=5.
        self.register_buffer(
            "target_checkpoints", torch.arange(INPUT_PREFIX_BLOCKS + 1, settings.horizon + 1), persistent=False
        )

    def predict(self, hidden: Tensor, oracle: Tensor, remaining_blocks: Tensor) -> dict[str, Tensor]:
        """Predict the target curve, selecting execution alone when the solver received a sketch.

        Args:
            hidden: Shared MLP states [B,L,D], or [B,D] for endpoint calls.
            oracle: Solver-hint flags [B]; critic-only reference solutions do not count as hints.
            remaining_blocks: Fractional blocks until H, aligned with hidden's leading dimensions.
        Returns:
            dict: FP32 logits [...,H-1] for correctness at checkpoints 2× through H×.
        """
        discovery_logits = self.discovery(hidden).float()
        execution_logits = self.execution(hidden).float()
        target_remaining_blocks = self._remaining_blocks_at_targets(remaining_blocks)
        unaided_curve = self._compute_unaided_curve(discovery_logits, execution_logits, target_remaining_blocks)
        execution_curve = self._compute_execution_curve(execution_logits, target_remaining_blocks)
        oracle_mask = oracle.reshape((-1,) + (1,) * (execution_curve.ndim - 1))
        # Oracle supplies the strategy: select execution alone, without a discovery delay.
        return {"logits": torch.where(oracle_mask, execution_curve, unaided_curve)}

    def _remaining_blocks_at_targets(self, remaining_blocks: Tensor) -> Tensor:
        """Convert time until H into time until each absolute target checkpoint.

        Args:
            remaining_blocks: Fractional blocks until the final checkpoint, [...].
        Returns:
            Tensor: Blocks until each target [...,H-1]; at elapsed 0.75, targets 2–5 need 1.25–4.25 blocks.
        """
        elapsed_blocks = self.settings.horizon - remaining_blocks.float()
        return self.target_checkpoints - elapsed_blocks[..., None]

    def _compute_execution_curve(self, execution_logits: Tensor, target_remaining_blocks: Tensor) -> Tensor:
        """Evaluate execution correctness at fractional times using neighboring whole-block predictions.

        Args:
            execution_logits: Execution logits at 0, 1, ..., H blocks, [...,H+1].
            target_remaining_blocks: Times to evaluate within [0,H], [...,H-1].
        Returns:
            Tensor: Execution-only logits [...,H-1]. For example, epsilon(1.25)=0.75*epsilon(1)+0.25*epsilon(2).
        """
        interval_start = target_remaining_blocks.floor().long().clamp_max(self.settings.horizon - 1)
        fraction_into_interval = target_remaining_blocks - interval_start
        start_logits = execution_logits.gather(-1, interval_start)
        end_logits = execution_logits.gather(-1, interval_start + 1)
        log_start_weight = torch.log1p(-fraction_into_interval)
        log_end_weight = fraction_into_interval.log()
        # Average probabilities, not logits; compute success and failure separately for numerical stability.
        log_success = torch.logaddexp(
            log_start_weight + F.logsigmoid(start_logits), log_end_weight + F.logsigmoid(end_logits)
        )
        log_failure = torch.logaddexp(
            log_start_weight + F.logsigmoid(-start_logits), log_end_weight + F.logsigmoid(-end_logits)
        )
        return log_success - log_failure

    def _compute_unaided_curve(
        self, discovery_logits: Tensor, execution_logits: Tensor, target_remaining_blocks: Tensor
    ) -> Tensor:
        """Compute V(r)=integral_0^r rate*exp(-rate*u)*epsilon(r-u) du.

        Args:
            discovery_logits: Unconstrained discovery scores [...,1]; rate=softplus(score).
            execution_logits: Execution logits at 0 through H blocks, [...,H+1].
            target_remaining_blocks: Fractional blocks until each target, [...,H-1].
        Returns:
            Tensor: Unaided logits [...,H-1], counting failure to discover before the target as failure.
        """
        discovery_rate = F.softplus(discovery_logits)
        # For very negative scores, log(softplus(score)) equals score to numerical precision.
        use_log_rate_limit = discovery_logits < DE_LOG_DISCOVERY_RATE_THRESHOLD
        bounded_discovery_logits = torch.where(
            use_log_rate_limit, DE_LOG_DISCOVERY_RATE_THRESHOLD, discovery_logits
        )
        log_discovery_rate = torch.where(
            use_log_rate_limit, discovery_logits, F.softplus(bounded_discovery_logits).log()
        )
        log_start_weight, log_end_weight = self._compute_discovery_weights(
            discovery_rate, log_discovery_rate, target_remaining_blocks
        )
        # Sum the integrated discovery weights times execution success at each interval's two ends.
        log_success = torch.cat((
            log_start_weight + F.logsigmoid(execution_logits[..., None, :-1]),
            log_end_weight + F.logsigmoid(execution_logits[..., None, 1:]),
        ), dim=-1).logsumexp(-1)
        log_execution_failure = torch.cat((
            log_start_weight + F.logsigmoid(-execution_logits[..., None, :-1]),
            log_end_weight + F.logsigmoid(-execution_logits[..., None, 1:]),
        ), dim=-1).logsumexp(-1)
        # Failure means either never discovering, or discovering but executing incorrectly.
        log_no_discovery = -discovery_rate * target_remaining_blocks
        log_failure = torch.logaddexp(log_execution_failure, log_no_discovery)
        return log_success - log_failure

    def _compute_discovery_weights(
        self, discovery_rate: Tensor, log_discovery_rate: Tensor, target_remaining_blocks: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Analytically integrate each linear execution interval against exponential discovery.

        Args:
            discovery_rate, log_discovery_rate: Positive rate and its stable logarithm, [...,1].
            target_remaining_blocks: Fractional blocks until each target, [...,H-1].
        Returns:
            tuple: Log weights [...,H-1,H] multiplying execution at each interval's start and end.
        """
        # Example: r=1.25 includes [0,1] and [1,1.25]; all later execution intervals have zero width.
        interval_width = (target_remaining_blocks[..., None] - self.execution_interval_starts).clamp(0, 1)
        # Avoid log(0) for empty intervals; their probability mass is explicitly zeroed below.
        nonzero_width = torch.where(interval_width > 0, interval_width, torch.ones_like(interval_width))
        log_mass_ratio, mean_execution_fraction = self._compute_discovery_interval_terms(
            discovery_rate[..., None] * nonzero_width
        )
        shortest_discovery_wait = (
            target_remaining_blocks[..., None] - self.execution_interval_starts - interval_width
        ).clamp_min(0)
        # Discovery mass for this interval is exp(-rate*wait)*(1-exp(-rate*width)).
        log_discovery_mass = (
            -discovery_rate[..., None] * shortest_discovery_wait
            + log_discovery_rate[..., None] + nonzero_width.log() + log_mass_ratio
        )
        log_discovery_mass = log_discovery_mass.masked_fill(interval_width == 0, -torch.inf)
        # Linear execution splits that mass between the interval's two whole-block predictions.
        end_weight_fraction = nonzero_width * mean_execution_fraction
        return (
            log_discovery_mass + torch.log1p(-end_weight_fraction),
            log_discovery_mass + end_weight_fraction.log(),
        )

    def _compute_discovery_interval_terms(self, rate_times_width: Tensor) -> tuple[Tensor, Tensor]:
        """Compute the exponential terms used to integrate discovery within one execution interval.

        Args:
            rate_times_width: Discovery rate times the included interval width, z>=0.
        Returns:
            tuple: log((1-exp(-z))/z), used for interval probability mass; and 1/(1-exp(-z))-1/z, the mean fractional execution position inside that interval.
        """
        # Near zero, direct formulas subtract almost equal numbers and lose precision.
        # These series evaluate the same expressions; they do not change the DE model.
        use_series = rate_times_width < DE_EXPONENTIAL_SERIES_THRESHOLD
        # Explicit branches preserve the derivative at the switch; clamp can zero it at equality.
        small_rate_width = torch.where(use_series, rate_times_width, DE_EXPONENTIAL_SERIES_THRESHOLD)
        series_log_mass_ratio = (
            -small_rate_width / 2 + small_rate_width.square() / 24
            - small_rate_width.pow(4) / 2880 + small_rate_width.pow(6) / 181440
        )
        series_mean_execution_fraction = (
            0.5 + small_rate_width / 12 - small_rate_width.pow(3) / 720 + small_rate_width.pow(5) / 30240
        )
        # Away from zero, use the exact expressions. expm1 accurately computes exp(-z)-1.
        bounded_rate_width = torch.where(use_series, DE_EXPONENTIAL_SERIES_THRESHOLD, rate_times_width)
        interval_mass = -torch.expm1(-bounded_rate_width)
        log_mass_ratio = interval_mass.log() - bounded_rate_width.log()
        mean_execution_fraction = interval_mass.reciprocal() - bounded_rate_width.reciprocal()
        return (
            torch.where(use_series, series_log_mass_ratio, log_mass_ratio),
            torch.where(use_series, series_mean_execution_fraction, mean_execution_fraction),
        )
