"""Convolve continuous discovery times with an execution-correctness curve at each solver token."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from critic_only.constants import (
    DE_LOG_RATE_THRESHOLD,
    DE_SMALL_INTERVAL_THRESHOLD,
    INPUT_PREFIX_BLOCKS,
    VALUE_OUTPUT_SIZE,
)
from critic_only.models.base_critic import BaseCritic
from critic_only.models.models import CriticConfig


class DECritic(BaseCritic):
    """Predict V(r) = integral_0^r rate*exp(-rate*u)*epsilon(r-u) du.

    predict learns a positive discovery rate and execution probabilities at 0 through H blocks. Execution is linear between knots and may decrease after revisions. Oracle histories use epsilon(r) directly. Helpers integrate each linear segment analytically and return stable success/failure logits; BaseCritic owns encoding, loss and checkpoint storage.
    """

    execution_knots: Tensor
    checkpoint_offsets: Tensor

    def __init__(self, settings: CriticConfig) -> None:
        """Create the discovery-rate head and execution knots, including zero additional execution time.

        Args:
            settings: Shared MLP width and maximum solver horizon in blocks.
        Returns:
            None. Fixed knot and target offsets move with the model but are not checkpoint parameters.
        """
        super().__init__(settings)
        self.discovery = nn.Linear(
            settings.hidden_size, VALUE_OUTPUT_SIZE, dtype=torch.float32
        )
        self.execution = nn.Linear(
            settings.hidden_size, settings.horizon + 1, dtype=torch.float32
        )
        self.register_buffer(
            "execution_knots",
            torch.arange(settings.horizon, dtype=torch.float32),
            persistent=False,
        )
        targets = torch.arange(INPUT_PREFIX_BLOCKS + 1, settings.horizon + 1)
        self.register_buffer(
            "checkpoint_offsets", settings.horizon - targets, persistent=False
        )

    def predict(
        self, hidden: Tensor, oracle: Tensor, remaining_blocks: Tensor
    ) -> dict[str, Tensor]:
        """Evaluate the continuous convolution or oracle execution curve at each target's remaining time.

        Args:
            hidden: Shared MLP states [B,L,D], or [B,D] for endpoint-only calls.
            oracle: Solver-hint flags [B]; critic-only references are not interventions.
            remaining_blocks: Fractional time until H, aligned with hidden's leading dimensions.
        Returns:
            dict: FP32 logits [...,H-1] for the same absolute checkpoints used by PPOCritic.
        """
        discovery_logits = self.discovery(hidden).float()
        execution_logits = self.execution(hidden).float()
        target_budgets = remaining_blocks[..., None].float() - self.checkpoint_offsets
        unaided = self._convolve_execution(
            discovery_logits, execution_logits, target_budgets
        )
        execution = self._interpolate_execution(execution_logits, target_budgets)
        oracle_mask = oracle.reshape((-1,) + (1,) * (execution.ndim - 1))
        # A supplied strategy has no discovery delay; use its execution curve directly.
        return {"logits": torch.where(oracle_mask, execution, unaided)}

    def _interpolate_execution(
        self, execution_logits: Tensor, budgets: Tensor
    ) -> Tensor:
        """Interpolate execution probabilities, retaining finite logits even for extreme head outputs.

        Args:
            execution_logits: Logits at execution times 0 through H, [...,H+1].
            budgets: Target times [...,H-1], each within [0,H].
        Returns:
            Tensor: Execution-only logits [...,H-1]; no discovery parameters enter this curve.
        """
        lower = budgets.floor().long().clamp_max(self.settings.horizon - 1)
        fraction = budgets - lower
        left, right = execution_logits.gather(-1, lower), execution_logits.gather(
            -1, lower + 1
        )
        log_left, log_right = torch.log1p(-fraction), fraction.log()
        success = torch.logaddexp(
            log_left + F.logsigmoid(left), log_right + F.logsigmoid(right)
        )
        failure = torch.logaddexp(
            log_left + F.logsigmoid(-left), log_right + F.logsigmoid(-right)
        )
        return success - failure

    def _convolve_execution(
        self, discovery_logits: Tensor, execution_logits: Tensor, budgets: Tensor
    ) -> Tensor:
        """Integrate each execution segment against exponential discovery, including failure to discover.

        Args:
            discovery_logits: Unconstrained discovery scores [...,1]; rate = softplus(score).
            execution_logits: Execution logits at integer knots [...,H+1].
            budgets: Fractional remaining times [...,H-1].
        Returns:
            Tensor: Unaided success logits [...,H-1], without normalization conditional on discovery.
        """
        # log(softplus(x)) approaches x for negative x; avoid underflow before taking the log.
        log_rate = torch.where(
            discovery_logits < DE_LOG_RATE_THRESHOLD,
            discovery_logits,
            F.softplus(discovery_logits.clamp_min(DE_LOG_RATE_THRESHOLD)).log(),
        )
        rate = F.softplus(discovery_logits)
        log_left, log_right = self._discovery_weights(rate, log_rate, budgets)
        success = torch.cat(
            (
                log_left + F.logsigmoid(execution_logits[..., None, :-1]),
                log_right + F.logsigmoid(execution_logits[..., None, 1:]),
            ),
            dim=-1,
        ).logsumexp(-1)
        failure = torch.cat(
            (
                log_left + F.logsigmoid(-execution_logits[..., None, :-1]),
                log_right + F.logsigmoid(-execution_logits[..., None, 1:]),
            ),
            dim=-1,
        ).logsumexp(-1)
        # No discovery before r has probability exp(-rate*r) and contributes failure, not success.
        failure = torch.logaddexp(failure, -rate * budgets)
        return success - failure

    def _discovery_weights(
        self, rate: Tensor, log_rate: Tensor, budgets: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Integrate the two linear basis weights of each execution segment, entirely in log space.

        Args:
            rate, log_rate: Discovery rate and its stable logarithm, [...,1].
            budgets: Remaining execution/discovery time [...,H-1].
        Returns:
            tuple: Log weights [...,H-1,H] multiplying each segment's left and right execution probabilities.
        """
        width = (budgets[..., None] - self.execution_knots).clamp(0, 1)
        # Empty intervals get zero mass below; use a positive width while evaluating logarithms.
        safe_width = torch.where(width > 0, width, torch.ones_like(width))
        log_mass_ratio, mean_fraction = self._interval_moments(
            rate[..., None] * safe_width
        )
        delay = (budgets[..., None] - self.execution_knots - width).clamp_min(0)
        # Integral mass is exp(-rate*delay)*(1-exp(-rate*width)).
        log_mass = (
            -rate[..., None] * delay
            + log_rate[..., None]
            + safe_width.log()
            + log_mass_ratio
        )
        log_mass = log_mass.masked_fill(width == 0, -torch.inf)
        # The mean position within the clipped segment splits its mass between neighboring knots.
        right_fraction = safe_width * mean_fraction
        return log_mass + torch.log1p(-right_fraction), log_mass + right_fraction.log()

    def _interval_moments(self, rate_times_width: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate exponential segment mass and mean position without cancellation at small rates.

        Args:
            rate_times_width: Nonnegative dimensionless rate*interval-width tensor.
        Returns:
            tuple: log((1-exp(-z))/z) and 1/(1-exp(-z))-1/z, with their limits at z=0.
        """
        small = rate_times_width.clamp_max(DE_SMALL_INTERVAL_THRESHOLD)
        # Taylor limits: log mass ratio = -z/2 + z²/24 - z⁴/2880 + z⁶/181440.
        small_log_mass = (
            -small / 2
            + small.square() / 24
            - small.pow(4) / 2880
            + small.pow(6) / 181440
        )
        # Conditional mean within a unit interval = 1/2 + z/12 - z³/720 + z⁵/30240.
        small_mean = 0.5 + small / 12 - small.pow(3) / 720 + small.pow(5) / 30240
        safe = rate_times_width.clamp_min(DE_SMALL_INTERVAL_THRESHOLD)
        mass = -torch.expm1(-safe)
        regular_log_mass, regular_mean = (
            mass.log() - safe.log(),
            mass.reciprocal() - safe.reciprocal(),
        )
        use_series = rate_times_width < DE_SMALL_INTERVAL_THRESHOLD
        return torch.where(use_series, small_log_mass, regular_log_mass), torch.where(
            use_series, small_mean, regular_mean
        )
