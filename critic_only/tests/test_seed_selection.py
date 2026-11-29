"""Check default and overridden cohorts against enlarged, incomplete and duplicate token caches."""

import argparse
from typing import Any

import pytest
from datasets import Dataset, DatasetDict

from critic_only.cli import train
from critic_only.constants import TRAJECTORY_SEEDS
from critic_only.data.seed_selection import select_evaluation_seeds, select_seed_cohort, validate_seeds


def cached_rows() -> list[dict[str, Any]]:
    """Return two problems with sixteen distinct seeds per condition and recognizable labels."""
    return [{"problem_key": key, "oracle": oracle, "branch": {"seed": seed},
             "prefix_id": f"{key}/{oracle}/{seed}", "labels": [seed % 2]}
            for key in ("a", "b") for oracle in (False, True) for seed in range(16)]


def training_options(variant: str, seeds: list[int]) -> argparse.Namespace:
    """Return seed-selection settings with full oracle coverage and no problem subsampling."""
    return argparse.Namespace(variant=variant, unaided_seeds=seeds, oracle_seeds=list(TRAJECTORY_SEEDS),
                              training_problem_fraction=1.0, oracle_supervision_fraction=1.0)


@pytest.mark.parametrize("variant", ["ppo-critic", "ppo-oracle-critic", "de-critic", "de-residual-critic"])
def test_cached_extra_seeds_do_not_change_default_runs(variant: str) -> None:
    """Training and validation retain exactly their old IDs, labels and order when the cache expands."""
    old = Dataset.from_list([row for row in cached_rows() if row["branch"]["seed"] in TRAJECTORY_SEEDS])
    expanded = Dataset.from_list(cached_rows())
    small, large = DatasetDict({"train": old, "validation": old}), DatasetDict({"train": expanded, "validation": expanded})
    args = training_options(variant, list(TRAJECTORY_SEEDS))
    train.select_training_splits(small, args)
    train.select_training_splits(large, args)
    assert large["train"].to_list() == small["train"].to_list()
    assert large["validation"].to_list() == small["validation"].to_list()
    assert large["validation"].to_list() == select_evaluation_seeds(expanded).to_list()


def test_sixteen_unaided_matches_eight_plus_eight() -> None:
    """The paired comparison has equal training counts and exactly identical unaided validation inputs."""
    cached = Dataset.from_list(cached_rows())
    ppo, oracle = DatasetDict({"train": cached, "validation": cached}), DatasetDict({"train": cached, "validation": cached})
    train.select_training_splits(ppo, training_options("ppo-critic", list(range(16))))
    train.select_training_splits(oracle, training_options("ppo-oracle-critic", list(TRAJECTORY_SEEDS)))
    assert len(ppo["train"]) == len(oracle["train"]) == 32
    assert not any(ppo["train"]["oracle"])
    assert sum(oracle["train"]["oracle"]) == 16
    assert ppo["validation"].to_list() == oracle["validation"].to_list()
    assert {row["branch"]["seed"] for row in ppo["validation"].to_list()} == set(TRAJECTORY_SEEDS)


@pytest.mark.parametrize("damage", ["missing_seed", "missing_oracle", "duplicate"])
def test_incomplete_requested_cohorts_fail(damage: str) -> None:
    """Reject holes and duplicate identities instead of silently changing the experiment's counts."""
    rows = cached_rows()
    if damage == "missing_seed":
        rows = [row for row in rows if row["prefix_id"] != "a/False/15"]
    elif damage == "missing_oracle":
        rows = [row for row in rows if not (row["problem_key"] == "a" and row["oracle"])]
    else:
        rows.append({**rows[0], "prefix_id": "different-id-same-trajectory"})
    with pytest.raises(ValueError, match="missing|duplicate"):
        select_seed_cohort(Dataset.from_list(rows), list(range(16)), TRAJECTORY_SEEDS, {"a", "b"})


def test_absent_unrequested_oracle_seeds_are_allowed() -> None:
    """PPO needs no oracle histories; incomplete later oracle seeds cannot affect default OraclePPO."""
    rows = [row for row in cached_rows() if not row["oracle"] or row["branch"]["seed"] < 8]
    assert len(select_seed_cohort(Dataset.from_list(rows), range(16), TRAJECTORY_SEEDS, set())) == 32
    assert len(select_seed_cohort(Dataset.from_list(rows), TRAJECTORY_SEEDS, TRAJECTORY_SEEDS, {"a", "b"})) == 32


@pytest.mark.parametrize("seeds", [[], [-1], [0, 0]])
def test_invalid_seed_lists_fail(seeds: list[int]) -> None:
    """Reject malformed seed lists rather than dropping duplicates or negative entries."""
    with pytest.raises(ValueError, match="distinct nonnegative"):
        validate_seeds(seeds)


def test_cli_defaults_and_training_only_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record explicit seed overrides separately from the optimizer's random seed."""
    monkeypatch.setattr("sys.argv", ["train", "--data", "unused"])
    defaults = train.parse_arguments()
    assert defaults.unaided_seeds == defaults.oracle_seeds == list(TRAJECTORY_SEEDS)
    monkeypatch.setattr("sys.argv", ["train", "--data", "unused", "--unaided-seeds", *map(str, range(16))])
    overridden = train.parse_arguments()
    assert overridden.unaided_seeds == list(range(16))
    assert overridden.oracle_seeds == list(TRAJECTORY_SEEDS)
    assert overridden.seed == defaults.seed
