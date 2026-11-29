"""Select complete seed cohorts without letting additional cached trajectories change a run."""

from collections.abc import Sequence

from datasets import Dataset

from critic_only.constants import TRAJECTORY_SEEDS


def validate_seeds(seeds: Sequence[int]) -> list[int]:
    """Return sorted seeds; reject empty, negative or duplicate sampling-seed selections."""
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    return sorted(seeds)


def select_seed_cohort(dataset: Dataset, unaided_seeds: Sequence[int], oracle_seeds: Sequence[int],
                       oracle_problems: set[str]) -> Dataset:
    """Return rows in their original order after checking each requested problem/condition/seed.

    Args:
        dataset: Already problem-selected inputs; every problem must have all unaided_seeds.
        unaided_seeds: Unaided sampling seeds to retain.
        oracle_seeds: Oracle seeds required for each problem in oracle_problems.
        oracle_problems: Problems receiving oracle supervision; empty for PPO or evaluation.

    Returns:
        Dataset: Complete requested cohort. Missing or duplicate identities raise before training.
    """
    unaided = validate_seeds(unaided_seeds)
    oracle = validate_seeds(oracle_seeds)
    identities = dataset.select_columns(["problem_key", "oracle", "branch"])
    problems = set(identities["problem_key"])
    if not problems or not oracle_problems <= problems:
        raise ValueError("seed selection requires existing problem identities")
    expected = {(key, False, seed) for key in problems for seed in unaided}
    expected.update((key, True, seed) for key in oracle_problems for seed in oracle)
    seen, indices = set(), []
    rows = zip(identities["problem_key"], identities["oracle"], identities["branch"])
    for index, (key, injected, branch) in enumerate(rows):
        identity = (key, injected, branch["seed"])
        if identity not in expected:
            continue
        if identity in seen:
            raise ValueError(f"duplicate requested trajectory: {identity}")
        seen.add(identity)
        indices.append(index)
    if missing := expected - seen:
        raise ValueError(f"missing {len(missing)} requested trajectories; first: {min(missing)}")
    return dataset.select(indices)


def select_evaluation_seeds(dataset: Dataset) -> Dataset:
    """Return unaided seeds 0–7 for every evaluation problem, independent of training overrides."""
    return select_seed_cohort(dataset, TRAJECTORY_SEEDS, TRAJECTORY_SEEDS, set())
