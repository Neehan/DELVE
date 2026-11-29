"""Check that cache extensions publish only complete compatible inputs and preserve old files on failure."""

import argparse
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from critic_only.cli.setup import configure_cached_seeds
from critic_only.data.seed_cache_extension import SeedCacheExtension
from discovery_execution.processing.storage import file_digest, read_manifest, write_json_atomic, write_parquet_atomic


def prepared_cache(root: Path, seed: int) -> dict[str, Any]:
    """Write a minimal complete cache for one problem/condition and return its manifest."""
    root.mkdir()
    splits = root.parent / "splits.parquet"
    if not splits.exists():
        splits.write_text("same split")
    raw = root / "train/trajectories/part-00000.parquet"
    write_parquet_atomic(raw, pa.Table.from_pylist([{"problem_key": "p", "problem": "frozen problem"}]))
    tokens = root / f"train/critic_only/tokenized/seed-{seed}.parquet"
    write_parquet_atomic(tokens, pa.Table.from_pylist([{"problem_key": "p", "oracle": False,
        "prefix_id": f"p/{seed}", "branch": {"seed": seed}}]))
    checkpoints = root / f"checkpoints-{seed}.parquet"
    write_parquet_atomic(checkpoints, pa.Table.from_pylist([{"trajectory_id": f"p/{seed}", "grades": [0, 1]}]))
    tokenizer = root / "critic_only/tokenizer"
    tokenizer.mkdir(parents=True)
    (tokenizer / "tokenizer.json").write_text("same tokenizer")
    manifest = {"split_sha256": file_digest(splits), "source_revision": f"source-{seed}",
        "trajectories": {str(raw.relative_to(root)): file_digest(raw)},
        "tokenization": {"complete": True, "settings": {"trajectory_seeds": [seed], "prompt": "fixed"},
                         "shards": {str(tokens.relative_to(root)): file_digest(tokens)}},
        "analysis_checkpoints": {"path": checkpoints.name, "sha256": file_digest(checkpoints)}}
    write_json_atomic(root / "manifest.json", manifest)
    return manifest


def file_contents(root: Path) -> dict[str, bytes]:
    """Return all relative paths and bytes for verifying that a failed extension made no changes."""
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_extend_preserves_existing_shards_and_source(tmp_path: Path) -> None:
    """Append token/raw shards and checkpoint rows without overwriting original inputs or provenance."""
    root, staged = tmp_path / "cache", tmp_path / "addition"
    old = prepared_cache(root, 0)
    prepared_cache(staged, 1)
    SeedCacheExtension(root).publish(staged)
    combined = read_manifest(root)
    for name, digest in {**old["trajectories"], **old["tokenization"]["shards"]}.items():
        assert file_digest(root / name) == digest
    assert combined["source_revision"] == old["source_revision"]
    assert combined["seed_extensions"] == [{"source_revision": "source-1", "trajectory_seeds": [1]}]
    assert combined["tokenization"]["settings"]["trajectory_seeds"] == [0, 1]
    assert len(combined["trajectories"]) == len(combined["tokenization"]["shards"]) == 2
    assert pq.read_table(root / combined["analysis_checkpoints"]["path"])["trajectory_id"].to_pylist() == ["p/0", "p/1"]
    assert not (root / old["analysis_checkpoints"]["path"]).exists()


@pytest.mark.parametrize("damage", ["prompt", "split", "tokenizer", "old_hash", "new_hash", "problem",
                                    "overlapping_seeds", "incomplete", "missing_seed", "concurrent_change"])
def test_failed_extension_leaves_original_cache_unchanged(tmp_path: Path, damage: str) -> None:
    """Reject each incompatible extension before moving files or publishing a new shared manifest."""
    root, staged = tmp_path / "cache", tmp_path / "addition"
    old = prepared_cache(root, 0)
    new = prepared_cache(staged, 1)
    publisher = SeedCacheExtension(root)
    if damage == "prompt":
        new["tokenization"]["settings"]["prompt"] = "changed"
    elif damage == "split":
        new["split_sha256"] = "changed"
    elif damage == "tokenizer":
        (staged / "critic_only/tokenizer/tokenizer.json").write_text("changed")
    elif damage == "old_hash":
        (root / next(iter(old["tokenization"]["shards"]))).write_text("changed")
    elif damage == "new_hash":
        (staged / next(iter(new["tokenization"]["shards"]))).write_text("changed")
    elif damage == "problem":
        name = next(iter(new["trajectories"]))
        write_parquet_atomic(staged / name, pa.Table.from_pylist([{"problem_key": "p", "problem": "changed solution"}]))
        new["trajectories"][name] = file_digest(staged / name)
    elif damage == "overlapping_seeds":
        new["tokenization"]["settings"]["trajectory_seeds"] = [0, 1]
    elif damage == "incomplete":
        new["tokenization"]["complete"] = False
    elif damage == "missing_seed":
        new["tokenization"]["settings"]["trajectory_seeds"] = [1, 2]
    else:
        write_json_atomic(root / "manifest.json", {**old, "another_writer": True})
    write_json_atomic(staged / "manifest.json", new)
    before = file_contents(root)
    with pytest.raises(ValueError):
        publisher.publish(staged)
    assert file_contents(root) == before


@pytest.mark.parametrize("requested", [None, [0], [1], [0, 0], [-1, 0]])
def test_extension_seed_errors_fail_before_preparation(tmp_path: Path, requested: list[int] | None) -> None:
    """Extension must explicitly add seeds without removing old ones; no source/model is loaded here."""
    root = tmp_path / "model"
    prepared_cache(root, 0)
    args = argparse.Namespace(destination=tmp_path, solver_model="model", reprocess=False,
                              extend_seeds=True, trajectory_seeds=requested)
    before = file_contents(root)
    with pytest.raises(ValueError):
        configure_cached_seeds(args)
    assert file_contents(root) == before


def test_reprocess_preserves_enlarged_seed_selection(tmp_path: Path) -> None:
    """The setup default cannot shrink an already extended cache when --reprocess is used."""
    root = tmp_path / "model"
    manifest = prepared_cache(root, 0)
    manifest["tokenization"]["settings"]["trajectory_seeds"] = list(range(16))
    write_json_atomic(root / "manifest.json", manifest)
    args = argparse.Namespace(destination=tmp_path, solver_model="model", reprocess=True,
                              extend_seeds=False, trajectory_seeds=None)
    configure_cached_seeds(args)
    assert args.trajectory_seeds == list(range(16))
    args.trajectory_seeds = list(range(8))
    with pytest.raises(ValueError, match="retains cached seeds"):
        configure_cached_seeds(args)
