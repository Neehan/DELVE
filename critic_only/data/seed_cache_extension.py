"""Append newly prepared seeds to a shared cache without rewriting existing inputs or problem splits."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from critic_only.constants import CRITIC_SUBDIRECTORY, TOKENIZER_SUBDIRECTORY
from discovery_execution.processing.constants import MANIFEST_FILENAME, SPLIT_FILENAME
from discovery_execution.processing.storage import file_digest, read_manifest, write_json_atomic, write_parquet_atomic


class SeedCacheExtension:
    """Publish a separately prepared seed collection after checking its settings, problems and files.

    publish retains old raw/token shards and merges the small checkpoint table. The manifest is replaced last; failed preparation never changes the shared cache. Stop training before extending its input signature.
    """

    def __init__(self, directory: Path) -> None:
        """Store directory, the existing shared model cache; read its current manifest."""
        self.directory = directory
        self.original = read_manifest(directory)

    def publish(self, prepared: Path) -> None:
        """Append prepared seeds after validation; preserve old token bytes and source provenance.

        Args:
            prepared: Temporary model cache containing only new seeds and the same tokenizer/settings.

        Returns:
            None. Publishes a combined manifest and removes only its superseded checkpoint table.
        """
        addition = read_manifest(prepared)
        seeds = self._validate_extension(prepared, addition)
        combined = deepcopy(self.original)
        moves: dict[Path, Path] = {}
        for section, old_files, new_files in (
            ("trajectories", combined["trajectories"], addition["trajectories"]),
            ("tokens", combined["tokenization"]["shards"], addition["tokenization"]["shards"]),
        ):
            for name, digest in new_files.items():
                path = Path(name)
                # Raw shard names use counters; a content suffix prevents collisions with old counters.
                destination = path.with_name(f"{path.stem}-{digest}{path.suffix}") if section == "trajectories" else path
                if str(destination) in old_files or (self.directory / destination).exists():
                    raise FileExistsError(self.directory / destination)
                old_files[str(destination)] = digest
                moves[prepared / name] = self.directory / destination
        checkpoint = self._merge_checkpoints(prepared, addition)
        moves[checkpoint] = self.directory / checkpoint.name
        combined["analysis_checkpoints"].update(path=checkpoint.name, sha256=file_digest(checkpoint), trajectory_seeds=seeds)
        combined["tokenization"]["settings"]["trajectory_seeds"] = seeds
        combined.setdefault("seed_extensions", []).append({"source_revision": addition["source_revision"],
            "trajectory_seeds": addition["tokenization"]["settings"]["trajectory_seeds"]})
        if read_manifest(self.directory) != self.original:
            raise ValueError("cache changed while preparing additional seeds")
        for source, destination in moves.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
        write_json_atomic(self.directory / MANIFEST_FILENAME, combined)
        (self.directory / self.original["analysis_checkpoints"]["path"]).unlink()

    def _validate_extension(self, prepared: Path, addition: dict[str, Any]) -> list[int]:
        """Check prepared against the original cache and return their disjoint seed union."""
        old_settings = dict(self.original["tokenization"]["settings"])
        new_settings = dict(addition["tokenization"]["settings"])
        old_seeds, new_seeds = set(old_settings.pop("trajectory_seeds")), set(new_settings.pop("trajectory_seeds"))
        if not new_seeds or old_seeds & new_seeds:
            raise ValueError("extension must contain only previously uncached seeds")
        if old_settings != new_settings or self.original["split_sha256"] != addition["split_sha256"]:
            raise ValueError("extension must preserve tokenization settings and problem splits")
        if file_digest(self.directory.parent / SPLIT_FILENAME) != self.original["split_sha256"]:
            raise ValueError("saved problem splits changed")
        for root, manifest in ((self.directory, self.original), (prepared, addition)):
            if not manifest["tokenization"]["complete"]:
                raise ValueError("cannot extend an incomplete token cache")
            files = {**manifest["trajectories"], **manifest["tokenization"]["shards"],
                     manifest["analysis_checkpoints"]["path"]: manifest["analysis_checkpoints"]["sha256"]}
            for name, digest in files.items():
                if Path(name).is_absolute() or ".." in Path(name).parts or file_digest(root / name) != digest:
                    raise ValueError(f"invalid extension file: {name}")
        tokenizer = Path(CRITIC_SUBDIRECTORY) / TOKENIZER_SUBDIRECTORY
        for path in (prepared / tokenizer).iterdir():
            if file_digest(path) != file_digest(self.directory / tokenizer / path.name):
                raise ValueError("extension tokenizer differs from the saved tokenizer")
        original_problems = self._problem_records(self.directory, self.original)
        for key, problem in self._problem_records(prepared, addition).items():
            if key not in original_problems or original_problems[key] != problem:
                raise ValueError(f"extension problem or reference solution changed: {key}")
        self._validate_seed_coverage(prepared, addition, new_seeds)
        return sorted(old_seeds | new_seeds)

    def _validate_seed_coverage(self, prepared: Path, addition: dict[str, Any], seeds: set[int]) -> None:
        """Require every new seed for each cached problem/condition; never publish a partially filled seed range."""
        groups = set()
        for name in self.original["tokenization"]["shards"]:
            rows = pq.read_table(self.directory / name, columns=["problem_key", "oracle"]).to_pylist()
            groups.update((row["problem_key"], row["oracle"]) for row in rows)
        expected = {(key, oracle, seed) for key, oracle in groups for seed in seeds}
        actual = set()
        for name in addition["tokenization"]["shards"]:
            rows = pq.read_table(prepared / name, columns=["problem_key", "oracle", "branch"]).to_pylist()
            for row in rows:
                identity = (row["problem_key"], row["oracle"], row["branch"]["seed"])
                if identity not in expected or identity in actual:
                    raise ValueError(f"unexpected or duplicate extension trajectory: {identity}")
                actual.add(identity)
        if missing := expected - actual:
            raise ValueError(f"extension lacks {len(missing)} trajectories; first: {min(missing)}")

    def _problem_records(self, root: Path, manifest: dict[str, Any]) -> dict[str, str]:
        """Return frozen problem JSON by identity from root's raw shards; reject inconsistent copies."""
        problems: dict[str, str] = {}
        for name in manifest["trajectories"]:
            for row in pq.read_table(root / name, columns=["problem_key", "problem"]).to_pylist():
                key, problem = row["problem_key"], row["problem"]
                if key in problems and problems[key] != problem:
                    raise ValueError(f"inconsistent frozen problem: {key}")
                problems[key] = problem
        return problems

    def _merge_checkpoints(self, prepared: Path, addition: dict[str, Any]) -> Path:
        """Return a staged checkpoint table combining both caches; reject repeated trajectory identities."""
        tables = [pq.read_table(root / manifest["analysis_checkpoints"]["path"])
                  for root, manifest in ((self.directory, self.original), (prepared, addition))]
        combined = pa.concat_tables(tables)
        identities = combined["trajectory_id"].to_pylist()
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate trajectories in seed extension")
        path = prepared / "combined-checkpoints.parquet"
        write_parquet_atomic(path, combined)
        destination = path.with_name(f"checkpoints-{file_digest(path)}.parquet")
        if (self.directory / destination.name).exists():
            raise FileExistsError(self.directory / destination.name)
        path.rename(destination)
        return destination
