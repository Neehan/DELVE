"""Append published trajectories to Parquet shards using fixed problem splits."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow.parquet as pq

from discovery_execution.audit.answer_grader import validate_grading_rule
from discovery_execution.outputs.parquet_reader import ParquetTrajectoryReader
from discovery_execution.outputs.models import Trajectory
from discovery_execution.processing.constants import MANIFEST_FILENAME, SPLITS, TRAJECTORIES_SUBDIRECTORY
from discovery_execution.processing.problem_splits import ProblemSplits
from discovery_execution.processing.storage import file_digest, read_manifest, write_json_atomic
from discovery_execution.processing.trajectory_shard_writer import TrajectoryShardWriter


class TrajectoryProcessor:
    """Append complete trajectories without changing existing histories or problem assignments.

    compile_trajectories verifies stored contents and adds unseen IDs. ProblemSplits owns the assignments; TrajectoryShardWriter buffers each split into bounded files.
    """

    def __init__(self, source: Path, destination: Path, solver_model: str, splits: ProblemSplits) -> None:
        """Inject published Parquet files, the processed destination, and fixed problem assignments."""
        self.source, self.destination = source, destination
        self.solver_model, self.splits = solver_model, splits

    def compile_trajectories(self, source_revision: str | None, seeds: tuple[int, ...] | None, arms: tuple[str, ...] | None) -> None:
        """Append unseen source trajectories; reject changed histories, references or split assignments.

        source_revision records the source snapshot. seeds/arms restrict the reader; None reads all. Existing shards remain unchanged, and publication happens only after every source row passes validation.
        """
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.splits.save_assignments()
        manifest = self._saved_manifest()
        saved = self._saved_trajectories(manifest)
        with TemporaryDirectory(dir=self.destination.parent) as temporary:
            staging = Path(temporary)
            writers = {split: TrajectoryShardWriter(staging / split / TRAJECTORIES_SUBDIRECTORY) for split in SPLITS}
            seen = set()
            for row in self._rows(seeds, arms):
                identity = row["trajectory_id"]
                if identity in seen:
                    raise ValueError(f"duplicate source trajectory: {identity}")
                seen.add(identity)
                if identity in saved:
                    if self._trajectory_digest(row) != saved[identity]:
                        raise ValueError(f"processed source trajectory changed: {identity}; rebuild the model output")
                    continue
                writers[row["split"]].append(row)
            if not seen:
                raise ValueError("no trajectories for selected model and seeds")
            additions = {f"{split}/{TRAJECTORIES_SUBDIRECTORY}/{name}": digest
                         for split, writer in writers.items() for name, digest in writer.finish().items()}
            if not additions:
                return
            for name in additions:
                destination = self.destination / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists() and file_digest(destination) != additions[name]:
                    raise ValueError(f"trajectory shard changed: {destination}")
                if not destination.exists():
                    (staging / name).rename(destination)
            manifest["trajectories"].update(additions)
            manifest["source_revision"] = source_revision
            write_json_atomic(self.destination / MANIFEST_FILENAME, manifest)

    def _saved_manifest(self) -> dict[str, Any]:
        """Read the existing manifest or initialize a new collection with the fixed split hash."""
        split_hash = file_digest(self.splits.path)
        if not self.destination.exists():
            return {"solver_model": self.solver_model, "source_revision": None,
                    "split_sha256": split_hash, "trajectories": {}}
        manifest = read_manifest(self.destination)
        if manifest["solver_model"] != self.solver_model or manifest["split_sha256"] != split_hash:
            raise ValueError("processed model or problem splits changed")
        return manifest

    def _saved_trajectories(self, manifest: dict[str, Any]) -> dict[str, str]:
        """Verify stored raw shards and return identity-to-content hashes, including frozen problem records."""
        saved = {}
        for name, digest in manifest["trajectories"].items():
            path = self.destination / name
            if file_digest(path) != digest:
                raise ValueError(f"processed trajectory shard changed: {path}")
            with pq.ParquetFile(path) as parquet:
                for batch in parquet.iter_batches():
                    for row in batch.to_pylist():
                        key, identity = row["problem_key"], row["trajectory_id"]
                        if row["problem"] != self.splits.problems[key].model_dump_json() or row["split"] != self.splits.assignments[key]:
                            raise ValueError(f"problem, reference or split changed: {key}; rebuild the model output")
                        if identity in saved:
                            raise ValueError(f"duplicate processed trajectory: {identity}")
                        saved[identity] = self._trajectory_digest(row)
        return saved

    def _trajectory_digest(self, row: dict[str, Any]) -> str:
        """Return a deterministic hash of the stored trajectory row, including its reference and audit."""
        return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()

    def _rows(self, seeds: tuple[int, ...] | None, arms: tuple[str, ...] | None) -> Iterator[dict[str, Any]]:
        """Yield rows for seeds and arms, assigning each problem to its saved split in one pass."""
        for trajectory in ParquetTrajectoryReader(self.source).iter_trajectories(self.solver_model, seeds, arms):
            metadata = json.loads(trajectory.metadata)
            key = f"{metadata['competition']}/{metadata['year']}/{metadata['problem_id']}"
            yield self._trajectory_row(trajectory, self.splits.assignments[key], key)

    def _trajectory_row(self, trajectory: Trajectory, split: str, key: str) -> dict[str, Any]:
        """Retain raw audit policy and conversation boundaries for downstream token reconstruction."""
        validate_grading_rule(json.loads(trajectory.audit), trajectory.trajectory_id)
        return {"trajectory_id": trajectory.trajectory_id, "problem_key": key, "split": split,
                "metadata": trajectory.metadata, "conversation": trajectory.state.model_dump_json(),
                "audit": trajectory.audit, "problem": self.splits.problems[key].model_dump_json()}
