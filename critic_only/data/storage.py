"""Save tokenized critic inputs as Parquet chunks and read them for all-token training."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from critic_only.constants import CRITIC_TARGET, CRITIC_SUBDIRECTORY, INPUT_CHUNK_ROWS, TOKENIZED_SUBDIRECTORY, TOKENIZER_SUBDIRECTORY
from critic_only.data.tokenizer import token_digest
from discovery_execution.processing.constants import MANIFEST_FILENAME, SPLITS
from discovery_execution.processing.storage import file_digest, load_parquet_splits, read_manifest, write_json_atomic, write_parquet_atomic


class CriticInputStorage:
    """Own the saved token inputs and tokenizer.

    save_inputs appends staged chunks by split; completed_trajectories identifies saved rows. read_chunk checks one chunk; load_splits opens partitions for training. load_tokenizer and load_metadata restore the saved tokenizer and settings.
    """

    def __init__(self, directory: Path) -> None:
        """Choose the processed model directory used for reading and writing.

        Args:
            directory: Model root containing manifest.json and split directories.

        Returns:
            None. Stores the root path without loading data.
        """
        self.directory = directory

    def load_metadata(self) -> dict[str, Any]:
        """Read model and token settings from manifest.json.

        Returns:
            dict[str, Any]: Model and prepared-input metadata.
        """
        manifest = read_manifest(self.directory)
        if manifest["tokenization"]["settings"].get("target") != CRITIC_TARGET:
            raise ValueError("critic input objective changed; remove the model output and rerun setup to rebuild")
        if manifest["tokenization"]["settings"]["checkpoint_interval_tokens"] <= 0:
            raise ValueError("invalid saved checkpoint interval")
        return manifest

    def save_inputs(self, encoded: Dataset, tokenizer: PreTrainedTokenizerBase, settings: dict[str, Any]) -> dict[str, str]:
        """Write new token chunks by split, retaining existing manifest entries for publication.

        Args:
            encoded: Tokenized examples with split assignments, both input versions, IDs, hashes, and labels.
            tokenizer: Tokenizer used to produce encoded, saved for padding and model loading later.
            settings: Pinned model revision, prompts, dimensions, and input limits.

        Returns:
            dict[str, str]: Model-relative chunk paths and checksums, also recorded in the completed tokenization section.
        """
        manifest = read_manifest(self.directory)
        checksums = dict(manifest["tokenization"]["shards"]) if "tokenization" in manifest else {}
        for split in SPLITS:
            partition = encoded.filter(lambda assignment: assignment == split, input_columns=["split"], load_from_cache_file=False).remove_columns("split")
            folder = self.directory / split / CRITIC_SUBDIRECTORY / TOKENIZED_SUBDIRECTORY
            folder.mkdir(parents=True, exist_ok=True)
            for chunk, start in enumerate(range(0, len(partition), INPUT_CHUNK_ROWS)):
                path = folder / f"part-{chunk:05d}.parquet"
                if path.exists():
                    raise FileExistsError(path)
                rows = partition.select(range(start, min(start + INPUT_CHUNK_ROWS, len(partition))))
                # HF embeds its transient dataset fingerprint in Arrow metadata; retain only the stable row schema.
                write_parquet_atomic(path, cast(pa.Table, rows.with_format("arrow")[:]).replace_schema_metadata(None))
                digest = file_digest(path)
                content_path = path.with_name(f"part-{chunk:05d}-{digest}.parquet")
                if str(content_path.relative_to(self.directory)) in checksums:
                    raise FileExistsError(content_path)
                path.rename(content_path)
                checksums[str(content_path.relative_to(self.directory))] = digest
        tokenizer.save_pretrained(self.directory / CRITIC_SUBDIRECTORY / TOKENIZER_SUBDIRECTORY)
        manifest["tokenization"] = {"settings": settings, "complete": True, "shards": checksums}
        write_json_atomic(self.directory / MANIFEST_FILENAME, manifest)
        return checksums

    def completed_trajectories(self) -> set[str]:
        """Return trajectory IDs with saved token inputs, verifying chunk hashes and rejecting duplicates."""
        manifest = read_manifest(self.directory)
        if "tokenization" not in manifest:
            return set()
        completed = set()
        for name, digest in manifest["tokenization"]["shards"].items():
            path = self.directory / name
            if file_digest(path) != digest:
                raise ValueError(f"token chunk changed: {path}")
            for branch in pq.read_table(path, columns=["branch"])["branch"].to_pylist():
                if branch["path"] in completed:
                    raise ValueError(f"duplicate processed trajectory: {branch['path']}")
                completed.add(branch["path"])
        return completed

    def read_chunk(self, name: str, digest: str) -> Dataset:
        """Read one token chunk and reject changed file contents or token sequences.

        Args:
            name: Model-relative token chunk path.
            digest: Expected file checksum from the tokenization manifest.

        Returns:
            Dataset: Ordered examples; changed file bytes or token hashes raise ValueError.
        """
        path = self.directory / name
        if file_digest(path) != digest:
            raise ValueError(f"token chunk changed: {path}")
        dataset = Dataset.from_parquet(str(path))
        for row in cast(Iterable[dict[str, Any]], dataset):
            for column, hash_column in (("input_ids", "input_hash"), ("privileged_input_ids", "privileged_input_hash")):
                if row[column] is not None and token_digest(row[column]) != row[hash_column]:
                    raise ValueError(f"cached token IDs changed: {row['prefix_id']}")
        return dataset

    def load_splits(self, splits: tuple[str, ...], section: dict[str, Any]) -> DatasetDict:
        """Open the requested token splits using memory-mapped Hugging Face datasets.

        Args:
            splits: Requested train, validation, or test partitions.
            section: Completed tokenization section from this collection's manifest.

        Returns:
            DatasetDict: Verified token datasets for the requested partitions.
        """
        return load_parquet_splits(self.directory, splits, section, False)

    def load_tokenizer(self) -> PreTrainedTokenizerBase:
        """Restore the tokenizer saved beside the prepared input chunks.

        Returns:
            PreTrainedTokenizerBase: Matching tokenizer with right padding for critic batches.
        """
        return AutoTokenizer.from_pretrained(self.directory / CRITIC_SUBDIRECTORY / TOKENIZER_SUBDIRECTORY, padding_side="right")
