"""Canonical Parquet shard I/O for NeuralFoil training data."""

import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from training.training_data.schema import DATASET_SCHEMA

DEFAULT_SHARDS_DIR = Path(__file__).parent / "shards"
DEFAULT_ROWS_PER_SHARD = 20_000


class ShardWriter:
    """Buffer canonical nested rows and atomically publish Parquet shards."""

    def __init__(
        self,
        directory: Path | str,
        prefix: str = "data",
        rows_per_shard: int = DEFAULT_ROWS_PER_SHARD,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.rows_per_shard = rows_per_shard
        self._uid = uuid.uuid4().hex
        self._shard_counter = 0
        self._rows: list[dict[str, Any]] = []

    def append(self, row: dict[str, Any]) -> None:
        _validate_keys(row, DATASET_SCHEMA)
        self._rows.append(_to_python(row))
        if len(self._rows) >= self.rows_per_shard:
            self.flush()

    def flush(self) -> Path | None:
        """Write buffered rows to a new shard, or return ``None`` when empty."""
        if not self._rows:
            return None

        frame = pl.from_dicts(self._rows, schema=DATASET_SCHEMA)
        path = self.directory / f"{self.prefix}-{self._uid}-{self._shard_counter:05d}.parquet"
        in_progress_path = path.with_suffix(".parquet.inprogress")
        frame.write_parquet(in_progress_path, compression="zstd")
        in_progress_path.replace(path)

        self._shard_counter += 1
        self._rows.clear()
        return path

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.flush()


def scan_dataset(directory: Path | str, prefix: str = "data") -> pl.LazyFrame:
    """Lazily scan a directory of canonical Parquet shards."""
    shards = sorted(Path(directory).glob(f"{prefix}*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No dataset shards matching {Path(directory) / prefix}*.parquet.")
    return pl.scan_parquet(shards, glob=False)


def _validate_keys(
    value: Mapping[str, Any],
    schema: Mapping[str, pl.DataType],
    path: tuple[str, ...] = (),
) -> None:
    unknown = value.keys() - schema.keys()
    if unknown:
        location = ".".join(path) or "<root>"
        raise ValueError(
            f"Row contains fields outside the dataset schema at {location}: {sorted(unknown)}"
        )
    for key, child in value.items():
        dtype = schema[key]
        if isinstance(dtype, pl.Struct) and child is not None:
            if not isinstance(child, Mapping):
                raise TypeError(f"{'.'.join((*path, key))} must be a mapping or None")
            _validate_keys(child, dtype.to_schema(), (*path, key))


def _to_python(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_python(child) for key, child in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
