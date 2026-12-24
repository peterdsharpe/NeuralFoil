"""Tests for canonical Parquet shard I/O."""

import numpy as np
import polars as pl
import pytest

from neuralfoil import _spec
from tests.fixtures.common import random_row
from training.training_data import schema, shards


def _row(rng: np.random.Generator, stratum: str = "synthetic") -> dict:
    return {
        **random_row(rng),
        "metadata": {"case_id": rng.bytes(16).hex(), "stratum": stratum},
    }


def test_shard_writer_roundtrip_rotation_and_schema(tmp_path):
    rng = np.random.default_rng(0)
    rows = [_row(rng) for _ in range(25)]
    with shards.ShardWriter(tmp_path, rows_per_shard=10) as writer:
        for row in rows:
            writer.append(row)

    paths = sorted(tmp_path.glob("data*.parquet"))
    assert [pl.scan_parquet(path).select(pl.len()).collect().item() for path in paths] == [
        10,
        10,
        5,
    ]
    for path in paths:
        assert pl.read_parquet_schema(path) == pl.Schema(schema.DATASET_SCHEMA)

    frame = shards.scan_dataset(tmp_path).collect()
    assert len(frame) == len(rows)
    for expected, actual in zip(rows, frame.iter_rows(named=True), strict=True):
        for field in (*_spec.SCHEMA.inputs, *_spec.SCHEMA.outputs):
            root = "inputs" if field in _spec.SCHEMA.inputs else "outputs"
            assert _spec.get_key_path(actual[root], field.key_path) == pytest.approx(
                _spec.get_key_path(expected[root], field.key_path)
            )
        assert actual["metadata"] == expected["metadata"]


def test_raw_list_columns_roundtrip_and_default_to_null(tmp_path):
    rng = np.random.default_rng(1)
    values = rng.standard_normal(50).astype(np.float32)
    with shards.ShardWriter(tmp_path) as writer:
        writer.append(
            {
                **_row(rng),
                "raw_xfoil": {
                    "Cpmin": -1.5,
                    "boundary_layer": {"x": values},
                },
            }
        )
        writer.append(_row(rng))

    frame = shards.scan_dataset(tmp_path).collect()
    raw = frame["raw_xfoil"]
    bl_x = raw.struct.field("boundary_layer").struct.field("x")
    np.testing.assert_array_equal(bl_x[0].to_numpy(), values)
    assert bl_x[1] is None
    assert raw.struct.field("Cpmin").to_list() == [-1.5, None]


def test_unknown_columns_are_rejected(tmp_path):
    with (
        shards.ShardWriter(tmp_path) as writer,
        pytest.raises(ValueError, match="outside the dataset schema"),
    ):
        writer.append({"surprise": 1})

    with (
        shards.ShardWriter(tmp_path) as writer,
        pytest.raises(ValueError, match="outputs"),
    ):
        writer.append({"outputs": {"surprise": 1}})


def test_scan_dataset_requires_parquet_shards(tmp_path):
    with pytest.raises(FileNotFoundError):
        shards.scan_dataset(tmp_path)
