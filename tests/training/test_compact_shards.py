"""Test transactional shard compaction and crash recovery."""

import numpy as np
import polars as pl
import pytest

from tests.fixtures.common import random_row
from training.training_data import compact_shards as compact
from training.training_data import shards as shards_module


def _write_small_shards(tmp_path, n_shards, rows_per_shard, with_extras):
    rng = np.random.default_rng(0)
    for s in range(n_shards):
        with shards_module.ShardWriter(tmp_path, rows_per_shard=10**9) as writer:
            for i in range(rows_per_shard):
                extras = (
                    {
                        "raw_xfoil": {
                            "boundary_layer": {"x": rng.standard_normal(50).astype(np.float32)}
                        }
                    }
                    if with_extras and s % 2 == 0
                    else None
                )
                writer.append(
                    {
                        **random_row(rng),
                        **(extras or {}),
                        "metadata": {"stratum": f"s{s}", "case_id": f"{s}-{i}"},
                    }
                )


def _sorted_dataset(path):
    return (
        shards_module.scan_dataset(path)
        .with_columns(pl.col("metadata").struct.field("case_id").alias("case_id"))
        .collect()
        .sort("case_id")
    )


def test_compaction_preserves_rows_and_respects_target(tmp_path):
    tmp_path = tmp_path / "a [1] b%20c"
    _write_small_shards(tmp_path, n_shards=8, rows_per_shard=40, with_extras=True)
    before = _sorted_dataset(tmp_path)
    before_schema = before.schema
    n_files_before = len(list(tmp_path.glob("data*.parquet")))
    assert n_files_before == 8

    shard_bytes = sum(f.stat().st_size for f in tmp_path.glob("data*.parquet"))
    target = shard_bytes // 2  # force ~2 compacted outputs
    compact.main(compact.Config(directory=tmp_path, target_bytes=target, min_bytes=target))

    files_after = list(tmp_path.glob("data*.parquet"))
    assert len(files_after) < n_files_before
    assert not list(tmp_path.glob(".compacting-*"))  # claims cleaned up
    assert not list(tmp_path.glob("*.inprogress"))

    after = _sorted_dataset(tmp_path)
    assert len(after) == len(before)
    assert dict(after.schema) == dict(before_schema)  # column order is not schema
    assert after["case_id"].to_list() == before["case_id"].to_list()
    after_bl_x = after["raw_xfoil"].struct.field("boundary_layer").struct.field("x")
    before_bl_x = before["raw_xfoil"].struct.field("boundary_layer").struct.field("x")
    assert after_bl_x.null_count() == before_bl_x.null_count()


def test_minimum_above_target_is_rejected(tmp_path):
    """Such settings would rewrite one finished shard forever."""
    with pytest.raises(ValueError, match="min_bytes"):
        compact.main(compact.Config(directory=tmp_path, target_bytes=1_000, min_bytes=2_000))


def test_recovery_removes_a_half_created_transaction(tmp_path):
    (tmp_path / ".compacting-abandoned").mkdir()
    compact.recover_stale_transactions(tmp_path, max_age_s=-1)
    assert not list(tmp_path.glob(".compacting-*"))


def test_compaction_leaves_subtarget_remainder_alone(tmp_path):
    _write_small_shards(tmp_path, n_shards=2, rows_per_shard=10, with_extras=False)
    compact.main(compact.Config(directory=tmp_path, target_bytes=10**12, min_bytes=10**12))
    assert len(list(tmp_path.glob("data*.parquet"))) == 2  # nothing merged


def test_compaction_tolerates_vanishing_candidate(tmp_path):
    """Skip a candidate atomically claimed between glob and stat."""
    _write_small_shards(tmp_path, n_shards=8, rows_per_shard=40, with_extras=False)
    real_files = list(tmp_path.glob("data*.parquet"))
    target = sum(f.stat().st_size for f in real_files) // 2  # force compaction

    (tmp_path / "data-ghost.parquet").symlink_to(tmp_path / "gone")

    compact.main(compact.Config(directory=tmp_path, target_bytes=target, min_bytes=target))

    assert len([f for f in tmp_path.glob("data*.parquet") if f.is_file()]) < len(real_files)
    assert (tmp_path / "data-ghost.parquet").is_symlink()

    (tmp_path / "data-ghost.parquet").unlink()
    after = shards_module.scan_dataset(tmp_path).collect()
    assert len(after) == 8 * 40


@pytest.mark.parametrize("killed", [False, True])
def test_uncommitted_compaction_returns_inputs_without_duplicates(tmp_path, monkeypatch, killed):
    """An error or Ctrl+C returns them at once; after a kill, the next run does."""
    _write_small_shards(tmp_path, n_shards=8, rows_per_shard=20, with_extras=True)
    before = _sorted_dataset(tmp_path)
    shard_bytes = sum(path.stat().st_size for path in tmp_path.glob("data*.parquet"))
    config = compact.Config(
        directory=tmp_path,
        target_bytes=shard_bytes // 2,
        min_bytes=shard_bytes // 2,
        stale_after_s=0,
    )

    def crash_before_commit(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(compact, "_write_commit_manifest", crash_before_commit)
        if killed:
            patch.setattr(compact, "_release_uncommitted_transaction", lambda *args: None)
        with pytest.raises(KeyboardInterrupt):
            compact.main(config)
    assert bool(list(tmp_path.glob(".compacting-*"))) == killed
    if not killed:
        assert _sorted_dataset(tmp_path)["case_id"].to_list() == before["case_id"].to_list()

    compact.main(config)

    after = _sorted_dataset(tmp_path)
    assert after["case_id"].to_list() == before["case_id"].to_list()
    assert not list(tmp_path.glob(".compacting-*"))


@pytest.mark.parametrize("step", ["_validate_output", "_delete_claimed_inputs"])
@pytest.mark.parametrize("killed", [False, True])
def test_committed_compaction_is_finished_without_duplicates(tmp_path, monkeypatch, killed, step):
    """An error or Ctrl+C after the commit finishes it at once; after a kill, recovery does."""
    _write_small_shards(tmp_path, n_shards=8, rows_per_shard=20, with_extras=True)
    before = _sorted_dataset(tmp_path)
    shard_bytes = sum(path.stat().st_size for path in tmp_path.glob("data*.parquet"))
    config = compact.Config(
        directory=tmp_path,
        target_bytes=shard_bytes // 2,
        min_bytes=shard_bytes // 2,
    )

    original = getattr(compact, step)
    crashed = False

    def crash_after_commit(*args, **kwargs):
        nonlocal crashed
        committed = list(tmp_path.glob(".compacting-*/COMMIT.json"))
        if committed and (killed or not crashed):
            crashed = True
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(compact, step, crash_after_commit)
        with pytest.raises(KeyboardInterrupt):
            compact.main(config)
    assert bool(list(tmp_path.glob(".compacting-*"))) == killed
    if killed:
        compact.recover_stale_transactions(tmp_path, max_age_s=-1)
    after = _sorted_dataset(tmp_path)
    assert after["case_id"].to_list() == before["case_id"].to_list()
    assert not list(tmp_path.glob(".compacting-*"))


def test_fresh_transaction_heartbeat_prevents_recovery(tmp_path):
    claim = tmp_path / ".compacting-live-123-abc"
    inputs = claim / "inputs"
    inputs.mkdir(parents=True)
    (claim / "HEARTBEAT").touch()

    compact.recover_stale_transactions(tmp_path, max_age_s=3600)
    assert claim.exists()


def test_unreadable_shard_is_named_and_hides_no_other(tmp_path):
    _write_small_shards(tmp_path, n_shards=4, rows_per_shard=20, with_extras=False)
    before = _sorted_dataset(tmp_path)
    (tmp_path / "data-broken.parquet").write_bytes(b"PAR1")
    target = sum(path.stat().st_size for path in tmp_path.glob("data*.parquet"))
    with pytest.raises(pl.exceptions.PolarsError) as error:
        compact.main(compact.Config(directory=tmp_path, target_bytes=target, min_bytes=target))
    assert "data-broken.parquet" in "".join(error.value.__notes__)
    (tmp_path / "data-broken.parquet").unlink()
    assert _sorted_dataset(tmp_path)["case_id"].to_list() == before["case_id"].to_list()
