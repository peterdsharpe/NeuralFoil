"""Compact small Parquet shards with recoverable, crash-safe transactions.

Inputs are claimed by atomic rename. A commit manifest and heartbeat allow
interrupted compactions to recover without losing or duplicating rows.
"""

import errno
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import polars as pl
import tyro

_TRANSACTION_VERSION = 1
_INPUTS_DIRECTORY = "inputs"
_STAGED_OUTPUT = "output.parquet.inprogress"
_COMMIT_MANIFEST = "COMMIT.json"
_MANIFEST_IN_PROGRESS = "COMMIT.json.inprogress"
_HEARTBEAT = "HEARTBEAT"


class ShardCandidate(NamedTuple):
    """A compactable shard and its single observed filesystem state."""

    mtime: float
    size: int
    path: Path


@dataclass
class Config:
    directory: Path
    """Dataset shard directory to compact."""

    target_bytes: int = 512_000_000
    """Target compacted shard size (compressed, on disk)."""

    min_bytes: int = 256_000_000
    """Files at least this large are left alone."""

    prefix: str = "data"
    """Shard filename prefix to consider."""

    stale_after_s: float = 3600
    """Recover transaction directories whose heartbeat is older than this."""


def _fsync_file(path: Path) -> None:
    with path.open("rb") as file:
        os.fsync(file.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            # Some network filesystems do not implement directory fsync.
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(descriptor)


@contextmanager
def _heartbeat(claim_dir: Path, interval_s: float = 30.0) -> Iterator[None]:
    """Maintains a lease file while a transaction is actively doing work."""
    heartbeat = claim_dir / _HEARTBEAT
    heartbeat.touch()
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(interval_s):
            heartbeat.touch()

    thread = threading.Thread(target=beat, name="compactor-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        heartbeat.touch()


def _transaction_age_s(claim_dir: Path) -> float:
    heartbeat = claim_dir / _HEARTBEAT
    marker = heartbeat if heartbeat.exists() else claim_dir
    return max(0.0, time.time() - marker.stat().st_mtime)


def _validate_output(path: Path, expected_rows: int) -> None:
    """Checks the Parquet footer and row count before claimed inputs can be deleted."""
    actual_rows = pl.scan_parquet(path, glob=False).select(pl.len()).collect().item()
    if actual_rows != expected_rows:
        raise RuntimeError(
            f"compacted output {path} has {actual_rows} rows; expected {expected_rows}"
        )


def _write_commit_manifest(
    claim_dir: Path,
    *,
    output_name: str,
    input_names: list[str],
    row_count: int,
) -> None:
    """Durably commits a completed staged output via an atomic manifest rename."""
    payload = {
        "version": _TRANSACTION_VERSION,
        "output_name": output_name,
        "input_names": input_names,
        "row_count": row_count,
    }
    in_progress = claim_dir / _MANIFEST_IN_PROGRESS
    with in_progress.open("x", encoding="utf-8") as file:
        json.dump(payload, file, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    in_progress.rename(claim_dir / _COMMIT_MANIFEST)
    _fsync_directory(claim_dir)


def _read_commit_manifest(claim_dir: Path) -> dict:
    path = claim_dir / _COMMIT_MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read compaction commit manifest {path}") from exc

    required = {"version", "output_name", "input_names", "row_count"}
    if set(manifest) != required or manifest["version"] != _TRANSACTION_VERSION:
        raise RuntimeError(f"unsupported compaction commit manifest {path}: {manifest!r}")
    output_name = manifest["output_name"]
    if not isinstance(output_name, str) or Path(output_name).name != output_name:
        raise RuntimeError(f"unsafe output name in compaction manifest {path}: {output_name!r}")
    if not isinstance(manifest["input_names"], list) or not all(
        isinstance(name, str) and Path(name).name == name for name in manifest["input_names"]
    ):
        raise RuntimeError(f"unsafe input names in compaction manifest {path}")
    if len(manifest["input_names"]) != len(set(manifest["input_names"])):
        raise RuntimeError(f"duplicate input names in compaction manifest {path}")
    if not isinstance(manifest["row_count"], int) or manifest["row_count"] < 0:
        raise RuntimeError(f"invalid row count in compaction manifest {path}")
    return manifest


def _delete_claimed_inputs(claim_dir: Path, expected_names: list[str]) -> None:
    inputs_dir = claim_dir / _INPUTS_DIRECTORY
    if not inputs_dir.exists():
        return
    expected = set(expected_names)
    for path in inputs_dir.iterdir():
        if not path.is_file() or path.name not in expected:
            raise RuntimeError(f"unexpected entry in committed compaction inputs: {path}")
        path.unlink()
    inputs_dir.rmdir()


def _remove_transaction_metadata(claim_dir: Path) -> None:
    for name in (_COMMIT_MANIFEST, _MANIFEST_IN_PROGRESS, _HEARTBEAT):
        (claim_dir / name).unlink(missing_ok=True)
    claim_dir.rmdir()


def _finish_committed_transaction(claim_dir: Path, directory: Path) -> Path:
    """Publishes a committed output if needed, validates it, and removes its inputs."""
    manifest = _read_commit_manifest(claim_dir)
    staged_output = claim_dir / _STAGED_OUTPUT
    output = directory / manifest["output_name"]

    if output.exists() and staged_output.exists():
        raise RuntimeError(
            f"ambiguous compaction {claim_dir}: both staged and published outputs exist"
        )
    if not output.exists():
        if not staged_output.exists():
            raise RuntimeError(
                f"committed compaction {claim_dir} has neither staged nor published output"
            )
        _validate_output(staged_output, expected_rows=manifest["row_count"])
        staged_output.rename(output)
        _fsync_directory(directory)

    _validate_output(output, expected_rows=manifest["row_count"])
    _delete_claimed_inputs(claim_dir, expected_names=manifest["input_names"])
    staged_output.unlink(missing_ok=True)
    _remove_transaction_metadata(claim_dir)
    return output


def _release_uncommitted_transaction(claim_dir: Path, directory: Path) -> None:
    """Returns inputs from a transaction that never durably committed an output."""
    # A crash while a transaction is created or removed leaves no inputs directory.
    inputs_dir = claim_dir / _INPUTS_DIRECTORY
    claimed = sorted(inputs_dir.glob("*.parquet")) if inputs_dir.is_dir() else []

    (claim_dir / _STAGED_OUTPUT).unlink(missing_ok=True)
    (claim_dir / _MANIFEST_IN_PROGRESS).unlink(missing_ok=True)
    for source in claimed:
        target = directory / source.name
        if target.exists():
            raise RuntimeError(
                f"cannot recover {claim_dir}: destination already exists for {source.name}"
            )
        source.rename(target)
    _fsync_directory(directory)

    if inputs_dir.exists():
        inputs_dir.rmdir()
    (claim_dir / _HEARTBEAT).unlink(missing_ok=True)
    claim_dir.rmdir()


def _recover_transaction(claim_dir: Path, directory: Path) -> None:
    if (claim_dir / _COMMIT_MANIFEST).exists():
        output = _finish_committed_transaction(claim_dir, directory)
        print(f"finished committed transaction {claim_dir.name} -> {output.name}")
    else:
        _release_uncommitted_transaction(claim_dir, directory)
        print(f"released uncommitted transaction {claim_dir.name}")


def recover_stale_transactions(directory: Path, *, max_age_s: float = 3600) -> None:
    """Recovers stale compactions without losing or duplicating input rows."""
    for claim_dir in sorted(directory.glob(".compacting-*")):
        if not claim_dir.is_dir() or _transaction_age_s(claim_dir) <= max_age_s:
            continue
        _recover_transaction(claim_dir, directory)


def _new_transaction(directory: Path) -> tuple[str, Path, Path]:
    transaction_id = uuid.uuid4().hex
    claim_dir = directory / f".compacting-{transaction_id}"
    inputs_dir = claim_dir / _INPUTS_DIRECTORY
    claim_dir.mkdir()
    inputs_dir.mkdir()
    return transaction_id, claim_dir, inputs_dir


def _read_shard(path: Path) -> pl.DataFrame:
    try:
        return pl.read_parquet(path, glob=False)
    except Exception as error:
        error.add_note(f"The shard that cannot be read is {path.name}.")
        raise


def _compact_group(config: Config, group: list[ShardCandidate]) -> Path | None:
    transaction_id, claim_dir, inputs_dir = _new_transaction(config.directory)
    claimed: list[Path] = []
    claimed_bytes = 0

    try:
        with _heartbeat(claim_dir):
            for candidate in group:
                try:
                    target = inputs_dir / candidate.path.name
                    candidate.path.rename(target)
                except FileNotFoundError:
                    continue  # another compactor claimed it first
                claimed.append(target)
                claimed_bytes += candidate.size

            if claimed:
                merged = pl.concat([_read_shard(path) for path in claimed], how="vertical")
                staged_output = claim_dir / _STAGED_OUTPUT
                merged.write_parquet(staged_output, compression="zstd")
                _validate_output(staged_output, expected_rows=len(merged))
                _fsync_file(staged_output)
                output_name = f"{config.prefix}-compacted-{transaction_id}.parquet"
                _write_commit_manifest(
                    claim_dir,
                    output_name=output_name,
                    input_names=[path.name for path in claimed],
                    row_count=len(merged),
                )
        if not claimed:
            inputs_dir.rmdir()
            _remove_transaction_metadata(claim_dir)
            return None

        output = _finish_committed_transaction(claim_dir, config.directory)
    except BaseException:  # Ctrl+C included
        # Recover now: until the next recovery, training would not see the claimed rows.
        if claim_dir.exists():
            _recover_transaction(claim_dir, config.directory)
        raise

    print(
        f"compacted {len(claimed)} shards ({claimed_bytes / 1e6:.0f} MB) "
        f"-> {output.name} ({output.stat().st_size / 1e6:.0f} MB)"
    )
    return output


def _candidate_shards(config: Config) -> list[ShardCandidate]:
    candidates: list[ShardCandidate] = []
    for path in config.directory.glob(f"{config.prefix}*.parquet"):
        try:
            info = path.stat()
        except OSError:
            continue  # atomically claimed by another compactor
        if info.st_size < config.min_bytes:
            candidates.append(ShardCandidate(info.st_mtime, info.st_size, path))
    candidates.sort(key=lambda candidate: candidate.mtime)
    return candidates


def main(config: Config) -> None:
    if config.target_bytes <= 0 or config.min_bytes <= 0:
        raise ValueError("target_bytes and min_bytes must be positive")
    if config.min_bytes > config.target_bytes:
        raise ValueError("min_bytes above target_bytes would compact finished shards forever")
    if config.stale_after_s < 0:
        raise ValueError("stale_after_s must be non-negative")

    config.directory.mkdir(parents=True, exist_ok=True)
    recover_stale_transactions(config.directory, max_age_s=config.stale_after_s)

    while True:
        candidates = _candidate_shards(config)
        group: list[ShardCandidate] = []
        group_bytes = 0
        for candidate in candidates:
            group.append(candidate)
            group_bytes += candidate.size
            if group_bytes >= config.target_bytes:
                break
        if group_bytes < config.target_bytes:
            print(f"done: {len(candidates)} small shards remain (below one target's worth)")
            if unfinished := list(config.directory.glob(".compacting-*")):
                print(
                    f"Other compactions that still hold shards: {len(unfinished)}. If one was killed, "
                    f"run this again {config.stale_after_s / 60:.0f} minutes later to recover them."
                )
            return
        _compact_group(config, group)


if __name__ == "__main__":
    main(tyro.cli(Config, description=__doc__))
