"""Generate sharded Parquet training data with the stratified sampler and XFoil.

Workers use independent random streams and unique shard names, so multiple
processes may safely write to one output directory.
"""

import multiprocessing
import os
import signal
import sys
import time
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import wait
from pathlib import Path

import aerosandbox as asb
import numpy as np
import tyro

from training.training_data.sampling import (
    AirfoilSampler,
    FlowMode,
    FlowSampler,
    load_airfoil_database,
)
from training.training_data.shards import DEFAULT_ROWS_PER_SHARD, DEFAULT_SHARDS_DIR, ShardWriter
from training.training_data.xfoil import run_xfoil


@dataclass
class Config:
    output_dir: Path = DEFAULT_SHARDS_DIR
    """Directory to write Parquet shards into."""

    workers: int = multiprocessing.cpu_count()
    """Number of worker processes."""

    seed: int | None = None
    """RNG seed; ``None`` gives each worker fresh entropy. The same seed gives the same cases again, so
    do not use it twice for one folder, or on two machines."""

    max_cases_per_worker: int | None = None
    """Each case is one XFoil run (a batch of 7 alphas). Default: run until killed."""

    xfoil_command: str = "xfoil"
    """Path to the XFoil executable."""

    timeout: float = 30.0
    """XFoil timeout per case [s]."""

    max_iter: int = 200
    """XFoil viscous iteration limit."""

    rows_per_shard: int = DEFAULT_ROWS_PER_SHARD
    """Rows buffered per shard before it is flushed."""

    database_limit: int | None = None
    """Only load the first N database airfoils (for quick tests)."""

    flow_mode: FlowMode = "default"
    """Flow-condition distribution: "default" (broad corpus) or "practical"
    (Re log-uniform in [1e5, 1e7], +/-16 degree sweeps) for supplementary data."""


def _exit_once(code: int, *_: object) -> None:
    """Exit in an orderly way, and ignore the signals that follow: they must not interrupt it."""
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, signal.SIG_IGN)
    sys.exit(code)


def run_worker(worker_index: int, database: np.ndarray, args: Config) -> None:
    # Exit through ShardWriter, which then writes its buffered rows. Ctrl+C and job schedulers
    # signal the workers directly, and then the parent signals them again.
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, partial(_exit_once, 0))

    rng = np.random.default_rng(None if args.seed is None else [args.seed, worker_index])
    airfoil_sampler = AirfoilSampler(rng, database)
    flow_sampler = FlowSampler(rng, mode=args.flow_mode)

    n_cases = 0
    n_rows = 0
    start_time = time.time()
    with ShardWriter(args.output_dir, rows_per_shard=args.rows_per_shard) as writer:
        while args.max_cases_per_worker is None or n_cases < args.max_cases_per_worker:
            airfoil, stratum = airfoil_sampler.sample()
            flow = flow_sampler.sample()
            # Keep sibling-alpha rows together during train/test splitting.
            case_id = rng.bytes(16).hex()

            rows, raw_outputs = run_xfoil(
                airfoil=airfoil,
                alphas=flow.alphas,
                Re=flow.Re,
                mach=flow.mach,
                n_crit=flow.n_crit,
                xtr_upper=flow.xtr_upper,
                xtr_lower=flow.xtr_lower,
                timeout=args.timeout,
                max_iter=args.max_iter,
                xfoil_command=args.xfoil_command,
            )
            for row, raw_output in zip(rows, raw_outputs, strict=True):
                writer.append(
                    {
                        **row,
                        "raw_xfoil": raw_output,
                        "metadata": {"case_id": case_id, "stratum": stratum},
                    }
                )
            n_cases += 1
            n_rows += len(rows)

            if n_cases % 25 == 0:
                elapsed = time.time() - start_time
                print(
                    f"[worker {worker_index:3d}] {n_cases} cases, {n_rows} rows, "
                    f"{n_cases / elapsed:.2f} cases/s",
                    flush=True,
                )


class WorkerProcessError(RuntimeError):
    """Raised when one or more data-generation workers exit unsuccessfully."""


def _stop_workers(processes: list[multiprocessing.Process], shutdown_grace_s: float = 30.0) -> None:
    """Terminates live workers, gives their shard flushes time, then force-kills stragglers."""
    live = [process for process in processes if process.is_alive()]
    for process in live:
        process.terminate()  # SIGTERM -> run_worker exits through ShardWriter.__exit__
    deadline = time.monotonic() + shutdown_grace_s
    for process in live:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in live:
        if process.is_alive():
            process.kill()
    for process in live:
        process.join()


def _wait_for_workers(
    processes: list[multiprocessing.Process], shutdown_grace_s: float = 30.0
) -> None:
    """Waits for all workers and fails fast if any worker exits nonzero."""
    remaining = set(processes)
    while remaining:
        ready_sentinels = set(wait([process.sentinel for process in remaining]))
        finished = [process for process in remaining if process.sentinel in ready_sentinels]
        failures: list[tuple[str, int | None]] = []
        for process in finished:
            process.join()
            remaining.remove(process)
            if process.exitcode != 0:
                failures.append((process.name, process.exitcode))
        if failures:
            _stop_workers(list(remaining), shutdown_grace_s=shutdown_grace_s)
            details = ", ".join(f"{name} (exit {exitcode})" for name, exitcode in failures)
            raise WorkerProcessError(f"data-generation worker failure: {details}")


def _check_xfoil(args: Config) -> None:
    """Stop unless XFoil solves an easy case; otherwise every row would be labeled unconverged."""
    probe = run_xfoil(
        airfoil=asb.KulfanAirfoil("naca2412"),
        alphas=[0.0, 2.0, 4.0, 6.0],
        Re=1e6,
        mach=0.0,
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        timeout=args.timeout,
        max_iter=args.max_iter,
        xfoil_command=args.xfoil_command,
    )
    if not any(row["outputs"]["analysis_confidence"] for row in probe.rows):
        raise SystemExit(
            f"{args.xfoil_command!r} is missing or its output cannot be parsed; "
            "training/tools/build_xfoil.sh builds a compatible XFoil."
        )


def main(args: Config) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _check_xfoil(args)

    print(f"Loading airfoil database (limit={args.database_limit})...", flush=True)
    database = load_airfoil_database(limit=args.database_limit)
    print(
        f"Loaded {len(database)} database airfoils. "
        f"Starting {args.workers} workers -> {args.output_dir} "
        f"(seed={args.seed})",
        flush=True,
    )

    processes = [
        multiprocessing.Process(
            target=run_worker,
            args=(i, database, args),
            name=f"datagen-worker-{i}",
        )
        for i in range(args.workers)
    ]
    started: list[multiprocessing.Process] = []
    try:
        for process in processes:
            process.start()
            started.append(process)
        # Without this, SIGTERM would end only the parent and leave the workers running.
        signal.signal(signal.SIGTERM, partial(_exit_once, 128 + signal.SIGTERM))
        _wait_for_workers(started)
    except KeyboardInterrupt:
        print("Interrupted; asking workers to flush and exit...", flush=True)
        _stop_workers(started)
        raise
    except BaseException:
        _stop_workers(started)
        raise


if __name__ == "__main__":
    main(tyro.cli(Config, description=__doc__))
