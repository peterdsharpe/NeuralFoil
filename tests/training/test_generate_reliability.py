"""Process-supervision regressions for the parallel data generator."""

import multiprocessing
import os
import signal
import time
from functools import partial

import pytest

from training.training_data import generate


def _exit_with_code(code: int) -> None:
    raise SystemExit(code)


def _sleep() -> None:
    time.sleep(60)


def _write_while_signalled(directory) -> None:
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, partial(generate._exit_once, 0))

    class SignalledWriter:
        def __enter__(self):
            return self

        def __exit__(self, *_):  # as ShardWriter.flush, interrupted by the parent's signal
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.05)
            (directory / "shard").touch()

    with SignalledWriter():
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(60)


def test_second_signal_does_not_interrupt_the_final_shard(tmp_path):
    process = multiprocessing.get_context("spawn").Process(
        target=_write_while_signalled, args=(tmp_path,)
    )
    process.start()
    process.join(60)
    assert process.exitcode == 0
    assert (tmp_path / "shard").exists()


def test_missing_xfoil_stops_generation(tmp_path):
    """Without a working XFoil, every row would be labeled unconverged."""
    with (
        pytest.warns(UserWarning, match="crashed"),
        pytest.raises(SystemExit, match="no-such-xfoil"),
    ):
        generate.main(generate.Config(output_dir=tmp_path, xfoil_command="no-such-xfoil"))
    assert not list(tmp_path.iterdir())


def test_worker_failure_stops_siblings_and_reaches_parent():
    context = multiprocessing.get_context("spawn")
    failed = context.Process(target=_exit_with_code, args=(7,), name="failed-worker")
    sibling = context.Process(target=_sleep, name="long-running-sibling")
    failed.start()
    sibling.start()

    try:
        with pytest.raises(
            generate.WorkerProcessError,
            match=r"failed-worker \(exit 7\)",
        ):
            generate._wait_for_workers([failed, sibling], shutdown_grace_s=0.1)
        assert not sibling.is_alive()
    finally:
        for process in (failed, sibling):
            if process.is_alive():
                process.kill()
            process.join()
            process.close()
