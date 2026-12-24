"""Exercise training, checkpoint/resume, export, sharding, and optimization."""

import re
import zipfile
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import torch

from neuralfoil import _spec
from tests.fixtures.common import random_row
from training import dataset, export, train
from training.model import Net
from training.training_data.schema import DATASET_SCHEMA


def _write_synthetic_dataset(directory, n_cases: int = 300, alphas: int = 8, seed: int = 0):
    """Writes one parquet shard of physically-plausible random rows (no XFoil)."""
    rng = np.random.default_rng(seed)
    rows = [
        {
            **random_row(rng),
            "metadata": {"case_id": str(case), "stratum": "synthetic"},
        }
        for case in range(n_cases)
        for _ in range(alphas)
    ]
    df = pl.from_dicts(rows, schema=DATASET_SCHEMA)
    directory.mkdir(parents=True, exist_ok=True)
    df.write_parquet(directory / "data-00000.parquet", compression="zstd")


def _config(tmp_path, **overrides):
    kwargs = dict(
        data_dir=tmp_path / "data",
        run_dir=tmp_path / "run",
        n_residual_blocks=1,
        width=64,
        global_batch_size=256,
        steps=20,
        val_every=10,
        checkpoint_every=10,
        compile_mode="off",
        precision="fp32",  # deterministic
        mlflow_experiment="",  # no experiment tracking in tests
    )
    kwargs.update(overrides)
    return train.Config(**kwargs)


class _SimulatedInterruption(Exception):
    pass


def _interrupt_after_first_checkpoint(config, monkeypatch) -> None:
    save_checkpoint = train.save_checkpoint

    def save_and_stop(*args, **kwargs):
        save_checkpoint(*args, **kwargs)
        raise _SimulatedInterruption

    monkeypatch.setattr(train, "save_checkpoint", save_and_stop)
    with pytest.raises(_SimulatedInterruption):
        train.main(config)
    monkeypatch.setattr(train, "save_checkpoint", save_checkpoint)


def _checkpoint_step(run_dir) -> int:
    ckpt = torch.load(run_dir / "checkpoint.pth", map_location="cpu", weights_only=True)
    return int(ckpt["step"])


def test_batch_and_lr_resolution(tmp_path):
    defaults = train.Config(data_dir=tmp_path / "data")
    assert (defaults.n_residual_blocks, defaults.width) == (10, 120)

    reference = _config(tmp_path, global_batch_size=16_384, lr=None)
    assert train.resolve_peak_lr(reference) == pytest.approx(6e-3)
    assert train.resolve_per_rank_batch_size(reference, world_size=4) == 4_096

    smaller = _config(tmp_path, global_batch_size=4_096, lr=None)
    assert train.resolve_peak_lr(smaller) == pytest.approx(3e-3)

    explicit = _config(tmp_path, global_batch_size=65_536, lr=1e-3)
    assert train.resolve_peak_lr(explicit) == 1e-3

    with pytest.raises(ValueError, match="must be divisible"):
        train.resolve_per_rank_batch_size(reference, world_size=3)


def test_train_export_and_resume(tmp_path, capsys, monkeypatch):
    """Resume an interrupted run and treat a completed resume as a no-op."""
    _write_synthetic_dataset(tmp_path / "data")
    run_dir = tmp_path / "run"
    _interrupt_after_first_checkpoint(_config(tmp_path), monkeypatch)
    assert _checkpoint_step(run_dir) == 10

    train.main(_config(tmp_path, resume=True))
    assert "TRAINING RUN COMPLETE" in capsys.readouterr().out
    assert (run_dir / "checkpoint.pth").exists()
    assert (run_dir / "checkpoint.npz").exists()
    assert (run_dir / "DONE").exists()
    assert _checkpoint_step(run_dir) == 20

    checkpoint = torch.load(run_dir / "checkpoint.pth", map_location="cpu", weights_only=True)
    assert checkpoint["scheduler_state_dicts"][0]["last_epoch"] == 20
    assert checkpoint["optimizer_state_dicts"]

    npz = np.load(run_dir / "checkpoint.npz")
    assert {
        "mean_inputs_scaled",
        "input_whitener_scaled",
        "format_version",
        "theta_denominator_floor",
    } <= set(npz.files)
    assert any(key.startswith("weight_") for key in npz.files)
    assert npz["theta_denominator_floor"] == train.Config(data_dir=tmp_path).theta_denominator_floor

    # With DONE present, resuming does no further training.
    train.main(_config(tmp_path, resume=True))
    assert "already complete" in capsys.readouterr().out
    assert _checkpoint_step(run_dir) == 20


def test_resumed_run_equals_an_uninterrupted_one(tmp_path, monkeypatch):
    """Interrupt in the middle of an epoch; the rest of that epoch must follow, not its start."""
    _write_synthetic_dataset(tmp_path / "data")
    straight = _config(tmp_path, run_dir=tmp_path / "straight", global_batch_size=128)
    train.main(straight)

    interrupted = _config(tmp_path, run_dir=tmp_path / "interrupted", global_batch_size=128)
    _interrupt_after_first_checkpoint(interrupted, monkeypatch)
    assert _checkpoint_step(interrupted.run_dir) == 10
    train.main(replace(interrupted, resume=True))

    with (
        np.load(straight.run_dir / "checkpoint.npz") as expected,
        np.load(interrupted.run_dir / "checkpoint.npz") as actual,
    ):
        for key in expected.files:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


def test_new_run_refuses_a_used_directory(tmp_path):
    _write_synthetic_dataset(tmp_path / "data")
    train.main(_config(tmp_path))
    with pytest.raises(SystemExit, match="already holds a run"):
        train.main(_config(tmp_path))


def test_install_refuses_a_checkpoint_not_named_for_a_model_size(tmp_path):
    with pytest.raises(SystemExit, match=r"nn-<size>\.pth"):
        export.main(
            export.Config(
                theta_denominator_floor=0.03,
                checkpoints=[tmp_path / "checkpoint.pth"],
                install=True,
            )
        )


def test_input_mean_is_accumulated_in_double_precision(tmp_path, monkeypatch):
    """Many values near one overwhelm a float32 running sum."""
    _write_synthetic_dataset(tmp_path / "data", n_cases=4, alphas=1)
    x = np.full((500_000, _spec.N_INPUTS), 0.97827, dtype=np.float32)
    x[-1] = 0  # Each input must vary
    monkeypatch.setattr(dataset, "encode_input_tree", lambda tree: x)
    monkeypatch.setattr(dataset, "_scaled_xy", lambda frame: (x[:1], x[:1]))
    mean = dataset.load_arrays(tmp_path / "data")["mean_inputs"]
    np.testing.assert_allclose(mean, x[0].astype(np.float64) * (1 - 1 / len(x)), rtol=1e-9)


def test_dataset_sharding_and_distribution(tmp_path):
    """Partition training rows while sharing one input distribution."""
    directory = tmp_path / "data"
    _write_synthetic_dataset(directory, n_cases=400)

    full = dataset.load_arrays(directory, rank=0, world_size=1, seed=0)
    shard0 = dataset.load_arrays(directory, rank=0, world_size=2, seed=0)
    shard1 = dataset.load_arrays(directory, rank=1, world_size=2, seed=0)

    # The two shards are disjoint and cover the full training set.
    assert len(shard0["x_train"]) + len(shard1["x_train"]) == len(full["x_train"])
    assert len(shard0["x_train"]) > 0 and len(shard1["x_train"]) > 0

    # Both shards use the same deterministic distribution sample.
    np.testing.assert_array_equal(shard0["mean_inputs"], shard1["mean_inputs"])
    np.testing.assert_array_equal(shard0["cov_inputs"], shard1["cov_inputs"])

    # Only the primary process holds the test set.
    assert len(shard0["x_test"]) > 0
    assert len(shard1["x_test"]) == 0


def test_export_embeds_input_distribution(tmp_path):
    """Export weights and their input distribution in one artifact."""
    net = Net(
        mean_inputs_scaled=torch.zeros(_spec.N_INPUTS),
        cov_inputs_scaled=torch.eye(_spec.N_INPUTS),
        n_residual_blocks=1,
        width=16,
    )
    config = _config(tmp_path, steps=20)
    optimizers = train.make_optimizers(net, config)
    schedulers = train.make_schedulers(optimizers, config)
    scaler = train.resolve_precision("fp32", torch.device("cpu"))["scaler"]
    checkpoint_path = tmp_path / "checkpoint.pth"
    train.save_checkpoint(
        checkpoint_path,
        net,
        optimizers=optimizers,
        schedulers=schedulers,
        scaler=scaler,
        step=1,
    )
    export.export_checkpoint(
        checkpoint_path, tmp_path / "checkpoint.npz", theta_denominator_floor=0.03
    )

    npz = np.load(tmp_path / "checkpoint.npz")
    assert {
        "mean_inputs_scaled",
        "input_whitener_scaled",
        "format_version",
        "theta_denominator_floor",
    } <= set(npz.files)
    np.testing.assert_array_equal(npz["input_whitener_scaled"], net.input_whitener_scaled.numpy())
    with zipfile.ZipFile(tmp_path / "checkpoint.npz") as archive:
        assert all(member.compress_type == zipfile.ZIP_STORED for member in archive.infolist())


def test_hybrid_optimizer_defaults_and_onecycle_lr(tmp_path):
    net = Net(
        mean_inputs_scaled=torch.zeros(_spec.N_INPUTS),
        cov_inputs_scaled=torch.eye(_spec.N_INPUTS),
        n_residual_blocks=1,
        width=16,
    )
    config = _config(
        tmp_path, n_residual_blocks=1, width=16, global_batch_size=4_096, steps=100, lr=None
    )
    optimizers = train.make_optimizers(net, config)
    muon, adamw = optimizers
    schedulers = train.make_schedulers(optimizers, config)

    expected_peak_lr = 3e-3
    assert all(optimizer.defaults["lr"] == expected_peak_lr for optimizer in optimizers)
    assert all(optimizer.param_groups[0]["max_lr"] == expected_peak_lr for optimizer in optimizers)
    assert muon.defaults["adjust_lr_fn"] == "match_rms_adamw"
    assert (
        config.weight_decay
        == muon.defaults["weight_decay"]
        == adamw.defaults["weight_decay"]
        == 0.1
    )
    for _ in range(20):
        for optimizer in optimizers:
            optimizer.step()
        for scheduler in schedulers:
            scheduler.step()
        assert muon.param_groups[0]["lr"] == adamw.param_groups[0]["lr"]


def test_zero_residual_blocks_use_adamw_only(tmp_path):
    """A one-hidden-layer network has no width-to-width matrix for Muon."""
    net = Net(
        mean_inputs_scaled=torch.zeros(_spec.N_INPUTS),
        cov_inputs_scaled=torch.eye(_spec.N_INPUTS),
        n_residual_blocks=0,
        width=16,
    )
    config = _config(tmp_path, n_residual_blocks=0, width=16, steps=20)

    optimizers = train.make_optimizers(net, config)
    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.AdamW)
    optimized = {
        id(parameter) for group in optimizers[0].param_groups for parameter in group["params"]
    }
    assert optimized == {id(parameter) for parameter in net.parameters()}
    assert len(train.make_schedulers(optimizers, config)) == 1


def test_diverged_run_is_not_complete(tmp_path):
    _write_synthetic_dataset(tmp_path / "data")
    with pytest.raises(ValueError, match="not finite"):
        train.main(_config(tmp_path, steps=60, lr=1e6))
    assert not (tmp_path / "run" / "DONE").exists()


@pytest.mark.parametrize("change", [{"steps": 40}, {"lr": 1e-5}, {"warmup_fraction": 0.3}])
def test_resume_refuses_another_schedule(tmp_path, monkeypatch, change):
    """The schedule of the checkpoint would win, without a word or with a crash at its end."""
    _write_synthetic_dataset(tmp_path / "data")
    _interrupt_after_first_checkpoint(_config(tmp_path), monkeypatch)
    checkpoint = (tmp_path / "run" / "checkpoint.pth").read_bytes()
    with pytest.raises(SystemExit, match="schedule"):
        train.main(_config(tmp_path, resume=True, **change))
    assert (tmp_path / "run" / "checkpoint.pth").read_bytes() == checkpoint
    train.main(_config(tmp_path, resume=True))


def test_new_run_in_a_folder_with_an_old_marker_can_be_resumed(tmp_path, monkeypatch):
    _write_synthetic_dataset(tmp_path / "data")
    config = _config(tmp_path)
    train.main(config)
    (config.run_dir / "checkpoint.pth").unlink()
    _interrupt_after_first_checkpoint(config, monkeypatch)
    train.main(replace(config, resume=True))
    assert _checkpoint_step(config.run_dir) == 20


def test_validation_does_not_include_rounding_of_the_training_precision(tmp_path, capsys):
    """In bf16, rounding changes the outputs by about as much as the error of a good model."""
    _write_synthetic_dataset(tmp_path / "data")
    config = _config(tmp_path, precision="bf16", steps=20, val_every=20)
    train.main(config)
    shown = float(re.search(r"val loss (\S+)", capsys.readouterr().out)[1])

    arrays = dataset.load_arrays(config.data_dir)
    net = Net(
        torch.tensor(arrays["mean_inputs"], dtype=torch.float32),
        torch.tensor(arrays["cov_inputs"]),
        n_residual_blocks=config.n_residual_blocks,
        width=config.width,
    )
    checkpoint = torch.load(config.run_dir / "checkpoint.pth", weights_only=True)
    net.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        expected = train.loss_function(
            net(torch.from_numpy(arrays["x_test"])),
            torch.from_numpy(arrays["y_test"]),
            train.make_loss_weights(),
        ).item()
    assert shown == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    "settings",
    [
        {"steps": 10, "warmup_fraction": 0.1},
        {"theta_denominator_floor": float("nan")},
        {"theta_denominator_floor": float("inf")},
        {"lr": float("nan")},
    ],
)
def test_settings_that_would_fail_later_are_refused(tmp_path, settings):
    with pytest.raises(ValueError, match=next(reversed(settings))):
        _config(tmp_path, **settings)


@pytest.mark.parametrize("floor", [0.0, float("nan")])
def test_export_refuses_a_theta_floor_that_inference_refuses(tmp_path, floor):
    _write_synthetic_dataset(tmp_path / "data")
    train.main(_config(tmp_path, steps=5))
    output = tmp_path / "model.npz"
    with pytest.raises(ValueError, match="floor"):
        export.export_checkpoint(
            tmp_path / "run" / "checkpoint.pth", output, theta_denominator_floor=floor
        )
    assert not output.exists()


def test_input_that_never_varies_is_named(tmp_path):
    _write_synthetic_dataset(tmp_path / "data")
    path = tmp_path / "data" / "data-00000.parquet"
    inputs = pl.col("inputs").struct.with_fields(mach=pl.lit(0.0, pl.Float32))
    pl.read_parquet(path).with_columns(inputs).write_parquet(path)
    with pytest.raises(ValueError, match="mach"):
        dataset.load_arrays(tmp_path / "data")


def test_folder_names_with_special_characters(tmp_path):
    tmp_path = tmp_path / "a [1] b%20c"
    _write_synthetic_dataset(tmp_path / "data")
    train.main(_config(tmp_path, steps=5, mlflow_experiment="test"))
    assert any((tmp_path / "run" / "mlruns").iterdir())
