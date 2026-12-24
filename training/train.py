"""Train NeuralFoil on sharded Parquet data.

Completed runs export a NumPy artifact and verify it against PyTorch.
"""

import contextlib
import math
import os
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.distributed as dist
import tyro

from neuralfoil import _backend_torch, _core, _spec
from neuralfoil._artifact import load_model_artifact
from training.dataset import DeviceBatches, load_arrays
from training.export import export_checkpoint
from training.model import Net

Precision = Literal["bf16", "fp16", "fp32"]
CompileMode = Literal[
    "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs", "off"
]

AUTO_LR_REFERENCE_BATCH_SIZE = 16_384
AUTO_LR_REFERENCE_PEAK = 6e-3


@dataclass
class Config:
    data_dir: Path
    """Dataset shard directory."""

    run_dir: Path = field(default_factory=lambda: Path(__file__).parent / "runs" / "run")
    """Where the checkpoint and exported artifact land."""

    n_residual_blocks: int = 10
    """Two-layer residual blocks."""

    width: int = 120
    """Neurons per hidden layer."""

    global_batch_size: int = AUTO_LR_REFERENCE_BATCH_SIZE
    """Total batch size across all training processes."""

    steps: int = 1_000_000
    """Total optimizer steps."""

    lr: float | None = None
    """Exact shared peak learning rate for the cosine OneCycle schedule. None
    scales the 6e-3 reference by sqrt(global_batch_size / 16,384). With the
    hybrid Muon optimizer, Muon and the auxiliary AdamW share the resolved LR."""

    warmup_fraction: float = 0.1
    """Fraction of optimizer steps spent increasing the learning rate."""

    muon_momentum: float = 0.95
    """Muon (Nesterov) momentum."""

    weight_decay: float = 0.1
    """Decoupled weight decay shared by Muon and AdamW."""

    max_rows: int | None = None
    """Row cap on dataset loading (None = everything)."""

    val_every: int = 200
    """Validation cadence, in steps."""

    checkpoint_every: int = 10_000
    """Checkpoint cadence in steps; a checkpoint is also written at the end."""

    resume: bool = False
    """Resume model, optimizer, scheduler, scaler, and step from checkpoint.pth.
    A completed run (a DONE marker) exits immediately."""

    seed: int = 0
    """Seed for the case-level split and batch shuffling."""

    theta_denominator_floor: float = 0.03
    """Regularizes the exported momentum thickness where the edge velocity crosses zero.
    The smaller packaged models use up to 0.15; ``training.export`` can change it later."""

    compile_mode: CompileMode = "max-autotune"
    """``torch.compile`` mode; ``off`` runs eagerly."""

    precision: Precision = "bf16"
    """Compute precision: "bf16", "fp16" (with loss scaling), or "fp32"."""

    mlflow_experiment: str = "neuralfoil"
    """MLflow experiment name; set to "" to disable experiment logging."""

    mlflow_tracking_uri: str | None = None
    """MLflow tracking URI; None -> a local "mlruns" file store under run_dir."""

    def __post_init__(self) -> None:
        """Validate training settings."""
        for name in (
            "width",
            "global_batch_size",
            "steps",
            "val_every",
            "checkpoint_every",
            "theta_denominator_floor",
        ):
            if not 0 < getattr(self, name) < math.inf:  # NaN also fails
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.n_residual_blocks < 0:
            raise ValueError(
                f"n_residual_blocks must be non-negative, got {self.n_residual_blocks!r}"
            )
        if self.max_rows is not None and self.max_rows <= 0:
            raise ValueError(f"max_rows must be positive or None, got {self.max_rows!r}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed!r}")
        if self.lr is not None and not 0 < self.lr < math.inf:
            raise ValueError(f"lr must be positive, got {self.lr!r}")
        if not 0 < self.warmup_fraction < 1:
            raise ValueError(f"warmup_fraction must be between 0 and 1, got {self.warmup_fraction}")
        if self.steps * self.warmup_fraction == 1:
            raise ValueError(
                "steps * warmup_fraction must not be exactly 1, where PyTorch's OneCycleLR divides "
                "by zero: change one of them slightly"
            )
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay!r}")


def resolve_peak_lr(config: Config) -> float:
    """Resolve the exact override or the batch-scaled automatic peak LR."""
    if config.lr is not None:
        return config.lr
    return AUTO_LR_REFERENCE_PEAK * math.sqrt(
        config.global_batch_size / AUTO_LR_REFERENCE_BATCH_SIZE
    )


def resolve_per_rank_batch_size(config: Config, world_size: int) -> int:
    """Split the configured global batch equally across training processes."""
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size!r}")
    per_rank, remainder = divmod(config.global_batch_size, world_size)
    if remainder:
        raise ValueError(
            f"global_batch_size ({config.global_batch_size}) must be divisible by "
            f"world_size ({world_size})"
        )
    return per_rank


def make_loss_weights() -> torch.Tensor:
    """Build per-output loss weights."""
    weights = torch.ones(_spec.N_OUTPUTS)
    field_weights = {
        ("analysis_confidence",): 0.005,
        ("CL",): 1.0,
        ("CD",): 3.0,
        ("CM",): 0.25,
        ("transition", "upper"): 0.25,
        ("transition", "lower"): 0.25,
    }
    for key_path, weight in field_weights.items():
        weights[_spec.OUTPUT_SLICES[key_path]] *= weight
    for schema_field in _spec.SCHEMA.outputs:
        if schema_field.key_path[:1] == ("boundary_layer",):
            weights[_spec.OUTPUT_SLICES[schema_field.key_path]] *= 5e-3
    return weights / weights.sum() * 1000


def _masked_mean(loss: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over valid targets in each output column; all-missing columns contribute zero."""
    loss = torch.where(valid, loss, torch.zeros_like(loss))
    return loss.sum(dim=0) / valid.sum(dim=0).clamp_min(1)


def loss_function(
    y_pred: torch.Tensor, y_data: torch.Tensor, loss_weights: torch.Tensor
) -> torch.Tensor:
    # Non-finite targets are absent; replace them before computing losses, then mask them.
    valid = torch.isfinite(y_data)
    safe_y_data = torch.where(valid, y_data, torch.zeros_like(y_data))

    confidence = _spec.OUTPUT_SLICES[("analysis_confidence",)]
    confidence_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        y_pred[:, confidence], safe_y_data[:, confidence], reduction="none"
    )
    other_loss = torch.nn.functional.huber_loss(
        y_pred[:, confidence.stop :],
        safe_y_data[:, confidence.stop :],
        reduction="none",
        delta=0.05,
    )
    confidence_loss = _masked_mean(confidence_loss, valid[:, confidence])
    other_loss = _masked_mean(other_loss, valid[:, confidence.stop :])
    return (torch.cat([confidence_loss, other_loss]) * loss_weights).sum()


def crosscheck_against_numpy_core(net: Net, artifact_path: Path, x: np.ndarray) -> float:
    """Return the float64 difference between PyTorch and an exported NumPy artifact."""
    artifact = load_model_artifact(artifact_path)
    numpy_layers = [
        (weight.astype(np.float64), bias.astype(np.float64)) for weight, bias in artifact.layers
    ]
    numpy_distribution = {
        key: value.astype(np.float64) for key, value in artifact.distribution.items()
    }
    y_numpy = _core.evaluate_fused(x.astype(np.float64), numpy_layers, numpy_distribution)

    with torch.no_grad():
        y_torch = _core.evaluate_fused(
            torch.tensor(x, dtype=torch.float64),
            [
                (layer.weight.detach().cpu().double(), layer.bias.detach().cpu().double())
                for layer in net.net
            ],
            {
                "mean_inputs_scaled": net.mean_inputs_scaled.detach().cpu().double(),
                "input_whitener_scaled": net.input_whitener_scaled.detach().cpu().double(),
            },
            backend=_backend_torch,
        )
    return float(np.max(np.abs(y_torch.numpy() - y_numpy)))


def save_checkpoint(
    path: Path,
    net: Net,
    *,
    optimizers: Sequence[torch.optim.Optimizer],
    schedulers: Sequence[torch.optim.lr_scheduler.LRScheduler],
    scaler: torch.amp.GradScaler,
    step: int,
) -> None:
    """Atomically save resumable training state."""
    tmp = path.with_suffix(".pth.tmp")
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "mean_inputs_scaled": net.mean_inputs_scaled,
            "input_whitener_scaled": net.input_whitener_scaled,
            "optimizer_state_dicts": [optimizer.state_dict() for optimizer in optimizers],
            "scheduler_state_dicts": [scheduler.state_dict() for scheduler in schedulers],
            "scaler_state_dict": scaler.state_dict(),
            "step": step,
        },
        tmp,
    )
    tmp.replace(path)  # atomic: readers never see a half-written checkpoint


_AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def resolve_precision(precision: Precision, device: torch.device) -> dict:
    """Build autocast and gradient-scaling settings for a precision mode."""
    return {
        "autocast_dtype": _AUTOCAST_DTYPES.get(precision),  # None for fp32
        "scaler": torch.amp.GradScaler(device.type, enabled=(precision == "fp16")),
    }


def _setup_mlflow(config: Config):
    """Configure MLflow, or return ``None`` when logging is disabled."""
    if not config.mlflow_experiment:
        return None
    import mlflow

    uri = config.mlflow_tracking_uri or (config.run_dir / "mlruns").resolve().as_uri()
    # MLflow 3 requires an explicit opt-in for its local file store.
    if uri.startswith("file:") or "://" not in uri:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config.mlflow_experiment)
    return mlflow


def _git_sha() -> str:
    """Return the checked-out revision for experiment logging."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_optimizers(net: Net, config: Config) -> list[torch.optim.Optimizer]:
    """Use Muon for hidden weights and AdamW for the remaining parameters."""
    peak_lr = resolve_peak_lr(config)
    muon_params = [layer.weight for layer in net.net[1:-1]]
    muon_param_ids = {id(param) for param in muon_params}
    adamw_params = [param for param in net.parameters() if id(param) not in muon_param_ids]
    optimizers: list[torch.optim.Optimizer] = []
    if muon_params:
        optimizers.append(
            torch.optim.Muon(
                muon_params,
                lr=peak_lr,
                momentum=config.muon_momentum,
                weight_decay=config.weight_decay,
                adjust_lr_fn="match_rms_adamw",
            )
        )
    optimizers.append(
        torch.optim.AdamW(
            adamw_params,
            lr=peak_lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=config.weight_decay,
        )
    )
    return optimizers


def make_schedulers(
    optimizers: list[torch.optim.Optimizer], config: Config
) -> list[torch.optim.lr_scheduler.OneCycleLR]:
    """Build synchronized, LR-only cosine OneCycle schedules for every optimizer."""
    peak_lr = resolve_peak_lr(config)
    return [
        torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=peak_lr,
            total_steps=config.steps,
            pct_start=config.warmup_fraction,
            anneal_strategy="cos",
            cycle_momentum=False,
        )
        for optimizer in optimizers
    ]


def _lr_schedule(
    optimizers: list[torch.optim.Optimizer],
    schedulers: list[torch.optim.lr_scheduler.OneCycleLR],
) -> list:
    """The settings of the schedule, which loading a checkpoint replaces."""
    return [
        (scheduler._schedule_phases, optimizer.param_groups[0]["max_lr"])
        for optimizer, scheduler in zip(optimizers, schedulers, strict=True)
    ]


def main(config: Config) -> None:
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world_size = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world_size, local_rank = 0, 1, 0
    per_rank_batch_size = resolve_per_rank_batch_size(config, world_size)
    peak_lr = resolve_peak_lr(config)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0
    torch.manual_seed(config.seed + rank)

    torch.set_float32_matmul_precision("high")
    precision_ctx = resolve_precision(config.precision, device)
    autocast_dtype = precision_ctx["autocast_dtype"]
    scaler = precision_ctx["scaler"]

    def autocast():
        return (
            torch.autocast(device_type=device.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else contextlib.nullcontext()
        )

    checkpoint_path = config.run_dir / "checkpoint.pth"
    if checkpoint_path.exists() and not config.resume:
        raise SystemExit(
            f"{config.run_dir} already holds a run. Continue it with --resume, or choose another "
            "--run-dir."
        )

    if is_main:
        config.run_dir.mkdir(parents=True, exist_ok=True)
        if not config.resume:
            (config.run_dir / "DONE").unlink(missing_ok=True)
        print(
            f"world_size={world_size} precision={config.precision} | "
            f"global_batch_size={config.global_batch_size} "
            f"per_rank_batch_size={per_rank_batch_size} | "
            f"peak_lr={peak_lr:.3g} ({'auto' if config.lr is None else 'explicit'})"
        )

    # Resume requests are no-ops after a completed run.
    if config.resume and (config.run_dir / "DONE").exists():
        if is_main:
            print("run already complete (DONE marker present); nothing to do.", flush=True)
        if ddp:
            dist.destroy_process_group()
        return

    arrays = load_arrays(
        config.data_dir,
        rank=rank,
        world_size=world_size,
        max_rows=config.max_rows,
        seed=config.seed,
    )
    confidence_index = _spec.OUTPUT_SLICES[("analysis_confidence",)].start
    confidence_targets = arrays["y_train"][:, confidence_index]
    labeled_confidence = np.isfinite(confidence_targets)
    converged_fraction = (
        float(np.mean(confidence_targets[labeled_confidence]))
        if np.any(labeled_confidence)
        else float("nan")
    )

    n_train_local = len(arrays["x_train"])
    n_batches = max(1, n_train_local // per_rank_batch_size)
    n_train_total = n_train_local
    if ddp:
        smallest = torch.tensor(n_batches, device=device)
        dist.all_reduce(smallest, op=dist.ReduceOp.MIN)
        n_batches = max(1, int(smallest.item()))
        total = torch.tensor(n_train_local, device=device)
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        n_train_total = int(total.item())

    if is_main:
        print(
            f"rows: train={n_train_total} (this rank {n_train_local}) "
            f"test={len(arrays['x_test'])} | batches/epoch={n_batches} "
            f"| converged fraction: {converged_fraction:.3f}"
        )

    batches = DeviceBatches(
        arrays["x_train"],
        arrays["y_train"],
        batch_size=per_rank_batch_size,
        device=device,
        n_batches=n_batches,
        seed=config.seed,
    )
    x_val = torch.from_numpy(arrays["x_test"]).to(device)
    y_val = torch.from_numpy(arrays["y_test"]).to(device)

    net = Net(
        mean_inputs_scaled=torch.tensor(arrays["mean_inputs"], dtype=torch.float32),
        # Factor the covariance in float64 before per-batch casts.
        cov_inputs_scaled=torch.tensor(arrays["cov_inputs"], dtype=torch.float64),
        n_residual_blocks=config.n_residual_blocks,
        width=config.width,
    ).to(device)

    checkpoint = None
    step = 0
    if config.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        net.load_state_dict(checkpoint["model_state_dict"])
        net.mean_inputs_scaled.copy_(checkpoint["mean_inputs_scaled"].to(device))
        net.input_whitener_scaled.copy_(checkpoint["input_whitener_scaled"].to(device))
        step = int(checkpoint["step"])
        if is_main:
            print(f"resuming from step {step}", flush=True)

    # Keep the eager module for validation/export and wrap the same parameters for training.
    model = net
    if config.compile_mode != "off":
        if is_main:
            print(
                f"compiling (mode={config.compile_mode}); first step may take a minute",
                flush=True,
            )
        model = torch.compile(net, mode=config.compile_mode, fullgraph=True)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )

    optimizers = make_optimizers(net, config)
    schedulers = make_schedulers(optimizers, config)
    if checkpoint is not None:
        lr_schedule = _lr_schedule(optimizers, schedulers)
        for optimizer, state in zip(optimizers, checkpoint["optimizer_state_dicts"], strict=True):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(schedulers, checkpoint["scheduler_state_dicts"], strict=True):
            scheduler.load_state_dict(state)
        if _lr_schedule(optimizers, schedulers) != lr_schedule:
            raise SystemExit(
                f"--resume continues the learning-rate schedule of {config.run_dir}, with "
                f"{schedulers[0].total_steps} steps and a peak of "
                f"{optimizers[0].param_groups[0]['max_lr']:.3g}. Use the same --steps, --lr, "
                "--global-batch-size, and --warmup-fraction."
            )
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if is_main:
            print(
                "restored optimizer, scaler, and OneCycle position "
                f"{schedulers[0].last_epoch}/{schedulers[0].total_steps}",
                flush=True,
            )

    loss_weights = make_loss_weights().to(device)

    # Reuse the persisted MLflow run when resuming.
    mlflow = _setup_mlflow(config) if is_main else None
    if mlflow is not None:
        run_id_path = config.run_dir / "mlflow_run_id"
        resume_id = (
            run_id_path.read_text().strip() if config.resume and run_id_path.exists() else None
        )
        active_run = mlflow.start_run(run_id=resume_id)
        if resume_id is None:
            run_id_path.write_text(active_run.info.run_id)
            params = {
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in asdict(config).items()
            }
            params.update(
                world_size=world_size,
                per_rank_batch_size=per_rank_batch_size,
                resolved_peak_lr=peak_lr,
                git_sha=_git_sha(),
                n_parameters=sum(p.numel() for p in net.parameters()),
                n_train_rows=n_train_total,
                n_test_rows=len(arrays["x_test"]),
                converged_fraction=converged_fraction,
            )
            mlflow.log_params(params)

    t_last, rows_since = time.time(), 0
    while step < config.steps:
        # The position within an epoch follows from the step, so a resumed run continues exactly.
        epoch, first_batch = divmod(step, n_batches)
        for x, y in batches.epoch(epoch, first_batch):
            with autocast():
                loss = loss_function(model(x), y, loss_weights)
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            for optimizer in optimizers:
                scaler.step(optimizer)
            scaler.update()
            for scheduler in schedulers:
                scheduler.step()
            step += 1
            rows_since += len(x) * world_size

            if is_main and step % 50 == 0:
                rate = rows_since / (time.time() - t_last)
                lr = optimizers[0].param_groups[0]["lr"]
                print(
                    f"step {step:6d} | train loss {loss.item():.6g} | "
                    f"lr {lr:.3g} | {rate:,.0f} rows/s",
                    flush=True,
                )
                if mlflow is not None:
                    mlflow.log_metrics(
                        {"train_loss": loss.item(), "lr": lr, "rows_per_s": rate}, step=step
                    )
                t_last, rows_since = time.time(), 0

            if is_main and step % config.val_every == 0 and len(x_val):
                # Not in the training precision: rounding to bf16 changes the outputs by about as
                # much as the error of a good model.
                with torch.no_grad():
                    y_pred = torch.cat([net(part) for part in x_val.split(65_536)])
                    val_loss = loss_function(y_pred, y_val, loss_weights)
                    mae = torch.nanmean(torch.abs(y_pred - y_val), dim=0)
                CL_index = _spec.OUTPUT_SLICES[("CL",)].start
                CD_index = _spec.OUTPUT_SLICES[("CD",)].start
                CM_index = _spec.OUTPUT_SLICES[("CM",)].start
                print(
                    f"  val loss {val_loss.item():.6g} | "
                    f"CL {mae[CL_index].item() / _spec.CL_SCALE:.5g} | "
                    f"ln_CD {mae[CD_index].item() * _spec.LN_CD_SCALE:.5g} | "
                    f"CM {mae[CM_index].item() / _spec.CM_SCALE:.5g}",
                    flush=True,
                )
                if mlflow is not None:
                    mlflow.log_metrics(
                        {
                            "val_loss": val_loss.item(),
                            "val_mae_CL": mae[CL_index].item() / _spec.CL_SCALE,
                            "val_mae_ln_CD": mae[CD_index].item() * _spec.LN_CD_SCALE,
                            "val_mae_CM": mae[CM_index].item() / _spec.CM_SCALE,
                        },
                        step=step,
                    )

            if is_main and step % config.checkpoint_every == 0:
                save_checkpoint(
                    checkpoint_path,
                    net,
                    optimizers=optimizers,
                    schedulers=schedulers,
                    scaler=scaler,
                    step=step,
                )

            if step >= config.steps:
                break

    if is_main:
        save_checkpoint(
            checkpoint_path,
            net,
            optimizers=optimizers,
            schedulers=schedulers,
            scaler=scaler,
            step=step,
        )
        artifact_path = checkpoint_path.with_suffix(".npz")
        export_checkpoint(
            checkpoint_path,
            artifact_path,
            theta_denominator_floor=config.theta_denominator_floor,
        )
        difference = crosscheck_against_numpy_core(net, artifact_path, arrays["x_train"][:256])
        print(f"exported {artifact_path}; numpy-core crosscheck max|diff| = {difference:.3g}")
        if not difference < 1e-8:
            raise RuntimeError(
                f"Trained Torch model and NumPy inference core differ by {difference:.3g}"
            )
        (config.run_dir / "DONE").touch()
        print("TRAINING RUN COMPLETE", flush=True)

        if mlflow is not None:
            mlflow.log_metric("crosscheck_max_abs_diff", difference)
            mlflow.log_artifact(str(artifact_path))
            mlflow.log_artifact(str(checkpoint_path))
            mlflow.end_run()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(tyro.cli(Config, description=__doc__))
