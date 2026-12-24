"""Run the data-generation CLI against XFoil and validate its Parquet output."""

import shutil
import subprocess
import sys

import polars as pl
import pytest

from training.training_data import generate, sampling, schema, shards


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("xfoil") is None, reason="xfoil not installed")
def test_generate_end_to_end(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "training.training_data.generate",
            "--output-dir",
            str(tmp_path),
            "--workers",
            "2",
            "--max-cases-per-worker",
            "5",
            "--database-limit",
            "40",
            "--rows-per-shard",
            "100",
            "--timeout",
            "15",
            "--seed",
            "0",
        ],
        check=True,
        timeout=600,
    )

    df = shards.scan_dataset(tmp_path).collect()

    # 2 workers x 5 cases x 7 alphas each:
    assert len(df) == 70
    metadata = df["metadata"]
    strata = metadata.struct.field("stratum")
    case_ids = metadata.struct.field("case_id")
    assert set(strata.to_list()) <= set(sampling.AirfoilSampler.DEFAULT_STRATA_WEIGHTS)
    assert df.schema == pl.Schema(schema.DATASET_SCHEMA)

    # case_id groups the sibling-alpha rows of each XFoil case (this is what
    # enables airfoil-level train/test splitting):
    assert case_ids.n_unique() == 10
    assert (
        sorted(df.with_columns(case_ids.alias("case_id")).group_by("case_id").len()["len"])
        == [7] * 10
    )

    # Geometry is stored at the 8-weight resolution (sampling == storage):
    upper_weights = df["inputs"].struct.field("kulfan_parameters").struct.field("upper_weights")
    assert upper_weights.dtype == pl.Array(pl.Float32, 8)

    # Converged rows carry full physics; unconverged rows carry the label:
    confidence = df["outputs"].struct.field("analysis_confidence")
    assert confidence.is_in([0.0, 1.0]).all()
    confidence_expr = pl.col("outputs").struct.field("analysis_confidence")
    converged = df.filter(confidence_expr == 1.0)
    assert len(converged) >= 1  # a healthy xfoil converges some of these
    assert converged["outputs"].struct.field("CD").min() > 0
    assert converged["outputs"].struct.field("CL").is_finite().all()

    # Full-fidelity native outputs ride along for converged rows:
    raw = converged["raw_xfoil"]
    for field in ["Cpmin", "CDp", "Chinge", "hinge_x"]:
        assert field in raw.dtype.to_schema()
    raw_boundary_layer = raw.struct.field("boundary_layer")
    for field in ["x", "theta", "cf", "H", "ue_over_vinf"]:
        assert field in raw_boundary_layer.dtype.to_schema()
    assert raw.struct.field("Cpmin").is_finite().all()
    native_lengths = raw_boundary_layer.struct.field("x").list.len()
    assert (native_lengths > 50).all()  # native panel+wake resolution, not 32 stations
    # ...and are null (not garbage) for unconverged rows:
    unconverged = df.filter(confidence_expr == 0.0)
    if len(unconverged):
        assert unconverged["raw_xfoil"].null_count() == len(unconverged)

    inputs = df["inputs"]
    assert inputs.struct.field("Re").min() > 0
    mach = inputs.struct.field("mach")
    assert (mach >= 0).all() and (mach <= 0.7).all()


def test_generation_is_unseeded_by_default():
    """Repeated default runs must not reuse an identical sampling sequence."""
    assert generate.Config().seed is None
