"""Report convergence, flow, geometry, physics, and file-integrity dataset checks.

Queries are lazy and column-pruned so they can run on large shard directories.
"""

from dataclasses import dataclass
from pathlib import Path

import polars as pl
import tyro

from neuralfoil import _spec
from training.training_data.schema import nested_column
from training.training_data.shards import scan_dataset


@dataclass
class Config:
    directory: Path
    """Dataset shard directory to check."""


def geometry_proxies(n_weights: int) -> list[pl.Expr]:
    """Thickness/camber/wiggliness proxies over the canonical Kulfan arrays."""
    upper_weights = nested_column("inputs", "kulfan_parameters", "upper_weights")
    lower_weights = nested_column("inputs", "kulfan_parameters", "lower_weights")
    upper = [upper_weights.arr.get(i) for i in range(n_weights)]
    lower = [lower_weights.arr.get(i) for i in range(n_weights)]
    thickness = pl.sum_horizontal(u - low for u, low in zip(upper, lower, strict=True)) / (
        2 * n_weights
    )
    camber = pl.sum_horizontal(u + low for u, low in zip(upper, lower, strict=True)) / (
        2 * n_weights
    )
    wiggliness = pl.sum_horizontal(
        (upper[i + 1] - 2 * upper[i] + upper[i - 1]) ** 2
        + (lower[i + 1] - 2 * lower[i] + lower[i - 1]) ** 2
        for i in range(1, n_weights - 1)
    )
    return [
        thickness.alias("thickness_proxy"),
        camber.alias("camber_proxy"),
        wiggliness.alias("wiggliness"),
    ]


def main(config: Config) -> None:
    lf = scan_dataset(config.directory)
    schema = lf.collect_schema()
    n_weights = _spec.N_WEIGHTS_PER_SIDE
    confidence = nested_column("outputs", "analysis_confidence")
    confidence_label = confidence.fill_nan(None)
    converged = lf.filter(confidence_label == 1.0)
    case_id = nested_column("metadata", "case_id")
    stratum = nested_column("metadata", "stratum")

    print("=== 1. Totals / per-stratum convergence (row- and case-level)")
    print(
        lf.select(
            pl.len().alias("rows"),
            case_id.n_unique().alias("cases"),
            confidence_label.mean().round(4).alias("row_conv"),
            confidence.is_nan().sum().alias("unsupervised_rows"),
            (nested_column("inputs", "mach") > 0).mean().round(3).alias("mach_gt0"),
        ).collect()
    )
    print(
        lf.with_columns(stratum.alias("stratum"), case_id.alias("case_id"))
        .group_by("stratum", "case_id")
        .agg(confidence_label.max().alias("case_conv"))
        .group_by("stratum")
        .agg(
            pl.len().alias("cases"),
            pl.col("case_conv").mean().round(3).alias("case_conv_frac"),
        )
        .sort("stratum")
        .collect()
    )

    print("=== 2. Flow-condition coverage (quantiles 1/25/50/75/99%)")
    flow = lf.select(
        nested_column("inputs", "alpha").alias("alpha"),
        nested_column("inputs", "Re").log(10).alias("log10_Re"),
        nested_column("inputs", "mach").alias("mach"),
        nested_column("inputs", "n_crit").alias("n_crit"),
    )
    print(
        pl.concat(
            [
                flow.select(
                    pl.lit(f"p{int(q * 100):02d}").alias("q"),
                    pl.all().quantile(q).round(3),
                )
                for q in [0.01, 0.25, 0.5, 0.75, 0.99]
            ]
        ).collect()
    )

    print("=== 3. Converged-physics sanity")
    print(
        pl.concat(
            [
                converged.select(
                    pl.lit(f"p{int(q * 100):02d}").alias("q"),
                    nested_column("outputs", "CL").quantile(q).round(3).alias("CL"),
                    nested_column("outputs", "CD").log(10).quantile(q).round(3).alias("log10_CD"),
                    nested_column("outputs", "CM").quantile(q).round(3).alias("CM"),
                )
                for q in [0.01, 0.5, 0.99]
            ]
        ).collect()
    )
    n_bad_cd = (
        converged.filter(nested_column("outputs", "CD") <= 0).select(pl.len()).collect().item()
    )
    print(f"converged rows with CD <= 0: {n_bad_cd}")

    print("=== 4. Geometry coverage: converged vs all (p50 | p95 per stratum)")
    for label, frame in [("ALL", lf), ("CONVERGED", converged)]:
        print(
            frame.select(stratum.alias("stratum"), *geometry_proxies(n_weights))
            .group_by("stratum")
            .agg(
                pl.col("thickness_proxy").quantile(0.5).round(4).alias("thk_p50"),
                pl.col("thickness_proxy").quantile(0.95).round(4).alias("thk_p95"),
                pl.col("camber_proxy").abs().quantile(0.95).round(4).alias("|cam|_p95"),
                pl.col("wiggliness").quantile(0.95).round(4).alias("wig_p95"),
            )
            .sort("stratum")
            .collect(),
            f"  <- {label}",
        )

    print("=== 5. BL / file integrity")
    if "raw_xfoil" in schema.names():
        bl_x = nested_column("raw_xfoil", "boundary_layer", "x")
        print(
            converged.select(
                bl_x.list.len().quantile(0.01).alias("bl_len_p01"),
                bl_x.list.len().quantile(0.99).alias("bl_len_p99"),
                bl_x.null_count().alias("converged_missing_bl"),
                pl.len().alias("converged_rows"),
            ).collect()
        )
    orphans = list(Path(config.directory).glob("*.inprogress"))
    print(f".inprogress orphans: {len(orphans)}")
    unfinished = list(Path(config.directory).glob(".compacting-*"))
    print(f"unfinished compactions, whose shards are not counted here: {len(unfinished)}")


if __name__ == "__main__":
    main(tyro.cli(Config, description=__doc__))
