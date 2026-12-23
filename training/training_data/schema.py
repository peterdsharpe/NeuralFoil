"""Polars rendering of NeuralFoil's canonical nested physical schema."""

from collections.abc import Sequence
from typing import Any

import polars as pl

from neuralfoil import _spec


def _polars_struct(fields: Sequence[_spec.Field]) -> pl.Struct:
    leaves = {
        field.key_path: (pl.Array(pl.Float32, field.shape) if field.shape else pl.Float32)
        for field in fields
    }

    def render(branch: dict[str, Any]) -> pl.Struct:
        return pl.Struct(
            {
                name: render(value) if isinstance(value, dict) else value
                for name, value in branch.items()
            }
        )

    return render(_spec.tree_from_key_paths(leaves))


MODEL_INPUT_SCHEMA = _polars_struct(_spec.SCHEMA.inputs)
MODEL_OUTPUT_SCHEMA = _polars_struct(_spec.SCHEMA.outputs)

RAW_XFOIL_SCHEMA = pl.Struct(
    {
        "Cpmin": pl.Float32,
        "CDp": pl.Float32,
        "Chinge": pl.Float32,
        "hinge_x": pl.Float32,
        "boundary_layer": pl.Struct(
            {
                name: pl.List(pl.Float32)
                for name in ("s", "x", "y", "ue_over_vinf", "dstar", "theta", "cf", "H")
            }
        ),
    }
)

DATASET_SCHEMA = {
    "inputs": MODEL_INPUT_SCHEMA,
    "outputs": MODEL_OUTPUT_SCHEMA,
    "raw_xfoil": RAW_XFOIL_SCHEMA,
    "metadata": pl.Struct({"case_id": pl.String, "stratum": pl.String}),
}


def nested_column(root: str, *key_path: str) -> pl.Expr:
    """
    Address one leaf inside a nested struct column: the read counterpart of the
    struct rendering above.

    ``nested_column("inputs", *field.key_path)`` turns any ``_spec.Field``'s key
    path into the expression that reads it out of a canonical dataset frame.
    """
    expression = pl.col(root)
    for part in key_path:
        expression = expression.struct.field(part)
    return expression
