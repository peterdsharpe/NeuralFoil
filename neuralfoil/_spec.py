"""
The single source of truth for NeuralFoil's physical data schema and latent layout.

The public inference result, training rows, and Parquet files all use the same
nested physical fields declared here. The network's dense input/output channel
order, scaling, and alpha-flip symmetry are implementation details derived from
those fields rather than separately maintained schemas.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import Any, Literal, TypeAlias

import numpy as np

N_WEIGHTS_PER_SIDE = 8
N_BL_POINTS = 32
BL_X_POINTS = (np.arange(N_BL_POINTS, dtype=float) + 0.5) / N_BL_POINTS

# Scaling between user-facing quantities and latent space.
TE_THICKNESS_SCALE = 50.0  # latent = user * scale
LN_RE_CENTER = 12.5  # latent = (ln(Re) - center) / scale
LN_RE_SCALE = 3.5
N_CRIT_CENTER = 9.0  # latent = (n_crit - center) / scale
N_CRIT_SCALE = 4.5
CL_SCALE = 2.0  # latent = user * scale
LN_CD_SCALE = 2.0  # latent = ln(CD) / scale + shift
LN_CD_SHIFT = 2.0
CM_SCALE = 20.0  # latent = user * scale
H_REF = 2.6  # latent = ln(H / ref)
RET_OFFSET = 0.1  # latent = log10(|ue_over_vinf| * theta * Re + offset)

# The Mach numbers in the training data
MAX_MACH = 0.7
MACH_STANDARD_DEVIATION = 0.23

KeyPath: TypeAlias = tuple[str, ...]
Sign: TypeAlias = Literal[1, -1]


@dataclass(frozen=True, slots=True)
class Field:
    """One physical leaf and its representation in the model's latent vector."""

    key_path: KeyPath
    shape: tuple[int, ...] = ()
    latent_width: int | None = None
    flip_key_path: KeyPath | None = None
    flip_sign: Sign | tuple[Sign, ...] = 1

    def __post_init__(self) -> None:
        if not self.key_path or any(not part or "." in part for part in self.key_path):
            raise ValueError(f"Invalid schema key path: {self.key_path!r}")
        if any(size <= 0 for size in self.shape):
            raise ValueError(f"Invalid shape for {self.key_path}: {self.shape}")

        physical_width = prod(self.shape) if self.shape else 1
        width = physical_width if self.latent_width is None else self.latent_width
        if width <= 0:
            raise ValueError(f"Invalid latent width for {self.key_path}: {width}")
        object.__setattr__(self, "latent_width", width)

        if self.flip_key_path is None:
            object.__setattr__(self, "flip_key_path", self.key_path)
        if len(self.flip_signs) != width:
            raise ValueError(
                f"{self.key_path} has latent width {width} but {len(self.flip_signs)} flip signs"
            )

    @property
    def flip_signs(self) -> tuple[Sign, ...]:
        if isinstance(self.flip_sign, tuple):
            return self.flip_sign
        return (self.flip_sign,) * self.latent_width


@dataclass(frozen=True, slots=True)
class ModelSchema:
    inputs: tuple[Field, ...]
    outputs: tuple[Field, ...]

    def __post_init__(self) -> None:
        for fields in (self.inputs, self.outputs):
            by_key_path = {field.key_path: field for field in fields}
            if len(by_key_path) != len(fields):
                raise ValueError("Schema field key paths must be unique")
            for field in fields:
                source = by_key_path.get(field.flip_key_path)
                if source is None:
                    raise ValueError(
                        f"{field.key_path} flips from unknown field {field.flip_key_path}"
                    )
                if source.latent_width != field.latent_width:
                    raise ValueError(
                        f"{field.key_path} and its flip source {field.flip_key_path} "
                        "have different widths"
                    )


SCHEMA = ModelSchema(
    inputs=(
        Field(
            ("kulfan_parameters", "upper_weights"),
            shape=(N_WEIGHTS_PER_SIDE,),
            flip_key_path=("kulfan_parameters", "lower_weights"),
            flip_sign=-1,
        ),
        Field(
            ("kulfan_parameters", "lower_weights"),
            shape=(N_WEIGHTS_PER_SIDE,),
            flip_key_path=("kulfan_parameters", "upper_weights"),
            flip_sign=-1,
        ),
        Field(("kulfan_parameters", "leading_edge_weight"), flip_sign=-1),
        Field(("kulfan_parameters", "TE_thickness")),
        # alpha is encoded as [sin(2a), cos(a), 1-cos(a)^2].
        Field(("alpha",), latent_width=3, flip_sign=(-1, 1, 1)),
        Field(("Re",)),
        Field(("mach",)),
        Field(("n_crit",)),
        Field(("xtr_upper",), flip_key_path=("xtr_lower",)),
        Field(("xtr_lower",), flip_key_path=("xtr_upper",)),
    ),
    outputs=(
        Field(("analysis_confidence",)),
        Field(("CL",), flip_sign=-1),
        Field(("CD",)),
        Field(("CM",), flip_sign=-1),
        Field(("transition", "upper"), flip_key_path=("transition", "lower")),
        Field(("transition", "lower"), flip_key_path=("transition", "upper")),
        Field(
            ("boundary_layer", "upper", "theta"),
            shape=(N_BL_POINTS,),
            flip_key_path=("boundary_layer", "lower", "theta"),
        ),
        Field(
            ("boundary_layer", "upper", "H"),
            shape=(N_BL_POINTS,),
            flip_key_path=("boundary_layer", "lower", "H"),
        ),
        Field(
            ("boundary_layer", "upper", "ue_over_vinf"),
            shape=(N_BL_POINTS,),
            flip_key_path=("boundary_layer", "lower", "ue_over_vinf"),
            flip_sign=-1,
        ),
        Field(
            ("boundary_layer", "lower", "theta"),
            shape=(N_BL_POINTS,),
            flip_key_path=("boundary_layer", "upper", "theta"),
        ),
        Field(
            ("boundary_layer", "lower", "H"),
            shape=(N_BL_POINTS,),
            flip_key_path=("boundary_layer", "upper", "H"),
        ),
        Field(
            ("boundary_layer", "lower", "ue_over_vinf"),
            shape=(N_BL_POINTS,),
            flip_key_path=("boundary_layer", "upper", "ue_over_vinf"),
            flip_sign=-1,
        ),
    ),
)


def field_slices(fields: Sequence[Field]) -> dict[KeyPath, slice]:
    """Map each physical field to its channels in the packed latent vector."""
    slices: dict[KeyPath, slice] = {}
    start = 0
    for field in fields:
        stop = start + field.latent_width
        slices[field.key_path] = slice(start, stop)
        start = stop
    return slices


INPUT_SLICES = field_slices(SCHEMA.inputs)
OUTPUT_SLICES = field_slices(SCHEMA.outputs)
N_INPUTS = sum(field.latent_width for field in SCHEMA.inputs)
N_OUTPUTS = sum(field.latent_width for field in SCHEMA.outputs)


def _flip_matrix(fields: Sequence[Field]) -> np.ndarray:
    """Build the signed permutation matrix for a schema's latent vector."""
    slices = field_slices(fields)
    matrix = np.zeros((sum(field.latent_width for field in fields),) * 2)
    for field in fields:
        target = slices[field.key_path]
        source = slices[field.flip_key_path]
        for target_index, source_index, sign in zip(
            range(target.start, target.stop),
            range(source.start, source.stop),
            field.flip_signs,
            strict=True,
        ):
            matrix[source_index, target_index] = sign
    return matrix


INPUT_FLIP_MATRIX = _flip_matrix(SCHEMA.inputs)
OUTPUT_FLIP_MATRIX = _flip_matrix(SCHEMA.outputs)


def _flip_permutation(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose a signed permutation matrix into gather indices and signs."""
    sources, targets = np.nonzero(matrix)
    if len(sources) != matrix.shape[1] or not np.array_equal(
        np.sort(targets), np.arange(matrix.shape[1])
    ):
        raise ValueError("Flip matrix is not a signed permutation")
    # JAX 0.12 fails for constant 64-bit indices if its precision (`jax_enable_x64`) changes between calls
    indices = np.empty(matrix.shape[1], dtype=np.int32)
    signs = np.empty(matrix.shape[1])
    indices[targets] = sources
    signs[targets] = matrix[sources, targets]
    return indices, signs


@dataclass(frozen=True, slots=True)
class LatentFlip:
    """
    The alpha-flip symmetry of one latent space, as a signed permutation.

    ``flipped[..., j] == x[..., indices[j]] * signs[j]``, exactly (a gather and
    a multiply by +-1 are bitwise-exact in every float format). ``matrix`` is
    the equivalent dense form ``flipped == x @ matrix``, for CasADi, where a matmul
    keeps the expression graph simpler.
    """

    matrix: np.ndarray
    indices: np.ndarray
    signs: np.ndarray


INPUT_FLIP = LatentFlip(INPUT_FLIP_MATRIX, *_flip_permutation(INPUT_FLIP_MATRIX))
OUTPUT_FLIP = LatentFlip(OUTPUT_FLIP_MATRIX, *_flip_permutation(OUTPUT_FLIP_MATRIX))

# The scalar outputs form a closed subset under the alpha-flip symmetry. This
# lets inference skip the wide boundary-layer projection when those fields are
# not requested, without requiring a second model artifact.
SCALAR_OUTPUT_FIELDS = SCHEMA.outputs[:6]
N_SCALAR_OUTPUTS = sum(field.latent_width for field in SCALAR_OUTPUT_FIELDS)
SCALAR_OUTPUT_FLIP_MATRIX = OUTPUT_FLIP_MATRIX[:N_SCALAR_OUTPUTS, :N_SCALAR_OUTPUTS]
SCALAR_OUTPUT_FLIP = LatentFlip(
    SCALAR_OUTPUT_FLIP_MATRIX,
    *_flip_permutation(SCALAR_OUTPUT_FLIP_MATRIX),
)


def get_key_path(tree: Mapping[str, Any], key_path: KeyPath) -> Any:
    """Read a leaf from a nested mapping by tuple key path."""
    value: Any = tree
    for part in key_path:
        value = value[part]
    return value


def tree_from_key_paths(values: Mapping[KeyPath, Any]) -> dict[str, Any]:
    """Build a nested mapping from tuple-keyed leaves, rejecting key-path collisions."""
    tree: dict[str, Any] = {}
    for key_path, value in values.items():
        if not key_path:
            raise ValueError("A leaf key path cannot be empty")
        branch = tree
        for part in key_path[:-1]:
            if part in branch and not isinstance(branch[part], dict):
                raise ValueError(f"Key-path collision at {key_path!r}")
            branch = branch.setdefault(part, {})
        leaf = key_path[-1]
        if leaf in branch:
            raise ValueError(f"Duplicate or colliding key path: {key_path!r}")
        branch[leaf] = value
    return tree


def empty_tree(fields: Sequence[Field]) -> dict[str, Any]:
    """Return the schema tree with every leaf set to ``None``."""
    return tree_from_key_paths({field.key_path: None for field in fields})


def pack_columns(
    fields: Sequence[Field], columns_by_key_path: Mapping[KeyPath, Sequence[Any]]
) -> list[Any]:
    """Serialize latent columns in schema order, validating every field width."""
    expected = {field.key_path for field in fields}
    actual = set(columns_by_key_path)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(
            f"Latent columns do not match schema; missing={missing}, unknown={unknown}"
        )

    packed: list[Any] = []
    for field in fields:
        columns = columns_by_key_path[field.key_path]
        if len(columns) != field.latent_width:
            raise ValueError(
                f"{field.key_path} encodes to {len(columns)} columns; expected {field.latent_width}"
            )
        packed.extend(columns)
    return packed
