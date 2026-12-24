"""Stratified sampling of airfoil geometries and flow conditions.

The strata broaden geometric coverage beyond database-covariance samples. Each
generated case records its stratum, and seeded samplers are deterministic.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, get_args

import aerosandbox as asb
import numpy as np

from neuralfoil import _spec

# Named geometry strata produced by AirfoilSampler.
StratumName = Literal[
    "database_neighborhood",
    "wide_gaussian",
    "high_frequency",
    "thick",
    "thin_cambered",
    "uniform_box",
    "flat_plate",
    "bluff_body",
    "extrapolated_blend",
]

# Flow-condition distributions produced by FlowSampler.
FlowMode = Literal["default", "practical"]

# Retry physically intended strata when they self-intersect.
_RETRY_STRATA: frozenset[StratumName] = frozenset(
    {
        "database_neighborhood",
        "thick",
        "thin_cambered",
        "flat_plate",
        "bluff_body",
        "extrapolated_blend",
    }
)


def load_airfoil_database(limit: int | None = None) -> np.ndarray:
    """Load AeroSandbox's airfoil database as Kulfan parameter vectors."""
    airfoil_database_path = Path(asb._asb_root) / "geometry" / "airfoil" / "airfoil_database"
    rows = []
    for filename in sorted(airfoil_database_path.glob("*.dat"))[:limit]:
        try:
            airfoil = (
                asb.Airfoil(name=filename.stem)
                .normalize()
                .to_kulfan_airfoil(n_weights_per_side=_spec.N_WEIGHTS_PER_SIDE)
            )
        except Exception:
            continue  # A handful of database files are malformed; skip them.
        rows.append(
            np.concatenate(
                [
                    airfoil.upper_weights,
                    airfoil.lower_weights,
                    np.atleast_1d(airfoil.leading_edge_weight),
                    np.atleast_1d(airfoil.TE_thickness),
                ]
            )
        )
    return np.stack(rows, axis=0)


@dataclass(frozen=True, slots=True)
class FlowCondition:
    alphas: np.ndarray  # A batch of alphas analyzed in one XFoil run
    Re: float
    mach: float
    n_crit: float
    xtr_upper: float
    xtr_lower: float


class AirfoilSampler:
    """Draw airfoils from a mixture of named geometry strata."""

    DEFAULT_STRATA_WEIGHTS: ClassVar[dict[StratumName, float]] = {
        "database_neighborhood": 0.24,
        "wide_gaussian": 0.12,
        "high_frequency": 0.13,  # wiggly / bird-like surface content
        "thick": 0.08,
        "thin_cambered": 0.12,  # avian-like: thin, strongly cambered
        "uniform_box": 0.12,  # pure exploration; feeds the confidence head
        "flat_plate": 0.07,  # membrane/sail territory: near-zero thickness
        "bluff_body": 0.06,  # toward the cylinder limit; blunt trailing edges
        "extrapolated_blend": 0.06,  # outside the database convex hull, smoothly
    }

    def __init__(
        self,
        rng: np.random.Generator,
        database: np.ndarray,
        strata_weights: dict[str, float] | None = None,
    ):
        self.rng = rng
        self.database = database
        self.n = (database.shape[1] - 2) // 2  # CST weights per side

        self.mean = np.mean(database, axis=0)
        cov = np.cov(database, rowvar=False)
        # Suppress tiny negative eigenvalues introduced by roundoff.
        cov = (cov + cov.T) / 2
        self.cov = cov + (1e-10 * np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
        self.std = np.std(database, axis=0)

        # Independent mode noise adds high-frequency content absent from the covariance.
        low_order_stds = np.concatenate(
            [self.std[: max(3, self.n // 2)], self.std[self.n : self.n + max(3, self.n // 2)]]
        )
        self.mode_std_floor = float(np.median(low_order_stds))

        # Expand the database's central range for exploratory samples.
        q01 = np.quantile(database, 0.01, axis=0)
        q99 = np.quantile(database, 0.99, axis=0)
        width = q99 - q01
        self.box_lo = q01 - width
        self.box_hi = q99 + width
        self.box_lo[-1] = 0.0  # TE thickness stays non-negative

        weights = dict(strata_weights or self.DEFAULT_STRATA_WEIGHTS)
        self.strata_names = list(weights.keys())
        p = np.array([weights[name] for name in self.strata_names], dtype=float)
        self.strata_p = p / p.sum()

    def _to_airfoil(self, params: np.ndarray) -> asb.KulfanAirfoil:
        n = self.n
        return asb.KulfanAirfoil(
            name="Sampled Airfoil",
            upper_weights=params[:n],
            lower_weights=params[n : 2 * n],
            leading_edge_weight=params[2 * n],
            TE_thickness=max(params[2 * n + 1], 0.0),
        )

    def _covariance_noise(self, scale: float = 1.0) -> np.ndarray:
        """Draw from the database covariance without NumPy's ill-conditioning warning."""
        return scale * self.rng.multivariate_normal(
            np.zeros_like(self.mean), self.cov, check_valid="ignore"
        )

    def _parent_combination(self) -> np.ndarray:
        """Convex-combine three random database airfoils."""
        slices = np.concatenate([[0], np.sort(self.rng.random(2)), [1]])
        weights = np.diff(slices)
        parents = self.database[self.rng.integers(0, len(self.database), 3)]
        return weights @ parents

    def _scale_thickness(self, params: np.ndarray, factor: float) -> np.ndarray:
        """Scales the thickness distribution while leaving the camber line alone."""
        n = self.n
        params = params.copy()
        camber = (params[:n] + params[n : 2 * n]) / 2
        thickness = (params[:n] - params[n : 2 * n]) / 2
        params[:n] = camber + factor * thickness
        params[n : 2 * n] = camber - factor * thickness
        params[2 * n + 1] *= factor  # TE thickness rides with the thickness
        return params

    def _min_thickness(self, params: np.ndarray) -> float:
        airfoil = self._to_airfoil(params)
        return float(np.min(airfoil.local_thickness(np.linspace(0.01, 0.99, 50))))

    def sample_database_neighborhood(self) -> np.ndarray:
        """Combine database parents with scale and covariance variation."""
        params = self._parent_combination()
        params *= self.rng.lognormal(0, 0.25)
        return params + self._covariance_noise()

    def sample_wide_gaussian(self) -> np.ndarray:
        """Heavier-tailed covariance noise: reaches farther from the database manifold."""
        params = self._parent_combination()
        scale = self.rng.lognormal(np.log(2), 0.6)
        return params + self._covariance_noise(scale)

    def sample_high_frequency(self) -> np.ndarray:
        """Add independent and alternating-sign high-frequency mode content."""
        n = self.n
        params = self.sample_database_neighborhood()
        amplitude = self.rng.uniform(0.2, 1.5)
        params[: 2 * n] += self.rng.normal(0, amplitude * self.mode_std_floor, size=2 * n)
        if self.rng.random() < 0.5:
            wiggle = self.rng.exponential(0.05) * (-1.0) ** np.arange(n)
            params[:n] += wiggle
            params[n : 2 * n] -= wiggle
        return params

    def sample_thick(self) -> np.ndarray:
        """Very thick sections (wind turbine roots, struts): median t/c ~30%, one in ten above ~60%."""
        params = self._parent_combination() + self._covariance_noise()
        params = self._scale_thickness(params, self.rng.uniform(1.5, 4.5))
        params[2 * self.n + 1] += self.rng.uniform(0, 0.02)  # blunt TE variety
        return params

    def _apply_camber(
        self,
        params: np.ndarray,
        *,
        positive_prob: float,
        magnitude_range: tuple[float, float],
        le_droop_range: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Add a random camber line, optionally with matching leading-edge droop."""
        n = self.n
        sign = 1.0 if self.rng.random() < positive_prob else -1.0
        magnitude = self.rng.uniform(*magnitude_range)
        camber_shape = 1 + 0.5 * self.rng.normal(size=n) / (1 + np.arange(n))
        camber = sign * magnitude * camber_shape
        params[:n] += camber
        params[n : 2 * n] += camber
        if le_droop_range is not None:
            params[2 * n] += sign * self.rng.uniform(*le_droop_range)
        return params

    def sample_thin_cambered(self) -> np.ndarray:
        """Draw a thin, strongly cambered section."""
        params = self._parent_combination() + self._covariance_noise()
        params = self._scale_thickness(params, self.rng.uniform(0.15, 0.6))
        return self._apply_camber(
            params,
            positive_prob=0.8,  # mostly positive camber
            magnitude_range=(0.05, 0.45),
            le_droop_range=(0.0, 0.5),
        )

    def sample_flat_plate(self) -> np.ndarray:
        """Draw a nearly zero-thickness section with variable camber."""
        params = self._parent_combination() + self._covariance_noise(0.5)
        params = self._scale_thickness(params, self.rng.uniform(0.02, 0.15))
        return self._apply_camber(params, positive_prob=0.7, magnitude_range=(0.0, 0.5))

    def sample_bluff_body(self) -> np.ndarray:
        """Draw an extremely thick section with a potentially blunt trailing edge."""
        params = self._parent_combination() + self._covariance_noise()
        params = self._scale_thickness(params, self.rng.uniform(3.0, 8.0))
        params[2 * self.n + 1] = self.rng.uniform(0.0, 0.2)  # blunt TE, up to 20% chord
        return params

    def sample_extrapolated_blend(self) -> np.ndarray:
        """Extrapolate between two database parents beyond their convex hull."""
        parents = self.database[self.rng.integers(0, len(self.database), 2)]
        w = self.rng.uniform(-0.75, 1.75)
        params = w * parents[0] + (1 - w) * parents[1]
        return params + self._covariance_noise(0.3)

    def sample_uniform_box(self) -> np.ndarray:
        """Sample uniformly from an expanded database bounding box."""
        return self.rng.uniform(self.box_lo, self.box_hi)

    def sample(self) -> tuple[asb.KulfanAirfoil, str]:
        stratum = self.strata_names[self.rng.choice(len(self.strata_names), p=self.strata_p)]
        params = getattr(self, f"sample_{stratum}")()

        if stratum in _RETRY_STRATA:
            for _ in range(10):
                if self._min_thickness(params) > 0:
                    break
                params = getattr(self, f"sample_{stratum}")()

        return self._to_airfoil(params), stratum


class FlowSampler:
    """Draw random flow conditions, including Mach numbers up to 0.7.

    ``mode="default"`` is the broad distribution used for the main corpus:
    Reynolds number log-normal 1.5 decades wide around 3e5. ``mode="practical"``
    concentrates additional data where users operate and where surrogate error
    is highest: Reynolds number log-uniform in [1e5, 1e7] and incidence sweeps
    of +/-16 degrees (no deep-stall sweeps). Mach, n_crit, and trips are shared.
    """

    def __init__(self, rng: np.random.Generator, mode: FlowMode = "default"):
        if mode not in get_args(FlowMode):
            raise ValueError(f"mode must be one of {get_args(FlowMode)}, got {mode!r}")
        self.rng = rng
        self.mode = mode

    def sample(self) -> FlowCondition:
        if self.mode == "practical":
            half_span = 16.0
            Re = float(10 ** self.rng.uniform(5.0, 7.0))
        else:
            # Most draws use +/-15 degrees; occasional wider sweeps cover deep stall.
            half_span = 15.0 if self.rng.random() < 0.9 else 32.0
            Re = float(10 ** (5.5 + 1.5 * self.rng.standard_normal()))
        alphas = (
            np.linspace(-half_span, half_span, 7)
            + self.rng.uniform(-2.5, 2.5)
            + 2.5 * self.rng.standard_normal()
        )

        # XFoil's Karman-Tsien correction is credible up to ~0.7 or the
        # critical Mach number, whichever comes first.
        mach = 0.0 if self.rng.random() < 0.4 else self.rng.uniform(0.0, 0.7)

        return FlowCondition(
            alphas=alphas,
            Re=Re,
            mach=mach,
            n_crit=self.rng.uniform(0, 18),
            xtr_upper=1.0 if self.rng.random() < 0.8 else self.rng.uniform(0, 1),
            xtr_lower=1.0 if self.rng.random() < 0.8 else self.rng.uniform(0, 1),
        )
