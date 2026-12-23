"""
Shared setup for the speed-vs-XFoil study's data-generation scripts (imported
by each `make_data_*.py` via `from make_cases import *`): the fixed grid of
NACA cases, a minimal tic/toc timer, and the common results-to-DataFrame
assembly.
"""

import time
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import pandas as pd
from tqdm import tqdm

Path("data").mkdir(exist_ok=True)  # where the scripts write their results

Thickness, Camber, Re = np.meshgrid(
    np.arange(0.08, 0.161, 0.01),
    np.arange(0.0, 0.061, 0.01),
    np.array([500e3, 2e6, 8e6]),
)

thickness_f, camber_f, Re_f = Thickness.flatten(), Camber.flatten(), Re.flatten()

afs = [
    asb.KulfanAirfoil(
        name=f"NACA{np.round(100 * c).astype(int):1d}4{np.round(100 * t).astype(int):02d}",
    )
    for c, t in zip(camber_f, thickness_f)
]

alpha = 5


class Timer:
    """Minimal tic/toc wall-clock timer (elapsed seconds), used by the make_data scripts."""

    def tic(self) -> None:
        self._t0 = time.perf_counter()

    def toc(self) -> float:
        return time.perf_counter() - self._t0


def results_to_df(per_case_outputs: list[dict], keys) -> pd.DataFrame:
    """
    Assembles a list of per-case aero-output dicts into a tidy DataFrame keyed
    by case geometry (camber, thickness, Re), with one column per requested
    key. An empty per-case value becomes a single NaN so ragged outputs align.
    """
    return pd.DataFrame(
        {
            "camber": camber_f,
            "thickness": thickness_f,
            "Re": Re_f,
            **{
                k: np.concatenate(
                    [
                        np.atleast_1d(o[k]) if len(np.atleast_1d(o[k])) != 0 else np.array([np.nan])
                        for o in per_case_outputs
                    ]
                )
                for k in keys
            },
        }
    )
