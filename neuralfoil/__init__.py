from importlib.metadata import PackageNotFoundError, version

from neuralfoil.main import (
    MODEL_SIZES,
    ModelSize,
    bl_x_points,
    get_aero_from_airfoil,
    get_aero_from_coordinates,
    get_aero_from_dat_file,
    get_aero_from_kulfan_parameters,
)

__all__ = [
    "MODEL_SIZES",
    "ModelSize",
    "bl_x_points",
    "get_aero_from_airfoil",
    "get_aero_from_coordinates",
    "get_aero_from_dat_file",
    "get_aero_from_kulfan_parameters",
]

try:
    __version__ = version("NeuralFoil")
except PackageNotFoundError:
    __version__ = "unknown"
