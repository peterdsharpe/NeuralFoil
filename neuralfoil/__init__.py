from neuralfoil.main import (
    get_aero_from_kulfan_parameters,
    get_aero_and_jacobian_from_kulfan_parameters,
    get_aero_from_airfoil,
    get_aero_from_coordinates,
    get_aero_from_dat_file,
    bl_x_points,
    jacobian_output_names,
    jacobian_input_names,
)

__all__ = [
    "get_aero_from_kulfan_parameters",
    "get_aero_and_jacobian_from_kulfan_parameters",
    "get_aero_from_airfoil",
    "get_aero_from_coordinates",
    "get_aero_from_dat_file",
    "bl_x_points",
    "jacobian_output_names",
    "jacobian_input_names",
]

try:
    from importlib.metadata import version

    __version__ = version("NeuralFoil")
except Exception:
    __version__ = "unknown"
