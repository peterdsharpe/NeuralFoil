"""
Tests of the analytic derivatives returned by `get_aero_and_jacobian_from_kulfan_parameters()`.

They are checked against two independent references: CasADi's automatic
differentiation of the same function (through AeroSandbox's CasADi backend),
and central finite differences of NeuralFoil's outputs.
"""

import casadi as ca
import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil._basic_data_type import Data

CAMBERED_KULFAN = dict(
    upper_weights=np.array([0.20, 0.25, 0.20, 0.27, 0.20, 0.25, 0.20, 0.20]),
    lower_weights=np.array([-0.10, -0.05, -0.10, 0.00, 0.05, 0.05, 0.10, 0.10]),
    leading_edge_weight=0.15,
    TE_thickness=0.002,
)

OUTPUT_KEYS = ["analysis_confidence", "CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"] + [
    f"{side}_bl_{quantity}_{i}"
    for side in ["upper", "lower"]
    for quantity in ["theta", "H", "ue/vinf"]
    for i in range(Data.N)
]

INPUT_KEYS = [
    *[f"upper_weights_{i}" for i in range(8)],
    *[f"lower_weights_{i}" for i in range(8)],
    "leading_edge_weight",
    "TE_thickness",
    "alpha",
    "Re",
    "n_crit",
    "xtr_upper",
    "xtr_lower",
]

# (alpha [deg], Re, n_crit, xtr_upper, xtr_lower), including post-stall alpha,
# low and high Re, and forced transition.
CONDITIONS = [
    (3.0, 1e6, 9.0, 1.0, 1.0),
    (-7.0, 1e5, 6.0, 1.0, 1.0),
    (14.0, 5e6, 11.0, 0.3, 0.6),
    (25.0, 3e4, 9.0, 1.0, 0.2),
]


def inputs_vector(kulfan: dict, alpha, Re, n_crit, xtr_upper, xtr_lower) -> np.ndarray:
    """Packs the inputs of one case into a vector, ordered as in `INPUT_KEYS`."""
    return np.concatenate(
        [
            kulfan["upper_weights"],
            kulfan["lower_weights"],
            [
                kulfan["leading_edge_weight"],
                kulfan["TE_thickness"],
                alpha,
                Re,
                n_crit,
                xtr_upper,
                xtr_lower,
            ],
        ]
    )


def aero_from_inputs_vector(
    u, model_size: str, function=nf.get_aero_from_kulfan_parameters
):
    """Calls `function` with inputs packed as in `inputs_vector()`."""
    return function(
        kulfan_parameters=dict(
            upper_weights=u[0:8],
            lower_weights=u[8:16],
            leading_edge_weight=u[16],
            TE_thickness=u[17],
        ),
        alpha=u[18],
        Re=u[19],
        n_crit=u[20],
        xtr_upper=u[21],
        xtr_lower=u[22],
        model_size=model_size,
    )


def assert_jacobians_close(jacobian, jacobian_reference, Re, rtol):
    """
    Compares two jacobians, with each output's error measured relative to its largest derivative.

    Derivatives with respect to Re are compared per unit log(Re); otherwise, they would be too small to be seen.
    """
    scale = np.ones(len(INPUT_KEYS))
    scale[19] = Re
    jacobian = jacobian * scale
    jacobian_reference = jacobian_reference * scale
    row_scale = np.max(np.abs(jacobian_reference), axis=1, keepdims=True)
    error = np.abs(jacobian - jacobian_reference) / np.maximum(row_scale, 1e-300)
    i, j = np.unravel_index(np.argmax(error), error.shape)
    assert error[i, j] < rtol, (
        f"d {OUTPUT_KEYS[i]} / d {INPUT_KEYS[j]}: relative error {error[i, j]:.3e}"
    )


def test_values_unchanged():
    """The values must be identical to those of `get_aero_from_kulfan_parameters()`."""
    aero = nf.get_aero_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=5.0, Re=1e6, model_size="large"
    )
    aero_with_jacobian, _ = nf.get_aero_and_jacobian_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=5.0, Re=1e6, model_size="large"
    )
    assert aero.keys() == aero_with_jacobian.keys()
    for key in aero:
        np.testing.assert_array_equal(aero[key], aero_with_jacobian[key])


def test_jacobian_layout():
    """The Jacobian has one row per output and one column per input, for each case."""
    assert nf.jacobian_output_names == OUTPUT_KEYS
    assert nf.jacobian_input_names == INPUT_KEYS

    N_cases = 5
    aero, jacobian = nf.get_aero_and_jacobian_from_kulfan_parameters(
        CAMBERED_KULFAN,
        alpha=np.linspace(-5, 15, N_cases),
        Re=1e6,
        model_size="medium",
    )
    assert list(aero.keys()) == nf.jacobian_output_names
    assert jacobian.shape == (N_cases, len(OUTPUT_KEYS), len(INPUT_KEYS))
    assert np.all(np.isfinite(jacobian))

    _, jacobian = nf.get_aero_and_jacobian_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=5.0, Re=1e6, model_size="medium"
    )
    assert jacobian.shape == (1, len(OUTPUT_KEYS), len(INPUT_KEYS))


@pytest.mark.parametrize("model_size", ["xxsmall", "medium", "xlarge"])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_derivatives_match_casadi(model_size, condition):
    """The analytic derivatives must match CasADi's automatic differentiation to near machine precision."""
    u = inputs_vector(CAMBERED_KULFAN, *condition)

    u_sym = ca.MX.sym("u", len(INPUT_KEYS))
    aero_sym = aero_from_inputs_vector(u_sym, model_size)
    outputs_sym = ca.vertcat(*[aero_sym[key] for key in OUTPUT_KEYS])
    jacobian_casadi = np.asarray(
        ca.Function("jacobian", [u_sym], [ca.jacobian(outputs_sym, u_sym)])(u)
    )

    _, jacobian = aero_from_inputs_vector(
        u, model_size, function=nf.get_aero_and_jacobian_from_kulfan_parameters
    )

    assert_jacobians_close(jacobian[0], jacobian_casadi, Re=u[19], rtol=1e-9)


@pytest.mark.parametrize("model_size", ["xxsmall", "xlarge"])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_derivatives_match_finite_differences(model_size, condition):
    """The analytic derivatives must match fourth-order central finite differences."""
    u = inputs_vector(CAMBERED_KULFAN, *condition)

    _, jacobian = aero_from_inputs_vector(
        u, model_size, function=nf.get_aero_and_jacobian_from_kulfan_parameters
    )
    jacobian = jacobian[0]

    def outputs(u):
        aero = aero_from_inputs_vector(u, model_size)
        return np.array([aero[key][0] for key in OUTPUT_KEYS])

    jacobian_fd = np.zeros_like(jacobian)
    for j in range(len(INPUT_KEYS)):
        step = 1e-5 * max(1.0, abs(u[j]))  # A relative step for Re
        du = np.zeros(len(INPUT_KEYS))
        du[j] = step
        jacobian_fd[:, j] = (
            -outputs(u + 2 * du)
            + 8 * outputs(u + du)
            - 8 * outputs(u - du)
            + outputs(u - 2 * du)
        ) / (12 * step)

    assert_jacobians_close(jacobian, jacobian_fd, Re=u[19], rtol=1e-6)


def test_vectorized_jacobian_matches_scalar_loop():
    """A vectorized Jacobian must give the same answers as computing cases one at a time."""
    alphas = np.array([-10.0, -2.0, 3.0, 8.0, 15.0])
    Res = np.array([5e4, 2e5, 1e6, 5e6, 2e7])

    _, jacobian_batch = nf.get_aero_and_jacobian_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=alphas, Re=Res, model_size="medium"
    )
    for i, (alpha, Re) in enumerate(zip(alphas, Res)):
        _, jacobian_single = nf.get_aero_and_jacobian_from_kulfan_parameters(
            CAMBERED_KULFAN, alpha=alpha, Re=Re, model_size="medium"
        )
        assert_jacobians_close(jacobian_batch[i], jacobian_single[0], Re=Re, rtol=1e-9)


@pytest.mark.parametrize("alpha", [-180.0, 90.0])
@pytest.mark.parametrize("Re", [1e2, 1e10])
def test_jacobian_finite_outside_training_distribution(alpha, Re):
    """Far outside the training distribution, the derivatives must still be finite."""
    _, jacobian = nf.get_aero_and_jacobian_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=alpha, Re=Re, model_size="large"
    )
    assert np.all(np.isfinite(jacobian))


def test_jacobian_with_casadi_inputs_raises():
    """CasADi inputs must raise, since CasADi already differentiates `get_aero_from_kulfan_parameters()`."""
    with pytest.raises(ValueError, match="numeric inputs"):
        nf.get_aero_and_jacobian_from_kulfan_parameters(
            CAMBERED_KULFAN, alpha=ca.MX.sym("alpha"), Re=1e6
        )


if __name__ == "__main__":
    pytest.main([__file__])
