<p align="center">
    <img src="https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/media/neuralfoil_logo.svg" width="800" />
</p>

by [Peter Sharpe](https://peterdsharpe.github.io) (<pds [at] mit [dot] edu>)

[![Downloads](https://pepy.tech/badge/neuralfoil)](https://pepy.tech/project/neuralfoil)
[![Monthly Downloads](https://pepy.tech/badge/neuralfoil/month)](https://pepy.tech/project/neuralfoil)
[![Build Status](https://github.com/peterdsharpe/NeuralFoil/workflows/Tests/badge.svg)](https://github.com/peterdsharpe/NeuralFoil/actions/workflows/run-pytest.yml)
[![PyPI](https://img.shields.io/pypi/v/neuralfoil)](https://pypi.org/project/NeuralFoil/)
[![License: MIT](https://img.shields.io/badge/License-MIT-g.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2503.16323-b31b1b.svg)](https://arxiv.org/abs/2503.16323)
-----

**NeuralFoil** is a tool for rapid aerodynamics analysis of airfoils, similar to [XFoil](https://web.mit.edu/drela/Public/web/xfoil/). NeuralFoil is [a hybrid of physics-informed machine learning techniques and analytical models, leveraging domain knowledge](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/paper/out/main.pdf). Its learned core is trained on a broad [synthetic XFoil dataset](#geometry-parameterization-and-training-data).

NeuralFoil is available here as a pure Python+NumPy standalone (trained in PyTorch, runtime-executed in NumPy) and directly models subsonic compressibility. It is also [available within AeroSandbox](#extended-features-transonics-post-stall-control-surface-deflections), which adds features such as control-surface deflections, post-stall coverage, and transonic extensions. Together they provide **viscous, compressible airfoil aerodynamics for (nearly) any airfoil, across 360° angle of attack and a broad Reynolds-number range, all very quickly**. NeuralFoil is guaranteed to return an answer (no non-convergence issues), is vectorized, and is C<sup>∞</sup>-continuous except at a few limits, where it is still C<sup>1</sup> (critical for gradient-based optimization). For aerodynamics experts, it also gives fine-grained boundary-layer control (N<sub>crit</sub>, forced trips) and information (θ, H, u<sub>e</sub>/V<sub>∞</sub>, and pressure distributions).

A unique feature is that NeuralFoil also assesses its own trustworthiness, yielding an [`"analysis_confidence"`](#accuracy) output: queries where flow is sensitive or strongly out-of-distribution are flagged (though for Mach number [only from about Mach 1](#valid-range)). The confidence also falls toward 0 for airfoils whose sides cross, which XFoil can't analyze. This is especially useful for design optimization, where [constraining this uncertainty metric](https://github.com/peterdsharpe/AeroSandbox/blob/master/tutorial/06%20-%20Aerodynamics/02%20-%20AeroSandbox%202D%20Aerodynamics%20Tools/02%20-%20NeuralFoil%20Optimization.ipynb) ensures designs are [robust to small changes in shape and flow conditions.](https://web.mit.edu/drela/OldFiles/Public/papers/Pros_Cons_Airfoil_Optimization.pdf)

NeuralFoil is [~90x faster than XFoil for a single analysis, and ~2000x faster for multipoint analysis](#speed), all with [minimal loss in accuracy compared to XFoil](#accuracy). Due to the diversity of training data and the embedding of several physics-based invariants, [this accuracy is seen even on out-of-distribution airfoils](#accuracy) (i.e., airfoils it wasn't trained on). More comparisons to XFoil are [here](#xfoil-benefit-question). NeuralFoil aims to be lightweight, with [minimal dependencies](#dependencies-question) and a [small and easily-understood code-base](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/neuralfoil/main.py) (<500 lines of user-facing code).

```
pip install neuralfoil
```

![input-output diagram](https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/media/io_diagram/neuralfoil_io.png)

(The above figure is an excerpt from the [author's PhD thesis](#citing-neuralfoil). Control surfaces and the critical Mach number come from [AeroSandbox's interface](#extended-features-transonics-post-stall-control-surface-deflections) to NeuralFoil.)

**[For documentation, tutorials, and a live demo in your browser, see here](https://peterdsharpe.github.io/NeuralFoil/)**

**[For example usage of NeuralFoil, see here](https://github.com/peterdsharpe/AeroSandbox/tree/master/tutorial/06%20-%20Aerodynamics/02%20-%20AeroSandbox%202D%20Aerodynamics%20Tools)**

**[For more technical details, validation cases, and case studies, see the pre-print of the NeuralFoil paper](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/paper/out/main.pdf).** ([Citation info here](#citing-neuralfoil)). The paper describes NeuralFoil 0.3; the neural networks and their training data have changed since.

## Overview

NeuralFoil comes with 5 different neural network models, with increasing levels of complexity:

<div align="center">
    <table>
     <tr>
        <td>"xsmall"</td>
        <td>"small"</td>
        <td>"medium"</td>
        <td>"large"</td>
        <td>"xlarge"</td>
     </tr>
    </table>
</div>

This spectrum offers a tradeoff between accuracy and computational cost.

Using NeuralFoil is dead-simple, and also offers several possible "entry points" for inputs. Here's an example showing this:

```python
import neuralfoil as nf
import numpy as np

aero = nf.get_aero_from_dat_file(  # You can use a .dat file as an entry point
    filename="/path/to/my_airfoil_file.dat",
    alpha=5,  # Angle of attack [deg]
    Re=5e6,  # Reynolds number [-]
    mach=0.3,  # Freestream Mach number [-]
    model_size="large",  # The default; optionally choose a faster or a more accurate model.
)

aero = nf.get_aero_from_coordinates(  # You can use xy airfoil coordinates as an entry point
    coordinates=n_by_2_numpy_ndarray_of_airfoil_coordinates,  # `Re` is per unit length of these
    alpha=np.linspace(-25, 25, 1000),  # Vectorize across any operating-condition input
    Re=5e6,
    mach=0.3,
)

aero = nf.get_aero_from_airfoil(  # You can use an airfoil name as an entry point
    airfoil="naca4412",  # Any NACA 4-digit or UIUC airfoil name, an AeroSandbox `Airfoil`, or a list
    alpha=5,
    Re=5e6,
)

# Scalar coefficients stay at the top level; transition locations are structured:
# aero["transition"]["upper"]
# Each result has the shape of your inputs: a number here, an array for `alpha=np.linspace(...)`.
# Inputs broadcast like NumPy arrays: `alpha` of shape (21, 1) and `Re` of shape (3,) give a table.
# A list of airfoils broadcasts, too: `airfoil=["naca4412", "e387"], alpha=[5, 3]` has two results.

# Boundary-layer distributions are opt-in (they make the smaller models up to 2x slower),
# so request them explicitly:
aero = nf.get_aero_from_airfoil(
    airfoil="naca4412",
    alpha=5,
    Re=5e6,
    include_boundary_layer=True,
)
# aero["boundary_layer"]["upper"]["ue_over_vinf"]    # shape (32,), or (n_cases, 32) for arrays
```

By default (`include_boundary_layer=False`) NeuralFoil returns confidence, aerodynamic
coefficients, and transition locations, and skips the wide boundary-layer projection; the
scalar predictions are identical either way.

### Valid Range

NeuralFoil's training data covers angles of attack up to about ±40°, Mach numbers up to 0.7, and mostly Reynolds numbers from 10<sup>3</sup> to 10<sup>8</sup>. Outside this range NeuralFoil still returns an answer, but it can be wrong by orders of magnitude: for example, the drag that `"small"` predicts diverges beyond roughly ±50°, and that of `"xlarge"` beyond roughly ±60° or Mach 1. The `"analysis_confidence"` output is nearly zero at such angles of attack, and from about Mach 1. [AeroSandbox's interface](#extended-features-transonics-post-stall-control-surface-deflections) to NeuralFoil covers the full 360° range of angle of attack.

### Upgrading from NeuralFoil 0.3

Most code for NeuralFoil 0.3 still runs. The old result keys and model sizes show a `DeprecationWarning` that gives the new name. `dict(aero)`, `aero.copy()`, and the `sol(aero)` of an AeroSandbox optimization have the new keys only.

| In 0.3 | Now |
| --- | --- |
| `aero["Top_Xtr"]`, `aero["Bot_Xtr"]` | `aero["transition"]["upper"]`, `aero["transition"]["lower"]` |
| `aero["upper_bl_theta_0"]`, `aero["upper_bl_theta_1"]`, ... | `aero["boundary_layer"]["upper"]["theta"]`, with the 32 stations in the last dimension |
| `aero["upper_bl_H_0"]`, ... | `aero["boundary_layer"]["upper"]["H"]` |
| `aero["upper_bl_ue/vinf_0"]`, ... | `aero["boundary_layer"]["upper"]["ue_over_vinf"]` |
| Arrays of length 1 for scalar inputs | Numbers. `aero["CL"][0]` still works, with a `DeprecationWarning`. Loops, `len()`, `np.concatenate()`, and an index on a computed value such as `aero["CL"] / aero["CD"]` do not: remove them, or pass `alpha=[5]` to get arrays. PyTorch needs `float(aero["CL"])` |
| Boundary layer always returned | Only with `include_boundary_layer=True`. Without it, reading an old key such as `aero["upper_bl_H_0"]` evaluates the model a second time |
| `get_aero_from_airfoil(airfoil, 5, 1e6, 9)` | `get_aero_from_airfoil(airfoil, 5, 1e6, n_crit=9)`: arguments after `Re` are keyword-only |
| Loops over `aero`, and `pd.DataFrame(aero)`, see flat keys | They see the new keys, some of which hold dictionaries, so `pd.DataFrame(aero)` no longer gives one row per case. For arrays, `pd.DataFrame({key: aero[key] for key in ("CL", "CD", "CM")})` does |
| JAX and PyTorch arrays gave NumPy results | They give arrays of the same library, in a plain dictionary with the new keys only |
| No Mach number | `mach=0.3` |
| Python 3.10+ | Python 3.11+ |
| 8 model sizes, `"xxsmall"` to `"xxxlarge"` | 5 model sizes, `"xsmall"` to `"xlarge"`. `"xxsmall"`, `"xxlarge"` and `"xxxlarge"` select `"xsmall"`, `"large"` and `"xlarge"`, which are faster and more accurate. The same name is a different network, so choose again from the [table below](#speed). The default is `"large"`; it was `"xlarge"` |

`aero["CM"]` is the moment about (0.25, 0) in the coordinates that you give. For airfoils drawn away from their usual position (leading edge at the origin, unit chord along the x-axis), NeuralFoil 0.3 ignored the angle of attack and the chord when it moved the moment to this point, so `aero["CM"]` changes for them.

## Performance

### Accuracy

Qualitatively, NeuralFoil tracks XFoil very closely across a wide range of α and Re values. In the figure below, we compare the performance of NeuralFoil to XFoil on C<sub>L</sub>, C<sub>D</sub> polar prediction. Notably, the airfoil analyzed here was developed "from scratch" for a [real-world aircraft development program](https://www.prnewswire.com/news-releases/electra-flies-solar-electric-hybrid-research-aircraft-301633713.html) and is completely separate from [the airfoils used during NeuralFoil's training](#geometry-parameterization-and-training-data), so NeuralFoil isn't cheating by "memorizing" this airfoil's performance. Each color in the figure below represents analyses at a different Reynolds number.

<a name="clcd-polar"></a>

<p align="center">
    <img src="https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/benchmarking/neuralfoil_point_comparison.svg" width="1000" />
</p>

NeuralFoil is typically accurate to within a few percent of XFoil's predictions. Note that this figure is on a truly out-of-sample airfoil, so airfoils that are closer to the training set will have even more accurate results.

NeuralFoil also [has the benefit of smoothing out XFoil's "jagged" predictions](#xfoil-benefit-question) (for example, near C<sub>L</sub> = 1.4 at Re = 80k) in cases where XFoil is not reliably converging, which would otherwise make optimization difficult. On that note, NeuralFoil will also give you an `"analysis_confidence"` output, which is a measure of uncertainty. Below, we show the same figure as before, but color the NeuralFoil results by analysis confidence. This illustrates how regions with delicate or uncertain aerodynamic behavior are flagged.

<p align="center">
	<img src="https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/benchmarking/neuralfoil_point_comparison_with_analysis_confidence.svg" width="1000" />
</p>

Due to domain knowledge embedded into its architecture, NeuralFoil is unusually capable of accurate generalization well beyond its training data. For example, the figure below shows that NeuralFoil can predict aerodynamics on airfoils with control surface deflections - closely up to about 15°, and with the right trends far beyond - despite the fact that none of NeuralFoil's training samples have deflected control surfaces. More details on this benchmark setup are available in the [NeuralFoil whitepaper](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/paper/out/main.pdf).

<p align="center">
    <img src="https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/studies/control_surface_accuracy.svg" width="700" />
</p>

### Speed

In the table below, we quantify the performance of the NeuralFoil ("NF") models with respect to XFoil more precisely. At a basic level, we care about two things:

- **Accuracy**: how close are the predictions to XFoil's?
- **Computational Cost**: how long does it take to run?

This table details both considerations for the current model family. Accuracy is measured on 358 airfoils from the UIUC database that never appear in the training data themselves, although most training shapes are blends and perturbations of airfoils from that database. They were used only to choose among the final fine-tuned candidates of each size (two to ten per size), and they are analyzed with XFoil at ordinary operating conditions (Re of 2×10<sup>5</sup>, 10<sup>6</sup>, and 5×10<sup>6</sup>; α from −4° to 12°; N<sub>crit</sub> = 9; incompressible), over the 8,487 cases where XFoil converged. XFoil gets the same smoothed shape that NeuralFoil sees ([18 Kulfan parameters](#geometry-parameterization-and-training-data)); with the airfoil's original coordinates in XFoil, the typical difference in drag is about 4% rather than 1%. All runtimes are from one server CPU, and will vary by machine. NeuralFoil runs on eight cores with the default `include_boundary_layer=False`, either one case per call or 100,000 cases in one vectorized call, and starts from Kulfan parameters (a name or coordinates add about 0.5 ms per call); XFoil runs one case at a time with its default 160 panels. (Every size is monotone: each larger model is both slower and more accurate than the one before it.)

<table><thead><tr><th>Aerodynamics Model</th><td colspan="4" align="center"><b>Mean Absolute Error (MAE) with respect to XFoil</b></td><td colspan="2" align="center"><b>Runtime</b></td></tr></thead><tbody><tr><td></td><td>Lift Coeff.<br>C<sub>L</sub></td><td>Fractional Drag Coeff.<br>ln(C<sub>D</sub>)&nbsp;&nbsp;&nbsp;†</td><td>Moment Coeff.<br>C<sub>M</sub></td><td>Transition Locations<br>x<sub>tr</sub>/c</td><td>1 case</td><td>100,000 cases</td></tr>
<tr><td>NF "xsmall"</td><td>0.012</td><td>0.039</td><td>0.0024</td><td>0.028</td><td>0.17 ms</td><td>0.23 sec</td></tr>
<tr><td>NF "small"</td><td>0.008</td><td>0.023</td><td>0.0015</td><td>0.012</td><td>0.18 ms</td><td>0.32 sec</td></tr>
<tr><td>NF "medium"</td><td>0.005</td><td>0.016</td><td>0.0010</td><td>0.007</td><td>0.22 ms</td><td>0.64 sec</td></tr>
<tr><td>NF "large"</td><td>0.004</td><td>0.011</td><td>0.0007</td><td>0.004</td><td>0.37 ms</td><td>1.41 sec</td></tr>
<tr><td>NF "xlarge"</td><td>0.003</td><td>0.009</td><td>0.0004</td><td>0.003</td><td>1.09 ms</td><td>2.99 sec</td></tr>
<tr><td>XFoil</td><td>0</td><td>0</td><td>0</td><td>0</td><td>33 ms</td><td>55 min</td></tr>
</tbody></table>

> † The deviation of ln(C<sub>D</sub>) can be thought of as "the typical relative error in C<sub>D</sub>". For example, if the mean absolute error (MAE) of ln(C<sub>D</sub>) is 0.020, you can think of it as "typically, drag is accurate to within 2.0% of XFoil."

A better way to look at this tradeoff against XFoil is to assess speedup *while controlling for equivalent accuracy*. (After all, [it is usually trivial to get a speedup if you don't care about accuracy - just use a coarser discretization](https://x.com/shoyer/status/1362301955243057154).) This is shown in the plot below, where we vary the accuracy "knobs" for both XFoil and NeuralFoil - discretization resolution for XFoil, and model size for NeuralFoil. As shown here, NeuralFoil achieves a 30x to 200x speedup over XFoil for a given level of accuracy, if a single analysis is run. For batched analyses, the vectorization advantage of NeuralFoil can result in speedups of 500x to 4,000x at the same accuracy. More details on this benchmark setup are available in the [NeuralFoil whitepaper](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/paper/out/main.pdf).

![Speed-accuracy trade against XFoil](https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/studies/speed_vs_xfoil_at_constant_accuracy/speed_vs_accuracy_tradeoff.svg)

Based on these performance numbers, you can select the right tradeoff between accuracy and computational cost for your application. The default is `"large"`, which is more accurate than the default of NeuralFoil 0.3 at a similar runtime. For analysis (polars, simulation, single-point checks), `"xlarge"` is the most accurate choice. **For gradient-based design optimization, start with `"medium"` or `"large"`**: in 14 XFoil-verified optimization tests, these two almost always returned designs whose verified drag matched their own prediction within a few percent, typically in a few seconds or less, while `"xlarge"` was "exploited" by the optimizer in 5 of the tests, into regions where it under-predicts drag by more than 10%. Constraining `analysis_confidence` helps but does not fully prevent this, so verify optimized designs with XFoil.

In addition to accuracy vs. speed, another consideration when choosing the right model is what you're trying to use NeuralFoil for. Larger models will be more complicated ("less parsimonious," as the math kids would say), which means that they may have more "wiggles" in their outputs as they track XFoil's physics more closely. This might be undesirable for gradient-based optimization. On the other hand, larger models will be able to capture a wider range of airfoils (e.g., nonsensical, weirdly-shaped airfoils that might be seen mid-optimization), so larger models could have a benefit in that sense. If you try a specific application and have better/worse results with a specific model, let me know by opening a GitHub issue!

## Airfoil Shape Optimization using NeuralFoil

NeuralFoil can be used for airfoil shape optimization, in conjunction with [AeroSandbox](https://www.github.com/peterdsharpe/AeroSandbox). An example airfoil design optimization result is given in the [NeuralFoil whitepaper](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/paper/out/main.pdf), with [code here](https://github.com/peterdsharpe/AeroSandbox/blob/master/tutorial/06%20-%20Aerodynamics/02%20-%20AeroSandbox%202D%20Aerodynamics%20Tools/02%20-%20NeuralFoil%20Optimization.ipynb). Here, we optimize an airfoil shape for a human-powered aircraft. This is a drag-minimization problem, subject to lift and pitching moment constraints, and manufacturing limits - full details in the paper. 

![daedalus_optimization.svg](https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/benchmarking/daedalus_optimization.svg)

Here, NeuralFoil achieves performance comparable to expert-designed airfoils. The entire optimization process takes roughly 30 seconds on a PC; optimization studies with a lower NeuralFoil `model_size` value can run as quick as half a second. Notably, if the problem formulation is well-posed, NeuralFoil will not "over-optimize" to achieve a solution that performs well at on-design conditions but very poorly when off-design. Compared to optimization by simple wrapping of XFoil with a gradient-based optimizer, the resulting airfoils achieve better aerodynamic performance due to the [ragged nature of XFoil's gradients](https://websites.umich.edu/~mdolaboratory/pdf/Adler2022c.pdf). And, compared to [wrapping XFoil with a gradient-free optimizer](https://github.com/jxjo/Xoptfoil2), NeuralFoil-based optimization is much faster.

### Derivatives

NeuralFoil computes in the array library of its inputs, so [JAX](https://docs.jax.dev), [PyTorch](https://pytorch.org), and [CasADi](https://web.casadi.org/) can all give you exact derivatives. For example, JAX can differentiate the drag with respect to the angle of attack and every point on the airfoil:

```python
import aerosandbox as asb
import jax
import neuralfoil as nf

def drag(alpha, coordinates):
    return nf.get_aero_from_coordinates(coordinates, alpha=alpha, Re=5e6)["CD"]

coordinates = asb.Airfoil("naca4412").coordinates
CD, (dCD_dalpha, dCD_dcoordinates) = jax.value_and_grad(drag, argnums=(0, 1))(5.0, coordinates)
```

This works for all numeric inputs, also inside `jax.jit`, and `jax.vmap` evaluates many airfoils at once. (JAX uses single precision unless you turn on `jax_enable_x64`.) PyTorch tensors work in the same way, also on a GPU and in `torch.compile`. The outputs are arrays of the same library. With NumPy alone, you can use the complex-step method for all inputs except coordinates.

AeroSandbox's optimization problems use CasADi, and get these derivatives automatically. To use CasADi yourself, pass symbols for the operating conditions or the Kulfan shape parameters (coordinates can't be symbols), then differentiate the outputs:

```python
import aerosandbox as asb
import casadi as ca
import neuralfoil as nf
import numpy as np

kulfan_parameters = asb.KulfanAirfoil("naca4412").kulfan_parameters

# Use symbols for the inputs that you want derivatives with respect to
alpha = ca.MX.sym("alpha")
upper_weights = ca.MX.sym("upper_weights", 8)

CD = nf.get_aero_from_kulfan_parameters(
    kulfan_parameters | {"upper_weights": upper_weights},
    alpha=alpha,
    Re=5e6,
)["CD"]

# Build this function once, then call it for any values of these inputs
gradient = ca.Function(
    "gradient",
    [alpha, upper_weights],
    [ca.jacobian(CD, alpha), ca.jacobian(CD, upper_weights)],
)
dCD_dalpha, dCD_dweights = gradient(5, kulfan_parameters["upper_weights"])
dCD_dweights = np.ravel(dCD_dweights)  # CasADi returns its own matrix type
```

Inside a `casadi.Opti` problem (as in AeroSandbox), NeuralFoil is one block whose derivatives come from NumPy. This makes exact Hessians several times faster, but such a problem can't be compiled (`jit=True`, `generate()`). With plain `MX` symbols, as above, NeuralFoil stays an ordinary CasADi graph.

### Arrays of other libraries

An array library can compute NeuralFoil itself, in one step: AeroSandbox 5's optimizations do so, and make NeuralFoil one block with exact derivatives. `get_aero_from_kulfan_parameters()` (and so every entry point) calls `type(x).__neuralfoil__(x, inputs, model_size, include_boundary_layer, **options)` for an input `x` whose type has this method, with no `options` so far. It asks only if no input is a matrix of CasADi, each such input in their order, and takes the first answer that is not `NotImplemented`:

- `inputs`: a list of the 24 inputs, each a number or an array of the cases: `"upper_weights_0"` to `"upper_weights_7"`, `"lower_weights_0"` to `"lower_weights_7"`, `"leading_edge_weight"`, `"TE_thickness"`, `"alpha"` (degrees), `"Re"`, `"mach"`, `"n_crit"`, `"xtr_upper"`, `"xtr_lower"`, in this order.
- `model_size`: one of `nf.MODEL_SIZES`; `include_boundary_layer`: a bool.
- `options`: later versions of NeuralFoil may pass more, by name. A method that gets one it does not know returns `NotImplemented`.

The method returns `NotImplemented`, or an array whose last axis has the outputs, after the axes of the cases: `"analysis_confidence"`, `"CL"`, `"CD"`, `"CM"`, and the transitions `"upper"` and `"lower"`; with the boundary layer, 192 more, at the 32 stations each: `"theta"`, `"H"` and `"ue_over_vinf"` of the upper side, then the same of the lower side. The values must be NeuralFoil's own. NeuralFoil puts them in its dictionary; if every such input returns `NotImplemented`, it computes in the library itself. These names and the order of the inputs and outputs stay the same through all 0.4.x releases.

## Extended Features (transonics, post-stall, control surface deflections)

NeuralFoil directly models subsonic Mach effects: pass `mach` to any analysis entry point. For features beyond that scope, consider using NeuralFoil via [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox) (specifically, through [`asb.Airfoil.get_aero_from_neuralfoil()`](https://github.com/peterdsharpe/AeroSandbox/blob/8ad83aa4e4e40c503884c722143b7730c08089fa/aerosandbox/geometry/airfoil/airfoil.py#L607)). This provides several extensions:

* **Transonic and supersonic extensions**. AeroSandbox evaluates NeuralFoil at Mach 0, and applies its own compressibility corrections, with critical-Mach and wave-drag models. Accuracy is less reliable beyond the drag-divergence Mach number, although it still [agrees reasonably closely when compared to RANS CFD](https://github.com/peterdsharpe/AeroSandbox/blob/master/studies/WingTransonics/compare_methods.py).
* **Post-stall aerodynamics** (i.e., truly 360 degree range of α). This is useful for applications like wind turbine blades or propeller roots, where the airfoil may be operating at high angles of attack.
* **Control surface deflections**. Currently only trailing-edge control surface deflections are supported in AeroSandbox's NeuralFoil interface.

Validation cases for all three features are given in the [NeuralFoil whitepaper](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/paper/out/main.pdf).

## Installation

[Install from PyPI](https://pypi.org/project/NeuralFoil/) with `pip install neuralfoil`. To upgrade from NeuralFoil 0.3, use `pip install --upgrade neuralfoil`; this also upgrades AeroSandbox, since NeuralFoil 0.4 needs AeroSandbox 4.3 or later.

<a name="dependencies-question"></a>
To run models, NeuralFoil currently requires minimal dependencies:

* Python 3.11+
* [NumPy](https://numpy.org/)
* [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox) 4.3+ (installed automatically)

## Geometry Parameterization and Training Data

#### Geometry Parameterization

<a name="parameterization-question"></a>

As a user, you can give an airfoil in many different formats—for example, by name, as a set of (x, y) coordinates, as a .dat file, or as an AeroSandbox `Airfoil` object. However, under the hood, NeuralFoil parameterizes the airfoil geometry using the CST (Kulfan) parameterization. (You can also directly pass in Kulfan parameters if preferred.)

The airfoil shape fed into NeuralFoil's neural networks is in the form of an 8-parameter-per-side CST (Kulfan) parameterization, with Kulfan's added leading-edge-modification (LEM) and trailing-edge thickness parameter. This gives a total of (8 * 2 + 1 + 1) = 18 parameters to describe a given airfoil shape.

<p align="center">
    <img src="https://raw.githubusercontent.com/peterdsharpe/NeuralFoil/HEAD/media/kulfan_parameterization_illustration.svg" width="700" />
</p>

For more details on this parameterization, or why it is a good choice, read:

- [D. A. Masters, "Geometric Comparison of Aerofoil Shape Parameterization Methods", AIAA Journal, 2017.](https://arc.aiaa.org/doi/pdf/10.2514/1.J054943)
- The seminal paper on the CST (Kulfan) parameterization technique: [Brenda Kulfan, "Universal Parametric Geometry Representation Method"](https://www.brendakulfan.com/research)

To convert between airfoil coordinates and the CST parameterization, use the following functions:

```python
from aerosandbox.geometry.airfoil.airfoil_families import (
    get_kulfan_parameters,
    get_kulfan_coordinates,
)
```

with documentation [here](https://aerosandbox.readthedocs.io/en/master/autoapi/aerosandbox/geometry/airfoil/airfoil_families/index.html) or in the source ([here](https://github.com/peterdsharpe/AeroSandbox/blob/8ad83aa4e4e40c503884c722143b7730c08089fa/aerosandbox/geometry/airfoil/airfoil_families.py#L128), [here](https://github.com/peterdsharpe/AeroSandbox/blob/8ad83aa4e4e40c503884c722143b7730c08089fa/aerosandbox/geometry/airfoil/airfoil_families.py#L265)).

#### Training Data

To be written, but in the meantime [see here](https://github.com/peterdsharpe/NeuralFoil/tree/HEAD/training) for details on the [synthetic data generation](https://github.com/peterdsharpe/NeuralFoil/tree/HEAD/training/training_data) and [training processes](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/training/train.py). The packaged models also went through fine-tuning stages that are not in this repository, so training with these scripts alone gives less accurate models. Training data is not (yet) uploaded to GitHub, but will be soon - need to set up Git LFS, as it's many gigabytes. Contact me if you need it sooner.

The [NeuralFoil whitepaper](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/paper/out/main.pdf) gives full details on the training data and test/train split of NeuralFoil 0.3.

## FAQs

Will NeuralFoil be integrated directly into [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox)?

> [It already is](#extended-features-transonics-post-stall-control-surface-deflections)! NeuralFoil directly handles subsonic Mach effects; AeroSandbox layers on features such as post-stall and transonic extensions ([demo](https://github.com/peterdsharpe/AeroSandbox/blob/master/tutorial/06%20-%20Aerodynamics/02%20-%20AeroSandbox%202D%20Aerodynamics%20Tools/01%20-%20NeuralFoil.ipynb)). The goal is to keep NeuralFoil useful as a small stand-alone module as well. This simplifies dependencies for non-design applications (e.g., flight simulation and real-time control), and makes ports to other languages easier.

<a name="xfoil-benefit-question"></a>
Why not just use XFoil directly?

> XFoil is a truly excellent piece of aerospace software engineering and is the gold standard of airfoil analysis, for good reason. When its assumptions hold (airfoils in subsonic flow without massive separation), [**XFoil's accuracy actually exceeds that of RANS CFD**](https://www.sciencedirect.com/science/article/abs/pii/S1270963816300839), yet it has ~1000x lower computational cost. XFoil shines in particular for human-in-the-loop airfoil design. However, XFoil is not the right tool for all applications, for a few reasons:
> 
> - XFoil exhibits hysteresis: you can get slightly different solutions (for the same airfoil, α, and Re) depending on whether you sweep α up or down, as Newton iteration is resumed from the last converged solution and uniqueness is not guaranteed. This hysteresis can be a big problem for design optimization.
> - XFoil is not differentiable, in the sense that it doesn't tell you how performance changes w.r.t. airfoil shape (via, for example, an adjoint). NeuralFoil does, with [exact derivatives from JAX, PyTorch, or CasADi](#derivatives). In contrast, gradient options for Fortran code (the language XFoil is in) either don't exist or are significantly less advanced (e.g., Tapenade). The most promising option for XFoil is probably [CMPLXFOIL](https://github.com/mdolab/CMPLXFOIL), which computes complex-step (effectively, forward-mode) gradients. However, even if you can get a gradient from XFoil, it still may not be very useful, because...
> - [XFoil's solutions intrinsically lack C<sup>1</sup>-continuity](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/studies/nf_vs_xf_smoothness_demo.svg). NeuralFoil, by contrast, is guaranteed to be C<sup>∞</sup>-continuous by construction (except at a few limits, where it is still C<sup>1</sup>: for example, its transition locations approach 0 and 1 smoothly). This is critical for gradient-based optimization.
>   - Even if one tries to compute gradients of XFoil's outputs by finite-differencing or complex-stepping, these gradients are often inaccurate.
>   - Notably, this is *not* just due to limited precision of XFoil's reported outputs - even at arbitrary floating point precision, its actual mathematical formulation is fundamentally not C<sup>1</sup>-continuous.
>   - A bit into the weeds, but: this comes down to how XFoil handles transition (onset of turbulence). XFoil does a cut-cell approach on the transitioning interval, and while this specific cut-cell implementation restores C<sup>0</sup>-continuity (i.e., transition won't truly "jump" from one node to another discretely), gradients of the laminar and turbulent BL closure functions still change at the cell interface due to the differing BL parameters (H and Re<sub>θ</sub>) from node to node. This loses C<sup>1</sup> continuity, causing a "ragged" polar at the microscopic level. In theory C<sup>1</sup>-continuity could be restored by [also blending the BL shape variables through the transitioning cell interval](https://dspace.mit.edu/handle/1721.1/119272) (intermittency), but that unleashes some ugly integrals and is not done in XFoil.
>     - For more on this, see [Adler, Gray, and Martins, "To CFD or not to CFD?..."](http://websites.umich.edu/~mdolaboratory/pdf/Adler2022c.pdf), Figure 7.
> - While XFoil is ~1000x faster than RANS CFD, NeuralFoil [can be another ~1000x faster to evaluate than XFoil](#performance). NeuralFoil is also much easier to interface with on a memory level than XFoil, which means you won't find yourself I/O bound from file reading/writing like you will with XFoil. ([Memory interfacing with XFoil is possible](https://github.com/DARcorporation/xfoil-python), but rare.)
> - XFoil is not vectorized, which exacerbates the speed advantage of a (vectorized) neural network when analyzing large batches of airfoil cases simultaneously.
> - XFoil is not guaranteed to produce a solution, and often crashes when "ambitious" calculations are attempted. By contrast, NeuralFoil will always produce *an* answer, even if less accurate (and in these cases, the "analysis_confidence" metric will warn you that these results are dubious). In some applications, XFoil's occasional non-convergence is okay or even desirable; in others, that's a deal-breaker. Example applications where this is a problem include:
>   - Real-time control, where one wants to estimate forces (e.g., for a MPC trajectory), but you can't have the controller crash if XFoil fails to converge or hangs the CPU.
>   - Flight simulation: similar to real-time control where "a less-accurate answer" is much better than "no answer."
>   - Design optimization, where the optimizer needs "an answer" in order to recover from a bad design point and send the search back to a reasonable design.
> - XFoil can be a serious pain to compile from source, which is often required if running on Mac or Linux (i.e., all supercomputers, some lab computers). NeuralFoil is pure Python and NumPy, so it's easy to install and run anywhere.

Why not use a neural network trained on RANS CFD instead?

> This is a cool idea too, and it has been done (See [Bouhlel, He, and Martins, "Scalable gradient-enhanced artificial..."](https://link.springer.com/article/10.1007/s00158-020-02488-5))! The fundamental challenge here, of course, is the cost of training data. RANS CFD is much more expensive than XFoil, so it's much harder to get sufficient training data to build a neural network that will generalize well out-of-sample. For example, in the linked work by Bouhlel et al., the authors trained a neural network on 42,000 RANS CFD runs (and they were sweeping over Mach as well, so the data becomes even sparser). XFoil's lower cost lets NeuralFoil cover a much larger "span" of the airfoil design space, which is critical for accurate predictions on out-of-sample airfoils.
> 
> One advantage of a RANS CFD approach over the NeuralFoil XFoil approach is, of course, transonic modeling. NeuralFoil directly learns subsonic Mach effects from XFoil data, but it does not resolve transonic flow physics. AeroSandbox can extend NeuralFoil with critical-Mach and wave-drag models, but predictions are fundamentally less reliable in the transonic range. The tradeoff is that the much larger training data set allows NeuralFoil to be more accurate in the subsonic range, where [XFoil is actually usually more accurate than RANS CFD](https://www.sciencedirect.com/science/article/abs/pii/S1270963816300839).

What's the underlying neural network architecture used in NeuralFoil? In what sense is it "physics-informed"?

> Surprisingly basic: the learned core is a residual MLP whose depth and width vary by model size. Its activation is Squareplus,
> ```math
> \phi(z) = \frac{z + \sqrt{z^2 + 1}}{2}.
> ```
> An input projection first produces
> ```math
> h_0 = \phi\left(W_\mathrm{in}x + b_\mathrm{in}\right).
> ```
> The first two-layer residual block consumes that activated representation directly,
> ```math
> h_1 = h_0 + W_{0,2}\phi\left(W_{0,1}h_0 + b_{0,1}\right) + b_{0,2},
> ```
> while the remaining blocks preactivate their inputs,
> ```math
> h_{k+1} = h_k + W_{k,2}\phi\left(W_{k,1}\phi(h_k) + b_{k,1}\right) + b_{k,2}, \qquad k \ge 1.
> ```
> A final affine map produces the output. Overall, each network maps a 26-dimensional input latent vector to a 198-dimensional output latent vector. The second affine map in every residual block is initialized to zero, so each block initially acts as the identity. All learned maps are dense; there are no normalization layers or fixed residual scaling factors. Squareplus preserves C<sup>∞</sup>-continuity.
>
> * xsmall: 2 residual blocks, 56 wide.
> * small:  3 residual blocks, 58 wide.
> * medium: 4 residual blocks, 92 wide.
> * large:  5 residual blocks, 168 wide.
> * xlarge: 4 residual blocks, 392 wide.
>
> Physics enters through the representation and structural constraints: physically chosen input and output coordinates, exact airfoil-reflection symmetry, and an input-distribution correction to analysis confidence. NeuralFoil is therefore physics-informed, but it is not a [PINN](https://en.wikipedia.org/wiki/Physics-informed_neural_networks); it does not train against a governing-equation residual.
>
> Spiritually, NeuralFoil's performance is perhaps ~75% attributable to classical fluid dynamics knowledge embedded into the architecture, and 25% due to the learned core.

Could you make NeuralFoil more accurate, relative to XFoil, by a) increasing the shape parameterization dimensionality or b) increasing the neural network size?

> Yes. *But you probably don't actually want to make it more accurate*—and not for any of the reasons that ML engineers would typically cite (slower runtime or increased data requirements). This may sound puzzling, so let's unpack this.
>
> NeuralFoil's true goal is to serve as a *useful tool* for practical aerospace engineers to design airfoils that physically work well in real-world applications—you should be able to take a NeuralFoil airfoil, actually go fly it, and get similar performance. Critically, this goal is different than just accuracy alone. As stated by Mark Drela (MIT; author of XFoil) in personal correspondence about NeuralFoil:
> 
> > The reason why the NeuralFoil-optimized airfoil does not exhibit the 
point-optimization problem seen in the Pros & Cons paper is likely because 
of its smaller geometry design space. The small separation-bubble sized bumps
which cause the problem cannot appear in this space. **In practice, this is 
likely a nice feature and not a bug.**  [You] might want to mention this because 
it's not obvious.
> 
> On its highest-offered accuracy setting ("xlarge"), NeuralFoil's surrogate error can already fall below the modeling uncertainty of XFoil on conventional cases. Further decreasing error against XFoil may therefore make for attractive surrogate metrics without meaningfully improving accuracy with respect to reality or practical utility.
> 
> A third reason is that, as you increase the neural network size, you increase the risk of overfitting to XFoil's inherent non-smoothness. We specifically do not want this, as the airfoil design optimization case study shows that XFoil's non-smoothness can be a significant problem for gradient-based optimization. Limiting the parameter count essentially low-pass filters the learned mapping, which is desirable. 

## Acknowledgements

NeuralFoil's models up to version 0.3 were trained on [MIT Supercloud](https://supercloud.mit.edu/), a high-performance computing cluster operated by the MIT Lincoln Laboratory Supercomputing Center (LLSC).

## License

NeuralFoil is licensed under [the MIT license](https://github.com/peterdsharpe/NeuralFoil/blob/HEAD/LICENSE.txt).

## Citing NeuralFoil

If you use NeuralFoil in your research, please cite:

The NeuralFoil paper ([arXiv:2503.16323](https://arxiv.org/abs/2503.16323)):

```bibtex
@misc{neuralfoil_paper,
  title = {{NeuralFoil}: An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning},
  author = {Peter Sharpe and R. John Hansman},
  year = {2025},
  eprint = {2503.16323},
  archivePrefix = {arXiv},
  primaryClass = {physics.flu-dyn},
  url = {https://arxiv.org/abs/2503.16323},
}
```

The tool itself (this repository):

```bibtex
@misc{neuralfoil,
  author = {Peter Sharpe},
  title = {{NeuralFoil}: An airfoil aerodynamics analysis tool using physics-informed machine learning},
  year = {2023},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/peterdsharpe/NeuralFoil}},
}
```

And [the author's PhD thesis](https://dspace.mit.edu/handle/1721.1/157809), which has an extended chapter that serves as the primary long-form documentation for the tool:

```bibtex
@phdthesis{aerosandbox_phd_thesis,
   title = {Accelerating Practical Engineering Design Optimization with Computational Graph Transformations},
   author = {Sharpe, Peter D.},
   school = {Massachusetts Institute of Technology}, 
   year = {2024},
}
```
