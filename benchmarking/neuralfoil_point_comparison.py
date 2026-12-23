"""
C_L-C_D polar comparison of NeuralFoil vs. XFoil on an out-of-sample airfoil.

By default, NeuralFoil is drawn as one line per model size ("medium" and
"xlarge"). Pass --color-by-confidence to instead draw a single model size
("xlarge") colored by its analysis-confidence output, with a colorbar.
"""

import argparse
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.pretty_plots as p
import matplotlib.pyplot as plt
from aerosandbox.tools.string_formatting import eng_string
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from tqdm import tqdm

from neuralfoil import get_aero_from_airfoil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--color-by-confidence",
    action="store_true",
    help="Color the NeuralFoil polar by analysis confidence (single model size) instead of "
    "drawing one line per model size.",
)
args = parser.parse_args()

af = asb.Airfoil(
    name="HALE_03", coordinates=Path(__file__).parent / "assets" / "hale_03mod.dat"
).to_kulfan_airfoil()
alphas_xfoil = np.linspace(-5, 15, 50)
alphas_nf = np.linspace(-6, 17, 300)
Re_values_to_test = [1e4, 8e4, 2e5, 1e6, 1e8]

# Obtain data
aeros = {}

aeros["xfoil"] = [
    asb.XFoil(
        airfoil=af,
        Re=Re,
        timeout=30,
        max_iter=100,
    ).alpha(alphas_xfoil)
    for Re in tqdm(Re_values_to_test, desc="XFoil")
]

# Confidence mode shows a single model size (colored by confidence); the
# default shows one line per size.
if args.color_by_confidence:
    nf_model_sizes = ["xlarge"]
    nf_linestyles = ["-"]
else:
    nf_model_sizes = ["medium", "xlarge"]
    nf_linestyles = ["--", "-"]

for model_size in nf_model_sizes:
    aeros[model_size] = [
        get_aero_from_airfoil(airfoil=af, alpha=alphas_nf, Re=Re, model_size=model_size)
        for Re in tqdm(Re_values_to_test, desc=f"NeuralFoil {model_size}")
    ]

fig, ax = plt.subplots(figsize=(7, 5))
fig.subplots_adjust(left=0.14, right=0.91, bottom=0.18, top=0.84)
plt.xscale("log")

cmap = LinearSegmentedColormap.from_list(
    "custom_cmap",
    colors=[p.adjust_lightness(c, 0.8) for c in ["orange", "darkseagreen", "dodgerblue"]],
)
colors = cmap(np.linspace(0, 1, len(Re_values_to_test)))
transparency = 0.7

confidence_sm = None  # matplotlib ScalarMappable, captured for the colorbar in confidence mode

for i, (Re, color) in enumerate(zip(Re_values_to_test, colors)):
    if args.color_by_confidence:
        for model_size, linestyle in zip(nf_model_sizes, nf_linestyles):
            nf_aero = aeros[model_size][i]
            lines, confidence_sm, cbar = p.plot_color_by_value(
                nf_aero["CD"],
                nf_aero["CL"],
                c=nf_aero["analysis_confidence"],
                clim=(0.8, 1),
                cmap=LinearSegmentedColormap.from_list(
                    "custom_cmap",
                    colors=[
                        p.adjust_lightness("orange", 1.2),
                        p.adjust_lightness("darkseagreen", 0.9),
                        p.adjust_lightness("dodgerblue", 0.6),
                    ],
                ),
                alpha=transparency,
                zorder=6,
            )
        xfoil_color = "k"
        annotate_color = "k"
    else:
        for model_size, linestyle in zip(nf_model_sizes, nf_linestyles):
            nf_aero = aeros[model_size][i]
            plt.plot(
                nf_aero["CD"],
                nf_aero["CL"],
                linestyle,
                zorder=4,
                color=color,
                alpha=transparency,
            )
        xfoil_color = p.adjust_lightness(color, 0.4)
        annotate_color = p.adjust_lightness(color, 0.8)

    plt.plot(
        aeros["xfoil"][i]["CD"],
        aeros["xfoil"][i]["CL"],
        linestyle=(0, (1, 1.5)),
        linewidth=2.2,
        color=xfoil_color,
        zorder=5,
    )

    annotate_x = np.max(np.array([aero[i]["CD"][-1] for aero in aeros.values()]))
    annotate_y = np.median(np.array([aero[i]["CL"][-1] for aero in aeros.values()]))

    plt.annotate(
        f" ${{\\rm Re}} = \\mathrm{{{eng_string(Re)}}}$",
        xy=(annotate_x, annotate_y),
        color=annotate_color,
        ha="right" if args.color_by_confidence and i == 0 else "left",
        va="center",
        fontsize=10,
    )

if args.color_by_confidence:
    plt.colorbar(confidence_sm, ax=plt.gca(), label="Analysis Confidence", pad=0.063)

plt.annotate(
    text="Note the log-scale on $C_D$, which is unconventional - this\nis used to keep $C_D$ readable given the wide range.",
    xy=(0.01, 0.01),
    xycoords="figure fraction",
    ha="left",
    va="bottom",
    fontsize=8,
    alpha=0.5,
)

legend_handles = [
    Line2D(
        [],
        [],
        color="k",
        linestyle=(0, (1, 1.5)),
        linewidth=2.2,
        label="XFoil (ground truth)",
    ),
    *[
        Line2D([], [], color=color, linestyle=linestyle, label=f'NF "{model_size}"')
        for model_size, linestyle, color in zip(nf_model_sizes, nf_linestyles, colors)
    ],
]

for h in legend_handles:
    h.set_color("k")

plt.legend(
    handles=legend_handles,
    title="Analysis Method",
    loc="lower left",
    fontsize=11,
    labelspacing=0.3,
    columnspacing=1.5,
    handletextpad=0.4,
    framealpha=0.8,
)

plt.xlim()
plt.ylim(bottom=-0.8)

afax = ax.inset_axes([0.76, 0.802, 0.23, 0.23])
afax.fill(
    af.x(), af.y(), facecolor=(0, 0, 0, 0.2), linewidth=1, edgecolor=(0, 0, 0, 0.7)
)
afax.annotate(
    text=f"{af.name} Airfoil",
    xy=(0.5, 0.15),
    xycoords="data",
    ha="center",
    va="bottom",
    fontsize=10,
    alpha=0.7,
)

afax.grid(False)
afax.set_xticks([])
afax.set_yticks([])
afax.set_facecolor((1, 1, 1, 0.5))
afax.set_xlim(-0.05, 1.05)
afax.set_ylim(-0.05, 0.28)
afax.set_aspect("equal", adjustable="box")

plt.suptitle(
    "Comparison of $C_L$-$C_D$ Polar for NeuralFoil vs. XFoil",
    fontsize=16,
    y=0.94,
)
plt.title(f"On {af.name} Airfoil (out-of-sample)", fontsize=12, alpha=0.7)

plt.xlabel("Drag Coefficient $C_D$")
plt.ylabel("Lift Coefficient $C_L$")

savefig = (
    "neuralfoil_point_comparison_with_analysis_confidence.svg"
    if args.color_by_confidence
    else "neuralfoil_point_comparison.svg"
)
p.show_plot(
    None,
    legend=False,
    savefig=savefig,
    savefig_transparent=False,
    rotate_axis_labels=False,
    tight_layout=False,
)
