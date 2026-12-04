from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pybamm

from batpint.problems.battery import (
    batteryExperiment,
    make_battery_model,
    make_parameter_values,
)

results_dir = Path(__file__).resolve().parents[1] / "results" / "baseCase_results"
results_dir.mkdir(parents=True, exist_ok=True)

# Script parameters
model_name = "DFN"  # DFN or SPMe
atol = 1e-6

half_cell = True
exp = "CCCV"  # GITT or CCCV
nCycles = 1
num_cycles = 3
rtol = 1e-4  # use the same relative tolerance for both calculations

# Space discretization
var_pts = {
    "x_n": 1,  # points in the negative electrode
    "x_s": 10,  # points in the separator
    "x_p": 10,  # points in the positive electrode
    "r_n": 10,  # points in the radius of negative electrode
    "r_p": 10,  # points in the radius of positive electrode
}

# %%
# Run script
def make_simulation(nCycles):
    """Create an independent simulation with the selected model."""
    return pybamm.Simulation(
        make_battery_model(model_name, half_cell=half_cell),
        experiment=batteryExperiment(nCycles, expType=exp),
        parameter_values=make_parameter_values(half_cell),
        var_pts=var_pts,
        solver=pybamm.IDAKLUSolver(rtol=rtol, atol=atol),
    )
# sequential pybamm simulation solution
simAll = make_simulation(num_cycles)
solAll = simAll.solve()


# Extract states
# solAll contains cycle solutions, which contain protocol steps' solution

last_model = solAll.all_models[-1]

differential_slices = {
    var.name: last_model.y_slices[var]
    for var in last_model.rhs
}

algebraic_slices = {
    var.name: last_model.y_slices[var]
    for var in last_model.algebraic
}

differential_variables = list(differential_slices)
algebraic_variables = list(algebraic_slices)
output_variables = ["Voltage [V]"]

#%%
quick_plot = pybamm.QuickPlot(
        solAll.cycles,
        output_variables=["Voltage [V]"],
        time_unit="hours",
        figsize=(12, 8),
        labels=["Cycle 1", "Cycle 2", "Cycle 3"]
    )

quick_plot.plot(t=solAll.t[-1], dynamic=False)
plt.grid(True)
plt.gcf().savefig(results_dir / "base_case_voltage.pdf", dpi=300, bbox_inches="tight")
colors = quick_plot.colors
# %%
fig, ax = plt.subplots(figsize=(8, 5))

for i, cycle in enumerate(solAll.cycles):
    t = cycle.t

    voltage = cycle["Voltage [V]"](t)
    capacity = cycle["Discharge capacity [A.h]"](t)

    ax.plot(capacity, voltage, label=f"Cycle {i + 1}", color=colors[i], linestyle=quick_plot.linestyles[i])

ax.set_xlabel("Discharge capacity [Ah]")
ax.set_ylabel("Voltage [V]")
ax.legend()
ax.grid(True)

fig.tight_layout()
plt.gcf().savefig(results_dir / "base_case_cap_vs_voltage.pdf", dpi=300, bbox_inches="tight")


# %%
fig, ax = plt.subplots(figsize=(8, 5))

for i, cycle in enumerate(solAll.cycles):
    t = cycle.t

    voltage = cycle["Voltage [V]"](t)
    capacity = cycle["Throughput capacity [A.h]"](t)

    ax.plot(capacity, voltage, label=f"Cycle {i + 1}",color=colors[i], linestyle=quick_plot.linestyles[i])

ax.set_xlabel("Throughput capacity [Ah]")
ax.set_ylabel("Voltage [V]")
ax.legend()
ax.grid(True)

fig.tight_layout()
plt.gcf().savefig(results_dir / "base_case_Thcap_vs_voltage.pdf", dpi=300, bbox_inches="tight")

#%%
# plot states

variables = (
    differential_variables
    + algebraic_variables
    + output_variables
    + ["Current [A]"]
)

# Final state of each cycle
cycle_end_states = [
    cycle.last_state for cycle in solAll.cycles
]

# Figure layout
nrows = 2
ncols = int(np.ceil(len(variables) / nrows))

fig, axes = plt.subplots(
    nrows, ncols,
    figsize=(10, 3 * nrows),
    squeeze=False
)

axes = axes.flatten()

for ax, name in zip(axes, variables):

    for n, state in enumerate(cycle_end_states):

        var = state[name]
        values = np.asarray(var.entries)[..., -1]

        label = f"Cycle {n+1}"

        if values.ndim == 0:

            # Scalar variable
            ax.plot(n+1, values, "o", label=label, color=colors[n], linestyle=quick_plot.linestyles[n])
            ax.set_xlabel("Cycle number")
            ax.set_xticks(range(1, len(cycle_end_states)+1))

        elif values.ndim == 1:

            # Spatially distributed variable
            x = var.mesh.nodes

            if len(x) != len(values):
                x = var.mesh.edges

            ax.plot(x * 1e6, values, label=label,color=colors[n], linestyle=quick_plot.linestyles[n])
            ax.set_xlabel(r"$x$ [$\mu$m]")

        elif values.ndim == 2:

            # Solid particle concentration
            # Select the last point in the electrode
            r = var.mesh.nodes
            c_s = values[:, -1]

            ax.plot(r * 1e6, c_s, label=label, color=colors[n], linestyle=quick_plot.linestyles[n])
            ax.set_xlabel(r"$r$ [$\mu$m]")

        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3)

# Remove unused subplots
for ax in axes[len(variables):]:
    ax.set_visible(False)

# Common legend
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="upper center",
    ncol=len(cycle_end_states)
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(results_dir/ "cycle_end_states.pdf", bbox_inches="tight")
plt.show()
