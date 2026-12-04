#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 10:32:00 2026
@author: yessima
"""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pybamm

from batpint.parareal.errors import compute_parareal_errors
from batpint.parareal.parareal import PararealModified
from batpint.parareal.plot import plot_error_per_cycle, plot_error_per_iteration
from batpint.problems.battery import batteryExperiment, make_battery_model, make_parameter_values, make_propagator
from batpint.results import save_results

# Script parameters
model_name = "SPMe"  # DFN or SPMe
half_cell = True
exp = "CCCV"  # GITT or CCCV
nCycles = 1

# Space discretization
var_pts = {
    "x_n": 1,  # points in the negative electrode
    "x_s": 10,  # points in the separator
    "x_p": 10,  # points in the positive electrode
    #"r_n": 10,  # points in the radius of negative electrode
    "r_p": 10,  # points in the radius of positive electrode
}

# Parareal
N = 5  # number of cycles
K = N  # number of iterations

atol = 1e-10
rtolCoarse = 1e-4
rtolFine = 1e-6
solver_options = {
    #"linear_solver":"SUNLinSol_Dense",
    #"jacobian":"dense",
    "max_order_bdf": 5
    }

# define the fine and coarse propagators
fine_propagator = make_propagator(
    half_cell=half_cell,
    exp=exp,
    nCycles=nCycles,
    var_pts=var_pts,
    rtol=rtolFine,
    atol=atol,
    solver_options=solver_options,
    model=model_name,
)
coarse_propagator = make_propagator(
    half_cell=half_cell,
    exp=exp,
    nCycles=nCycles,
    var_pts=var_pts,
    rtol=rtolCoarse,
    atol=atol,
    solver_options=solver_options,
    model=model_name,
)

# initial conditions
tStart = 0
uStart = copy.deepcopy(fine_propagator.u_full)
len_rhs = fine_propagator._last_step_model.len_rhs
len_alg = fine_propagator._last_step_model.len_alg
state_size = uStart.shape[0]

# Pybamm all cycles solution

def make_simulation(nCycles):
    """Create an independent simulation with the selected model."""
    return pybamm.Simulation(
        make_battery_model(model_name, half_cell=half_cell),
        experiment=batteryExperiment(nCycles, expType=exp),
        parameter_values=make_parameter_values(half_cell),
        var_pts=var_pts,
        solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-10, root_tol=1e-10),
    )
# sequential pybamm simulation solution
simAll = make_simulation(N)
solAll = simAll.solve()


# exact numerical solution
UFine = np.empty((N + 1, *uStart.shape), dtype=uStart.dtype)
TFine = np.zeros(N + 1, dtype=uStart.dtype)
UFine[0] = uStart

UAll = np.empty_like(UFine)
TAll = np.zeros_like(TFine)
UAll[0] = uStart
TAll[0] = tStart
for cycle, cycle_sol in enumerate(solAll.cycles):
    last_state = cycle_sol.last_state
    TAll[cycle + 1] = last_state.t[-1]
    UAll[cycle + 1] = np.column_stack(
        (last_state.y[:, -1], last_state.yp[:, -1])
    )

for cycle in range(N):
    # fine propagator
    TFine[cycle + 1], UFine[cycle + 1] = fine_propagator.propagate(t=TFine[cycle], u=UFine[cycle], cycle=cycle)
UFine_diff = UFine[:, :len_rhs, 0]
UFine_alg = UFine[:, len_rhs:, 0]

# Compare the sequential fine propagator against the multi-cycle PyBaMM solve.
fine_solall_time_error = np.abs(TFine - TAll)
fine_solall_state_error = np.max(
    np.abs(UFine[:, :, 0] - UAll[:, :, 0]),
    axis=1,
)
fine_solall_diff_error = np.max(
    np.abs(UFine[:, :len_rhs, 0] - UAll[:, :len_rhs, 0]),
    axis=1,
)
fine_solall_alg_error = (
    np.max(
        np.abs(UFine[:, len_rhs:, 0] - UAll[:, len_rhs:, 0]),
        axis=1,
    )
    if len_alg
    else np.zeros(N + 1)
)
print(f"Maximum Fine vs solAll time error: {np.max(fine_solall_time_error):.6e}")
print(f"Maximum Fine vs solAll state error: {np.max(fine_solall_state_error):.6e}")

# solve parareal
parareal = PararealModified(fine=fine_propagator, coarse=coarse_propagator, coarse_s=coarse_propagator)
try:
    TT, U = parareal.solve(
        t0=tStart,
        u0=uStart,
        K=K,
        N=N,
    )
except Exception as e:
    print(f"Parareal execution failed: {e}")
    raise
# %%
# extract state
# we don't analyze the derivatives of U: UP
# because they are recomputed with every solver step
# Tested when use same U but different UP, results are the same, so we can ignore UP
# UPdiff = np.empty(U.shape, dtype=object)
UU = U[...,0]
Udiff = U[:, :, :len_rhs, 0]
Ualg = U[:, :, len_rhs:, 0]

# compute err between simulation of all cycles and fine sequential propagator
# error at the event points for the Parareal solver
errTT = compute_parareal_errors(TT, TFine)
errTT_max = np.max(errTT, axis=1)  # error in event times for the Parareal solver

errU_diff = compute_parareal_errors(Udiff, UFine_diff)
errU_diff_max = np.max(errU_diff, axis=1)  # error in event times for the Parareal solver

errU = compute_parareal_errors(UU, UFine[:, :, 0])
errU_max = np.max(errU, axis=1)
#%%
results_dir = Path(__file__).resolve().parents[1] / "results" / "parareal"
results_dir.mkdir(parents=True, exist_ok=True)

# plot error
# plot error per iteration
fig_iteration, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 8), sharex=True)
ax_left, ax_right = plot_error_per_iteration(ax_left, ax_right, errTT_max, errU_max, K, N)
ax_left.lines[-1].set_label("Time error")
ax_right.lines[-1].set_label("Full-state error")
ax_right.plot(
    errU_diff_max,
    "--",
    color="blue",
    alpha=0.6,
    label="Differential-state error",
)
ax_left.axhline(
    np.max(fine_solall_time_error),
    color="red",
    linestyle="--",
    label="Fine vs reference solution: time threshold",
)
ax_right.axhline(
    np.max(fine_solall_state_error),
    color="red",
    linestyle="--",
    label="Fine vs reference solution: full-state threshold",
)
ax_right.axhline(
    np.max(fine_solall_diff_error),
    color="red",
    linestyle=":",
    label="Fine vs reference solution: differential threshold",
)
if len_alg:
    errU_alg = compute_parareal_errors(Ualg, UFine_alg)
    errU_alg_max = np.max(errU_alg, axis=1)
    ax_right.plot(
        errU_alg_max,
        ":",
        color="black",
        label="Algebraic-state error",
    )
    ax_right.axhline(
        np.max(fine_solall_alg_error),
        color="red",
        linestyle="-.",
        label="Fine vs reference solution: algebraic threshold",
    )
ax_left.legend(loc="lower left")
ax_right.legend(loc="lower left")


# plot error per cycle
fig_cycle, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 8), sharex=True)
ax_left, ax_right = plot_error_per_cycle(ax_left, ax_right, errTT, errU, K, N)
fig_cycle.legend(handles=ax_left.lines, loc="upper center", ncol=K + 1)
fig_cycle.tight_layout()
plt.show()

#%%
save = False
cycle_figure_path = results_dir / f"parareal_{model_name}_{N}_cycles_per_cycle_rtolF{rtolFine:.0e}.pdf"
iteration_figure_path = results_dir / f"parareal_{model_name}_{N}_cycles_per_iteration_rtolF{rtolFine:.0e}.pdf"

if save:
    fig_iteration.savefig(iteration_figure_path, bbox_inches="tight")
    fig_cycle.savefig(cycle_figure_path, bbox_inches="tight")

    # Store TT directly and flatten U into a table indexed by iteration, window, and state.
    tt_table = np.column_stack((np.arange(K + 1), TT))
    iteration_indices, window_indices, state_indices = np.indices(U.shape[:3])
    u_table = np.column_stack(
        (
            iteration_indices.ravel(),
            window_indices.ravel(),
            state_indices.ravel(),
            U[..., 0].ravel(),
            U[..., 1].ravel(),
        )
    )

    result_path = results_dir / (
        f"parareal_{model_name}_{N}_cycles_K{K}_atol{atol:.0e}"
        f"_rtolF{rtolFine:.0e}_rtolC{rtolCoarse:.0e}.txt"
    )
    save_results(
        result_path,
        metadata={
            "problem": "PyBaMM battery Parareal",
            "model": model_name,
            "half_cell": half_cell,
            "experiment": exp,
            "cycles_per_propagation": nCycles,
            "windows": N,
            "iterations": K,
            "absolute_tolerance": atol,
            "fine_relative_tolerance": rtolFine,
            "coarse_relative_tolerance": rtolCoarse,
            "solver_options": solver_options,
            "spatial_discretization": var_pts,
            "state_size": state_size,
            "differential_state_size": len_rhs,
            "algebraic_state_size": len_alg,
            "TT_shape": TT.shape,
            "U_shape": U.shape,
            "U_last_axis": "state_value, state_derivative",
            "iteration_figure": iteration_figure_path.name,
            "cycle_figure": cycle_figure_path.name,
        },
        datasets={
            "TT": tt_table,
            "U": u_table,
        },
        headers={
            "TT": "iteration\t" + "\t".join(f"window_{i}" for i in range(N + 1)),
            "U": "iteration\twindow\tstate_index\tstate_value\tstate_derivative",
        },
    )


