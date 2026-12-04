# -*- coding: utf-8 -*-

import matplotlib.pyplot as plt
import numpy as np

from batpint.problems.battery import make_propagator

# Script parameters
model_name = "DFN"  # DFN or SPMe
atol = 1e-6

half_cell = True
exp = "CCCV"  # GITT or CCCV
nCycles = 1
num_cycles = 10
rtol = 1e-4  # use the same relative tolerance for both calculations

# Space discretization
var_pts = {
    "x_n": 1,  # points in the negative electrode
    "x_s": 10,  # points in the separator
    "x_p": 10,  # points in the positive electrode
    "r_n": 10,  # points in the radius of negative electrode
    "r_p": 10,  # points in the radius of positive electrode
}

# Propagate cycles and compare with perturbed initial states.
pybamm_propagator = make_propagator(
    half_cell=half_cell, exp=exp, nCycles=nCycles, var_pts=var_pts, rtol=rtol, atol=atol, model=model_name
)

uStart = pybamm_propagator.u_full
y_slices = pybamm_propagator._last_step_model.y_slices
rhs_variables = pybamm_propagator._last_step_model.rhs

differential_slices = {variable: y_slices[variable] for variable in rhs_variables}
algebraic_variables = pybamm_propagator._last_step_model.algebraic
algebraic_slices = {
    variable: y_slices[variable] for variable in algebraic_variables
}
len_rhs = pybamm_propagator._last_step_model.len_rhs
differential_variables = [variable.name for variable in differential_slices]
algebraic_variables = [variable.name for variable in algebraic_slices]


def variable_indices(variable_slices, variable_name, component=None):
    for variable, slices in variable_slices.items():
        if variable.name == variable_name:
            indices = np.concatenate([
                np.arange(state_slice.start, state_slice.stop)
                for state_slice in slices
            ])
            if component is None:
                return indices
            if not 0 <= component < len(indices):
                raise IndexError(
                    f"Component {component} is out of range for {variable_name!r}."
                )
            return indices[component:component + 1]

    available = ", ".join(sorted(variable.name for variable in variable_slices))
    raise ValueError(
        f"Unknown state variable {variable_name!r}. Available variables: {available}"
    )


def perturb_state(state, indices, epsilon):
    perturbed_state = state.copy()
    perturbed_state[indices, 0] += epsilon
    return perturbed_state


u_cycles = np.empty((num_cycles + 1, *uStart.shape), dtype=uStart.dtype)
t_cycles = np.zeros(num_cycles + 1, dtype=uStart.dtype)
u_cycles[0] = uStart

# Compute baseline cycles once and reuse them for each variable perturbation.
for cycle in range(num_cycles):
    t_cycles[cycle + 1], u_cycles[cycle + 1], _ = pybamm_propagator.solve(
        t=t_cycles[cycle],
        u=u_cycles[cycle].copy(),
        cycle=cycle,
    )

def compute_perturbation_results(variable_slices, variable_names, epsilons):
    results = {}
    for variable_name in variable_names:
        perturb_indices = variable_indices(variable_slices, variable_name)
        max_diff_differential = np.zeros_like(epsilons)
        max_diff_algebraic = np.zeros_like(epsilons)
        max_diff_time = np.zeros_like(epsilons)

        for cycle in range(num_cycles):
            baseline = u_cycles[cycle + 1][:, 0]
            for i, epsilon in enumerate(epsilons):
                u_perturbed = perturb_state(
                    u_cycles[cycle], perturb_indices, epsilon
                )
                t_perturbed, u_perturbed_next, _ = pybamm_propagator.solve(
                    t=t_cycles[cycle],
                    u=u_perturbed,
                    cycle=cycle,
                )

                diff = np.abs(u_perturbed_next[:, 0] - baseline)
                max_diff_differential[i] = max(
                    max_diff_differential[i], np.max(diff[:len_rhs])
                )
                max_diff_algebraic[i] = max(
                    max_diff_algebraic[i], np.max(diff[len_rhs:])
                )
                max_diff_time[i] = max(
                    max_diff_time[i],
                    abs(t_perturbed - t_cycles[cycle + 1]),
                )

        results[variable_name] = (
            max_diff_differential,
            max_diff_algebraic,
            max_diff_time,
        )
    return results


def plot_perturbation_results(results, title, epsilons):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 9))
    axes[0].set_ylabel("Max differential-state difference")
    axes[1].set_ylabel("Max algebraic-state difference")
    axes[2].set_ylabel("End-time difference")
    axes[2].set_xlabel("Perturbation epsilon")
    for variable_name, (diff_differential, diff_algebraic, diff_time) in results.items():
        axes[0].semilogx(epsilons, diff_differential, marker="o", label=variable_name)
        axes[1].semilogx(epsilons, diff_algebraic, marker="o", label=variable_name)
        axes[2].semilogx(epsilons, diff_time, marker="o", label=variable_name)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()


state_groups = {
    "differential": differential_slices,
    "algebraic": algebraic_slices,
}

#%%
epsilons = np.geomspace(1e-16, 1e-1, 20)


# single variable
perturb_group = "differential"  # "differential" or "algebraic"
variables_to_perturb = ["Positive particle concentration [mol.m-3]"]
cs_idx = variable_indices(differential_slices, variables_to_perturb[-1])
if perturb_group not in state_groups:
    raise ValueError(f"Unknown perturbation group: {perturb_group!r}")

results = compute_perturbation_results(
    state_groups[perturb_group], variables_to_perturb, epsilons
)
plot_perturbation_results(
    results,
    f"Perturb {perturb_group} variable(s): {', '.join(variables_to_perturb)}",
    epsilons,
)

#%%
# all
results_diff_all = compute_perturbation_results(
    state_groups["differential"], differential_variables, epsilons
)
plot_perturbation_results(
    results_diff_all,
    f"Perturb differential variable(s): {', '.join(differential_variables)}",
    epsilons,
)

results_alg_all = compute_perturbation_results(
    state_groups["algebraic"], algebraic_variables, epsilons
)
plot_perturbation_results(
    results_alg_all,
    f"Perturb algebraic variable(s): {', '.join(algebraic_variables)}",
    epsilons,
)

plt.show()

#%%

