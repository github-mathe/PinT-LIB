# -*- coding: utf-8 -*-

import numpy as np
import pybamm

from batpint.parareal.errors import tolerance_scaled_error
from batpint.problems.battery import (
    DEFAULT_ATOL,
    batteryExperiment,
    make_battery_model,
    make_parameter_values,
    make_propagator,
)

# Script parameters
model_name = "DFN"  # DFN or SPMe
atol = DEFAULT_ATOL

half_cell = True
exp = "CCCV"  # GITT or CCCV
nCycles = 1
num_cycles = 5
rtol = 1e-6  # use the same relative tolerance for both calculations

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
def make_simulation():
    """Create an independent simulation with the selected model."""
    return pybamm.Simulation(
        make_battery_model(model_name, half_cell=half_cell),
        experiment=batteryExperiment(nCycles, expType=exp),
        parameter_values=make_parameter_values(half_cell),
        var_pts=var_pts,
        solver=pybamm.IDAKLUSolver(rtol=rtol, atol=atol),
    )

sim = make_simulation()

# solve with pybamm propagator
# no pybamm time correction

# starting solutions are none for the first cycle
init_sol = None

# store cycle solutions
solution = []
solution_propagator = []
# store global times per cycle
t_all = []
t_propagator = [0]
# time diff between cycles
t_delta = 0.0

# %%
pybamm_propagator = make_propagator(
    half_cell=half_cell, exp=exp, nCycles=nCycles, var_pts=var_pts, rtol=rtol, atol=atol, model=model_name
)
uStart = pybamm_propagator.u_full
solution_propagator.append(uStart)
state_size = uStart.shape[0]
# compute
for cycle in range(num_cycles):
    tNext, sol_propagator = pybamm_propagator.propagate(
        t=t_propagator[cycle], u=solution_propagator[cycle], cycle=cycle
    )
    t_propagator.append(tNext)
    solution_propagator.append(sol_propagator)
    sol = sim.solve(starting_solution=init_sol)
    cycle_sol = sol.cycles[-1]
    solution.append(cycle_sol)
    sol_end = cycle_sol.last_state.copy()
    # global times of the cycle
    t_global = cycle_sol.t + t_delta
    t_all.append(t_global)
    t_delta = t_global[-1]
    # create a solution object
    # with times 0 and states from the last state of the present solution cycle
    init_sol = pybamm.Solution(
        all_ts=[np.array([0.0])],
        all_ys=[np.array(sol_end.all_ys[-1], copy=True)],
        all_models=[sol_end.all_models[-1]],
        all_inputs=[sol_end.all_inputs[-1]],
        all_yps=[np.array(sol_end.all_yps[-1], copy=True)] if sol_end.all_yps is not None else None,
        t_event=None,
        y_event=None,
        options=sol_end.user_options,
        all_t_evals=None,
    )

# %%
# check cycle end times
t_all_ends = [t[-1] for t in t_all]
diff_t_ends = [t1 - t2 for t1, t2 in zip(t_all_ends, t_propagator[1:])]
print("Difference in end times of cycles: ", np.asarray(diff_t_ends))
# check end states
u_all_ends = [sol.all_ys[-1][:, -1] for sol in solution]
up_all_ends = [sol.all_yps[-1][:, -1] for sol in solution]
u_propagator = [u[:,0] for u in solution_propagator]
up_propagator = [up[:,1] for up in solution_propagator]

diff_u_ends = [np.linalg.norm(u1 - u2, ord=np.inf) for u1, u2 in zip(u_all_ends, u_propagator[1:])]
diff_up_ends = [np.linalg.norm(u1 - u2, ord=np.inf) for u1, u2 in zip(up_all_ends, up_propagator[1:])]
print("Maximum absolute difference in end states per cycle: ", np.asarray(diff_u_ends))
print("Maximum absolute difference in end-state derivatives per cycle: ", np.asarray(diff_up_ends))

#%%
model_name = "DFN"  # DFN or SPMe
solver_options = {
    #"linear_solver":"SUNLinSol_Dense",
    #"jacobian":"dense",
    "max_order_bdf": 5
    }
atol = 1e-10
rtol = 1e-10  # use the same relative tolerance for both calculations
propagator_1 = make_propagator(
    half_cell=half_cell, exp=exp, nCycles=nCycles, var_pts=var_pts, rtol=rtol, atol=atol, model=model_name, solver_options=solver_options
)
propagator_2 = make_propagator(
    half_cell=half_cell, exp=exp, nCycles=nCycles, var_pts=var_pts, rtol=rtol, atol=atol, model=model_name, solver_options=solver_options
)

y_slices_1 = propagator_1._last_step_model.y_slices
for var_name, slice_ in y_slices_1.items():
    y1 = propagator_1.u_full[slice_[0]]
    y2 = propagator_2.u_full[slice_[0]]
    assert np.array_equal(y1, y2), f"Propagators with the same model should have the same initial state for variable {var_name}."


assert np.array_equal(propagator_1.u_full, propagator_2.u_full), "Propagators with the same model should have the same initial state."

t1, u1 = propagator_1.propagate(t=0, u=propagator_1.u_full, cycle=0)
t2, u2 = propagator_2.propagate(t=0, u=propagator_2.u_full, cycle=0)

t3, u3 = propagator_1.propagate(t=t1, u=u1, cycle=1)
t4, u4 = propagator_2.propagate(t=t2, u=u2, cycle=1)
assert np.array_equal(u3, u4), "Propagators with the same model should produce the same output state for the same input state and time."

def var_index(slices):
    """y_slices[var] is a list of slice objects -> one flat index array."""
    return np.concatenate([np.arange(s.start, s.stop) for s in slices])

y_slices_1 = propagator_1._last_step_model.y_slices
idx = {str(name): var_index(sl) for name, sl in y_slices_1.items()}

len_rhs = propagator_1._last_step_model.len_rhs
u_diff = u3[:len_rhs, 0]
v = np.zeros_like(u3)
v[:len_rhs, 0] = u_diff / np.linalg.norm(u_diff, ord=np.inf)
v[len_rhs:,0] = u3[len_rhs:,0]
t6, u6 = propagator_1.propagate(t=t3, u=u3, cycle=2)
reference = u6[:, 0]

for d in np.logspace(-14, 0, 25):
    t5, u5 = propagator_1.propagate(t=t3, u=u3 + d * v, cycle=2)
    state = u5[:, 0]
    dy = state - reference
    scaled_error = tolerance_scaled_error(state, reference, atol=atol, rtol=rtol)

    print(f"--- d = {d:.1e}, total inf-norm: {np.max(np.abs(dy)):.2e}")
    print(f"--- d = {d:.1e}, jacobian: {np.linalg.norm(dy/d):.2e}")
#     for name, ix in idx.items():
#         d_g = dy[ix]
#         reference_norm = np.linalg.norm(reference[ix])
#         relative_error = np.linalg.norm(d_g)
#         if reference_norm > 0:
#             relative_error /= reference_norm
#         elif relative_error > 0:
#             relative_error = np.inf
#         print(
#             f"{name[:40]:40s} "
#             f"inf: {np.max(np.abs(d_g)):.2e}  "
#             f"rms: {np.sqrt(np.mean(np.abs(d_g) ** 2)):.2e}  "
#             f"rel: {relative_error:.2e}  "
#             f"wrms: {np.sqrt(np.mean(scaled_error[ix] ** 2)):.2e}  "
#             f"argmax: {np.argmax(np.abs(d_g))}"
#         )
# # %%
