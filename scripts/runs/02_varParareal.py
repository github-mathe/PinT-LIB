# %%
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from batpint.parareal.errors import compute_parareal_errors
from batpint.parareal.parareal import PararealModified
from batpint.parareal.plot import plot_error_per_cycle, plot_error_per_iteration
from batpint.parareal.timestepper_propagator import TimeStepperPropagator
from batpint.problems.dahlquist import Dahlquist, DahlquistBE, solve_dahlquist_cycles
from batpint.results import save_results

# from batpint.parareal.propagation_state import PropagationState
from batpint.timestepping.timestepper import TimeStepper

# Dahlquist test problem parameters
t_start = 0
u_start = 1 + 0j
ev_Start = 0  # event start cycle
dtNum = 0.001
dtEx = 0.001

# define lam and alpha
def lam(cycle):
    return 1j * (1 + 0.01 * (cycle + ev_Start))

alpha = 6.001  # to avoid resonance regime

# define event and termination functions
def event(t, u, cycle, u_event):
    return np.imag(u) - np.imag(u_event)

def terminate(state):
    return abs(alpha**2 + lam(state.cycle) ** 2) < 1e-12


# Create Dahlquist problem and Backward Euler method
problem = Dahlquist(t_start=t_start, u_start=u_start, lam=lam, alpha=alpha, event=event)
methodNum = DahlquistBE()
# %%
# Solve the Dahlquist problem for a number of cycles and plot the results
# teNum and ueNum are the event times and values for the numerical solution
# teTh and ueTh are the event times and values for the analytical solution

num_cycles = 10  # number of cycles
try:
    tNum, uNum, teNum, ueNum = solve_dahlquist_cycles(
        problem=problem, method=methodNum, dt=dtNum, num_cycles=num_cycles, terminate_cycle=terminate, save_history=True
    )
    tTh, uTh, teTh, ueTh = problem.solve_dahlquist_exact_event_cycles(num_cycles, dt=dtEx)

    # Plotting the results
    plt.plot(uNum.real, uNum.imag, label="Numerical")
    plt.plot(uTh.real, uTh.imag, "--", label="Analytical")
    plt.plot(ueNum.real, ueNum.imag, "o", label=r"$u_{\mathrm{ev}}$ (Numerical)")
    plt.legend(loc="lower left"), plt.xlabel(r"$\Re(u)$"), plt.ylabel(r"$\Im(u)$"), plt.grid()
except Exception as e:
    print(f"An error occurred during the simulation: {e}")

# %%
save = True # set to True to save results
results_dir = Path("/home/yessima/workspace/PinT/results/dahlquist_ode_be/")
if save:  # change this to your desired directory
    common_metadata = {
        "problem": "Dahlquist",
        "alpha": alpha,
        "num_cycles": num_cycles,
        "lambda_by_cycle": [lam(cycle) for cycle in range(num_cycles)]
        }

# error analysis for the Dahlquist problem
dtVals = 1.0 / (10 ** np.arange(1, 6))
err_te = np.zeros_like(dtVals)  # error in event times
err_ue = np.zeros_like(dtVals)  # error in event values

#print(f"{'dt':>5} | {'te':>12} | {'ue':>18}")
try:
    for i, dt in enumerate(dtVals):
        tNum, uNum, teNum, ueNum = solve_dahlquist_cycles(
            problem=problem,
            method=methodNum,
            dt=float(dt),
            num_cycles=num_cycles,
            terminate_cycle=terminate,
        )
        tTh, uTh, teTh, ueTh = problem.solve_dahlquist_exact_event_cycles(num_cycles, dt=float(dt))

        err_te[i] = np.max(np.abs(teNum - teTh))
        err_ue[i] = np.max(np.abs(ueNum - ueTh))
        if save:
            save_results(
                results_dir/f"numerical_results_dt_{dt:.1e}_{num_cycles}_cycles.txt",
                metadata={**common_metadata, "dt": dt},
                datasets={
                    "numerical_solution": np.column_stack((tNum, uNum.real, uNum.imag)),
                    "numerical_events": np.column_stack((teNum, ueNum.real, ueNum.imag))
                          },
                headers={
                    "numerical_solution": "tNum uNum_real uNum_imag",
                    "numerical_events": "teNum ueNum_real ueNum_imag"
                }
            )
            save_results(
                results_dir/f"exact_results_dt_{dt:.1e}_{num_cycles}_cycles.txt",
                metadata={**common_metadata, "dt": dt},
                datasets={
                    "analytical_solution": np.column_stack((tTh, uTh.real, uTh.imag)),
                    "analytical_events": np.column_stack((teTh, ueTh.real, ueTh.imag))
                          },
                headers={
                    "analytical_solution": "tTh uTh_real uTh_imag",
                    "analytical_events": "teTh ueTh_real ueTh_imag"
                }
            )

        #print(f"{dt:12.1e} {err_te[i]:18.6e} {err_ue[i]:18.6e}")
except Exception as e:
    print(f"An error occurred: {e}")
if save:
    save_results(
                    results_dir / f"error_exact_vs_numerical_{num_cycles}_cycles.txt",
                    metadata={**common_metadata, "numerical_solver": methodNum.__class__.__name__, "dt_values": dtVals.tolist()},
                    datasets={"event_errors": np.column_stack((dtVals, err_te, err_ue))},
                    headers={"event_errors": "dt max_event_time_error max_event_state_error"},
                )
# %%
# Plotting the error
plt.figure()
plt.loglog(
    dtVals,
    err_te,
    "--o",
    label=r"$\|t_{\mathrm{e}}^{\mathrm{ex}}"
    r"-t_{\mathrm{e}}^{\mathrm{num}}\|_\infty$",
)
plt.loglog(
    dtVals,
    err_ue,
    "-*",
    label=r"$\|u_{\mathrm{e}}^{\mathrm{ex}}"
    r"-u_{\mathrm{e}}^{\mathrm{num}}\|_\infty$",
)
plt.xlabel(r"$\Delta t$")
plt.ylabel(r"$L_\infty$ error")
plt.grid(True)
plt.legend()
plt.tight_layout()

# %%
# Adaptive Parareal
# Set up Parareal parameters
N = num_cycles  # time windows - coarse time grid
K = N + 1  # Parareal iterations
dtF = 1e-5  # Fine solver's time steps
timestepperF = TimeStepper(problem=problem, method=methodNum, dt=dtF, save_history=False)
propagatorF = TimeStepperPropagator(timestepper=timestepperF, direction=1, terminate_cycle=terminate)
save = True
dtG = 1e-2

# Coarse solver's time steps
timestepperG = TimeStepper(problem=problem, method=methodNum, dt=dtG, save_history=False)
propagatorG = TimeStepperPropagator(timestepper=timestepperG, direction=1, terminate_cycle=terminate)

# solve the Dahlquist problem using Parareal
parareal = PararealModified(fine=propagatorF, coarse=propagatorG, coarse_s=propagatorG)
try:
    TT, U = parareal.solve(t0=t_start, u0=u_start, K=K, N=N)
except Exception as e:
    print(f"Parareal execution failed for dtG={dtG}: {e}")

# %%
# solve with fine solver

teFine = np.zeros(N + 1)  # event times for the fine solver
teFine[0] = t_start
ueFine = np.zeros(N + 1, dtype=complex)  # event values for the fine solver
ueFine[0] = u_start
ctime_fine = np.zeros(N)  # computation time for the fine solver
try:
    for cycle in range(N):
        time_start = time.time()
        teFine[cycle + 1], ueFine[cycle + 1] = propagatorF.propagate(teFine[cycle], ueFine[cycle], cycle)
        time_end = time.time()
        ctime_fine[cycle] = time_end - time_start

except Exception as e:
    print(f"An error occurred during the fine solver simulation: {e}")

# %%
# error analysis for Parareal
dtF_index = np.where(dtVals == dtF)[0][0]

# error at the event points for the fine solver
err_teFine = err_te[dtF_index]  # error in event times for the fine solver
err_ueFine = err_ue[dtF_index]  # error in event values for the fine solver

# error at the event points for the Parareal solver
err_teParareal = compute_parareal_errors(TT, teFine) # error in event times per cycle
err_tePararealmax = np.max(err_teParareal, axis=1) # error in event times for the Parareal solver
err_ueParareal = compute_parareal_errors(U, ueFine) # error in event values per cycle
err_uePararealmax = np.max(err_ueParareal, axis=1) # error in event values for the Parareal solver

# %%
# plot error
# plot error per iteration
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 8), sharex=True)
ax_left, ax_right = plot_error_per_iteration(ax_left, ax_right, err_tePararealmax, err_uePararealmax, K, N)
ax_left.axhline(y=err_teFine, color="red", linestyle="--")
ax_left.legend(labels=["time error", "Fine solver error"], loc="upper right")
ax_right.axhline(y=err_ueFine, color="red", linestyle="--")
ax_right.legend(labels=["state error", "Fine solver error"], loc="upper right")

# %%
# plotting the error vs N points
# plot error per cycle
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 8), sharex=True)
ax_left, ax_right = plot_error_per_cycle(ax_left, ax_right, err_teParareal, err_ueParareal, K, N)
ax_left.axhline(y=err_teFine, color="red", linestyle="--")
ax_right.axhline(y=err_ueFine, color="red", linestyle="--")
fig.legend(handles=ax_left.lines, loc="upper center", ncol=K + 1)
plt.tight_layout()
plt.show()


#%%
# error cost
timestepperF = TimeStepper(problem=problem, method=methodNum, dt=dtF, save_history=False)
propagatorF = TimeStepperPropagator(timestepper=timestepperF, direction=1, terminate_cycle=terminate)
teFine = np.zeros(N + 1)  # event times for the fine solver
teFine[0] = t_start
ueFine = np.zeros(N + 1, dtype=complex)  # event values for the fine solver
ueFine[0] = u_start
ctime_fine = np.zeros(N)  # computation time for the fine solver

dt_values = 1/10**np.arange(1, 10)
dtG_values = dt_values[dt_values >= dtF]  # Coarse solver's time steps greater than fine solver's time step

teCoarse = np.zeros((len(dtG_values), N + 1))  # event times for the coarse solver
teCoarse[:, 0] = t_start
ueCoarse = np.zeros((len(dtG_values), N + 1), dtype=complex)  # event values for the coarse solver
ueCoarse[:, 0] = u_start

ctime_coarse = np.zeros((len(dtG_values), N))  # computation time for the coarse solver

for cycle in range(N):
    time_start = time.time()
    teFine[cycle + 1], ueFine[cycle + 1] = propagatorF.propagate(teFine[cycle], ueFine[cycle], cycle)
    time_end = time.time()
    ctime_fine[cycle] = time_end - time_start

    for i, dtG in enumerate(dtG_values):

        timestepperG = TimeStepper(problem=problem, method=methodNum, dt=float(dtG), save_history=False)
        propagatorG = TimeStepperPropagator(timestepper=timestepperG, direction=1, terminate_cycle=terminate)
        time_start = time.time()
        teCoarse[i, cycle + 1], ueCoarse[i, cycle + 1] = propagatorG.propagate(teCoarse[i, cycle], ueCoarse[i, cycle], cycle)
        time_end = time.time()
        ctime_coarse[i, cycle] = time_end - time_start

err_te = compute_parareal_errors(teCoarse, teFine)  # error in event times per cycle
err_ue = compute_parareal_errors(ueCoarse, ueFine)  # error in event values per cycle

ctime_fine_total = np.sum(ctime_fine)  # total computation time for the fine solver
ctime_coarse_total = np.sum(ctime_coarse, axis=1)  # total computation time for the coarse solver for each dtG

ratio_cost = ctime_coarse_total / ctime_fine_total  # cost ratio of coarse solver to fine solver
ratio_dtG_dtF = dtG_values / dtF  # ratio of coarse solver's time step to fine solver's time step

fig = plt.figure(figsize=(8, 6))
plt.loglog(ratio_dtG_dtF, ratio_cost, "-o", label="Cost ratio (Coarse/Fine)")
plt.xlabel(r"$\Delta t_G / \Delta t_F$")
plt.ylabel("Cost ratio (Coarse/Fine)")
plt.twinx()
plt.loglog(ratio_dtG_dtF, err_te.max(axis=1), "-o", color="orange", label="Time error")
plt.loglog(ratio_dtG_dtF, err_ue.max(axis=1), "-o", color="green", label="State error")
plt.ylabel("Error (max over cycles)")
fig.legend(loc="upper center", ncol=3)
plt.grid(True)
plt.show()

# %%
print("Run Parareal for different timesteps of the coarse solver")


for dtG in dtG_values:

    # Coarse solver's time steps
    timestepperG = TimeStepper(problem=problem, method=methodNum, dt=dtG, save_history=False)
    propagatorG = TimeStepperPropagator(timestepper=timestepperG, direction=1, terminate_cycle=terminate)

    # solve the Dahlquist problem using Parareal
    parareal = PararealModified(fine=propagatorF, coarse=propagatorG, coarse_s=propagatorG)
    try:
        TT, U = parareal.solve(t0=t_start, u0=u_start, K=K, N=N)
    except Exception as e:
        print(f"Parareal execution failed for dtG={dtG}: {e}")

        # error at the event points for the Parareal solver
    err_teParareal = compute_parareal_errors(TT, teFine) # error in event times per cycle
    err_tePararealmax = np.max(err_teParareal, axis=1) # error in event times for the Parareal solver
    err_ueParareal = compute_parareal_errors(U, ueFine) # error in event values per cycle
    err_uePararealmax = np.max(err_ueParareal, axis=1) # error in event values for the Parareal solver
    # save
    if save:
        parareal_values = np.array([
            [k, n, TT[k, n], U[k, n].real, U[k, n].imag]
            for k in range(K + 1)
            for n in range(N + 1)
        ])

        parareal_errors = np.array([
            [k, n, err_teParareal[k, n], err_ueParareal[k, n]]
            for k in range(K + 1)
            for n in range(N + 1)
        ])

        max_errors_per_iteration = np.column_stack((
            np.arange(K + 1),
            err_tePararealmax,
            err_uePararealmax,
        ))

        save_results(
            results_dir / "parareal_results_dtF_{:.1e}_dtG_{:.1e}_{:d}_cycles.txt".format(dtF, dtG, N),
            metadata={
                **common_metadata,
                "dtF": dtF,
                "dtG": dtG,
                "N": N,
                "K": K,
                "reference": "fine solver",
            },
            datasets={
                "parareal_values": parareal_values,
                "errors_by_iteration_and_window": parareal_errors,
                "maximum_errors_per_iteration": max_errors_per_iteration,
            },
            headers={
                "parareal_values": "iteration window time state_real state_imag",
                "errors_by_iteration_and_window": "iteration window time_error state_error",
                "maximum_errors_per_iteration": "iteration max_time_error max_state_error",
            },
        )

