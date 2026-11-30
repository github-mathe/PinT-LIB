"""Tests for the Dahlquist problem: exact solution, numerical methods, and Parareal."""

import numpy as np
import pytest

from batpint.parareal.parareal import PararealModified
from batpint.parareal.timestepper_propagator import TimeStepperPropagator
from batpint.problems.dahlquist import (
    Dahlquist,
    DahlquistBE,
    DahlquistExact,
    solve_dahlquist_cycles,
)
from batpint.timestepping.timestepper import TimeStepper


def _make_problem():
    lam = lambda cycle: 1j * (1 + 0.01 * cycle)
    alpha = 6.001

    def event(t, u, cycle, u_event):
        return np.imag(u) - np.imag(u_event)

    return Dahlquist(t_start=0, u_start=1 + 0j, lam=lam, alpha=alpha, event=event)


def _terminate(state):
    lam_val = 1j * (1 + 0.01 * state.cycle)
    return abs(6.001**2 + lam_val**2) < 1e-10


# --- Exact solution tests ---


def test_dahlquist_exact_event_samples_match_local_solution():
    """Each sampled cycle uses its event's time, state, and coefficient."""
    problem = _make_problem()
    t_all, u_all, t_ev, u_ev = problem.solve_dahlquist_exact_event_cycles(num_cycles=3, dt=0.05)
    assert np.all(np.diff(t_ev) > 0), "Event times must be monotonically increasing"
    np.testing.assert_allclose(u_all[[0, -1]], u_ev[[0, -1]], rtol=0, atol=1e-12)
    for cycle in range(3):
        in_cycle = (t_all > t_ev[cycle]) & (t_all <= t_ev[cycle + 1])
        u_check = problem.solve_dahlquist_exact_local(t_all[in_cycle], cycle, t_ev[cycle], u_ev[cycle])
        np.testing.assert_allclose(u_all[in_cycle], u_check, rtol=0, atol=1e-12)
        assert u_all[in_cycle][-1] == pytest.approx(u_ev[cycle + 1], abs=1e-12)


@pytest.mark.parametrize(
    "invalid_args",
    [
        {"num_cycles": -1},
        {"dt": 0},
        {"dt": -0.1},
        {"event_step": 0},
        {"event_step": -0.1},
        {"max_cycle_duration": 0},
        {"max_cycle_duration": -1},
    ],
)
def test_exact_event_cycles_reject_invalid_arguments(invalid_args):
    problem = _make_problem()
    with pytest.raises(ValueError, match="nonnegative|positive"):
        problem.solve_dahlquist_exact_event_cycles(**{"num_cycles": 1, **invalid_args})


def test_dahlquist_exact_step_is_exact():
    """DahlquistExact.step should reproduce the analytical solution at t+h."""
    problem = _make_problem()
    method = DahlquistExact()
    lam = problem.params["lam"]
    alpha = problem.params["alpha"]

    # Start at t=0, u=1+0j; step to t=0.5
    t, u, h, cycle = 0.0, 1.0 + 0j, 0.5, 0
    u_next = method.step(t=t, u=u, h=h, rhs=None, jacobian=None, cycle=cycle, lam=lam, alpha=alpha)
    u_exact = problem.solve_dahlquist_exact_local(t + h, cycle, t_start=0, u_start=problem.u_start)
    assert abs(u_next - u_exact) < 1e-12, f"Exact step mismatch: {u_next} vs {u_exact}"

    # Step from a mid-cycle point
    t2, u2 = 1.0, problem.solve_dahlquist_exact_local(1.0, cycle, t_start=0, u_start=problem.u_start)
    u_next2 = method.step(t=t2, u=u2, h=0.3, rhs=None, jacobian=None, cycle=0, lam=lam, alpha=alpha)
    u_exact2 = problem.solve_dahlquist_exact_local(t2 + 0.3, cycle, t_start=0, u_start=problem.u_start)
    assert abs(u_next2 - u_exact2) < 1e-12


@pytest.mark.parametrize("lam, alpha", [(1j, 1.0), (-1j, 1.0), (1j, -1.0), (-1j, -1.0)])
def test_exact_local_rejects_resonance(lam, alpha):
    problem = Dahlquist(t_start=0, u_start=1 + 0j, lam=lambda cycle: lam, alpha=alpha)

    with pytest.raises(ValueError, match="(?i)resonance") as error:
        problem.solve_dahlquist_exact_local(0.5, cycle=3, t_start=0, u_start=1 + 0j)

    assert "cycle=3" in str(error.value)


@pytest.mark.parametrize("lam", [1j * (1 + 1e-12), 1j * (1 - 1e-12), -1j * (1 + 1e-12), 1j * (1 + 1e-5), -0.01 + 1j])
def test_exact_methods_allow_near_resonant_detuned_or_damped_coefficients(lam):
    problem = Dahlquist(t_start=0, u_start=1 + 0j, lam=lambda cycle: lam, alpha=1)

    solution = problem.solve_dahlquist_exact_local(np.array([0.0, 0.5]), cycle=0, t_start=0, u_start=1 + 0j)
    stepped = DahlquistExact().step(t=0, u=1 + 0j, h=0.5, rhs=None, jacobian=None, cycle=0, lam=problem.params["lam"], alpha=1)

    assert np.all(np.isfinite(solution))
    assert np.isfinite(stepped)
    assert solution[0] == pytest.approx(1 + 0j, abs=1e-9)


def test_exact_event_cycles_detect_resonance_in_later_cycle():
    problem = Dahlquist(
        t_start=0,
        u_start=1 + 0j,
        lam=lambda cycle: 1j * (cycle + 1),
        alpha=2,
        event=lambda t, u, cycle, u_event: u.imag - u_event.imag,
    )

    with pytest.raises(ValueError, match="(?i)resonance") as error:
        problem.solve_dahlquist_exact_event_cycles(2, dt=0.05)

    assert "cycle=1" in str(error.value)


def test_exact_step_rejects_resonance_in_requested_cycle():
    method = DahlquistExact()

    with pytest.raises(ValueError, match="(?i)resonance") as error:
        method.step(t=0, u=1 + 0j, h=0.1, rhs=None, jacobian=None, cycle=1, lam=lambda cycle: 1j * (cycle + 1), alpha=2)

    assert "cycle=1" in str(error.value)


@pytest.mark.parametrize("lam", [0, 2j, -0.5])
def test_exact_zero_forcing_uses_homogeneous_solution_including_zero_coefficient(lam):
    t_start, u_start = 1.2, 2 - 0.3j
    times = np.array([t_start, 1.5, 2.0])
    lam_function = lambda cycle: lam
    problem = Dahlquist(t_start=t_start, u_start=u_start, lam=lam_function, alpha=0)

    exact = problem.solve_dahlquist_exact_local(times, cycle=0, t_start=t_start, u_start=u_start)
    stepped = DahlquistExact().step(
        t=t_start, u=u_start, h=0.8, rhs=None, jacobian=None, cycle=0, lam=lam_function, alpha=0
    )

    np.testing.assert_allclose(exact, u_start * np.exp(lam * (times - t_start)), rtol=0, atol=1e-14)
    assert stepped == pytest.approx(exact[-1], abs=1e-14)


def test_exact_event_cycles_recover_unforced_periods_from_nonzero_start():
    """Returning upward to the initial level takes one full unforced period."""
    t_start, u_start = 1.25, 1 + 0.4j
    frequencies = 1 + 0.2 * np.arange(4)
    problem = Dahlquist(
        t_start=t_start,
        u_start=u_start,
        lam=lambda cycle: 1j * frequencies[cycle],
        alpha=0,
        event=lambda t, u, cycle, u_event: u.imag - u_event.imag,
    )

    t_all, u_all, t_event, u_event = problem.solve_dahlquist_exact_event_cycles(4, dt=0.05)

    expected_times = np.r_[t_start, t_start + np.cumsum(2 * np.pi / frequencies)]
    np.testing.assert_allclose(t_event, expected_times, rtol=0, atol=1e-10)
    np.testing.assert_allclose(u_event, u_start, rtol=0, atol=1e-10)
    assert t_all[0] == t_start
    assert t_all[-1] == t_event[-1]
    assert np.all(np.diff(t_all) > 0)
    assert np.max(np.diff(t_all)) <= 0.05 + 1e-12
    np.testing.assert_allclose(u_all[[0, -1]], u_start, rtol=0, atol=1e-10)


def test_exact_forced_cycles_follow_upward_events_instead_of_homogeneous_periods():
    """Forcing shifts crossings, and lambda must switch at those crossings."""
    problem = _make_problem()
    _, _, t_event, u_event = problem.solve_dahlquist_exact_event_cycles(20, dt=0.05)
    frequencies = 1 + 0.01 * np.arange(20)
    t_period = np.r_[problem.t_start, problem.t_start + np.cumsum(2 * np.pi / frequencies)]

    assert np.all(np.diff(t_event) > 5)
    np.testing.assert_allclose(t_event[1:3], [6.283364763329381, 12.49420197509729], rtol=0, atol=1e-10)
    np.testing.assert_allclose(u_event.imag, 0, rtol=0, atol=1e-10)
    assert np.all(frequencies * u_event[1:].real > 0)
    assert np.max(np.abs(t_event - t_period)) > 0.02


def test_exact_event_endpoint_accuracy_does_not_depend_on_plot_sampling():
    problem = _make_problem()
    coarse_t, _, coarse_events, coarse_states = problem.solve_dahlquist_exact_event_cycles(3, dt=0.2)
    fine_t, _, fine_events, fine_states = problem.solve_dahlquist_exact_event_cycles(3, dt=0.002)

    assert len(fine_t) > len(coarse_t)
    np.testing.assert_allclose(coarse_events, fine_events, rtol=0, atol=1e-12)
    np.testing.assert_allclose(coarse_states, fine_states, rtol=0, atol=1e-12)


def test_exact_event_cycles_require_an_event_function():
    problem = Dahlquist(t_start=0, u_start=1 + 0j, lam=lambda cycle: 1j, alpha=0)

    with pytest.raises(ValueError, match="event"):
        problem.solve_dahlquist_exact_event_cycles(1)


def test_exact_event_cycles_report_unreachable_crossing():
    problem = Dahlquist(
        t_start=0,
        u_start=1 + 0j,
        lam=lambda cycle: 1j,
        alpha=0,
        event=lambda t, u: u.imag - 2,
    )

    with pytest.raises(RuntimeError, match="event|crossing"):
        problem.solve_dahlquist_exact_event_cycles(1, max_cycle_duration=8)


def test_exact_event_zero_cycles_return_initial_state():
    t_all, u_all, t_event, u_event = _make_problem().solve_dahlquist_exact_event_cycles(0)

    np.testing.assert_array_equal(t_all, [0])
    np.testing.assert_array_equal(t_event, [0])
    np.testing.assert_array_equal(u_all, [1 + 0j])
    np.testing.assert_array_equal(u_event, [1 + 0j])


# --- Backward Euler convergence ---


def test_backward_euler_converges_to_exact():
    """Backward Euler with decreasing dt should converge to the exact solution."""
    problem = _make_problem()
    num_cycles = 3
    dt_vals = [1e-1, 1e-2, 1e-3]
    errors = []

    _, _, _, ue_exact = solve_dahlquist_cycles(
        problem=problem,
        method=DahlquistExact(),
        dt=1e-4,
        num_cycles=num_cycles,
        terminate_cycle=_terminate,
        save_history=False,
    )

    for dt in dt_vals:
        _, _, _, ue_num = solve_dahlquist_cycles(
            problem=problem,
            method=DahlquistBE(),
            dt=dt,
            num_cycles=num_cycles,
            terminate_cycle=_terminate,
            save_history=False,
        )
        errors.append(np.max(np.abs(ue_num - ue_exact)))

    assert errors[-1] < errors[0], f"BE should converge as dt decreases: {errors}"


def test_dahlquist_be_step_formula():
    """DahlquistBE step should match the analytical one-step formula."""
    method = DahlquistBE()
    lam = lambda cycle: 1j
    alpha = 6.0
    t, u, h, cycle = 0.0, 1.0 + 0j, 0.01, 0
    u_next = method.step(t=t, u=u, h=h, rhs=None, jacobian=None, cycle=cycle, lam=lam, alpha=alpha)
    expected = (u + h * np.sin(alpha * (t + h))) / (1 - h * lam(cycle))
    assert abs(u_next - expected) < 1e-15


# --- Parareal on Dahlquist ---


def test_parareal_converges_on_dahlquist():
    """Parareal should converge: error at last iteration < error at first iteration."""
    problem = _make_problem()
    N, K = 3, 3
    dtF, dtG = 1e-3, 1e-2

    tsF = TimeStepper(problem=problem, method=DahlquistBE(), dt=dtF, save_history=False)
    tsG = TimeStepper(problem=problem, method=DahlquistBE(), dt=dtG, save_history=False)
    pF = TimeStepperPropagator(timestepper=tsF, direction=1, terminate_cycle=_terminate)
    pG = TimeStepperPropagator(timestepper=tsG, direction=1, terminate_cycle=_terminate)

    # Fine reference
    _, _, teFine, _ = solve_dahlquist_cycles(
        problem=problem,
        method=DahlquistBE(),
        dt=dtF,
        num_cycles=N,
        terminate_cycle=_terminate,
        save_history=False,
    )

    parareal = PararealModified(fine=pF, coarse=pG, coarse_s=pG)
    TT, U = parareal.solve(t0=0, u0=1.0 + 0.0j, K=K, N=N)

    assert TT.shape == (K + 1, N + 1)
    assert U.shape == (K + 1, N + 1)

    # Error in event times should decrease across iterations
    err_per_iter = [np.max(np.abs(TT[k, 1:] - teFine[1:])) for k in range(K + 1)]
    assert err_per_iter[-1] <= err_per_iter[0] + 1e-12, f"Parareal should not get worse: {err_per_iter}"


# --- Problem validation ---


def test_problem_param_validation():
    """Problem functions must start with (t, u) arguments."""
    from batpint.problems.base_problem import Problem

    with pytest.raises(ValueError, match="must start with arguments"):
        Problem(t_start=0, u_start=1, rhs=lambda x, y: x + y)


def test_problem_stores_params():
    """Extra kwargs should be stored in params dict."""
    from batpint.problems.base_problem import Problem

    p = Problem(t_start=0, u_start=1, rhs=lambda t, u, alpha: alpha * u, alpha=2.0)
    assert p.params["alpha"] == 2.0
    assert p.rhs_params == ("alpha",)
