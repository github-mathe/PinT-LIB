import numpy as np
from scipy.optimize import brentq

from batpint.parareal.timestepper_propagator import TimeStepperPropagator
from batpint.problems.base_problem import Problem
from batpint.time_integration.base_method import IntegrationMethod
from batpint.timestepping.timestepper import TimeStepper


def check_dahlquist_resonance(lam, alpha, cycle=None):
    """Reject resonance/near resonance for the nonresonant benchmark formula.

    For nonzero real alpha, resonance is lambda = +/- i*alpha.
    """
    if alpha == 0:
        return
    denominator = alpha**2 + lam**2
    if denominator == 0:
        raise ValueError(
            f"Dahlquist resonance or near resonance at cycle={cycle}: "
            f"lambda={lam}, alpha={alpha}, |alpha^2 + lambda^2|={abs(denominator):.6e}"
        )


class Dahlquist(Problem):
    """
    Dahlquist problem u' = λu + sin(αt), u(0) = u0, t ∈ [0, T]
    """

    def __init__(self, t_start, u_start, lam, alpha, event=None, terminate_step=None):
        """
        Parameters
        ----------
        t_start : float
            Initial time.
        u_start : float
            Initial value of the solution.
        lam : callable
          Function that returns the value of λ for a given cycle.
        alpha : float
            The frequency of the forcing term.
        event : callable, optional
            Event function.
        terminate_step : callable, optional
            Function to determine if the integration should terminate at a given step.
        """

        def rhs(t, u, cycle, lam, alpha):
            """
            Right-hand side of the Dahlquist problem.
            """
            return lam(cycle) * u + np.sin(alpha * t)

        def jacobian(t, u, cycle, lam):
            """
            Jacobian of the Dahlquist problem.
            """
            return lam(cycle)

        super().__init__(
            t_start,
            u_start,
            rhs=rhs,
            jacobian=jacobian,
            event=event,
            terminate_step=terminate_step,
            lam=lam,
            alpha=alpha,
        )

    def solve_dahlquist_exact_local(self, t, cycle, t_start, u_start):
        """Evaluate the closed form with lambda fixed; reject forced resonance."""
        lam_cycle = self.params["lam"](cycle)
        alpha = self.params["alpha"]
        check_dahlquist_resonance(lam_cycle, alpha, cycle)
        if alpha == 0:
            return u_start * np.exp(lam_cycle * (np.asarray(t) - t_start))
        denominator = self.params["alpha"] ** 2 + lam_cycle**2
        # C = np.exp(-lam_cycle * t_start) * (
        #     u_start
        #     + (
        #         self.params["alpha"] * np.cos(self.params["alpha"] * t_start)
        #         + lam_cycle * np.sin(self.params["alpha"] * t_start)
        #     )
        #     / denominator
        # )
        U = (
            np.exp(lam_cycle * (t-t_start)) * (
                u_start
                + (
                    self.params["alpha"] * np.cos(self.params["alpha"] * t_start)
                    + lam_cycle * np.sin(self.params["alpha"] * t_start)
                )
                / denominator
            )
            - (self.params["alpha"] * np.cos(self.params["alpha"] * t) + lam_cycle * np.sin(self.params["alpha"] * t))
            / denominator
        )
        return U

    def solve_dahlquist_exact_event_cycles(self, num_cycles, dt=1e-3, event_step=1e-2, max_cycle_duration=100):
        """Sample the closed form between successive upward event crossings.

        Lambda changes only at an event, with ``cycle`` and ``u_event`` bound
        to the cycle index and starting state, as in TimeStepperPropagator.
        The initial root is skipped until the event function falls below
        -1e-12, preventing roundoff from producing a zero-length cycle.
        ``event_step`` must resolve the event crossings; Brent's method refines
        each bracket to near machine precision. ``dt`` only samples the curve.
        Returns ``(t_all, u_all, t_events, u_events)``.
        """
        if self.event is None:
            raise ValueError("No event function defined for this problem.")
        if num_cycles < 0 or dt <= 0 or event_step <= 0 or max_cycle_duration <= 0:
            raise ValueError("num_cycles must be nonnegative and time increments must be positive.")

        t_ev = np.empty(num_cycles + 1)
        u_ev = np.empty(num_cycles + 1, dtype=complex)
        t_ev[0], u_ev[0] = self.t_start, self.u_start
        t_all, u_all = [np.array([self.t_start])], [np.array([self.u_start], dtype=complex)]

        for cycle in range(num_cycles):
            t_start, u_start = t_ev[cycle], u_ev[cycle]
            available = {**self.params, "cycle": cycle, "u_event": u_start}
            event_kwargs = {name: available[name] for name in self.event_params}

            def event_at(t):
                u = self.solve_dahlquist_exact_local(t, cycle, t_start, u_start)
                return float(self.event(t, u, **event_kwargs))

            t_left = t_start
            g_left = event_at(t_left)
            # Roundoff at a starting root must not create a zero-length cycle.
            is_negative = g_left < -1e-12
            t_limit = t_start + max_cycle_duration
            while t_left < t_limit:
                t_right = min(t_left + event_step, t_limit)
                g_right = event_at(t_right)
                if is_negative and g_left < 0 <= g_right:
                    while t_right - t_left > 1e-13:
                        t_mid = t_left + (t_right - t_left) / 2
                        if t_mid == t_left or t_mid == t_right:
                            break

                        g_mid = event_at(t_mid)
                        if g_mid < 0:
                            t_left, g_left = t_mid, g_mid
                        else:
                            t_right, g_right = t_mid, g_mid

                    fraction = -g_left / (g_right - g_left)
                    t_ev[cycle + 1] = t_left + fraction * (t_right - t_left)
                    #t_ev[cycle + 1] = brentq(event_at, t_left, t_right, xtol=1e-16)
                    break
                is_negative = is_negative or g_right < -1e-12
                t_left, g_left = t_right, g_right
            else:
                raise RuntimeError(f"No upward event crossing found for cycle {cycle} before t={t_limit}.")

            u_ev[cycle + 1] = self.solve_dahlquist_exact_local(t_ev[cycle + 1], cycle, t_start, u_start)
            n_steps = max(1, int(np.ceil((t_ev[cycle + 1] - t_start) / dt)))
            t_cycle = np.linspace(t_start, t_ev[cycle + 1], n_steps + 1)[1:]
            t_all.append(t_cycle)
            u_all.append(self.solve_dahlquist_exact_local(t_cycle, cycle, t_start, u_start))

        return np.concatenate(t_all), np.concatenate(u_all), t_ev, u_ev


class DahlquistBE(IntegrationMethod):
    """
    Backward Euler method specialized for the Dahlquist problem.
    """

    def __init__(self):
        super().__init__()

    def step(self, t, u, h, rhs, jacobian, cycle, lam, alpha):
        t_next = t + h
        u_next = (u + h * np.sin(alpha * t_next)) / (1 - h * lam(cycle))

        return u_next


class DahlquistExact(IntegrationMethod):
    """
    Exact one-step method for the Dahlquist problem.
    """

    def __init__(self):
        super().__init__()

    def step(self, t, u, h, rhs, jacobian, cycle, lam, alpha):
        lam_cycle = lam(cycle)
        t_next = t + h

        check_dahlquist_resonance(lam_cycle, alpha, cycle)
        if alpha == 0:
            return u * np.exp(lam_cycle * h)
        denominator = alpha**2 + lam_cycle**2
        C = np.exp(-lam_cycle * t) * (u + (alpha * np.cos(alpha * t) + lam_cycle * np.sin(alpha * t)) / denominator)

        return (
            C * np.exp(lam_cycle * t_next)
            - (alpha * np.cos(alpha * t_next) + lam_cycle * np.sin(alpha * t_next)) / denominator
        )


def solve_dahlquist_cycles(problem, method, dt, num_cycles, terminate_cycle=None, direction=1, save_history=True):
    """
    solve_dahlquist solves the Dahlquist problem using the specified time stepper method.
    Args:
        dt (float): time step size
        num_cycles (int): number of cycles to simulate
        method (TimeStepper): time stepping method to use
        save_history (bool, optional): whether to save the history of the time stepping. Defaults to True.

    Returns:
        tuple: (t_all, u_all, t_ev, u_ev) where t_all and u_all are the time and solution arrays for the entire simulation,
        and t_ev and u_ev are the time and solution arrays at the event points.
    """

    t_ev = np.zeros(num_cycles + 1)
    t_ev[0] = problem.t_start
    u_ev = np.zeros(num_cycles + 1, dtype=complex)
    u_ev[0] = problem.u_start
    states = []
    t_all = [problem.t_start]
    u_all = [problem.u_start]

    timestepper = TimeStepper(problem=problem, method=method, dt=dt, save_history=save_history)
    propagator = TimeStepperPropagator(timestepper=timestepper, direction=direction, terminate_cycle=terminate_cycle)

    for ev in range(num_cycles):
        current_state = propagator.make_state(t_ev[ev], u_ev[ev], ev)
        states.append(current_state)
        t_new, u_new = propagator.propagate(t_ev[ev], u_ev[ev], ev)

        t_ev[ev + 1] = t_new
        u_ev[ev + 1] = u_new

        # extract solution for the current cycle
        t_local = np.asarray(propagator.history["t"])
        u_local = np.asarray(propagator.history["u"])

        # save the solution for the current cycle
        t_all.extend(t_local[1:])
        u_all.extend(u_local[1:])

    return np.asarray(t_all), np.asarray(u_all), np.asarray(t_ev), np.asarray(u_ev)
