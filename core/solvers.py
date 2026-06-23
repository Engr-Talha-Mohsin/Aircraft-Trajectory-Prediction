# core/solvers.py
"""
Numerical ODE solvers used throughout the project.

Implemented methods (fixed-step):
- Euler method
- Improved Euler (Heun / modified Euler)
- Classical Runge–Kutta 4th order (RK4)
- Dormand–Prince style RK45 (fixed step, no adaptivity)

All solvers share the same interface:

    t, y = solver(f, t_span, y0, h)

where:
- f(t, y) -> dy/dt (numpy array)
- t_span = (t0, t_final)
- y0 is a 1D numpy array with initial state
- h is nominal step size (seconds)

The solvers internally adjust the last step so that the final time matches
t_final and time steps are uniform (important for Simpson integration).
"""

from __future__ import annotations

from typing import Callable, Tuple
import numpy as np

Array = np.ndarray
RHSFunc = Callable[[float, Array], Array]


def _prepare_time_grid(t_span: Tuple[float, float], h: float) -> Array:
    """Create a uniform time grid from t_span with approximate step h.

    The grid is adjusted so that:
        t[0] = t_span[0]
        t[-1] = t_span[1]
        dt is constant.
    """
    t0, t_end = t_span
    if t_end <= t0:
        raise ValueError("t_span must satisfy t_end > t0")

    n_steps = max(1, int(np.round((t_end - t0) / h)))
    dt = (t_end - t0) / n_steps
    t = t0 + dt * np.arange(n_steps + 1)
    return t


def euler_solve(f: RHSFunc, t_span: Tuple[float, float], y0: Array, h: float) -> Tuple[Array, Array]:
    """Solve ODE using the explicit Euler method.

    Parameters
    ----------
    f : callable
        RHS of the ODE: dy/dt = f(t, y).
    t_span : tuple
        (t0, t_final).
    y0 : np.ndarray
        Initial state vector.
    h : float
        Nominal time step.

    Returns
    -------
    t : np.ndarray
        Time grid.
    y : np.ndarray
        State trajectory of shape (len(t), len(y0)).
    """
    t = _prepare_time_grid(t_span, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    dt = t[1] - t[0]

    for i in range(len(t) - 1):
        y[i + 1] = y[i] + dt * f(t[i], y[i])

    return t, y


def improved_euler_solve(f: RHSFunc, t_span: Tuple[float, float], y0: Array, h: float) -> Tuple[Array, Array]:
    """Solve ODE using the Improved Euler / Heun method (2nd order).

    Uses predictor-corrector:
        y_pred = y_n + dt * f(t_n, y_n)
        y_{n+1} = y_n + dt/2 * (f(t_n, y_n) + f(t_{n+1}, y_pred))
    """
    t = _prepare_time_grid(t_span, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    dt = t[1] - t[0]

    for i in range(len(t) - 1):
        k1 = f(t[i], y[i])
        y_pred = y[i] + dt * k1
        k2 = f(t[i] + dt, y_pred)
        y[i + 1] = y[i] + 0.5 * dt * (k1 + k2)

    return t, y


def rk4_solve(f: RHSFunc, t_span: Tuple[float, float], y0: Array, h: float) -> Tuple[Array, Array]:
    """Solve ODE using classical 4th order Runge–Kutta (RK4)."""
    t = _prepare_time_grid(t_span, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    dt = t[1] - t[0]

    for i in range(len(t) - 1):
        ti = t[i]
        yi = y[i]
        k1 = f(ti, yi)
        k2 = f(ti + 0.5 * dt, yi + 0.5 * dt * k1)
        k3 = f(ti + 0.5 * dt, yi + 0.5 * dt * k2)
        k4 = f(ti + dt, yi + dt * k3)
        y[i + 1] = yi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    return t, y


def rk45_solve(f: RHSFunc, t_span: Tuple[float, float], y0: Array, h: float) -> Tuple[Array, Array]:
    """Solve ODE using a Dormand–Prince style RK45 step (fixed-step).

    Notes
    -----
    This implementation performs fixed-step integration with the
    Dormand–Prince (RK45) Butcher tableau but does NOT adapt the step size.
    It is mainly provided for qualitative comparison on the solver
    comparison page; RK4 is used for the main interception dynamics.
    """
    t = _prepare_time_grid(t_span, h)
    y = np.zeros((len(t), len(y0)), dtype=float)
    y[0] = y0
    dt = t[1] - t[0]

    # Dormand–Prince coefficients (embedded 4(5) pair)
    c2 = 1.0 / 5.0
    c3 = 3.0 / 10.0
    c4 = 4.0 / 5.0
    c5 = 8.0 / 9.0
    c6 = 1.0
    c7 = 1.0

    a21 = 1.0 / 5.0

    a31 = 3.0 / 40.0
    a32 = 9.0 / 40.0

    a41 = 44.0 / 45.0
    a42 = -56.0 / 15.0
    a43 = 32.0 / 9.0

    a51 = 19372.0 / 6561.0
    a52 = -25360.0 / 2187.0
    a53 = 64448.0 / 6561.0
    a54 = -212.0 / 729.0

    a61 = 9017.0 / 3168.0
    a62 = -355.0 / 33.0
    a63 = 46732.0 / 5247.0
    a64 = 49.0 / 176.0
    a65 = -5103.0 / 18656.0

    a71 = 35.0 / 384.0
    a72 = 0.0
    a73 = 500.0 / 1113.0
    a74 = 125.0 / 192.0
    a75 = -2187.0 / 6784.0
    a76 = 11.0 / 84.0

    b1 = 35.0 / 384.0
    b2 = 0.0
    b3 = 500.0 / 1113.0
    b4 = 125.0 / 192.0
    b5 = -2187.0 / 6784.0
    b6 = 11.0 / 84.0
    b7 = 0.0

    for i in range(len(t) - 1):
        ti = t[i]
        yi = y[i]

        k1 = f(ti, yi)
        k2 = f(ti + c2 * dt, yi + dt * (a21 * k1))
        k3 = f(ti + c3 * dt, yi + dt * (a31 * k1 + a32 * k2))
        k4 = f(ti + c4 * dt, yi + dt * (a41 * k1 + a42 * k2 + a43 * k3))
        k5 = f(ti + c5 * dt, yi + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
        k6 = f(ti + c6 * dt, yi + dt * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))
        k7 = f(
            ti + c7 * dt,
            yi + dt * (a71 * k1 + a72 * k2 + a73 * k3 + a74 * k4 + a75 * k5 + a76 * k6),
        )

        increment = (
            b1 * k1 + b2 * k2 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6 + b7 * k7
        )
        y[i + 1] = yi + dt * increment

    return t, y
