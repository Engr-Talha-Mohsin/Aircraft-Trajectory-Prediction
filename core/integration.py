# core/integration.py
"""
Numerical integration utilities.

Implemented rules:
- Trapezoidal rule for arbitrary (non-uniform) grids.
- Simpson's rule for (approximately) uniform grids, with graceful handling
  of an odd number of intervals by combining Simpson + trapezoid for the
  last interval.

These functions are used to compute distance travelled as:
    ∫ v(t) dt
given discrete samples of time t and speed v(t).
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def trapezoidal(t: Array, y: Array) -> float:
    """Compute integral of y(t) over t using the trapezoidal rule.

    Parameters
    ----------
    t : np.ndarray
        Time samples (monotonically increasing).
    y : np.ndarray
        Function values y(t) at corresponding samples.

    Returns
    -------
    float
        Approximate integral of y over t.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    if t.ndim != 1 or y.ndim != 1:
        raise ValueError("t and y must be 1D arrays")
    if len(t) != len(y):
        raise ValueError("t and y must have the same length")
    if len(t) < 2:
        return 0.0

    dt = np.diff(t)
    avg = 0.5 * (y[:-1] + y[1:])
    return float(np.sum(dt * avg))


def _simpson_uniform_step(h: float, y: Array) -> float:
    """Apply Simpson's rule assuming uniform spacing h and even intervals.

    This helper expects len(y)-1 to be even.
    """
    n = len(y) - 1  # number of intervals
    if n % 2 != 0:
        raise ValueError("Simpson uniform helper requires an even number of intervals")

    # Simpson's rule:
    # ∫ ≈ h/3 * [y0 + yn + 4*(odd indices) + 2*(even interior indices)]
    s = y[0] + y[-1]
    s += 4.0 * np.sum(y[1:-1:2])  # odd indices
    s += 2.0 * np.sum(y[2:-1:2])  # even interior indices
    return float(h * s / 3.0)


def simpson(t: Array, y: Array) -> float:
    """Compute integral of y(t) over t using Simpson's rule.

    Assumes approximately uniform spacing in t.

    If the number of intervals is odd (i.e. len(t) - 1 is odd), the
    function applies Simpson's rule to the largest even subset and the
    trapezoidal rule to the last interval.

    This behaviour is documented here to avoid surprising results.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    if t.ndim != 1 or y.ndim != 1:
        raise ValueError("t and y must be 1D arrays")
    if len(t) != len(y):
        raise ValueError("t and y must have the same length")

    n = len(t) - 1  # number of intervals
    if n < 2:
        # Not enough points for Simpson; fall back to trapezoid
        return trapezoidal(t, y)

    # Check approximate uniformity
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-3, atol=1e-6):
        # Spacing is not uniform enough; Simpson is not appropriate.
        # Fall back to trapezoid for safety.
        return trapezoidal(t, y)

    h = dt[0]

    if n % 2 == 0:
        # Even number of intervals: direct Simpson on the whole domain.
        return _simpson_uniform_step(h, y)
    else:
        # Odd number of intervals: use Simpson on the largest even subset,
        # then trapezoid on the last remaining interval.
        n_simpson = n - 1  # even
        # Simpson part uses points 0..n_simpson (inclusive)
        simpson_val = _simpson_uniform_step(h, y[: n_simpson + 1])
        # Last interval: indices n_simpson..n
        trap_val = trapezoidal(t[n_simpson:], y[n_simpson:])
        return float(simpson_val + trap_val)


def distance_travelled(t: Array, speed: Array) -> tuple[float, float, float]:
    """Convenience helper: distance travelled using trapezoidal and Simpson.

    Parameters
    ----------
    t : np.ndarray
        Time grid.
    speed : np.ndarray
        Speed v(t) at each time sample.

    Returns
    -------
    d_trap : float
        Distance using the trapezoidal rule.
    d_simp : float
        Distance using Simpson's rule (with fallback if needed).
    rel_diff_percent : float
        Relative difference |d_simp - d_trap| / max(d_simp, eps) * 100.
    """
    d_trap = trapezoidal(t, speed)
    d_simp = simpson(t, speed)
    eps = 1e-12
    rel_diff_percent = abs(d_simp - d_trap) / max(abs(d_simp), eps) * 100.0
    return d_trap, d_simp, rel_diff_percent
