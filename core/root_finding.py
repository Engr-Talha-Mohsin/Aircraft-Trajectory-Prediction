# core/root_finding.py
"""
Root-finding utilities used in the project.

Implemented methods
-------------------
- Bisection method
- Newton–Raphson method (with optional numerical derivative)
- Helper to build bracketing intervals from discrete samples

These are used on the interception pages to find roots of

    f(t) = distance(t) - R_hit

based on an interpolated distance(t).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np

Array = np.ndarray
ScalarFunc = Callable[[float], float]


@dataclass
class RootResult:
    """Container for root-finding results."""

    root: float | None
    converged: bool
    iterations: int
    method: str
    message: str


# ---------------------------------------------------------------------------
# Bisection
# ---------------------------------------------------------------------------

def bisection(
    f: ScalarFunc,
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> RootResult:
    """Find root of f in [a, b] using the bisection method.

    The function assumes that f(a) and f(b) have opposite signs or at least
    one of them is zero.

    Parameters
    ----------
    f : callable
        Scalar function f(t).
    a, b : float
        Interval endpoints with a < b.
    tol : float
        Absolute tolerance on interval size |b - a|.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    RootResult
        Information about the root (if found) and convergence.
    """
    if a >= b:
        return RootResult(None, False, 0, "bisection", "Invalid interval: a >= b")

    fa = f(a)
    fb = f(b)
    if fa == 0.0:
        return RootResult(a, True, 0, "bisection", "Exact root at a")
    if fb == 0.0:
        return RootResult(b, True, 0, "bisection", "Exact root at b")
    if fa * fb > 0.0:
        return RootResult(
            None, False, 0, "bisection", "f(a) and f(b) must have opposite signs"
        )

    left, right = a, b
    root = None
    for k in range(1, max_iter + 1):
        mid = 0.5 * (left + right)
        fm = f(mid)

        if abs(fm) == 0.0 or 0.5 * (right - left) < tol:
            root = mid
            return RootResult(root, True, k, "bisection", "Converged")

        # Decide subinterval
        if fa * fm < 0.0:
            right = mid
            fb = fm
        else:
            left = mid
            fa = fm

    root = 0.5 * (left + right)
    return RootResult(root, False, max_iter, "bisection", "Maximum iterations reached")


# ---------------------------------------------------------------------------
# Newton–Raphson
# ---------------------------------------------------------------------------

def _numerical_derivative(f: ScalarFunc, x: float, eps: float = 1e-6) -> float:
    """Approximate derivative f'(x) using central finite differences."""
    return (f(x + eps) - f(x - eps)) / (2.0 * eps)


def newton_raphson(
    f: ScalarFunc,
    x0: float,
    df: ScalarFunc | None = None,
    tol: float = 1e-6,
    max_iter: int = 50,
    eps: float = 1e-6,
) -> RootResult:
    """Find root of f(x) using Newton–Raphson method.

    Parameters
    ----------
    f : callable
        Scalar function f(x).
    x0 : float
        Initial guess.
    df : callable, optional
        Derivative function f'(x). If None, a numerical derivative is used.
    tol : float
        Tolerance on |f(x)| and |dx|.
    max_iter : int
        Maximum number of iterations.
    eps : float
        Step size for numerical derivative if df is None.

    Returns
    -------
    RootResult
        Information about the root (if found) and convergence.
    """
    x = float(x0)

    for k in range(1, max_iter + 1):
        fx = f(x)
        if abs(fx) < tol:
            return RootResult(x, True, k, "newton", "Converged (function value)")

        dfx = df(x) if df is not None else _numerical_derivative(f, x, eps)
        if dfx == 0.0:
            return RootResult(
                x, False, k, "newton", "Zero derivative encountered"
            )

        dx = -fx / dfx
        x = x + dx

        if abs(dx) < tol:
            return RootResult(x, True, k, "newton", "Converged (step size)")

    return RootResult(x, False, max_iter, "newton", "Maximum iterations reached")


# ---------------------------------------------------------------------------
# Bracketing from discrete samples
# ---------------------------------------------------------------------------

def bracketing_intervals_from_samples(t: Array, f_vals: Array) -> List[Tuple[float, float]]:
    """Find intervals [t_i, t_{i+1}] where f changes sign or hits zero.

    This is useful when we have discrete samples f(t_i) from a simulation and
    want to find candidate intervals to run bisection on.

    Parameters
    ----------
    t : np.ndarray
        Time samples, shape (n,).
    f_vals : np.ndarray
        Function values f(t_i), shape (n,).

    Returns
    -------
    intervals : list of (float, float)
        List of intervals [a, b] with potential roots.
    """
    t = np.asarray(t, dtype=float)
    f_vals = np.asarray(f_vals, dtype=float)

    if t.ndim != 1 or f_vals.ndim != 1:
        raise ValueError("t and f_vals must be 1D arrays")
    if len(t) != len(f_vals):
        raise ValueError("t and f_vals must have the same length")

    intervals: List[Tuple[float, float]] = []

    for i in range(len(t) - 1):
        f0 = f_vals[i]
        f1 = f_vals[i + 1]
        # Exact zero at a node
        if f0 == 0.0:
            intervals.append((t[i], t[i]))
        elif f0 * f1 < 0.0:
            # Sign change between t[i] and t[i+1]
            intervals.append((t[i], t[i + 1]))
        # If f1 == 0.0, it will be caught as a zero at the next i iteration

    return intervals
