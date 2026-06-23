# core/optimization.py
"""
Optimization utilities.

Implemented methods
-------------------
- Golden Section Search for 1D unimodal optimization.

In this project we use Golden Section Search to find the firing angle that
minimizes the miss distance between the interceptor and a static target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

ScalarFunc = Callable[[float], float]


@dataclass
class GoldenSectionResult:
    """Result container for Golden Section Search."""

    x_min: float
    f_min: float
    iterations: int
    bracket: Tuple[float, float]
    converged: bool
    message: str


def golden_section_search(
    f: ScalarFunc,
    a: float,
    b: float,
    tol: float = 1e-3,
    max_iter: int = 100,
    minimize: bool = True,
) -> GoldenSectionResult:
    """Golden Section Search for 1D optimization on [a, b].

    Parameters
    ----------
    f : callable
        Objective function f(x).
    a, b : float
        Initial search interval with a < b.
    tol : float
        Tolerance on interval length |b - a|.
    max_iter : int
        Maximum iterations.
    minimize : bool
        If True (default), minimize f. If False, maximize f.

    Returns
    -------
    GoldenSectionResult
        Best x, f(x) and convergence information.
    """
    if a >= b:
        return GoldenSectionResult(
            x_min=a,
            f_min=f(a),
            iterations=0,
            bracket=(a, b),
            converged=False,
            message="Invalid interval: a >= b",
        )

    # For maximization, we can invert the objective
    sign = 1.0 if minimize else -1.0

    invphi = (np.sqrt(5.0) - 1.0) / 2.0  # 1/phi
    invphi2 = (3.0 - np.sqrt(5.0)) / 2.0  # 1/phi^2

    # Need at least one iteration
    n = int(np.ceil(np.log(tol / (b - a)) / np.log(invphi))) if tol > 0 else max_iter

    c = a + invphi2 * (b - a)
    d = a + invphi * (b - a)
    fc = sign * f(c)
    fd = sign * f(d)

    iterations = 0
    for k in range(min(n, max_iter)):
        iterations += 1

        if fc < fd:
            # Minimum is in [a, d]
            b, d, fd = d, c, fc
            c = a + invphi2 * (b - a)
            fc = sign * f(c)
        else:
            # Minimum is in [c, b]
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = sign * f(d)

        if abs(b - a) < tol:
            break

    # Choose best point between c and d
    if fc < fd:
        x_min = c
        f_min_val = sign * fc
    else:
        x_min = d
        f_min_val = sign * fd

    return GoldenSectionResult(
        x_min=float(x_min),
        f_min=float(f_min_val),
        iterations=iterations,
        bracket=(float(a), float(b)),
        converged=True,
        message="Converged" if abs(b - a) < tol else "Max iterations or tol reached",
    )
