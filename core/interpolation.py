# core/interpolation.py
"""
Interpolation utilities (1D) used in the project.

Implemented methods
-------------------
- Newton divided difference interpolation
- Lagrange polynomial interpolation

The functions here are kept general, but in the app they are mainly used to
interpolate:
    - Aircraft x(t), y(t)
    - Distance(t) between aircraft and target

Typical usage
-------------
    coeffs = newton_divided_differences(t_nodes, y_nodes)
    y_interp = evaluate_newton_poly(t_nodes, coeffs, t_star)

or, more conveniently:

    interp_fn = make_newton_interpolator(t_nodes, y_nodes)
    y_interp = interp_fn(t_star)

and similarly for Lagrange:

    interp_fn = make_lagrange_interpolator(t_nodes, y_nodes)
    y_interp = interp_fn(t_star)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------------------
# Newton divided differences
# ---------------------------------------------------------------------------

def newton_divided_differences(x: Array, y: Array) -> Array:
    """Compute Newton divided difference coefficients.

    Given nodes x and values y, returns the coefficients a such that:

        p(x) = a[0] + a[1](x - x0) + a[2](x - x0)(x - x1) + ...

    Parameters
    ----------
    x : np.ndarray
        1D array of nodes, shape (n,).
    y : np.ndarray
        1D array of function values at nodes, shape (n,).

    Returns
    -------
    a : np.ndarray
        Newton coefficients, shape (n,).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D arrays")
    if len(x) != len(y):
        raise ValueError("x and y must have same length")

    n = len(x)
    coef = y.astype(float).copy()

    # In-place divided differences
    for j in range(1, n):
        coef[j:n] = (coef[j:n] - coef[j - 1 : n - 1]) / (x[j:n] - x[0 : n - j])

    return coef


def evaluate_newton_poly(x_nodes: Array, coef: Array, x: float | Array) -> Array:
    """Evaluate Newton interpolating polynomial at x.

    Uses Horner-like nested multiplication based on Newton form.

    Parameters
    ----------
    x_nodes : np.ndarray
        Interpolation nodes x0, x1, ..., xn-1.
    coef : np.ndarray
        Newton divided difference coefficients (output of
        :func:`newton_divided_differences`).
    x : float or np.ndarray
        Points at which to evaluate the polynomial.

    Returns
    -------
    y : float or np.ndarray
        Interpolated values.
    """
    x_nodes = np.asarray(x_nodes, dtype=float)
    coef = np.asarray(coef, dtype=float)
    x = np.asarray(x, dtype=float)

    n = len(coef)
    # Start from last coefficient and build backwards
    y = np.zeros_like(x, dtype=float) + coef[-1]
    for k in range(n - 2, -1, -1):
        y = coef[k] + (x - x_nodes[k]) * y
    return y


def make_newton_interpolator(x_nodes: Array, y_nodes: Array) -> Callable[[float | Array], Array]:
    """Create a callable Newton interpolant p(x).

    Parameters
    ----------
    x_nodes : np.ndarray
        Interpolation nodes.
    y_nodes : np.ndarray
        Function values at nodes.

    Returns
    -------
    interp : callable
        Function such that interp(x_query) returns p(x_query).
    """
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    coef = newton_divided_differences(x_nodes, y_nodes)

    def interp(x_query: float | Array) -> Array:
        return evaluate_newton_poly(x_nodes, coef, x_query)

    return interp


# ---------------------------------------------------------------------------
# Lagrange interpolation
# ---------------------------------------------------------------------------

def lagrange_evaluate(x_nodes: Array, y_nodes: Array, x: float | Array) -> Array:
    """Evaluate Lagrange interpolating polynomial at x.

    Direct implementation:

        p(x) = sum_{k=0}^{n-1} y_k * L_k(x)

    where:

        L_k(x) = product_{j != k} (x - x_j) / (x_k - x_j)

    This is O(n^2) per evaluation and is fine for small n (which is the case
    in this project for interpolation panels and distance(t) evaluation).

    Parameters
    ----------
    x_nodes : np.ndarray
        Interpolation nodes, shape (n,).
    y_nodes : np.ndarray
        Function values at nodes, shape (n,).
    x : float or np.ndarray
        Point(s) at which to evaluate.

    Returns
    -------
    y : float or np.ndarray
        Interpolated value(s).
    """
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    x = np.asarray(x, dtype=float)

    if x_nodes.ndim != 1 or y_nodes.ndim != 1:
        raise ValueError("x_nodes and y_nodes must be 1D arrays")
    if len(x_nodes) != len(y_nodes):
        raise ValueError("x_nodes and y_nodes must have the same length")

    n = len(x_nodes)
    # Broadcast x to array; result has same shape as x
    x_flat = x.ravel()
    y_interp = np.zeros_like(x_flat, dtype=float)

    for k in range(n):
        # Compute L_k(x)
        numerator = np.ones_like(x_flat, dtype=float)
        denominator = 1.0
        xk = x_nodes[k]
        for j in range(n):
            if j == k:
                continue
            numerator *= (x_flat - x_nodes[j])
            denominator *= (xk - x_nodes[j])
        y_interp += y_nodes[k] * (numerator / denominator)

    return y_interp.reshape(x.shape)


def make_lagrange_interpolator(x_nodes: Array, y_nodes: Array) -> Callable[[float | Array], Array]:
    """Create a callable Lagrange interpolant p(x).

    Parameters
    ----------
    x_nodes : np.ndarray
        Interpolation nodes.
    y_nodes : np.ndarray
        Function values at nodes.

    Returns
    -------
    interp : callable
        Function such that interp(x_query) returns p(x_query).
    """
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)

    def interp(x_query: float | Array) -> Array:
        return lagrange_evaluate(x_nodes, y_nodes, x_query)

    return interp
