# estimation/ekf.py
"""
Extended Kalman Filter (EKF) utilities.

This module provides:

- A generic EKF implementation (predict + update) that operates on
  non-linear process and measurement models.
- A small helper to simulate a manoeuvring aircraft/target in 2D using a
  [x, y, v, psi] state with a constant turn rate.

In the Streamlit EKF page, you can use these tools to:
- Simulate a "true" trajectory of a manoeuvring aircraft.
- Generate noisy measurements of its (x, y) position.
- Run an EKF to estimate the state from those measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------------------
# Generic EKF
# ---------------------------------------------------------------------------

@dataclass
class EKFState:
    """Container for EKF state and covariance."""

    x: Array  # state vector
    P: Array  # covariance matrix


class ExtendedKalmanFilter:
    """Simple Extended Kalman Filter implementation.

    The filter assumes discrete-time dynamics:

        x_{k+1} = f(x_k, dt) + w_k,     w_k ~ N(0, Q)
        z_k     = h(x_k) + v_k,         v_k ~ N(0, R)

    where f and h can be non-linear functions with known Jacobians F and H.
    """

    def __init__(self, x0: Array, P0: Array, Q: Array, R: Array) -> None:
        """Initialize EKF.

        Parameters
        ----------
        x0 : np.ndarray
            Initial state estimate.
        P0 : np.ndarray
            Initial covariance matrix.
        Q : np.ndarray
            Process noise covariance.
        R : np.ndarray
            Measurement noise covariance.
        """
        self.state = EKFState(x=np.asarray(x0, dtype=float), P=np.asarray(P0, dtype=float))
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)

    def predict(
        self,
        f: Callable[[Array, float], Array],
        F_jacobian: Callable[[Array, float], Array],
        dt: float,
    ) -> None:
        """EKF prediction step.

        Parameters
        ----------
        f : callable
            Process model x_{k+1} = f(x_k, dt).
        F_jacobian : callable
            Jacobian of f with respect to x, evaluated at (x_k, dt).
        dt : float
            Time step.
        """
        x = self.state.x
        P = self.state.P

        # Nonlinear state prediction
        x_pred = f(x, dt)
        F = F_jacobian(x, dt)

        # Covariance prediction
        P_pred = F @ P @ F.T + self.Q

        self.state = EKFState(x=x_pred, P=P_pred)

    def update(
        self,
        z: Array,
        h: Callable[[Array], Array],
        H_jacobian: Callable[[Array], Array],
    ) -> None:
        """EKF measurement update step.

        Parameters
        ----------
        z : np.ndarray
            Measurement vector.
        h : callable
            Measurement model z = h(x).
        H_jacobian : callable
            Jacobian of h with respect to x, evaluated at x.
        """
        x = self.state.x
        P = self.state.P

        z = np.asarray(z, dtype=float)
        z_pred = h(x)
        H = H_jacobian(x)

        y_residual = z - z_pred
        S = H @ P @ H.T + self.R  # innovation covariance
        K = P @ H.T @ np.linalg.inv(S)  # Kalman gain

        x_new = x + K @ y_residual
        I = np.eye(P.shape[0])
        P_new = (I - K @ H) @ P

        self.state = EKFState(x=x_new, P=P_new)


# ---------------------------------------------------------------------------
# Aircraft / target EKF example models
# ---------------------------------------------------------------------------

def coordinated_turn_process_model(x: Array, dt: float, omega: float) -> Array:
    """Discrete-time coordinated turn process model.

    State vector:
        x = [px, py, v, psi]

    where:
        px, py : position in meters
        v      : speed in m/s
        psi    : heading angle in radians

    Process:
        px_{k+1} = px_k + v_k cos(psi_k) dt
        py_{k+1} = py_k + v_k sin(psi_k) dt
        v_{k+1}  = v_k      (constant speed model)
        psi_{k+1}= psi_k + omega dt

    Parameters
    ----------
    x : np.ndarray
        Current state [px, py, v, psi].
    dt : float
        Time step.
    omega : float
        Turn rate (rad/s).

    Returns
    -------
    x_next : np.ndarray
        Predicted next state.
    """
    px, py, v, psi = x
    px_next = px + v * np.cos(psi) * dt
    py_next = py + v * np.sin(psi) * dt
    v_next = v
    psi_next = psi + omega * dt
    return np.array([px_next, py_next, v_next, psi_next], dtype=float)


def coordinated_turn_F_jacobian(x: Array, dt: float, omega: float) -> Array:
    """Jacobian of the coordinated turn model w.r.t. state x.

    Parameters
    ----------
    x : np.ndarray
        State [px, py, v, psi].
    dt : float
        Time step.
    omega : float
        Turn rate (rad/s). Only psi depends on it, but F is w.r.t x.

    Returns
    -------
    F : np.ndarray
        4x4 Jacobian matrix.
    """
    _, _, v, psi = x
    F = np.eye(4)
    F[0, 2] = np.cos(psi) * dt           # d(px_next)/d(v)
    F[0, 3] = -v * np.sin(psi) * dt      # d(px_next)/d(psi)
    F[1, 2] = np.sin(psi) * dt           # d(py_next)/d(v)
    F[1, 3] = v * np.cos(psi) * dt       # d(py_next)/d(psi)
    # v_next = v -> derivative already 1 on diagonal
    # psi_next = psi + omega dt -> derivative 1 on diagonal
    return F


def position_measurement_model(x: Array) -> Array:
    """Measurement model: observe position only.

    State x = [px, py, v, psi], measurement z = [px, py].
    """
    px, py, _, _ = x
    return np.array([px, py], dtype=float)


def position_H_jacobian(x: Array) -> Array:  # noqa: ARG001
    """Jacobian of position measurement model w.r.t state x.

    z = [px, py], x = [px, py, v, psi] ->

        H = [[1, 0, 0, 0],
             [0, 1, 0, 0]]
    """
    H = np.zeros((2, 4), dtype=float)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    return H


# ---------------------------------------------------------------------------
# Simulation helper for EKF demo
# ---------------------------------------------------------------------------

def simulate_manoeuvring_target(
    num_steps: int,
    dt: float,
    x0: Array,
    omega: float,
    Q: Array,
    R: Array,
    rng: np.random.Generator | None = None,
) -> Tuple[Array, Array, Array]:
    """Simulate a manoeuvring aircraft/target with noisy position measurements.

    Uses the coordinated turn model as "truth" and adds Gaussian noise to
    both process (state evolution) and measurements.

    Parameters
    ----------
    num_steps : int
        Number of time steps.
    dt : float
        Time step.
    x0 : np.ndarray
        Initial true state [px, py, v, psi].
    omega : float
        Turn rate (rad/s).
    Q : np.ndarray
        Process noise covariance (4x4).
    R : np.ndarray
        Measurement noise covariance (2x2).
    rng : np.random.Generator, optional
        Random number generator for reproducibility. If None, a default
        generator is used.

    Returns
    -------
    t : np.ndarray
        Time vector, shape (num_steps + 1,).
    x_true : np.ndarray
        True state trajectory, shape (num_steps + 1, 4).
    z_meas : np.ndarray
        Noisy position measurements, shape (num_steps + 1, 2).
    """
    rng = rng or np.random.default_rng()

    x0 = np.asarray(x0, dtype=float)
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)

    t = np.linspace(0.0, num_steps * dt, num_steps + 1)
    x_true = np.zeros((num_steps + 1, 4), dtype=float)
    z_meas = np.zeros((num_steps + 1, 2), dtype=float)

    x = x0.copy()
    x_true[0] = x
    z_meas[0] = position_measurement_model(x) + rng.multivariate_normal(
        mean=np.zeros(2), cov=R
    )

    for k in range(num_steps):
        # Process noise in state evolution
        w = rng.multivariate_normal(mean=np.zeros(4), cov=Q)
        x = coordinated_turn_process_model(x, dt, omega) + w
        x_true[k + 1] = x

        # Measurement with noise
        z = position_measurement_model(x) + rng.multivariate_normal(
            mean=np.zeros(2), cov=R
        )
        z_meas[k + 1] = z

    return t, x_true, z_meas
