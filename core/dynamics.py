# core/dynamics.py
"""
Dynamics models and high-level simulation helpers for aircraft–target engagement.

This module keeps the physics and guidance separate from the UI.

State convention for the interceptor aircraft:
    y = [x, y, v, psi]
where:
    x, y : position in meters
    v    : speed in m/s
    psi  : heading angle in radians (0 along +x, CCW positive)

The speed v is treated as (approximately) constant in this project (dv/dt = 0)
to keep the model simple and focus on numerical analysis aspects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

from .solvers import euler_solve, improved_euler_solve, rk4_solve

Array = np.ndarray


def wrap_angle(angle: float) -> float:
    """Wrap an angle to the interval [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class AircraftParams:
    """Parameters for the interceptor aircraft guidance and kinematics."""

    speed: float  # constant speed [m/s]
    turn_gain: float = 2.0  # proportional gain for pure pursuit (rad/s per rad)
    max_turn_rate: float = np.deg2rad(25.0)  # [rad/s]


@dataclass
class TargetMotionParams:
    """Parameters for a simple manoeuvring target model (moving target page)."""

    x0: float
    y0: float
    speed: float  # constant speed [m/s]
    zigzag_amplitude_deg: float = 20.0
    zigzag_frequency_hz: float = 0.1
    # aircraft initial position used only to define initial heading towards it
    x_aircraft0: float = 0.0
    y_aircraft0: float = 0.0


def pure_pursuit_heading_rate(
    state: Array, target_pos: Array, params: AircraftParams
) -> float:
    """Compute heading rate command using pure pursuit guidance.

    Parameters
    ----------
    state : np.ndarray
        Aircraft state [x, y, v, psi].
    target_pos : np.ndarray
        Target position [x_t, y_t].
    params : AircraftParams
        Guidance parameters.

    Returns
    -------
    dpsi_dt : float
        Heading rate command [rad/s] limited by max_turn_rate.
    """
    x, y, _, psi = state
    dx = target_pos[0] - x
    dy = target_pos[1] - y
    los_angle = np.arctan2(dy, dx)
    angle_error = wrap_angle(los_angle - psi)

    dpsi = params.turn_gain * angle_error
    dpsi = float(np.clip(dpsi, -params.max_turn_rate, params.max_turn_rate))
    return dpsi


def aircraft_ode(
    t: float,
    state: Array,
    target_pos_func: Callable[[float], Array],
    params: AircraftParams,
) -> Array:
    """Right-hand side for aircraft motion with pure pursuit guidance.

    Parameters
    ----------
    t : float
        Current time.
    state : np.ndarray
        Aircraft state [x, y, v, psi].
    target_pos_func : callable
        Function returning target position [x_t, y_t] at time t.
    params : AircraftParams
        Aircraft and guidance parameters.

    Returns
    -------
    dydt : np.ndarray
        Time derivative of the state [dx/dt, dy/dt, dv/dt, dpsi/dt].
    """
    x, y, v, psi = state
    target_pos = target_pos_func(t)
    dpsi_dt = pure_pursuit_heading_rate(state, target_pos, params)

    dxdt = v * np.cos(psi)
    dydt = v * np.sin(psi)
    dvdt = 0.0  # keep speed constant in this project
    return np.array([dxdt, dydt, dvdt, dpsi_dt], dtype=float)


def static_target_pos(target_xy: Tuple[float, float]) -> Callable[[float], Array]:
    """Return a function representing a static target at (x_t, y_t)."""

    x_t, y_t = target_xy

    def _pos(_: float) -> Array:
        return np.array([x_t, y_t], dtype=float)

    return _pos


def build_target_motion_params(
    x0: float,
    y0: float,
    speed: float,
    x_aircraft0: float = 0.0,
    y_aircraft0: float = 0.0,
    zigzag_amplitude_deg: float = 20.0,
    zigzag_frequency_hz: float = 0.1,
) -> TargetMotionParams:
    """Convenience helper to create TargetMotionParams."""
    return TargetMotionParams(
        x0=x0,
        y0=y0,
        speed=speed,
        zigzag_amplitude_deg=zigzag_amplitude_deg,
        zigzag_frequency_hz=zigzag_frequency_hz,
        x_aircraft0=x_aircraft0,
        y_aircraft0=y_aircraft0,
    )


def target_heading_function(params: TargetMotionParams) -> Callable[[float], float]:
    """Create time-varying target heading psi_t(t) with a zig-zag motion.

    The target initially heads roughly towards the aircraft and then applies
    a small sinusoidal zig-zag on top of that.
    """
    base_heading = np.arctan2(
        params.y_aircraft0 - params.y0, params.x_aircraft0 - params.x0
    )
    amp_rad = np.deg2rad(params.zigzag_amplitude_deg)
    omega = 2.0 * np.pi * params.zigzag_frequency_hz

    def psi_t(t: float) -> float:
        return float(base_heading + amp_rad * np.sin(omega * t))

    return psi_t


def simulate_target_trajectory(
    t_span: Tuple[float, float],
    h: float,
    params: TargetMotionParams,
) -> Tuple[Array, Array, Array]:
    """Simulate target motion with simple kinematics and zig-zag heading.

    Uses RK4 integration internally.

    Parameters
    ----------
    t_span : (float, float)
        Simulation time interval [t0, t_final].
    h : float
        Integration step size.
    params : TargetMotionParams
        Target motion parameters.

    Returns
    -------
    t : np.ndarray
        Time grid.
    x_t : np.ndarray
        Target x positions over time.
    y_t : np.ndarray
        Target y positions over time.
    """
    from .solvers import rk4_solve  # local import to avoid circular imports

    psi_t = target_heading_function(params)

    def f_target(t: float, y: Array) -> Array:
        x, y_pos = y
        psi = psi_t(t)
        dxdt = params.speed * np.cos(psi)
        dydt = params.speed * np.sin(psi)
        return np.array([dxdt, dydt], dtype=float)

    y0 = np.array([params.x0, params.y0], dtype=float)
    t, y = rk4_solve(f_target, t_span, y0, h)
    return t, y[:, 0], y[:, 1]


def make_target_pos_function_from_trajectory(
    t_traj: Array, x_traj: Array, y_traj: Array
) -> Callable[[float], Array]:
    """Create a continuous target position function from a discrete trajectory.

    Linear interpolation is used between samples and clamping outside the
    [t[0], t[-1]] interval.
    """

    t_traj = np.asarray(t_traj, dtype=float)
    x_traj = np.asarray(x_traj, dtype=float)
    y_traj = np.asarray(y_traj, dtype=float)

    def _pos(t_query: float) -> Array:
        t_clamped = float(np.clip(t_query, t_traj[0], t_traj[-1]))
        x = float(np.interp(t_clamped, t_traj, x_traj))
        y = float(np.interp(t_clamped, t_traj, y_traj))
        return np.array([x, y], dtype=float)

    return _pos


# Registry used by the Streamlit UI to select solvers by name
SOLVER_REGISTRY = {
    "Euler": euler_solve,
    "Improved Euler": improved_euler_solve,
    "RK4": rk4_solve,
}


def simulate_aircraft(
    solver_name: str,
    t_span: Tuple[float, float],
    h: float,
    initial_state: Array,
    target_pos_func: Callable[[float], Array],
    aircraft_params: AircraftParams,
) -> Tuple[Array, Array]:
    """High-level simulator for the interceptor aircraft.

    Parameters
    ----------
    solver_name : str
        One of {"Euler", "Improved Euler", "RK4"}.
    t_span : (float, float)
        Time interval [t0, t_final].
    h : float
        Nominal integration step.
    initial_state : np.ndarray
        Initial aircraft state [x, y, v, psi].
    target_pos_func : callable
        Returns target [x_t, y_t] for time t.
    aircraft_params : AircraftParams
        Parameters for aircraft and guidance.

    Returns
    -------
    t : np.ndarray
        Time grid.
    states : np.ndarray
        Aircraft state trajectory, shape (len(t), 4).
    """
    if solver_name not in SOLVER_REGISTRY:
        raise ValueError(f"Unknown solver '{solver_name}'. "
                         f"Valid options are {list(SOLVER_REGISTRY.keys())}.")

    solver = SOLVER_REGISTRY[solver_name]

    def f(t: float, y: Array) -> Array:
        return aircraft_ode(t, y, target_pos_func, aircraft_params)

    t, states = solver(f, t_span, initial_state, h)
    return t, states
