# streamlit_app.py
"""
Aircraft Interception & Numerical Analysis Simulator
====================================================

This Streamlit app demonstrates a mini “industry-style” numerical analysis
project built around an interceptor–target engagement scenario.

Features
--------
- Static and moving target interception in 2D using:
  * ODE solvers (Euler, Improved Euler, RK4)
  * Numerical integration (Trapezoidal, Simpson)
  * Root finding (Bisection, Newton–Raphson) on distance(t) - R_hit
  * Polynomial interpolation (Newton, Lagrange) for x(t), y(t)
- Optimal firing angle via Golden Section Search
- EKF tracking of a manoeuvring aircraft/target
- Solver comparison page (Euler / Improved Euler / RK4 / RK45)

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import math
from typing import Tuple, Optional

import numpy as np
import plotly.graph_objs as go
import streamlit as st

from core.dynamics import (
    AircraftParams,
    TargetMotionParams,
    static_target_pos,
    build_target_motion_params,
    simulate_target_trajectory,
    make_target_pos_function_from_trajectory,
    simulate_aircraft,
)
from core.integration import distance_travelled
from core.interpolation import (
    make_newton_interpolator,
    make_lagrange_interpolator,
)
from core.root_finding import (
    bisection,
    newton_raphson,
    bracketing_intervals_from_samples,
)
from core.optimization import golden_section_search
from core.solvers import euler_solve, improved_euler_solve, rk4_solve, rk45_solve
from estimation.ekf import (
    ExtendedKalmanFilter,
    simulate_manoeuvring_target,
    coordinated_turn_process_model,
    coordinated_turn_F_jacobian,
    position_measurement_model,
    position_H_jacobian,
)

Array = np.ndarray

# ---------------------------------------------------------------------------
# Streamlit basic configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Aircraft Interception & Numerical Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def compute_separation(
    x_a: Array, y_a: Array, x_t: Array, y_t: Array
) -> Array:
    """Compute separation distance between aircraft and target at each time."""
    return np.sqrt((x_t - x_a) ** 2 + (y_t - y_a) ** 2)


def build_target_series_static(
    t: Array, x_t: float, y_t: float
) -> Tuple[Array, Array]:
    """Return constant target position arrays over time for static target."""
    return np.full_like(t, x_t, dtype=float), np.full_like(t, y_t, dtype=float)


def build_target_series_from_trajectory(
    t_query: Array, t_traj: Array, x_traj: Array, y_traj: Array
) -> Tuple[Array, Array]:
    """Interpolate moving target trajectory onto aircraft time grid."""
    x_t = np.interp(t_query, t_traj, x_traj)
    y_t = np.interp(t_query, t_traj, y_traj)
    return x_t, y_t


def compute_hit_info(
    t: Array,
    x_a: Array,
    y_a: Array,
    x_t: Array,
    y_t: Array,
    R_hit: float,
) -> dict:
    """Compute hit/miss information using root finding on distance(t) - R_hit.

    Returns a dict with:
        - hit: bool
        - t_hit, x_hit, y_hit: float or None
        - method: 'bisection' or 'newton' or 'none'
        - bisection_result, newton_result: RootResult or None
        - d_min, t_min: minimum distance and corresponding time
        - distances: distance array
        - hit_index: index in t of first discrete hit, or None
    """
    distances = compute_separation(x_a, y_a, x_t, y_t)
    d_min = float(np.min(distances))
    idx_min = int(np.argmin(distances))
    t_min = float(t[idx_min])

    f_vals = distances - R_hit
    intervals = bracketing_intervals_from_samples(t, f_vals)

    # Build continuous distance(t) via linear interpolation on the simulation grid
    def distance_continuous(t_query: float) -> float:
        x_a_i = float(np.interp(t_query, t, x_a))
        y_a_i = float(np.interp(t_query, t, y_a))
        x_t_i = float(np.interp(t_query, t, x_t))
        y_t_i = float(np.interp(t_query, t, y_t))
        return math.hypot(x_t_i - x_a_i, y_t_i - y_a_i)

    def f(t_query: float) -> float:
        return distance_continuous(t_query) - R_hit

    # Bisection on first non-degenerate interval
    bisection_result = None
    t_hit_bis: Optional[float] = None
    if intervals:
        a0, b0 = intervals[0]
        if a0 == b0:
            # Exact root at a node
            t_hit_bis = a0
            bisection_result = None
        else:
            bisection_result = bisection(f, a0, b0, tol=1e-5, max_iter=60)
            if bisection_result.converged:
                t_hit_bis = float(bisection_result.root)

    # Newton–Raphson starting near minimum distance
    newton_result = newton_raphson(f, t_min, tol=1e-6, max_iter=40)
    t_hit_newt = float(newton_result.root) if newton_result.converged else None

    # Decide which root to use for “hit” classification
    t0 = None
    method = "none"

    if t_hit_bis is not None and 0.0 <= t_hit_bis <= float(t[-1]):
        t0 = t_hit_bis
        method = "bisection"
    elif t_hit_newt is not None and 0.0 <= t_hit_newt <= float(t[-1]):
        t0 = t_hit_newt
        method = "newton"

    hit = False
    x_hit = y_hit = None
    if t0 is not None:
        d_at_hit = distance_continuous(t0)
        if d_at_hit <= 1.05 * R_hit:  # small tolerance
            hit = True
            x_hit = float(np.interp(t0, t, x_a))
            y_hit = float(np.interp(t0, t, y_a))

    hit_index = None
    if hit:
        # First discrete index where distance <= R_hit
        idxs = np.where(distances <= R_hit)[0]
        if len(idxs) > 0:
            hit_index = int(idxs[0])

    return {
        "hit": hit,
        "t_hit": float(t0) if t0 is not None else None,
        "x_hit": x_hit,
        "y_hit": y_hit,
        "method": method,
        "bisection_result": bisection_result,
        "newton_result": newton_result,
        "d_min": d_min,
        "t_min": t_min,
        "distances": distances,
        "hit_index": hit_index,
    }


def generate_interception_animation_static(
    t: Array,
    x_a: Array,
    y_a: Array,
    x_t: float,
    y_t: float,
    R_hit: float,
    hit_info: dict,
) -> go.Figure:
    """Create Plotly animation for static target interception."""
    step = max(1, len(t) // 200)
    hit_idx = hit_info.get("hit_index", None)

    frames = []
    for k in range(0, len(t), step):
        if hit_idx is not None and k > hit_idx:
            # Freeze interceptor at hit position, keep path up to hit
            k_path = hit_idx
            x_path = x_a[: k_path + 1]
            y_path = y_a[: k_path + 1]
            x_marker = [x_a[hit_idx]]
            y_marker = [y_a[hit_idx]]
            target_color = "gray"
        else:
            x_path = x_a[: k + 1]
            y_path = y_a[: k + 1]
            x_marker = [x_a[k]]
            y_marker = [y_a[k]]
            target_color = "red"

        frame_data = [
            go.Scatter(
                x=x_path,
                y=y_path,
                mode="lines",
                name="Aircraft path",
                line=dict(width=2),
            ),
            go.Scatter(
                x=x_marker,
                y=y_marker,
                mode="markers",
                name="Aircraft",
                marker=dict(size=10, symbol="triangle-up"),
            ),
            go.Scatter(
                x=[x_t],
                y=[y_t],
                mode="markers",
                name="Target",
                marker=dict(size=12, color=target_color, symbol="x"),
            ),
            go.Scatter(
                x=[x_t + R_hit * np.cos(theta) for theta in np.linspace(0, 2 * np.pi, 60)],
                y=[y_t + R_hit * np.sin(theta) for theta in np.linspace(0, 2 * np.pi, 60)],
                mode="lines",
                name="Hit radius",
                line=dict(dash="dot", width=1),
            ),
        ]
        frames.append(go.Frame(data=frame_data, name=str(k)))

    # Initial frame
    fig = go.Figure(
        data=frames[0].data,
        frames=frames,
    )

    fig.update_layout(
        xaxis=dict(title="x [m]", scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y [m]"),
        title="Static Target Interception Animation",
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            dict(frame=dict(duration=40, redraw=True),
                                 fromcurrent=True,
                                 transition=dict(duration=0)),
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                    ),
                ],
            )
        ],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def generate_interception_animation_moving(
    t: Array,
    x_a: Array,
    y_a: Array,
    x_t: Array,
    y_t: Array,
    R_hit: float,
    hit_info: dict,
) -> go.Figure:
    """Create Plotly animation for moving target interception."""
    step = max(1, len(t) // 200)
    hit_idx = hit_info.get("hit_index", None)

    frames = []
    for k in range(0, len(t), step):
        if hit_idx is not None and k > hit_idx:
            # After hit: freeze both at hit location, path up to hit
            k_path = hit_idx
            x_path_a = x_a[: k_path + 1]
            y_path_a = y_a[: k_path + 1]
            x_path_t = x_t[: k_path + 1]
            y_path_t = y_t[: k_path + 1]
            xa_marker = [x_a[hit_idx]]
            ya_marker = [y_a[hit_idx]]
            xt_marker = [x_t[hit_idx]]
            yt_marker = [y_t[hit_idx]]
            target_color = "gray"
            target_symbol = "x"
        else:
            x_path_a = x_a[: k + 1]
            y_path_a = y_a[: k + 1]
            x_path_t = x_t[: k + 1]
            y_path_t = y_t[: k + 1]
            xa_marker = [x_a[k]]
            ya_marker = [y_a[k]]
            xt_marker = [x_t[k]]
            yt_marker = [y_t[k]]
            target_color = "red"
            target_symbol = "circle"

        frame_data = [
            go.Scatter(
                x=x_path_a,
                y=y_path_a,
                mode="lines",
                name="Aircraft path",
                line=dict(width=2),
            ),
            go.Scatter(
                x=xa_marker,
                y=ya_marker,
                mode="markers",
                name="Aircraft",
                marker=dict(size=10, symbol="triangle-up"),
            ),
            go.Scatter(
                x=x_path_t,
                y=y_path_t,
                mode="lines",
                name="Target path",
                line=dict(width=2, dash="dash"),
            ),
            go.Scatter(
                x=xt_marker,
                y=yt_marker,
                mode="markers",
                name="Target",
                marker=dict(size=10, color=target_color, symbol=target_symbol),
            ),
        ]
        frames.append(go.Frame(data=frame_data, name=str(k)))

    fig = go.Figure(
        data=frames[0].data,
        frames=frames,
    )

    fig.update_layout(
        xaxis=dict(title="x [m]", scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y [m]"),
        title="Moving Target Interception Animation",
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            dict(frame=dict(duration=40, redraw=True),
                                 fromcurrent=True,
                                 transition=dict(duration=0)),
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                    ),
                ],
            )
        ],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def explain_hit_miss(
    hit_info: dict,
    R_hit: float,
    v_air: float,
    v_tgt: float,
    t_final: float,
) -> str:
    """Generate a human-readable explanation of HIT vs MISS."""
    hit = hit_info["hit"]
    d_min = hit_info["d_min"]
    t_min = hit_info["t_min"]

    lines = []
    if hit:
        t_hit = hit_info["t_hit"]
        method = hit_info["method"]
        lines.append(
            f"Target **HIT**. Root of distance(t) − R_hit = 0 "
            f"found at t ≈ {t_hit:.2f} s using **{method.capitalize()}**."
        )
        lines.append(
            f"Minimum separation at impact is within the hit radius R_hit = {R_hit:.1f} m."
        )
        lines.append(
            "This means the aircraft came close enough to the target "
            "to be considered a successful interception."
        )
    else:
        lines.append(
            "Target **MISSED**. No root of distance(t) − R_hit found in "
            f"[0, {t_final:.1f}] s."
        )
        lines.append(
            f"Minimum distance was d_min ≈ {d_min:.1f} m at t ≈ {t_min:.2f} s, "
            f"which is greater than R_hit = {R_hit:.1f} m."
        )

        # Simple reasoning about why
        if v_air < 0.9 * v_tgt and v_tgt > 0.0:
            lines.append(
                "Likely reason: the target is faster and is effectively escaping "
                "from the interceptor."
            )
        elif t_min >= 0.9 * t_final and d_min > 2 * R_hit:
            lines.append(
                "Likely reason: simulation time was too short for the interceptor "
                "to close the distance."
            )
        else:
            lines.append(
                "Likely reasons: initial heading and geometry are unfavourable, "
                "or the hit radius is set too small."
            )

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Page 1: Static Target Interception
# ---------------------------------------------------------------------------

def page_static_target():
    st.title("Static Target Interception")
    st.markdown(
        """
This page simulates a **blue interceptor aircraft** trying to hit a **static ground target**
using **pure pursuit guidance** in the 2D plane.

We integrate the aircraft ODE using your chosen numerical method:

- **Euler** – simple, fast, but less accurate.
- **Improved Euler** – 2nd-order accuracy.
- **RK4** – 4th-order, very accurate per step.

Hit detection is performed by solving `distance(t) − R_hit = 0` using
**Bisection** and **Newton–Raphson**.
"""
    )

    with st.sidebar:
        st.subheader("Static Target Parameters")
        solver_name = st.selectbox(
            "ODE Solver",
            ("Euler", "Improved Euler", "RK4"),
            index=2,
        )
        v_air = st.slider("Aircraft speed [m/s]", 150.0, 400.0, 250.0, 10.0)
        psi0_deg = st.slider("Initial heading ψ0 [deg]", -60.0, 60.0, 0.0, 1.0)
        x_t = st.number_input("Target x_t [m]", value=8000.0, step=500.0)
        y_t = st.number_input("Target y_t [m]", value=3000.0, step=500.0)
        R_hit = st.slider("Hit radius R_hit [m]", 50.0, 500.0, 150.0, 10.0)
        t_final = st.slider("Simulation time [s]", 20.0, 120.0, 60.0, 5.0)
        dt = st.slider("Time step h [s]", 0.01, 0.5, 0.05, 0.01)

        st.caption(f"Current numerical method: **{solver_name}**")

    psi0 = math.radians(psi0_deg)
    aircraft_params = AircraftParams(speed=v_air)
    initial_state = np.array([0.0, 0.0, v_air, psi0], dtype=float)
    t_span = (0.0, t_final)

    target_pos_fun = static_target_pos((x_t, y_t))
    t, states = simulate_aircraft(
        solver_name, t_span, dt, initial_state, target_pos_fun, aircraft_params
    )
    x_a, y_a, v_series, psi_series = states.T

    # Target series and distances
    x_t_series, y_t_series = build_target_series_static(t, x_t, y_t)
    hit_info = compute_hit_info(t, x_a, y_a, x_t_series, y_t_series, R_hit)

    # Distances & integration
    d_trap, d_simp, rel_diff = distance_travelled(t, v_series)

    col_top1, col_top2 = st.columns([2, 1])

    with col_top1:
        fig_traj = go.Figure()
        fig_traj.add_trace(
            go.Scatter(
                x=x_a,
                y=y_a,
                mode="lines",
                name="Aircraft path",
            )
        )
        fig_traj.add_trace(
            go.Scatter(
                x=[x_t],
                y=[y_t],
                mode="markers",
                name="Target",
                marker=dict(size=12, color="red", symbol="x"),
            )
        )
        # Hit radius
        theta = np.linspace(0, 2 * np.pi, 100)
        fig_traj.add_trace(
            go.Scatter(
                x=x_t + R_hit * np.cos(theta),
                y=y_t + R_hit * np.sin(theta),
                mode="lines",
                name="Hit radius",
                line=dict(dash="dot"),
            )
        )
        if hit_info["hit"]:
            fig_traj.add_trace(
                go.Scatter(
                    x=[hit_info["x_hit"]],
                    y=[hit_info["y_hit"]],
                    mode="markers",
                    name="Interception point",
                    marker=dict(size=10, color="green", symbol="star"),
                )
            )

        fig_traj.update_layout(
            title="2D Trajectory (top-down view)",
            xaxis=dict(title="x [m]", scaleanchor="y", scaleratio=1),
            yaxis=dict(title="y [m]"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    with col_top2:
        st.subheader("Distance & Integration")
        st.metric("Distance (Trapezoidal) [m]", f"{d_trap:,.1f}")
        st.metric("Distance (Simpson) [m]", f"{d_simp:,.1f}")
        st.metric("Rel. difference [%]", f"{rel_diff:.3f}")

        st.subheader("Separation vs Time")
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Scatter(
                x=t,
                y=hit_info["distances"],
                mode="lines",
                name="distance(t)",
            )
        )
        fig_dist.add_trace(
            go.Scatter(
                x=[t[0], t[-1]],
                y=[R_hit, R_hit],
                mode="lines",
                name="R_hit",
                line=dict(dash="dash"),
            )
        )
        fig_dist.update_layout(
            xaxis_title="t [s]",
            yaxis_title="distance [m]",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Hit / Miss Analysis")
    st.markdown(
        explain_hit_miss(
            hit_info,
            R_hit=R_hit,
            v_air=v_air,
            v_tgt=0.0,
            t_final=t_final,
        )
    )

    with st.expander("Show animation (Plotly Play/Pause)"):
        fig_anim = generate_interception_animation_static(
            t, x_a, y_a, x_t, y_t, R_hit, hit_info
        )
        st.plotly_chart(fig_anim, use_container_width=True)

    st.subheader("Interpolation Panel (Aircraft position between steps)")
    st.markdown(
        """
We approximate the aircraft position **between** simulation time steps using
polynomial interpolation in time:

- **Newton** – Newton divided difference form, good for incremental updates.
- **Lagrange** – direct Lagrange basis, simple but O(n²) per evaluation.
"""
    )

    col_int1, col_int2 = st.columns(2)
    with col_int1:
        t_star = st.slider(
            "Interpolation time t* [s]",
            float(t[0]),
            float(t[-1]),
            float(t[len(t) // 2]),
            0.01,
        )
        method_interp = st.radio("Interpolation method", ("Newton", "Lagrange"))

        # Take a small sub-sample of nodes around t* to keep polynomial order modest
        n_nodes = 8
        idx_center = int(np.searchsorted(t, t_star))
        i0 = max(0, idx_center - n_nodes // 2)
        i1 = min(len(t), i0 + n_nodes)
        i0 = max(0, i1 - n_nodes)
        t_nodes = t[i0:i1]
        x_nodes = x_a[i0:i1]
        y_nodes = y_a[i0:i1]

        if method_interp == "Newton":
            interp_x = make_newton_interpolator(t_nodes, x_nodes)
            interp_y = make_newton_interpolator(t_nodes, y_nodes)
        else:
            interp_x = make_lagrange_interpolator(t_nodes, x_nodes)
            interp_y = make_lagrange_interpolator(t_nodes, y_nodes)

        x_interp = float(interp_x(t_star))
        y_interp = float(interp_y(t_star))

        # Nearest simulated point
        idx_near = int(np.argmin(np.abs(t - t_star)))
        x_near = float(x_a[idx_near])
        y_near = float(y_a[idx_near])
        t_near = float(t[idx_near])

        st.write(f"Interpolated position at t* = {t_star:.3f} s:")
        st.write(f"- x_interp ≈ {x_interp:.2f} m, y_interp ≈ {y_interp:.2f} m")
        st.write(
            f"Nearest simulated sample at t = {t_near:.3f} s: "
            f"x ≈ {x_near:.2f} m, y ≈ {y_near:.2f} m"
        )

    with col_int2:
        fig_interp = go.Figure()
        fig_interp.add_trace(
            go.Scatter(
                x=x_a,
                y=y_a,
                mode="lines",
                name="Aircraft path",
            )
        )
        fig_interp.add_trace(
            go.Scatter(
                x=[x_interp],
                y=[y_interp],
                mode="markers",
                name="Interpolated",
                marker=dict(size=10, color="orange", symbol="star"),
            )
        )
        fig_interp.add_trace(
            go.Scatter(
                x=[x_near],
                y=[y_near],
                mode="markers",
                name="Nearest sample",
                marker=dict(size=8, color="blue"),
            )
        )
        fig_interp.update_layout(
            xaxis=dict(title="x [m]", scaleanchor="y", scaleratio=1),
            yaxis=dict(title="y [m]"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            title="Interpolated vs Simulated Position",
        )
        st.plotly_chart(fig_interp, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 2: Moving Target Interception
# ---------------------------------------------------------------------------

def page_moving_target():
    st.title("Moving Target Interception")
    st.markdown(
        """
Here the **red target aircraft** moves with a simple **zig-zag manoeuvre**,
initially flying roughly towards the interceptor. The blue interceptor still
uses pure pursuit guidance in the 2D plane.

The ODEs are integrated using your selected method, and we again detect HIT vs
MISS via root finding on `distance(t) − R_hit`.
"""
    )

    with st.sidebar:
        st.subheader("Moving Target Parameters")
        solver_name = st.selectbox(
            "ODE Solver (Moving Target)",
            ("Euler", "Improved Euler", "RK4"),
            index=2,
        )
        v_air = st.slider("Aircraft speed [m/s]", 150.0, 400.0, 260.0, 10.0)
        v_tgt = st.slider("Target speed [m/s]", 100.0, 350.0, 220.0, 10.0)
        x0_tgt = st.number_input("Target x0 [m]", value=9000.0, step=500.0)
        y0_tgt = st.number_input("Target y0 [m]", value=6000.0, step=500.0)
        zigzag_amp = st.slider("Zig-zag amplitude [deg]", 0.0, 45.0, 20.0, 1.0)
        zigzag_freq = st.slider("Zig-zag frequency [Hz]", 0.0, 0.5, 0.1, 0.01)
        R_hit = st.slider("Hit radius R_hit [m]", 50.0, 500.0, 150.0, 10.0)
        t_final = st.slider("Simulation time [s]", 20.0, 120.0, 80.0, 5.0)
        dt = st.slider("Time step h [s]", 0.01, 0.5, 0.05, 0.01)

        st.caption(f"Current numerical method: **{solver_name}**")

    t_span = (0.0, t_final)

    # Target motion
    target_params = build_target_motion_params(
        x0=x0_tgt,
        y0=y0_tgt,
        speed=v_tgt,
        x_aircraft0=0.0,
        y_aircraft0=0.0,
        zigzag_amplitude_deg=zigzag_amp,
        zigzag_frequency_hz=zigzag_freq,
    )
    t_tgt, x_t_traj, y_t_traj = simulate_target_trajectory(t_span, dt, target_params)
    target_pos_fun = make_target_pos_function_from_trajectory(t_tgt, x_t_traj, y_t_traj)

    # Aircraft
    psi0 = 0.0  # start along +x
    aircraft_params = AircraftParams(speed=v_air)
    initial_state = np.array([0.0, 0.0, v_air, psi0], dtype=float)

    t, states = simulate_aircraft(
        solver_name, t_span, dt, initial_state, target_pos_fun, aircraft_params
    )
    x_a, y_a, v_series, psi_series = states.T

    x_t_series, y_t_series = build_target_series_from_trajectory(t, t_tgt, x_t_traj, y_t_traj)
    hit_info = compute_hit_info(t, x_a, y_a, x_t_series, y_t_series, R_hit)

    # Distance & integration
    d_trap, d_simp, rel_diff = distance_travelled(t, v_series)

    col_top1, col_top2 = st.columns([2, 1])

    with col_top1:
        fig_traj = go.Figure()
        fig_traj.add_trace(
            go.Scatter(
                x=x_a,
                y=y_a,
                mode="lines",
                name="Aircraft path",
            )
        )
        fig_traj.add_trace(
            go.Scatter(
                x=x_t_traj,
                y=y_t_traj,
                mode="lines",
                name="Target path",
                line=dict(dash="dash"),
            )
        )
        if hit_info["hit"]:
            fig_traj.add_trace(
                go.Scatter(
                    x=[hit_info["x_hit"]],
                    y=[hit_info["y_hit"]],
                    mode="markers",
                    name="Interception point",
                    marker=dict(size=10, color="green", symbol="star"),
                )
            )

        fig_traj.update_layout(
            title="2D Trajectories (Moving Target)",
            xaxis=dict(title="x [m]", scaleanchor="y", scaleratio=1),
            yaxis=dict(title="y [m]"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    with col_top2:
        st.subheader("Distance & Integration")
        st.metric("Distance (Trapezoidal) [m]", f"{d_trap:,.1f}")
        st.metric("Distance (Simpson) [m]", f"{d_simp:,.1f}")
        st.metric("Rel. difference [%]", f"{rel_diff:.3f}")

        st.subheader("Separation vs Time")
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Scatter(
                x=t,
                y=hit_info["distances"],
                mode="lines",
                name="distance(t)",
            )
        )
        fig_dist.add_trace(
            go.Scatter(
                x=[t[0], t[-1]],
                y=[R_hit, R_hit],
                mode="lines",
                name="R_hit",
                line=dict(dash="dash"),
            )
        )
        fig_dist.update_layout(
            xaxis_title="t [s]",
            yaxis_title="distance [m]",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Hit / Miss Analysis")
    st.markdown(
        explain_hit_miss(
            hit_info,
            R_hit=R_hit,
            v_air=v_air,
            v_tgt=v_tgt,
            t_final=t_final,
        )
    )

    with st.expander("Show animation (Plotly Play/Pause)"):
        fig_anim = generate_interception_animation_moving(
            t, x_a, y_a, x_t_series, y_t_series, R_hit, hit_info
        )
        st.plotly_chart(fig_anim, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 3: EKF Tracking
# ---------------------------------------------------------------------------

def page_ekf_tracking():
    st.title("EKF Tracking of a Manoeuvring Aircraft")
    st.markdown(
        """
This page demonstrates an **Extended Kalman Filter (EKF)** tracking a
manoeuvring aircraft in the plane.

- The *true* motion follows a **coordinated turn model**.
- We generate noisy position measurements.
- The EKF combines the non-linear model and the noisy measurements to
  estimate the full state [x, y, v, ψ].
"""
    )

    with st.sidebar:
        st.subheader("EKF Parameters")
        num_steps = st.slider("Number of steps", 50, 500, 200, 10)
        dt = st.slider("Time step dt [s]", 0.05, 0.5, 0.1, 0.05)
        v0 = st.slider("Initial speed v0 [m/s]", 150.0, 400.0, 250.0, 10.0)
        psi0_deg = st.slider("Initial heading ψ0 [deg]", 0.0, 360.0, 45.0, 5.0)
        omega_deg = st.slider("Turn rate ω [deg/s]", -10.0, 10.0, 3.0, 0.5)
        pos_meas_std = st.slider("Position measurement std [m]", 1.0, 200.0, 50.0, 1.0)

    psi0 = math.radians(psi0_deg)
    omega = math.radians(omega_deg)

    # True initial state and noise covariances
    x0_true = np.array([0.0, 0.0, v0, psi0], dtype=float)
    Q = np.diag([1.0, 1.0, 1.0, math.radians(0.5)]) ** 2
    R = np.diag([pos_meas_std, pos_meas_std]) ** 2

    t, x_true, z_meas = simulate_manoeuvring_target(
        num_steps=num_steps,
        dt=dt,
        x0=x0_true,
        omega=omega,
        Q=Q,
        R=R,
    )

    # EKF setup (initial guess with small errors)
    x0_est = x0_true + np.array([100.0, -100.0, -10.0, math.radians(5.0)])
    P0 = np.diag([500.0, 500.0, 50.0, math.radians(10.0)]) ** 2

    ekf = ExtendedKalmanFilter(x0_est, P0, Q, R)

    x_est = np.zeros_like(x_true)
    x_est[0] = ekf.state.x

    for k in range(num_steps):
        # Predict
        ekf.predict(
            f=lambda x, dt_: coordinated_turn_process_model(x, dt_, omega),
            F_jacobian=lambda x, dt_: coordinated_turn_F_jacobian(x, dt_, omega),
            dt=dt,
        )
        # Update with measurement at k+1
        ekf.update(
            z=z_meas[k + 1],
            h=position_measurement_model,
            H_jacobian=position_H_jacobian,
        )
        x_est[k + 1] = ekf.state.x

    col1, col2 = st.columns([2, 1])

    with col1:
        fig_xy = go.Figure()
        fig_xy.add_trace(
            go.Scatter(
                x=x_true[:, 0],
                y=x_true[:, 1],
                mode="lines",
                name="True trajectory",
            )
        )
        fig_xy.add_trace(
            go.Scatter(
                x=x_est[:, 0],
                y=x_est[:, 1],
                mode="lines",
                name="EKF estimate",
                line=dict(dash="dash"),
            )
        )
        fig_xy.add_trace(
            go.Scatter(
                x=z_meas[:, 0],
                y=z_meas[:, 1],
                mode="markers",
                name="Measurements",
                marker=dict(size=5, opacity=0.6),
            )
        )
        fig_xy.update_layout(
            title="True vs EKF-estimated Trajectory",
            xaxis=dict(title="x [m]", scaleanchor="y", scaleratio=1),
            yaxis=dict(title="y [m]"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_xy, use_container_width=True)

    with col2:
        st.subheader("Position Error")
        pos_err = np.linalg.norm(x_true[:, :2] - x_est[:, :2], axis=1)
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Scatter(
                x=t,
                y=pos_err,
                mode="lines",
                name="‖pos error‖",
            )
        )
        fig_err.update_layout(
            xaxis_title="t [s]",
            yaxis_title="Position error [m]",
        )
        st.plotly_chart(fig_err, use_container_width=True)

        st.markdown(
            """
**EKF summary**

The EKF uses:

- A non-linear coordinated-turn process model for prediction.
- The Jacobian of that model to propagate covariance.
- Noisy position measurements for correction.

Over time, the filter converges and tracks the true trajectory closely,
despite process and measurement noise.
"""
        )


# ---------------------------------------------------------------------------
# Page 4: Numerical Solver Comparison
# ---------------------------------------------------------------------------

def page_solver_comparison():
    st.title("Numerical Solver Comparison")
    st.markdown(
        """
We compare global errors for the ODE

\\[
\\frac{dy}{dt} = -y, \\quad y(0) = 1
\\]

at final time **T = 5 s** for different step sizes `h` using:

- **Euler**
- **Improved Euler**
- **RK4**
- **RK45 (Dormand–Prince, fixed step)**

The exact solution is `y(t) = exp(-t)`.
"""
    )

    with st.sidebar:
        st.subheader("Solver Comparison Settings")
        T = st.slider("Final time T [s]", 1.0, 10.0, 5.0, 0.5)
        num_h = st.slider("Number of step sizes", 3, 8, 5, 1)

    # Generate a range of step sizes (log-space)
    h_values = np.logspace(-2, 0, num_h)

    def f_ode(t: float, y: Array) -> Array:
        return -y

    errors = {
        "Euler": [],
        "Improved Euler": [],
        "RK4": [],
        "RK45": [],
    }

    for h in h_values:
        t_span = (0.0, T)
        y0 = np.array([1.0], dtype=float)

        for name, solver in [
            ("Euler", euler_solve),
            ("Improved Euler", improved_euler_solve),
            ("RK4", rk4_solve),
            ("RK45", rk45_solve),
        ]:
            t, y = solver(f_ode, t_span, y0, h)
            y_T_num = float(y[-1, 0])
            y_T_exact = math.exp(-T)
            err = abs(y_T_num - y_T_exact)
            errors[name].append(err)

    fig = go.Figure()
    for name, err_list in errors.items():
        fig.add_trace(
            go.Scatter(
                x=h_values,
                y=np.array(err_list),
                mode="lines+markers",
                name=name,
            )
        )

    fig.update_layout(
        xaxis=dict(
            title="Step size h [s]",
            type="log",
        ),
        yaxis=dict(
            title="Global error at t = T",
            type="log",
        ),
        title="Global Error vs Step Size for Different Solvers",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
You can see the **slope** of each curve on the log–log plot:

- Euler: error ∝ h (1st order).
- Improved Euler: error ∝ h² (2nd order).
- RK4 / RK45: error ∝ h⁴ (4th order).

This illustrates why higher-order methods are preferred for accuracy per step.
"""
    )


# ---------------------------------------------------------------------------
# Page 5: Optimal Firing Angle (Golden Section Search)
# ---------------------------------------------------------------------------

def page_optimal_firing_angle():
    st.title("Optimal Firing Angle (Golden Section Search)")
    st.markdown(
        """
We now treat the **initial heading angle** of the interceptor as a decision
variable and use **Golden Section Search** to find the angle that **minimizes
the miss distance** to a static target.

- The dynamics use RK4 for integration.
- For each candidate angle, we simulate the trajectory and compute the minimum
  separation distance.
- Golden Section Search searches over an angle range (e.g. -60° to +60°).
"""
    )

    with st.sidebar:
        st.subheader("Optimization Settings")
        v_air = st.slider("Aircraft speed [m/s]", 150.0, 400.0, 260.0, 10.0)
        x_t = st.number_input("Target x_t [m]", value=8000.0, step=500.0)
        y_t = st.number_input("Target y_t [m]", value=3000.0, step=500.0)
        angle_min_deg = st.slider("Min firing angle [deg]", -90.0, 0.0, -60.0, 1.0)
        angle_max_deg = st.slider("Max firing angle [deg]", 0.0, 90.0, 60.0, 1.0)
        t_final = st.slider("Simulation time [s]", 20.0, 120.0, 60.0, 5.0)
        dt = st.slider("Time step h [s]", 0.01, 0.5, 0.05, 0.01)
        R_hit = st.slider("Hit radius R_hit [m]", 50.0, 500.0, 150.0, 10.0)

    # Ensure the angle range is valid
    if angle_min_deg >= angle_max_deg:
        st.error("Minimum angle must be less than maximum angle.")
        return

    t_span = (0.0, t_final)
    aircraft_params = AircraftParams(speed=v_air)
    target_fun = static_target_pos((x_t, y_t))

    def objective(angle_rad: float) -> float:
        """Objective: minimum distance between aircraft and target."""
        psi0 = angle_rad
        initial_state = np.array([0.0, 0.0, v_air, psi0], dtype=float)
        t, states = simulate_aircraft(
            solver_name="RK4",
            t_span=t_span,
            h=dt,
            initial_state=initial_state,
            target_pos_func=target_fun,
            aircraft_params=aircraft_params,
        )
        x_a, y_a, _, _ = states.T
        x_t_series, y_t_series = build_target_series_static(t, x_t, y_t)
        distances = compute_separation(x_a, y_a, x_t_series, y_t_series)
        return float(np.min(distances))

    a_rad = math.radians(angle_min_deg)
    b_rad = math.radians(angle_max_deg)

    result = golden_section_search(
        f=objective,
        a=a_rad,
        b=b_rad,
        tol=math.radians(0.1),
        max_iter=80,
        minimize=True,
    )

    psi_best_rad = result.x_min
    psi_best_deg = math.degrees(psi_best_rad)
    d_min_best = result.f_min

    st.subheader("Optimization Result")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Best firing angle ψ* [deg]", f"{psi_best_deg:.2f}")
        st.metric("Minimum miss distance [m]", f"{d_min_best:.2f}")
    with col2:
        st.write(
            f"Golden Section Search converged in **{result.iterations}** iterations "
            f"over the bracket [{angle_min_deg:.1f}°, {angle_max_deg:.1f}°]."
        )
        st.write(
            "If the minimum distance is less than the hit radius R_hit, "
            "this firing angle leads to a successful interception."
        )

    # Simulate trajectory for best angle
    psi0_best = psi_best_rad
    initial_state_best = np.array([0.0, 0.0, v_air, psi0_best], dtype=float)
    t, states_best = simulate_aircraft(
        solver_name="RK4",
        t_span=t_span,
        h=dt,
        initial_state=initial_state_best,
        target_pos_func=target_fun,
        aircraft_params=aircraft_params,
    )
    x_a_best, y_a_best, _, _ = states_best.T
    x_t_series, y_t_series = build_target_series_static(t, x_t, y_t)
    distances_best = compute_separation(x_a_best, y_a_best, x_t_series, y_t_series)

    fig_traj = go.Figure()
    fig_traj.add_trace(
        go.Scatter(
            x=x_a_best,
            y=y_a_best,
            mode="lines",
            name="Aircraft path (ψ*)",
        )
    )
    fig_traj.add_trace(
        go.Scatter(
            x=[x_t],
            y=[y_t],
            mode="markers",
            name="Target",
            marker=dict(size=12, color="red", symbol="x"),
        )
    )
    theta = np.linspace(0, 2 * np.pi, 100)
    fig_traj.add_trace(
        go.Scatter(
            x=x_t + R_hit * np.cos(theta),
            y=y_t + R_hit * np.sin(theta),
            mode="lines",
            name="Hit radius",
            line=dict(dash="dot"),
        )
    )
    fig_traj.update_layout(
        title=f"Best Firing Angle ψ* ≈ {psi_best_deg:.2f}°",
        xaxis=dict(title="x [m]", scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y [m]"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_traj, use_container_width=True)

    fig_dist = go.Figure()
    fig_dist.add_trace(
        go.Scatter(
            x=t,
            y=distances_best,
            mode="lines",
            name="distance(t)",
        )
    )
    fig_dist.add_trace(
        go.Scatter(
            x=[t[0], t[-1]],
            y=[R_hit, R_hit],
            mode="lines",
            name="R_hit",
            line=dict(dash="dash"),
        )
    )
    fig_dist.update_layout(
        xaxis_title="t [s]",
        yaxis_title="distance [m]",
        title="Separation vs Time for Optimal Angle",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown(
        """
**Golden Section Search** is a derivative-free optimization method that
systematically shrinks the search interval around the minimum by leveraging
the golden ratio. It is very robust for 1D, unimodal problems such as finding
the best firing angle in this simplified engagement.
"""
    )


# ---------------------------------------------------------------------------
# Main navigation
# ---------------------------------------------------------------------------

PAGES = {
    "Static Target Interception": page_static_target,
    "Moving Target Interception": page_moving_target,
    "EKF Tracking": page_ekf_tracking,
    "Solver Comparison": page_solver_comparison,
    "Optimal Firing Angle (GSS)": page_optimal_firing_angle,
}

with st.sidebar:
    st.title("Navigation")
    page_name = st.radio("Go to", list(PAGES.keys()), index=0)
    st.markdown(
        """
**Legend**

- Blue = interceptor aircraft  
- Red = target (fighter or ground facility)  
- Green star = interception point (HIT)  
"""
    )

# Render selected page
PAGES[page_name]()
