import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import diags

# Vehicle / speed-model parameters (simplified, NOT calibrated to a real car;
# see "Physical parameters" in the README).
A_LAT_MAX = 15.0    # lateral (cornering) acceleration limit, m/s^2 (~1.5 g)
A_ACCEL_MAX = 10.0  # longitudinal acceleration limit, m/s^2 (~1.0 g)
A_BRAKE_MAX = 25.0  # braking deceleration limit, m/s^2 (~2.5 g)
V_TOP = 100.0       # top speed, m/s (360 km/h)
W_VEH = 2.0         # vehicle width, m


def load_track(csv_path):
    """Load a TUM racetrack-database CSV into a DataFrame."""
    track = pd.read_csv(
        csv_path,
        comment="#",
        names=["x_m", "y_m", "w_tr_right_m", "w_tr_left_m"]
    )
    return track


def compute_edges(x, y, w_left, w_right):
    """Compute left/right track boundary points from centerline + widths."""
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)

    dx = x_next - x
    dy = y_next - y

    length = np.sqrt(dx**2 + dy**2)
    dx_norm = dx / length
    dy_norm = dy / length

    left_dx = -dy_norm
    left_dy = dx_norm
    right_dx = dy_norm
    right_dy = -dx_norm

    left_x = x + left_dx * w_left
    left_y = y + left_dy * w_left
    right_x = x + right_dx * w_right
    right_y = y + right_dy * w_right

    return (left_x, left_y), (right_x, right_y), (left_dx, left_dy)


def compute_curvature(x, y):
    """Compute discrete curvature at each point along a closed-loop path."""
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    x_prev, y_prev = np.roll(x, 1), np.roll(y, 1)

    dx1 = (x_next - x_prev) / 2
    dy1 = (y_next - y_prev) / 2
    dx2 = x_next - 2 * x + x_prev
    dy2 = y_next - 2 * y + y_prev

    curvature = (dx1 * dy2 - dy1 * dx2) / (dx1**2 + dy1**2)**1.5
    return curvature


def build_second_diff_matrix(n_points):
    """Build the sparse closed-loop second-difference matrix L."""
    L = diags(
        [1, -2, 1], [-1, 0, 1],
        shape=(n_points, n_points),
        dtype=float
    ).tolil()
    L[0, -1] = 1
    L[-1, 0] = 1
    return L.tocsr()


def optimize_racing_line(x, y, w_left, w_right, n_x, n_y, L, w_veh=W_VEH,
                         tight=True):
    """
    Find the lateral offsets alpha (along the normal n) that minimise the
    discrete bending energy sum(|L p|^2) of the path p = centerline + alpha*n,
    subject to the car staying on track. This is a convex quadratic problem
    with simple bounds, solved here with L-BFGS-B.
    """
    n_points = len(x)
    c_x = L @ x
    c_y = L @ y

    # Shrink usable width by half the vehicle width on each side
    w_left_adj = w_left - w_veh / 2
    w_right_adj = w_right - w_veh / 2
    if np.any(w_left_adj < 0) or np.any(w_right_adj < 0):
        n_bad_left = np.sum(w_left_adj < 0)
        n_bad_right = np.sum(w_right_adj < 0)
        raise ValueError(
            f"Vehicle width ({w_veh}m) doesn't fit at some track points! "
            f"{n_bad_left} points too narrow on the left, "
            f"{n_bad_right} points too narrow on the right. "
            f"Reduce w_veh or check the track data."
        )

    def cost_and_grad(alpha):
        Dx = c_x + L @ (alpha * n_x)
        Dy = c_y + L @ (alpha * n_y)
        cost = np.sum(Dx**2 + Dy**2)
        grad = 2 * n_x * (L @ Dx) + 2 * n_y * (L @ Dy)
        return cost, grad

    bounds = list(zip(-w_right_adj, w_left_adj))
    alpha_init = np.zeros(n_points)

    # The problem is badly conditioned (the cost is very flat in some
    # directions), so scipy's default tolerances stop L-BFGS-B before the
    # optimum. These tighter tolerances reach the exact minimum (checked
    # against a bounded least-squares solver) in a few seconds.
    # tight=False keeps scipy's defaults (used only for comparison).
    options = ({"ftol": 1e-15, "gtol": 1e-10,
                "maxiter": 100_000, "maxfun": 200_000} if tight else {})
    result = minimize(
        cost_and_grad, alpha_init,
        method="L-BFGS-B", jac=True, bounds=bounds, options=options
    )
    return result


def compute_speed_profile(x, y, a_y_max=A_LAT_MAX):
    """
    Compute the maximum cornering speed at each point along a path,
    based purely on lateral grip limits (v_max = sqrt(a_y_max * R)).
    Does NOT account for engine/braking limits - straights will show
    unrealistically high values, since this only captures the
    cornering constraint.
    """
    curvature = compute_curvature(x, y)
    curvature_safe = np.maximum(np.abs(curvature), 1e-6)

    R = 1 / curvature_safe
    v_max = np.sqrt(a_y_max * R)
    return v_max


def apply_acceleration_limits(v_max, x, y, a_max=A_ACCEL_MAX,
                              a_brake=A_BRAKE_MAX, v_top_speed=V_TOP,
                              n_laps=3):
    """Forward (acceleration) and backward (braking) sweep plus top-speed cap."""
    n = len(v_max)
    v_profile = np.minimum(v_max, v_top_speed).copy()

    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    ds = np.sqrt((x_next - x)**2 + (y_next - y)**2)

    # Repeat the forward-backward sweep several times so the seam
    # between the last point and point 0 converges
    # to a consistent value, instead of being treated as a hard start.
    for _ in range(n_laps):
        for i in range(n):
            i_prev = (i - 1) % n  # wraps around: point 0's previous is point n-1
            v_reachable = np.sqrt(v_profile[i_prev]**2 + 2 * a_max * ds[i_prev])
            v_profile[i] = min(v_profile[i], v_reachable)

        for i in range(n - 1, -1, -1):
            i_next = (i + 1) % n  # wraps around: point n-1's next is point 0
            v_reachable = np.sqrt(v_profile[i_next]**2 + 2 * a_brake * ds[i])
            v_profile[i] = min(v_profile[i], v_reachable)

    return v_profile


def compute_metrics(x, y, v_profile):
    """
    Compute summary metrics for a path + its speed profile:
    total length, lap time, average speed, min/max speed.
    """
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    ds = np.sqrt((x_next - x)**2 + (y_next - y)**2)

    length = np.sum(ds)
    lap_time = np.sum(ds / v_profile)
    avg_speed = length / lap_time

    return {
        "length_m": length,
        "lap_time_s": lap_time,
        "avg_speed_kmh": avg_speed * 3.6,
        "max_speed_kmh": v_profile.max() * 3.6,
        "min_speed_kmh": v_profile.min() * 3.6,
    }


def lap_metrics(x, y, a_brake=A_BRAKE_MAX):
    """Speed profile + metrics for any closed path, with the same speed model."""
    v_max = compute_speed_profile(x, y)
    v_profile = apply_acceleration_limits(v_max, x, y, a_brake=a_brake)
    return v_max, v_profile, compute_metrics(x, y, v_profile)


def solve_track(csv_path, tight=True):
    """Load a track, optimise the racing line and evaluate both lines."""
    track = load_track(csv_path)
    x = track["x_m"].values
    y = track["y_m"].values
    w_right = track["w_tr_right_m"].values
    w_left = track["w_tr_left_m"].values

    left, right, (n_x, n_y) = compute_edges(x, y, w_left, w_right)
    L = build_second_diff_matrix(len(x))

    result = optimize_racing_line(x, y, w_left, w_right, n_x, n_y, L,
                                  tight=tight)
    racing_x = x + result.x * n_x
    racing_y = y + result.x * n_y

    v_max, v_profile, metrics = lap_metrics(racing_x, racing_y)
    _, _, metrics_centerline = lap_metrics(x, y)

    return {
        "x": x, "y": y, "left": left, "right": right,
        "racing_x": racing_x, "racing_y": racing_y,
        "normals": (n_x, n_y), "result": result,
        "v_max": v_max, "v_profile": v_profile,
        "metrics": metrics, "metrics_centerline": metrics_centerline,
    }


def improvement_pct(lap_reference, lap_new):
    """Lap-time reduction of lap_new relative to lap_reference, in %."""
    return (lap_reference - lap_new) / lap_reference * 100


def plot_result(x, y, left, right, racing_x, racing_y, track_name, save_path):
    """Plot centerline, edges, and optimized racing line."""
    plt.figure(figsize=(10, 8))
    plt.plot(x, y, linewidth=1, color="blue", alpha=0.5, label="Centerline")
    plt.plot(*left, linewidth=1, color="green", label="Left edge")
    plt.plot(*right, linewidth=1, color="red", label="Right edge")
    plt.plot(racing_x, racing_y, linewidth=1.5, color="black", label="Optimized racing line")
    plt.axis("equal")
    plt.title(f"{track_name} — Minimum-Curvature Racing Line")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend()
    plt.savefig(save_path, dpi=150)


def plot_speed_profile(racing_x, racing_y, v_max, v_profile, track_name, save_path):
    """Plot the cornering-only limit and the final speed profile vs distance."""
    ds = np.hypot(np.roll(racing_x, -1) - racing_x, np.roll(racing_y, -1) - racing_y)
    s = np.concatenate([[0.0], np.cumsum(ds)[:-1]])

    plt.figure(figsize=(12, 5))
    plt.plot(s, np.minimum(v_max * 3.6, 500), label="Cornering limit only", alpha=0.5)
    plt.plot(s, v_profile * 3.6, label="With acceleration/braking limits", linewidth=1.5)
    plt.title(f"{track_name} — Speed Profile")
    plt.xlabel("Distance along the lap (m)")
    plt.ylabel("Speed (km/h)")
    plt.ylim(0, 500)
    plt.legend()
    plt.savefig(save_path, dpi=150)


def main():
    parser = argparse.ArgumentParser(
        description="Compute a minimum-curvature racing line and estimate lap time for a track."
    )
    parser.add_argument(
        "track", nargs="?", default="Monza",
        help="track name, as in the CSV file name (default: Monza)"
    )
    parser.add_argument(
        "--data-dir", default="data/racetrack-database/tracks",
        help="folder containing the TUM track CSV files"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="open the plots in a window (they are always saved to results/)"
    )
    args = parser.parse_args()

    track_name = args.track
    csv_path = Path(args.data_dir) / f"{track_name}.csv"

    if not csv_path.exists():
        print(f"Track file not found: {csv_path}")
        available = sorted(p.stem for p in Path(args.data_dir).glob("*.csv"))
        if available:
            print("Available tracks: " + ", ".join(available))
        else:
            print("No track files found. Did you clone the TUM racetrack-database into data/?")
        return

    out = solve_track(csv_path)
    result = out["result"]
    print("Optimization success:", result.success)
    print("Message:", result.message)
    print("Iterations:", result.nit)
    print("Final cost:", result.fun)

    print("\n--- Metrics (optimized racing line) ---")
    for key, value in out["metrics"].items():
        print(f"{key}: {value:.2f}")

    # --- Compare against the centerline (unoptimized baseline) ---
    print("\n--- Metrics (centerline, unoptimized) ---")
    for key, value in out["metrics_centerline"].items():
        print(f"{key}: {value:.2f}")

    improvement = improvement_pct(out["metrics_centerline"]["lap_time_s"],
                                  out["metrics"]["lap_time_s"])
    print(f"\nLap time improvement from optimization: {improvement:.2f}%")

    Path("results").mkdir(exist_ok=True)
    plot_result(out["x"], out["y"], out["left"], out["right"],
                out["racing_x"], out["racing_y"], track_name,
                f"results/{track_name.lower()}_racing_line.png")
    plot_speed_profile(out["racing_x"], out["racing_y"], out["v_max"],
                       out["v_profile"], track_name,
                       f"results/{track_name.lower()}_speed_profile.png")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
