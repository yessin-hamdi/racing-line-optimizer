"""
Make the two figures that appear only in the technical report
(the other report figures are the plots in results/).

Run from the repository root:
    python report/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import racing_line as rl  # noqa: E402
from benchmark import load_tum_raceline  # noqa: E402

DB = Path("data/racetrack-database")
OUT = Path("report/figures")


def arc_length(x, y):
    ds = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
    return np.concatenate([[0.0], np.cumsum(ds)[:-1]])


def figure_offset_formulation():
    """Close-up of real Monza data: centerline, normals, offsets, racing line."""
    out = rl.solve_track(DB / "tracks" / "Monza.csv")
    x, y = out["x"], out["y"]
    n_x, n_y = out["normals"]
    alpha = out["result"].x
    c = int(np.argmax(np.abs(alpha)))
    w = slice(c - 14, c + 15)

    plt.figure(figsize=(8, 6))
    plt.plot(out["left"][0][w], out["left"][1][w], color="grey", linewidth=1,
             label="Track edges")
    plt.plot(out["right"][0][w], out["right"][1][w], color="grey", linewidth=1)
    plt.plot(x[w], y[w], "o-", color="tab:blue", markersize=3, linewidth=1,
             label="Centerline points")
    plt.plot(out["racing_x"][w], out["racing_y"][w], "o-", color="black",
             markersize=3, linewidth=1.5, label="Optimized line")
    for i in range(c - 14, c + 15, 2):
        plt.plot([x[i], out["racing_x"][i]], [y[i], out["racing_y"][i]],
                 color="tab:orange", linewidth=1)
    plt.plot([], [], color="tab:orange", label="Offset alpha along the normal")
    plt.annotate(f"alpha = {alpha[c]:.2f} m",
                 xy=((x[c] + out["racing_x"][c]) / 2, (y[c] + out["racing_y"][c]) / 2),
                 xytext=(20, -20), textcoords="offset points",
                 arrowprops={"arrowstyle": "->"})
    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Monza, 29 points around the largest offset")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(OUT / "offset_formulation_monza.png", dpi=150)
    plt.close()
    print(f"Offset figure: Monza point {c}, alpha = {alpha[c]:.2f} m")


def figure_curvature_peak_nurburgring():
    """Zoom on the corner where this project's line has its curvature peak."""
    out = rl.solve_track(DB / "tracks" / "Nuerburgring.csv")
    x, y = out["x"], out["y"]
    rx, ry = out["racing_x"], out["racing_y"]
    k_own = np.abs(rl.compute_curvature(rx, ry))
    c = int(np.argmax(k_own))
    w = slice(c - 30, c + 31)

    tum_x, tum_y = load_tum_raceline(DB / "racelines" / "Nuerburgring.csv")
    _, v_tum, _ = rl.lap_metrics(tum_x, tum_y)
    s_center = arc_length(x, y)
    _, idx = cKDTree(np.column_stack([x, y])).query(np.column_stack([tum_x, tum_y]))
    in_window = (idx >= c - 30) & (idx <= c + 30)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(out["left"][0][w], out["left"][1][w], color="grey", linewidth=1,
             label="Track edges")
    ax1.plot(out["right"][0][w], out["right"][1][w], color="grey", linewidth=1)
    ax1.plot(tum_x[in_window], tum_y[in_window], color="tab:orange", linewidth=1.5,
             label="TUM raceline")
    ax1.plot(rx[w], ry[w], "o-", color="black", markersize=2.5, linewidth=1,
             label="This project")
    ax1.plot(rx[c], ry[c], "o", color="red", markersize=7,
             label=f"Curvature peak ({k_own[c]:.3f} 1/m)")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("Nürburgring, around the curvature peak")
    ax1.legend(loc="best", fontsize=8)

    order = np.argsort(s_center[idx[in_window]])
    ax2.plot(s_center[w], out["v_profile"][w] * 3.6, color="black", label="This project")
    ax2.plot(s_center[idx[in_window]][order], v_tum[in_window][order] * 3.6,
             color="tab:orange", label="TUM raceline")
    ax2.axvline(s_center[c], color="red", linestyle=":", linewidth=1)
    ax2.set_xlabel("Distance along the centerline (m)")
    ax2.set_ylabel("Speed (km/h)")
    ax2.set_title("Speed from the same model on both lines")
    ax2.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "curvature_peak_nurburgring.png", dpi=150)
    plt.close(fig)
    print(f"Curvature-peak figure: Nürburgring point {c}, curvature {k_own[c]:.3f} 1/m, "
          f"speed {out['v_profile'][c] * 3.6:.1f} km/h; "
          f"TUM minimum speed in window {v_tum[in_window].min() * 3.6:.1f} km/h")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure_offset_formulation()
    figure_curvature_peak_nurburgring()
