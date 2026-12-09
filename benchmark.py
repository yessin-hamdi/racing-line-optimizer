"""
Run the optimizer on the benchmark tracks and write every number used in the
README and the report to results/benchmark.md.

For each track it reports:
  1. the optimized racing line vs the centerline (same speed model),
  2. the optimized racing line vs TUM's own minimum-curvature raceline
     (from the racetrack-database "racelines" folder, same speed model),
  3. how much the improvement changes if braking is reduced from 25 to 15 m/s^2,
  4. what happens with scipy's default L-BFGS-B tolerances instead of the
     tight ones used by racing_line.py,
  5. the track data itself (number of points, spacing, narrowest width),
  6. measurable differences between this project's line and TUM's.
"""
import argparse
import platform
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree

import racing_line as rl

TRACKS = ["Monza", "Nuerburgring", "Budapest", "Silverstone", "Spa"]
DISPLAY = {"Nuerburgring": "Nürburgring"}


def load_tum_raceline(path):
    line = pd.read_csv(path, comment="#", names=["x_m", "y_m"])
    x, y = line["x_m"].values, line["y_m"].values
    if np.hypot(x[0] - x[-1], y[0] - y[-1]) < 0.1:  # drop duplicated closing point
        x, y = x[:-1], y[:-1]
    return x, y


def database_commit(db_dir):
    try:
        out = subprocess.run(["git", "-C", str(db_dir), "log", "-1",
                              "--format=%h (%ad)", "--date=short"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def plot_overlay(out, tum_x, tum_y, name, save_path):
    plt.figure(figsize=(10, 8))
    plt.plot(*out["left"], linewidth=0.8, color="grey")
    plt.plot(*out["right"], linewidth=0.8, color="grey", label="Track edges")
    plt.plot(tum_x, tum_y, linewidth=1.2, color="tab:orange", label="TUM raceline")
    plt.plot(out["racing_x"], out["racing_y"], linewidth=1.2, color="black",
             linestyle="--", label="This project (racing_line.py)")
    plt.axis("equal")
    plt.title(f"{name} — this project vs TUM minimum-curvature raceline")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--db-dir", default="data/racetrack-database",
                        help="folder of the cloned TUM racetrack-database")
    parser.add_argument("--out", default="results/benchmark.md",
                        help="where to write the results (default: results/benchmark.md)")
    args = parser.parse_args()
    db = Path(args.db_dir)
    Path("results").mkdir(exist_ok=True)

    rows_main, rows_tum, rows_sens, rows_tol, rows_data, rows_diff = [], [], [], [], [], []
    for track in TRACKS:
        name = DISPLAY.get(track, track)
        print(f"Running {name}...")
        t0 = time.perf_counter()
        out = rl.solve_track(db / "tracks" / f"{track}.csv")
        dt = time.perf_counter() - t0
        res, m, mc = out["result"], out["metrics"], out["metrics_centerline"]
        imp = rl.improvement_pct(mc["lap_time_s"], m["lap_time_s"])
        rows_main.append(
            f"| {name} | {m['length_m']:.2f} | {m['lap_time_s']:.2f} | "
            f"{m['avg_speed_kmh']:.2f} | {mc['lap_time_s']:.2f} | {imp:.2f}% | "
            f"{res.nit} | {dt:.1f} |"
        )

        # Track data statistics
        x, y = out["x"], out["y"]
        widths = rl.load_track(db / "tracks" / f"{track}.csv")
        w_left, w_right = widths["w_tr_left_m"].values, widths["w_tr_right_m"].values
        ds = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
        rows_data.append(
            f"| {name} | {len(x)} | {ds.mean():.2f} | {ds.min():.2f} | {ds.max():.2f} | "
            f"{(w_left + w_right).min():.2f} | {(w_left + w_right).max():.2f} |"
        )

        # Comparison with TUM's raceline, evaluated with the same speed model
        tum_x, tum_y = load_tum_raceline(db / "racelines" / f"{track}.csv")
        _, _, mt = rl.lap_metrics(tum_x, tum_y)
        gap = (m["lap_time_s"] - mt["lap_time_s"]) / mt["lap_time_s"] * 100
        dist, _ = cKDTree(np.column_stack([tum_x, tum_y])).query(
            np.column_stack([out["racing_x"], out["racing_y"]]))
        rows_tum.append(
            f"| {name} | {m['lap_time_s']:.2f} | {mt['lap_time_s']:.2f} | "
            f"{gap:+.2f}% | {dist.mean():.2f} | {dist.max():.2f} |"
        )
        plot_overlay(out, tum_x, tum_y, name,
                     f"results/{track.lower()}_vs_tum.png")

        # Differences from TUM's line: margin to the track edge, curvature peaks,
        # and lap time if this project's car were narrower (0.8 m instead of 2 m)
        _, idx = cKDTree(np.column_stack([x, y])).query(np.column_stack([tum_x, tum_y]))
        n_x, n_y = out["normals"]
        tum_offset = (tum_x - x[idx]) * n_x[idx] + (tum_y - y[idx]) * n_y[idx]
        tum_margin = np.minimum(w_left[idx] - tum_offset, w_right[idx] + tum_offset).min()
        own_margin = np.minimum(w_left - out["result"].x, w_right + out["result"].x).min()
        k_line = np.abs(rl.compute_curvature(out["racing_x"], out["racing_y"]))
        k_own, c = k_line.max(), int(np.argmax(k_line))
        ds_line = np.hypot(np.roll(out["racing_x"], -1) - out["racing_x"],
                           np.roll(out["racing_y"], -1) - out["racing_y"])
        ds_peak = (ds_line[c - 1] + ds_line[c]) / 2
        k_tum = np.abs(rl.compute_curvature(tum_x, tum_y)).max()
        L = rl.build_second_diff_matrix(len(x))
        narrow = rl.optimize_racing_line(x, y, w_left, w_right, n_x, n_y, L, w_veh=0.8)
        _, _, m_narrow = rl.lap_metrics(x + narrow.x * n_x, y + narrow.x * n_y)
        rows_diff.append(
            f"| {name} | {own_margin:.2f} | {tum_margin:.2f} | {k_own:.3f} | {k_tum:.3f} | "
            f"{m['min_speed_kmh']:.1f} | {mt['min_speed_kmh']:.1f} | "
            f"{ds_peak:.2f} | {ds_line.min():.2f} | {m_narrow['lap_time_s']:.2f} |"
        )

        # Sensitivity of the improvement to the braking limit
        _, _, m15 = rl.lap_metrics(out["racing_x"], out["racing_y"], a_brake=15.0)
        _, _, mc15 = rl.lap_metrics(out["x"], out["y"], a_brake=15.0)
        imp15 = rl.improvement_pct(mc15["lap_time_s"], m15["lap_time_s"])
        rows_sens.append(
            f"| {name} | {imp:.2f}% | {m15['lap_time_s']:.2f} | "
            f"{mc15['lap_time_s']:.2f} | {imp15:.2f}% |"
        )

        # Same problem with scipy's default solver tolerances
        out_d = rl.solve_track(db / "tracks" / f"{track}.csv", tight=False)
        rd = out_d["result"]
        shift = np.max(np.hypot(out_d["racing_x"] - out["racing_x"],
                                out_d["racing_y"] - out["racing_y"]))
        rows_tol.append(
            f"| {name} | {rd.nit} | {rd.fun:.4f} | {res.nit} | {res.fun:.4f} | "
            f"{out_d['metrics']['lap_time_s']:.2f} | {m['lap_time_s']:.2f} | {shift:.2f} |"
        )

    lines = [
        "# Benchmark results",
        "",
        "Generated by `python benchmark.py`.",
        "",
        f"- TUM racetrack-database commit: {database_commit(db)}",
        f"- {platform.system()} {platform.release()}, "
        f"Python {platform.python_version()}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, pandas {pd.__version__}",
        f"- Parameters: lateral {rl.A_LAT_MAX} m/s², acceleration {rl.A_ACCEL_MAX} m/s², "
        f"braking {rl.A_BRAKE_MAX} m/s², top speed {rl.V_TOP} m/s, "
        f"vehicle width {rl.W_VEH} m",
        "- Improvement = lap-time reduction of the optimized line vs the centerline, "
        "both evaluated with the same speed model.",
        "",
        "## 1. Optimized racing line vs centerline",
        "",
        "| Track | Length (m) | Lap time (s) | Avg speed (km/h) | Centerline lap (s) "
        "| Improvement | Solver iterations | Run time (s) |",
        "|---|---|---|---|---|---|---|---|",
        *rows_main,
        "",
        "Run time covers optimisation and speed profiles, and depends on the machine.",
        "",
        "## 2. Comparison with TUM's minimum-curvature raceline (same speed model)",
        "",
        "| Track | This project (s) | TUM raceline (s) | Gap | Mean distance (m) "
        "| Max distance (m) |",
        "|---|---|---|---|---|---|",
        *rows_tum,
        "",
        "Gap = how much slower this project's line is than TUM's line. "
        "Distance = distance from each point of this project's line to the "
        "nearest point of TUM's line.",
        "",
        "## 3. Sensitivity to the braking limit (25 → 15 m/s²)",
        "",
        "| Track | Improvement at 25 m/s² | Lap at 15 m/s² (s) | Centerline at 15 m/s² (s) "
        "| Improvement at 15 m/s² |",
        "|---|---|---|---|---|",
        *rows_sens,
        "",
        "## 4. Solver tolerance: scipy defaults vs the tight settings used",
        "",
        "| Track | Iterations (default) | Cost (default) | Iterations (tight) "
        "| Cost (tight) | Lap (default, s) | Lap (tight, s) | Max line shift (m) |",
        "|---|---|---|---|---|---|---|---|",
        *rows_tol,
        "",
        "Cost = discrete bending energy (lower is better). Max line shift = largest "
        "distance between the two solutions at the same track point.",
        "",
        "## 5. Track data",
        "",
        "| Track | Points | Mean spacing (m) | Min spacing (m) | Max spacing (m) "
        "| Narrowest width (m) | Widest width (m) |",
        "|---|---|---|---|---|---|---|",
        *rows_data,
        "",
        "## 6. Differences between this project's line and TUM's",
        "",
        "| Track | Min edge margin, this project (m) | Min edge margin, TUM (m) "
        "| Max curvature, this project (1/m) | Max curvature, TUM (1/m) "
        "| Min speed, this project (km/h) | Min speed, TUM (km/h) "
        "| Point spacing at this project's curvature peak (m) "
        "| Min point spacing on this project's line (m) | Lap with 0.8 m car (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows_diff,
        "",
        "Edge margin = distance from the line to the nearest track edge (for TUM's line, "
        "approximated by projecting onto the nearest centerline point's normal). "
        "Curvature is computed the same way for both lines (three neighbouring points). "
        "Point spacing at the peak = mean length of the two segments next to the point "
        "of maximum curvature (the centerline spacing is about 5 m, table 5). "
        "Last column: this project's optimizer re-run with a 0.8 m vehicle width, "
        "everything else unchanged (compare with the 2 m result in table 1).",
        "",
    ]
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
