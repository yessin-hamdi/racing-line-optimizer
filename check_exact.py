"""
Check that racing_line.py reaches the true optimum on one track.

The optimisation can be written as a bounded linear least-squares problem,
    minimise |A alpha + b|^2   subject to  lower <= alpha <= upper,
with A = [L diag(n_x); L diag(n_y)] and b = [L x; L y]. scipy's lsq_linear
(method "bvls") solves this exactly, but it works on a dense matrix and is
slow (a few minutes per track), so it is only used here as a check.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.sparse import diags, vstack

import racing_line as rl


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("track", nargs="?", default="Budapest")
    parser.add_argument("--data-dir", default="data/racetrack-database/tracks")
    args = parser.parse_args()

    track = rl.load_track(Path(args.data_dir) / f"{args.track}.csv")
    x, y = track["x_m"].values, track["y_m"].values
    w_right, w_left = track["w_tr_right_m"].values, track["w_tr_left_m"].values
    _, _, (n_x, n_y) = rl.compute_edges(x, y, w_left, w_right)
    L = rl.build_second_diff_matrix(len(x))

    result = rl.optimize_racing_line(x, y, w_left, w_right, n_x, n_y, L)

    A = vstack([L @ diags(n_x), L @ diags(n_y)]).toarray()
    b = np.concatenate([L @ x, L @ y])
    lower = -(w_right - rl.W_VEH / 2)
    upper = w_left - rl.W_VEH / 2
    t0 = time.perf_counter()
    exact = lsq_linear(A, -b, bounds=(lower, upper), method="bvls", tol=1e-12)
    dt = time.perf_counter() - t0
    exact_cost = np.sum((A @ exact.x + b) ** 2)

    print(f"Track: {args.track}")
    print(f"L-BFGS-B (racing_line.py) cost: {result.fun:.6f}")
    print(f"Exact (bvls) cost:              {exact_cost:.6f}  ({dt:.0f} s)")
    print(f"Relative difference:            {(result.fun - exact_cost) / exact_cost:.2e}")
    print(f"Max difference in alpha:        {np.max(np.abs(result.x - exact.x)):.3f} m")


if __name__ == "__main__":
    main()
