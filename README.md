# Racing Line Optimizer

A minimum-curvature trajectory optimizer that computes a racing line through
a racetrack and estimates lap time, given only the track's centerline
geometry and width. I built it as a personal project to explore optimization
methods applied to autonomous/motorsport systems.

**Technical report (PDF):** [English](report/racing_line_report_en.pdf) ·
[Français](report/racing_line_report_fr.pdf) ·
**Demo video:** [YouTube (74 s)](https://youtu.be/XqIZ9ilR01U)

![Minimum-curvature racing line at Monza](results/monza_racing_line.png)

## What it does

Given a track's centerline coordinates and left/right width at each point
(from real F1/DTM circuit data), the optimizer finds a path that minimizes
overall curvature while staying within track boundaries (accounting for
vehicle width). This approximates a fast racing line: it cuts corners toward
the inside and uses the full width of the track instead of following the
centerline.

A simplified physics model then estimates a speed profile along that line
(cornering-grip limit, acceleration/braking limits, top-speed cap), from
which lap time, average speed and other metrics are computed.

## Method

- Each point on the racing line is expressed as an offset (`alpha`) from
  the centerline, along the local perpendicular direction. This reduces the
  problem to one variable per track point, bounded by the available track
  width on each side (minus half the vehicle width, so the whole car stays
  on track).
- Curvature is approximated by a discrete "bending energy" (sum of squared
  second differences of position), which is a quadratic function of `alpha`.
- The resulting problem is a convex quadratic program with simple bounds. It
  is solved with `scipy.optimize.minimize` (L-BFGS-B) and an analytically
  derived gradient. The problem is badly conditioned, so scipy's default
  tolerances stop the solver early, at a point that even differs between
  computers (table 4 in [`results/benchmark.md`](results/benchmark.md)
  and [`results/benchmark_linux.md`](results/benchmark_linux.md)). The code uses tighter
  tolerances, and `check_exact.py` confirms that the result then matches an
  exact bounded least-squares solution (on Budapest the costs agree to a
  relative difference of about 4e-13).
- Speed is estimated per point from lateral grip (`v = sqrt(a_y_max * R)`),
  then refined with a forward-backward acceleration/braking sweep (repeated
  three times, since the track is a closed loop) and a top-speed cap.
- Lap time is estimated as `T = sum(ds_i / v_i)` over the whole lap.

The approach is inspired by Heilmeier et al., *"Minimum Curvature
Trajectory Planning and Control for an Autonomous Race Car"* (2020), but the
implementation here (offset formulation, cost derivation, solver setup) is
my own. TUM's reference implementation additionally uses cubic splines for
the geometry, iterative refinement (IQP) and a dedicated QP solver.

## Physical parameters

All parameters are set at the top of `racing_line.py`:

| Parameter | Value | Meaning |
|---|---|---|
| `A_LAT_MAX` | 15 m/s² (~1.5 g) | maximum lateral (cornering) acceleration |
| `A_ACCEL_MAX` | 10 m/s² (~1.0 g) | maximum longitudinal acceleration |
| `A_BRAKE_MAX` | 25 m/s² (~2.5 g) | maximum braking deceleration |
| `V_TOP` | 100 m/s (360 km/h) | top speed |
| `W_VEH` | 2 m | vehicle width |

These are round, illustrative values. **They are not calibrated to any real
car**, and they are not fully consistent with each other. Without
aerodynamic downforce, the same tyres limit both cornering and braking, so a
car that can only corner at ~1.5 g could not brake at 2.5 g. The model also
treats braking and cornering grip separately (no friction circle), and the
acceleration limit does not fall with speed as it would for a real,
power-limited car. Because of this, the lap times should not be compared
with real lap times.

What the model is used for is comparing two lines under the same
assumptions. That comparison is not very sensitive to the braking value:
reducing braking from 25 to 15 m/s² changes the improvement by at most 0.17
percentage points on the five tracks below (table 3 in
[`results/benchmark.md`](results/benchmark.md)).

## Benchmark results

All numbers below are produced by `python benchmark.py`, which writes them
to [`results/benchmark.md`](results/benchmark.md). Track data: TUM
racetrack-database, commit `e59595d` (2021-09-18). The reference run is on
my PC (Windows 11, Python 3.14);
[`results/benchmark_linux.md`](results/benchmark_linux.md) is the same
benchmark on a Linux machine as a cross-check. All results agree; only the
solver iteration counts, the run times and the deliberately unconverged
runs of table 4 differ.

**Improvement** is the lap-time reduction of the optimized line compared
with driving the centerline, with both lines evaluated by the same speed
model:
`(T_centerline - T_optimized) / T_centerline`. The centerline is a baseline,
not what a real driver would do, so this number measures how much the
optimization helps inside this model, not a gain over a real driver.

| Track | Length (m) | Lap time (s) | Avg speed (km/h) | Centerline lap (s) | Improvement |
|---|---|---|---|---|---|
| Monza | 5757.78 | 91.56 | 226.39 | 98.59 | 7.13% |
| Nürburgring | 5056.56 | 102.71 | 177.23 | 114.42 | 10.24% |
| Budapest | 4315.35 | 94.52 | 164.36 | 103.32 | 8.52% |
| Silverstone | 5810.36 | 109.70 | 190.68 | 126.28 | 13.13% |
| Spa | 6948.93 | 123.51 | 202.55 | 139.68 | 11.58% |

Average improvement: 10.12%. On these five tracks, the ones with longer
sequences of corners (Silverstone, Spa) gain more than Monza, which is
dominated by straights. That fits the idea that minimum-curvature
optimization helps most where there is more curvature to smooth out, but
five tracks are not enough to call it a measured relationship.

![Speed profile at Monza](results/monza_speed_profile.png)

### Comparison with TUM's raceline

Nothing here is validated against real lap times or telemetry. As a
reference, I compared my line with the minimum-curvature racelines published
in the TUM racetrack-database, evaluating both with my speed model:

| Track | This project (s) | TUM raceline (s) | Gap | Mean distance (m) | Max distance (m) |
|---|---|---|---|---|---|
| Monza | 91.56 | 89.92 | +1.82% | 1.26 | 2.80 |
| Nürburgring | 102.71 | 101.52 | +1.17% | 1.63 | 12.66 |
| Budapest | 94.52 | 93.25 | +1.36% | 1.25 | 5.14 |
| Silverstone | 109.70 | 106.81 | +2.71% | 1.83 | 7.04 |
| Spa | 123.51 | 121.61 | +1.56% | 1.38 | 5.00 |

My line stays on average 1.2–1.8 m from TUM's, but it is 1.2–2.7% slower
on every track. Tables 5 and 6 in `results/benchmark.md` show two measurable
reasons:

- **Safety margin.** My line always keeps 1 m from the edge (half of the
  2 m car width); TUM's comes within 0.2–0.4 m. Re-running my optimizer with
  a 0.8 m car recovers 0.3–1.0 s per lap, so this explains only part of the
  gap.
- **Curvature peaks where points bunch up.** My line has local curvature
  peaks 1.9–4.4 times higher than the maximum on TUM's line, which set much lower
  minimum speeds (34–43 km/h vs 59–74 km/h). At those peaks, the line's
  points are only about 2.5–3.5 m apart instead of about 5 m. A second
  difference behaves roughly like curvature × spacing², so where points
  bunch up on the inside of a tight corner, the bending-energy cost
  underestimates the real curvature and the optimizer has little reason to
  avoid it. This is the "evenly spaced points" assumption failing in
  practice (see *Future work*).

Overlay plots are saved as `results/<track>_vs_tum.png`.

## Data

Track geometry comes from TUM's open-source
[racetrack-database](https://github.com/TUMFTM/racetrack-database)
(F1/DTM circuit centerlines, widths and reference racelines).

## Setup

```bash
git clone https://github.com/yessin-hamdi/racing-line-optimizer.git
cd racing-line-optimizer

# Track data (TUM racetrack-database), downloaded into data/
git clone https://github.com/TUMFTM/racetrack-database data/racetrack-database
# To reproduce the numbers above exactly, use the same database commit:
git -C data/racetrack-database checkout e59595d

# Optional but recommended: a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
# source venv/Scripts/activate  # Windows (Git Bash)

pip install -r requirements.txt
```

## Usage

```bash
python racing_line.py              # Monza (default)
python racing_line.py Spa          # any track in the data folder
python racing_line.py Spa --show   # also open the plots in a window
python racing_line.py --help       # all options

python benchmark.py                # all five tracks + TUM comparison -> results/benchmark.md
python check_exact.py Budapest     # compare with an exact solver (slow, ~1-5 min)
python report/make_figures.py      # the two extra figures used in the report
python video/make_video.py         # the ~75 s demo video (needs ffmpeg, or: pip install imageio-ffmpeg)
```

`racing_line.py` computes the minimum-curvature racing line, estimates its
speed profile and lap time, compares it with the centerline, and saves two
plots per track in `results/`: the racing line and the speed profile.
If the track name is wrong, it lists the available tracks.
Use `--data-dir` if your track files are in another folder.

## Status and limitations

Working proof of concept. Known simplifications:

- no aerodynamic downforce, constant tyre grip, no friction circle, and
  uncalibrated parameters (see *Physical parameters*);
- single-pass (non-iterative) curvature optimization on the raw
  centerline points, without splines;
- curvature in the speed model is computed from three neighbouring points,
  so it is sensitive to small irregularities in the track data.

## Future work

- **Dedicated QP solver.** The optimization is a convex quadratic program
  with bounds on each variable. L-BFGS-B is a general-purpose method: with
  scipy's default tolerances it stopped before reaching the optimum, after
  988–4,608 iterations on my PC, and where it stopped depended on the
  machine (this is why the first version of this README could not be
  reproduced elsewhere). With the tighter tolerances used now it needs about
  7,000–16,000 iterations and gives the same result on both machines
  (table 4 in `results/benchmark.md` and `results/benchmark_linux.md`). A
  dedicated QP solver would solve the problem exactly in far fewer steps.
- **Uneven point spacing.** The bending-energy term uses plain second
  differences, which approximate curvature only when points are evenly
  spaced. The centerline spacing is about 5 m, but moving points sideways
  changes it: on the inside of tight corners it drops to about 2.5 m, and
  that is exactly where my line has its curvature peaks (see the TUM
  comparison above). Dividing by the local spacing, resampling, or using
  splines as TUM does would remove this assumption.
- **More realistic vehicle model**: downforce, a friction circle combining
  braking and cornering, speed-dependent acceleration, then calibration
  against a real car.
- **Minimum-time instead of minimum-curvature**, or the iterative
  refinement used by TUM.
- A machine-learning surrogate trained to approximate the optimizer's
  output directly from track geometry.

## Author

Yassin Hamdi
