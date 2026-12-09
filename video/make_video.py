"""
Build the ~75 s demo video from the project's own results.

Run from the repository root:
    python video/make_video.py

Needs ffmpeg: either on the PATH, or installed with `pip install imageio-ffmpeg`.
Every number shown in the video is computed here by the project's code.
Output: video/racing_line_demo.mp4
"""
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import racing_line as rl  # noqa: E402
from benchmark import TRACKS, DISPLAY, load_tum_raceline  # noqa: E402

DB = ROOT / "data" / "racetrack-database"
OUT = ROOT / "video" / "racing_line_demo.mp4"
W, H, FPS, DPI = 1280, 720, 30, 100
FADE = 0.4  # seconds of cross-fade at the start of each scene

BG = "#101317"
FG = "#F2F2F2"
DIM = "#9AA3AD"
EDGE = "#6B7480"
CENTER = "#4C8DFF"
MINE = "#FFFFFF"
TUM = "#FF9F1C"
PEAK = "#FF4D4D"
ACCENT = "#FF9F1C"
REPO = "github.com/yessin-hamdi/racing-line-optimizer"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": DIM,
    "xtick.color": DIM, "ytick.color": DIM, "axes.edgecolor": "#3A424C",
    "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
})


# ---------------------------------------------------------------- video output
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Install it, or run: pip install imageio-ffmpeg")


class Video:
    """Each scene is encoded to its own file (with its cross-fade inside),
    then the files are joined without re-encoding."""

    def __init__(self, out):
        self.out = out
        self.ffmpeg = ffmpeg_exe()
        self.tmp = out.parent / "_scenes"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.files = []
        self.last = None
        self.proc = None

    def start(self):
        n = len(self.files)
        self.part = self.tmp / f"scene_{n:02d}.part.mp4"
        self.final = self.tmp / f"scene_{n:02d}.mp4"
        self.proc = subprocess.Popen(
            [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(self.part)],
            stdin=subprocess.PIPE)
        self.first = True

    def write(self, frame):
        if self.first and self.last is not None:
            n = int(FADE * FPS)
            for k in range(n):
                a = (k + 1) / (n + 1)
                mix = (self.last * (1 - a) + frame * a).astype(np.uint8)
                self.proc.stdin.write(mix.tobytes())
        self.first = False
        self.proc.stdin.write(frame.tobytes())
        self.last = frame

    def hold(self, frame, seconds):
        for _ in range(int(round(seconds * FPS))):
            self.write(frame)

    def end(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            sys.exit(f"ffmpeg failed on {self.part.name}")
        self.part.replace(self.final)
        self.files.append(self.final)

    def finish(self):
        listing = self.tmp / "list.txt"
        listing.write_text("".join(f"file '{f.name}'\n" for f in self.files))
        part = self.out.with_name(self.out.stem + ".part.mp4")
        subprocess.run([self.ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(part)],
                       check=True)
        part.replace(self.out)
        for f in self.files:
            f.unlink()
        listing.unlink()
        self.tmp.rmdir()


# ---------------------------------------------------------------- drawing
def new_fig():
    return plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)


def to_frame(fig):
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return frame


def caption(fig, text, size=17, sub=None):
    fig.patches.append(plt.Rectangle((0, 0), 1, 0.11, transform=fig.transFigure,
                                     color="#0A0C0F", zorder=-1))
    if sub:
        fig.text(0.5, 0.068, text, ha="center", va="center", fontsize=size, color=FG)
        fig.text(0.5, 0.025, sub, ha="center", va="center", fontsize=12, color=DIM)
    else:
        fig.text(0.5, 0.055, text, ha="center", va="center", fontsize=size, color=FG)


def card(title, lines, footer=None, kicker=None):
    fig = new_fig()
    y = 0.70
    if kicker:
        fig.text(0.08, 0.80, kicker, fontsize=16, color=ACCENT, weight="bold")
    fig.text(0.08, y, title, fontsize=36, weight="bold", color=FG, va="center")
    y -= 0.12
    for line in lines:
        fig.text(0.08, y, line, fontsize=21, color=FG if not line.startswith("  ") else DIM,
                 va="center")
        y -= 0.075
    if footer:
        fig.text(0.08, 0.08, footer, fontsize=16, color=DIM)
    return to_frame(fig)


def track_axes(fig, rect, x, y, pad=40):
    ax = fig.add_axes(rect)
    ax.set_aspect("equal")
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.axis("off")
    return ax


def closed(a):
    return np.append(a, a[0])


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


# ---------------------------------------------------------------- scenes
def scene_morph(v, monza):
    """Centerline slides into the optimized line (full track + zoom)."""
    x, y = monza["x"], monza["y"]
    n_x, n_y = monza["normals"]
    alpha = monza["result"].x
    span = 80  # points (~400 m): zoom on the corner with the largest net turn
    turn = rl.compute_curvature(x, y)   # signed, so chicanes (left + right) cancel out
    total = [abs(np.take(turn, np.arange(i, i + span), mode="wrap").sum()) for i in range(len(x))]
    start = int(np.argmax(total))
    w = np.arange(start - 10, start + span + 10) % len(x)
    zx = np.concatenate([monza["left"][0][w], monza["right"][0][w]])
    zy = np.concatenate([monza["left"][1][w], monza["right"][1][w]])

    def frame(t, text):
        px, py = x + t * alpha * n_x, y + t * alpha * n_y
        fig = new_fig()
        ax = track_axes(fig, [0.02, 0.13, 0.46, 0.82], x, y)
        for e in (monza["left"], monza["right"]):
            ax.plot(closed(e[0]), closed(e[1]), color=EDGE, lw=0.8)
        ax.plot(closed(px), closed(py), color=MINE, lw=1.6)
        ax.add_patch(plt.Rectangle((zx.min() - 8, zy.min() - 8), np.ptp(zx) + 16,
                                   np.ptp(zy) + 16, fill=False, ec=ACCENT, lw=1.5))
        ax.text(0.02, 0.98, "Monza", transform=ax.transAxes, fontsize=20, weight="bold",
                va="top", color=FG)
        az = track_axes(fig, [0.52, 0.13, 0.46, 0.82], zx, zy, pad=6)
        for e in (monza["left"], monza["right"]):
            az.plot(e[0][w], e[1][w], color=EDGE, lw=1.2)
        az.plot(x[w], y[w], "o-", color=CENTER, ms=3, lw=1, label="Centerline")
        for i in w[::3]:
            az.plot([x[i], px[i]], [y[i], py[i]], color=ACCENT, lw=1)
        az.plot(px[w], py[w], "o-", color=MINE, ms=3.5, lw=2, label="Racing line")
        az.legend(loc="upper center", frameon=False, fontsize=13, labelcolor=FG)
        caption(fig, text)
        return to_frame(fig)

    v.start()
    first = "Start from the centerline. Each point may only slide sideways, along the track normal."
    second = ("The optimizer picks the offsets that bend the line least, "
              "keeping the car 1 m inside the edges.")
    v.hold(frame(0.0, first), 1.6)
    for k in range(int(3.0 * FPS)):
        v.write(frame(ease(k / (3.0 * FPS - 1)), first if k < 45 else second))
    v.hold(frame(1.0, second), 3.4)
    v.end()


def scene_speed(v, monza):
    """Monza coloured by speed, with a cursor sweeping the speed trace."""
    rx, ry, vp = monza["racing_x"], monza["racing_y"], monza["v_profile"] * 3.6
    ds = np.hypot(np.roll(rx, -1) - rx, np.roll(ry, -1) - ry)
    s = np.concatenate([[0.0], np.cumsum(ds)[:-1]])
    m, mc = monza["metrics"], monza["metrics_centerline"]
    pts = np.column_stack([closed(rx), closed(ry)])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    norm = plt.Normalize(0, 360)
    text = (f"Monza lap: {m['lap_time_s']:.2f} s on the optimized line, "
            f"{mc['lap_time_s']:.2f} s on the centerline (same speed model)")
    sub = ("Speed model: 1.5 g cornering, 1 g acceleration, 2.5 g braking, 360 km/h top speed "
           "(round values, not calibrated on a real car)")

    def frame(i):
        fig = new_fig()
        ax = track_axes(fig, [0.01, 0.15, 0.34, 0.80], rx, ry)
        lc = LineCollection(segs, cmap="plasma", norm=norm, lw=4)
        lc.set_array(vp)
        ax.add_collection(lc)
        ax.plot(rx[i], ry[i], "o", color=FG, ms=11, mec=BG, mew=2)
        cax = fig.add_axes([0.37, 0.25, 0.012, 0.55])
        cb = fig.colorbar(lc, cax=cax)
        cb.set_label("km/h", color=DIM)
        cb.outline.set_visible(False)
        a2 = fig.add_axes([0.50, 0.22, 0.47, 0.66])
        a2.plot(s, vp, color="#4A5260", lw=1.2)
        a2.plot(s[:i + 1], vp[:i + 1], color=ACCENT, lw=2.2)
        a2.plot(s[i], vp[i], "o", color=FG, ms=8)
        a2.set_xlim(0, s[-1])
        a2.set_ylim(0, 400)
        a2.set_xlabel("Distance along the lap (m)")
        a2.set_ylabel("Speed (km/h)")
        a2.text(0.01, 1.03, f"{vp[i]:.0f} km/h", transform=a2.transAxes, fontsize=20,
                weight="bold", color=FG)
        for side in ("top", "right"):
            a2.spines[side].set_visible(False)
        caption(fig, text, sub=sub)
        return to_frame(fig)

    v.start()
    n = int(7.0 * FPS)
    idx = np.linspace(0, len(rx) - 1, n).astype(int)
    for i in idx:
        v.write(frame(i))
    v.hold(frame(idx[-1]), 1.5)
    v.end()


def scene_results(v, results):
    names = [r[0] for r in results]
    imp = np.array([r[1] for r in results])
    lo, hi = int(np.argmin(imp)), int(np.argmax(imp))
    text = (f"Faster than the centerline on every track: {imp[lo]:.2f}% ({names[lo]}) to "
            f"{imp[hi]:.2f}% ({names[hi]}), average {imp.mean():.2f}%")

    def frame(t):
        fig = new_fig()
        ax = fig.add_axes([0.20, 0.20, 0.70, 0.62])
        ax.barh(names[::-1], imp[::-1] * t, color=ACCENT, height=0.6)
        if t >= 1:
            for k, val in enumerate(imp[::-1]):
                ax.text(val + 0.2, k, f"{val:.2f}%", va="center", fontsize=17, color=FG)
        ax.set_xlim(0, imp.max() * 1.18)
        ax.tick_params(axis="y", labelsize=18, colors=FG, length=0)
        ax.set_xlabel("Improvement over the centerline (%)")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        fig.text(0.08, 0.89, "Five circuits from the TUM racetrack database", fontsize=26,
                 weight="bold")
        caption(fig, text)
        return to_frame(fig)

    v.start()
    for k in range(int(1.2 * FPS)):
        v.write(frame(ease(k / (1.2 * FPS - 1))))
    v.hold(frame(1.0), 5.0)
    v.end()


def scene_tum(v, nur, gaps):
    """Nürburgring corner where this project's line has its curvature peak."""
    x, y = nur["x"], nur["y"]
    rx, ry = nur["racing_x"], nur["racing_y"]
    k_line = np.abs(rl.compute_curvature(rx, ry))
    c = int(np.argmax(k_line))
    w = np.arange(c - 30, c + 31)
    tx, ty = load_tum_raceline(DB / "racelines" / "Nuerburgring.csv")
    _, v_tum, _ = rl.lap_metrics(tx, ty)
    _, idx = cKDTree(np.column_stack([x, y])).query(np.column_stack([tx, ty]))
    inw = (idx >= w[0]) & (idx <= w[-1])
    order = np.argsort(idx[inw])
    s_c = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    ds_line = np.hypot(np.roll(rx, -1) - rx, np.roll(ry, -1) - ry)
    ds_peak = (ds_line[c - 1] + ds_line[c]) / 2
    v_me, v_t = nur["v_profile"][c] * 3.6, v_tum[inw].min() * 3.6

    first = (f"Reference: TUM's published minimum-curvature lines. On every track mine is "
             f"{min(gaps):.1f}–{max(gaps):.1f}% slower.")
    second = (f"Why: inside tight corners my points bunch up ({ds_peak:.1f} m apart, not ~5 m), "
              f"so the cost underweights the corner.")

    def frame(show_tum, show_speed, text):
        fig = new_fig()
        ax = fig.add_axes([0.03, 0.14, 0.42, 0.80])
        for e in (nur["left"], nur["right"]):
            ax.plot(e[0][w], e[1][w], color=EDGE, lw=1.2)
        if show_tum:
            ax.plot(tx[inw][order], ty[inw][order], color=TUM, lw=2.4, label="TUM raceline")
        ax.plot(rx[w], ry[w], "o-", color=MINE, ms=3, lw=1.4, label="This project")
        if show_speed:
            ax.plot(rx[c], ry[c], "o", color=PEAK, ms=12, label="Curvature peak")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.legend(loc="lower right", frameon=False, fontsize=13, labelcolor=FG)
        ax.text(0.0, 1.0, "Nürburgring", transform=ax.transAxes, fontsize=20, weight="bold",
                va="top")
        a2 = fig.add_axes([0.54, 0.24, 0.42, 0.62])
        a2.plot(s_c[w], nur["v_profile"][w] * 3.6, color=MINE, lw=2, label="This project")
        if show_tum:
            a2.plot(s_c[idx[inw]][order], v_tum[inw][order] * 3.6, color=TUM, lw=2,
                    label="TUM raceline")
        if show_speed:
            a2.axvline(s_c[c], color=PEAK, ls=":", lw=1.5)
            a2.text(0.20, 0.92, f"Slowest, TUM line: {v_t:.1f} km/h", color=TUM, fontsize=16,
                    transform=a2.transAxes)
            a2.text(0.20, 0.83, f"Slowest, my line: {v_me:.1f} km/h", color=PEAK, fontsize=16,
                    transform=a2.transAxes)
        a2.set_ylim(0, 330)
        a2.set_xlabel("Distance along the centerline (m)")
        a2.set_ylabel("Speed (km/h)")
        a2.legend(loc="lower right", frameon=False, fontsize=13, labelcolor=FG)
        for side in ("top", "right"):
            a2.spines[side].set_visible(False)
        caption(fig, text, size=16)
        return to_frame(fig)

    v.start()
    v.hold(frame(False, False, first), 1.5)
    v.hold(frame(True, False, first), 3.0)
    v.hold(frame(True, True, second), 5.0)
    v.end()


# ---------------------------------------------------------------- main
def main():
    if not (DB / "tracks").exists():
        sys.exit("Track data not found. Clone the TUM racetrack-database into data/ first.")
    print("Solving the five tracks...")
    sols, results, gaps = {}, [], []
    for t in TRACKS:
        out = rl.solve_track(DB / "tracks" / f"{t}.csv")
        sols[t] = out
        m, mc = out["metrics"], out["metrics_centerline"]
        results.append((DISPLAY.get(t, t), rl.improvement_pct(mc["lap_time_s"], m["lap_time_s"])))
        tx, ty = load_tum_raceline(DB / "racelines" / f"{t}.csv")
        _, _, mt = rl.lap_metrics(tx, ty)
        gaps.append((m["lap_time_s"] - mt["lap_time_s"]) / mt["lap_time_s"] * 100)

    v = Video(OUT)
    print("Rendering...")
    v.start()
    v.hold(card("Minimum-curvature racing lines",
                ["Computing a racing line on real circuits from the track",
                 "shape alone, estimating the lap time, and checking the result."],
                footer=f"Yassin Hamdi  ·  {REPO}", kicker="PERSONAL PROJECT"), 5.0)
    v.end()

    v.start()
    v.hold(card("Why do drivers take these lines?",
                ["Outside before the corner, inside at the apex,",
                 "outside again on the exit: the line opens up the corner.",
                 "Can a computer find that line from the track geometry alone?"],
                kicker="THE QUESTION"), 5.5)
    v.end()

    v.start()
    v.hold(card("How it works",
                ["1. One unknown per point: a sideways offset from the centerline.",
                 "2. Minimise the total bending of the line, car fully on track.",
                 "  A convex quadratic problem, solved with SciPy's L-BFGS-B.",
                 "3. Estimate the lap time with a simple speed model:",
                 "  cornering grip, acceleration, braking, top speed."],
                kicker="METHOD"), 8.0)
    v.end()

    scene_morph(v, sols["Monza"])
    scene_speed(v, sols["Monza"])
    scene_results(v, results)

    v.start()
    v.hold(card("Checking the results",
                ["Is the solver really at the optimum?",
                 "  With SciPy's default settings it stopped early, and at a",
                 "  different point on each computer. Tighter tolerances give the",
                 "  same result on two machines, confirmed by an exact solver.",
                 "Is the line any good? Compare with an independent reference."],
                kicker="VERIFICATION"), 8.0)
    v.end()

    scene_tum(v, sols["Nuerburgring"], gaps)

    v.start()
    v.hold(card("What I would do next",
                ["Fix the point-spacing problem (splines, as TUM does).",
                 "Use a dedicated QP solver: exact, and far fewer iterations.",
                 "A realistic car: downforce, friction circle, calibrated limits.",
                 "Then move from minimum curvature to minimum lap time."],
                kicker="NEXT STEPS"), 6.5)
    v.end()

    v.start()
    v.hold(card("Racing Line Optimizer  v1.0",
                ["Code, benchmark and technical report (English and French):",
                 f"  {REPO}",
                 "Track data: TUM racetrack-database."],
                footer="Yassin Hamdi  ·  December 2026"), 5.0)
    v.end()

    v.finish()
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
