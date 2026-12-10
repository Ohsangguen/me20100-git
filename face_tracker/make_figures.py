"""Regenerate the example figures and figures/README_figures.txt (run: python make_figures.py).

Every figure is one `python main.py track ...` command; the command and its
printed output are written next to the figures.  The PINN figures come from
pinn_experiments.py.
"""

import contextlib
import csv
import io
import os

from main import main

RUNS = {
    "success_lateral_predictive": "--trajectory lateral --speed 0.8 --strategy predictive --animate figures/success_lateral_predictive.gif",
    "success_line_fast_ik": "--trajectory line --speed 1.2 --strategy ik",
    "success_circle_predictive": "--trajectory circle --speed 0.5 --strategy predictive",
    "csv_noisy_predictive": "--csv data/face_example.csv --strategy predictive --noise 0.02 --dropout 0.1",
    "fail_lateral_jacobian_lag100ms": "--trajectory lateral --speed 0.8 --strategy jacobian --tau 0.1 --rate 15",
    "fail_lateral_fast_ik_lag100ms": "--trajectory lateral --speed 1.5 --strategy ik --tau 0.1 --rate 15",
    "camera_csv_real_success": "--csv data/face_example.csv --real --strategy predictive",
    "camera_line_slow_real_success": "--trajectory line --speed 0.3 --real --strategy predictive --animate figures/camera_line_slow_real_success.gif",
    "camera_lateral_latency300_fail": "--trajectory lateral --speed 0.8 --perception camera --latency 0.3 --strategy predictive",
    "camera_lateral_latency100_success": "--trajectory lateral --speed 0.8 --perception camera --latency 0.1 --strategy predictive",
    "camera_lateral_nocompensation_fail": "--trajectory lateral --speed 0.5 --perception camera --latency 0.3 --strategy jacobian --no-latency-compensation",
    "camera_scan_from_behind": "--csv data/face_from_behind.csv --perception camera --strategy predictive --animate figures/camera_scan_from_behind.gif",
    "camera_wander_latency100_success": "--trajectory wander --speed 0.5 --duration 12 --perception camera --latency 0.1 --strategy predictive",
    "tau_assumed_008_fail": "--trajectory lateral --speed 1.0 --strategy predictive --tau 0.2 --tau-model 0.08",
    "tau_identified_020_success": "--trajectory lateral --speed 1.0 --strategy predictive --tau 0.2",
}


def architecture(path):
    """Block diagram of the program: world, controller, offline identification."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set(xlim=(0, 13), ylim=(0, 6.6))
    ax.axis("off")

    def group(x, y, w, h, title, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="0.45", lw=1.2, alpha=0.3))
        ax.text(x + 0.12, y + h - 0.1, title, fontsize=11.5, fontweight="bold", va="top")

    def box(x, y, w, h, title, body):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc="white", ec="k", lw=1.1))
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=8.8, linespacing=1.3)

    def arrow(p0, p1, text="", at=None, ha="center", va="center"):
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=1.6, color="k"))
        if text:
            x, y = at if at else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.16)
            ax.text(x, y, text, fontsize=9, ha=ha, va=va, color="tab:blue", linespacing=1.25)

    group(0.15, 3.85, 9.95, 2.6, "World  (simulate.py runs the loop)", "tab:orange")
    group(0.15, 0.15, 9.95, 2.75, "Controller  (sees detections and its own joint readings only)", "tab:blue")
    group(10.35, 0.15, 2.5, 6.3, "Offline identification", "tab:green")

    box(0.45, 4.1, 2.45, 1.6, "trajectories.py", "face path $p_f(t)$\n11 generators or a CSV file\n(hidden from the controller)")
    box(3.6, 4.1, 2.9, 1.6, "perception.CameraModel", "pinhole projection, field of view\nframe rate, latency queue $L$\ndetection probability, pixel noise")
    box(7.3, 4.1, 2.5, 1.6, "servo model (tracker.py)", "$\\tau\\,\\dot q + q = q_\\mathrm{cmd}$\nvelocity, acceleration\nand joint limits")
    box(0.45, 0.55, 2.45, 1.75, "kinematics.py, ik.py", "forward kinematics, Jacobians,\ndamped least-squares\ninverse kinematics\n(used by estimator and tracker)")
    box(3.6, 0.55, 2.9, 1.75, "perception.FaceEstimator", "3D position from the pixels and the\njoint history at the capture time,\nvelocity, latency extrapolation,\ncoast / lost")
    box(7.3, 0.55, 2.5, 1.75, "tracker.Tracker", "ik / jacobian / predictive\n(horizon from $\\tau$),\nscan when lost,\ncommand limits")
    box(10.55, 4.1, 2.1, 1.6, "real SO-101 logs", "data/real_sessions\ntime, command $u$,\nmeasured angle $q$")
    box(10.55, 0.55, 2.1, 1.75, "pinn_servo.py", "PINN with\ntrainable $\\tau$,\nleast squares as an\nindependent check")

    arrow((2.9, 4.9), (3.6, 4.9), "$p_f(t)$")
    arrow((7.3, 4.9), (6.5, 4.9), "$q_\\mathrm{act}$")
    arrow((6.2, 4.1), (6.2, 2.3), "detections $(u, v, w)$ with capture time,\nonly inside the image, delayed by $L$", at=(6.05, 3.38), ha="right")
    arrow((6.5, 1.4), (7.3, 1.4), "$\\hat p_f,\\ \\hat v$")
    arrow((2.9, 1.4), (3.6, 1.4))
    arrow((8.1, 2.3), (8.1, 4.1), "$q_\\mathrm{cmd}$", at=(7.98, 3.38), ha="right")
    arrow((9.2, 4.1), (9.2, 2.3), "$q_\\mathrm{act}$\n(joint\nreading)", at=(9.3, 3.38), ha="left")
    arrow((11.6, 4.1), (11.6, 2.3), "$(t, u, q)$", at=(11.72, 3.38), ha="left")
    arrow((10.55, 1.4), (9.8, 1.4), "$\\tau$", at=(10.18, 1.62))
    ax.text(9.95, 5.98, "result per period: errors, flags; per run: SUCCESS / FAIL  (main.py, benchmark.py, visualize.py)",
            fontsize=8.6, ha="right", va="top", color="0.25")

    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _rate(rows, key, **where):
    cell = [float(r[key]) for r in rows if all(float(r[k]) == v if not isinstance(v, str) else r[k] == v for k, v in where.items())]
    return 100.0 * sum(cell) / len(cell)


def benchmark_figure(path, oracle="results/benchmark_seed2026.csv", camera="results/benchmark_camera_seed2026.csv"):
    """The two benchmark tables as one figure, drawn from the result files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(oracle, newline="", encoding="utf-8") as f:
        a = list(csv.DictReader(f))
    with open(camera, newline="", encoding="utf-8") as f:
        b = list(csv.DictReader(f))
    colors = {"ik": "#4477AA", "jacobian": "#CC6677", "predictive": "#228833"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.2))
    taus = sorted({float(r["servo_tau"]) for r in a})
    rates = sorted({float(r["rate"]) for r in a})
    for s, c in colors.items():
        for rate, style, marker in zip(rates, (":", "--", "-"), ("o", "s", "^")):
            ax1.plot([1000 * t for t in taus], [_rate(a, "success", strategy=s, servo_tau=t, rate=rate) for t in taus],
                     style, color=c, marker=marker, ms=4, lw=1.4, label=f"{s}, {rate:.0f} Hz")
    ax1.set_xlabel("servo time constant [ms]")
    ax1.set_ylabel("success rate [%]")
    ax1.set_xticks([1000 * t for t in taus])
    ax1.set_ylim(0, 105)
    ax1.set_title("ideal perception (oracle)", fontsize=10)
    ax1.legend(fontsize=6.5, ncol=3, loc="lower left", frameon=False)
    lats = sorted({float(r["latency"]) for r in b})
    x = range(len(lats))
    ok = [_rate(b, "success", strategy="predictive", latency=v) for v in lats]
    moving = [_rate(b, "success_moving", strategy="predictive", latency=v) for v in lats]
    view = [_rate(b, "in_view", strategy="predictive", latency=v) for v in lats]
    w = 0.27
    for k, (vals, label, c) in enumerate(((ok, "success (rms <= 3 deg)", "#228833"), (moving, "success, moving part only", "#99CC99"),
                                          (view, "kept in view", "#BBBBBB"))):
        bars = ax2.bar([i + (k - 1) * w for i in x], vals, w, label=label, color=c)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + 0.5 * w, v + 1.5, f"{v:.0f}", ha="center", fontsize=7)
    ax2.set_xticks(list(x), [f"{1000 * v:.0f}" for v in lats])
    ax2.set_xlabel("detection latency [ms]")
    ax2.set_ylabel("share of 100 trajectories [%]")
    ax2.set_ylim(0, 112)
    ax2.set_title("camera perception, predictive, 18 fps", fontsize=10)
    ax2.legend(fontsize=7, frameon=False, loc="upper right")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    os.makedirs("figures", exist_ok=True)
    architecture("figures/architecture.png")
    benchmark_figure("figures/benchmark_overview.png")
    log = []
    for name, args in RUNS.items():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["track"] + args.split() + ["--plot", f"figures/{name}.png"])
        out = buf.getvalue()
        log.append(f"== {name}: python main.py track {args}\n{out}")
        print(name, "->", [l for l in out.splitlines() if l.startswith("result")][0], flush=True)
    log.append("== pinn_servo_identification, pinn_servo_sparse: python pinn_experiments.py\n"
               + open("results/pinn_servo_summary.txt", encoding="utf-8").read())
    open("figures/README_figures.txt", "w", encoding="utf-8").write("\n".join(log))
