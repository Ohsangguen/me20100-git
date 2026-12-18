"""Which of the real-arm limitations decides tracking success?

The settings of the real-arm experiment (tracker.REAL: slow servos, servo lag, 18 fps, pixel noise,
missed detections, 0.3 s detection latency) are applied together, then one
factor at a time is idealised.  The trajectories are the slow ones (max face
speed <= 0.5 m/s) among the 100 random trajectories of each of the two
benchmark seeds, held to at least 10 s, with the camera pointed at the face
at t = 0.  Two estimator variants are included because they were considered
and rejected.  Each count comes with a 95 % Wilson interval of the rate and,
since every variant runs the same trajectories, an exact McNemar test against
the experiment settings (paired outcomes).

Run: python factor_isolation.py     Writes results/factor_isolation.txt.
"""

import math
import os
import time
from multiprocessing import Pool

import numpy as np

from benchmark import case_rng
from ik import solve_pointing
from kinematics import Robot
from simulate import run
from tracker import REAL, TrackerConfig
from trajectories import extend, random_trajectory

SEEDS = (2026, 2027)
N = 100
MAX_SPEED = 0.5
VARIANTS = {
    "experiment settings (latency 0.3 s)": {},
    "servo speed and detection rate as logged (90 deg/s, 10 fps)": dict(max_velocity=math.radians(90), camera_fps=10.0, detect_prob=1.0),
    "fast servos (3 rad/s, no acceleration limit)": dict(max_velocity=3.0, max_accel=None),
    "no servo lag (tau = 0)": dict(servo_tau=0.0),
    "30 fps": dict(camera_fps=30.0),
    "no pixel noise, no missed detections": dict(pixel_noise=0.0, size_noise=0.0, detect_prob=1.0),
    "latency 0.1 s": dict(latency=0.1),
    "latency 0": dict(latency=0.0),
    "estimator: second order (acceleration)": dict(estimator_order=2),
    "estimator: velocity window 0.5 s": dict(velocity_window=0.5),
}


def trajectory(seed, k):
    return extend(random_trajectory(case_rng(seed, k)), 10.0)


def slow_cases():
    return [(seed, k) for seed in SEEDS for k in range(N) if trajectory(seed, k).max_speed() <= MAX_SPEED]


def wilson(k, n, z=1.96):
    """95 % Wilson score interval of a rate k/n, in per cent."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def mcnemar_p(b, c):
    """Exact two-sided McNemar test of paired outcomes: b and c trajectories
    changed in each direction; p of a split at least this uneven if both
    directions were equally likely."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def p_text(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def _one(task):
    name, seed, k = task
    robot = Robot()
    tr = trajectory(seed, k)
    q0 = solve_pointing(robot, robot.mid(), tr.position(0.0)).q
    res = run(tr, TrackerConfig(strategy="predictive", perception="camera", **{**REAL, **VARIANTS[name]}), q0=q0)
    m = res.metrics()
    return name, seed, int(res.success()), int(res.kept_in_view()), m["settled_error_deg"], m["settled_error_in_view_deg"]


def main():
    t_start = time.time()
    cases = slow_cases()
    per_seed = {seed: sum(1 for s, _ in cases if s == seed) for seed in SEEDS}
    with Pool() as pool:
        rows = pool.map(_one, [(name, seed, k) for name in VARIANTS for seed, k in cases], chunksize=4)
    n = len(cases)
    lines = [f"Factor isolation: predictive strategy, camera perception, experiment settings (servo tau {REAL['servo_tau']:.2f} s), 30 Hz;",
             f"{n} random trajectories with max face speed <= {MAX_SPEED} m/s among the {N} of each benchmark seed "
             f"({', '.join(f'seed {s}: {c}' for s, c in per_seed.items())}; held to >= 10 s),",
             "camera pointed at the face at t = 0.  One factor is changed per row.  95 % = Wilson interval of the success rate.",
             "paired = trajectories that turn to success / to failure against the first row, with the exact McNemar p.",
             "rms in view = settled rms over the periods with the face in the image (comparable to the real logs, which only",
             "hold an error while the face is detected).", "",
             f"{'variant':46s} {'success':>8s} {'rate':>6s} {'95 % interval':>15s} " + " ".join(f"{'seed ' + str(s):>10s}" for s in SEEDS)
             + f" {'in view':>8s} {'mean settled rms':>18s} {'rms in view':>12s} {'paired':>16s}"]
    base = [r[2] for r in rows if r[0] == next(iter(VARIANTS))]
    for name in VARIANTS:
        cell = [r for r in rows if r[0] == name]
        b = sum(1 for x, r in zip(base, cell) if not x and r[2])
        c = sum(1 for x, r in zip(base, cell) if x and not r[2])
        ok, view = sum(r[2] for r in cell), sum(r[3] for r in cell)
        lo, hi = wilson(ok, n)
        by_seed = " ".join(f"{sum(r[2] for r in cell if r[1] == s):>6d}/{per_seed[s]:<3d}" for s in SEEDS)
        lines.append(f"{name:46s} {ok:>4d}/{n:<3d} {100 * ok / n:5.0f}% {lo:6.0f} to {hi:3.0f}% {by_seed} {view:>4d}/{n:<3d} "
                     f"{np.mean([r[4] for r in cell]):14.2f} deg {np.nanmean([r[5] for r in cell]):8.2f} deg"
                     f"   +{b:<2d} -{c:<2d} {p_text(mcnemar_p(b, c))}")
    lines += ["", f"total wall time {time.time() - t_start:.0f} s ({len(VARIANTS) * n} runs in parallel processes)"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(here, "results", "factor_isolation.txt"), "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
