"""Does the servo time constant identified by the PINN make the arm track better?

The real servo has tau = 0.20 s (pinn_servo.py).  The predictive strategy aims
tau + dt / kappa ahead, so it needs tau.  This script tracks the
same random face trajectories with a world whose servos have tau = 0.20 s and
a controller that believes
    0.08 s   the value assumed before the identification
    0.20 s   the value identified by the PINN
and reports the pointing error.  Run: python tau_study.py [n]
Writes results/tau_study_summary.txt.
"""

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from factor_isolation import mcnemar_p, p_text

TAU_REAL, TAU_ASSUMED = 0.20, 0.08
CASES = {
    "oracle, servo limits of the real arm": dict(perception="oracle", max_velocity=math.radians(45), max_accel=math.radians(250)),
    "oracle, fast servos (3 rad/s)": dict(perception="oracle"),
    "camera, experiment settings, latency 0.1 s": dict(perception="camera", latency=0.1, real=True),
    "camera, experiment settings, latency 0.3 s": dict(perception="camera", latency=0.3, real=True),
}


def one(task):
    case, tau_model, k, seed = task
    import trajectories as traj
    from benchmark import case_rng, case_seed
    from ik import solve_pointing
    from kinematics import Robot
    from simulate import run
    from tracker import REAL, TrackerConfig
    tr = traj.extend(traj.random_trajectory(case_rng(seed, k)), 10.0)
    kw = dict(CASES[case])
    if kw.pop("real", False):
        kw = {**{key: v for key, v in REAL.items() if key != "latency"}, **kw}
    cfg = TrackerConfig(strategy="predictive", dt=1 / 30, seed=case_seed(seed, k), **{**kw, "servo_tau": TAU_REAL, "tau_model": tau_model})
    robot = Robot()
    q0 = solve_pointing(robot, robot.mid(), tr.position(0.0)).q                    # start with the face in view
    res = run(tr, cfg, robot=robot, q0=q0)
    m = res.metrics()
    return case, tau_model, k, bool(res.success()), float(m["settled_error_deg"]), float(tr.max_speed()), bool(res.kept_in_view())


def main(n=100, seed=2026):
    t_start = time.time()
    tasks = [(c, tm, k, seed) for c in CASES for tm in (TAU_ASSUMED, TAU_REAL) for k in range(n)]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, tasks, chunksize=8))
    lines = [f"Effect of the identified servo time constant on tracking ({n} random trajectories, seed {seed}, predictive strategy,",
             f"30 Hz, true servo tau = {TAU_REAL:.2f} s, camera starts on the face).  settled rms = rms pointing error from 1 s after",
             "the face is first in view, mean over trajectories.  'paired' = trajectories on which the identified tau is better",
             "(sign test p) and trajectories that turn to success / to failure with it (exact McNemar p).",
             "in view = runs in which the face stays in the image (out of view <= 1 %), whatever the pointing error.", "",
             f"{'case':40s} {'controller tau':>15s} {'success':>8s} {'in view':>8s} {'settled rms':>12s} {'median':>8s} "
             f"{'slow faces (<= 0.5 m/s): success, in view':>44s}"]
    for c in CASES:
        err, won = {}, {}
        for tm in (TAU_ASSUMED, TAU_REAL):
            r = [x for x in rows if x[0] == c and x[1] == tm]
            e = np.array([x[4] for x in r]); ok = np.array([x[3] for x in r]); slow = np.array([x[5] <= 0.5 for x in r])
            view = np.array([x[6] for x in r])
            err[tm], won[tm] = e, ok
            label = f"{tm:.2f} s ({'assumed' if tm == TAU_ASSUMED else 'PINN'})"
            lines.append(f"{c:40s} {label:>15s} {100 * ok.mean():7.0f}% {100 * view.mean():7.0f}% {np.nanmean(e):10.2f}° {np.nanmedian(e):7.2f}° "
                         f"{100 * ok[slow].mean():12.0f}%, {100 * view[slow].mean():.0f}% ({np.nanmean(e[slow]):.2f}°, n={slow.sum()})")
        d = err[TAU_ASSUMED] - err[TAU_REAL]
        good = np.isfinite(d)
        up, down = int((d[good] > 0).sum()), int((d[good] < 0).sum())
        b = int((~won[TAU_ASSUMED] & won[TAU_REAL]).sum())
        c = int((won[TAU_ASSUMED] & ~won[TAU_REAL]).sum())
        lines.append(f"{'':40s} paired: better on {up} of {int(good.sum())} ({p_text(mcnemar_p(up, down))}), "
                     f"mean reduction {np.nanmean(d):+.2f}°; success +{b} -{c} ({p_text(mcnemar_p(b, c))})")
        lines.append("")
    lines.append(f"total wall time {time.time() - t_start:.0f} s ({len(tasks)} runs in parallel processes)")
    text = "\n".join(lines)
    print(text)
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(here, "results", "tau_study_summary.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")     # the degree sign, also when the output is redirected on Windows
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
