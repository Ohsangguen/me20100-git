"""Which of the measured real-arm limitations decides tracking success?

The real settings (tracker.REAL: slow servos, servo lag, 18 fps, pixel noise,
missed detections, 0.3 s detection latency) are applied together, then one
factor at a time is idealised.  The trajectories are the slow ones (max face
speed <= 0.5 m/s) among the first 40 random trajectories of the benchmark
seed, held to at least 10 s, with the camera pointed at the face at t = 0.
Two estimator variants are included because they were considered and rejected.

Run: python factor_isolation.py     Writes results/factor_isolation.txt.
"""

import os
import time

import numpy as np

from benchmark import case_rng
from ik import solve_pointing
from kinematics import Robot
from simulate import run
from tracker import REAL, TrackerConfig
from trajectories import extend, random_trajectory

SEED = 2026
MAX_SPEED = 0.5
VARIANTS = {
    "real settings (latency 0.3 s)": {},
    "fast servos (3 rad/s, no acceleration limit)": dict(max_velocity=3.0, max_accel=None),
    "no servo lag (tau = 0)": dict(servo_tau=0.0),
    "30 fps": dict(camera_fps=30.0),
    "no pixel noise, no missed detections": dict(pixel_noise=0.0, size_noise=0.0, detect_prob=1.0),
    "latency 0.1 s": dict(latency=0.1),
    "latency 0": dict(latency=0.0),
    "estimator: second order (acceleration)": dict(estimator_order=2),
    "estimator: velocity window 0.5 s": dict(velocity_window=0.5),
}


def cases():
    robot = Robot()
    out = []
    for k in range(40):
        tr = extend(random_trajectory(case_rng(SEED, k)), 10.0)
        if tr.max_speed() <= MAX_SPEED:
            out.append((tr, solve_pointing(robot, robot.mid(), tr.position(0.0)).q))
    return out


def main():
    t_start = time.time()
    trajectories = cases()
    lines = [f"Factor isolation: predictive strategy, camera perception, real settings (servo tau {REAL['servo_tau']:.2f} s), 30 Hz;",
             f"{len(trajectories)} random trajectories with max face speed <= {MAX_SPEED} m/s (seed {SEED}, held to >= 10 s),",
             "camera pointed at the face at t = 0.  One factor is changed per row.", "",
             f"{'variant':46s} {'success':>8s} {'in view':>8s} {'mean settled rms':>18s}"]
    for name, override in VARIANTS.items():
        kw = {**REAL, **override}
        results = [run(tr, TrackerConfig(strategy="predictive", perception="camera", **kw), q0=q0) for tr, q0 in trajectories]
        ok = sum(r.success() for r in results)
        view = sum(r.kept_in_view() for r in results)
        err = np.mean([r.metrics()["settled_error_deg"] for r in results])
        lines.append(f"{name:46s} {ok:>4d}/{len(results):<3d} {view:>4d}/{len(results):<3d} {err:14.2f} deg")
        print(lines[-1], flush=True)
    lines += ["", f"total wall time {time.time() - t_start:.0f} s ({len(VARIANTS) * len(trajectories)} runs, one process)"]
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(here, "results", "factor_isolation.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
