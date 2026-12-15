"""How sensitive is camera-only tracking to errors of the controller's model?

The controller reconstructs the face from pixels with its own camera model
and its own belief about the detection latency.  Here one of these is made
wrong at a time: the field of view, the mounting angle of the camera, the
latency.  Camera perception, predictive strategy, 30 Hz, servo tau 50 ms,
18 fps, true latency 0.1 s, the slow trajectories (max face speed
<= 0.5 m/s) of benchmark seed 2026 held to >= 10 s, camera pointed at the
face at t = 0.

Run: python model_error_study.py     Writes results/model_error_study.txt.
"""

import os
import time
from multiprocessing import Pool

import numpy as np

from factor_isolation import MAX_SPEED, trajectory, wilson
from ik import solve_pointing
from kinematics import Robot
from simulate import run
from tracker import TrackerConfig

SEED = 2026
N = 100
BASE = dict(strategy="predictive", perception="camera", dt=1 / 30, servo_tau=0.05, camera_fps=18.0, latency=0.1)
VARIANTS = {
    "exact model": {},
    "field of view believed 10 % smaller": dict(fov_scale=0.9),
    "field of view believed 10 % larger": dict(fov_scale=1.1),
    "camera mounting believed tilted by 2 deg": dict(mount_error_deg=2.0),
    "camera mounting believed tilted by 5 deg": dict(mount_error_deg=5.0),
    "latency believed 0.03 s shorter": dict(latency_error=-0.03),
    "latency believed 0.03 s longer": dict(latency_error=0.03),
    "latency believed 0.1 s shorter (no compensation)": dict(latency_error=-0.1),
    "latency believed 0.1 s longer": dict(latency_error=0.1),
    "latency believed 0.2 s longer": dict(latency_error=0.2),
}


def _one(task):
    name, k = task
    robot = Robot()
    tr = trajectory(SEED, k)
    q0 = solve_pointing(robot, robot.mid(), tr.position(0.0)).q
    res = run(tr, TrackerConfig(**{**BASE, **VARIANTS[name]}, seed=k), q0=q0)
    return name, int(res.success()), int(res.kept_in_view()), res.metrics()["settled_error_deg"]


def main():
    t_start = time.time()
    cases = [k for k in range(N) if trajectory(SEED, k).max_speed() <= MAX_SPEED]
    with Pool() as pool:
        rows = pool.map(_one, [(name, k) for name in VARIANTS for k in cases], chunksize=4)
    n = len(cases)
    lines = ["Sensitivity to errors of the controller's model: camera perception, predictive, 30 Hz, servo tau 50 ms,",
             f"18 fps, true latency 0.1 s; {n} random trajectories with max face speed <= {MAX_SPEED} m/s (seed {SEED}, held to >= 10 s),",
             "camera pointed at the face at t = 0.  One model error per row.  95 % = Wilson interval of the success rate.", "",
             f"{'controller model':50s} {'success':>8s} {'rate':>6s} {'95 % interval':>15s} {'in view':>8s} {'mean settled rms':>18s}"]
    for name in VARIANTS:
        cell = [r for r in rows if r[0] == name]
        ok, view = sum(r[1] for r in cell), sum(r[2] for r in cell)
        lo, hi = wilson(ok, n)
        lines.append(f"{name:50s} {ok:>4d}/{n:<3d} {100 * ok / n:5.0f}% {lo:6.0f} to {hi:3.0f}% {view:>4d}/{n:<3d} "
                     f"{np.mean([r[3] for r in cell]):14.2f} deg")
    lines += ["", f"total wall time {time.time() - t_start:.0f} s ({len(VARIANTS) * n} runs in parallel processes)"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(here, "results", "model_error_study.txt"), "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
