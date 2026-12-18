"""Part IV - benchmark: many random face trajectories x control strategies
x servo lag x control rate.  Writes results/<name>.csv and a summary.

    python main.py benchmark --n 200 --seed 2026
    python main.py benchmark --n 1000 --seed 2026 --strategies ik jacobian predictive \
                             --taus 0 0.05 0.1 --rates 15 30 60
"""

import csv
import itertools
import os
import statistics
import time
from multiprocessing import Pool

import numpy as np

from ik import solve_pointing
from kinematics import Robot
from simulate import MIN_WINDOW, SUCCESS_ERROR_DEG, SUCCESS_OUT_OF_VIEW, run
from tracker import REAL, TrackerConfig
from trajectories import extend, random_trajectory



def _mean(values):
    vals = [v for v in values if v == v]
    return statistics.mean(vals) if vals else float("nan")


def case_rng(seed, k):
    """Random generator of trajectory k of a benchmark seed.  Seeded with
    the pair (seed, k), so two seeds share no trajectory (seed + k would
    make seed 2027 repeat 99 of the 100 trajectories of seed 2026)."""
    return np.random.default_rng([seed, k])


def case_seed(seed, k):
    """An integer seed for the noise generators of run k, independent between benchmark seeds."""
    return int(np.random.SeedSequence([seed, k]).generate_state(1)[0])


def _one(task):
    k, seed, strategy, tau, rate, noise, dropout, perception, latency, fps, real, min_duration, start_in_view = task
    tr = extend(random_trajectory(case_rng(seed, k)), min_duration)
    q0 = None
    if start_in_view:                      # the operator pointed the camera at the person before starting
        robot = Robot()
        q0 = solve_pointing(robot, robot.mid(), tr.position(0.0)).q
    kw = dict(strategy=strategy, dt=1.0 / rate, servo_tau=tau, noise_std=noise, dropout=dropout, seed=case_seed(seed, k),
              perception=perception)
    if perception == "camera":
        kw.update(latency=latency, camera_fps=fps)
    if real:
        kw.update({key: v for key, v in REAL.items() if key not in ("latency", "camera_fps", "servo_tau")})
    res = run(tr, TrackerConfig(**kw), q0=q0)
    m = res.metrics()
    moving_part = res.metrics(eval_from=tr.params.get("hold_before", 0.0))
    return dict(index=k, kind=tr.kind, max_speed=round(tr.max_speed(), 3), duration=round(tr.duration, 2),
                strategy=strategy, servo_tau=tau, rate=rate, noise_std=noise, dropout=dropout,
                perception=perception, latency=latency, fps=fps,
                **{key: round(v, 4) if isinstance(v, float) else v for key, v in m.items()},
                success=int(res.success()), in_view=int(res.kept_in_view()),
                success_moving=int(res.success_moving(tr.params.get("hold_before", 0.0))),
                moving_share_moving_part=round(moving_part["moving_share"], 4))


def run_benchmark(n=200, seed=2026, strategies=("ik", "jacobian", "predictive"), taus=(0.0, 0.05, 0.1),
                  rates=(15, 30, 60), noise=0.0, dropout=0.0, workers=None, out=None,
                  perception="oracle", latencies=(0.3,), fps=(18.0,), real=False, min_duration=0.0,
                  start_in_view=False):
    if n < 1:
        raise ValueError("n must be at least 1")
    # the default name carries n, so a quick run with another n does not replace a stored result
    out = out or os.path.join("results", f"benchmark_n{n}_seed{seed}.csv")
    if perception == "oracle":
        latencies, fps = (0.0,), (0.0,)
    tasks = [(k, seed, s, tau, rate, noise, dropout, perception, lat, f, real, min_duration, start_in_view)
             for s, tau, rate, lat, f in itertools.product(strategies, taus, rates, latencies, fps) for k in range(n)]
    t0 = time.perf_counter()
    rows = []
    with Pool(workers) as pool:
        for row in pool.imap_unordered(_one, tasks, chunksize=8):
            rows.append(row)
            if len(rows) % 200 == 0 or len(rows) == len(tasks):
                print(f"[{len(rows):6d}/{len(tasks)}] {time.perf_counter() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["strategy"], r["servo_tau"], r["rate"], r["latency"], r["fps"], r["index"]))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"Benchmark: n={n} trajectories per cell, seed={seed}, perception={perception}"
             + (f", noise={noise} m, dropout={dropout}" if perception == "oracle" else "")
             + (" (settings of the real-arm experiment: 45 deg/s, 250 deg/s^2, pixel noise 8 px, detection 90 %)" if real else "")
             + (f", trajectories held to >= {min_duration:.0f} s" if min_duration else "")
             + (", camera pointed at the face at t = 0" if start_in_view else ""),
             f"  success = one second after the face is first in view: out of view <= {100 * SUCCESS_OUT_OF_VIEW:.0f} % "
             f"and rms error <= {SUCCESS_ERROR_DEG} deg (evaluation window of at least {MIN_WINDOW:.0f} s)",
             "  in view = the weaker goal: out of view <= 1 % in the same window, whatever the pointing error",
             "  moving  = the success verdict on the moving part only: the window starts no earlier than the end of the",
             "            stand-still phase put in front of a short trajectory (window of at least 0.5 s)",
             f"  the face moves (> 0.05 m/s) in {100 * _mean(r['moving_share'] for r in rows):.0f} % of the evaluation window on average "
             f"(moving part: {100 * _mean(r['moving_share_moving_part'] for r in rows):.0f} %; the rest are stops inside the trajectories)",
             "", f"  {'strategy':11s} {'tau [ms]':>8s} {'rate [Hz]':>9s} {'lat [ms]':>8s} {'fps':>5s} {'success':>8s} {'moving':>8s} {'in view':>8s} "
             f"{'rms err':>8s} {'settled':>8s} {'max err':>8s} {'out of view*':>12s} {'saturated':>10s} "
             f"{'acquire':>8s} {'ms/period':>10s}"]
    for s, tau, rate, lat, f in itertools.product(strategies, taus, rates, latencies, fps):
        cell = [r for r in rows if r["strategy"] == s and r["servo_tau"] == tau and r["rate"] == rate
                and r["latency"] == lat and r["fps"] == f]
        lines.append(f"  {s:11s} {1000 * tau:8.0f} {rate:9d} {1000 * lat:8.0f} {f:5.0f} "
                     f"{100 * _mean(r['success'] for r in cell):7.1f}% "
                     f"{100 * _mean(r['success_moving'] for r in cell):7.1f}% "
                     f"{100 * _mean(r['in_view'] for r in cell):7.1f}% "
                     f"{_mean(r['rms_error_deg'] for r in cell):8.2f} "
                     f"{_mean(r['settled_error_deg'] for r in cell):8.2f} "
                     f"{_mean(r['max_error_deg'] for r in cell):8.2f} "
                     f"{100 * _mean(r['settled_out_of_view'] for r in cell):11.2f}% "
                     f"{100 * _mean(r['saturated'] for r in cell):9.2f}% "
                     f"{_mean(r['acquire_time'] for r in cell):8.2f} "
                     f"{_mean(r['compute_ms'] for r in cell):10.2f}")
    # speed dependence for the main cell
    main = [r for r in rows if r["strategy"] == strategies[0] and r["servo_tau"] == taus[min(1, len(taus) - 1)]
            and r["rate"] == rates[min(1, len(rates) - 1)] and r["latency"] == latencies[0] and r["fps"] == fps[0]]
    if main:
        lines.append("")
        lines.append(f"  success by face speed ({strategies[0]}, tau {1000 * taus[min(1, len(taus) - 1)]:.0f} ms, "
                     f"{rates[min(1, len(rates) - 1)]} Hz):")
        for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 9.9)):
            cell = [r for r in main if lo <= r["max_speed"] < hi]
            if cell:
                lines.append(f"    {lo:.1f}-{hi:.1f} m/s: {100 * _mean(r['success'] for r in cell):5.1f} % "
                             f"of {len(cell)} (settled rms {_mean(r['settled_error_deg'] for r in cell):.2f} deg, "
                             f"in view {100 * _mean(r['in_view'] for r in cell):.1f} %)")
    lines.append(f"  total wall time {time.perf_counter() - t0:.0f} s; results written to {out}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.splitext(out)[0] + "_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return rows
