"""Computation time and profiling of the tracker (run: python profile_run.py).

    1. wall time of one tracking run, mean and worst time of a control period,
       for each strategy and both perception modes, on a trajectory that
       starts in view and on one that starts behind the arm (acquisition)
    2. cProfile of one camera-mode run with the real settings: where the time
       goes, by function and by module
    3. recorded times of the long jobs (benchmarks, PINN training), read from
       the result files

Writes results/profile_summary.txt.
"""

import cProfile
import contextlib
import glob
import io
import json
import os
import pstats
import re
import time

import numpy as np

import trajectories as traj
from simulate import run
from tracker import REAL, STRATEGIES, TrackerConfig

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 1.0 / 30.0


def trajectory(name="face_example.csv"):
    return traj.from_csv(os.path.join(HERE, "data", name))


def timing_table():
    rows = []
    for name in ("face_example.csv", "face_from_behind.csv"):
        tr = trajectory(name)
        for perception in ("oracle", "camera"):
            for strategy in STRATEGIES:
                kw = dict(REAL) if perception == "camera" else {}
                cfg = TrackerConfig(strategy=strategy, dt=DT, perception=perception, **kw)
                best, worst, worst_all = np.inf, np.inf, 0.0
                for _ in range(7):                               # best of 7: other processes only add time
                    t0 = time.perf_counter()
                    res = run(tr, cfg)
                    best = min(best, time.perf_counter() - t0)
                    worst = min(worst, float(res.compute_ms.max()))      # slowest period of the quietest run
                    worst_all = max(worst_all, float(res.compute_ms.max()))  # slowest period of all runs
                periods = len(res.times)
                rows.append((name, perception, strategy, tr.duration, periods, best, 1000 * best / periods, worst, worst_all))
    return rows


def profile():
    cfg = TrackerConfig(strategy="predictive", dt=DT, perception="camera", **REAL)
    pr = cProfile.Profile()
    pr.enable()
    res = run(trajectory(), cfg)
    pr.disable()
    stats = pstats.Stats(pr)
    total = stats.total_tt
    funcs, modules = [], {}
    for (filename, _, name), (_, ncalls, tottime, cumtime, _) in stats.stats.items():
        module = os.path.basename(filename) if filename.startswith(HERE) else ("numpy" if "numpy" in filename else "other (Python built-ins, standard library)")
        modules[module] = modules.get(module, 0.0) + tottime
        if filename.startswith(HERE):
            funcs.append((cumtime, tottime, ncalls, f"{os.path.basename(filename)}:{name}"))
    return total, len(res.times), sorted(funcs, reverse=True)[:10], sorted(modules.items(), key=lambda kv: -kv[1])


def rate_table(rates=(30, 60, 100)):
    """Mean period at other control rates (predictive, face_example.csv, best of 5): the budget dt/5 shrinks with the rate."""
    rows = []
    tr = trajectory()
    for rate in rates:
        for perception in ("oracle", "camera"):
            kw = dict(REAL) if perception == "camera" else {}
            cfg = TrackerConfig(strategy="predictive", dt=1.0 / rate, perception=perception, **kw)
            best = np.inf
            for _ in range(5):
                t0 = time.perf_counter()
                res = run(tr, cfg)
                best = min(best, time.perf_counter() - t0)
            rows.append((rate, perception, len(res.times), 1000 * best / len(res.times), 1000 / rate / 5))
    return rows


def recorded_times():
    lines = []
    for f in sorted(glob.glob(os.path.join(HERE, "results", "benchmark_*_summary.txt"))):
        text = open(f, encoding="utf-8").read()
        m = re.search(r"total wall time (\d+) s", text)
        n = re.search(r"\[\s*(\d+)/\s*\1\]", text)
        if m:
            lines.append(f"   {os.path.basename(f)[:-12]:42s} {int(m.group(1)):5d} s" + (f"   ({n.group(1)} runs)" if n else ""))
    p = os.path.join(HERE, "results", "pinn_servo.json")
    if os.path.exists(p):
        d = json.load(open(p))
        for name, r in d["real"].items():
            lines.append(f"   PINN training, session {name[-6:]} ({r['samples']} samples) {r['seconds']:10.0f} s")
    for label, name in (("PINN experiments, all 12 trainings", "pinn_servo_summary.txt"), ("tau_study", "tau_study_summary.txt"),
                        ("factor_isolation", "factor_isolation.txt"),
                        ("model_error_study", "model_error_study.txt")):
        p = os.path.join(HERE, "results", name)
        m = re.search(r"total wall time (\d+) s", open(p, encoding="utf-8").read()) if os.path.exists(p) else None
        if m:
            lines.append(f"   {label:42s} {int(m.group(1)):5d} s")
    p = os.path.join(HERE, "results", "test_report.txt")
    if os.path.exists(p):
        m = re.search(r"(\d+) passed(?:, \d+ \w+)* in ([\d.]+)s", open(p, encoding="utf-8", errors="replace").read())
        if m:
            lines.append(f"   test suite ({m.group(1)} tests) {float(m.group(2)):37.0f} s")
    total = sum(int(re.search(r"(\d+) s", line[30:]).group(1)) for line in lines if not line.startswith("   PINN training, session"))
    lines.append(f"   sum of the jobs above (single PINN trainings are part of the experiments) {total:8d} s = {total / 60:.0f} min")
    return lines


def main():
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    say("1. One tracking run (30 Hz; camera mode = real settings), best of 7.  face_from_behind.csv starts behind")
    say("   the arm: global IK acquisition (oracle) or scan (camera).  Budget: mean period dt/5 = 6.67 ms, worst period dt = 33.3 ms")
    say("   worst period: the slowest period of a run; 'quietest run' = smallest such value of the 7 runs (interruptions by")
    say("   other processes removed), 'all runs' = largest of all 7 x periods (interruptions included)")
    say("   trajectory            perception  strategy     simulated [s]  periods  wall time [s]  mean period [ms]  worst period [ms]: quietest run, all runs")
    for name, perception, strategy, dur, periods, wall, ms, worst, worst_all in timing_table():
        say(f"   {name:21s} {perception:10s}  {strategy:11s} {dur:12.1f} {periods:8d} {wall:13.2f} {ms:16.2f} {worst:22.2f} {worst_all:12.2f}  "
            f"{'ok' if ms < 1000 * DT / 5 and worst_all < 1000 * DT else 'OVER'}")
    say()
    say("   other control rates (predictive, face_example.csv, best of 5); the budget is dt/5 of that rate")
    say("   rate [Hz]  perception  periods  mean period [ms]  budget [ms]")
    for rate, perception, periods, ms, budget in rate_table():
        say(f"   {rate:9d}  {perception:10s} {periods:8d} {ms:17.2f} {budget:12.2f}  {'ok' if ms < budget else 'OVER'}")
    total, periods, funcs, modules = profile()
    say()
    say(f"2. cProfile of one run (camera, real settings, predictive): {total:.2f} s under the profiler, {periods} periods")
    say("   (the profiler itself roughly doubles the time; the shares are what matter)")
    say("   by module, own time:")
    for name, t in modules:
        say(f"      {name:45s} {t:6.2f} s  {100 * t / total:5.1f} %")
    say("   top functions of this project, cumulative time (includes the functions they call):")
    say("      cumulative [s]   share   own [s]    calls   calls/period   function")
    for cum, tot, ncalls, name in funcs:
        say(f"      {cum:12.2f}  {100 * cum / total:5.1f} %  {tot:7.2f} {ncalls:8d} {ncalls / periods:12.1f}   {name}")
    say()
    say("3. Recorded times of the long jobs, read from the result files (each measured where that file was produced)")
    for line in recorded_times():
        say(line)
    open(os.path.join(HERE, "results", "profile_summary.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
