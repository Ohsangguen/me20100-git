"""Regenerate the example figures and figures/README_figures.txt (run: python make_figures.py).

Every figure is one `python main.py track ...` command; the command and its
printed output are written next to the figures.  The PINN figures come from
pinn_experiments.py.
"""

import contextlib
import io
import os

from main import main

RUNS = {
    "success_lateral_predictive": "--trajectory lateral --speed 0.8 --strategy predictive --animate figures/success_lateral_predictive.gif",
    "success_line_fast_ik": "--trajectory line --speed 1.5 --strategy ik",
    "success_circle_fast_predictive": "--trajectory circle --speed 1.5 --strategy predictive",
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


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    os.makedirs("figures", exist_ok=True)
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
