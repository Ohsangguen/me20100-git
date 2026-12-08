"""System tests: the whole program through its command line and the
benchmark machinery, on the requirements of the project (face kept in view,
error <= 3 deg, limits never violated, deterministic results)."""

import csv
import os
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from benchmark import run_benchmark          # noqa: E402
from kinematics import Robot                 # noqa: E402
from main import main                        # noqa: E402
from simulate import run                     # noqa: E402
from tracker import TrackerConfig            # noqa: E402
from trajectories import line, random_trajectory  # noqa: E402


def test_requirement_walking_person_is_tracked(capsys):
    # a person 1 m away walking sideways at 0.5 m/s: after the approach the
    # face stays in view and the error stays below the 3 deg target
    main(["track", "--trajectory", "line", "--speed", "0.5", "--strategy", "predictive"])
    out = capsys.readouterr().out
    assert "result: SUCCESS" in out


def test_requirement_limits_are_never_violated_over_random_trajectories():
    robot = Robot()
    rng = np.random.default_rng(11)
    for _ in range(6):
        tr = random_trajectory(rng)
        res = run(tr, TrackerConfig(strategy="predictive"))
        assert np.all(res.q_act >= robot.lower - 1e-9) and np.all(res.q_act <= robot.upper + 1e-9)
        dq = np.abs(np.diff(res.q_act, axis=0)) / res.config.dt
        assert np.all(dq <= robot.max_velocity + 1e-9)
        assert res.metrics()["compute_ms"] < 25.0      # ~1.5 ms alone; generous for a loaded machine


def test_requirement_one_period_fits_the_computation_budget():
    # performance requirement: one control period is computed in less than dt / 5 (6.67 ms at 30 Hz).
    # Measured as CPU time of this process for the whole loop (world included, so an upper bound),
    # best of three runs: wall time would depend on what else the machine is doing
    tr = line([1.0, -0.6, 0.5], [1.0, 0.6, 0.5], 0.5)
    for perception in ("oracle", "camera"):
        cfg = TrackerConfig(strategy="predictive", dt=1 / 30, perception=perception)
        best = np.inf
        for _ in range(3):
            t0 = time.process_time()
            periods = len(run(tr, cfg).times)
            best = min(best, 1000 * (time.process_time() - t0) / periods)
        assert best < 1000 * cfg.dt / 5


def test_cli_reports_a_missing_or_broken_trajectory_file(tmp_path):
    with pytest.raises(SystemExit, match="cannot use the trajectory file"):
        main(["track", "--csv", str(tmp_path / "nowhere.csv")])
    bad = tmp_path / "bad.csv"
    bad.write_text("t,x,y\n0,1,0\n1,1,0\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="missing column"):
        main(["track", "--csv", str(bad)])


def test_cli_real_preset_keeps_the_options_given_by_the_user(capsys):
    main(["track", "--csv", os.path.join(HERE, "data", "face_example.csv"), "--real", "--latency", "0.1", "--fps=30"])
    out = capsys.readouterr().out
    assert "camera 30 fps, latency 100 ms" in out and "servo lag 200 ms, v_max 45 deg/s" in out
    main(["track", "--csv", os.path.join(HERE, "data", "face_example.csv"), "--real"])
    assert "camera 18 fps, latency 300 ms" in capsys.readouterr().out


@pytest.mark.parametrize("option,value", [("--rate", "0"), ("--speed", "0"), ("--accel", "-5"),
                                          ("--detect-prob", "2"), ("--max-velocity", "0"), ("--fps", "0")])
def test_cli_rejects_invalid_option_values(option, value):
    with pytest.raises(SystemExit, match="invalid option"):
        main(["track", "--trajectory", "line", option, value])


def test_results_are_deterministic():
    tr = line([1.0, -0.6, 0.5], [1.0, 0.6, 0.5], 0.8)
    cfg = TrackerConfig(strategy="predictive", noise_std=0.02, dropout=0.1, seed=3)
    a, b = run(tr, cfg), run(tr, cfg)
    assert a.q_act == pytest.approx(b.q_act) and a.error_deg == pytest.approx(b.error_deg)


def test_cli_fk_and_point(capsys):
    main(["fk", "--q", "0", "0", "0", "0", "0"])
    assert "camera position" in capsys.readouterr().out
    main(["point", "--face", "1.0", "0.2", "0.5"])
    assert "converged: True" in capsys.readouterr().out


def test_benchmark_writes_csv_and_summary(tmp_path):
    out = str(tmp_path / "b.csv")
    rows = run_benchmark(n=3, seed=1, strategies=("predictive",), taus=(0.05,), rates=(30,), workers=2, out=out)
    assert len(rows) == 3 and os.path.exists(out) and os.path.exists(str(tmp_path / "b_summary.txt"))
    with open(out, encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert {r["kind"] for r in got} <= {"line", "lateral", "stop_go", "circle", "waypoints"}
    assert all(r["success"] in ("0", "1") for r in got)
