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
from tracker import REAL, TrackerConfig      # noqa: E402
from trajectories import extend, from_csv, line, random_trajectory, static  # noqa: E402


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
    # experiment settings: the acceleration limit is on, and the commands keep all three limits
    rng = np.random.default_rng(12)
    for k in range(4):
        cfg = TrackerConfig(strategy=("predictive", "jacobian")[k % 2], perception="camera", **REAL)
        res = run(random_trajectory(rng), cfg)
        step = np.diff(np.vstack([res.q_cmd[:1], res.q_cmd]), axis=0)
        assert np.all(res.q_cmd >= robot.lower - 1e-9) and np.all(res.q_cmd <= robot.upper + 1e-9)
        assert np.all(np.abs(step) <= cfg.max_velocity * cfg.dt * (1 + 1e-9))
        assert np.all(np.abs(np.diff(step, axis=0)) <= cfg.max_accel * cfg.dt ** 2 * (1 + 1e-9))


def test_requirement_one_period_fits_the_computation_budget():
    # performance requirement: one control period is computed in less than dt / 5 (6.67 ms at 30 Hz).
    # Measured as CPU time of this process for the whole loop (world included, so an upper bound),
    # best of three runs: wall time would depend on what else the machine is doing
    # the second trajectory starts behind the arm, so it includes the acquisition
    for tr in (line([1.0, -0.6, 0.5], [1.0, 0.6, 0.5], 0.5), from_csv(os.path.join(HERE, "data", "face_from_behind.csv"))):
        for perception in ("oracle", "camera"):
            cfg = TrackerConfig(strategy="predictive", dt=1 / 30, perception=perception)
            best = np.inf
            for _ in range(3):
                t0 = time.process_time()
                periods = len(run(tr, cfg).times)
                best = min(best, 1000 * (time.process_time() - t0) / periods)
            assert best < 1000 * cfg.dt / 5


def test_benchmark_seeds_share_no_trajectory():
    """Two benchmark seeds draw disjoint trajectory sets (seed + k made them overlap)."""
    from benchmark import case_rng, case_seed
    a = {round(float(case_rng(2026, k).random()), 12) for k in range(100)}
    b = {round(float(case_rng(2027, k).random()), 12) for k in range(100)}
    assert len(a) == 100 and not a & b
    assert case_rng(2026, 3).random() == case_rng(2026, 3).random()
    assert len({case_seed(s, k) for s in (2026, 2027) for k in range(100)}) == 200


def test_moving_part_verdict_ignores_the_stand_still_phase():
    """A run that only holds a resting face succeeds on the whole window but
    is not judged on a moving part it does not have; the moving-part window
    starts at the end of the stand-still phase."""
    tr = extend(line([1.0, -0.6, 0.5], [1.0, 0.6, 0.5], 1.2), 10.0)
    hold = tr.params["hold_before"]
    assert hold > 0
    res = run(tr, TrackerConfig(strategy="predictive", dt=1 / 30))
    whole, moving = res.metrics(), res.metrics(eval_from=hold)
    assert moving["eval_window"] < whole["eval_window"]
    assert abs(moving["eval_window"] - (tr.duration - hold)) < 0.1
    assert moving["settled_error_deg"] >= whole["settled_error_deg"]
    still = run(static([1.0, 0.0, 0.5], 4.0), TrackerConfig(strategy="predictive", dt=1 / 30))
    assert still.success() and not still.success_moving(4.0)


def test_short_run_reports_no_numbers_instead_of_nan(capsys):
    main(["track", "--trajectory", "static", "--duration", "0.4", "--perception", "camera", "--no-scan"])
    out = capsys.readouterr().out
    assert "nan" not in out and "n/a" in out and "too short to judge" in out


def _result(error_deg, outside):
    """A 10 s run at 30 Hz with a constant pointing error and the face out of
    view in the given number of periods of the evaluation window (270 periods)."""
    from simulate import TrackResult
    n = 301
    t = np.arange(n) / 30.0
    in_view = np.ones(n, bool)
    if outside:
        in_view[-outside:] = False
    off = np.zeros(n, bool)
    return TrackResult(times=t, face=np.zeros((n, 3)), q_cmd=np.zeros((n, 5)), q_act=np.zeros((n, 5)),
                       error_deg=np.full(n, float(error_deg)), yaw_deg=np.zeros(n), pitch_deg=np.zeros(n), in_view=in_view,
                       saturated=off, at_limit=off, measured=~off, compute_ms=np.zeros(n), config=TrackerConfig(dt=1 / 30),
                       trajectory_kind="synthetic", acquiring=off, lost=off, face_est=np.zeros((n, 3)))


def test_success_thresholds_are_three_degrees_and_one_per_cent():
    """The verdict of every table: rms error <= 3 deg and out of view <= 1 %
    of the evaluation window, checked just inside and just outside each limit."""
    assert _result(2.9, 0).success() and not _result(3.1, 0).success()
    window = int(round(_result(1.0, 0).metrics()["eval_window"] * 30)) + 1
    assert _result(1.0, int(0.009 * window)).success() and _result(1.0, int(0.009 * window)).kept_in_view()
    assert not _result(1.0, int(0.02 * window) + 1).success() and not _result(1.0, int(0.02 * window) + 1).kept_in_view()
    assert _result(10.0, 0).kept_in_view() and not _result(10.0, 0).success()


def test_absurd_trajectory_lengths_and_negative_seeds_are_refused():
    for bad in (["track", "--trajectory", "stop_go", "--speed", "1e-9"], ["track", "--trajectory", "line", "--speed", "1e-6"],
                ["track", "--trajectory", "random", "--seed", "-1"], ["benchmark", "--n", "2", "--seed", "-1"]):
        with pytest.raises(SystemExit, match="invalid option"):
            main(bad)


def test_far_face_is_not_detected_and_the_workspace_is_checked(tmp_path, capsys):
    # a face 100 m away is about 2 px wide: the camera does not detect it, and the
    # program notes that the face is outside the workspace the model assumes
    f = tmp_path / "far.csv"
    f.write_text("t,x,y,z\n0,100,0,0.5\n6,100,0,0.5\n", encoding="utf-8")
    main(["track", "--csv", str(f), "--perception", "camera"])
    out = capsys.readouterr().out
    assert "note: the face leaves the workspace" in out and "result: FAIL" in out and "detections in 0 % of periods" in out


def test_identify_refuses_fewer_steps_than_the_warm_up():
    with pytest.raises(SystemExit, match="invalid option"):
        main(["identify", "--session", os.path.join(HERE, "data", "real_sessions", "track_20261103_014406.csv"), "--steps", "300"])


def test_real_log_statistics(tmp_path, monkeypatch):
    import real_log_stats
    stats = real_log_stats.main(out=str(tmp_path / "real_log_stats.txt"))
    assert (tmp_path / "real_log_stats.txt").read_text(encoding="utf-8").startswith("Real-arm session logs")
    assert len(stats) == 3
    for s in stats:
        assert 10 < s["log_rate"] < 20 and 0 < s["detected_rows"] < 1
        assert 0 < s["rms_angle"] < 35 and s["pan"]["cmd_max"] > 0


def test_success_needs_an_evaluation_window_of_two_seconds(capsys, tmp_path):
    # a 2.5 s trajectory leaves 1.5 s to judge the tracking: not a SUCCESS, and the reason is printed
    short_csv = tmp_path / "short.csv"
    short_csv.write_text("t,x,y,z\n0,1.0,0.0,0.5\n2.5,1.0,0.3,0.5\n", encoding="utf-8")
    main(["track", "--csv", str(short_csv), "--strategy", "predictive"])
    out = capsys.readouterr().out
    assert "result: FAIL" in out and "too short to judge" in out
    short = run(line([1.0, -0.2, 0.5], [1.0, 0.2, 0.5], 0.4, pause=0.5), TrackerConfig(strategy="predictive"))
    assert short.metrics()["eval_window"] < 2.0 and not short.success() and not short.kept_in_view()
    long = run(line([1.0, -0.6, 0.5], [1.0, 0.6, 0.5], 0.5), TrackerConfig(strategy="predictive"))
    assert long.metrics()["eval_window"] >= 2.0 and long.success() and long.kept_in_view()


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
    main(["track", "--csv", os.path.join(HERE, "data", "face_example.csv"), "--real", "--perception", "oracle"])
    out = capsys.readouterr().out
    assert "perception oracle" in out and "v_max 45 deg/s" in out


def test_stored_benchmark_rows_are_reproduced_exactly():
    from reproduce_check import check
    for name in ("benchmark_seed2026.csv", "benchmark_real_tau_seed2026.csv"):
        checked, differing = check(os.path.join(HERE, "results", name), rows=2)
        assert checked == 2 and differing == []


def test_exact_mcnemar_p_values():
    from factor_isolation import mcnemar_p
    assert mcnemar_p(0, 0) == 1.0 and mcnemar_p(3, 3) == 1.0
    assert mcnemar_p(0, 6) == pytest.approx(2 / 64)
    assert mcnemar_p(9, 1) == pytest.approx(2 * 11 / 1024)


@pytest.mark.parametrize("option,value", [("--rate", "0"), ("--speed", "0"), ("--accel", "-5"),
                                          ("--detect-prob", "2"), ("--max-velocity", "0"), ("--fps", "0"),
                                          ("--tau", "nan"), ("--latency", "inf"), ("--coast", "-1"),
                                          ("--rate", "1e9"), ("--duration", "nan"), ("--noise", "nan")])
def test_cli_rejects_invalid_option_values(option, value):
    with pytest.raises(SystemExit, match="invalid option"):
        main(["track", "--trajectory", "line", option, value])


def test_cli_rejects_non_finite_points_and_abbreviated_options():
    with pytest.raises(SystemExit, match="invalid option"):
        main(["point", "--face", "nan", "0", "0"])
    with pytest.raises(SystemExit, match="invalid option"):
        main(["fk", "--q", "0", "0", "0", "0", "inf"])
    # an abbreviation would slip past the "--real keeps what the user gave" rule, so none is accepted
    with pytest.raises(SystemExit):
        main(["track", "--trajectory", "line", "--real", "--fp", "30"])


def test_cli_identify_reports_a_missing_or_unusable_session_file(tmp_path):
    with pytest.raises(SystemExit, match="cannot use the session file"):
        main(["identify", "--session", str(tmp_path / "nowhere.csv")])
    with pytest.raises(SystemExit, match="cannot use the session file"):
        main(["identify", "--session", os.path.join(HERE, "data", "face_example.csv")])


def test_cli_benchmark_rejects_bad_sizes_before_touching_the_result_file(tmp_path):
    out = tmp_path / "kept.csv"
    out.write_text("previous result\n", encoding="utf-8")
    for bad in (["--n", "0"], ["--n", "2", "--rates", "0"], ["--n", "2", "--taus", "nan"]):
        with pytest.raises(SystemExit, match="invalid option"):
            main(["benchmark", "--out", str(out)] + bad)
    assert out.read_text(encoding="utf-8") == "previous result\n"


def test_cli_creates_the_folder_of_a_plot(tmp_path):
    target = tmp_path / "new" / "folder" / "run.png"
    main(["track", "--trajectory", "line", "--plot", str(target)])
    assert target.exists()


def test_results_are_deterministic():
    tr = line([1.0, -0.6, 0.5], [1.0, 0.6, 0.5], 0.8)
    cfg = TrackerConfig(strategy="predictive", noise_std=0.02, dropout=0.1, seed=3)
    a, b = run(tr, cfg), run(tr, cfg)
    assert np.array_equal(a.q_act, b.q_act) and np.array_equal(a.error_deg, b.error_deg)   # bit for bit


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
