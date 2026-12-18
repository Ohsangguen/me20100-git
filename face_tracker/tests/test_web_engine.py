"""The browser simulator (web/engine.js) is a port of the Python engine; these
tests run it with node on deterministic cases and compare with simulate.run().
Skipped when node is not installed."""

import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from kinematics import Robot
from simulate import run
from tracker import TrackerConfig
import trajectories as traj

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(ROOT, "web")
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


@pytest.fixture(scope="module")
def cli():
    """node (22.x on Windows) crashes on scripts under a non-ASCII path, so the
    engine is copied to a temporary ASCII directory before it is run."""
    d = tempfile.mkdtemp(prefix="ft_web_")
    for name in ("engine.js", "engine_cli.js"):
        shutil.copy(os.path.join(WEB, name), d)
    yield os.path.join(d, "engine_cli.js")
    shutil.rmtree(d, ignore_errors=True)


def run_js(cli, case):
    out = subprocess.run([NODE, cli], input=json.dumps(case), capture_output=True, text=True, check=True,
                         cwd=os.path.dirname(cli))
    return json.loads(out.stdout)


def python_trajectory(kind, speed, duration, seed):
    if kind == "static":
        return traj.static([1.0, 0.0, 0.5], duration)
    if kind == "line":
        return traj.line([1.0, -0.8, 0.5], [1.0, 0.8, 0.5], speed)
    if kind == "lateral":
        return traj.lateral([0.9, 0.0, 0.5], 0.5, 2 * math.pi * 0.5 / speed, duration)
    if kind == "stop_go":
        return traj.stop_go([0.9, -0.6, 0.5], [0.0, 0.4, 0.0], speed)
    if kind == "circle":
        return traj.pad(traj.circle([0.0, 0.0], 0.9, speed, 0.5, duration=min(duration, 1.0 * 0.9 / speed * 2),
                                    start_angle=-1.0), 1.0, 1.0)
    if kind == "approach":
        return traj.approach([0.95, 0.0, 0.5], 0.45, 2 * math.pi * 0.45 / speed, duration, drift=0.15)
    if kind == "bob":
        return traj.bob([0.9, 0.0, 0.5], 0.35, 2 * math.pi * 0.35 / speed, duration)
    if kind == "wander":
        return traj.wander([0.9, 0.0, 0.5], [0.3, 0.6, 0.3], speed, duration)
    if kind == "diagonal":
        return traj.line([1.4, -0.7, 0.2], [0.5, 0.7, 0.85], speed, kind="diagonal")
    raise ValueError(kind)


def test_js_jacobian_selftest(cli):
    out = json.loads(subprocess.run([NODE, cli, "selftest"], capture_output=True, text=True, check=True,
                                    cwd=os.path.dirname(cli)).stdout)
    assert out["max_jacobian_difference"] < 1e-6


@pytest.mark.parametrize("kind,speed,strategy,tau,rate", [
    ("lateral", 0.8, "predictive", 0.05, 30),
    ("line", 1.2, "ik", 0.1, 15),
    ("stop_go", 1.0, "jacobian", 0.0, 60),
    ("circle", 0.6, "predictive", 0.05, 30),
    ("wander", 1.0, "predictive", 0.05, 30),
    ("diagonal", 0.9, "ik", 0.05, 30),
])
def test_js_engine_matches_python(cli, kind, speed, strategy, tau, rate):
    duration = 6.0
    cfg = TrackerConfig(strategy=strategy, dt=1.0 / rate, servo_tau=tau)
    res = run(python_trajectory(kind, speed, duration, 0), cfg)
    js = run_js(cli, dict(trajectory=dict(kind=kind, speed=speed, duration=duration, seed=0),
                     config=dict(strategy=strategy, dt=1.0 / rate, servoTau=tau)))
    assert len(js["times"]) == len(res.times)
    assert np.allclose(js["times"], res.times, atol=1e-9)
    assert np.allclose(np.array(js["q_act"]), res.q_act, atol=1e-7)
    assert np.allclose(js["error_deg"], res.error_deg, atol=1e-5)
    assert list(js["in_view"]) == [bool(v) for v in res.in_view]
    m = res.metrics()
    assert abs(js["metrics"]["settledErrorDeg"] - m["settled_error_deg"]) < 1e-5
    assert js["success"] == (m["eval_window"] >= 2.0 and m["settled_out_of_view"] <= 0.01 and m["settled_error_deg"] <= 3.0)


@pytest.mark.parametrize("kind,speed,strategy,latency", [
    ("lateral", 0.8, "predictive", 0.3),
    ("stop_go", 1.0, "jacobian", 0.1),
    ("static", 0.0, "predictive", 0.3),
    ("approach", 0.6, "predictive", 0.1),
    ("bob", 0.5, "jacobian", 0.1),
])
def test_js_camera_mode_matches_python(cli, kind, speed, strategy, latency):
    """Camera perception (deterministic: no pixel noise, every face detected),
    including the scan for a face that starts out of view."""
    duration = 8.0
    q0 = [1.2, 0.0, 0.0, 0.0, 0.0] if kind == "static" else None       # looking 70 deg to one side
    cfg = TrackerConfig(strategy=strategy, perception="camera", latency=latency, camera_fps=18.0,
                        max_accel=4.0)
    res = run(python_trajectory(kind, speed, duration, 0), cfg, q0=None if q0 is None else np.array(q0))
    js = run_js(cli, dict(trajectory=dict(kind=kind, speed=speed, duration=duration, seed=0),
                          config=dict(strategy=strategy, perception="camera", latency=latency, cameraFps=18.0,
                                      maxAccel=4.0), q0=q0))
    assert len(js["times"]) == len(res.times)
    assert np.allclose(np.array(js["q_act"]), res.q_act, atol=1e-6)
    assert np.allclose(js["error_deg"], res.error_deg, atol=1e-4)
    assert list(js["lost"]) == [bool(v) for v in res.lost]
    assert list(js["acquiring"]) == [bool(v) for v in res.acquiring]
    m = res.metrics()
    assert js["metrics"]["acquireTime"] == pytest.approx(m["acquire_time"], abs=1e-9) or (
        np.isnan(js["metrics"]["acquireTime"]) and np.isnan(m["acquire_time"]))
    assert js["success"] == res.success()


def test_js_csv_loader_matches_python(cli, tmp_path):
    text = "# grader file\nx, y, z, t\n1.0, 0.0, 0.5, 10.0\n1.0, 0.5, 0.5, 10.7\n1.2, 0.5, 0.6, 12.0\n"
    p = tmp_path / "g.csv"
    p.write_text(text, encoding="utf-8")
    from trajectories import from_csv
    res = run(from_csv(str(p)), TrackerConfig(strategy="predictive", perception="camera"))
    js = run_js(cli, dict(trajectory=dict(csv=text), config=dict(strategy="predictive", perception="camera")))
    assert js["duration"] == pytest.approx(2.0)
    assert np.allclose(np.array(js["q_act"]), res.q_act, atol=1e-6)


def test_js_acquisition_from_a_posture_looking_away(cli):
    """Starting posture turned fully away: the global restart must work in JS too."""
    robot = Robot()
    q0 = [robot.lower[0] + 0.05, 0.0, 0.0, 0.0, 0.0]
    cfg = TrackerConfig(strategy="jacobian", dt=1.0 / 30, servo_tau=0.05)
    res = run(traj.static([1.0, 0.0, 0.5], 3.0), cfg, q0=np.array(q0))
    js = run_js(cli, dict(trajectory=dict(kind="static", speed=0.0, duration=3.0, seed=0),
                     config=dict(strategy="jacobian", dt=1.0 / 30, servoTau=0.05), q0=q0))
    assert np.allclose(js["error_deg"], res.error_deg, atol=1e-5)
    assert js["error_deg"][-1] < 0.5
