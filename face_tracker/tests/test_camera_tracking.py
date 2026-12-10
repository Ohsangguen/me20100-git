"""Integration tests of the camera-only tracking loop (Part III-b): the
controller sees nothing but delayed pixel detections, must find a face it
has never seen, follow it, survive losing it and never violate the limits.
Expected behaviour comes from the physics of the models (latency, speed
limits, geometry), not from the code under test."""

import math

import numpy as np
import pytest

from kinematics import Robot
from simulate import run
from tracker import Tracker, TrackerConfig
from trajectories import lateral, line, static

R = Robot()
CAM = dict(perception="camera", camera_fps=18.0, latency=0.3)


class TestKnowledge:
    def test_controller_never_receives_the_true_position(self):
        # the face estimate is None until the first detection has travelled
        # through the latency, and the first command is "hold / look around"
        tr = static([1.0, 0.0, 0.5], 1.0)
        res = run(tr, TrackerConfig(**CAM))
        k = int(0.29 / res.config.dt)
        assert np.all(res.lost[: k + 1]) and np.all(np.isnan(res.face_est[: k + 1]))
        assert not res.lost[int(0.31 / res.config.dt) + 1]

    def test_estimate_is_reconstructed_from_pixels_with_the_capture_pose(self):
        # static face, no noise: once seen, the reconstruction equals the true position
        tr = static([1.0, 0.1, 0.5], 2.0)
        res = run(tr, TrackerConfig(**CAM))
        late = res.times > 1.0
        assert np.nanmax(np.linalg.norm(res.face_est[late] - res.face[late], axis=1)) < 1e-6

    def test_latency_without_compensation_leaves_a_lag_error(self):
        # a face moving at 0.5 m/s seen 0.3 s late: the raw estimate is
        # v * L = 0.15 m behind (plus up to one frame period, 0.5 / 18 m);
        # extrapolating over the detection age removes most of it
        tr = line([1.0, -0.6, 0.5], [1.0, 0.6, 0.5], 0.5, pause=1.5)
        raw = run(tr, TrackerConfig(strategy="jacobian", compensate_latency=False, **CAM))
        comp = run(tr, TrackerConfig(strategy="jacobian", compensate_latency=True, **CAM))
        moving = (raw.times > 2.5) & (raw.times < 3.5)
        lag = np.linalg.norm(raw.face_est[moving] - raw.face[moving], axis=1)
        assert lag.min() >= 0.15 - 1e-6 and lag.max() <= 0.15 + 0.5 / 18 + 1e-6
        assert np.linalg.norm(comp.face_est[moving] - comp.face[moving], axis=1).max() < 0.03
        assert np.mean(comp.error_deg[moving]) < 0.5 * np.mean(raw.error_deg[moving])


class TestSearchAndLoss:
    def test_face_outside_the_view_is_found_by_scanning(self):
        # 60 deg to the left of the home view: only a sweep can find it
        tr = static([0.5, 0.9, 0.5], 12.0)
        res = run(tr, TrackerConfig(strategy="predictive", **CAM))
        m = res.metrics()
        assert np.any(res.acquiring)                       # the sweep ran
        assert 0.0 < m["acquire_time"] < 7.0 and m["lock_time"] < 7.5
        assert res.error_deg[-1] < 1.0 and res.success()

    def test_without_scanning_the_face_is_never_found(self):
        tr = static([0.5, 0.9, 0.5], 5.0)
        res = run(tr, TrackerConfig(strategy="predictive", scan=False, **CAM))
        assert not res.in_view.any() and not res.acquiring.any()

    def test_lost_face_is_confirmed_then_searched(self):
        # the face vanishes at t = 2 s while the estimate still lies inside
        # the image: after the latency plus two frame periods without a
        # detection the estimate is suspect, and lost_confirm later the face
        # is declared lost; scan_after later the sweep starts
        cfg = TrackerConfig(strategy="jacobian", coast=0.6, lost_after=2.0, lost_confirm=0.4, scan_after=0.5, **CAM)
        trk = Tracker(R, cfg)
        from perception import CameraModel
        cam = CameraModel(R, cfg.camera_fps, cfg.latency, seed=1)
        q_hist, lost, scanning = [], [], []
        for k in range(int(6.0 * 30)):
            t = k / 30
            face = np.array([1.0, 0.0, 0.5]) if t < 2.0 else np.array([-1.0, 0.0, -1.0])   # gone
            cam.capture(t, trk.state.q_act, face)
            out = trk.step_camera(cam.deliver(t), t)
            q_hist.append(out["q_act"]); lost.append(out["lost"]); scanning.append(out["acquiring"])
        q_hist = np.array(q_hist)
        t = np.arange(len(q_hist)) / 30
        t_lost_expected = 2.0 + cfg.latency + 2.0 / cfg.camera_fps + cfg.lost_confirm      # ~2.81 s
        assert not any(lost[int(1.0 * 30): int(2.3 * 30)])              # seen until the latency runs out
        first_lost = t[int(2.3 * 30) + np.argmax(lost[int(2.3 * 30):])]
        assert t_lost_expected - 0.1 <= first_lost <= t_lost_expected + 0.1
        first_scan = t[np.argmax(scanning)]
        assert first_lost + cfg.scan_after - 0.05 <= first_scan <= first_lost + cfg.scan_after + 0.1
        assert np.abs(np.diff(q_hist[-30:, 0])).sum() > 0.3                # sweeping now (~0.8 rad/s)

    def test_face_walking_out_of_view_is_lost_after_lost_after(self):
        # the estimate itself leaves the image (the face walked out faster than
        # the arm): nothing contradicts it, so the face is declared lost only
        # after lost_after seconds without a detection
        cfg = TrackerConfig(strategy="jacobian", max_velocity=0.2, lost_after=1.5, **CAM)
        tr = line([1.0, 0.0, 0.5], [0.3, 1.4, 0.5], 1.5, pause=1.5)
        res = run(tr, cfg)
        gone = res.times[np.argmax(~res.in_view & (res.times > 1.5))]     # when it left the image
        lost_at = res.times[np.argmax(res.lost & (res.times > gone))]
        assert lost_at - gone >= cfg.lost_after - 0.1

    def test_face_leaves_and_returns(self):
        # person walks out of the field of view for a moment and comes back:
        # tracking resumes without any outside help
        tr = lateral([0.9, 0.0, 0.5], 0.5, 2 * math.pi * 0.5 / 1.0, 10.0)
        res = run(tr, TrackerConfig(strategy="predictive", max_velocity=0.3, **CAM))
        seen = res.in_view
        assert (~seen[res.times > 1.0]).mean() > 0.1            # it does leave (slow arm)
        assert seen[-60:].mean() > 0.5                          # and is back in view at the end


class TestRealism:
    def test_real_arm_settings_track_a_slow_person(self):
        from main import REAL
        tr = line([1.0, -0.5, 0.5], [1.0, 0.5, 0.5], 0.25)
        res = run(tr, TrackerConfig(strategy="predictive", perception="camera", **REAL))
        assert res.success()

    def test_real_arm_settings_cannot_track_a_fast_person(self):
        from main import REAL
        tr = lateral([0.9, 0.0, 0.5], 0.5, 2 * math.pi * 0.5 / 1.2, 8.0)
        res = run(tr, TrackerConfig(strategy="predictive", perception="camera", **REAL))
        assert not res.success() and res.metrics()["saturated"] > 0.2

    def test_acceleration_limit_holds_on_the_command(self):
        cfg = TrackerConfig(strategy="ik", max_accel=2.0, servo_tau=0.0, **CAM)
        res = run(static([0.6, 0.6, 0.5], 4.0), cfg)
        step = np.diff(res.q_cmd, axis=0)
        assert np.all(np.abs(np.diff(step, axis=0)) <= 2.0 * cfg.dt ** 2 + 1e-9)

    def test_wrong_latency_belief_degrades_tracking(self):
        tr = lateral([0.9, 0.0, 0.5], 0.4, 2 * math.pi * 0.4 / 0.6, 8.0)
        good = run(tr, TrackerConfig(strategy="predictive", **CAM)).metrics()["settled_error_deg"]
        bad = run(tr, TrackerConfig(strategy="predictive", latency_error=0.4, **CAM)).metrics()["settled_error_deg"]
        assert bad > 1.5 * good

    def test_limits_and_determinism(self):
        tr = lateral([0.8, 0.0, 0.4], 0.6, 1.5, 6.0)
        from main import REAL
        cfg = TrackerConfig(strategy="jacobian", perception="camera", **REAL)
        a, b = run(tr, cfg), run(tr, cfg)
        assert a.q_act == pytest.approx(b.q_act)
        dq = np.abs(np.diff(a.q_act, axis=0)) / cfg.dt
        assert np.all(dq <= cfg.max_velocity + 1e-9)
        assert np.all(a.q_act >= R.lower - 1e-9) and np.all(a.q_act <= R.upper + 1e-9)
