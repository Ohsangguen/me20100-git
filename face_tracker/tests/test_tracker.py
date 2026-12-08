"""Integration tests: tracker + servo model + simulation loop (Part III).

Expected values come from the physics of the models (first-order lag,
speed limits, constant-velocity lag of a proportional controller) and from
invariants, not from the code under test.
"""

import math

import numpy as np
import pytest

from kinematics import Robot
from simulate import run
from tracker import Tracker, TrackerConfig
from trajectories import lateral, line, static

R = Robot()


class TestServoModel:
    def test_first_order_lag_time_constant(self):
        # with no speed limit the servo follows (1 - exp(-dt/tau)) per period
        cfg = TrackerConfig(dt=0.01, servo_tau=0.1, max_velocity=1e6)
        tr = Tracker(R, cfg, q0=np.zeros(R.n))
        cmd = np.full(R.n, 0.2)
        q = tr.servo(cmd)
        assert q == pytest.approx(0.2 * (1 - math.exp(-0.1)))
        tr.state.q_act = q
        q2 = tr.servo(cmd)
        assert q2 == pytest.approx(0.2 * (1 - math.exp(-0.2)))

    def test_ideal_servo_follows_the_command(self):
        tr = Tracker(R, TrackerConfig(servo_tau=0.0, max_velocity=1e6), q0=np.zeros(R.n))
        assert tr.servo(np.full(R.n, 0.3)) == pytest.approx(0.3)

    def test_speed_limit_is_never_exceeded(self):
        cfg = TrackerConfig(dt=0.02, servo_tau=0.0, max_velocity=2.0)
        tr = Tracker(R, cfg, q0=np.zeros(R.n))
        q = tr.servo(np.full(R.n, 1.0))
        assert q == pytest.approx(2.0 * 0.02)          # at most vmax * dt per period


class TestCommand:
    def test_command_respects_speed_and_range_limits(self):
        cfg = TrackerConfig(strategy="ik", dt=1 / 30, max_velocity=1.0)
        tr = Tracker(R, cfg, q0=R.mid())
        q_prev = tr.state.q_cmd.copy()
        for _ in range(20):
            out = tr.step([1.0, 0.9, 0.2])
            assert np.all(np.abs(out["q_cmd"] - q_prev) <= 1.0 / 30 + 1e-12)
            assert R.inside_limits(out["q_cmd"]) and R.inside_limits(out["q_act"])
            q_prev = out["q_cmd"]

    def test_measurement_dropout_coasts_on_the_velocity(self):
        cfg = TrackerConfig(dropout=1.0)                  # never a detection
        tr = Tracker(R, cfg)
        out = tr.step([1.0, 0.0, 0.5])
        assert out["measured"] is False and out["face_est"] is None
        assert out["q_cmd"] == pytest.approx(tr.state.q_cmd)  # nothing to track: hold

    def test_velocity_estimate(self):
        cfg = TrackerConfig(dt=0.1, velocity_filter=1.0)
        tr = Tracker(R, cfg)
        tr.step([1.0, 0.0, 0.5])
        tr.step([1.0, 0.05, 0.5])
        assert tr.state.face_vel == pytest.approx([0, 0.5, 0])

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            TrackerConfig(strategy="magic")
        with pytest.raises(ValueError):
            TrackerConfig(dt=0.0)


class TestTracking:
    @pytest.mark.parametrize("strategy", ["ik", "jacobian", "predictive"])
    def test_static_face_is_acquired_from_any_start(self, strategy):
        tr = static([1.0, -0.3, 0.6], duration=3.0)
        for q0 in (np.zeros(R.n), R.mid(), R.lower + 0.2):
            res = run(tr, TrackerConfig(strategy=strategy, servo_tau=0.05), q0=q0)
            assert res.error_deg[-1] < 0.5
            assert res.in_view[-1]

    def test_constant_velocity_lag_of_the_proportional_law(self):
        # resolved-rate control that removes a fraction kappa = K dt of the error per period,
        # behind a target moving at angular rate w (ideal servos, no limits): the error
        # recorded after each correction settles at e = e (1 - kappa) + w dt (1 - kappa),
        # i.e. e = w (1 - kappa) / K.  Checked where the face crosses the centre line,
        # with w = v / (distance camera - face); kappa = 1 leaves no steady error
        tr = line([1.0, -0.5, 0.5], [1.0, 0.5, 0.5], speed=0.4, pause=0.5)
        for gain in (8.0, 15.0, 30.0):
            cfg = TrackerConfig(strategy="jacobian", gain=gain, servo_tau=0.0, max_velocity=1e6, k_level=0.0)
            res = run(tr, cfg)
            k = int(np.argmin(np.abs(res.face[:, 1])))
            omega = 0.4 / np.linalg.norm(res.face[k] - R.camera_pose(res.q_act[k])[0])
            expected = math.degrees(omega * (1.0 - gain * cfg.dt) / gain)
            assert res.error_deg[k] == pytest.approx(expected, rel=0.03, abs=0.01)

    def test_prediction_removes_most_of_the_lag(self):
        tr = lateral([0.9, 0.0, 0.5], 0.4, 2.0, 6.0)
        plain = run(tr, TrackerConfig(strategy="jacobian", servo_tau=0.05)).metrics()
        pred = run(tr, TrackerConfig(strategy="predictive", servo_tau=0.05)).metrics()
        assert pred["settled_error_deg"] < 0.6 * plain["settled_error_deg"]

    def test_ideal_servo_without_lag_makes_jacobian_and_predictive_equal(self):
        tr = line([1.0, -0.5, 0.5], [1.0, 0.5, 0.5], speed=0.5)
        # kappa = 1 removes the whole error every period, so the control law
        # has no lag of its own and the prediction horizon is zero
        a = run(tr, TrackerConfig(strategy="jacobian", servo_tau=0.0, kappa=1.0, lead=0.0))
        b = run(tr, TrackerConfig(strategy="predictive", servo_tau=0.0, kappa=1.0, lead=0.0))
        assert TrackerConfig(servo_tau=0.0, kappa=1.0, lead=0.0).prediction_horizon == 0.0
        assert a.q_cmd == pytest.approx(b.q_cmd)

    def test_prediction_horizon_formula(self):
        # kappa = 0.5 at 30 Hz: control-law lag dt (1 - 0.5) / 0.5 = one period
        cfg = TrackerConfig(servo_tau=0.05, kappa=0.5, dt=1 / 30, lead=0.0)
        assert cfg.prediction_horizon == pytest.approx(0.05 + 1 / 30)
        assert cfg.gain == pytest.approx(0.5 * 30)
        with pytest.raises(ValueError):
            TrackerConfig(gain=100.0, dt=1 / 30)          # gain * dt = 3.3 > 2: unstable

    def test_metrics_use_the_servo_position_not_the_command(self):
        # a slow servo lags far behind the command: the logged error must be
        # the error of the actual pose
        tr = line([1.0, -0.5, 0.5], [1.0, 0.5, 0.5], 0.8)
        res = run(tr, TrackerConfig(strategy="ik", servo_tau=0.5))
        k = len(res.times) // 2
        assert res.error_deg[k] == pytest.approx(math.degrees(R.pointing_error(res.q_act[k], res.face[k])))
        assert res.error_deg[k] != pytest.approx(math.degrees(R.pointing_error(res.q_cmd[k], res.face[k])), abs=0.1)

    def test_invariants_over_a_long_run(self):
        tr = lateral([0.8, 0.0, 0.4], 0.6, 1.5, 10.0)
        res = run(tr, TrackerConfig(strategy="ik", servo_tau=0.05))
        dq = np.abs(np.diff(res.q_act, axis=0)) / res.config.dt
        assert np.all(dq <= R.max_velocity + 1e-9)
        assert np.all(res.q_act >= R.lower - 1e-9) and np.all(res.q_act <= R.upper + 1e-9)
        assert res.metrics()["compute_ms"] < 25.0      # ~1.5 ms alone; generous for a loaded machine


class TestControllerServoModel:
    """The controller may believe a servo lag different from the true one (tau_model)."""

    def test_horizon_uses_the_believed_lag(self):
        from tracker import TrackerConfig
        base = TrackerConfig(strategy="predictive", dt=1 / 30, servo_tau=0.2)
        wrong = TrackerConfig(strategy="predictive", dt=1 / 30, servo_tau=0.2, tau_model=0.08)
        assert base.prediction_horizon == pytest.approx(0.2 + 1 / 30)            # tau + dt (1 - 0.5) / 0.5
        assert wrong.prediction_horizon == pytest.approx(0.08 + 1 / 30)
        assert base.prediction_horizon - wrong.prediction_horizon == pytest.approx(0.12)

    def test_identified_lag_tracks_better_than_the_assumed_one(self):
        # true servo: tau = 0.20 s (identified on the real arm). A face swaying at 0.8 m/s is tracked with a
        # smaller error when the controller aims 0.20 s ahead than when it believes the 0.08 s assumed at first
        import math
        import trajectories as traj
        from simulate import run
        from tracker import TrackerConfig
        tr = traj.lateral([0.9, 0.0, 0.5], 0.5, 2 * math.pi * 0.5 / 0.8, 8.0)
        err = {tm: run(tr, TrackerConfig(strategy="predictive", dt=1 / 30, servo_tau=0.2, tau_model=tm)).metrics()["settled_error_deg"]
               for tm in (0.08, 0.2)}
        assert err[0.2] < 0.6 * err[0.08]
        assert err[0.2] < 3.0
