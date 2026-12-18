"""Unit tests of the camera-only perception (Part III-b): the world-side
camera model and the controller-side face estimator.  Expected values are
hand-computed from the pinhole model, the frame timing and the kinematic
model; never from the code under test."""

import math

import numpy as np
import pytest

from kinematics import Robot
from perception import FACE_WIDTH, CameraModel, Detection, FaceEstimator

R = Robot()
Q0 = R.mid()


def on_axis_point(q, distance, right=0.0, down=0.0):
    p, Rc = R.camera_pose(q)
    return p + distance * Rc[:, 2] + right * Rc[:, 0] + down * Rc[:, 1]


class TestCameraModel:
    def test_frames_are_taken_at_the_camera_rate_not_the_control_rate(self):
        cam = CameraModel(R, fps=10.0, latency=0.0)
        face = on_axis_point(Q0, 1.0)
        taken = [cam.capture(t, Q0, face) is not None for t in np.arange(0.0, 1.0 - 1e-9, 1 / 30)]
        assert sum(taken) == 10                       # 1 s at 10 fps, sampled at 30 Hz
        assert taken[0] and taken[3] and not taken[1] and not taken[2]

    def test_detection_pixel_and_width_follow_the_pinhole_model(self):
        cam = CameraModel(R, fps=30.0, latency=0.0)
        d = cam.capture(0.0, Q0, on_axis_point(Q0, 0.8, right=0.1, down=-0.05))
        assert d.u == pytest.approx(960 + R.fx * 0.1 / 0.8)
        assert d.v == pytest.approx(540 - R.fy * 0.05 / 0.8)
        assert d.width_px == pytest.approx(R.fx * FACE_WIDTH / 0.8)

    def test_latency_delays_the_delivery(self):
        cam = CameraModel(R, fps=30.0, latency=0.3)
        face = on_axis_point(Q0, 1.0)
        assert cam.capture(0.0, Q0, face) is not None
        assert cam.deliver(0.1) == [] and cam.deliver(0.29) == []
        got = cam.deliver(0.3)
        assert len(got) == 1 and got[0].t_capture == 0.0
        assert cam.deliver(0.4) == []                  # delivered once

    def test_no_detection_outside_the_image_or_behind(self):
        cam = CameraModel(R, fps=30.0, latency=0.0)
        p, Rc = R.camera_pose(Q0)
        assert cam.capture(0.0, Q0, p + 1.0 * Rc[:, 2] + 1.0 * Rc[:, 0]) is None     # 45 deg > hfov/2
        assert cam.capture(0.1, Q0, p - 1.0 * Rc[:, 2]) is None                      # behind
        assert cam.capture(0.2, Q0, p + 1.0 * Rc[:, 2]) is not None

    def test_detection_probability_and_pixel_noise_are_seeded(self):
        a = CameraModel(R, fps=30.0, latency=0.0, pixel_noise=5.0, detect_prob=0.5, seed=4)
        b = CameraModel(R, fps=30.0, latency=0.0, pixel_noise=5.0, detect_prob=0.5, seed=4)
        face = on_axis_point(Q0, 1.0)
        da = [a.capture(k / 30, Q0, face) for k in range(300)]
        db = [b.capture(k / 30, Q0, face) for k in range(300)]
        n_a = sum(d is not None for d in da)
        assert 100 < n_a < 200                                  # ~50 % detected
        assert [(d.u, d.v) if d else None for d in da] == [(d.u, d.v) if d else None for d in db]
        us = np.array([d.u for d in da if d])
        assert abs(us.std() - 5.0) < 1.5 and abs(us.mean() - 960) < 1.5

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            CameraModel(R, fps=0.0)
        with pytest.raises(ValueError):
            CameraModel(R, detect_prob=1.5)


class TestDetectionRange:
    def test_a_face_too_small_in_the_image_is_not_detected(self):
        from perception import MIN_FACE_PX
        q = R.mid()
        p, Rc = R.camera_pose(q)
        far = R.fx * FACE_WIDTH / MIN_FACE_PX                       # distance at which the face is MIN_FACE_PX wide
        for dist, seen in ((0.9 * far, True), (1.1 * far, False)):
            cam = CameraModel(R, fps=30.0, latency=0.0)
            assert (cam.capture(0.0, q, p + dist * Rc[:, 2]) is not None) == seen


class TestFaceEstimator:
    def test_reconstruction_inverts_the_camera_model(self):
        # a detection at the known arm pose gives back the true 3-D point
        cam = CameraModel(R, fps=30.0, latency=0.0)
        est = FaceEstimator(R)
        q = np.array([0.3, -0.4, 0.5, 0.2, 0.1])
        face = on_axis_point(q, 0.9, right=0.12, down=0.07)
        d = cam.capture(0.0, q, face)
        est.record_pose(0.0, q)
        assert est.add(d) == pytest.approx(face, abs=1e-9)

    def test_uses_the_pose_at_the_capture_time_not_the_current_one(self):
        # the arm moved between the frame and its delivery: the detection must
        # be interpreted with the pose the arm had when the frame was taken
        cam = CameraModel(R, fps=30.0, latency=0.3)
        est = FaceEstimator(R)
        q_then, q_now = Q0.copy(), Q0 + np.array([0.4, 0, 0, 0, 0])
        face = on_axis_point(q_then, 1.0, right=0.1)
        d = cam.capture(0.0, q_then, face)
        est.record_pose(0.0, q_then)
        est.record_pose(0.3, q_now)
        assert est.add(d) == pytest.approx(face, abs=1e-9)

    def test_velocity_is_the_least_squares_slope(self):
        est = FaceEstimator(R, velocity_window=0.5)
        est.record_pose(0.0, Q0)
        p0 = on_axis_point(Q0, 1.0)
        for k in range(6):
            t = k * 0.1
            p = p0 + np.array([0.0, 0.3 * t, 0.0])
            X, Y, Z = R.to_camera(Q0, p)
            est.add(Detection(t, 960 + R.fx * X / Z, 540 + R.fy * Y / Z, R.fx * FACE_WIDTH / Z))
        assert est.velocity == pytest.approx([0.0, 0.3, 0.0], abs=1e-9)

    def test_estimate_extrapolates_over_the_age(self):
        est = FaceEstimator(R, velocity_window=0.5, coast=1.2)
        est.record_pose(0.0, Q0)
        p0 = on_axis_point(Q0, 1.0)
        for k in range(6):
            t = k * 0.1
            p = p0 + np.array([0.0, 0.3 * t, 0.0])
            X, Y, Z = R.to_camera(Q0, p)
            est.add(Detection(t, 960 + R.fx * X / Z, 540 + R.fy * Y / Z, R.fx * FACE_WIDTH / Z))
        # last sample at t = 0.5; asked at t = 0.8 (age 0.3): the velocity fades
        # linearly to zero over the coast time, so the displacement is
        # v * age * (1 - age / (2 coast))
        p, v, age = est.estimate(0.8)
        assert age == pytest.approx(0.3)
        assert p[1] == pytest.approx(p0[1] + 0.15 + 0.3 * 0.3 * (1 - 0.3 / 2.4))
        assert v[1] == pytest.approx(0.3 * (1 - 0.3 / 1.2))

    def test_capture_pose_is_interpolated_between_joint_readings(self):
        # a detection captured between two control periods is reconstructed with the joint
        # angles interpolated to its capture time, not with the nearest reading
        est = FaceEstimator(R)
        q1 = Q0 + 0.03
        est.record_pose(0.0, Q0)
        est.record_pose(1 / 30, q1)
        assert est.pose_at(0.01) == pytest.approx(Q0 + 0.3 * 0.03)
        assert est.pose_at(0.02) == pytest.approx(Q0 + 0.6 * 0.03)
        assert est.pose_at(1 / 30) == pytest.approx(q1)
        assert est.pose_at(-1.0) == pytest.approx(Q0) and est.pose_at(5.0) == pytest.approx(q1)

    def test_full_velocity_over_the_normal_detection_age(self):
        # with fresh = latency + one frame, an age up to fresh is the normal age of the newest
        # detection: extrapolate with the full velocity; fade only over the missing time beyond it
        est = FaceEstimator(R, velocity_window=0.5, coast=1.2, fresh=0.35)
        est.record_pose(0.0, Q0)
        p0 = on_axis_point(Q0, 1.0)
        for k in range(6):
            t = k * 0.1
            p = p0 + np.array([0.0, 0.3 * t, 0.0])
            X, Y, Z = R.to_camera(Q0, p)
            est.add(Detection(t, 960 + R.fx * X / Z, 540 + R.fy * Y / Z, R.fx * FACE_WIDTH / Z))
        p, v, _ = est.estimate(0.8)                                        # age 0.3 <= fresh
        assert p[1] == pytest.approx(p0[1] + 0.15 + 0.3 * 0.3)
        assert v[1] == pytest.approx(0.3)
        p, v, _ = est.estimate(1.1)                                        # age 0.6: 0.25 s missing
        assert p[1] == pytest.approx(p0[1] + 0.15 + 0.3 * (0.35 + 0.25 * (1 - 0.25 / 2.4)))
        assert v[1] == pytest.approx(0.3 * (1 - 0.25 / 1.2))

    def test_lost_after_hold_and_none(self):
        est = FaceEstimator(R, coast=1.0, lost_after=3.0)
        est.record_pose(0.0, Q0)
        X, Y, Z = R.to_camera(Q0, on_axis_point(Q0, 1.0))
        est.add(Detection(0.0, 960, 540, R.fx * FACE_WIDTH / Z))
        assert est.estimate(2.0) is not None and est.estimate(2.0)[1] == pytest.approx(0.0)   # held
        assert est.estimate(3.1) is None                                                    # lost
        assert FaceEstimator(R).estimate(0.0) is None                                       # never seen

    def test_second_order_fit_recovers_a_constant_acceleration(self):
        est = FaceEstimator(R, velocity_window=1.0, order=2)
        est.record_pose(0.0, Q0)
        p0 = on_axis_point(Q0, 1.0)
        for k in range(10):
            t = k * 0.1
            p = p0 + np.array([0.0, 0.2 * t + 0.5 * 0.8 * t * t, 0.0])
            X, Y, Z = R.to_camera(Q0, p)
            est.add(Detection(t, 960 + R.fx * X / Z, 540 + R.fy * Y / Z, R.fx * FACE_WIDTH / Z))
        assert est.velocity[1] == pytest.approx(0.2 + 0.8 * 0.9, abs=1e-6)     # at the last sample
        assert est.accel[1] == pytest.approx(0.8, abs=1e-6)
