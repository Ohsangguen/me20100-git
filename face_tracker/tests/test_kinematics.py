"""Unit tests of the kinematics (Part I).  Expected values come from the
URDF numbers, hand calculations, rotation identities and finite differences,
never from the code under test.
Run with:  python -m pytest tests -v
"""

import json
import math
import os

import numpy as np
import pytest

from kinematics import Robot, axis_angle_to_matrix, rpy_to_matrix

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = Robot()
rng = np.random.default_rng(0)


def random_q(n=1):
    return rng.uniform(R.lower, R.upper, (n, R.n))


class TestRotations:
    def test_rpy_axes(self):
        assert rpy_to_matrix(0, 0, 0) == pytest.approx(np.eye(3))
        # yaw 90 deg maps x to y
        assert rpy_to_matrix(0, 0, math.pi / 2) @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-12)
        # roll 90 deg maps y to z
        assert rpy_to_matrix(math.pi / 2, 0, 0) @ [0, 1, 0] == pytest.approx([0, 0, 1], abs=1e-12)
        # pitch 90 deg maps z to x
        assert rpy_to_matrix(0, math.pi / 2, 0) @ [0, 0, 1] == pytest.approx([1, 0, 0], abs=1e-12)

    def test_urdf_order_is_z_y_x(self):
        r, p, y = 0.3, -0.7, 1.1
        expected = rpy_to_matrix(0, 0, y) @ rpy_to_matrix(0, p, 0) @ rpy_to_matrix(r, 0, 0)
        assert rpy_to_matrix(r, p, y) == pytest.approx(expected)

    def test_axis_angle(self):
        Rz = axis_angle_to_matrix([0, 0, 1], math.pi / 2)
        assert Rz @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-12)
        M = axis_angle_to_matrix([1, 2, 2], 0.8)              # non-unit axis is normalised
        assert M @ M.T == pytest.approx(np.eye(3), abs=1e-12)
        assert np.linalg.det(M) == pytest.approx(1.0)
        assert M @ [1, 2, 2] == pytest.approx([1, 2, 2])      # the axis is invariant


class TestModelFile:
    def test_matches_urdf_values(self):
        d = json.load(open(os.path.join(HERE, "data", "so101.json"), encoding="utf-8"))
        names = [j["name"] for j in d["joints"]]
        assert names == ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
        by = {j["name"]: j for j in d["joints"]}
        # numbers typed in from so101_new_calib.urdf
        assert by["shoulder_pan"]["xyz"] == pytest.approx([0.0388353, -8.97657e-09, 0.0624])
        assert by["elbow_flex"]["xyz"] == pytest.approx([-0.11257, -0.028, 1.73763e-16])
        assert by["wrist_flex"]["xyz"] == pytest.approx([-0.1349, 0.0052, 3.62355e-17])
        assert by["shoulder_pan"]["lower"] == pytest.approx(-1.91986)
        assert by["wrist_roll"]["upper"] == pytest.approx(2.84121)
        assert all(j["axis"] == [0, 0, 1] for j in d["joints"])
        assert R.n == 5 and R.max_velocity.shape == (5,) and np.all(R.max_velocity > 0)

    def test_camera_intrinsics_from_fov(self):
        # fx = (W/2) / tan(hfov/2): 960 / tan(35 deg) = 1371.0
        assert R.fx == pytest.approx(960 / math.tan(math.radians(35)))
        assert R.fy == pytest.approx(540 / math.tan(math.radians(27.5)))


class TestForwardKinematics:
    def test_zero_configuration_by_hand(self):
        # With every joint at 0 the chain is the product of the URDF origin
        # transforms; compose them here independently with plain matrix
        # products of the stored xyz/rpy values.
        d = json.load(open(os.path.join(HERE, "data", "so101.json"), encoding="utf-8"))
        T = np.eye(4)
        for j in d["joints"] + [d["tool"], d["camera"]]:
            M = np.eye(4)
            M[:3, :3] = rpy_to_matrix(*j["rpy"])
            M[:3, 3] = j["xyz"]
            T = T @ M
        p, Rc = R.camera_pose(np.zeros(5))
        assert p == pytest.approx(T[:3, 3], abs=1e-12)
        assert Rc == pytest.approx(T[:3, :3], abs=1e-12)
        # the camera then looks forward along +x of the base (the URDF rounds
        # pi to 3.14159, which tilts the axes by about 1e-5)
        assert Rc[:, 2] == pytest.approx([1, 0, 0], abs=1e-4)

    def test_shoulder_pan_rotates_everything_about_base_z(self):
        q = np.zeros(5)
        p0, R0 = R.camera_pose(q)
        for a in (0.4, -1.2, 1.9):
            q[0] = a
            p, Rc = R.camera_pose(q)
            Rz = axis_angle_to_matrix([0, 0, 1], a)
            # the pan axis is the base z axis (URDF: rpy pi,0,-pi flips z twice)
            z_pan = R.joint_axes_and_origins(q)[0][0]
            sign = np.sign(z_pan[2])
            Rz = axis_angle_to_matrix([0, 0, 1], sign * a)
            o = R.joint_axes_and_origins(q)[1][0]
            assert p == pytest.approx(o + Rz @ (p0 - o), abs=1e-5)     # URDF rounding of pi
            assert Rc == pytest.approx(Rz @ R0, abs=1e-5)

    def test_link_lengths_do_not_depend_on_q(self):
        # distances between consecutive joint origins are rigid-body constants
        ref = None
        for q in random_q(5):
            _, origins = R.joint_axes_and_origins(q)
            p_cam, _ = R.camera_pose(q)
            pts = origins + [p_cam]
            d = [np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])]
            if ref is None:
                ref = d
            assert d == pytest.approx(ref, abs=1e-12)

    def test_rotation_matrices_are_orthonormal(self):
        for q in random_q(5):
            _, Rc = R.camera_pose(q)
            assert Rc @ Rc.T == pytest.approx(np.eye(3), abs=1e-12)
            assert np.linalg.det(Rc) == pytest.approx(1.0)

    def test_rejects_wrong_number_of_joints(self):
        with pytest.raises(ValueError):
            R.camera_pose([0, 0, 0])


class TestJacobians:
    @pytest.mark.parametrize("k", range(6))
    def test_geometric_jacobian_matches_finite_differences(self, k):
        q = random_q(1)[0] if k else np.zeros(5)
        assert R.jacobian(q) == pytest.approx(R.numeric_jacobian(q), abs=1e-6)

    @pytest.mark.parametrize("k", range(6))
    def test_task_jacobian_matches_finite_differences(self, k):
        q = random_q(1)[0] if k else np.zeros(5)
        face = rng.uniform([0.3, -1, 0.1], [1.5, 1, 0.9])
        assert R.task_jacobian(q, face) == pytest.approx(R.numeric_task_jacobian(q, face), abs=1e-6)
        assert R.task_jacobian(q, face, 0.6) == pytest.approx(R.numeric_task_jacobian(q, face, 0.6), abs=1e-6)

    def test_pan_joint_moves_the_camera_sideways_only(self):
        # at q = 0 the pan axis is vertical: its column of the Jacobian has
        # no z component of the linear velocity and is purely about z
        J = R.jacobian(np.zeros(5))
        assert J[2, 0] == pytest.approx(0.0, abs=1e-5)
        assert abs(J[5, 0]) == pytest.approx(1.0, abs=1e-5)
        assert J[3:5, 0] == pytest.approx([0, 0], abs=1e-5)


class TestCameraModel:
    def test_point_on_the_optical_axis(self):
        q = random_q(1)[0]
        p, Rc = R.camera_pose(q)
        point = p + 0.7 * Rc[:, 2]
        assert R.view_angles(q, point) == pytest.approx((0.0, 0.0), abs=1e-12)
        assert R.pixel(q, point) == pytest.approx((960, 540))
        assert R.pointing_error(q, point) == pytest.approx(0.0, abs=1e-12)
        assert R.in_view(q, point)

    def test_angles_and_pixels_by_hand(self):
        q = np.zeros(5)
        p, Rc = R.camera_pose(q)
        # 1 m ahead, 0.3 m to the image right: yaw = atan(0.3) = 16.70 deg
        point = p + 1.0 * Rc[:, 2] + 0.3 * Rc[:, 0]
        yaw, pitch = R.view_angles(q, point)
        assert yaw == pytest.approx(math.atan(0.3)) and pitch == pytest.approx(0.0, abs=1e-12)
        u, v = R.pixel(q, point)
        assert u == pytest.approx(960 + R.fx * 0.3) and v == pytest.approx(540)
        assert R.pointing_error(q, point) == pytest.approx(math.atan(0.3))
        # at the edge of the field of view: yaw = hfov/2 exactly in view, a bit more not
        edge = p + Rc[:, 2] + math.tan(0.5 * R.hfov - 1e-9) * Rc[:, 0]
        assert R.in_view(q, edge)
        assert not R.in_view(q, p + Rc[:, 2] + math.tan(0.5 * R.hfov + 1e-3) * Rc[:, 0])

    def test_point_behind_the_camera(self):
        q = np.zeros(5)
        p, Rc = R.camera_pose(q)
        behind = p - 0.5 * Rc[:, 2]
        assert R.pixel(q, behind) is None
        assert not R.in_view(q, behind)
        assert R.pointing_error(q, behind) == pytest.approx(math.pi)

    def test_task_error_is_the_view_angles(self):
        q = random_q(1)[0]
        face = [0.8, -0.2, 0.4]
        assert R.task_error(q, face) == pytest.approx(R.view_angles(q, face))
        e = R.task_error(q, face, distance=0.5)
        assert e[2] == pytest.approx(np.linalg.norm(np.array(face) - R.camera_pose(q)[0]) - 0.5)
