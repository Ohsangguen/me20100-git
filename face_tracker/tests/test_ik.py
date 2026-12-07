"""Unit tests of the inverse kinematics (Part II)."""

import math

import numpy as np
import pytest

from ik import best_effort_pointing, damped_pseudo_inverse, ik_step, solve_pointing
from kinematics import Robot

R = Robot()
rng = np.random.default_rng(1)


class TestPseudoInverse:
    def test_full_rank_matrix_gives_the_ordinary_pseudo_inverse(self):
        J = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 1.0]])
        Jp = damped_pseudo_inverse(J, damping=0.0, sigma_min=0.0)
        assert Jp == pytest.approx(np.linalg.pinv(J), abs=1e-12)
        assert J @ Jp == pytest.approx(np.eye(2), abs=1e-12)

    def test_damping_is_raised_near_a_singularity(self):
        # sigma_min = 0.05: a smallest singular value of 0.01 must raise the
        # damping from 0.02 to about 0.05 (1 - 0.01/0.05) = 0.04, which caps
        # the amplification of that direction at ~ s/(s^2 + lambda^2)
        J = np.diag([1.0, 0.01])
        Jp = damped_pseudo_inverse(J, damping=0.02, sigma_min=0.05)
        lam = 0.05 * (1 - 0.01 / 0.05)
        assert Jp[1, 1] == pytest.approx(0.01 / (0.01 ** 2 + lam ** 2))
        assert Jp[1, 1] < 10.0                      # without the raise it would be ~20

    def test_damping_bounds_the_step_near_a_singularity(self):
        # J = diag(1, 1e-4): the plain pseudo-inverse would amplify by 1e4
        J = np.diag([1.0, 1e-4])
        Jp = damped_pseudo_inverse(J, damping=0.02, sigma_min=0.05)
        # second row: sigma / (sigma^2 + lambda^2) with lambda ~ 0.05
        assert abs(Jp[1, 1]) < 1.0 / (2 * 0.05)
        assert Jp[0, 0] == pytest.approx(1.0 / (1 + 0.05 ** 2), rel=0.1)


class TestSolvePointing:
    @pytest.mark.parametrize("k", range(5))
    def test_round_trip(self, k):
        # take a random posture, put the face on its optical axis, solve from
        # elsewhere: the solution must point at the face again
        q_true = rng.uniform(R.lower + 0.3, R.upper - 0.3)
        p, Rc = R.camera_pose(q_true)
        face = p + rng.uniform(0.3, 1.0) * Rc[:, 2]
        res = solve_pointing(R, q_true + rng.normal(0, 0.2, R.n), face)
        assert res.converged
        assert R.pointing_error(res.q, face) < 1e-3
        assert R.inside_limits(res.q)

    def test_reachable_faces_in_the_working_region(self):
        for _ in range(50):
            face = rng.uniform([0.4, -0.9, 0.15], [1.5, 0.9, 0.85])
            res = solve_pointing(R, R.mid(), face)
            assert res.converged, face
            assert R.inside_limits(res.q)

    def test_error_decreases_monotonically_at_first(self):
        face = [1.0, 0.5, 0.3]
        q = np.zeros(R.n)
        errors = [np.linalg.norm(R.task_error(q, face))]
        for _ in range(5):
            q, _ = ik_step(R, q, face, q_ref=R.mid())
            errors.append(np.linalg.norm(R.task_error(q, face)))
        assert all(b <= a + 1e-12 for a, b in zip(errors, errors[1:]))

    def test_unreachable_target_returns_best_effort_without_error(self):
        # face sitting right inside the arm's own volume: no posture can point
        # the camera (which is further out) at it
        res = solve_pointing(R, R.mid(), [0.1, 0.0, 0.2])
        assert not res.converged
        assert R.inside_limits(res.q)
        assert np.isfinite(res.error_norm)

    def test_null_space_pulls_towards_the_reference(self):
        # two solutions for the same face from two starts: with the null-space
        # term both should end close to the reference posture
        face = [1.0, 0.0, 0.4]
        a = solve_pointing(R, R.lower + 0.2, face, q_ref=R.mid(), max_iter=200)
        b = solve_pointing(R, R.upper - 0.2, face, q_ref=R.mid(), max_iter=200)
        assert a.converged and b.converged
        assert np.linalg.norm(a.q - b.q) < np.linalg.norm((R.lower + 0.2) - (R.upper - 0.2)) * 0.5

    def test_solution_respects_the_joint_limits(self):
        res = solve_pointing(R, R.mid(), [0.6, 1.4, 0.2])     # far to the left: pan near its limit
        assert R.inside_limits(res.q)
        assert res.at_limit.dtype == bool

    def test_best_effort_picks_the_smallest_error(self):
        face = [0.6, 0.0, 0.3]
        res = best_effort_pointing(R, face, [np.zeros(R.n), R.mid(), R.lower + 0.1])
        assert res.converged and res.error_norm < 1e-3
