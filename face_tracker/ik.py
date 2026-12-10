"""Part II - inverse kinematics for the pointing task.

Task: make the camera's optical axis pass through the face, i.e. drive the
2-vector e(q) = [yaw, pitch] of the face in the camera image to zero
(optionally a third component: camera-face distance minus a target).  The
SO-101 arm has 5 joints, so the task leaves 3 (or 2) redundant degrees of
freedom; they are used for secondary goals through the null space.

Solver: damped least squares (Levenberg-Marquardt style) iterations

    dq = J^+ (-e) + (I - J^+ J) * k_null * (q_ref - q),
    J^+ = J^T (J J^T + lambda^2 I)^-1,

with lambda increased near singularities (smallest singular value of J
below sigma_min), the step length limited, and the joint limits enforced
by clamping after every step.  q_ref is the "comfortable" reference posture
(the middle of the joint ranges by default); pulling towards it keeps the
arm away from the limits and makes the solution unique.
"""

from dataclasses import dataclass

import numpy as np

from kinematics import Robot


@dataclass
class IKResult:
    q: np.ndarray
    error: np.ndarray            # task error at q
    error_norm: float            # ||error|| (rad for the 2-vector task)
    iterations: int
    converged: bool              # error_norm <= tol
    at_limit: np.ndarray         # bool per joint: solution sits on a joint limit


def damped_pseudo_inverse(J, damping=0.02, sigma_min=0.05):
    """J^T (J J^T + lambda^2 I)^-1 with lambda raised near singularities."""
    s = np.linalg.svd(J, compute_uv=False)
    lam = damping
    if s.size and s[-1] < sigma_min:
        # smooth increase of the damping as the smallest singular value drops
        lam = max(lam, sigma_min * (1.0 - s[-1] / sigma_min))
    JJt = J @ J.T + (lam * lam) * np.eye(J.shape[0])
    return J.T @ np.linalg.solve(JJt, np.eye(J.shape[0]))


def ik_step(robot, q, point, distance=None, q_ref=None, k_null=0.3, damping=0.02,
            sigma_min=0.05, max_step=0.3):
    """One damped-least-squares step towards pointing the camera at `point`.

    Returns (q_new, error_before).  q_new respects the joint limits.
    """
    q = np.asarray(q, dtype=float)
    e = robot.task_error(q, point, distance)
    J = robot.task_jacobian(q, point, distance)
    J_pinv = damped_pseudo_inverse(J, damping, sigma_min)
    dq = J_pinv @ (-e)
    if q_ref is not None and k_null > 0.0:
        N = np.eye(robot.n) - J_pinv @ J
        dq = dq + N @ (k_null * (np.asarray(q_ref, dtype=float) - q))
    norm = np.linalg.norm(dq)
    if norm > max_step:
        dq *= max_step / norm
    return robot.clamp(q + dq), e


def coarse_start(robot, point, n_pan=24, n_lift=5):
    """A good starting posture for a face: scan the shoulder pan (and a few
    shoulder-lift values) with the other joints at mid range and keep the
    posture with the smallest pointing error.  n_pan * n_lift forward
    kinematics calls, no derivatives, so it cannot get stuck."""
    best, best_err = None, None
    for q in coarse_candidates(robot, n_pan, n_lift):
        err = robot.pointing_error(q, point)
        if best_err is None or err < best_err:
            best, best_err = q, err
    return best


def coarse_candidates(robot, n_pan=24, n_lift=5):
    """The postures scanned by coarse_start, as a list (the tracker scans a
    few of them per control period)."""
    out = []
    q = robot.mid()
    for pan in np.linspace(robot.lower[0], robot.upper[0], n_pan):
        for lift in np.linspace(robot.lower[1] * 0.6, robot.upper[1] * 0.6, n_lift):
            q[0], q[1] = pan, lift
            out.append(q.copy())
    return out


def solve_pointing(robot, q0, point, distance=None, q_ref=None, tol=1e-3, max_iter=50,
                   restarts=True, **step_kwargs):
    """Iterate ik_step from q0 until the task error is below tol.

    The damped-least-squares iteration is local: started from a posture that
    looks away from the face it can stall in a corner of the joint limits.
    With restarts=True a stalled solve is repeated from `coarse_start` (a
    global scan of the shoulder joints) and the better result is returned.
    The result is always a valid configuration (inside the limits).  When no
    posture can point at the target (e.g. the face inside the arm's own
    volume), `converged` is False and the configuration is the best found.
    """
    res = _solve_local(robot, q0, point, distance, q_ref, tol, max_iter, **step_kwargs)
    if res.converged or not restarts:
        return res
    alt = _solve_local(robot, coarse_start(robot, point), point, distance, q_ref, tol,
                       max_iter, **step_kwargs)
    return alt if alt.error_norm < res.error_norm else res


def _solve_local(robot, q0, point, distance, q_ref, tol, max_iter, **step_kwargs):
    q = robot.clamp(q0)
    q_ref = robot.mid() if q_ref is None else q_ref
    it = 0
    e = robot.task_error(q, point, distance)
    for it in range(1, max_iter + 1):
        q_new, e = ik_step(robot, q, point, distance, q_ref, **step_kwargs)
        if np.linalg.norm(e) <= tol:
            break
        if np.linalg.norm(q_new - q) < 1e-10:
            q = q_new
            break
        q = q_new
    e = robot.task_error(q, point, distance)
    at_limit = (q <= robot.lower + 1e-9) | (q >= robot.upper - 1e-9)
    return IKResult(q, e, float(np.linalg.norm(e)), it, bool(np.linalg.norm(e) <= tol), at_limit)


def best_effort_pointing(robot, point, q_starts, **kwargs):
    """Run solve_pointing from several starting configurations and keep the
    solution with the smallest error (used to decide reachability)."""
    best = None
    for q0 in q_starts:
        res = solve_pointing(robot, q0, point, **kwargs)
        if best is None or res.error_norm < best.error_norm:
            best = res
    return best
