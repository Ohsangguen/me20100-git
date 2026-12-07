"""Part I - kinematics of the SO-101 arm with a phone camera on the tool frame.

Conventions
    - SI units, angles in radians, base frame = URDF base_link.
    - A joint i has a fixed origin transform (xyz, rpy from the URDF) followed
      by a rotation of q_i about its axis.  Frame i is the frame of the child
      link; the tool frame is a fixed transform after the last joint and the
      camera frame a fixed transform after the tool frame.
    - Camera frame: x to the right of the image, y down, z along the optical
      axis (pinhole model).  A point at camera coordinates (X, Y, Z), Z > 0, is
      seen at the angles yaw = atan2(X, Z) and pitch = atan2(Y, Z) and at the
      pixel u = cx + fx X/Z, v = cy + fy Y/Z.

Everything here is pure numpy on a single configuration; the Jacobians are
analytic (geometric Jacobian of the chain, chain rule for the camera errors)
and the tests check them against finite differences.
"""

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROBOT_FILE = os.path.join(HERE, "data", "so101.json")


# ----------------------------------------------------------------------
# rotations
# ----------------------------------------------------------------------

def rpy_to_matrix(roll, pitch, yaw):
    """URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_angle_to_matrix(axis, angle):
    """Rodrigues' formula for a rotation of `angle` about the unit vector `axis`."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def transform(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# ----------------------------------------------------------------------
# robot model
# ----------------------------------------------------------------------

class Robot:
    """Serial chain of revolute joints loaded from data/so101.json."""

    def __init__(self, path=DEFAULT_ROBOT_FILE):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.name = d["robot"]
        self.joint_names = [j["name"] for j in d["joints"]]
        self.n = len(self.joint_names)
        self.origins = [transform(rpy_to_matrix(*j["rpy"]), j["xyz"]) for j in d["joints"]]
        self.axes = [np.asarray(j["axis"], dtype=float) for j in d["joints"]]
        self.lower = np.array([j["lower"] for j in d["joints"]])
        self.upper = np.array([j["upper"] for j in d["joints"]])
        self.max_velocity = np.array([j["max_velocity"] for j in d["joints"]])
        self.tool = transform(rpy_to_matrix(*d["tool"]["rpy"]), d["tool"]["xyz"])
        cam = d["camera"]
        self.camera = transform(rpy_to_matrix(*cam["rpy"]), cam["xyz"])
        self.hfov = math.radians(cam["hfov_deg"])
        self.vfov = math.radians(cam["vfov_deg"])
        self.width, self.height = cam["width"], cam["height"]
        self.fx = 0.5 * self.width / math.tan(0.5 * self.hfov)
        self.fy = 0.5 * self.height / math.tan(0.5 * self.vfov)

    # ---- forward kinematics --------------------------------------------
    def frames(self, q):
        """Transforms of every joint frame (after its rotation), the tool
        frame and the camera frame, all expressed in the base frame."""
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n,):
            raise ValueError(f"expected {self.n} joint angles, got {q.shape}")
        T = np.eye(4)
        joint_frames = []
        for i in range(self.n):
            T = T @ self.origins[i] @ transform(axis_angle_to_matrix(self.axes[i], q[i]), [0, 0, 0])
            joint_frames.append(T)
        tool = T @ self.tool
        camera = tool @ self.camera
        return joint_frames, tool, camera

    def camera_pose(self, q):
        """(position, rotation matrix) of the camera frame in the base frame."""
        _, _, cam = self.frames(q)
        return cam[:3, 3].copy(), cam[:3, :3].copy()

    def joint_axes_and_origins(self, q):
        """Rotation axis z_i and origin o_i of every joint in the base frame
        (the axis of joint i passes through the origin of its own frame)."""
        joint_frames, _, _ = self.frames(q)
        zs, os_ = [], []
        for i, T in enumerate(joint_frames):
            zs.append(T[:3, :3] @ self.axes[i])
            os_.append(T[:3, 3])
        return zs, os_

    def jacobian(self, q):
        """Geometric Jacobian (6 x n) of the camera frame: rows 0-2 linear
        velocity of the camera origin, rows 3-5 angular velocity, base frame."""
        zs, os_ = self.joint_axes_and_origins(q)
        p_cam, _ = self.camera_pose(q)
        J = np.zeros((6, self.n))
        for i in range(self.n):
            J[:3, i] = np.cross(zs[i], p_cam - os_[i])
            J[3:, i] = zs[i]
        return J

    # ---- joint limits ---------------------------------------------------
    def clamp(self, q):
        return np.minimum(np.maximum(np.asarray(q, dtype=float), self.lower), self.upper)

    def inside_limits(self, q, tol=1e-9):
        q = np.asarray(q, dtype=float)
        return bool(np.all(q >= self.lower - tol) and np.all(q <= self.upper + tol))

    def mid(self):
        return 0.5 * (self.lower + self.upper)

    # ---- camera model ----------------------------------------------------
    def to_camera(self, q, point):
        """Base-frame point expressed in the camera frame."""
        p_cam, R = self.camera_pose(q)
        return R.T @ (np.asarray(point, dtype=float) - p_cam)

    def view_angles(self, q, point):
        """(yaw, pitch) of a base-frame point as seen by the camera, in rad;
        (0, 0) means the point lies on the optical axis.  For a point behind
        the camera (Z <= 0) the angles are still defined by atan2 and exceed
        +-pi/2 in magnitude."""
        X, Y, Z = self.to_camera(q, point)
        return math.atan2(X, Z), math.atan2(Y, Z)

    def pixel(self, q, point):
        X, Y, Z = self.to_camera(q, point)
        if Z <= 0:
            return None
        return (0.5 * self.width + self.fx * X / Z, 0.5 * self.height + self.fy * Y / Z)

    def in_view(self, q, point):
        yaw, pitch = self.view_angles(q, point)
        X, Y, Z = self.to_camera(q, point)
        return Z > 0 and abs(yaw) <= 0.5 * self.hfov and abs(pitch) <= 0.5 * self.vfov

    def pointing_error(self, q, point):
        """Angle between the optical axis and the direction to the point [rad]."""
        f = self.to_camera(q, point)
        return math.atan2(math.hypot(f[0], f[1]), f[2])

    # ---- task error and its Jacobian -------------------------------------
    def task_error(self, q, point, distance=None):
        """Error vector of the tracking task: [yaw, pitch] and, if a desired
        camera-to-face distance is given, [dist - distance]."""
        X, Y, Z = self.to_camera(q, point)
        e = [math.atan2(X, Z), math.atan2(Y, Z)]
        if distance is not None:
            e.append(math.sqrt(X * X + Y * Y + Z * Z) - distance)
        return np.array(e)

    def task_jacobian(self, q, point, distance=None):
        """Analytic Jacobian d(task_error)/dq.

        With r = point - p_cam in the base frame and f = R^T r the camera
        coordinates, d f / d q_i = -R^T (z_i x r + J_v,i) because
        d R / d q_i = [z_i]_x R and d p_cam / d q_i = J_v,i.  The angles follow
        by the chain rule of atan2 and the distance by d|r|/dq_i = -r_hat . J_v,i.
        """
        p_cam, R = self.camera_pose(q)
        r = np.asarray(point, dtype=float) - p_cam
        f = R.T @ r
        X, Y, Z = f
        zs, os_ = self.joint_axes_and_origins(q)
        J = self.jacobian(q)
        rows = 3 if distance is not None else 2
        out = np.zeros((rows, self.n))
        for i in range(self.n):
            df = -R.T @ (np.cross(zs[i], r) + J[:3, i])
            out[0, i] = (Z * df[0] - X * df[2]) / (X * X + Z * Z)
            out[1, i] = (Z * df[1] - Y * df[2]) / (Y * Y + Z * Z)
            if distance is not None:
                out[2, i] = -(r / np.linalg.norm(r)) @ J[:3, i]
        return out

    def numeric_task_jacobian(self, q, point, distance=None, h=1e-6):
        q = np.asarray(q, dtype=float)
        e0 = self.task_error(q, point, distance)
        out = np.zeros((len(e0), self.n))
        for i in range(self.n):
            dq = np.zeros(self.n)
            dq[i] = h
            out[:, i] = (self.task_error(q + dq, point, distance) - self.task_error(q - dq, point, distance)) / (2 * h)
        return out

    def numeric_jacobian(self, q, h=1e-6):
        """Finite-difference geometric Jacobian (for tests)."""
        q = np.asarray(q, dtype=float)
        out = np.zeros((6, self.n))
        for i in range(self.n):
            dq = np.zeros(self.n)
            dq[i] = h
            p1, R1 = self.camera_pose(q + dq)
            p0, R0 = self.camera_pose(q - dq)
            out[:3, i] = (p1 - p0) / (2 * h)
            dR = (R1 - R0) / (2 * h)
            W = dR @ R0.T            # = [omega]_x
            out[3:, i] = [W[2, 1], W[0, 2], W[1, 0]]
        return out
