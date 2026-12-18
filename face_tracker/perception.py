"""Part III-b - camera-only perception: what the controller can really know.

In the ideal ("oracle") setting the controller is handed the true 3-D face
position every period.  A real phone in the gripper gives far less:

    * a face detector that runs on camera frames at the camera's frame rate
      (not the control rate) and returns the face centre in pixels (u, v)
      and the apparent face width in pixels - nothing in metres;
    * the result arrives a latency L after the frame was taken (camera
      exposure + transfer to the PC + detector), measured ~0.3 s for an
      iPhone streaming to a PC over Wi-Fi;
    * only faces inside the image can be detected, and even then a frame is
      sometimes missed; pixel positions are noisy;
    * the face trajectory itself is a separate input of the *world* model
      that the controller never reads.

`CameraModel` is the world side (it renders detections from the true state),
`FaceEstimator` is the controller side (it turns detections back into a
3-D estimate using the arm pose at the capture time, estimates the face
velocity and extrapolates over the latency).  Both are deterministic for a
given seed.
"""

import bisect
from dataclasses import dataclass

import numpy as np

MIN_FACE_PX = 40.0         # a face narrower than this in the image is not detected (about 5.5 m away)
FACE_WIDTH = 0.16          # metres; apparent width in pixels = fx * FACE_WIDTH / Z


@dataclass
class Detection:
    t_capture: float       # time the frame was taken [s]
    u: float               # face centre, pixels (x to the right)
    v: float               # pixels (y down)
    width_px: float        # apparent face width in pixels


class CameraModel:
    """Face detector on the phone, seen from the world: frames every 1/fps s,
    detection delivered `latency` later, only for faces inside the image,
    with probability `detect_prob`, Gaussian pixel noise `pixel_noise` and a
    relative error `size_noise` on the apparent width."""

    def __init__(self, robot, fps=18.0, latency=0.3, pixel_noise=0.0, size_noise=0.0, detect_prob=1.0,
                 face_width=FACE_WIDTH, seed=0):
        if fps <= 0 or latency < 0 or not 0 <= detect_prob <= 1:
            raise ValueError("fps > 0, latency >= 0 and 0 <= detect_prob <= 1 required")
        self.robot = robot
        self.fps, self.latency = fps, latency
        self.pixel_noise, self.size_noise, self.detect_prob = pixel_noise, size_noise, detect_prob
        self.face_width = face_width
        self.rng = np.random.default_rng(seed)
        self.next_frame = 0.0
        self.pending = []          # detections waiting for their latency to pass
        self.frames = 0
        self.detections = 0

    def capture(self, t, q_act, face_true):
        """Take a frame if one is due at time t (the frame shows the true
        state at t).  Returns the Detection that was queued, or None."""
        if t + 1e-9 < self.next_frame:
            return None
        self.next_frame += 1.0 / self.fps
        while self.next_frame <= t + 1e-9:           # control period longer than the frame period
            self.next_frame += 1.0 / self.fps
        self.frames += 1
        X, Y, Z = self.robot.to_camera(q_act, face_true)
        if not self.robot.in_view(q_act, face_true):
            return None
        if self.robot.fx * self.face_width / Z < MIN_FACE_PX:      # too far away to be detected
            return None
        if self.detect_prob < 1.0 and self.rng.random() > self.detect_prob:
            return None
        u = 0.5 * self.robot.width + self.robot.fx * X / Z
        v = 0.5 * self.robot.height + self.robot.fy * Y / Z
        w = self.robot.fx * self.face_width / Z
        if self.pixel_noise > 0:
            u += self.rng.normal(0.0, self.pixel_noise)
            v += self.rng.normal(0.0, self.pixel_noise)
        if self.size_noise > 0:
            w *= 1.0 + self.rng.normal(0.0, self.size_noise)
        det = Detection(t, u, v, w)
        self.pending.append(det)
        self.detections += 1
        return det

    def deliver(self, t):
        """Detections whose latency has elapsed by time t, oldest first."""
        due = [d for d in self.pending if d.t_capture + self.latency <= t + 1e-9]
        self.pending = [d for d in self.pending if d.t_capture + self.latency > t + 1e-9]
        return due


class FaceEstimator:
    """Controller-side reconstruction of the face from detections.

    A detection taken at t_c with the arm at q(t_c) gives the face direction
    in the camera frame, d = [(u - c_x)/f_x, (v - c_y)/f_y, 1], and its
    distance Z = f_x * face_width / width_px, hence the base-frame position
    p = p_cam(q(t_c)) + R(q(t_c)) Z d.  The controller keeps a short history
    of its own joint readings to look up q(t_c).  The velocity is a
    least-squares slope over the last `velocity_window` seconds of
    positions (robust to pixel noise); the current position is the last
    one extrapolated with that velocity over the age of the detection -
    this is what compensates the latency.  Without detections the estimate
    coasts for `coast` seconds (velocity fading to zero), is then held, and
    after `lost_after` seconds the face is declared lost (None).
    """

    # the defaults are those of tracker.TrackerConfig, which passes its own values
    def __init__(self, robot, face_width=FACE_WIDTH, velocity_window=0.3, coast=1.2, lost_after=2.0,
                 order=1, history=3.0, fresh=0.0):
        self.robot = robot
        self.face_width = face_width
        self.fresh = fresh         # age [s] up to which the velocity is extrapolated in full (latency + one frame)
        self.velocity_window, self.coast, self.lost_after = velocity_window, coast, lost_after
        self.order = order         # 1: constant velocity, 2: constant acceleration (quadratic fit)
        self.accel = np.zeros(3)
        self.history = history
        self.poses = []            # (t, q_act) read by the controller
        self.samples = []          # (t_capture, p) reconstructed positions
        self.last_seen = None
        self.velocity = np.zeros(3)
        self.n_detections = 0

    # -- joint readings ------------------------------------------------------
    def record_pose(self, t, q_act):
        self.poses.append((t, np.asarray(q_act, dtype=float).copy()))
        while self.poses and t - self.poses[0][0] > self.history:
            self.poses.pop(0)

    def pose_at(self, t):
        """Joint angles at time t, interpolated linearly between the two
        stored readings around t (the real servos report their position;
        the controller stores it every period)."""
        if not self.poses:
            raise RuntimeError("no joint readings recorded yet")
        i = bisect.bisect_left(self.poses, t, key=lambda r: r[0])     # first reading at or after t
        if i < len(self.poses) and abs(self.poses[i][0] - t) < 1e-9:
            return self.poses[i][1]
        if i > 0 and abs(self.poses[i - 1][0] - t) < 1e-9:
            return self.poses[i - 1][1]
        if i == 0:
            return self.poses[0][1]
        if i == len(self.poses):
            return self.poses[-1][1]
        (t0, q0), (t1, q1) = self.poses[i - 1], self.poses[i]
        return q0 + (t - t0) / (t1 - t0) * (q1 - q0)

    # -- detections ------------------------------------------------------------
    def add(self, det):
        q = self.pose_at(det.t_capture)
        p_cam, R = self.robot.camera_pose(q)
        Z = self.robot.fx * self.face_width / det.width_px
        d = np.array([(det.u - 0.5 * self.robot.width) / self.robot.fx,
                      (det.v - 0.5 * self.robot.height) / self.robot.fy, 1.0])
        p = p_cam + R @ (Z * d)
        self.samples.append((det.t_capture, p))
        self.last_seen = det.t_capture
        self.n_detections += 1
        while self.samples and det.t_capture - self.samples[0][0] > self.velocity_window:
            self.samples.pop(0)
        self.velocity, self.accel = self._fit_motion()
        return p

    def _fit_motion(self):
        """Least-squares velocity (and acceleration for order 2) of the recent
        samples, evaluated at the time of the last sample."""
        n = len(self.samples)
        if n < 3 or self.samples[-1][0] - self.samples[0][0] < 0.12:
            return np.zeros(3), np.zeros(3)
        t = np.array([s[0] for s in self.samples]) - self.samples[-1][0]
        P = np.array([s[1] for s in self.samples])
        if self.order >= 2 and n >= 6:
            A = np.column_stack([np.ones(n), t, 0.5 * t * t])
            coef, *_ = np.linalg.lstsq(A, P, rcond=None)
            return coef[1], coef[2]
        tc = t - t.mean()
        return (tc @ (P - P.mean(axis=0))) / (tc @ tc), np.zeros(3)

    # -- estimate -----------------------------------------------------------------
    def estimate(self, t):
        """(position, velocity, age) of the face at time t, or None when it
        was never seen or has been lost for longer than lost_after."""
        if self.last_seen is None:
            return None
        age = t - self.last_seen
        if age > self.lost_after:
            return None
        p_last = self.samples[-1][1]
        fresh = min(self.fresh, age)              # the normal age of the newest detection: full velocity
        gap = age - fresh                         # beyond it detections are missing
        if gap <= self.coast:
            # fade the velocity linearly to zero over the coast time; the
            # displacement is the integral of that fading velocity.  The
            # acceleration term (order 2) is only used over the latency-sized
            # ages where it is trustworthy.
            fade = 1.0 - 0.5 * gap / self.coast if self.coast > 0 else 1.0
            v_now = self.velocity * (1.0 - gap / self.coast) if self.coast > 0 else self.velocity
            acc = self.accel * min(age, 0.5)
            return p_last + self.velocity * (fresh + gap * fade) + 0.5 * acc * min(age, 0.5), v_now + acc, age
        p_hold = p_last + self.velocity * (self.fresh + 0.5 * self.coast)
        return p_hold, np.zeros(3), age
