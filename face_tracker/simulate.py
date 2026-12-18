"""Run the tracker on a face trajectory and measure how well the camera
kept the face in the image.

The simulation is the *world*: it owns the trajectory (which the controller
never reads), the true joint angles and, in camera mode, the camera that
turns the true state into delayed pixel detections.  The controller only
sees what the chosen perception gives it.

Metrics (all from the *actual* servo positions, not the commands):
    rms_error_deg      root-mean-square pointing error (angle between the
                       optical axis and the face direction)
    max_error_deg      largest pointing error
    acquire_time       first time the face is inside the image (0 when it
                       starts in view); the evaluation window starts one
                       settle time after it (a face that starts behind the
                       robot first has to be found)
    settled_error_deg  rms error inside the evaluation window
    eval_window        length of the evaluation window [s]; a run is only
                       judged when it is at least MIN_WINDOW long
    out_of_view        fraction of periods in which the face is outside the
                       camera's field of view (settled_out_of_view: inside
                       the evaluation window)
    lock_time          first time the error is below 3 deg (nan: never)
    saturated          fraction of periods with at least one joint at its
                       speed limit
    at_limit           fraction of periods with a joint on a range limit
    detected           fraction of periods in which a detection arrived
    compute_ms         mean computation time of one period
"""

from dataclasses import dataclass
import math
import time

import numpy as np

from kinematics import Robot
from perception import CameraModel
from tracker import Tracker, TrackerConfig

LOCK_DEG = 3.0
MIN_WINDOW = 2.0        # s; a shorter evaluation window is too short to judge a run
SUCCESS_ERROR_DEG = 3.0      # deg; largest rms pointing error of a successful run
SUCCESS_OUT_OF_VIEW = 0.01   # largest share of the evaluation window with the face out of view
MOVING_SPEED = 0.05      # m/s; the face counts as moving above this speed
MIN_MOVING = 0.5        # s; shortest window for the verdict on the moving part of an extended trajectory


@dataclass
class TrackResult:
    times: np.ndarray
    face: np.ndarray            # true face positions (N, 3)
    q_cmd: np.ndarray           # (N, n)
    q_act: np.ndarray           # (N, n)
    error_deg: np.ndarray       # pointing error of the actual pose (N,)
    yaw_deg: np.ndarray
    pitch_deg: np.ndarray
    in_view: np.ndarray         # bool (N,)
    saturated: np.ndarray       # bool (N,)
    at_limit: np.ndarray        # bool (N,)
    measured: np.ndarray        # bool (N,): a measurement / detection arrived this period
    compute_ms: np.ndarray
    config: TrackerConfig
    trajectory_kind: str
    acquiring: np.ndarray = None  # bool (N,): global IK (oracle) or scanning (camera)
    lost: np.ndarray = None       # bool (N,): the controller had no face estimate
    face_est: np.ndarray = None   # controller's estimate (N, 3), nan when none

    def metrics(self, settle_after=1.0, eval_from=0.0):
        """eval_from: the evaluation window does not start before this time
        (used to judge only the moving part of a trajectory that begins with
        a stand-still phase)."""
        t, e = self.times, self.error_deg
        seen = np.flatnonzero(self.in_view)
        acquire = float(t[seen[0]]) if seen.size else float("nan")
        start = settle_after if not seen.size else max(settle_after, acquire + settle_after)
        start = max(start, eval_from)
        late = t >= start
        locked = np.flatnonzero(e < LOCK_DEG)
        est_err = np.linalg.norm(self.face_est - self.face, axis=1) if self.face_est is not None else None
        speed = np.linalg.norm(np.diff(self.face, axis=0), axis=1) / np.maximum(np.diff(t), 1e-12)
        moving = np.append(speed, speed[-1] if speed.size else 0.0) > MOVING_SPEED
        view_err = e[late & self.in_view]
        return dict(
            rms_error_deg=float(np.sqrt(np.mean(e ** 2))),
            max_error_deg=float(e.max()),
            acquire_time=acquire,
            lock_time=float(t[locked[0]]) if locked.size else float("nan"),
            settled_error_deg=float(np.sqrt(np.mean(e[late] ** 2))) if late.any() else float("nan"),
            out_of_view=float(1.0 - self.in_view.mean()),
            settled_out_of_view=float(1.0 - self.in_view[late].mean()) if late.any() else float("nan"),
            eval_window=float(t[-1] - t[late][0]) if late.any() else 0.0,
            moving_share=float(moving[late].mean()) if late.any() else float("nan"),
            settled_error_in_view_deg=float(np.sqrt(np.mean(view_err ** 2))) if view_err.size else float("nan"),
            saturated=float(self.saturated.mean()),
            at_limit=float(self.at_limit.mean()),
            detected=float(self.measured.mean()),
            lost=float(self.lost.mean()) if self.lost is not None else 0.0,
            estimate_error_m=float(np.nanmean(est_err)) if est_err is not None and np.isfinite(est_err).any() else float("nan"),
            compute_ms=float(self.compute_ms.mean()),
            sim_duration=float(t[-1]),
            steps=int(len(t)),
        )

    def success(self, settle_after=1.0, eval_from=0.0, min_window=MIN_WINDOW):
        """SUCCESS: in the evaluation window (at least MIN_WINDOW long) the
        face is out of view at most 1 % of the time and the rms error is at
        most 3 deg."""
        m = self.metrics(settle_after, eval_from)
        return bool(m["eval_window"] >= min_window and m["settled_out_of_view"] <= SUCCESS_OUT_OF_VIEW
                    and m["settled_error_deg"] <= SUCCESS_ERROR_DEG)

    def success_moving(self, motion_start):
        """The same verdict on the moving part only: the window does not
        start before motion_start, the end of the stand-still phase that
        trajectories.extend puts in front of a short trajectory."""
        return self.success(eval_from=motion_start, min_window=MIN_MOVING)

    def kept_in_view(self, settle_after=1.0):
        """The weaker goal: the face stays in the image (out of view at most
        1 % of the evaluation window), whatever the pointing error."""
        m = self.metrics(settle_after)
        return bool(m["eval_window"] >= MIN_WINDOW and m["settled_out_of_view"] <= SUCCESS_OUT_OF_VIEW)

    def summary(self):
        m = self.metrics()
        return (f"{self.trajectory_kind:10s} {self.config.strategy:10s} {self.config.perception:7s} "
                f"dt={self.config.dt * 1000:.0f} ms tau={self.config.servo_tau * 1000:.0f} ms | "
                f"rms {m['rms_error_deg']:.2f} deg, max {m['max_error_deg']:.2f} deg, settled {m['settled_error_deg']:.2f} deg, "
                f"out of view {100 * m['out_of_view']:.1f} %, saturated {100 * m['saturated']:.1f} %, "
                f"limit {100 * m['at_limit']:.1f} %, {m['compute_ms']:.2f} ms/period")


def run(trajectory, config=None, robot=None, q0=None):
    robot = Robot() if robot is None else robot
    config = TrackerConfig() if config is None else config
    tracker = Tracker(robot, config, q0)
    camera = None
    if config.perception == "camera":
        camera = CameraModel(robot, config.camera_fps, config.latency, config.pixel_noise, config.size_noise,
                             config.detect_prob, config.face_width, seed=config.seed + 1)
    times = np.arange(0.0, trajectory.duration + 1e-12, config.dt)
    n = len(times)
    face = np.zeros((n, 3))
    q_cmd = np.zeros((n, robot.n))
    q_act = np.zeros((n, robot.n))
    err = np.zeros(n)
    yaw = np.zeros(n)
    pitch = np.zeros(n)
    in_view = np.zeros(n, dtype=bool)
    sat = np.zeros(n, dtype=bool)
    lim = np.zeros(n, dtype=bool)
    meas = np.zeros(n, dtype=bool)
    acq = np.zeros(n, dtype=bool)
    lost = np.zeros(n, dtype=bool)
    est = np.full((n, 3), np.nan)
    comp = np.zeros(n)
    for k, t in enumerate(times):
        face[k] = trajectory.position(t)
        q_now = tracker.state.q_act.copy()                       # the pose at time t, before this period's command acts
        t0 = time.perf_counter()
        if camera is not None:
            camera.capture(t, tracker.state.q_act, face[k])      # the frame shows the state at the start of the period
            out = tracker.step_camera(camera.deliver(t), t)
        else:
            out = tracker.step(face[k])
        comp[k] = 1000.0 * (time.perf_counter() - t0)
        q_cmd[k], q_act[k] = out["q_cmd"], q_now
        err[k] = math.degrees(robot.pointing_error(q_act[k], face[k]))
        y, p = robot.view_angles(q_act[k], face[k])
        yaw[k], pitch[k] = math.degrees(y), math.degrees(p)
        in_view[k] = robot.in_view(q_act[k], face[k])
        sat[k] = out["saturated"].any()
        lim[k] = out["at_limit"].any()
        meas[k] = out["measured"]
        acq[k] = out["acquiring"]
        lost[k] = out["lost"]
        if out["face_est"] is not None:
            est[k] = out["face_est"]
    return TrackResult(times, face, q_cmd, q_act, err, yaw, pitch, in_view, sat, lim, meas, comp,
                       config, trajectory.kind, acq, lost, est)
