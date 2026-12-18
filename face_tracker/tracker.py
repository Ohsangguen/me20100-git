"""Part III - the tracking controller and the servo model.

Every control period dt the tracker produces a joint command from what it
knows about the face.  Two levels of knowledge ("perception"):

    "oracle"   the true 3-D face position is handed over every period
               (optionally with Gaussian noise and dropouts) - the idealised
               setting used to develop and compare the control laws;
    "camera"   the controller only receives face *detections* from the phone
               camera: pixel position and apparent width, at the camera frame
               rate, a latency after the frame was taken, only while the face
               is inside the image (see perception.py).  It reconstructs the
               face from them with its own joint readings, extrapolates over
               the latency, coasts when the face is lost and scans the room
               with the shoulder when it has never seen (or has lost) it.

Three control strategies, common to both:

    "ik"          solve the pointing IK to convergence from the last command,
                  then move towards the solution as fast as the joints allow;
    "jacobian"    resolved-rate control: one damped-least-squares step per
                  period, q_dot = J^+ (-K e) + null-space terms;
    "predictive"  as "jacobian", but aims at the face position predicted
                  for the time the camera will actually get there: face
                  velocity estimate x (servo lag + lag of the control law),
                  see TrackerConfig.prediction_horizon.

Common to all: the command is rate-limited to the joint speed limits (and
optionally an acceleration limit) and clamped to the joint ranges, so the
controller never asks for the impossible.  The servos are modelled as a
first-order lag (time constant servo_tau) behind the command, again limited
by the speed limits.  Secondary (null space) goals keep the posture near a
reference and, optionally, the image horizontal (wrist roll).

The controller may also be given a slightly wrong model of its own camera
(field of view scale, mounting tilt, assumed latency) to study robustness:
a real phone's field of view and mounting are never known exactly.
"""

from dataclasses import dataclass, field
import copy
import math

import numpy as np

from ik import coarse_candidates, damped_pseudo_inverse, solve_pointing
from kinematics import rpy_to_matrix, transform
from perception import FACE_WIDTH, FaceEstimator

STRATEGIES = ("ik", "jacobian", "predictive")
PERCEPTIONS = ("oracle", "camera")


@dataclass
class TrackerConfig:
    strategy: str = "jacobian"
    dt: float = 1.0 / 30.0          # control period [s]
    servo_tau: float = 0.05         # first-order servo lag [s]; 0 = ideal servos
    tau_model: float = None         # the servo lag the CONTROLLER believes [s]; None = it knows servo_tau
    max_velocity: float = None      # joint speed limit [rad/s]; None = robot file
    max_accel: float = None         # joint acceleration limit of the command [rad/s^2]; None = off
    kappa: float = 0.5              # fraction of the pointing error removed per period
    gain: float = None              # K of the resolved-rate law [1/s]; None: K = kappa / dt
    k_null: float = 0.5             # pull towards q_ref in the null space [1/s]
    k_level: float = 2.0            # keep the image horizontal (0 = off)
    lead: float = 0.0               # predictive: extra horizon in periods
    velocity_filter: float = 0.5    # oracle: low-pass factor of the face velocity estimate
    position_filter: float = 1.0    # oracle: alpha of the position estimate (1 = raw measurement)
    noise_std: float = 0.0          # oracle: measurement noise of the face position [m]
    dropout: float = 0.0            # oracle: probability that a period has no measurement
    ik_iterations: int = 10         # "ik": iterations per period
    acquire_deg: float = 45.0       # oracle: above this pointing error use the global IK
    seed: int = 0
    # ---- camera perception -------------------------------------------------
    perception: str = "oracle"
    camera_fps: float = 18.0        # frames per second of the phone camera
    latency: float = 0.3            # frame taken -> detection available [s]
    pixel_noise: float = 0.0        # detector noise on the face centre [px]
    size_noise: float = 0.0         # relative noise on the apparent face width
    detect_prob: float = 1.0        # probability that a face inside the image is detected
    face_width: float = FACE_WIDTH  # assumed real face width [m] (distance from the apparent width)
    velocity_window: float = 0.3    # least-squares window of the velocity estimate [s]
    estimator_order: int = 1        # 1: constant-velocity extrapolation, 2: constant acceleration
    compensate_latency: bool = True # extrapolate the estimate over the detection age
    coast: float = 1.2              # keep moving along the last velocity for this long after losing the face [s]
    lost_after: float = 2.0         # no detection for this long -> face lost (hold / scan)
    lost_confirm: float = 0.4       # estimate inside the image but no detection for this long -> lost
    scan: bool = True               # sweep the shoulder pan when the face has never been seen or is lost
    scan_after: float = 1.0         # seconds without a face before the sweep starts
    scan_speed: float = 0.8         # sweep speed [rad/s]
    scan_amplitude: float = 1.6     # final sweep +-amplitude [rad] about the pan where the face was lost
    scan_growth: float = 0.35       # the sweep amplitude grows by this much at every reversal [rad]
    scan_levels: tuple = (0.0, -0.5, 0.5)   # shoulder-lift angles cycled at every reversal (raster: 0, up, down)
    deadband_deg: float = 0.0       # no correction while the error is below this
    # ---- controller model errors (robustness studies) ---------------------
    fov_scale: float = 1.0          # the controller believes hfov, vfov are this factor larger
    mount_error_deg: float = 0.0    # the controller's camera model is tilted by this about the image x axis
    latency_error: float = 0.0      # the controller believes detections are this much older (+) / younger (-)

    def __post_init__(self):
        numbers = {k: v for k, v in vars(self).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        bad = [k for k, v in numbers.items() if not math.isfinite(v)]
        if bad:
            raise ValueError(f"{', '.join(bad)} must be finite")
        negative = [k for k in ("coast", "lost_after", "lost_confirm", "scan_after", "scan_speed", "deadband_deg",
                                "k_null", "k_level") if numbers[k] < 0]
        if negative:
            raise ValueError(f"{', '.join(negative)} must be non-negative")
        if self.velocity_window <= 0 or self.face_width <= 0 or self.fov_scale <= 0 or self.ik_iterations < 1:
            raise ValueError("velocity_window, face_width and fov_scale must be positive, ik_iterations >= 1")
        if self.tau_model is not None and self.tau_model < 0:
            raise ValueError("tau_model must be non-negative or None")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}; choose from {STRATEGIES}")
        if self.perception not in PERCEPTIONS:
            raise ValueError(f"unknown perception {self.perception!r}; choose from {PERCEPTIONS}")
        if self.dt <= 0 or self.servo_tau < 0:
            raise ValueError("dt must be positive and servo_tau non-negative")
        if self.gain is None:
            self.gain = self.kappa / self.dt
        if not 0 < self.gain * self.dt <= 2:
            raise ValueError("gain * dt must lie in (0, 2] for a stable discrete loop")
        if self.camera_fps <= 0 or self.latency < 0 or not 0 <= self.detect_prob <= 1:
            raise ValueError("camera_fps > 0, latency >= 0 and 0 <= detect_prob <= 1 required")
        if self.max_accel is not None and self.max_accel <= 0:
            raise ValueError("max_accel must be positive or None")
        if self.max_velocity is not None and self.max_velocity <= 0:
            raise ValueError("max_velocity must be positive or None")
        if min(self.noise_std, self.pixel_noise, self.size_noise) < 0 or not 0 <= self.dropout <= 1:
            raise ValueError("noise levels must be non-negative and 0 <= dropout <= 1")

    @property
    def prediction_horizon(self):
        """How far ahead the predictive strategy aims: the servo lag, the lag
        of the proportional law itself and `lead` extra periods.  A law that
        removes a fraction kappa of the error per period, behind a target
        moving at rate w, settles at the error e = e (1 - kappa) + w dt,
        i.e. e = w dt / kappa: it lags dt / kappa (one period when kappa = 1,
        since the command acts only during the next period)."""
        k = self.gain * self.dt
        tau = self.servo_tau if self.tau_model is None else self.tau_model
        return tau + self.dt * (1.0 / k + self.lead)


# settings and observations noted at the tracking experiment with the real SO-101 + iPhone (2026-11-03);
# of these, the logs in data/real_sessions confirm only the logging rate and the servo lag (real_log_stats.py):
# 45 deg/s, 250 deg/s^2, ~18 fps, 0.3 s camera-to-command latency, ~10 % missed detections.
# servo_tau: 0.08 s was assumed at first; the PINN identification on three logged sessions
# (pinn_servo.py, results/pinn_servo_summary.txt) gives 0.18-0.24 s, mean 0.20 s
REAL = dict(max_velocity=math.radians(45), max_accel=math.radians(250), camera_fps=18.0, latency=0.3,
            pixel_noise=8.0, size_noise=0.03, detect_prob=0.9, servo_tau=0.20)

ACQUIRE_STEPS = 4       # oracle acquisition: IK iterations per control period
ACQUIRE_SCAN = 20       # oracle acquisition: coarse-scan postures evaluated per control period


@dataclass
class TrackerState:
    q_cmd: np.ndarray               # last command
    q_act: np.ndarray               # actual servo position
    face_est: np.ndarray = None     # last face position estimate (oracle)
    face_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    last_meas: np.ndarray = None
    prev_step: np.ndarray = None    # last command increment (acceleration limit)


def controller_model(robot, fov_scale=1.0, mount_error_deg=0.0):
    """The robot model the controller works with: the true one unless a
    field-of-view or mounting error is requested."""
    if fov_scale == 1.0 and mount_error_deg == 0.0:
        return robot
    m = copy.deepcopy(robot)
    m.hfov, m.vfov = robot.hfov * fov_scale, robot.vfov * fov_scale
    m.fx = 0.5 * m.width / math.tan(0.5 * m.hfov)
    m.fy = 0.5 * m.height / math.tan(0.5 * m.vfov)
    tilt = transform(rpy_to_matrix(math.radians(mount_error_deg), 0.0, 0.0), [0, 0, 0])
    m.camera = robot.camera @ tilt
    return m


class Tracker:
    def __init__(self, robot, config, q0=None):
        self.robot = robot                                  # true kinematics (servo model, limits)
        self.cfg = config
        self.model = controller_model(robot, config.fov_scale, config.mount_error_deg)
        self.vmax = (np.full(robot.n, config.max_velocity) if config.max_velocity is not None
                     else robot.max_velocity.copy())
        self.q_ref = robot.mid()
        q0 = robot.clamp(robot.mid() if q0 is None else q0)
        self.state = TrackerState(q_cmd=q0.copy(), q_act=q0.copy(), prev_step=np.zeros(robot.n))
        self.rng = np.random.default_rng(config.seed)
        self.acquiring = False
        self.acq = None                                     # oracle acquisition in progress (acquisition_target)
        self.acq_candidates = None
        # the newest detection is normally about latency + one frame old; the velocity is faded only beyond that age
        fresh = max(0.0, config.latency + config.latency_error) + 1.0 / config.camera_fps
        self.estimator = FaceEstimator(self.model, config.face_width, config.velocity_window,
                                       config.coast, config.lost_after, config.estimator_order, fresh=fresh)
        self.scan_dir = 0.0                                 # chosen when the first sweep starts
        self.scan_level = 0
        self.scan_centre = 0.0
        self.scan_amp = 0.0
        self.scanning = False
        self.miss_time = 0.0
        self.task_saturated = np.zeros(robot.n, dtype=bool)
        self.t_last_face = None                             # camera mode: last time an estimate existed
        self.t = 0.0

    # ---- measurement model (oracle) -------------------------------------------
    def measure(self, face_true):
        """Face detector model: returns the measured position or None."""
        if self.cfg.dropout > 0 and self.rng.random() < self.cfg.dropout:
            return None
        meas = np.asarray(face_true, dtype=float)
        if self.cfg.noise_std > 0:
            meas = meas + self.rng.normal(0.0, self.cfg.noise_std, 3)
        return meas

    def update_estimate(self, meas):
        st, dt = self.state, self.cfg.dt
        if meas is None:
            if st.face_est is None:
                return None
            st.face_est = st.face_est + st.face_vel * dt       # coast on the last velocity
            return st.face_est
        if st.last_meas is not None:
            v = (meas - st.last_meas) / dt
            a = self.cfg.velocity_filter
            st.face_vel = a * v + (1 - a) * st.face_vel
        st.last_meas = meas
        ap = self.cfg.position_filter
        if ap >= 1.0 or st.face_est is None:
            st.face_est = meas
        else:
            # alpha-beta style: predict with the velocity, correct a fraction
            # alpha of the residual (trades lag against measurement noise)
            predicted = st.face_est + st.face_vel * dt
            st.face_est = predicted + ap * (meas - predicted)
        return st.face_est

    # ---- secondary objectives -----------------------------------------------
    def level_gradient(self, q, h=1e-5):
        """Gradient of c(q) = (image x axis . base z)^2: zero when the image
        is horizontal.  Finite differences, 2n camera poses."""
        def c(qq):
            _, R = self.model.camera_pose(qq)
            return R[2, 0] ** 2
        g = np.zeros(self.robot.n)
        for i in range(self.robot.n):
            d = np.zeros(self.robot.n)
            d[i] = h
            g[i] = (c(q + d) - c(q - d)) / (2 * h)
        return g

    def null_space_velocity(self, q):
        v = self.cfg.k_null * (self.q_ref - q)
        if self.cfg.k_level > 0:
            v = v - self.cfg.k_level * self.level_gradient(q)
        return v

    # ---- control laws -----------------------------------------------------
    def desired_velocity(self, q, target):
        """(task, null-space) joint velocities [rad/s]: the task part drives
        the camera towards the target, the null-space part serves the
        secondary goals without moving the image."""
        e = self.model.task_error(q, target)
        J = self.model.task_jacobian(q, target)
        J_pinv = damped_pseudo_inverse(J)
        N = np.eye(self.robot.n) - J_pinv @ J
        return J_pinv @ (-self.cfg.gain * e), N @ self.null_space_velocity(q)

    def limited_step(self, step_task, step_null=None):
        """Speed limits with the task first: the task step is shrunk
        *uniformly* (its direction, hence the pointing correction, is kept),
        then as much of the null-space step as still fits is added.
        Clipping joint by joint would bend the task direction whenever a
        slow servo saturates.  Returns (step, per-joint saturation flags)."""
        lim = self.vmax * self.cfg.dt
        over = np.abs(step_task) > lim + 1e-12
        scale = float(np.min(lim[over] / np.abs(step_task[over]))) if over.any() else 1.0
        step = step_task * scale
        if step_null is not None:
            room = np.where(step_null > 0, lim - step, -lim - step)
            nz = np.abs(step_null) > 1e-15
            alpha = float(np.min(room[nz] / step_null[nz])) if nz.any() else 1.0
            step = step + max(0.0, min(1.0, alpha)) * step_null
        return step, over

    def rate_limit(self, q_from, q_to, accel=False):
        """Limit the step q_to - q_from to the speed limits (and, for the
        command, the acceleration limit) and clamp to the joint ranges."""
        dt = self.cfg.dt
        step = np.clip(q_to - q_from, -self.vmax * dt, self.vmax * dt)
        saturated = np.abs(q_to - q_from) > self.vmax * dt + 1e-12
        if accel and self.cfg.max_accel is not None:
            a = self.cfg.max_accel * dt * dt
            step = np.clip(step, self.state.prev_step - a, self.state.prev_step + a)
            # brake before a joint end: the largest step s after which the joint can still stop at
            # the limit while slowing down by `a` per period, s + s^2 / (2 a) <= distance to the limit
            # (if s satisfies it, so does s - a one period later: the two clips never conflict)
            room_down = a * (np.sqrt(1.0 + 2.0 * np.maximum(q_from - self.robot.lower, 0.0) / a) - 1.0)
            room_up = a * (np.sqrt(1.0 + 2.0 * np.maximum(self.robot.upper - q_from, 0.0) / a) - 1.0)
            step = np.clip(step, -room_down, room_up)
        return self.robot.clamp(q_from + step), saturated

    def target_command(self, face_est, face_vel):
        """Joint command that moves towards `face_est` (moving at face_vel)
        with the configured strategy, before the rate limit."""
        st, cfg = self.state, self.cfg
        if cfg.strategy == "ik":
            q_ik = solve_pointing(self.model, st.q_cmd, face_est, q_ref=self.q_ref, max_iter=cfg.ik_iterations,
                                  restarts=False).q      # the face is near the view: no global restart needed
            step, self.task_saturated = self.limited_step(q_ik - st.q_cmd)
            return st.q_cmd + step
        target = face_est
        if cfg.strategy == "predictive":
            target = face_est + face_vel * cfg.prediction_horizon
        v_task, v_null = self.desired_velocity(st.q_cmd, target)
        step, self.task_saturated = self.limited_step(v_task * cfg.dt, v_null * cfg.dt)
        return st.q_cmd + step

    def command(self, face_est):
        """Oracle mode: next joint command for the estimated face position.

        Acquisition: when the face is far outside the view (pointing error
        above acquire_deg) the local control laws may stall against the joint
        limits, so the command heads for a global IK solution instead.  Once
        the face is roughly in view the chosen strategy takes over."""
        st, cfg = self.state, self.cfg
        acquiring = math.degrees(self.model.pointing_error(st.q_cmd, face_est)) > cfg.acquire_deg
        if acquiring:
            target_q = self.acquisition_target(face_est)
        else:
            self.acq = None
            target_q = self.target_command(face_est, st.face_vel)
        self.acquiring = acquiring
        return self.finish_command(target_q)

    def acquisition_target(self, face):
        """Global IK spread over the control periods.  A complete solve with
        its restart costs about ten periods of computation, and the arm cannot
        follow faster than its speed limit anyway.  So a stored iterate takes
        ACQUIRE_STEPS local steps towards the face per period; when it stalls
        short of the face, ACQUIRE_SCAN postures of the coarse scan are
        evaluated per period and the iteration restarts from the best one
        (the stalled posture is kept as the fallback)."""
        a = self.acq
        if a is None:
            a = self.acq = dict(q=self.state.q_cmd.copy(), scan=None, scan_face=None, best=None, best_err=math.inf,
                                fallback=None)
        if a["scan"] is not None:
            if self.acq_candidates is None:
                self.acq_candidates = coarse_candidates(self.model)
            for q in self.acq_candidates[a["scan"]:a["scan"] + ACQUIRE_SCAN]:
                err = self.model.pointing_error(q, face)
                if err < a["best_err"]:
                    a["best"], a["best_err"] = q, err
            a["scan"] += ACQUIRE_SCAN
            if a["scan"] < len(self.acq_candidates):
                return a["q"]
            a["scan"], a["fallback"], a["q"] = None, a["q"], a["best"]
        res = solve_pointing(self.model, a["q"], face, q_ref=self.q_ref, max_iter=ACQUIRE_STEPS, restarts=False)
        stalled = not res.converged and np.linalg.norm(res.q - a["q"]) < 1e-6
        a["q"] = res.q
        if stalled:
            if a["scan_face"] is None or np.linalg.norm(face - a["scan_face"]) > 0.2:
                a["scan"], a["best"], a["best_err"], a["scan_face"] = 0, None, math.inf, np.array(face, dtype=float)
            elif a["fallback"] is not None and (self.model.pointing_error(a["fallback"], face)
                                                < self.model.pointing_error(res.q, face)):
                a["q"] = a["fallback"]
        return a["q"]

    def finish_command(self, target_q):
        q_cmd, saturated = self.rate_limit(self.state.q_cmd, target_q, accel=True)
        saturated = saturated | self.task_saturated
        self.task_saturated = np.zeros(self.robot.n, dtype=bool)
        self.state.prev_step = q_cmd - self.state.q_cmd
        return q_cmd, saturated

    # ---- camera mode ------------------------------------------------------------
    def scan_command(self, t):
        """No face: hold, or search for it.  The search is a sweep of the
        shoulder pan about the direction where the face was lost, growing
        by scan_growth at every reversal up to scan_amplitude, while the
        shoulder lift cycles through scan_levels (a raster that eventually
        covers the whole reachable space).  The other joints drift to the
        reference posture."""
        st, cfg, robot = self.state, self.cfg, self.robot
        since = t - (self.t_last_face if self.t_last_face is not None else 0.0)
        target = st.q_cmd.copy()                           # hold still while waiting for a face
        self.scanning = cfg.scan and since >= cfg.scan_after
        if self.scanning:
            target = st.q_cmd + cfg.k_null * (self.q_ref - st.q_cmd) * cfg.dt
            lo, hi = robot.lower[0] + 0.05, robot.upper[0] - 0.05
            if self.scan_dir == 0.0:
                # first sweep towards the side the face was last seen on
                # (the image x axis of the last detection), else towards +pan
                # never seen a face: sweep the whole range at once; lost it:
                # start small around where it was and grow
                first = self.estimator.n_detections == 0
                self.scan_centre = 0.0 if first else st.q_cmd[0]
                self.scan_amp = cfg.scan_amplitude if first else cfg.scan_growth
                self.scan_level = 0
                last = self.estimator.samples[-1][1] if self.estimator.samples else None
                self.scan_dir = 1.0
                if last is not None:
                    side = self.model.view_angles(st.q_cmd, last)[0]
                    pan_sign = np.sign(self.model.task_jacobian(st.q_cmd, last)[0, 0] * side)
                    if pan_sign != 0:
                        self.scan_dir = -float(pan_sign)
            pan = st.q_cmd[0] + self.scan_dir * cfg.scan_speed * cfg.dt
            edge = self.scan_centre + self.scan_dir * self.scan_amp
            edge = min(max(edge, lo), hi)
            if (self.scan_dir > 0 and pan >= edge) or (self.scan_dir < 0 and pan <= edge):
                pan = edge
                self.scan_dir = -self.scan_dir
                self.scan_amp = min(cfg.scan_amplitude, self.scan_amp + cfg.scan_growth)
                self.scan_level = (self.scan_level + 1) % len(cfg.scan_levels)   # next row of the raster
            target[0] = pan
            target[1] = st.q_cmd[1] + 0.5 * (cfg.scan_levels[self.scan_level] - st.q_cmd[1])
        return target

    def step_camera(self, detections, t):
        """Advance one control period in camera mode.  `detections` are the
        Detection objects delivered by the camera during this period."""
        st, cfg = self.state, self.cfg
        self.t = t
        est = self.estimator
        est.record_pose(t, st.q_act)                       # the servos report their position
        for d in detections:
            if cfg.latency_error:
                d = copy.copy(d)
                d.t_capture -= cfg.latency_error
            est.add(d)
        e = est.estimate(t)
        if e is not None:
            # "should see it but don't": the estimate lies inside the current
            # image, yet no detection has arrived for several frame periods
            # beyond the latency -> the estimate is wrong, treat the face as lost
            stale = e[2] > max(0.0, cfg.latency + cfg.latency_error) + 2.0 / cfg.camera_fps
            if stale and self.model.in_view(st.q_act, e[0]):
                self.miss_time += cfg.dt
            else:
                self.miss_time = 0.0
            if self.miss_time > cfg.lost_confirm:
                est.last_seen, e = None, None
                est.samples.clear()
        face_est, face_vel = None, np.zeros(3)
        if e is not None:
            p, v, age = e
            if not cfg.compensate_latency:
                p = est.samples[-1][1]
            face_est, face_vel = p, v
            self.t_last_face = t
            self.scanning = False
            self.scan_dir = 0.0
            err = math.degrees(self.model.pointing_error(st.q_cmd, face_est))
            if err < cfg.deadband_deg and np.linalg.norm(face_vel) < 1e-3:
                target_q = st.q_cmd.copy()
            else:
                target_q = self.target_command(face_est, face_vel)
        else:
            target_q = self.scan_command(t)
        self.acquiring = False
        q_cmd, saturated = self.finish_command(target_q)
        q_act = self.servo(q_cmd)
        st.q_cmd, st.q_act = q_cmd, q_act
        at_limit = (q_cmd <= self.robot.lower + 1e-9) | (q_cmd >= self.robot.upper - 1e-9)
        return dict(q_cmd=q_cmd.copy(), q_act=q_act.copy(), measured=len(detections) > 0,
                    face_est=None if face_est is None else face_est.copy(), face_vel=face_vel.copy(),
                    saturated=saturated, at_limit=at_limit, acquiring=self.scanning,
                    lost=face_est is None, age=None if e is None else e[2])

    # ---- servo model --------------------------------------------------------
    def servo(self, q_cmd):
        """First-order lag towards the command, limited by the joint speeds."""
        st, cfg = self.state, self.cfg
        if cfg.servo_tau <= 0:
            target = q_cmd
        else:
            alpha = 1.0 - np.exp(-cfg.dt / cfg.servo_tau)
            target = st.q_act + alpha * (q_cmd - st.q_act)
        q_act, _ = self.rate_limit(st.q_act, target)
        return q_act

    # ---- one period (oracle) ------------------------------------------------
    def step(self, face_true):
        """Advance one control period with the true face position (oracle
        perception).  Returns a dict with the command, the actual joint
        position, the measurement, and diagnostic flags."""
        meas = self.measure(face_true)
        est = self.update_estimate(meas)
        st = self.state
        self.t += self.cfg.dt
        if est is None:
            q_cmd, saturated = self.finish_command(st.q_cmd.copy())
        else:
            q_cmd, saturated = self.command(est)
        q_act = self.servo(q_cmd)
        st.q_cmd, st.q_act = q_cmd, q_act
        at_limit = (q_cmd <= self.robot.lower + 1e-9) | (q_cmd >= self.robot.upper - 1e-9)
        return dict(q_cmd=q_cmd.copy(), q_act=q_act.copy(), measured=meas is not None,
                    face_est=None if est is None else est.copy(), face_vel=st.face_vel.copy(),
                    saturated=saturated, at_limit=at_limit, acquiring=self.acquiring,
                    lost=est is None, age=0.0)
