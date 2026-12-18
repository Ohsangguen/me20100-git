/* face_tracker engine - JavaScript port of kinematics.py, ik.py, perception.py,
   tracker.py and trajectories.py.  Same formulas, same constants, same
   iteration order, so a deterministic run gives the same numbers as the
   Python program (tests/test_web_engine.py checks this with node).  Only the
   random number generator differs (numpy Generator vs. mulberry32), so noisy
   cases agree statistically, not number for number.

   Usage in a browser:   <script src="engine.js"></script>  -> window.FaceTracker
   Usage in node:        const FT = require("./engine.js");
*/
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.FaceTracker = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // data/so101.json (extracted from the official SO-101 URDF by extract_urdf.py)
  const ROBOT_DATA = {
    robot: "so101_new_calib",
    joints: [
      { name: "shoulder_pan", xyz: [0.0388353, -8.97657e-09, 0.0624], rpy: [3.14159, 4.18253e-17, -3.14159],
        axis: [0, 0, 1], lower: -1.91986, upper: 1.91986, max_velocity: 3.0 },
      { name: "shoulder_lift", xyz: [-0.0303992, -0.0182778, -0.0542], rpy: [-1.5708, -1.5708, 0.0],
        axis: [0, 0, 1], lower: -1.74533, upper: 1.74533, max_velocity: 3.0 },
      { name: "elbow_flex", xyz: [-0.11257, -0.028, 1.73763e-16], rpy: [-3.63608e-16, 8.74301e-16, 1.5708],
        axis: [0, 0, 1], lower: -1.69, upper: 1.69, max_velocity: 3.0 },
      { name: "wrist_flex", xyz: [-0.1349, 0.0052, 3.62355e-17], rpy: [4.02456e-15, 8.67362e-16, -1.5708],
        axis: [0, 0, 1], lower: -1.65806, upper: 1.65806, max_velocity: 3.0 },
      { name: "wrist_roll", xyz: [5.55112e-17, -0.0611, 0.0181], rpy: [1.5708, 0.0486795, 3.14159],
        axis: [0, 0, 1], lower: -2.74385, upper: 2.84121, max_velocity: 3.0 },
    ],
    tool: { xyz: [-0.0079, -0.000218121, -0.0981274], rpy: [0.0, 3.14159, 0.0] },
    camera: { xyz: [0.0, 0.0, 0.02], rpy: [0.0, 0.0, 0.0], hfov_deg: 70.0, vfov_deg: 55.0, width: 1920, height: 1080 },
  };
  const FACE_WIDTH = 0.16;
  const DEG = 180 / Math.PI;

  // ------------------------------------------------------------------ linear algebra
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.hypot(a[0], a[1], a[2]);
  const normN = (a) => Math.sqrt(a.reduce((s, x) => s + x * x, 0));
  const eye3 = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

  function mul3(A, B) {
    const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    return C;
  }
  const tr3 = (A) => [[A[0][0], A[1][0], A[2][0]], [A[0][1], A[1][1], A[2][1]], [A[0][2], A[1][2], A[2][2]]];
  const mv3 = (A, v) => [dot(A[0], v), dot(A[1], v), dot(A[2], v)];
  const transform = (R, p) => [[R[0][0], R[0][1], R[0][2], p[0]], [R[1][0], R[1][1], R[1][2], p[1]],
    [R[2][0], R[2][1], R[2][2], p[2]], [0, 0, 0, 1]];
  const eye4 = () => transform(eye3(), [0, 0, 0]);
  function mul4(A, B) {
    const C = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++)
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] + A[i][3] * B[3][j];
    return C;
  }
  const rotOf = (T) => [[T[0][0], T[0][1], T[0][2]], [T[1][0], T[1][1], T[1][2]], [T[2][0], T[2][1], T[2][2]]];
  const posOf = (T) => [T[0][3], T[1][3], T[2][3]];

  /** URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll). */
  function rpyToMatrix(roll, pitch, yaw) {
    const cr = Math.cos(roll), sr = Math.sin(roll), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const rx = [[1, 0, 0], [0, cr, -sr], [0, sr, cr]];
    const ry = [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]];
    const rz = [[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]];
    return mul3(mul3(rz, ry), rx);
  }

  /** Rodrigues' formula: rotation of `angle` about the unit vector `axis`. */
  function axisAngleToMatrix(axis, angle) {
    const n = norm(axis);
    const k = [axis[0] / n, axis[1] / n, axis[2] / n];
    const kx = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]];
    const kx2 = mul3(kx, kx);
    const s = Math.sin(angle), c = 1 - Math.cos(angle);
    const R = eye3();
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) R[i][j] += s * kx[i][j] + c * kx2[i][j];
    return R;
  }

  function linspace(a, b, n) {
    const out = [];
    for (let i = 0; i < n; i++) out.push(n === 1 ? a : a + (b - a) * i / (n - 1));
    return out;
  }

  /** Solve the 3x3 system A x = b (Gaussian elimination with pivoting). */
  function solve3(A, b) {
    const M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < 3; c++) {
      let p = c;
      for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < 3; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
      }
    }
    return [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
  }

  // ------------------------------------------------------------------ random numbers
  /** Seeded generator (mulberry32) with the numpy Generator methods used by the Python code. */
  function makeRng(seed) {
    let a = (seed >>> 0) || 0x9e3779b9;
    const random = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    return {
      random,
      uniform: (lo, hi) => lo + (hi - lo) * random(),
      normal: (mu, sigma) => {
        let u = 0;
        while (u === 0) u = random();
        return mu + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
      },
      choice: (arr) => arr[Math.floor(random() * arr.length)],
    };
  }

  // ------------------------------------------------------------------ robot model
  class Robot {
    constructor(data = ROBOT_DATA) {
      this.name = data.robot;
      this.jointNames = data.joints.map((j) => j.name);
      this.n = data.joints.length;
      this.origins = data.joints.map((j) => transform(rpyToMatrix(...j.rpy), j.xyz));
      this.axes = data.joints.map((j) => j.axis.slice());
      this.lower = data.joints.map((j) => j.lower);
      this.upper = data.joints.map((j) => j.upper);
      this.maxVelocity = data.joints.map((j) => j.max_velocity);
      this.tool = transform(rpyToMatrix(...data.tool.rpy), data.tool.xyz);
      this.camera = transform(rpyToMatrix(...data.camera.rpy), data.camera.xyz);
      this.setFov(data.camera.hfov_deg * Math.PI / 180, data.camera.vfov_deg * Math.PI / 180, data.camera.width, data.camera.height);
    }

    setFov(hfov, vfov, width, height) {
      this.hfov = hfov; this.vfov = vfov;
      this.width = width; this.height = height;
      this.fx = 0.5 * this.width / Math.tan(0.5 * this.hfov);
      this.fy = 0.5 * this.height / Math.tan(0.5 * this.vfov);
    }

    /** A copy of this model with a field-of-view scale and a camera mounting tilt (controller model errors). */
    perturbed(fovScale = 1.0, mountErrorDeg = 0.0) {
      if (fovScale === 1.0 && mountErrorDeg === 0.0) return this;
      const m = Object.create(Robot.prototype);
      Object.assign(m, this);
      m.setFov(this.hfov * fovScale, this.vfov * fovScale, this.width, this.height);
      m.camera = mul4(this.camera, transform(rpyToMatrix(mountErrorDeg / DEG, 0, 0), [0, 0, 0]));
      return m;
    }

    /** Joint frames (after their rotation), tool frame, camera frame; base frame. */
    frames(q) {
      if (q.length !== this.n) throw new Error(`expected ${this.n} joint angles, got ${q.length}`);
      let T = eye4();
      const joints = [];
      for (let i = 0; i < this.n; i++) {
        T = mul4(mul4(T, this.origins[i]), transform(axisAngleToMatrix(this.axes[i], q[i]), [0, 0, 0]));
        joints.push(T);
      }
      const tool = mul4(T, this.tool);
      const camera = mul4(tool, this.camera);
      return { joints, tool, camera };
    }

    cameraPose(q) {
      const cam = this.frames(q).camera;
      return { p: posOf(cam), R: rotOf(cam) };
    }

    jointAxesAndOrigins(q, fr) {
      const joints = (fr || this.frames(q)).joints;
      return { zs: joints.map((T, i) => mv3(rotOf(T), this.axes[i])), os: joints.map(posOf) };
    }

    /** Geometric Jacobian (6 x n) of the camera frame. */
    jacobian(q) {
      const fr = this.frames(q);
      const { zs, os } = this.jointAxesAndOrigins(q, fr);
      const pCam = posOf(fr.camera);
      const J = [[], [], [], [], [], []];
      for (let i = 0; i < this.n; i++) {
        const jv = cross(zs[i], sub(pCam, os[i]));
        J[0][i] = jv[0]; J[1][i] = jv[1]; J[2][i] = jv[2];
        J[3][i] = zs[i][0]; J[4][i] = zs[i][1]; J[5][i] = zs[i][2];
      }
      return J;
    }

    clamp(q) { return q.map((v, i) => Math.min(Math.max(v, this.lower[i]), this.upper[i])); }
    insideLimits(q, tol = 1e-9) { return q.every((v, i) => v >= this.lower[i] - tol && v <= this.upper[i] + tol); }
    mid() { return this.lower.map((lo, i) => 0.5 * (lo + this.upper[i])); }

    toCamera(q, point) {
      const { p, R } = this.cameraPose(q);
      return mv3(tr3(R), sub(point, p));
    }
    viewAngles(q, point) {
      const [X, Y, Z] = this.toCamera(q, point);
      return [Math.atan2(X, Z), Math.atan2(Y, Z)];
    }
    pixel(q, point) {
      const [X, Y, Z] = this.toCamera(q, point);
      if (Z <= 0) return null;
      return [0.5 * this.width + this.fx * X / Z, 0.5 * this.height + this.fy * Y / Z];
    }
    inView(q, point) {
      const [X, Y, Z] = this.toCamera(q, point);
      const yaw = Math.atan2(X, Z), pitch = Math.atan2(Y, Z);
      return Z > 0 && Math.abs(yaw) <= 0.5 * this.hfov && Math.abs(pitch) <= 0.5 * this.vfov;
    }
    /** Angle between the optical axis and the direction to the point [rad]. */
    pointingError(q, point) {
      const f = this.toCamera(q, point);
      return Math.atan2(Math.hypot(f[0], f[1]), f[2]);
    }

    taskError(q, point) {
      const [X, Y, Z] = this.toCamera(q, point);
      return [Math.atan2(X, Z), Math.atan2(Y, Z)];
    }

    /** Analytic d[yaw, pitch]/dq (2 x n): df/dq_i = -R^T (z_i x r + J_v,i). */
    taskJacobian(q, point) {
      const fr = this.frames(q);
      const pCam = posOf(fr.camera), R = rotOf(fr.camera), Rt = tr3(R);
      const r = sub(point, pCam);
      const [X, Y, Z] = mv3(Rt, r);
      const { zs, os } = this.jointAxesAndOrigins(q, fr);
      const out = [new Array(this.n), new Array(this.n)];
      for (let i = 0; i < this.n; i++) {
        const jv = cross(zs[i], sub(pCam, os[i]));
        const df = mv3(Rt, scale(add(cross(zs[i], r), jv), -1));
        out[0][i] = (Z * df[0] - X * df[2]) / (X * X + Z * Z);
        out[1][i] = (Z * df[1] - Y * df[2]) / (Y * Y + Z * Z);
      }
      return out;
    }

    numericTaskJacobian(q, point, h = 1e-6) {
      const out = [new Array(this.n), new Array(this.n)];
      for (let i = 0; i < this.n; i++) {
        const qp = q.slice(), qm = q.slice();
        qp[i] += h; qm[i] -= h;
        const ep = this.taskError(qp, point), em = this.taskError(qm, point);
        out[0][i] = (ep[0] - em[0]) / (2 * h);
        out[1][i] = (ep[1] - em[1]) / (2 * h);
      }
      return out;
    }
  }

  // ------------------------------------------------------------------ inverse kinematics
  /** J^T (J J^T + lambda^2 I)^-1 for the 2 x n task Jacobian, lambda raised near singularities. */
  function dampedPseudoInverse(J, damping = 0.02, sigmaMin = 0.05) {
    const J0 = J[0], J1 = J[1], n = J0.length;
    let a = 0, b = 0, c = 0;
    for (let i = 0; i < n; i++) { a += J0[i] * J0[i]; b += J0[i] * J1[i]; c += J1[i] * J1[i]; }
    const mean = 0.5 * (a + c), disc = Math.sqrt(0.25 * (a - c) * (a - c) + b * b);
    const sMin = Math.sqrt(Math.max(mean - disc, 0));
    let lam = damping;
    if (sMin < sigmaMin) lam = Math.max(lam, sigmaMin * (1 - sMin / sigmaMin));
    const m00 = a + lam * lam, m11 = c + lam * lam, det = m00 * m11 - b * b;
    const i00 = m11 / det, i01 = -b / det, i11 = m00 / det;
    const Jp = new Array(n);
    for (let i = 0; i < n; i++) Jp[i] = [J0[i] * i00 + J1[i] * i01, J0[i] * i01 + J1[i] * i11];
    return { Jp, sMin, lam };
  }

  function ikStep(robot, q, point, opts = {}) {
    const { qRef = null, kNull = 0.3, damping = 0.02, sigmaMin = 0.05, maxStep = 0.3 } = opts;
    const e = robot.taskError(q, point);
    const J = robot.taskJacobian(q, point);
    const { Jp } = dampedPseudoInverse(J, damping, sigmaMin);
    const n = robot.n;
    const dq = new Array(n);
    for (let i = 0; i < n; i++) dq[i] = -(Jp[i][0] * e[0] + Jp[i][1] * e[1]);
    if (qRef && kNull > 0) {
      const u = qRef.map((v, j) => kNull * (v - q[j]));
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += ((i === j ? 1 : 0) - (Jp[i][0] * J[0][j] + Jp[i][1] * J[1][j])) * u[j];
        dq[i] += s;
      }
    }
    const nrm = normN(dq);
    if (nrm > maxStep) for (let i = 0; i < n; i++) dq[i] *= maxStep / nrm;
    return { q: robot.clamp(q.map((v, i) => v + dq[i])), e };
  }

  /** Coarse scan of shoulder pan / lift: a starting posture that cannot get stuck. */
  function coarseStart(robot, point, nPan = 24, nLift = 5) {
    let best = null, bestErr = null;
    for (const q of coarseCandidates(robot, nPan, nLift)) {
      const err = robot.pointingError(q, point);
      if (bestErr === null || err < bestErr) { best = q; bestErr = err; }
    }
    return best;
  }

  /** The postures scanned by coarseStart (the tracker scans a few of them per control period). */
  function coarseCandidates(robot, nPan = 24, nLift = 5) {
    const out = [];
    const q = robot.mid();
    for (const pan of linspace(robot.lower[0], robot.upper[0], nPan)) {
      for (const lift of linspace(robot.lower[1] * 0.6, robot.upper[1] * 0.6, nLift)) {
        q[0] = pan; q[1] = lift;
        out.push(q.slice());
      }
    }
    return out;
  }

  function solveLocal(robot, q0, point, qRef, tol, maxIter, stepOpts) {
    let q = robot.clamp(q0);
    qRef = qRef || robot.mid();
    let it = 0;
    let e = robot.taskError(q, point);
    for (it = 1; it <= maxIter; it++) {
      const r = ikStep(robot, q, point, { ...stepOpts, qRef });
      e = r.e;
      if (normN(e) <= tol) break;
      if (normN(r.q.map((v, i) => v - q[i])) < 1e-10) { q = r.q; break; }
      q = r.q;
    }
    if (it > maxIter) it = maxIter;
    e = robot.taskError(q, point);
    const en = normN(e);
    const atLimit = q.map((v, i) => v <= robot.lower[i] + 1e-9 || v >= robot.upper[i] - 1e-9);
    return { q, error: e, errorNorm: en, iterations: it, converged: en <= tol, atLimit };
  }

  /** Damped-least-squares IK with a global restart from coarseStart when the local solve stalls. */
  function solvePointing(robot, q0, point, opts = {}) {
    const { qRef = null, tol = 1e-3, maxIter = 50, restarts = true, ...stepOpts } = opts;
    const res = solveLocal(robot, q0, point, qRef, tol, maxIter, stepOpts);
    if (res.converged || !restarts) return res;
    const alt = solveLocal(robot, coarseStart(robot, point), point, qRef, tol, maxIter, stepOpts);
    return alt.errorNorm < res.errorNorm ? alt : res;
  }

  // ------------------------------------------------------------------ perception (camera mode)
  /** World side: the face detector on the phone.  Frames every 1/fps s, detection
      delivered `latency` later, only for faces inside the image. */
  class CameraModel {
    constructor(robot, opts = {}) {
      const { fps = 18, latency = 0.3, pixelNoise = 0, sizeNoise = 0, detectProb = 1, faceWidth = FACE_WIDTH, seed = 0 } = opts;
      if (!(fps > 0) || latency < 0 || !(detectProb >= 0 && detectProb <= 1)) throw new Error("bad camera parameters");
      this.robot = robot; this.fps = fps; this.latency = latency;
      this.pixelNoise = pixelNoise; this.sizeNoise = sizeNoise; this.detectProb = detectProb; this.faceWidth = faceWidth;
      this.rng = makeRng(seed);
      this.nextFrame = 0; this.pending = []; this.frames = 0; this.detections = 0;
    }
    capture(t, qAct, faceTrue) {
      if (t + 1e-9 < this.nextFrame) return null;
      this.nextFrame += 1 / this.fps;
      while (this.nextFrame <= t + 1e-9) this.nextFrame += 1 / this.fps;
      this.frames += 1;
      const [X, Y, Z] = this.robot.toCamera(qAct, faceTrue);
      if (!this.robot.inView(qAct, faceTrue)) return null;
      if (this.robot.fx * this.faceWidth / Z < MIN_FACE_PX) return null;
      if (this.detectProb < 1 && this.rng.random() > this.detectProb) return null;
      let u = 0.5 * this.robot.width + this.robot.fx * X / Z;
      let v = 0.5 * this.robot.height + this.robot.fy * Y / Z;
      let w = this.robot.fx * this.faceWidth / Z;
      if (this.pixelNoise > 0) { u += this.rng.normal(0, this.pixelNoise); v += this.rng.normal(0, this.pixelNoise); }
      if (this.sizeNoise > 0) w *= 1 + this.rng.normal(0, this.sizeNoise);
      const det = { tCapture: t, u, v, widthPx: w };
      this.pending.push(det);
      this.detections += 1;
      return det;
    }
    deliver(t) {
      const due = this.pending.filter((d) => d.tCapture + this.latency <= t + 1e-9);
      this.pending = this.pending.filter((d) => d.tCapture + this.latency > t + 1e-9);
      return due;
    }
  }

  /** Controller side: 3-D reconstruction from detections with the pose at the capture time,
      least-squares velocity, extrapolation over the detection age, coast / hold / lost. */
  class FaceEstimator {
    constructor(robot, opts = {}) {
      const { faceWidth = FACE_WIDTH, velocityWindow = 0.3, coast = 1.2, lostAfter = 2.0, order = 1, history = 3.0, fresh = 0 } = opts;
      this.fresh = fresh;
      this.robot = robot; this.faceWidth = faceWidth;
      this.velocityWindow = velocityWindow; this.coast = coast; this.lostAfter = lostAfter; this.order = order; this.history = history;
      this.poses = []; this.samples = []; this.lastSeen = null; this.velocity = [0, 0, 0]; this.accel = [0, 0, 0]; this.nDetections = 0;
    }
    recordPose(t, qAct) {
      this.poses.push([t, qAct.slice()]);
      while (this.poses.length && t - this.poses[0][0] > this.history) this.poses.shift();
    }
    poseAt(t) {
      const P = this.poses;
      if (!P.length) throw new Error("no joint readings recorded yet");
      let i = 0;
      while (i < P.length && P[i][0] < t) i++;                       // first reading at or after t
      if (i < P.length && Math.abs(P[i][0] - t) < 1e-9) return P[i][1];
      if (i > 0 && Math.abs(P[i - 1][0] - t) < 1e-9) return P[i - 1][1];
      if (i === 0) return P[0][1];
      if (i === P.length) return P[P.length - 1][1];
      const [t0, q0] = P[i - 1], [t1, q1] = P[i];
      const w = (t - t0) / (t1 - t0);
      return q0.map((v, k) => v + w * (q1[k] - v));
    }
    add(det) {
      const q = this.poseAt(det.tCapture);
      const { p: pCam, R } = this.robot.cameraPose(q);
      const Z = this.robot.fx * this.faceWidth / det.widthPx;
      const d = [(det.u - 0.5 * this.robot.width) / this.robot.fx, (det.v - 0.5 * this.robot.height) / this.robot.fy, 1];
      const p = add(pCam, mv3(R, scale(d, Z)));
      this.samples.push([det.tCapture, p]);
      this.lastSeen = det.tCapture;
      this.nDetections += 1;
      while (this.samples.length && det.tCapture - this.samples[0][0] > this.velocityWindow) this.samples.shift();
      const m = this.fitMotion();
      this.velocity = m[0]; this.accel = m[1];
      return p;
    }
    fitMotion() {
      const n = this.samples.length;
      if (n < 3 || this.samples[n - 1][0] - this.samples[0][0] < 0.12) return [[0, 0, 0], [0, 0, 0]];
      const tl = this.samples[n - 1][0];
      const t = this.samples.map((s) => s[0] - tl);
      const P = this.samples.map((s) => s[1]);
      if (this.order >= 2 && n >= 6) {
        // normal equations of P = c0 + c1 t + c2 t^2/2
        const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        const B = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        for (let k = 0; k < n; k++) {
          const row = [1, t[k], 0.5 * t[k] * t[k]];
          for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) A[i][j] += row[i] * row[j];
            for (let c = 0; c < 3; c++) B[i][c] += row[i] * P[k][c];
          }
        }
        const v = [0, 0, 0], a = [0, 0, 0];
        for (let c = 0; c < 3; c++) {
          const sol = solve3(A, [B[0][c], B[1][c], B[2][c]]);
          v[c] = sol[1]; a[c] = sol[2];
        }
        return [v, a];
      }
      const tm = t.reduce((s, x) => s + x, 0) / n;
      const pm = [0, 0, 0];
      for (const p of P) for (let c = 0; c < 3; c++) pm[c] += p[c] / n;
      let tt = 0;
      const v = [0, 0, 0];
      for (let k = 0; k < n; k++) {
        const tc = t[k] - tm;
        tt += tc * tc;
        for (let c = 0; c < 3; c++) v[c] += tc * (P[k][c] - pm[c]);
      }
      return [scale(v, 1 / tt), [0, 0, 0]];
    }
    estimate(t) {
      if (this.lastSeen === null) return null;
      const age = t - this.lastSeen;
      if (age > this.lostAfter) return null;
      const pLast = this.samples[this.samples.length - 1][1];
      const fresh = Math.min(this.fresh, age), gap = age - fresh;
      if (gap <= this.coast) {
        const fade = this.coast > 0 ? 1 - 0.5 * gap / this.coast : 1;
        const vNow = this.coast > 0 ? scale(this.velocity, 1 - gap / this.coast) : this.velocity.slice();
        const acc = scale(this.accel, Math.min(age, 0.5));
        const p = add(add(pLast, scale(this.velocity, fresh + gap * fade)), scale(acc, 0.5 * Math.min(age, 0.5)));
        return { p, v: add(vNow, acc), age };
      }
      return { p: add(pLast, scale(this.velocity, this.fresh + 0.5 * this.coast)), v: [0, 0, 0], age };
    }
  }

  // ------------------------------------------------------------------ tracker
  const STRATEGIES = ["ik", "jacobian", "predictive"];
  const PERCEPTIONS = ["oracle", "camera"];

  function makeConfig(overrides = {}) {
    const cfg = {
      strategy: "jacobian", dt: 1 / 30, servoTau: 0.05, maxVelocity: null, maxAccel: null, kappa: 0.5, gain: null,
      kNull: 0.5, kLevel: 2.0, lead: 0.0, velocityFilter: 0.5, positionFilter: 1.0,
      noiseStd: 0.0, dropout: 0.0, ikIterations: 10, acquireDeg: 45.0, seed: 0,
      perception: "oracle", cameraFps: 18.0, latency: 0.3, pixelNoise: 0.0, sizeNoise: 0.0, detectProb: 1.0,
      faceWidth: FACE_WIDTH, velocityWindow: 0.3, estimatorOrder: 1, compensateLatency: true,
      coast: 1.2, lostAfter: 2.0, lostConfirm: 0.4, scan: true, scanAfter: 1.0, scanSpeed: 0.8, scanAmplitude: 1.6,
      scanGrowth: 0.35, scanLevels: [0.0, -0.5, 0.5], deadbandDeg: 0.0,
      fovScale: 1.0, mountErrorDeg: 0.0, latencyError: 0.0, ...overrides,
    };
    if (!STRATEGIES.includes(cfg.strategy)) throw new Error(`unknown strategy ${cfg.strategy}`);
    if (!PERCEPTIONS.includes(cfg.perception)) throw new Error(`unknown perception ${cfg.perception}`);
    if (!(cfg.dt > 0) || cfg.servoTau < 0) throw new Error("dt must be positive and servoTau non-negative");
    if (cfg.gain === null || cfg.gain === undefined) cfg.gain = cfg.kappa / cfg.dt;
    if (!(cfg.gain * cfg.dt > 0 && cfg.gain * cfg.dt <= 2)) throw new Error("gain * dt must lie in (0, 2]");
    if (!(cfg.cameraFps > 0) || cfg.latency < 0 || !(cfg.detectProb >= 0 && cfg.detectProb <= 1)) throw new Error("bad camera parameters");
    return cfg;
  }

  /** Servo lag + lag of the proportional law itself + `lead` periods. */
  const ACQUIRE_STEPS = 4;    // oracle acquisition: IK iterations per control period
  const ACQUIRE_SCAN = 20;
  const MIN_FACE_PX = 40;     // a face narrower than this in the image is not detected    // oracle acquisition: coarse-scan postures evaluated per control period

  function predictionHorizon(cfg) {
    const k = cfg.gain * cfg.dt;
    return cfg.servoTau + cfg.dt * (1 / k + cfg.lead);
  }

  class Tracker {
    constructor(robot, cfg, q0 = null) {
      this.robot = robot;
      this.cfg = cfg;
      this.model = robot.perturbed(cfg.fovScale, cfg.mountErrorDeg);
      this.vmax = cfg.maxVelocity !== null && cfg.maxVelocity !== undefined
        ? new Array(robot.n).fill(cfg.maxVelocity) : robot.maxVelocity.slice();
      this.qRef = robot.mid();
      const q = robot.clamp(q0 || robot.mid());
      this.state = { qCmd: q.slice(), qAct: q.slice(), faceEst: null, faceVel: [0, 0, 0], lastMeas: null, prevStep: new Array(robot.n).fill(0) };
      this.rng = makeRng(cfg.seed);
      this.acquiring = false;
      this.acq = null;              // oracle acquisition in progress (acquisitionTarget)
      this.acqCandidates = null;
      this.lastTarget = null;
      this.estimator = new FaceEstimator(this.model, { faceWidth: cfg.faceWidth, velocityWindow: cfg.velocityWindow,
        coast: cfg.coast, lostAfter: cfg.lostAfter, order: cfg.estimatorOrder,
        fresh: Math.max(0, cfg.latency + cfg.latencyError) + 1 / cfg.cameraFps });
      this.scanDir = 0; this.scanLevel = 0; this.scanCentre = 0; this.scanAmp = 0; this.scanning = false; this.missTime = 0;
      this.tLastFace = null; this.t = 0;
      this.lastDetection = null; this.lastAge = null;
      this.taskSaturated = new Array(robot.n).fill(false);
    }

    measure(faceTrue) {
      const cfg = this.cfg;
      if (cfg.dropout > 0 && this.rng.random() < cfg.dropout) return null;
      let m = faceTrue.slice();
      if (cfg.noiseStd > 0) m = m.map((v) => v + this.rng.normal(0, cfg.noiseStd));
      return m;
    }

    updateEstimate(meas) {
      const st = this.state, dt = this.cfg.dt;
      if (meas === null) {
        if (st.faceEst === null) return null;
        st.faceEst = add(st.faceEst, scale(st.faceVel, dt));
        return st.faceEst;
      }
      if (st.lastMeas !== null) {
        const v = scale(sub(meas, st.lastMeas), 1 / dt);
        const a = this.cfg.velocityFilter;
        st.faceVel = add(scale(v, a), scale(st.faceVel, 1 - a));
      }
      st.lastMeas = meas;
      const ap = this.cfg.positionFilter;
      if (ap >= 1 || st.faceEst === null) st.faceEst = meas;
      else {
        const predicted = add(st.faceEst, scale(st.faceVel, dt));
        st.faceEst = add(predicted, scale(sub(meas, predicted), ap));
      }
      return st.faceEst;
    }

    /** Gradient of c(q) = (image x axis . base z)^2 by central differences. */
    levelGradient(q, h = 1e-5) {
      const c = (qq) => { const R = this.model.cameraPose(qq).R; return R[2][0] * R[2][0]; };
      const g = new Array(this.robot.n);
      for (let i = 0; i < this.robot.n; i++) {
        const qp = q.slice(), qm = q.slice();
        qp[i] += h; qm[i] -= h;
        g[i] = (c(qp) - c(qm)) / (2 * h);
      }
      return g;
    }

    nullSpaceVelocity(q) {
      const v = this.qRef.map((r, i) => this.cfg.kNull * (r - q[i]));
      if (this.cfg.kLevel > 0) {
        const g = this.levelGradient(q);
        for (let i = 0; i < v.length; i++) v[i] -= this.cfg.kLevel * g[i];
      }
      return v;
    }

    /** (task, null-space) joint velocities. */
    desiredVelocity(q, target) {
      const robot = this.model, n = robot.n;
      const e = robot.taskError(q, target);
      const J = robot.taskJacobian(q, target);
      const { Jp } = dampedPseudoInverse(J);
      const u = this.nullSpaceVelocity(q);
      const task = new Array(n), nul = new Array(n);
      for (let i = 0; i < n; i++) {
        task[i] = -this.cfg.gain * (Jp[i][0] * e[0] + Jp[i][1] * e[1]);
        let s = 0;
        for (let j = 0; j < n; j++) s += ((i === j ? 1 : 0) - (Jp[i][0] * J[0][j] + Jp[i][1] * J[1][j])) * u[j];
        nul[i] = s;
      }
      return { task, nul };
    }

    /** Speed limits with the task first: uniform shrink of the task step, then as much null-space step as fits. */
    limitedStep(stepTask, stepNull = null) {
      const n = stepTask.length, dt = this.cfg.dt;
      const lim = this.vmax.map((v) => v * dt);
      const over = stepTask.map((s, i) => Math.abs(s) > lim[i] + 1e-12);
      let scale = 1;
      for (let i = 0; i < n; i++) if (over[i]) scale = Math.min(scale, lim[i] / Math.abs(stepTask[i]));
      let step = stepTask.map((s) => s * scale);
      if (stepNull) {
        let alpha = 1;
        for (let i = 0; i < n; i++) {
          if (Math.abs(stepNull[i]) <= 1e-15) continue;
          const room = stepNull[i] > 0 ? lim[i] - step[i] : -lim[i] - step[i];
          alpha = Math.min(alpha, room / stepNull[i]);
        }
        alpha = Math.max(0, Math.min(1, alpha));
        step = step.map((s, i) => s + alpha * stepNull[i]);
      }
      return { step, over };
    }

    rateLimit(qFrom, qTo, accel = false) {
      const dt = this.cfg.dt;
      const q = new Array(qFrom.length), sat = new Array(qFrom.length);
      for (let i = 0; i < qFrom.length; i++) {
        const lim = this.vmax[i] * dt;
        const d = qTo[i] - qFrom[i];
        let step = Math.min(Math.max(d, -lim), lim);
        sat[i] = Math.abs(d) > lim + 1e-12;
        if (accel && this.cfg.maxAccel !== null && this.cfg.maxAccel !== undefined) {
          const a = this.cfg.maxAccel * dt * dt;
          step = Math.min(Math.max(step, this.state.prevStep[i] - a), this.state.prevStep[i] + a);
          // brake before a joint end: s + s^2 / (2 a) <= distance to the limit
          const roomDown = a * (Math.sqrt(1 + 2 * Math.max(qFrom[i] - this.robot.lower[i], 0) / a) - 1);
          const roomUp = a * (Math.sqrt(1 + 2 * Math.max(this.robot.upper[i] - qFrom[i], 0) / a) - 1);
          step = Math.min(Math.max(step, -roomDown), roomUp);
        }
        q[i] = qFrom[i] + step;
      }
      return { q: this.robot.clamp(q), saturated: sat };
    }

    targetCommand(faceEst, faceVel) {
      const st = this.state, cfg = this.cfg;
      if (cfg.strategy === "ik") {
        this.lastTarget = faceEst;
        const qIk = solvePointing(this.model, st.qCmd, faceEst, { qRef: this.qRef, maxIter: cfg.ikIterations, restarts: false }).q;
        const r = this.limitedStep(qIk.map((v, i) => v - st.qCmd[i]));
        this.taskSaturated = r.over;
        return st.qCmd.map((q, i) => q + r.step[i]);
      }
      let target = faceEst;
      if (cfg.strategy === "predictive") target = add(faceEst, scale(faceVel, predictionHorizon(cfg)));
      this.lastTarget = target;
      const v = this.desiredVelocity(st.qCmd, target);
      const r = this.limitedStep(v.task.map((x) => x * cfg.dt), v.nul.map((x) => x * cfg.dt));
      this.taskSaturated = r.over;
      return st.qCmd.map((q, i) => q + r.step[i]);
    }

    command(faceEst) {
      const st = this.state, cfg = this.cfg;
      const acquiring = this.model.pointingError(st.qCmd, faceEst) * DEG > cfg.acquireDeg;
      let targetQ;
      if (acquiring) {
        this.lastTarget = faceEst;
        targetQ = this.acquisitionTarget(faceEst);
      } else {
        this.acq = null;
        targetQ = this.targetCommand(faceEst, st.faceVel);
      }
      this.acquiring = acquiring;
      return this.finishCommand(targetQ);
    }

    /** Global IK spread over the control periods (tracker.py acquisition_target). */
    acquisitionTarget(face) {
      let a = this.acq;
      if (a === null) a = this.acq = { q: this.state.qCmd.slice(), scan: null, scanFace: null, best: null, bestErr: Infinity, fallback: null };
      if (a.scan !== null) {
        if (this.acqCandidates === null) this.acqCandidates = coarseCandidates(this.model);
        for (const q of this.acqCandidates.slice(a.scan, a.scan + ACQUIRE_SCAN)) {
          const err = this.model.pointingError(q, face);
          if (err < a.bestErr) { a.best = q; a.bestErr = err; }
        }
        a.scan += ACQUIRE_SCAN;
        if (a.scan < this.acqCandidates.length) return a.q;
        a.scan = null; a.fallback = a.q; a.q = a.best;
      }
      const res = solvePointing(this.model, a.q, face, { qRef: this.qRef, maxIter: ACQUIRE_STEPS, restarts: false });
      const stalled = !res.converged && normN(res.q.map((v, i) => v - a.q[i])) < 1e-6;
      a.q = res.q;
      if (stalled) {
        if (a.scanFace === null || norm(sub(face, a.scanFace)) > 0.2) {
          a.scan = 0; a.best = null; a.bestErr = Infinity; a.scanFace = face.slice();
        } else if (a.fallback !== null && this.model.pointingError(a.fallback, face) < this.model.pointingError(res.q, face)) {
          a.q = a.fallback;
        }
      }
      return a.q;
    }

    finishCommand(targetQ) {
      const { q, saturated } = this.rateLimit(this.state.qCmd, targetQ, true);
      const sat = saturated.map((s, i) => s || this.taskSaturated[i]);
      this.taskSaturated = new Array(this.robot.n).fill(false);
      this.state.prevStep = q.map((v, i) => v - this.state.qCmd[i]);
      return { qCmd: q, saturated: sat };
    }

    scanCommand(t) {
      const st = this.state, cfg = this.cfg, robot = this.robot;
      const since = t - (this.tLastFace !== null ? this.tLastFace : 0);
      let target = st.qCmd.slice();                       // hold still while waiting for a face
      this.scanning = cfg.scan && since >= cfg.scanAfter;
      if (this.scanning) {
        target = st.qCmd.map((q, i) => q + cfg.kNull * (this.qRef[i] - q) * cfg.dt);
        const lo = robot.lower[0] + 0.05, hi = robot.upper[0] - 0.05;
        if (this.scanDir === 0) {
          const first = this.estimator.nDetections === 0;
          this.scanCentre = first ? 0 : st.qCmd[0];
          this.scanAmp = first ? cfg.scanAmplitude : cfg.scanGrowth;
          this.scanLevel = 0;
          const last = this.estimator.samples.length ? this.estimator.samples[this.estimator.samples.length - 1][1] : null;
          this.scanDir = 1;
          if (last !== null) {
            const side = this.model.viewAngles(st.qCmd, last)[0];
            const panSign = Math.sign(this.model.taskJacobian(st.qCmd, last)[0][0] * side);
            if (panSign !== 0) this.scanDir = -panSign;
          }
        }
        let pan = st.qCmd[0] + this.scanDir * cfg.scanSpeed * cfg.dt;
        let edge = this.scanCentre + this.scanDir * this.scanAmp;
        edge = Math.min(Math.max(edge, lo), hi);
        if ((this.scanDir > 0 && pan >= edge) || (this.scanDir < 0 && pan <= edge)) {
          pan = edge;
          this.scanDir = -this.scanDir;
          this.scanAmp = Math.min(cfg.scanAmplitude, this.scanAmp + cfg.scanGrowth);
          this.scanLevel = (this.scanLevel + 1) % cfg.scanLevels.length;
        }
        target[0] = pan;
        target[1] = st.qCmd[1] + 0.5 * (cfg.scanLevels[this.scanLevel] - st.qCmd[1]);
      }
      return target;
    }

    /** One control period in camera mode with the detections delivered during it. */
    stepCamera(detections, t) {
      const st = this.state, cfg = this.cfg, est = this.estimator;
      this.t = t;
      est.recordPose(t, st.qAct);
      for (let d of detections) {
        if (cfg.latencyError) d = { ...d, tCapture: d.tCapture - cfg.latencyError };
        est.add(d);
        this.lastDetection = d;
      }
      let e = est.estimate(t);
      if (e !== null) {
        const stale = e.age > Math.max(0, cfg.latency + cfg.latencyError) + 2 / cfg.cameraFps;
        if (stale && this.model.inView(st.qAct, e.p)) this.missTime += cfg.dt; else this.missTime = 0;
        if (this.missTime > cfg.lostConfirm) { est.lastSeen = null; est.samples.length = 0; e = null; }
      }
      let faceEst = null, faceVel = [0, 0, 0], targetQ;
      this.lastTarget = null;
      if (e !== null) {
        let p = e.p;
        if (!cfg.compensateLatency) p = est.samples[est.samples.length - 1][1];
        faceEst = p; faceVel = e.v;
        this.tLastFace = t; this.scanning = false; this.scanDir = 0;
        const err = this.model.pointingError(st.qCmd, faceEst) * DEG;
        if (err < cfg.deadbandDeg && norm(faceVel) < 1e-3) targetQ = st.qCmd.slice();
        else targetQ = this.targetCommand(faceEst, faceVel);
      } else targetQ = this.scanCommand(t);
      this.acquiring = false;
      this.lastAge = e === null ? null : e.age;
      const { qCmd, saturated } = this.finishCommand(targetQ);
      const qAct = this.servo(qCmd);
      st.qCmd = qCmd; st.qAct = qAct;
      const atLimit = qCmd.map((v, i) => v <= this.robot.lower[i] + 1e-9 || v >= this.robot.upper[i] - 1e-9);
      return { qCmd: qCmd.slice(), qAct: qAct.slice(), measured: detections.length > 0, measurement: null,
        faceEst: faceEst === null ? null : faceEst.slice(), faceVel: faceVel.slice(), target: this.lastTarget,
        saturated, atLimit, acquiring: this.scanning, lost: faceEst === null, age: this.lastAge,
        detection: this.lastDetection };
    }

    servo(qCmd) {
      const st = this.state, cfg = this.cfg;
      let target;
      if (cfg.servoTau <= 0) target = qCmd;
      else {
        const alpha = 1 - Math.exp(-cfg.dt / cfg.servoTau);
        target = st.qAct.map((a, i) => a + alpha * (qCmd[i] - a));
      }
      return this.rateLimit(st.qAct, target).q;
    }

    /** One control period with the true face position (oracle perception). */
    step(faceTrue) {
      const meas = this.measure(faceTrue);
      const est = this.updateEstimate(meas);
      const st = this.state, n = this.robot.n;
      this.t += this.cfg.dt;
      let qCmd, saturated;
      this.lastTarget = null;
      if (est === null) ({ qCmd, saturated } = this.finishCommand(st.qCmd.slice()));
      else ({ qCmd, saturated } = this.command(est));
      const qAct = this.servo(qCmd);
      st.qCmd = qCmd; st.qAct = qAct;
      const atLimit = qCmd.map((v, i) => v <= this.robot.lower[i] + 1e-9 || v >= this.robot.upper[i] - 1e-9);
      return { qCmd: qCmd.slice(), qAct: qAct.slice(), measured: meas !== null, measurement: meas,
        faceEst: est === null ? null : est.slice(), faceVel: st.faceVel.slice(), target: this.lastTarget,
        saturated, atLimit, acquiring: this.acquiring, lost: est === null, age: 0, detection: null };
    }
  }

  // ------------------------------------------------------------------ trajectories
  const X_RANGE = [0.35, 1.5], Y_RANGE = [-1.0, 1.0], Z_RANGE = [0.1, 0.9];

  function makeTrajectory(kind, duration, position, params = {}) {
    const tr = { kind, duration, position, params };
    tr.velocity = (t, h = 1e-3) => scale(sub(position(t + h), position(t - h)), 1 / (2 * h));
    tr.maxSpeed = (dt = 0.01) => {
      let m = 0;
      for (let t = dt; t < duration; t += dt) m = Math.max(m, norm(tr.velocity(t)));
      return m;
    };
    return tr;
  }

  const staticFace = (point, duration = 5.0) => makeTrajectory("static", duration, () => point.slice(), { point });

  function line(start, end, speed, pause = 1.0, kind = "line") {
    const a = start.slice(), b = end.slice();
    const length = norm(sub(b, a));
    const tMove = speed > 0 ? length / speed : 0;
    const pos = (t) => {
      const s = tMove > 0 ? Math.min(Math.max((t - pause) / tMove, 0), 1) : 1;
      return add(a, scale(sub(b, a), s));
    };
    return makeTrajectory(kind, pause + tMove + pause, pos, { start: a, end: b, speed });
  }

  function lateral(centre, amplitude, period, duration = 10.0) {
    const c = centre.slice();
    const pos = (t) => [c[0], c[1] + amplitude * Math.sin(2 * Math.PI * t / period), c[2]];
    return makeTrajectory("lateral", duration, pos, { centre: c, amplitude, period });
  }

  function stopGo(start, step, speed, nMoves = 3, pause = 1.0) {
    const a = start.slice(), d = step.slice();
    const tMove = norm(d) / speed, period = tMove + pause;
    const pos = (t) => {
      const k = Math.min(Math.floor(t / period), nMoves);
      const tau = t - k * period;
      if (k >= nMoves) return add(a, scale(d, nMoves));
      const s = Math.min(tau / tMove, 1);
      return add(a, scale(d, k + s));
    };
    return makeTrajectory("stop_go", nMoves * period + pause, pos, { start: a, step: d, speed, nMoves });
  }

  function circle(centre, radius, speed, height, duration = null, startAngle = 0.0) {
    const omega = speed / radius;
    if (duration === null) duration = 2 * Math.PI / omega;
    const pos = (t) => {
      const a = startAngle + omega * t;
      return [centre[0] + radius * Math.cos(a), centre[1] + radius * Math.sin(a), height];
    };
    return makeTrajectory("circle", duration, pos, { centre: centre.slice(), radius, speed, height });
  }

  function approach(centre, amplitude, period, duration = 10.0, drift = 0.0) {
    const c = centre.slice();
    const pos = (t) => {
      const a = 2 * Math.PI * t / period;
      return [c[0] + amplitude * Math.cos(a), c[1] + drift * Math.sin(a), c[2]];
    };
    return makeTrajectory("approach", duration, pos, { centre: c, amplitude, period, drift });
  }

  function bob(centre, amplitude, period, duration = 10.0) {
    const c = centre.slice();
    const pos = (t) => [c[0], c[1], c[2] + amplitude * Math.sin(2 * Math.PI * t / period)];
    return makeTrajectory("bob", duration, pos, { centre: c, amplitude, period });
  }

  function wander(centre, amplitudes, speed, duration = 10.0, ratios = [0.7, 1.0, 1.3], phases = [0.0, 1.0, 2.0]) {
    const c = centre.slice(), amp = amplitudes.slice();
    const omega = speed / Math.hypot(amp[0] * ratios[0], amp[1] * ratios[1], amp[2] * ratios[2]);
    const pos = (t) => c.map((ci, i) => ci + amp[i] * Math.sin(omega * ratios[i] * t + phases[i]));
    return makeTrajectory("wander", duration, pos, { centre: c, amplitudes: amp, speed, omega });
  }

  function waypoints(rng, nPoints = 5, speed = null, pause = 0.5) {
    if (speed === null) speed = rng.uniform(0.3, 1.5);
    const xs = [], ys = [], zs = [];
    for (let i = 0; i < nPoints; i++) xs.push(rng.uniform(...X_RANGE));
    for (let i = 0; i < nPoints; i++) ys.push(rng.uniform(...Y_RANGE));
    for (let i = 0; i < nPoints; i++) zs.push(rng.uniform(...Z_RANGE));
    const pts = xs.map((x, i) => [x, ys[i], zs[i]]);
    const segs = [];
    let t = pause;
    for (let i = 0; i + 1 < pts.length; i++) {
      const dur = norm(sub(pts[i + 1], pts[i])) / speed;
      segs.push([t, t + dur, pts[i], pts[i + 1]]);
      t += dur + pause;
    }
    const duration = t;
    const pos = (time) => {
      if (time <= segs[0][0]) return pts[0].slice();
      for (const [t0, t1, a, b] of segs) {
        if (time <= t1) return time >= t0 ? add(a, scale(sub(b, a), (time - t0) / (t1 - t0))) : a.slice();
      }
      return pts[pts.length - 1].slice();
    };
    return makeTrajectory("waypoints", duration, pos, { points: pts, speed, pause });
  }

  function randomTrajectory(rng) {
    const kind = rng.choice(["line", "lateral", "stop_go", "circle", "waypoints"]);
    const h = rng.uniform(...Z_RANGE);
    if (kind === "line") {
      const a = [rng.uniform(...X_RANGE), rng.uniform(...Y_RANGE), h];
      const b = [rng.uniform(...X_RANGE), rng.uniform(...Y_RANGE), h];
      return line(a, b, rng.uniform(0.3, 1.5));
    }
    if (kind === "lateral") {
      const amplitude = rng.uniform(0.2, 0.8), speed = rng.uniform(0.3, 1.5);
      return lateral([rng.uniform(0.5, 1.2), 0.0, h], amplitude, 2 * Math.PI * amplitude / speed);
    }
    if (kind === "stop_go") {
      const a = [rng.uniform(0.5, 1.2), rng.uniform(-0.8, 0.2), h];
      return stopGo(a, [rng.uniform(-0.2, 0.2), rng.uniform(0.1, 0.4), 0.0], rng.uniform(0.3, 1.5));
    }
    if (kind === "circle") {
      const radius = rng.uniform(0.5, 1.2), start = rng.uniform(-1.2, 0.2), sweep = rng.uniform(0.5, 1.0);
      const speed = Math.min(rng.uniform(0.3, 1.5), sweep * radius / 2);
      return circle([0, 0], radius, speed, h, sweep * radius / speed, start);
    }
    return waypoints(rng);
  }

  /** Stand still for `before` s at the start and `after` s at the end (same as trajectories.pad). */
  function pad(tr, before, after) {
    const d = tr.duration;
    return makeTrajectory(tr.kind, before + d + after, (t) => tr.position(Math.min(Math.max(0, t - before), d)),
      Object.assign({}, tr.params, { pause: before }));
  }

  /** Stand still first so the trajectory lasts at least minDuration (same as trajectories.extend). */
  function extend(tr, minDuration) {
    if (tr.duration >= minDuration) return tr;
    const hold = minDuration - tr.duration;
    return makeTrajectory(tr.kind, minDuration, (t) => tr.position(Math.max(0, t - hold)), { ...tr.params, holdBefore: hold });
  }

  /** Trajectory from CSV text with columns t, x, y, z (any order, comments, uneven sampling). */
  function fromCsvText(text, name = "csv") {
    const lines = text.split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith("#"));
    if (lines.length < 2) throw new Error("csv: no data rows");
    const header = lines[0].split(",").map((h) => h.trim().toLowerCase());
    const idx = {};
    for (const c of ["t", "x", "y", "z"]) {
      idx[c] = header.indexOf(c);
      if (idx[c] < 0) throw new Error(`csv: missing column ${c}`);
    }
    const rows = lines.slice(1).map((l) => l.split(",")).map((f) => [idx.t, idx.x, idx.y, idx.z].map((i) => parseFloat(f[i])));
    if (rows.some((r) => r.some((v) => !isFinite(v)))) throw new Error("csv: non-numeric value");
    for (let i = 1; i < rows.length; i++) if (rows[i][0] <= rows[i - 1][0]) throw new Error("csv: times must increase (no repeated or decreasing time)");
    const t0 = rows[0][0];
    const times = rows.map((r) => r[0] - t0);
    const duration = times[times.length - 1];
    if (!(duration > 0)) throw new Error("csv: needs two distinct times");
    const pos = (t) => {
      if (t <= 0) return rows[0].slice(1);
      if (t >= duration) return rows[rows.length - 1].slice(1);
      let i = 1;
      while (times[i] < t) i++;
      const s = times[i] === times[i - 1] ? 1 : (t - times[i - 1]) / (times[i] - times[i - 1]);
      return [1, 2, 3].map((c) => rows[i - 1][c] + s * (rows[i][c] - rows[i - 1][c]));
    };
    return makeTrajectory("csv", duration, pos, { name, rows: rows.length });
  }

  /** The built-in cases of main.py (`python main.py track --trajectory KIND --speed V --duration D --seed S`). */
  function preset(kind, speed = 0.8, duration = 8.0, seed = 0) {
    const rng = makeRng(seed);
    switch (kind) {
      case "static": return staticFace([1.0, 0.0, 0.5], duration);
      case "line": return line([1.0, -0.8, 0.5], [1.0, 0.8, 0.5], speed);
      case "lateral": return lateral([0.9, 0.0, 0.5], 0.5, 2 * Math.PI * 0.5 / speed, duration);
      case "stop_go": return stopGo([0.9, -0.6, 0.5], [0.0, 0.4, 0.0], speed);
      case "circle": return pad(circle([0, 0], 0.9, speed, 0.5, Math.min(duration, 1.0 * 0.9 / speed * 2), -1.0), 1.0, 1.0);
      case "waypoints": return waypoints(rng, 5, speed);
      case "approach": return approach([0.95, 0.0, 0.5], 0.45, 2 * Math.PI * 0.45 / speed, duration, 0.15);
      case "bob": return bob([0.9, 0.0, 0.5], 0.35, 2 * Math.PI * 0.35 / speed, duration);
      case "wander": return wander([0.9, 0.0, 0.5], [0.3, 0.6, 0.3], speed, duration);
      case "diagonal": return line([1.4, -0.7, 0.2], [0.5, 0.7, 0.85], speed, 1.0, "diagonal");
      case "random": return randomTrajectory(rng);
      default: throw new Error(`unknown trajectory ${kind}`);
    }
  }

  // ------------------------------------------------------------------ simulation
  function timeGrid(duration, dt) {
    const n = Math.ceil((duration + 1e-12) / dt);
    const t = new Array(n);
    for (let k = 0; k < n; k++) t[k] = k * dt;
    return t;
  }

  function newRecord(cfg, kind) {
    return { times: [], face: [], qCmd: [], qAct: [], errorDeg: [], yawDeg: [], pitchDeg: [], inView: [],
      saturated: [], atLimit: [], measured: [], acquiring: [], lost: [], faceEst: [], computeMs: [], config: cfg, kind };
  }

  /** Offline run, same records as simulate.run() in Python. */
  function simulate(trajectory, cfg, robot = null, q0 = null) {
    robot = robot || new Robot();
    const tracker = new Tracker(robot, cfg, q0);
    const camera = cfg.perception === "camera" ? new CameraModel(robot, { fps: cfg.cameraFps, latency: cfg.latency,
      pixelNoise: cfg.pixelNoise, sizeNoise: cfg.sizeNoise, detectProb: cfg.detectProb, faceWidth: cfg.faceWidth, seed: cfg.seed + 1 }) : null;
    const times = timeGrid(trajectory.duration, cfg.dt);
    const rec = newRecord(cfg, trajectory.kind);
    rec.times = times;
    for (const t of times) {
      const face = trajectory.position(t);
      const qNow = tracker.state.qAct.slice();
      const t0 = now();
      const out = stepWorld(tracker, camera, t, face);
      rec.computeMs.push(now() - t0);
      record(rec, robot, face, out, qNow);
    }
    return rec;
  }

  /** One world period: camera capture (camera mode) + tracker step. */
  function stepWorld(tracker, camera, t, face) {
    if (camera) {
      camera.capture(t, tracker.state.qAct, face);
      return tracker.stepCamera(camera.deliver(t), t);
    }
    return tracker.step(face);
  }

  /** qNow: the pose at time t, before this period's command acts (the error of time t). */
  function record(rec, robot, face, out, qNow) {
    rec.face.push(face);
    rec.qCmd.push(out.qCmd); rec.qAct.push(qNow);
    rec.errorDeg.push(robot.pointingError(qNow, face) * DEG);
    const [y, p] = robot.viewAngles(qNow, face);
    rec.yawDeg.push(y * DEG); rec.pitchDeg.push(p * DEG);
    rec.inView.push(robot.inView(qNow, face));
    rec.saturated.push(out.saturated.some(Boolean));
    rec.atLimit.push(out.atLimit.some(Boolean));
    rec.measured.push(out.measured);
    rec.acquiring.push(out.acquiring);
    rec.lost.push(out.lost);
    rec.faceEst.push(out.faceEst);
  }

  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  function metrics(rec, settleAfter = 1.0) {
    const e = rec.errorDeg, t = rec.times, n = e.length;
    const rms = (arr) => (arr.length ? Math.sqrt(arr.reduce((s, x) => s + x * x, 0) / arr.length) : NaN);
    const mean = (arr) => (arr.length ? arr.reduce((s, x) => s + (x ? 1 : 0), 0) / arr.length : NaN);
    let firstSeen = -1, firstLock = -1;
    for (let k = 0; k < n; k++) {
      if (firstSeen < 0 && rec.inView[k]) firstSeen = k;
      if (firstLock < 0 && e[k] < 3.0) firstLock = k;
    }
    const acquire = firstSeen >= 0 ? t[firstSeen] : NaN;
    const start = firstSeen >= 0 ? Math.max(settleAfter, acquire + settleAfter) : settleAfter;
    const lateIdx = [];
    for (let k = 0; k < n; k++) if (t[k] >= start) lateIdx.push(k);
    const late = lateIdx.map((k) => e[k]);
    const lateView = lateIdx.map((k) => rec.inView[k]);
    let estErr = 0, estN = 0;
    for (let k = 0; k < n; k++) if (rec.faceEst[k]) { estErr += norm(sub(rec.faceEst[k], rec.face[k])); estN++; }
    return {
      rmsErrorDeg: rms(e), maxErrorDeg: n ? Math.max(...e) : NaN, acquireTime: acquire,
      lockTime: firstLock >= 0 ? t[firstLock] : NaN, settledErrorDeg: rms(late),
      outOfView: 1 - mean(rec.inView), settledOutOfView: 1 - mean(lateView),
      evalWindow: lateIdx.length ? t[n - 1] - t[lateIdx[0]] : 0,
      saturated: mean(rec.saturated), atLimit: mean(rec.atLimit), detected: mean(rec.measured), lost: mean(rec.lost),
      estimateErrorM: estN ? estErr / estN : NaN,
      computeMs: rec.computeMs.length ? rec.computeMs.reduce((a, b) => a + b, 0) / rec.computeMs.length : NaN,
      simDuration: n ? t[n - 1] : 0, steps: n,
    };
  }

  const MIN_WINDOW = 2.0;   // s; a shorter evaluation window is too short to judge a run
  const isSuccess = (m) => m.evalWindow >= MIN_WINDOW && m.settledOutOfView <= 0.01 && m.settledErrorDeg <= 3.0;

  // measured on the real SO-101 + iPhone (tracker.py REAL)
  const REAL = { maxVelocity: 45 / DEG, maxAccel: 250 / DEG, cameraFps: 18.0, latency: 0.3, pixelNoise: 8.0,
    sizeNoise: 0.03, detectProb: 0.9, servoTau: 0.20, perception: "camera" };

  return {
    ROBOT_DATA, FACE_WIDTH, REAL, Robot, rpyToMatrix, axisAngleToMatrix, makeRng,
    dampedPseudoInverse, ikStep, coarseStart, coarseCandidates, solvePointing,
    CameraModel, FaceEstimator,
    STRATEGIES, PERCEPTIONS, makeConfig, predictionHorizon, Tracker,
    trajectories: { static: staticFace, line, lateral, stopGo, circle, waypoints, approach, bob, wander, randomTrajectory, extend, pad, fromCsvText, preset,
      X_RANGE, Y_RANGE, Z_RANGE },
    simulate, stepWorld, newRecord, record, metrics, isSuccess, MIN_WINDOW, timeGrid,
    vec: { add, sub, scale, dot, cross, norm, mv3, tr3, mul3, mul4, posOf, rotOf, transform },
  };
});
