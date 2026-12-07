# ME20100 Final Project — Face-Tracking Camera on the SO-101 Robot Arm: Design, Implementation, Testing, Evaluation

**Sanggeun Oh · 20220416** (final report, 2026-11-30)

## 1. Problem definition

A phone is mounted at the tip of an SO-101 robot arm (5 axes + gripper, Feetech STS3215 servos). At every control period the program computes joint angles so that the face of a person moving in front of the arm stays at the centre of the camera image. Instead of the real robot, the arm, its servos and its camera are simulated, and tracking performance is evaluated numerically on face trajectories that are generated or read from a file. The scope and requirements of the project are set out in a guide I wrote, `../Guide_EN.pdf` (Korean: `../Guide_KO.pdf`).

The robot does not know where the person is going. The trajectory is an input of the **world** (a grader may bring their own CSV file), and the controller learns about the face only through one of two levels of **perception**.

| | Content |
|---|---|
| Inputs | Robot parameters (official URDF: link origins, joint axes, angle limits ±110°/±100°/±97°/±95°/−157 to 163°), camera field of view 70°×55°, face trajectory $p_f(t)$ (11 generators or a CSV with t, x, y, z), control period $\Delta t$, servo lag $\tau$, speed and acceleration limits, camera frame rate, detection latency, detection probability, pixel noise |
| What the controller receives | **oracle**: the 3-D face position every period (optional noise and dropouts). **camera**: face detections only (pixel u, v and face width in pixels), taken at the camera frame rate, delivered a latency L later, only while the face is in the image, with detection probability below 1 |
| Outputs | Per period: joint command $q_\mathrm{cmd}$, actual servo angle $q_\mathrm{act}$, pointing error, in-view flag, saturation, limit, lost and scan flags, estimated face position; plots, animations, success verdict |
| Functional requirements | From 1 s after the face is first in the image: rms pointing error ≤ 3° and out of view ≤ 1 %; joint angle and speed limits never violated at the command stage; the arm finds the face by itself when it has never seen it or has lost it; no exception on any valid trajectory file |
| Performance requirements | One period computed in ≤ Δt/5 (6.7 ms at 30 Hz; measured 1.5 ms); same input and seed give the same result |

Assumptions: rigid links and revolute joints; kinematics with speed and acceleration limits, no dynamics; servos are a first-order lag $\tau$; pinhole camera, the face is a point of width 0.16 m; fixed base, face 0.35 to 1.5 m in front, 0.1 to 0.9 m high. Reference values from the real arm (2026-11-03, real SO-101 + iPhone streaming experiment, `lerobot_tools/track_face_real.py`): 16 to 18 fps, 0.30 s from frame to command, servos at 45°/s and 250°/s², about 10 % missed detections. The servo time constant $\tau$ was first assumed to be 0.08 s; applying a PINN to the real logs identified **0.20 s** (Section 6). These values form the `--real` preset.

## 2. Code structure

```
face_tracker/
├─ data/so101.json      robot parameters extracted from the URDF (extract_urdf.py)
├─ kinematics.py        forward kinematics, geometric Jacobian, camera projection, task error e(q) = [yaw, pitch] and its analytic Jacobian
├─ ik.py                damped least-squares IK, null-space secondary objectives, joint limits, global initial search (coarse_start)
├─ perception.py        world side: CameraModel (frame rate, latency, in view, detection probability, noise); controller side: FaceEstimator (3-D reconstruction, velocity, latency extrapolation, coasting, loss)
├─ trajectories.py      11 face trajectories (sideways, line, arc, approach, vertical, 3-D; seeded) + CSV loader + stand-still extension
├─ tracker.py           3 control strategies, task-first speed and acceleration limits, first-order servo, the servo lag the controller believes (tau_model), oracle measurement model, camera mode (loss decision, expanding scan, dead band, model errors)
├─ simulate.py          world loop: trajectory → (camera) → controller → servo → record; metrics
├─ benchmark.py         random trajectories × strategy × servo lag × rate (× camera latency × fps)
├─ pinn_servo.py        PINN: identifies the servo time constant from real session logs (command and actual angle); data-only NN baseline; exact ODE solution
├─ pinn_experiments.py  4 PINN experiments (synthetic check, real identification, sparse data NN vs PINN, cross-validation) → results/, figures/
├─ tau_study.py         tracking accuracy with the identified tau in the controller (100 random trajectories)
├─ data/real_sessions/  3 tracking sessions logged on the real SO-101 + iPhone (2026-11-03)
├─ notebooks/           pinn_servo_colab.ipynb (PINN training notebook that runs as is in Colab)
├─ visualize.py, make_figures.py, main.py, tests/, mutation_check.py
├─ web/                 browser simulator: engine.js (JS port of the Python engine) + face_tracker_sim.html
```

Data flow (camera mode): `trajectories` gives the face position, `simulate` takes a frame with `CameraModel.capture(t, q_act, face)` and passes only the detections whose latency has elapsed to `tracker.step_camera(detections, t)`. The controller reconstructs and extrapolates the 3-D position with `FaceEstimator` and builds the command with `ik` and `kinematics`. The servo model updates the actual angles and `kinematics` records the true error. The controller object never refers to the trajectory or to the true state of the world (only its own joint readings and the detections). `kinematics` contains pure functions only, so the unit tests exercise the code that is actually used.

## 3. Physical and mathematical model

**Forward kinematics.** The transform of joint $i$ is the product of its origin transform and the joint rotation.

$$T_i = T_{i-1}\, T_{\mathrm{origin},i}\, \mathrm{Rot}(z, q_i)$$

Camera frame = tool frame · mounting offset (2 cm along the tool $+z$, optical axis = approach direction of the gripper). With the face direction $r = p_f - p_c$ expressed in camera coordinates $f = R^\top r = (X, Y, Z)$,

$$\mathrm{yaw} = \operatorname{atan2}(X, Z), \qquad \mathrm{pitch} = \operatorname{atan2}(Y, Z), \qquad u = c_x + f_x \frac{X}{Z}, \quad v = c_y + f_y \frac{Y}{Z}$$

**Jacobians.** The geometric Jacobian uses the joint axis $z_i$ and the joint origin $o_i$.

$$J_{v,i} = z_i \times (p_c - o_i), \qquad J_{\omega,i} = z_i$$

The Jacobian of the task error $e = [\mathrm{yaw}, \mathrm{pitch}]^\top$ follows from the chain rule.

$$\frac{\partial f}{\partial q_i} = -R^\top \left( z_i \times r + J_{v,i} \right), \qquad \frac{\partial\, \mathrm{yaw}}{\partial q_i} = \frac{Z\, \partial_i X - X\, \partial_i Z}{X^2 + Z^2}$$

Both agree with numerical differentiation within $10^{-6}$.

**Inverse kinematics (2 constraints, 5 joints, 3 redundant).** Solved by damped least squares.

$$\Delta q = J^{+}(-e) + \left( I - J^{+} J \right) \left[ k_\mathrm{null} (q_\mathrm{ref} - q) - k_\mathrm{level} \nabla c \right], \qquad J^{+} = J^\top \left( J J^\top + \lambda^2 I \right)^{-1}$$

$\lambda$ is raised when the smallest singular value drops below 0.05. $c(q) = (\hat{x}_\mathrm{image} \cdot \hat{z}_\mathrm{base})^2$ is a secondary objective that keeps the image horizontal with the wrist roll. When the local iteration gets stuck in a corner of the joint limits, the two shoulder joints are scanned on a 24×5 grid and the solve restarts from the best start posture.

**Control strategies.**
- `ik`: solve the IK to convergence every period and move to that posture within the speed limit.
- `jacobian`: resolved-rate control $\dot{q} = J^{+}(-K e)$ + null space, $K = \kappa / \Delta t$ (a fraction $\kappa$ of the error removed per period, default $\kappa = 0.5$). For a face moving at constant angular speed $\omega$ a steady-state error $\omega (1 - \kappa) / K$ remains.
- `predictive`: `jacobian` aiming at $p_f + \hat{v}\, h$ with the estimated face velocity $\hat{v}$ and $h = \tau + \Delta t\, (1 - \kappa) / \kappa$ (servo lag + the lag of the control law itself).
- Speed-limit allocation (task first): the task component $J^{+}(-K e)\, \Delta t$ is **scaled as a whole**, keeping its direction, and the null-space component is added only as far as the remaining margin allows. Clipping joint by joint lets the null-space motion (levelling the image) turn the aim away on slow servos (45°/s), as observed with the real settings. The acceleration limit acts on the change of the command increment.

**Servo model.** The discrete solution of the first-order lag $\tau \dot{q} + q = q_\mathrm{cmd}$ is used.

$$q_\mathrm{act} \leftarrow q_\mathrm{act} + \left( 1 - e^{-\Delta t / \tau} \right) \left( q_\mathrm{cmd} - q_\mathrm{act} \right), \qquad |\Delta q| \le v_\mathrm{max}\, \Delta t$$

$\tau$ is identified from real logs with a PINN (Section 6). The $\tau$ the controller believes (`tau_model`) can differ from the true $\tau$ of the world, so the controller before and after the identification can be compared in the same world.

**Camera perception.** World: frames are taken every $1/f_\mathrm{cam}$ and only a face inside the image is detected, with probability $p_\mathrm{det}$. A detection is the pixel $(u, v)$ + noise and the width $w = f_x \cdot 0.16 / Z$, delivered after the latency $L$. Controller: the 3-D position is reconstructed with its own joint reading $q(t_c)$ at the capture time $t_c$.

$$p = p_\mathrm{cam}\big(q(t_c)\big) + R\big(q(t_c)\big)\, Z \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix}, \qquad Z = \frac{f_x \cdot 0.16}{w}$$

The velocity $\hat{v}$ is the least-squares slope of the positions reconstructed over the last 0.3 s (optionally a quadratic fit that also gives the acceleration), and the current estimate = last reconstruction + $\hat{v}$ · (age of the detection): **the latency is extrapolated**. When detections stop, the velocity fades linearly over the coast time (1.2 s) and the estimate then holds. If the estimate lies inside the image but no detection arrives for latency + 2 frames, the face is declared lost after 0.4 s ("should be visible but is not"); if the estimate is outside the image, after 2 s. Lost or never seen → after 1 s a **scan**: the shoulder pan sweeps from the side where the face was lost, 0.35 rad wider at every reversal, and the shoulder lift changes between 0 / −0.5 / +0.5 rad at each reversal to cover up and down (full range at once if the face was never seen). The arm stands still while it waits for a first face.

**Controller model errors (for robustness experiments).** A field-of-view scale, a camera mounting tilt and a wrong latency can be put into the controller's model only.

## 4. Test strategy and results

All 134 pytest tests pass (`results/test_report.txt`). Expected values come from the URDF numbers, hand calculation, rotation identities, numerical differentiation and analytic solutions of the physical model.

**Unit tests** (`test_kinematics.py` 27, `test_ik.py` 14, `test_trajectories.py` 12, `test_perception.py` 12, `test_pinn_servo.py` 11)

| Target | Representative test | Expected value |
|---|---|---|
| Rotations | rpy, axis-angle | 90° rotations map the axes onto each other, orthogonality, URDF order $R_z R_y R_x$ |
| Model file | URDF numbers | Joint origins and limits equal the values written in the URDF |
| FK | q = 0, shoulder rotation only, random q | Equal to the product of origin transforms within 1e−12; equal to a rotation about the base z axis; link lengths invariant, orthogonal |
| Jacobians | 6 random q | Geometric and task Jacobians equal numerical differentiation within 1e−6 |
| Camera | Point on the optical axis, offset point | yaw = pitch = 0, pixel (960, 540); 1 m ahead and 0.3 m aside → yaw = atan(0.3); field-of-view boundary; point behind |
| IK | Round trip, unreachable, singular | Original optical axis recovered; flag, no exception, inside limits; damping grows as the formula says |
| Trajectories | 11 generators, CSV | End points, mid points and speeds equal hand calculation; seed reproducibility; speed range |
| Camera model | Frame timing, pinhole, latency | Exactly 10 frames in 1 s at 10 fps sampled at 30 Hz; $u = 960 + f_x \cdot 0.1 / 0.8$; not delivered at 0.29 s, delivered at 0.30 s; no detection outside the image or behind; seeded, noise standard deviation |
| Servo ODE and PINN | Step and ramp response, uneven sampling, recovery of τ | Step response $= 10\,(1 - e^{-t/\tau})$, 63.2 % after one time constant; steady lag for a ramp $= \tau \cdot$ slope; least squares recovers $\tau = 0.185$ within 0.003; autograd derivative of the network = finite difference; **the PINN recovers τ = 0.2 s from synthetic data within 8 %** (start value 0.05 s); with sparse data the PINN error is below half the NN error; on the real log τ ≈ 0.2 s explains the measurement better than 0.08 s |
| Estimator | Reconstruction, capture-time pose, velocity, extrapolation, loss | Detection → true position within $10^{-9}$ m; reconstruction with the capture-time pose even when the arm has moved since; LS slope of a 0.3 m/s motion = 0.3; extrapolation at age $a$ = 0.3 s $= v\, a \left( 1 - \dfrac{a}{2\, t_\mathrm{coast}} \right)$; hold after coast, None after lost_after; the quadratic fit recovers an acceleration of 0.8 |

**Integration tests** (`test_tracker.py` 18, `test_camera_tracking.py` 13): first-order servo time constant; the prediction horizon uses the τ the controller believes; with servos of true τ = 0.2 s, a controller believing 0.2 s has an error more than 40 % smaller than one believing 0.08 s; speed, range and acceleration limit invariants; a static face acquired within 0.5° from any start posture (3 strategies); steady-state error $\omega (1 - \kappa) / K$ of the proportional law for a constant-speed face; predictive compensation reduces the lag error by more than 60 %; with zero lag and $\kappa = 1$, jacobian = predictive; prediction-horizon formula; the error is computed from the actual servo position, not the command. Camera mode: no estimate until the first detection has passed the latency; reconstruction of a static face within $10^{-6}$ m of the truth; a 0.5 m/s face seen 0.3 s late is estimated $v L = 0.15$ m behind (+1 frame) without compensation and within 3 cm with it; a face 60° outside the image is found by the scan (not found with the scan off); a vanished face is declared lost after latency + 2 frames + 0.4 s and the scan starts 0.5 s later; a face that walks out of the image is lost only after lost_after; a slow arm loses the face and finds it again; with the real settings a 0.25 m/s walk succeeds and a 1.2 m/s sideways motion fails (saturation > 20 %); a latency mis-estimated by 0.4 s raises the error by more than 1.5 times; determinism.

**System tests** (`test_system.py` 5, `test_grader_files.py` 8, `test_web_engine.py` 14): through the CLI "a person walking at 0.5 m/s at 1 m" → SUCCESS; limit invariants and computation time on 6 random trajectories; same seed → same result; the benchmark writes its CSV and summary. Grader files: shuffled column order, comments, uneven sampling and a start-time offset are accepted; a missing column, non-numeric values, decreasing time and an empty file are rejected; a face walking in from behind, a jump away and back, a slow unevenly sampled motion and a low static face are tracked in camera mode (limits kept, success or re-acquisition); `--csv ... --real` through the CLI. The browser engine (`web/engine.js`) run with node gives joint angles within 1e−6 rad of Python on 6 oracle trajectories, 5 camera cases (latency, scan, approach, vertical and 3-D trajectories), a CSV and an acquisition case.

**Mutation check** (`results/mutation_check.txt`): of 24 realistic bugs (rpy order, Rodrigues sign, Jacobian lever arm missing, yaw/pitch swapped, field of view doubled, IK limits not applied, damping removed, servo lag ignored, speed limit doubled, task step clipped joint by joint, lag missing from the prediction horizon, velocity estimate frozen, trajectory pause ignored, error computed from the command, camera latency ignored, reconstruction with the current instead of the capture-time pose, no latency extrapolation, no scan after loss, acceleration limit ignored, controller ignoring its own servo model, ramp term missing from the servo solution, wrong sign in the PINN residual), 24 of 24 mutants are caught by the test suite.

## 5. Benchmark results (100 random trajectories, seed 2026)

Success = from 1 s after the face is first in the image, out of view ≤ 1 % and rms pointing error ≤ 3°. The random set consists of the 5 kinds fixed in the guide (line, lateral, stop_go, circle, waypoints). The kinds added later, `approach` (back and forth), `bob` (vertical), `wander` (3-D) and `diagonal`, are not in these tables; run separately at 0.5 m/s, all four are SUCCESS with oracle perception and with camera perception at L = 100 ms, and all four FAIL with the real settings (L = 300 ms).

### 5.1 Oracle perception (3 strategies × servo lag {0, 50, 100 ms} × rate {15, 30, 60 Hz}) — `results/benchmark_seed2026_summary.txt`

| Strategy | τ = 0 ms (15/30/60 Hz) | τ = 50 ms | τ = 100 ms |
|---|---|---|---|
| ik | 99 / 99 / 99 % | 92 / 88 / 81 % | 53 / 40 / 39 % |
| jacobian | 56 / 90 / 96 % | 40 / 53 / 60 % | 18 / 26 / 27 % |
| **predictive** | 93 / 98 / 99 % | 88 / 94 / 97 % | 78 / 92 / 95 % |

Settled rms error (°, 30 Hz, τ = 0 / 50 / 100 ms): ik 0.49 / 2.33 / 4.69, jacobian 1.99 / 3.70 / 6.04, predictive 0.73 / 1.57 / 1.80. Computation time is 6 to 12 ms per period with 22 processes running at once and 1.3 to 1.6 ms per period alone.

**Success by face speed** (ik, τ 50 ms, 30 Hz): 0.0 to 0.5 m/s 100 % (30 cases, 1.13°), 0.5 to 1.0 m/s 91 % (44, 2.74°), 1.0 to 1.5 m/s 69 % (26, 3.00°). The failures are not caused by joint limits but by a wrong velocity estimate when the direction changes abruptly in waypoint and stop-and-go trajectories above 1.1 m/s.

**Measurement noise** (predictive, τ 50 ms, 30 Hz, noise σ = 2 cm, 10 % dropouts): success 58 %, settled rms 3.74°. A 2 cm noise is an angular noise of 1.1° at 1 m, which takes up a large part of the 3° criterion by itself.

### 5.2 Camera perception (18 fps, $\tau$ 50 ms, 30 Hz, $v_\mathrm{max}$ 3 rad/s, trajectories preceded by a stand-still phase to last ≥ 10 s) — `results/benchmark_camera_seed2026_summary.txt`

Success rate (in brackets: settled rms error)

| Strategy | L = 0 ms | 100 ms | 300 ms | 500 ms |
|---|---|---|---|---|
| ik | 87 % (6.0°) | 59 % (8.8°) | 19 % (13.0°) | 3 % (19.6°) |
| jacobian | 64 % (7.2°) | 48 % (8.8°) | 13 % (13.3°) | 2 % (18.9°) |
| predictive | 83 % (5.8°) | 54 % (8.3°) | 18 % (13.2°) | 3 % (19.0°) |

The face is first seen after 2.2 s on average (many random trajectories start outside the image and are found by the scan). By speed (ik, L = 0): 0.0 to 0.5 m/s 100 % (0.76°), 0.5 to 1.0 m/s 89 % (5.38°), 1.0 to 1.5 m/s 69 % (13.29°).

### 5.3 Real settings (45°/s, 250°/s², 18 fps, pixel noise 8 px, detection 90 %, τ 80 ms as assumed before the identification) — `results/benchmark_real_seed2026_summary.txt`

| Strategy | L = 100 ms | L = 300 ms |
|---|---|---|
| ik | 34 % (12.9°, saturated 45 %) | 7 % (17.0°, saturated 53 %) |
| jacobian | 29 % (12.6°, saturated 38 %) | 6 % (16.8°, saturated 43 %) |
| predictive | 42 % (12.5°, saturated 40 %) | 8 % (16.8°, saturated 44 %) |

By speed (ik, L = 100 ms): 0.0 to 0.5 m/s 80 % (2.24°), 0.5 to 1.0 m/s 18 % (13.76°), 1.0 to 1.5 m/s 8 % (23.68°). When the camera looks at the face from the start (predictive, L = 300 ms): success 10 %, settled 14.4°, by speed 30 % / 2 % / 0 %; under the same conditions with L = 100 ms: 39 %, 10.9°, by speed 93 % / 18 % / 12 %.

### 5.4 Factor isolation (real settings, 9 trajectories at ≤ 0.5 m/s, camera on the face from the start)

| Factor changed | Success | Mean settled rms |
|---|---|---|
| Real settings unchanged (L 0.3 s) | 3/9 | 3.86° |
| Servos 3 rad/s, no acceleration limit | 4/9 | 3.10° |
| τ = 0 | 3/9 | 3.24° |
| 30 fps | 3/9 | 3.79° |
| No pixel noise, no missed detections | 3/9 | 3.86° |
| **L = 0.1 s** | **9/9** | **1.54°** |
| **L = 0** | **9/9** | **0.79°** |
| Second-order (acceleration) estimate | 0/9 | 5.13° |
| Velocity window 0.5 s | 3/9 | 4.08° |

### 5.5 Effect of the identified servo time constant — `results/benchmark_real_tau_seed2026_summary.txt`

Section 5.3 assumes τ = 80 ms. With the τ = 200 ms identified on the real arm (Section 6) in the world, the success rate under the same conditions is lower: the numbers of Section 5.3 were optimistic.

| Strategy | L = 100 ms: τ 80 → 200 ms | L = 300 ms: τ 80 → 200 ms |
|---|---|---|
| ik | 34 % → 14 % (12.9° → 15.5°) | 7 % → 2 % |
| jacobian | 29 % → 13 % (12.6° → 15.0°) | 6 % → 1 % |
| predictive | 42 % → 29 % (12.5° → 14.1°) | 8 % → 4 % |

The predictive strategy, which compensates the servo lag by prediction, degrades the least.

## 6. Identifying the servo model with a PINN (`pinn_servo.py`, `pinn_experiments.py`, `tau_study.py`)

**Why it is needed.** The predictive strategy aims $\tau + \Delta t\, (1 - \kappa)/\kappa$ ahead, so it needs the servo time constant $\tau$. It was first assumed to be 0.08 s. Three tracking sessions of the real arm are available (2026-11-03; commanded angle $u$ and actual angle $q$ of the pan joint, about 60 ms apart, 52 to 89 s long), and τ was identified from these logs.

**Method (inverse-problem PINN).** A network $q_\theta(t)$ (24 Fourier features of time + 3 hidden layers × 64, tanh) represents the joint angle, and $\tau$ is a **trainable parameter** (start value 0.05 s). The residual of the servo equation $\tau \dot{q} + q = u$ enters the loss.

$$\mathcal{L}_\mathrm{PDE} = \frac{1}{N_f} \sum_{j=1}^{N_f} \left[ \tau\, \dot{q}_\theta(t_j) + q_\theta(t_j) - u(t_j) \right]^2$$

$$\mathcal{L}_\mathrm{IC} = \left[ q_\theta(t_0) - q(t_0) \right]^2, \qquad \mathcal{L}_\mathrm{Data} = \frac{1}{N_d} \sum_{i=1}^{N_d} \left[ q_\theta(t_i) - q_i \right]^2$$

$$\mathcal{L} = \mathcal{L}_\mathrm{PDE} + 10\, \mathcal{L}_\mathrm{IC} + 1\, \mathcal{L}_\mathrm{Data}$$

$\dot{q}_\theta$ comes from automatic differentiation; the collocation points are 2000 random times plus the measurement times. Training: 3000 Adam steps, then 300 L-BFGS iterations.

**A problem on real data and its fix.** The first implementation found τ accurately on synthetic data but returned values scattered between 0.02 and 0.17 s on the real sessions (least squares: 0.18 to 0.25 s). There were two causes. (1) Early in training, before the network has learnt the signal, the optimiser lowers the residual by shrinking $\tau$ towards 0 ($q = u$ is a trivial solution). (2) When the network follows the measurement noise and quantisation (steps of 0.09°), $\dot{q}_\theta$ is contaminated, and noise in a regressor biases $\tau$ towards 0. Fix: τ is frozen for the first 800 steps, the data weight is lowered from 10 to 1, and the highest Fourier frequency is lowered from 2.5 Hz to 1 Hz.

**Results** (`results/pinn_servo_summary.txt`, `figures/pinn_servo_identification.png`)

| Experiment | Result |
|---|---|
| Synthetic check (true τ = 0.10 / 0.20 / 0.30 s, noise 0.1°) | PINN τ = 0.0995 / 0.2003 / 0.2995 s (error −0.5 / +0.2 / −0.2 %) |
| 3 real sessions (most active 20 s window) | PINN τ = 0.244 / 0.187 / 0.176 s, mean **0.202 s**; agrees with an independent least-squares grid search, 0.245 / 0.195 / 0.175 s |
| Sparse data (1 of 8 measurements given; rms error at the withheld samples) | Data-only NN 11.58° / 4.31° / 2.64°, linear interpolation 0.69° / 1.34° / 0.13°, **PINN 0.47° / 1.01° / 0.13°** (`figures/pinn_servo_sparse.png`) |
| Cross-validation (whole session reproduced by the ODE with the τ of the other two sessions; rms against the measurement) | Assumed τ = 0.08 s: 0.63° / 1.90° / 0.42° → identified τ: **0.36° / 1.07° / 0.22°** |

![Command, measurement and PINN curve of a real session, and the convergence of τ](figures/pinn_servo_identification.png)

![Data-only NN and PINN with sparse data](figures/pinn_servo_sparse.png)

A data-only network of the same architecture strays far between the given points, whereas the PINN fills the gaps using the servo equation and the logged command, and also returns τ (0.17 to 0.21 s even with sparse data).

**Effect on tracking accuracy** (`tau_study.py`, `results/tau_study_summary.txt`). In a world whose servos have the true τ = 0.20 s, the controller (predictive) believing τ = 0.08 s is compared with one believing the PINN value 0.20 s on the same 100 random trajectories (camera on the face from the start).

| Condition | Controller τ = 0.08 s (assumed) | Controller τ = 0.20 s (PINN) | Trajectories improved |
|---|---|---|---|
| oracle, servos 3 rad/s | success 54 %, settled 3.99° | **87 %, 1.60°** | 97 / 100 |
| oracle, servo limits of the real arm (45°/s) | 42 %, 9.06° (slow faces 90 %) | **52 %, 8.23° (slow faces 100 %)** | 75 / 100 |
| camera, real settings, L = 0.1 s | 22 %, 12.51° (slow faces 53 %) | **28 %, 12.17° (slow faces 77 %)** | 59 / 100 |
| camera, real settings, L = 0.3 s | 2 %, 16.37° | 4 %, 16.34° | 52 / 100 |

Example: for a 1.0 m/s sideways motion with true τ = 0.2 s, a controller believing 0.08 s settles at 6.77° and FAILS (`figures/tau_assumed_008_fail.png`), and one believing 0.20 s settles at 1.36° and SUCCEEDS (`figures/tau_identified_020_success.png`). With a detection latency of 0.3 s the latency dominates and correcting τ has almost no effect.

![Controller τ 0.08 s: FAIL](figures/tau_assumed_008_fail.png)

![Controller τ 0.20 s (PINN): SUCCESS](figures/tau_identified_020_success.png)

**Limits of the PINN.** The limits of the first-order model itself remain (speed limit of the servo, dead band, communication delay): on session 014608 the reproduction error is 1.07° even with the identified τ. Only the pan joint was identified, and the other joints are assumed to have the same τ. Training takes 1 to 2 minutes per session on a CPU, far slower than the least-squares grid search (under 1 second). The benefit of the PINN in this problem is not speed but that it recovers the signal and the parameter together from sparse measurements.

## 7. Engineering conclusions

1. **Detection latency dominates.** With the real settings even a slow person (≤ 0.5 m/s) is within 3° in only 3 of 9 cases at L = 0.3 s, but all 9 succeed at L = 0.1 s (30 % → 93 % on the 100 random trajectories). Idealising servo speed, servo lag, frame rate or pixel noise one at a time hardly changes the success rate. The 1 s oscillation observed on the real arm has the same cause (without compensation: `camera_lateral_nocompensation_fail.png`). Reducing the latency of the phone-to-PC path comes before any control improvement.
2. **Latency compensation helps only with a measured latency.** Reconstructing with the capture-time joint angles and extrapolating over the latency reduces the error of a constant-speed walk from 0.15 m (8.5° at 1 m) to within 3 cm. Believing a latency wrong by 0.4 s raises the error by more than 1.5 times.
3. **With servo lag, predictive compensation is decisive under oracle perception.** At τ = 100 ms: ik 40 %, jacobian 26 %, predictive 92 % (30 Hz). The gain of the proportional law must follow the rate, K = κ/Δt (steady-state error ω(1 − κ)/K).
4. **Second-order (acceleration) extrapolation helps only smooth motion.** It reduces the error of a sideways sway (0.8 m/s, L 0.3 s) from 12° to 1.9°, but makes stop-and-go and waypoint trajectories worse and is sensitive to noise. The default is constant-velocity extrapolation with a 0.3 s window.
5. **On slow servos the null-space motion must come after the task.** Joint-wise clipping let the image levelling (wrist roll ±75°) disturb the aim; scaling the task component as a whole and giving the null space only the remaining margin fixed it.
6. **A lost face must be searched for.** A robot with only a camera cannot know where a face outside the image is, so "lost 0.4 s after it should be visible but is not" and a pan scan that widens from the side of the loss, with a lift raster, are needed to cope with any trajectory file (a face walking in from behind is found in about 2 s). An early implementation that trusted an approximate estimate outside the image for 4 s chased a ghost 1.6 m away on a waypoint trajectory.
7. **The servo model must be measured.** The assumed τ = 0.08 s was less than half of the real value (0.20 s). With the PINN-identified value in the controller, success under oracle conditions rises from 54 % to 87 % and the error drops from 3.99° to 1.60°. Conversely, putting the real τ into the world lowers the success rate of the real settings (Section 5.5). Matching the model to the real arm makes the controller better and the predicted performance honest.
8. **Workspace.** The camera of the SO-101 reaches only 0.46 m, so keeping a distance is impossible and only aiming (2 constraints) is possible. A face within 0.3 m inside the arm's reach cannot be aimed at (fails with both oracle and camera perception).

**Limitations.** Dynamics (torque, inertia; gravity sag measured below 1°) and servo non-linearity are ignored; the first-order lag is an approximation; the face is a point of fixed width and false detections (background, torso) are not modelled; the latency is constant (on the real arm it varies from 35 ms to 1.7 s with the path); the benchmarks of Sections 5.1 to 5.4 were computed with the τ values used before the identification (0 to 100 ms), and results for τ = 200 ms appear only in Sections 5.5 and 6; the official URDF rounds π to 3.14159, tilting axes by 1e−5 rad, which the test tolerances allow for.

## 8. Example visualisations (`figures/`; the command and output of every figure are in `figures/README_figures.txt`)

- `success_lateral_predictive.png`, `.gif` — oracle, 0.8 m/s sideways, predictive, τ 50 ms: SUCCESS.
- `success_line_fast_ik.png`, `success_circle_fast_predictive.png` — oracle, 1.5 m/s: SUCCESS.
- `csv_noisy_predictive.png` — oracle, CSV trajectory + 2 cm noise and 10 % dropouts: SUCCESS.
- `fail_lateral_jacobian_lag100ms.png`, `fail_lateral_fast_ik_lag100ms.png` — oracle, τ 100 ms, 15 Hz: FAIL.
- `camera_csv_real_success.png`, `camera_line_slow_real_success.png/.gif` — real settings (including τ 0.20 s), slow person: SUCCESS.
- `camera_lateral_latency100_success.png` / `camera_lateral_latency300_fail.png` — the same 0.8 m/s sideways motion succeeds with 100 ms latency and FAILS with 300 ms (swinging ±13°).
- `camera_lateral_nocompensation_fail.png` — no latency compensation: a constant lag during the constant-speed phases.
- `camera_scan_from_behind.png/.gif` — face walking in from behind (`data/face_from_behind.csv`): found during the scan (orange), then tracked: SUCCESS.
- `camera_wander_latency100_success.png` — free 3-D motion (wander) at 0.5 m/s, latency 100 ms: found by the scan, then SUCCESS.
- `tau_assumed_008_fail.png` / `tau_identified_020_success.png` — true τ 0.2 s, 1.0 m/s sideways: controller τ 0.08 s FAILS, the PINN value 0.20 s SUCCEEDS.
- `pinn_servo_identification.png` — command, measurement and PINN curve of a real session and the convergence of τ. `pinn_servo_sparse.png` — NN vs PINN with sparse data.

![Tracking a slow walk with the real settings](figures/camera_line_slow_real_success.png)

![A face walking in from behind is found by the scan](figures/camera_scan_from_behind.png)

Each figure shows the pointing error (3° line; shading for out of view, scanning and no estimate), the face position seen by the camera (rectangle = field of view, orange = the controller's estimate) and the joint angles (solid actual, dotted command).

**Browser simulator** (`web/face_tracker_sim.html`, opens without a server). It updates, every control period, the 3-D arm with the camera view pyramid, the controller's estimated face (hollow circle), the camera image (3° target circle, delayed detection box, predicted aim point, SCANNING/COASTING labels), error and joint plots, joint-range bars and a verdict in the same format as Python. It offers the 11 trajectories, a `manual` mode where the face is dragged with the mouse, upload of a grader's CSV, switching between oracle and camera, sliders for every parameter and CSV export. `engine.js` is a port of the Python modules with the same formulas, constants and iteration order, and `tests/test_web_engine.py` checks the agreement with Python using node.

## 9. Deliverables and how to reproduce

Everything is reproduced by the commands in `README.md`: `python -m pytest tests` (134 tests), `python mutation_check.py`, `python make_figures.py` (figures and `figures/README_figures.txt`), `python pinn_experiments.py` (PINN experiments, needs PyTorch, about 15 minutes on a CPU), `python tau_study.py` (effect of τ, about 3 minutes), `python main.py benchmark ...` (tables of Section 5). The PINN can also be trained by uploading `notebooks/pinn_servo_colab.ipynb` to Google Colab and choosing "Run all" (the module and a session log are embedded in the notebook). Future work: a varying latency, a false-detection model, a τ for each joint, a webcam input mode.
