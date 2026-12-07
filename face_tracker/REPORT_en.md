# ME20100 Final Project — Face-Tracking Camera on the SO-101 Robot Arm

**Sanggeun Oh · 20220416** (final report, 2026-12-07)

## 1. Problem definition

**Objective.** A phone is mounted at the tip of an SO-101 robot arm (5 axes, Feetech STS3215 servos). At every control period the program computes joint angles so that the face of a person moving in front of the arm stays at the centre of the camera image. The arm, its servos and its camera are simulated instead of the real robot, and tracking performance is evaluated numerically. The robot does not know where the person is going: the trajectory is an input of the **world** (any CSV file), and the **controller** sees only camera detections and its own joint readings.

| | Content |
|---|---|
| Inputs | Robot parameters (official URDF), camera field of view 70°×55°, face trajectory $p_f(t)$ (11 generators or a CSV), control period $\Delta t$, servo time constant $\tau$, speed and acceleration limits, camera frame rate, detection latency $L$, detection probability, pixel noise |
| What the controller receives | **oracle**: the 3-D face position every period (for comparing control laws). **camera**: only the pixel $(u, v)$ and the face width in pixels, at the camera frame rate, a latency $L$ later, only while the face is in the image |
| Outputs | Per period: joint command $q_\mathrm{cmd}$ and actual angle $q_\mathrm{act}$, pointing error, saturation, lost and scan flags; plots and animations; SUCCESS/FAIL |
| Assumptions | Rigid links and revolute joints, no dynamics, servos are a first-order lag, pinhole camera, the face is a point of width 0.16 m, 0.35 to 1.5 m in front |
| Constraints | Joint angle, speed and acceleration limits are never violated at the command stage |
| Functional requirements | From 1 s after the face is first in the image: rms pointing error ≤ 3° and out of view ≤ 1 % (= SUCCESS); the arm finds a lost face by itself; no exception on any valid trajectory file |
| Performance requirements | One period computed in ≤ $\Delta t/5$ (6.67 ms at 30 Hz); same input and seed give the same result |

Reference values measured on the real SO-101 + iPhone (2026-11-03): 18 fps, detection latency 0.30 s, servos at 45°/s and 250°/s², about 10 % missed detections. The servo time constant was identified as 0.20 s from the real logs (Section 6). These values form the `--real` preset.

## 2. Design and implementation

| Module | Responsibility |
|---|---|
| `kinematics.py` | Forward kinematics, geometric Jacobian, pinhole projection, pointing error and its analytic Jacobian (pure functions) |
| `ik.py` | Damped least-squares inverse kinematics, null-space secondary objectives, joint limits, global initial search |
| `perception.py` | World side: `CameraModel` (frame rate, latency queue, detection probability, noise). Controller side: `FaceEstimator` (3-D reconstruction, velocity estimate, latency extrapolation, loss decision) |
| `tracker.py` | Three control strategies, speed and acceleration limits, scan after loss, servo model |
| `trajectories.py` | 11 face-trajectory generators and the CSV loader |
| `simulate.py`, `benchmark.py` | World loop (trajectory → camera → controller → servo → record) and metrics; evaluation on grids of random trajectories |
| `pinn_servo.py` | PINN that identifies the servo time constant from real logs (Section 6) |
| `main.py`, `visualize.py`, `web/` | Command line, plots and GIFs, browser simulator (a JS port of the same formulas) |

**Data flow.** Every period `simulate` takes the true face position from the trajectory, captures a frame with `CameraModel.capture`, and passes only the detections whose latency has elapsed to `Tracker.step_camera`. The controller reconstructs and extrapolates the position with `FaceEstimator` and builds the command with `ik` and `kinematics`. The servo model updates the actual angles. The controller object never refers to the trajectory or to the true state of the world.

**Forward kinematics and camera.** $T_i = T_{i-1}\, T_{\mathrm{origin},i}\, \mathrm{Rot}(z, q_i)$. With the face direction $r = p_f - p_c$ in camera coordinates $f = R^\top r = (X, Y, Z)$,

$$\mathrm{yaw} = \operatorname{atan2}(X, Z), \qquad \mathrm{pitch} = \operatorname{atan2}(Y, Z), \qquad u = c_x + f_x \frac{X}{Z}, \quad v = c_y + f_y \frac{Y}{Z}$$

**Jacobians and inverse kinematics.** For the error $e = [\mathrm{yaw}, \mathrm{pitch}]^\top$ (2 constraints, 5 joints, 3 redundant),

$$J_{v,i} = z_i \times (p_c - o_i), \qquad \frac{\partial f}{\partial q_i} = -R^\top \left( z_i \times r + J_{v,i} \right)$$

$$\Delta q = J^{+}(-e) + \left( I - J^{+} J \right) \left[ k_\mathrm{null} (q_\mathrm{ref} - q) - k_\mathrm{level} \nabla c \right], \qquad J^{+} = J^\top \left( J J^\top + \lambda^2 I \right)^{-1}$$

$c(q)$ is a secondary objective that keeps the image horizontal. When the local iteration gets stuck at the joint limits, the two shoulder joints are scanned on a grid and the solve restarts.

**Control strategies.** `ik`: solve the inverse kinematics to convergence every period. `jacobian`: $\dot{q} = J^{+}(-K e)$, $K = \kappa/\Delta t$. `predictive`: aim at $p_f + \hat{v}\, h$ with the estimated velocity $\hat{v}$ and $h = \tau + \Delta t\,(1-\kappa)/\kappa$. Under the speed limit the aiming component is scaled as a whole, keeping its direction, and the null-space component gets only the remaining margin.

**Servo and camera perception.**

$$q_\mathrm{act} \leftarrow q_\mathrm{act} + \left( 1 - e^{-\Delta t / \tau} \right) \left( q_\mathrm{cmd} - q_\mathrm{act} \right), \qquad |\Delta q| \le v_\mathrm{max}\, \Delta t$$

$$p = p_\mathrm{cam}\big(q(t_c)\big) + R\big(q(t_c)\big)\, Z \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix}, \qquad Z = \frac{f_x \cdot 0.16}{w}$$

A detection is reconstructed with the joint angles at its capture time $t_c$. The velocity is the least-squares slope over the last 0.3 s and the estimate is extrapolated over the latency. When detections stop, the estimate coasts for 1.2 s with a fading velocity; when the face "should be visible but has not been for 0.4 s" it is declared lost, and the arm scans in widening sweeps starting on the side where it was lost.

## 3. Why these algorithms

| Problem | Choice | Alternatives considered | Reason |
|---|---|---|---|
| Inverse kinematics | Damped least squares + null space | Closed-form IK; Jacobian transpose | With 2 constraints and 5 joints a closed-form solution is not unique. The pseudo-inverse lets the redundant freedoms be used in the null space, and damping prevents divergence at singularities. The transpose method converges slowly |
| Stalling at joint limits | Shoulder grid search, then restart | Global optimisation | The local method failed because of its start posture. Evaluating 120 start points is enough and deterministic |
| Servo lag | Prediction horizon $h = \tau + \Delta t(1-\kappa)/\kappa$ | Higher gain only; model predictive control | A higher gain causes saturation and oscillation. For a first-order lag one line of prediction removes the lag error, and model predictive control is excessive for the per-period budget |
| Face state estimate | Least-squares line over 0.3 s + latency extrapolation | Kalman filter; quadratic (acceleration) fit | Detections arrive irregularly at 18 fps with dropouts, so a window regression is simple and robust. The quadratic fit was worse on stop-and-go trajectories (success 3/9 → 0/9) |
| Speed-limit allocation | Scale the aiming component as a whole | Clip joint by joint | Joint-wise clipping changes the direction; on slow servos the image levelling then disturbed the aim |
| Servo time constant | PINN with a trainable time constant | Least-squares grid search | Least squares is far faster and gives the same value (Section 6). The PINN recovers signal and parameter together even from sparse measurements. Least squares is kept as the independent check of the PINN |
| Data structures | NumPy arrays, a dataclass for the settings, a time-ordered queue for detections | — | A period consists of matrix operations of size 5×5 or less, which suits arrays; the latency is naturally a first-in-first-out queue |

## 4. Testing

All 134 pytest tests pass (`results/test_report.txt`). Expected values come from the URDF numbers, hand calculation, analytic solutions and numerical differentiation, never from the code under test.

| Level | Count | Representative cases and expected results |
|---|---|---|
| Unit | 76 | Normal: camera pose at $q = 0$ = product of the URDF origin transforms ($10^{-12}$); both Jacobians = numerical differentiation ($10^{-6}$); a point on the optical axis has yaw = pitch = 0 and pixel (960, 540). Limiting: field-of-view boundary, servo step response $10(1 - e^{-t/\tau})$. Edge: a point behind the camera is out of view, an unreachable face gives a flag and no exception, a broken CSV gives a clear error |
| Integration | 31 | Camera → estimator → controller → servo connected. A 0.5 m/s face seen 0.3 s late is estimated $vL = 0.15$ m behind without compensation and within 3 cm with it; steady error $\omega(1-\kappa)/K$ of the proportional law; a face 60° outside the image is found by the scan; limits hold for every command sequence |
| System | 27 | One command line: trajectory file → SUCCESS/FAIL; shuffled columns, comments and uneven sampling accepted, a missing column and decreasing time rejected; a face entering from behind, a face leaving and returning; same seed = same result; the browser engine agrees with Python within $10^{-6}$ rad |

**Mutation check** (`mutation_check.py`). 24 realistic bugs (rotation order, a missing Jacobian term, servo lag ignored, speed limit doubled, camera latency ignored, reconstruction with the current instead of the capture-time pose, wrong sign in the PINN residual, and others) were inserted one at a time to see whether the tests fail. All 24 are caught. Beyond the tests passing, this is evidence that the tests detect bugs.

**Requirements covered.** 3° and 1 % criterion → benchmark verdicts (Section 5). Limits → invariants checked every period. Finds the face by itself → scan tests. Arbitrary files → trajectory-file tests. Computation time and reproducibility → Section 7 and seed tests.

## 5. Validation and results

**Checks against what is already known**

| Kind | Content |
|---|---|
| Analytical solutions | Servo step response and the steady lag $\tau \cdot$ slope for a ramp; steady error $\omega(1-\kappa)/K$ of the proportional law; estimate lag $vL$ for a constant-speed face |
| Limiting cases | With zero servo lag and $\kappa = 1$, `jacobian` = `predictive`; with zero camera latency the camera mode matches the oracle mode under the same servo conditions (ik 87 % vs 88 %) |
| Invariants | Link lengths independent of the joint angles, $R^\top R = I$, angle, speed and acceleration limits kept in every period |
| Independent calculation | Jacobians by analytic formula and by numerical differentiation; the PINN time constant against a least-squares grid search (Section 6); the Python engine against the JS engine |
| Reference data | Dimensions and limits of the official URDF; three sessions logged on the real arm (Section 6) |
| Benchmark | 100 random trajectories (seed 2026, 0.3 to 1.5 m/s), tables below |

**Oracle perception** (success rate at 15/30/60 Hz) — `results/benchmark_seed2026_summary.txt`

| Strategy | $\tau$ = 0 ms | 50 ms | 100 ms |
|---|---|---|---|
| ik | 99 / 99 / 99 % | 92 / 88 / 81 % | 53 / 40 / 39 % |
| jacobian | 56 / 90 / 96 % | 40 / 53 / 60 % | 18 / 26 / 27 % |
| **predictive** | 93 / 98 / 99 % | 88 / 94 / 97 % | 78 / 92 / 95 % |

**Camera perception** (predictive, 18 fps, 30 Hz; settled rms error in brackets) — `results/benchmark_camera_seed2026_summary.txt`, `benchmark_real_tau_seed2026_summary.txt`

| Condition | $L$ = 0 ms | 100 ms | 300 ms | 500 ms |
|---|---|---|---|---|
| Servos 3 rad/s, $\tau$ 50 ms | 83 % (5.8°) | 54 % (8.3°) | 18 % (13.2°) | 3 % (19.0°) |
| Real settings (45°/s, 8 px noise, 90 % detection), $\tau$ 80 ms | — | 42 % (12.5°) | 8 % (16.8°) | — |
| Real settings, identified $\tau$ 200 ms | — | 29 % (14.1°) | 4 % (19.3°) | — |

**Factor isolation** (real settings, 9 trajectories at ≤ 0.5 m/s): 3/9 as measured. Idealising servo speed, $\tau$, frame rate or pixel noise one at a time gives 3 to 4 of 9. Reducing only the detection latency to 0.1 s gives **9/9**.

![Tracking a slow walk with the real settings: pointing error, face seen by the camera, joint angles](figures/camera_line_slow_real_success.png)

The commands and outputs of 15 successful and unsuccessful examples are in `figures/README_figures.txt`. The browser simulator (`web/face_tracker_sim.html`) opens without a server and shows the same verdict live.

## 6. Identifying the servo model with a PINN

The predictive strategy aims $\tau$ ahead, so a wrong $\tau$ makes the aim lag. It was first assumed to be 0.08 s. It was then identified with a physics-informed neural network from three sessions of the real arm (commanded angle $u$ and actual angle $q$, about 60 ms apart, 52 to 89 s long). A network $q_\theta(t)$ (Fourier features + 3 hidden layers × 64) represents the angle and $\tau$ is a **trainable parameter**.

$$\mathcal{L} = \underbrace{\frac{1}{N_f} \sum_{j} \left[ \tau\, \dot{q}_\theta(t_j) + q_\theta(t_j) - u(t_j) \right]^2}_{\mathcal{L}_\mathrm{PDE}} + 10 \underbrace{\left[ q_\theta(t_0) - q(t_0) \right]^2}_{\mathcal{L}_\mathrm{IC}} + \underbrace{\frac{1}{N_d} \sum_{i} \left[ q_\theta(t_i) - q_i \right]^2}_{\mathcal{L}_\mathrm{Data}}$$

**A problem on real data.** The first implementation was accurate on synthetic data but returned 0.02 to 0.17 s on the real sessions. Before the network had learnt the signal, the optimiser lowered the residual by shrinking $\tau$ to 0 ($q = u$ is a trivial solution), and a $\dot{q}_\theta$ that followed the measurement noise biased $\tau$ towards 0. It was fixed by freezing $\tau$ for the first 800 steps, lowering the data weight and limiting the Fourier features to 1 Hz.

| Experiment | Result |
|---|---|
| Synthetic check (true $\tau$ = 0.10 / 0.20 / 0.30 s) | 0.0995 / 0.2003 / 0.2995 s |
| Three real sessions | 0.244 / 0.187 / 0.176 s, mean **0.20 s**; agrees with least squares, 0.245 / 0.195 / 0.175 s |
| Sparse data (1 of 8 measurements given), error at the withheld samples | Data-only NN 11.6° / 4.3° / 2.6° → **PINN 0.47° / 1.01° / 0.13°** |
| Cross-validation (whole session reproduced with the $\tau$ of the other sessions) | Assumed 0.08 s: 0.63° / 1.90° / 0.42° → identified: **0.36° / 1.07° / 0.22°** |

![Command, measurement and PINN curve of a real session, and the convergence of the time constant](figures/pinn_servo_identification.png)

**Effect on tracking accuracy** (`tau_study.py`; world with true $\tau$ = 0.20 s, the same 100 trajectories)

| Condition | Controller $\tau$ = 0.08 s | Controller $\tau$ = 0.20 s (PINN) |
|---|---|---|
| oracle, servos 3 rad/s | success 54 %, 3.99° | **87 %, 1.60°** |
| camera, real settings, $L$ = 0.1 s, slow faces | 53 % | **77 %** |
| camera, real settings, $L$ = 0.3 s | 2 % | 4 % |

## 7. Computation time and profiling (`profile_run.py`, `results/profile_summary.txt`)

Environment: laptop CPU with 22 logical cores, Python 3.13, NumPy.

| Job | Time |
|---|---|
| One tracking run (12 s trajectory, 361 periods), world included | 0.80 to 0.99 s = **2.2 to 2.8 ms per period** (budget 6.67 ms) |
| Benchmarks, 100 random trajectories (parallel) | oracle 2700 runs 270 s; camera 1200 runs 250 s; real settings 600 runs 141 s, 1200 runs 127 s |
| Whole test suite, 134 tests | 216 s (of which the two tests that train a PINN take about 160 s) |
| **PINN training**, one session (3000 Adam + 300 L-BFGS, CPU) | 53 to 75 s alone; 237 to 266 s inside the experiment script |
| All PINN experiments (12 trainings) | about 35 minutes |
| Least-squares grid search (baseline of the PINN) | under 1 s |

**Profiling result** (cProfile; camera mode, real settings, predictive, 361 periods)

| Function | Share of cumulative time | Calls per period |
|---|---|---|
| `kinematics.frames` (forward kinematics) | 76 % | 21.9 |
| `kinematics.axis_angle_to_matrix` (rotation matrix) | 48 % | 109.6 |
| `tracker.level_gradient` (numerical gradient of the levelling objective) | 35 % | 1.0 |
| `perception`, `ik`, `trajectories` together | under 2 % | — |

The bottleneck is not the control law but the **repeated forward kinematics**: about 22 calls per period, 10 of them for the finite-difference gradient of the levelling objective. Replacing that gradient by an analytic formula, or caching the transforms of a posture, would cut the time per period substantially. The current 2.2 to 2.8 ms is, however, inside the 6.67 ms budget, and a change would alter validated code, so **no optimisation was made**. In the benchmarks, with 22 processes at once, a period takes 4 to 7 ms, but there is no real-time constraint there.

## 8. Conclusions and limitations

1. **Detection latency dominates.** With the real settings even a slow person succeeds in only 3 of 9 cases at $L$ = 0.3 s and in 9 of 9 at 0.1 s. Idealising the servos, the frame rate or the noise changes almost nothing. Reducing the phone-to-PC latency comes before any control improvement.
2. **Latency compensation works only with a measured latency.** Reconstructing with the capture-time pose and extrapolating reduces a lag of 0.15 m to within 3 cm. Believing a latency wrong by 0.4 s raises the error by more than 1.5 times.
3. **Predictive compensation is decisive under servo lag.** At $\tau$ = 100 ms and 30 Hz: ik 40 %, jacobian 26 %, predictive 92 %.
4. **The servo model must be measured.** The assumed 0.08 s was less than half of the real 0.20 s. With the identified value in the controller the success rate rises from 54 % to 87 %. Conversely, with the real value in the world, the predicted success rate of the real settings falls from 42 % to 29 %. Matching the model to the real arm makes the controller better and the prediction honest.
5. **A lost face must be searched for.** A robot with only a camera cannot know where a face outside the image is, so a loss decision and a scan are needed to cope with arbitrary trajectories.

**Limitations.** Dynamics and servo non-linearity are ignored; the first-order lag is an approximation (the reproduction error of one session is 1.07° even with the identified value); only the pan joint was identified; the face is a point of fixed width and false detections are not modelled; the latency is constant (it varies on the real arm); the oracle table and the first row of the camera table were computed with the $\tau$ used before the identification (0 to 100 ms), and results for $\tau$ = 200 ms are in the last row of the camera table and in Section 6.

## 9. How to reproduce

Everything is reproduced by the commands in `README.md`: `python -m pytest tests`, `python mutation_check.py`, `python main.py benchmark …` (Section 5), `python pinn_experiments.py` and `python tau_study.py` (Section 6), `python profile_run.py` (Section 7), `python make_figures.py` (figures). The PINN can also be trained by running `notebooks/pinn_servo_colab.ipynb` in Colab. Example inputs are in `data/` and the random seeds are fixed. Changes are tracked with Git (`git log`; repository https://github.com/Ohsangguen/me20100-git).
