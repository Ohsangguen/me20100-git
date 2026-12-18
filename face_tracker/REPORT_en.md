# ME20100 Final Project — Face-Tracking Camera on the SO-101 Robot Arm

**Sanggeun Oh · 20220416** (final report, 2026-12-18)

## 1. Problem definition

**Objective.** A phone is mounted at the tip of an SO-101 robot arm (5 axes, Feetech STS3215 servos). At every control period the program computes joint angles so that the face of a person moving in front of the arm stays at the centre of the camera image. The arm, its servos and its camera are simulated instead of the real robot, and tracking performance is evaluated numerically. The robot does not know where the person is going: the trajectory is an input of the **world** (any CSV file), and the **controller** sees only camera detections and its own joint readings.

| | Content |
|---|---|
| Inputs | Robot parameters (official URDF), camera field of view 70°×55°, face trajectory $p_f(t)$ (11 generators or a CSV), control period $\Delta t$, servo time constant $\tau$, speed and acceleration limits, camera frame rate, detection latency $L$, detection probability, pixel noise |
| What the controller receives | **oracle**: the 3-D face position every period (for comparing control laws). **camera**: only the pixel $(u, v)$ and the face width in pixels, at the camera frame rate, a latency $L$ later, only while the face is in the image |
| Outputs | Per period: joint command $q_\mathrm{cmd}$ and actual angle $q_\mathrm{act}$, pointing error, saturation, lost and scan flags; plots and animations; SUCCESS/FAIL |
| Assumptions | Rigid links and revolute joints, no dynamics, servos are a first-order lag, pinhole camera, the face is a point of width 0.16 m, 0.35 to 1.5 m in front |
| Constraints | **C1** Whatever the control law asks for, the joint command never exceeds the angle, speed and acceleration limits (it brakes before a joint end) |
| Functional requirements | Verdict: the evaluation window runs from 1 s after the face is first in the image to the end. A run is a SUCCESS if this window is at least 2 s long, the rms pointing error in it is ≤ 3° and the face is out of view ≤ 1 % of the time (a shorter window cannot be judged and counts as FAIL). The weaker goal **in view** (out of view ≤ 1 % in the same window, whatever the error) is counted as well. The pointing error is the angle between the pose at time $t$ and the face at the same time. **F1** With ideal perception, a servo lag ≤ 100 ms and a control rate ≥ 30 Hz, at least 90 % of the random trajectories are a SUCCESS; for the experiment settings the success rate and the factors that set it are established by an evaluation on random trajectories. **F2** At a servo lag of 100 ms and 30 Hz, prediction (predictive) raises the success rate by at least 20 percentage points over the same control law without it (jacobian). **F3** The arm finds a lost face by itself. **F4** No exception on any valid trajectory file, and an invalid file is reported with its cause |
| Performance requirements | **P1** At 30 Hz the mean computation per period is ≤ $\Delta t/5$ = 6.67 ms and the slowest period stays within $\Delta t$ = 33 ms (running alone, acquisition of a face included; the rest of the period is left for communication and the servos). **P2** Same input and seed give the same result |

Reference values (settings and observations noted at the experiment with the real SO-101 + iPhone, 2026-11-03): 18 fps, detection latency 0.30 s, servo limits 45°/s and 250°/s², about 10 % missed detections. The servo time constant was identified as 0.20 s from the real logs (Section 6). These values form the `--real` preset. Of these, only the logging rate (13.7 to 17.8 Hz) and the time constant can be checked again from the session logs that were kept. The latency and the speed limit are settings of the experiment, and the logged pan commands are in places faster than 45°/s (maximum 32 to 90°/s per session), so the arm of the preset is on the slow side of the logged arm (`results/real_log_stats.txt`).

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

![Program structure](figures/architecture.png)

**Figure 1.** Program structure. The world (top) and the controller (bottom) are connected only by detections, joint readings and joint commands. On the right is the offline path that identifies the servo time constant from real logs.

**Data flow.** Every period `simulate` takes the true face position from the trajectory, captures a frame with `CameraModel.capture`, and passes only the detections whose latency has elapsed to `Tracker.step_camera`. The controller reconstructs and extrapolates the position with `FaceEstimator` and builds the command with `ik` and `kinematics`. The servo model updates the actual angles. The `Tracker` object holds the control law together with the servo model and, in oracle mode, the measurement noise, so the separation is not complete at the level of objects. What is separated is the information: the control law reads only detections and joint angles, never the trajectory or the true face position (a test checks this for the camera mode).

**Forward kinematics and camera.** $T_i = T_{i-1}\, T_{\mathrm{origin},i}\, \mathrm{Rot}(z, q_i)$. With the face direction $r = p_f - p_c$ in camera coordinates $f = R^\top r = (X, Y, Z)$,

$$\mathrm{yaw} = \operatorname{atan2}(X, Z), \qquad \mathrm{pitch} = \operatorname{atan2}(Y, Z), \qquad u = c_x + f_x \frac{X}{Z}, \quad v = c_y + f_y \frac{Y}{Z}$$

**Jacobians and inverse kinematics.** For the error $e = [\mathrm{yaw}, \mathrm{pitch}]^\top$ (2 constraints, 5 joints, 3 redundant),

$$J_{v,i} = z_i \times (p_c - o_i), \qquad \frac{\partial f}{\partial q_i} = -R^\top \left( z_i \times r + J_{v,i} \right)$$

$$\Delta q = J^{+}(-e) + \left( I - J^{+} J \right) \left[ k_\mathrm{null} (q_\mathrm{ref} - q) - k_\mathrm{level} \nabla c \right], \qquad J^{+} = J^\top \left( J J^\top + \lambda^2 I \right)^{-1}$$

$c(q)$ is a secondary objective that keeps the image horizontal. When the local iteration gets stuck at the joint limits, the two shoulder joints are scanned on a grid and the solve restarts. While a face is more than 45° outside the view (acquisition), this global solve is spread over the periods, 4 iterations and 20 grid points per period, so that the period budget holds (the arm cannot follow faster than its speed limit anyway).

**Control strategies.** `ik`: solve the inverse kinematics to convergence every period. `jacobian`: $\dot{q} = J^{+}(-K e)$, $K = \kappa/\Delta t$. `predictive`: aim at $p_f + \hat{v}\, h$ with the estimated velocity $\hat{v}$ and $h = \tau + \Delta t/\kappa$ (a law that removes a fraction $\kappa$ of the error per period lags $\Delta t/\kappa$ behind a moving target). Under the speed limit the aiming component is scaled as a whole, keeping its direction, and the null-space component gets only the remaining margin. With an acceleration limit the step $s$ of a period is kept within $\pm a$ of the previous step ($a = a_\mathrm{max} \Delta t^2$), and the command brakes early enough to stop within the distance $d$ left to a joint end, $s + s^2/(2a) \le d$.

**Servo and camera perception.**

$$q_\mathrm{act} \leftarrow q_\mathrm{act} + \left( 1 - e^{-\Delta t / \tau} \right) \left( q_\mathrm{cmd} - q_\mathrm{act} \right), \qquad |\Delta q| \le v_\mathrm{max}\, \Delta t$$

$$p = p_\mathrm{cam}\big(q(t_c)\big) + R\big(q(t_c)\big)\, Z \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix}, \qquad Z = \frac{f_x \cdot 0.16}{w}$$

A detection is reconstructed with the joint angles at its capture time $t_c$. The velocity is the least-squares slope over the last 0.3 s and the estimate is extrapolated over the latency. Up to the normal age of the newest detection (latency + one frame) the velocity is used in full; when detections are missing beyond that, the estimate coasts for 1.2 s with a fading velocity. When the face "should be visible but has not been for 0.4 s" it is declared lost and a scan that widens from the side where it was lost starts. A face narrower than 40 px in the image (about 5.5 m away) is not detected.

## 3. Why these algorithms

| Problem | Choice | Alternatives considered | Reason |
|---|---|---|---|
| Inverse kinematics | Damped least squares + null space | Closed-form IK; Jacobian transpose | With 2 constraints and 5 joints a closed-form solution is not unique. The pseudo-inverse lets the redundant freedoms be used in the null space, and damping prevents divergence at singularities. The transpose method converges slowly |
| Stalling at joint limits | Shoulder grid search, then restart | Global optimisation | The local method failed because of its start posture. Evaluating 120 start points is enough and deterministic |
| Servo lag | Prediction horizon $h = \tau + \Delta t/\kappa$ | Higher gain only; model predictive control | A higher gain causes saturation and oscillation. For a first-order lag one line of prediction removes the lag error, and model predictive control is excessive for the per-period budget |
| Face state estimate | Least-squares line over 0.3 s + latency extrapolation | Kalman filter; quadratic (acceleration) fit | Detections arrive irregularly at 18 fps with dropouts, so a window regression is simple and robust. The quadratic fit was worse (success on slow trajectories 11/67 → 0/67, `factor_isolation.py`) |
| Speed-limit allocation | Scale the aiming component as a whole | Clip joint by joint | Joint-wise clipping changes the direction; on slow servos the image levelling then disturbed the aim |
| Servo time constant | Least-squares grid search (main method) and PINN (comparison) | — | Least squares is enough for the single parameter $\tau$ (under 1 s, same value, Section 6). The PINN was compared to see whether it recovers signal and $\tau$ together from sparse measurements; its advantage turned out small |
| Data structures | NumPy arrays, a dataclass for the settings, a time-ordered queue for detections | — | A period consists of matrix operations of size 5×5 or less, which suits arrays; the latency is naturally a first-in-first-out queue |

## 4. Testing

All 175 pytest tests pass (`results/test_report.txt`). Expected values come from the URDF numbers, hand calculation, analytic solutions and numerical differentiation, never from the code under test.

| Level | Count | Representative cases and expected results |
|---|---|---|
| Unit | 78 | Normal: camera pose at $q = 0$ = product of the URDF origin transforms ($10^{-12}$); both Jacobians = numerical differentiation ($10^{-6}$); a point on the optical axis has yaw = pitch = 0 and pixel (960, 540). Limiting: field-of-view boundary, servo step response $10(1 - e^{-t/\tau})$. Edge: a point behind the camera is out of view, a face narrower than 40 px in the image is not detected, an unreachable face gives a flag and no exception, a broken CSV gives a clear error |
| Integration | 42 | Camera → estimator → controller → servo connected. Recorded error = angle between the pose at time $t$ and the face at $t$ (checked against a direct calculation); A 0.5 m/s face seen 0.3 s late is estimated $vL = 0.15$ m behind without compensation and within 3 cm with it; steady error $\omega/K$ of the proportional law; a face 60° outside the image is found by the scan; angle, speed and acceleration limits hold on 400 random command sequences (targets beyond the ranges included); bounded number of IK iterations per period during acquisition |
| System | 55 | One command line: trajectory file → SUCCESS/FAIL; shuffled columns, comments and uneven sampling accepted, a missing column and decreasing time rejected, a missing file reported in one line; nan, negative and out-of-range options and abbreviated options rejected; a face 100 m away is never detected and gives FAIL, a trajectory outside the workspace gives a warning; PINN training with no more steps than the frozen-$\tau$ phase rejected; an evaluation window under 2 s is not a SUCCESS; a period computed inside the 6.67 ms budget (also on a trajectory that starts behind the arm); a face entering from behind, a face leaving and returning; same seed = same result; the browser engine agrees with Python within $10^{-6}$ rad |

**Mutation check** (`mutation_check.py`). 34 realistic bugs (rotation order, a missing Jacobian term, servo lag ignored, speed limit doubled, no braking before a joint end, camera latency ignored, reconstruction with the current instead of the capture-time pose, a prediction horizon without the lag of the control law, the error recorded with the pose after the command, wrong sign in the PINN residual, and others) were inserted one at a time to see whether the tests fail. All 34 are caught. Beyond the tests passing, this is evidence that the tests detect bugs.

Whether each requirement is met is listed in the table at the end of Section 5.

## 5. Validation and results

**Checks against what is already known**

| Kind | Content |
|---|---|
| Analytical solutions | Servo step response and the steady lag $\tau \cdot$ slope for a ramp; steady error $\omega/K$ of the proportional law; estimate lag $vL$ for a constant-speed face |
| Limiting cases | With zero servo lag and $\kappa = 1$, `jacobian` lags exactly one period ($\omega\Delta t$) and `predictive` (horizon $\Delta t$) has no steady error; with zero camera latency and both modes starting with the camera on the face, the camera mode comes close to the oracle mode (ik 70 % vs 72 %, predictive 82 % vs 93 %; `results/benchmark_inview_seed2026_summary.txt`, `benchmark_camera_inview_lat0_seed2026_summary.txt`). The gap that remains for predictive comes from having to estimate the velocity from pixel detections at 18 fps |
| Invariants | Link lengths independent of the joint angles, $R^\top R = I$, angle, speed and acceleration limits kept in every period |
| Independent calculation | Jacobians by analytic formula and by numerical differentiation; the PINN time constant against a least-squares grid search (Section 6); the Python engine against the JS engine |
| Reference data | Dimensions and limits of the official URDF; three sessions logged on the real arm (Section 6) |
| Benchmark | 100 random trajectories (seed 2026, 0.3 to 1.5 m/s; the random numbers of trajectory $k$ come from the pair (seed, $k$), so two seeds share no trajectory). All tables below use the same 100; a trajectory shorter than 10 s is preceded by a stand-still phase at its start position so that it lasts 10 s (the whole motion then lies in the evaluation window even when the face first has to be found). The stand-still phase favours the verdict, so the verdict on the moving part alone is given as well, in the `moving` column of the result files and in Figure 2. Initial condition: the benchmark tables of Section 5 start from the home posture (in camera mode the face first has to be found by scanning); the factor isolation and the table of Section 6 start with the camera on the face. Repeated with 100 other trajectories (seed 2027), predictive with ideal perception gives 68 to 96 % (69 to 98 % with seed 2026), the first row of the camera table 71 / 42 / 17 / 2 %, and the experiment settings ($\tau$ 200 ms, $L$ = 0.3 s) 4 %: a cell moves by up to 15 percentage points (the standard error of a rate from 100 runs is at most 5 points) (`results/benchmark_*seed2027_summary.txt`). That is the uncertainty of the numbers below |

**Correction of the pointing-error definition.** Earlier versions recorded the pose *after* the command of a period had been applied against the face at the *start* of that period, which under-counted the error by the face motion of one period. The error is now the pose at time $t$ against the face at time $t$ (`tests/test_tracker.py` compares the recorded error with a direct calculation). With this definition the steady error of the proportional law matches the analytic $\omega/K$, and the prediction horizon becomes $\tau + \Delta t/\kappa$, one period longer (Section 2). All results were recomputed after the fix; the success rates fell most for the strategies without compensation ($\tau$ = 100 ms, 30 Hz: ik 66 → 49 %, jacobian 50 → 37 %, predictive 96 → 88 %).

**Oracle perception** (success rate at 15/30/60 Hz) — `results/benchmark_seed2026_summary.txt`

| Strategy | $\tau$ = 0 ms | 50 ms | 100 ms |
|---|---|---|---|
| ik | 73 / 89 / 97 % | 63 / 72 / 84 % | 41 / 49 / 52 % |
| jacobian | 42 / 73 / 89 % | 36 / 53 / 67 % | 26 / 37 / 46 % |
| **predictive** | 87 / 97 / 98 % | 82 / 93 / 98 % | 69 / 88 / 97 % |

The in-view rate is 92 to 98 % in all 27 cells. Judged on the moving part alone, predictive stays at 86 to 98 % at 30 to 60 Hz (60 to 83 % at 15 Hz), while at $\tau$ = 100 ms ik falls to 18 to 29 % and jacobian to 7 to 22 %: the more a strategy lags, the more it was helped by the stand-still phase.

**Camera perception** (predictive, 18 fps, 30 Hz; success rate / in-view rate, settled rms error in brackets) — `results/benchmark_camera_seed2026_summary.txt`, `benchmark_real_tau_seed2026_summary.txt`

| Condition | $L$ = 0 ms | 100 ms | 300 ms | 500 ms |
|---|---|---|---|---|
| Servos 3 rad/s, $\tau$ 50 ms | 75 / 93 % (8.0°) | 49 / 87 % (11.6°) | 18 / 69 % (16.3°) | 5 / 54 % (22.5°) |
| Experiment settings (45°/s, 8 px noise, 90 % detection), $\tau$ 80 ms | — | 27 / 70 % (15.5°) | 8 / 61 % (19.7°) | — |
| Experiment settings, identified $\tau$ 200 ms | — | 24 / 69 % (16.3°) | 6 / 57 % (20.2°) | — |

With the experiment settings the 3° criterion is met in 6 % of the runs, but the face stays in view in 57 %. When the camera starts on the face these are 10 % and 60 %, and for the 37 slow faces (≤ 0.5 m/s) 24 % and 84 % (`results/tau_study_summary.txt`). With the experiment settings the arm mostly keeps a slow face in the image but not within 3° of its centre. Judged on the moving part alone, $L$ = 300 ms in the first row gives 7 %, not 18 %. The face actually moves (faster than 0.05 m/s) in 39 to 45 % of the evaluation window on average, and in about 60 % of the moving part (`moving_share` column of the result files).

![Benchmark overview](figures/benchmark_overview.png)

**Figure 2.** Benchmark overview (drawn from the result files). Left: success rate with ideal perception against servo time constant and control rate. Right: camera perception (predictive) against detection latency: success rate, success rate on the moving part alone, and in-view rate.

**Factor isolation** (`factor_isolation.py`; experiment settings, the 67 trajectories at ≤ 0.5 m/s among the 200 of seeds 2026 and 2027, camera on the face at the start; 95 % confidence intervals in brackets): 11/67 with the experiment settings unchanged (16 %, 9 to 27 %). Reducing the detection latency to 0.1 s gives **40/67** (60 %, 48 to 71 %), and to 0 gives **48/67** (72 %). Removing the servo lag gives 28/67 (42 %, 31 to 54 %), fast servos 29/67 (43 %). Raising the frame rate to 30 fps gives 13/67 (19 %) and removing noise and missed detections 15/67 (22 %), whose intervals overlap that of the unchanged settings. With the servo speed and detection rate of the logs (90°/s, 10 fps) the result is the same, 12/67 (18 %). The face stays in view in 53 to 61 of 67. The largest factor is the detection latency, the servos (lag and speed limit) come second, and the quality of the image shows no effect.

**Comparison with the real logs** (`real_log_stats.py`, `results/real_log_stats.txt`). The three real sessions (52 to 89 s) hold no ground-truth face position, so the same trajectory cannot be replayed in the simulator. What can be compared is how far the detected face was from the image centre. With the field of view of the simulated camera (70° × 55°), the pointing error while the face was detected has an rms of 6.6 to 12.3° and a median of 3.3 to 6.5° per session, and it was within 3° for 14 to 42 % of the detections. Measured the same way in the simulation, over the periods with the face in the image only, the settled rms is 6.1° on average for the 67 slow faces with the experiment settings and 6.0° with the servo speed and detection rate of the logs (`results/factor_isolation.txt`, column rms in view). The errors are of the same size, and on the real arm too the 3° criterion was not met most of the time. The face speed in the real sessions is unknown and the field of view of the phone was not measured, so this is a comparison of magnitude, not a validation. The detection statistics also differ from the preset. Only 18 to 49 % of the logged rows hold a detection, the median gap between detections is 0.09 to 0.11 s (about 10 Hz), and detections follow each other within 0.5 s for 36 to 93 % of a session. The logs do not separate a face outside the image from a missed detection, so the 10 % miss rate and the 18 fps cannot be confirmed from them, and the preset may have denser detections than the real arm had. The variant with the detection rate and servo speed of the logs, however, gives the same success rate and rms as the experiment settings (factor isolation above), so this difference does not change the conclusions.

**Noise and model errors** (`results/benchmark_noisy_seed2026_summary.txt`, `model_error_study.py`). With 2 cm position noise and 10 % dropouts on the ideal perception, the success rate of predictive ($\tau$ 50 ms, 30 Hz) falls from 93 % to 41 %. With camera perception ($L$ = 0.1 s, the 37 slow trajectories, camera on the face at the start) and one error at a time in the controller's model, a field of view wrong by ±10 % or a mounting angle wrong by up to 5° leaves 33 of 37 unchanged. A latency wrong by −0.03 to +0.04 s still gives 32 to 33 of 37. Believed too short, the result degrades gradually, 17/37 at −0.05 s and 11/37 at −0.07 s; believed too long, it gives **0/37** from +0.05 s on. A latency believed too long makes the reconstruction use joint readings older than the real capture time, the reconstructed position then moves with the arm, and this grows into an oscillation. When the latency is not known exactly, erring on the short side is safer.

![Tracking a slow walk with the experiment settings](figures/camera_line_slow_real_success.png)

**Figure 3.** A run with the experiment settings on a slow walk (0.3 m/s): pointing error with the 3° target, the face as seen by the camera, joint angles (command and actual). Success is uncommon with the experiment settings (11 of 67 slow trajectories, factor isolation); this run is one of those uncommon successes, not a typical result. The large error before the face is found and in the second after (the first 2.5 s or so) lies outside the evaluation window.

The commands and outputs of 15 successful and unsuccessful tracking examples are in `figures/README_figures.txt`. The browser simulator (`web/face_tracker_sim.html`) opens without a server and shows the same verdict live.

**Are the requirements met?**

| Requirement | How it was checked | Result | Verdict |
|---|---|---|---|
| C1 limits | Invariant tests over every period, on 400 random command sequences (targets beyond the ranges included) and on random trajectories | 0 violations of angle, speed or acceleration | Met |
| F1 range | Oracle and camera benchmarks (100 trajectories), `tau_study.py`, `factor_isolation.py` | Ideal perception, predictive: 88 to 98 % at 30 to 60 Hz (87 to 96 % with seed 2027) and 69 to 87 % at 15 Hz for $\tau \le 100$ ms; 84 % at $\tau$ = 200 ms (camera on the face at the start). Experiment settings: 6 % overall from the home posture; with the camera on the face at the start 10 % overall and 24 % for slow faces (≤ 0.5 m/s), 62 % for slow faces at $L$ = 0.1 s; the factors are established by the factor isolation | **Partly met.** The 90 % target is met in 5 of the 6 cells; at $\tau$ = 100 ms and 30 Hz it is 88 % (87 % with seed 2027). The success rate with the experiment settings and its factors are established, and that rate is low |
| F2 prediction | Strategies compared in the same benchmark, $\tau$ = 100 ms, 30 Hz | ik 49 %, jacobian 37 %, predictive 88 % (moving part alone: 26 / 16 / 86 %); with seed 2027 jacobian 38 %, predictive 87 % | Met (+51 points, +49 with seed 2027) |
| F3 search | A face 60° outside the image, a face entering from behind, a face leaving and returning; acquisition times of the camera benchmark | Acquired again in the three specified cases. Of the 100 random trajectories ($L$ = 0.3 s) 96 are acquired (median 1.8 s, maximum 5.8 s) and 4 are not found within 10 s | Met for the specified cases; 96 % of the random trajectories |
| F4 arbitrary files | 8 trajectory-file tests, command-line error test | No exception; an invalid file gives a one-line error | Met |
| P1 computation time | `profile_run.py` (a trajectory that starts in view and one that starts behind the arm), CPU-time test, test of the iterations per period during acquisition | Mean 2.2 to 4.0 ms per period (budget 6.67 ms), slowest period 23 ms (maximum over all periods of 7 repetitions, limit 33 ms). The computation per period is 3.3 to 4.2 ms whatever the control rate, so the camera mode exceeds the budget at 60 Hz (3.33 ms) and both modes exceed it at 100 Hz (2 ms) | Met at 30 Hz (on mains power); the $\Delta t/5$ condition holds up to about 48 Hz |
| P2 reproducibility | Same seed run twice; Python engine = JS engine | Identical | Met |

## 6. Identifying the servo model with a PINN

The predictive strategy aims $\tau$ ahead, so a wrong $\tau$ makes the aim lag. It was first assumed to be 0.08 s. It was then identified from three sessions of the real arm (commanded angle $u$ and actual angle $q$, about 60 ms apart, 52 to 89 s long; the identification uses the 20 s of each session in which the pan command moves most). The single parameter $\tau$ is found by a least-squares grid search in under 1 s, so that is the main method; it was also identified with a physics-informed neural network (PINN) for comparison. In the PINN a network $q_\theta(t)$ (Fourier features + 3 hidden layers × 64) represents the angle and $\tau$ is a **trainable parameter**.

$$\mathcal{L} = \underbrace{\frac{1}{N_f} \sum_{j} \left[ \tau\, \dot{q}_\theta(t_j) + q_\theta(t_j) - u(t_j) \right]^2}_{\mathcal{L}_\mathrm{PDE}} + 10 \underbrace{\left[ q_\theta(t_0) - q(t_0) \right]^2}_{\mathcal{L}_\mathrm{IC}} + \underbrace{\frac{1}{N_d} \sum_{i} \left[ q_\theta(t_i) - q_i \right]^2}_{\mathcal{L}_\mathrm{Data}}$$

**A problem on real data.** The first implementation was accurate on synthetic data but returned 0.02 to 0.17 s on the real sessions. Before the network had learnt the signal, the optimiser lowered the residual by shrinking $\tau$ to 0 ($q = u$ is a trivial solution), and a $\dot{q}_\theta$ that followed the measurement noise biased $\tau$ towards 0. It was fixed by freezing $\tau$ for the first 800 steps, lowering the data weight and limiting the Fourier features to 1 Hz.

| Experiment | Result |
|---|---|
| Synthetic check (true $\tau$ = 0.10 / 0.20 / 0.30 s) | 0.0995 / 0.2003 / 0.2995 s |
| Three real sessions | 0.244 / 0.187 / 0.176 s, mean **0.20 s**; agrees with least squares, 0.245 / 0.195 / 0.175 s |
| Sparse data (1 of 8 measurements given), error at the withheld samples | Data-only NN 11.6° / 4.3° / 2.6°, linear interpolation 0.69° / 1.34° / 0.13° → **PINN 0.47° / 1.01° / 0.13°**. For the signal alone the PINN is only slightly better than linear interpolation; its advantage is that it also yields $\tau$ (0.21 / 0.17 / 0.18 s) from the same sparse data |
| Cross-validation (whole session reproduced with the $\tau$ of the other sessions) | Assumed 0.08 s: 0.63° / 1.90° / 0.42° → identified: **0.36° / 1.07° / 0.22°** |

![A real session and the PINN](figures/pinn_servo_identification.png)

**Figure 4.** Left: command, measured angle, PINN curve and the response with the assumed 0.08 s for a real session. Right: convergence of $\tau$ during training (start value 0.05 s).

**Effect on tracking accuracy** (`tau_study.py`; world with true $\tau$ = 0.20 s, the same 100 trajectories, camera on the face at the start; success rate and settled rms error, in brackets the success rate of the 37 slow faces at ≤ 0.5 m/s)

| Condition | Controller $\tau$ = 0.08 s | Controller $\tau$ = 0.20 s (PINN) |
|---|---|---|
| oracle, servos 3 rad/s | 55 %, 4.55° (70 %) | **84 %, 2.79°** (97 %) |
| oracle, servo limits of the real arm (45°/s) | 36 %, 9.52° (68 %) | 48 %, 8.84° (89 %) |
| camera, experiment settings, $L$ = 0.1 s | 22 %, 13.28° (51 %) | 25 %, 13.65° (62 %) |
| camera, experiment settings, $L$ = 0.3 s | 9 %, 16.70° (22 %) | 10 %, 16.96° (24 %) |

With oracle perception the identified value is clearly better in success rate and rms (with fast servos the error drops on 93 of 100 trajectories). With the camera and the experiment settings the difference in success rate (22 → 25 %, 9 → 10 %) is within the uncertainty and the rms is even 0.3 to 0.4° larger (the error drops on 39 to 46 of 100). With the experiment settings the servo speed limit and the detection latency bind first, so the accuracy of $\tau$ does not show.

## 7. Computation time and profiling (`profile_run.py`, `results/profile_summary.txt`)

Environment: the PINN experiments ran on a Google Colab CPU runtime (2 logical cores), everything else on a laptop CPU (22 logical cores). Python 3.13, NumPy. Every value below is a measurement recorded in the result files. The computation times (one tracking run, tests, benchmarks, factor isolation, model errors) were measured on 2026-12-17 and 18 on mains power. On battery the same laptop took about 8 ms per period (measured on 2026-12-15), 2.5 times as long, and exceeded the budget; the state of the machine on the day of measurement also changes the times by up to a factor of two.

| Job | Time |
|---|---|
| One tracking run (two trajectories of 10 to 12 s, 301 to 361 periods), world included, 7 repetitions | 0.65 to 1.46 s = **mean 2.2 to 4.0 ms per period** (budget 6.67 ms). The slowest period of a run is 6.0 to 16 ms in the quietest of the 7 runs and 8.3 to 23 ms as the maximum over all 7 (limit 33 ms). Includes a trajectory that starts behind the arm and has an acquisition phase |
| Other control rates (predictive, shortest of 5) | Per period 3.4 to 4.2 ms at 30 Hz, 3.3 to 3.7 ms at 60 Hz, 3.6 ms at 100 Hz. The computation per period does not depend on the rate, so the budget $\Delta t/5$ is kept at 30 Hz, only just by the oracle mode at 60 Hz (3.30 ms against 3.33 ms), and not at 100 Hz |
| Benchmarks, 100 random trajectories (parallel) | oracle 2700 runs 359 s; camera 1200 runs 221 s; experiment settings 1200 runs 155 s. The repetition with seed 2027 took 438 s, 214 s and 184 s |
| Whole test suite, 175 tests | 103 s (including the two tests that train a PINN) |
| **PINN training**, one session (3000 Adam + 300 L-BFGS, CPU) | 98 to 104 s (`results/pinn_servo.json`, Colab); 115 to 131 s in the notebook run (notebook output) |
| All PINN experiments (9 PINN trainings, 3 data-only NN trainings) | 924 s (about 15 minutes) |
| Effect of the identified $\tau$, `tau_study.py` (800 runs, parallel) | 168 s |
| Factor isolation, `factor_isolation.py` (670 runs, parallel) | 176 s |
| Sensitivity to model errors, `model_error_study.py` (555 runs, parallel) | 95 s |
| Least-squares grid search (baseline of the PINN) | under 1 s |
| Sum of all jobs above (with all 12 benchmarks) | 3260 s = about 54 minutes |

**Profiling result** (cProfile; camera mode, experiment settings, predictive, 361 periods)

| Function | Share of cumulative time | Calls per period |
|---|---|---|
| `kinematics.frames` (forward kinematics) | 76 % | 21.9 |
| `kinematics.axis_angle_to_matrix` (rotation matrix) | 48 % | 109.6 |
| `tracker.level_gradient` (numerical gradient of the levelling objective) | 35 % | 1.0 |
| `perception`, `ik`, `trajectories` together (own time) | under 2 % | — |

The bottleneck is not the control law but the **repeated forward kinematics**: about 22 calls per period, 10 of them for the finite-difference gradient of the levelling objective. Replacing that gradient by an analytic formula, or caching the transforms of a posture, would cut the time per period substantially. The current mean of 2.2 to 4.0 ms is, however, inside the 6.67 ms budget, and a change would alter validated code, so this part **was not optimised**. The price is that the $\Delta t/5$ condition holds only up to a control rate of about 48 Hz. The one place that really exceeded the budget was fixed: with the face behind the arm the global inverse kinematics used to be solved completely within one period, which put those periods over the 33 ms limit (about 66 ms when measured before the fix; that value was not kept in a result file, but the corresponding mutant in `mutation_check.py` restores the state and a test catches it); spreading the solve over the periods brought it to 2.6 ms with the same acquisition time. In the benchmarks, with a process on every core, a period takes 3.3 to 17 ms on average and mostly exceeds the budget (ms/period column of the result files); that is wall time on shared cores, and a benchmark has no real-time constraint.

## 8. Conclusions and limitations

1. **Delay dominates, and the detection latency is the largest part.** With the experiment settings 53 of 67 slow faces stay in view, but only 11 (16 %) meet the 3° criterion. A detection latency of 0.1 s gives 60 % and zero latency 72 %; removing the servo lag or using fast servos gives 42 to 43 %. Idealising the frame rate or the noise gives 19 to 22 %, a difference inside the interval. Reducing the phone-to-PC latency comes first, the servos second.
2. **Latency compensation works only with a measured latency.** Reconstructing with the capture-time pose and extrapolating reduces a lag of 0.15 m to within 3 cm. (`tests/test_camera_tracking.py`). A latency believed wrong by −0.03 to +0.04 s has no effect, but believed 0.05 s too long it makes all 37 slow trajectories fail, while believed too short it degrades gradually (`results/model_error_study.txt`). An error in the latency is far more dangerous than one in the field of view or the mounting angle, and an unknown latency is better set on the short side.
3. **Predictive compensation is decisive under servo lag.** At $\tau$ = 100 ms and 30 Hz: ik 49 %, jacobian 37 %, predictive 88 %. On the moving part alone the gap widens to 26 %, 16 % and 86 %.
4. **The servo model must be measured.** The assumed 0.08 s was less than half of the real 0.20 s. With the identified value in the controller the success rate rises from 55 % to 84 % with fast servos and from 36 % to 48 % with the servo limits of the real arm. Conversely, with the real value in the world, the predicted success rate of the experiment settings falls from 27 % to 24 %. Matching the model to the real arm makes the controller better and the prediction honest.
5. **A lost face must be searched for.** A robot with only a camera cannot know where a face outside the image is, so a loss decision and a scan are needed to cope with arbitrary trajectories.

**Limitations.** Dynamics and servo non-linearity are ignored; the first-order lag is an approximation (the reproduction error of one session is 1.07° even with the identified value); only the pan joint was identified; the face is a point of fixed width and false detections are not modelled; the latency is constant (it varies on the real arm); the real logs hold no true face position, so simulation and real arm could not be compared on the same trajectory and only the size of the image error was compared (Section 5); the latency and the speed limit of `--real` are settings of the experiment that the logs do not confirm; the detection rate (90 %) and the frame rate (18 fps) of the preset are not confirmed by the logs either; the success rate is sensitive to the stand-still phase in front of a trajectory (the verdict on the moving part alone is given as well); the verdict puts no upper bound on the time needed to find the face (the acquisition time is printed separately); the oracle table and the first row of the camera table were computed with the $\tau$ used before the identification (0 to 100 ms), and results for $\tau$ = 200 ms are in the last row of the camera table and in Section 6.

## 9. How to reproduce

Everything is reproduced by the commands in `README.md`: `python -m pytest tests`, `python mutation_check.py`, `python main.py benchmark …` (Section 5), `python factor_isolation.py`, `python real_log_stats.py` and `python model_error_study.py` (Section 5), `python pinn_experiments.py` and `python tau_study.py` (Section 6), `python profile_run.py` (Section 7), `python make_figures.py` (figures). The PINN can also be trained by running `notebooks/pinn_servo_colab.ipynb` in Colab. Example inputs are in `data/` and the random seeds are fixed. Changes are tracked with Git (`git log`; repository https://github.com/Ohsangguen/me20100-git).

**References.** SO-101 URDF: TheRobotStudio, SO-ARM100 repository, `so101_new_calib.urdf`. PINN: M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks", *Journal of Computational Physics* 378 (2019) 686–707.
