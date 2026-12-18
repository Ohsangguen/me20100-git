# ME20100 Final Project — Face-Tracking Camera on the SO-101 Robot Arm

**Sanggeun Oh · 20220416** (final report, 2026-12-18)

## 1. Problem definition

**Objective.** A phone camera at the tip of an SO-101 robot arm (5 axes, Feetech STS3215 servos) has to keep the face of a person moving in front of it at the centre of the image; the program computes the joint angles for this at every control period. The arm, servos and camera are simulated with models, and tracking performance is evaluated numerically. The face trajectory is an input of the **world** (any CSV file), and the **controller** sees only camera detections and its own joint readings.

| | Content |
|---|---|
| Inputs | Official URDF, field of view 70°×55°, face trajectory $p_f(t)$ (11 generators or a CSV), control period $\Delta t$, servo time constant $\tau$ with speed and acceleration limits, camera frame rate, detection latency $L$, detection probability, pixel noise |
| Perception modes | **oracle**: the 3-D face position every period (for comparing control laws). **camera**: only while the face is in the image, at the frame rate, a latency $L$ later: the pixel $(u, v)$ and the face width in pixels |
| Outputs | Per period: joint command $q_\mathrm{cmd}$, actual angle $q_\mathrm{act}$, pointing error, saturation, lost and scan flags; plots, animations, SUCCESS/FAIL |
| Assumptions | Rigid links, no dynamics, servos are a first-order lag, pinhole camera, the face is a point of width 0.16 m (0.35 to 1.5 m in front) |
| Verdict | The pointing error is the angle between the pose at time $t$ and the face at time $t$. From 1 s after the face is first in the image to the end (at least 2 s), rms error ≤ 3° and out of view ≤ 1 % make a SUCCESS. The weaker goal **in view** (out of view ≤ 1 %) is counted as well. The verdict ignores the time needed to find the face and the error before it (the time the face first enters the image is printed separately, and a warning is printed when the evaluation window is shorter than half the run) |
| Requirements | **C1** Joint commands never exceed the angle, speed and acceleration limits. **F1** With ideal perception, $\tau$ ≤ 100 ms and at least 30 Hz, at least 90 % of random trajectories are a SUCCESS. **F2** At $\tau$ = 100 ms and 30 Hz, prediction (predictive) beats the same law without it (jacobian) by at least 20 percentage points. **F3** A lost face is found again without help. **F4** No exception on any valid trajectory file, and an invalid file is reported with its cause. **A1** (analysis goal) The success rate of the experiment settings is measured, and the factors that set it are found by changing one at a time. **P1** At 30 Hz the mean computation per period is ≤ $\Delta t/5$ = 6.67 ms and the slowest period ≤ 33 ms (the rest is left for communication and the servos). **P2** Same input and seed give the same result |

The **experiment settings** (`--real`) are the settings and observations noted at the experiment with the real SO-101 + iPhone on 2026-11-03: 18 fps, detection latency 0.30 s, servos at 45°/s and 250°/s², about 10 % missed detections, time constant 0.20 s (identified in Section 6). Of these, only the time constant agrees with the logs that were kept; the servo speed and the detection rate differ from them (comparison table in Section 5).

## 2. Design and implementation

![Program structure](figures/architecture.png)

**Figure 1.** Program structure. The world (top) and the controller (bottom) are connected only by detections, joint readings and joint commands. On the right is the offline path that identifies the servo time constant.

**Modules and data flow.** `kinematics` (forward kinematics, Jacobians, projection; pure functions), `ik` (inverse kinematics), `perception` (world-side `CameraModel`, controller-side `FaceEstimator`), `tracker` (control strategies, limits, scan, servo model), `trajectories` (trajectories and CSV), `simulate` and `benchmark` (world loop, metrics, evaluation on random trajectories), `pinn_servo` (Section 6), `main`, `visualize` and `web/` (command line, plots, a browser simulator with the same formulas). Every period `simulate` takes the true face position from the trajectory, captures a frame with `CameraModel.capture`, and passes only the detections whose latency has elapsed to `Tracker.step_camera`. The controller reconstructs and extrapolates the position and builds the command, and the servo model updates the actual angles. The `Tracker` object also holds the servo model and the oracle noise, so the separation is not complete at the level of objects. The control law, however, never reads the trajectory or the true position (a test checks this).

**Camera and inverse kinematics.** $T_i = T_{i-1}\, T_{\mathrm{origin},i}\, \mathrm{Rot}(z, q_i)$. With the face direction $r = p_f - p_c$ in camera coordinates $f = R^\top r = (X, Y, Z)$, the error is $e = [\operatorname{atan2}(X, Z), \operatorname{atan2}(Y, Z)]^\top$ and the pixel $u = c_x + f_x X/Z$, $v = c_y + f_y Y/Z$. With 2 constraints and 5 joints, damped least squares is combined with null-space secondary objectives (a level image $c(q)$, a reference posture).

$$\frac{\partial f}{\partial q_i} = -R^\top \left( z_i \times r + z_i \times (p_c - o_i) \right), \qquad \Delta q = J^{+}(-e) + \left( I - J^{+} J \right) \left[ k_\mathrm{null} (q_\mathrm{ref} - q) - k_\mathrm{level} \nabla c \right], \quad J^{+} = J^\top \left( J J^\top + \lambda^2 I \right)^{-1}$$

When the local iteration gets stuck at the joint limits, the two shoulder joints are scanned on a grid and the solve restarts. While the face is being found, this solve is spread over several periods to keep the computation budget.

**Control strategies.** `ik` solves the inverse kinematics to convergence every period. `jacobian` is $\dot{q} = J^{+}(-K e)$, $K = \kappa/\Delta t$. `predictive` aims at $p_f + \hat{v}\, h$ with the estimated velocity $\hat{v}$ and $h = \tau + \Delta t/\kappa$: the servo lag $\tau$ plus the lag $\Delta t/\kappa$ that a law removing a fraction $\kappa$ of the error per period keeps behind a moving target. The speed limit scales the aiming component down while keeping its direction. The acceleration limit keeps the change of the per-period step within $a_\mathrm{max}\Delta t^2$, and the command brakes early before a joint end.

**Servo and camera perception.**

$$q_\mathrm{act} \leftarrow q_\mathrm{act} + \left( 1 - e^{-\Delta t / \tau} \right) \left( q_\mathrm{cmd} - q_\mathrm{act} \right),\ |\Delta q| \le v_\mathrm{max} \Delta t, \qquad p = p_\mathrm{cam}\big(q(t_c)\big) + R\big(q(t_c)\big)\, Z \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix},\ Z = \frac{0.16 f_x}{w}$$

A detection is reconstructed with the joint angles at its capture time $t_c$ (interpolated linearly between the readings before and after). The velocity is the least-squares slope of the detections of the last 0.3 s, and the estimate is extrapolated over the age of the detection. When detections are missing beyond their normal age (latency + one frame), the velocity fades over 1.2 s. When the face "should be visible but has not been for 0.4 s" it is declared lost, and a scan that widens from the side where it was lost starts. A face narrower than 40 px (about 5.5 m away) is not detected.

## 3. Why these algorithms

| Problem | Choice | Alternatives considered | Reason |
|---|---|---|---|
| Inverse kinematics | Damped least squares + null space | Closed form; Jacobian transpose | With redundant joints the solution is not unique. The redundant freedoms serve the secondary objectives, and damping prevents divergence at singularities. The transpose method converges slowly |
| Servo lag | Prediction horizon $h = \tau + \Delta t/\kappa$ | Higher gain; model predictive control | A higher gain causes saturation and oscillation. For a first-order lag one line of prediction is enough, and model predictive control is excessive for the period budget |
| Face state estimate | Line fit over 0.3 s + extrapolation | Kalman filter; quadratic fit | Detections arrive irregularly with dropouts, so a window regression is simple and robust. The quadratic fit lowered success on slow trajectories from 11/67 to 0/67 |
| Speed-limit allocation | Scale the aiming component as a whole | Clip joint by joint | Joint-wise clipping changes the direction and disturbed the aim |
| Servo time constant | Least-squares grid search (main), PINN (comparison) | — | Least squares (under 1 s) is enough for one parameter. The PINN was compared to see whether it recovers signal and $\tau$ together from sparse measurements |
| Data structures | NumPy arrays, a settings dataclass, a FIFO queue of detections | — | A period consists of matrix operations of size 5×5 or less, and the latency is naturally a first-in-first-out queue |

## 4. Testing

All 180 pytest tests pass (`results/test_report.txt`). Expected values come from the URDF numbers, hand calculation, analytic solutions and numerical differentiation, never from the code under test.

| Level | Count | Representative cases and expected results |
|---|---|---|
| Unit | 80 | Camera pose at $q = 0$ = product of the URDF origin transforms ($10^{-12}$); both Jacobians = numerical differentiation ($10^{-6}$); a point on the optical axis is at pixel (960, 540); servo step response $10(1 - e^{-t/\tau})$; interpolation of joint readings; a face behind the camera or under 40 px is not detected; a broken CSV gives a clear error |
| Integration | 42 | Recorded pointing error = direct calculation; a 0.5 m/s face seen 0.3 s late is $vL$ = 0.15 m behind without compensation and within 3 cm with it; steady error $\omega/K$ of the proportional law; a face 60° outside the image is found by the scan; angle, speed and acceleration limits hold on 400 random command sequences |
| System | 58 | One command line: trajectory file → SUCCESS/FAIL; invalid files (missing column, decreasing or repeated time, non-numeric value) and invalid options give a one-line error; an evaluation window under 2 s is a FAIL; a period computed inside the budget; a face entering from behind; same seed = same result (bit for bit); stored benchmark rows reproduced; browser engine = Python engine ($10^{-6}$ rad) |

**Mutation check** (`mutation_check.py`). 35 realistic bugs (rotation order, a missing Jacobian term, servo lag ignored, camera latency ignored, reconstruction with the current instead of the capture-time pose, joint readings not interpolated, a prediction horizon one period short, the error recorded with the pose after the command, and others) were inserted one at a time; the tests catch all 35.

## 5. Validation and results

| Kind | Content |
|---|---|
| Analytical solutions | Servo step and ramp responses; steady error $\omega/K$ of the proportional law; estimate lag $vL$ for a constant-speed face |
| Limiting cases | With zero servo lag and $\kappa = 1$, `jacobian` lags exactly $\omega\Delta t$ and `predictive` has no steady error. With the camera mode matched to the oracle mode, 30 fps (= control rate), no noise, zero latency, and the camera on the face at the start, ik gives the same success rate, 72 % vs 72 %, but a settled rms of 4.11° vs 3.39°; predictive keeps a gap, 85 % vs 93 % (4.01° vs 1.85°). The two modes estimate the velocity differently (camera: regression over 0.3 s of detections; oracle: smoothed difference of positions every period); whether this causes the gap was not checked (`results/benchmark_camera_inview_lat0_fps30_seed2026_summary.txt`, `benchmark_inview_seed2026_summary.txt`) |
| Invariants | Link lengths independent of the joint angles, $R^\top R = I$, angle, speed and acceleration limits kept in every period |
| Independent calculation | Jacobians (analytic vs numerical), $\tau$ (PINN vs least squares), engines (Python vs JS) |
| Reference data | Dimensions and limits of the official URDF; three sessions logged on the real arm |

**Evaluation method.** 100 random trajectories (seed 2026, 0.3 to 1.5 m/s). A trajectory shorter than 10 s is preceded by a stand-still phase at its start position so that it lasts 10 s. The stand-still phase favours the verdict, so the verdict on the moving part alone (`moving`) is given as well; the face actually moves (faster than 0.05 m/s) in 39 to 45 % of the evaluation window on average. With 100 other trajectories (seed 2027) a cell moves by up to 15 percentage points (`results/benchmark_*seed2027_summary.txt`). Two conditions on the same trajectories are compared with an exact McNemar test (success) and a sign test (error).

**Oracle perception** (success rate at 15/30/60 Hz; `results/benchmark_seed2026_summary.txt`)

| Strategy | $\tau$ = 0 ms | 50 ms | 100 ms |
|---|---|---|---|
| ik | 73 / 89 / 97 % | 63 / 72 / 84 % | 41 / 49 / 52 % |
| jacobian | 42 / 73 / 89 % | 36 / 53 / 67 % | 26 / 37 / 46 % |
| **predictive** | 87 / 97 / 98 % | 82 / 93 / 98 % | 69 / 88 / 97 % |

The in-view rate is 92 to 98 % in all 27 cells. On the moving part alone predictive stays at 86 to 98 % at 30 to 60 Hz, while ik at $\tau$ = 100 ms falls to 18 to 29 % and jacobian to 7 to 22 %.

**Camera perception** (predictive, 18 fps, 30 Hz; success rate / in-view rate, settled rms in brackets; `results/benchmark_camera_seed2026_summary.txt`, `benchmark_real_tau_seed2026_summary.txt`)

| Condition | $L$ = 0 ms | 100 ms | 300 ms | 500 ms |
|---|---|---|---|---|
| Servos 3 rad/s, $\tau$ 50 ms | 75 / 93 % (8.0°) | 49 / 87 % (11.6°) | 18 / 69 % (16.3°) | 5 / 54 % (22.5°) |
| Experiment settings, $\tau$ 80 ms | — | 27 / 70 % (15.5°) | 8 / 61 % (19.7°) | — |
| Experiment settings, identified $\tau$ 200 ms | — | 24 / 69 % (16.3°) | 6 / 57 % (20.2°) | — |

With the experiment settings only 6 % meet the 3° criterion, but the face stays in view in 57 %. For slow faces (≤ 0.5 m/s) with the camera on the face from the start these are 24 % and 84 % (`results/tau_study_summary.txt`). The arm keeps a slow face in the image, but not within 3° of its centre.

![Benchmark overview](figures/benchmark_overview.png)

**Figure 2.** Left: success rate with ideal perception against servo time constant and control rate. Right: camera perception (predictive) against detection latency: success rate, success rate on the moving part alone, and in-view rate.

**Factor isolation** (`factor_isolation.py`; experiment settings, the 67 trajectories at ≤ 0.5 m/s of both seeds, camera on the face at the start, 95 % confidence intervals in brackets, $p$ from a McNemar test against the unchanged settings). The unchanged settings give 11/67 (16 %, 9 to 27 %). A detection latency of 0.1 s gives **40/67** (60 %, 48 to 71 %, $p$ < 0.001), and zero latency 48/67. Removing the servo lag or using fast servos gives 28 to 29 of 67 (42 to 43 %, $p$ < 0.001). 30 fps (13/67, $p$ = 0.69) and no noise or missed detections (15/67, $p$ = 0.22) make no significant difference. **The detection latency is the largest factor, the servos come second.**

**Comparison with the real logs** (`real_log_stats.py`). The three real sessions hold only the commands and measured angles of two joints, pan and wrist, and the pixel position of the detected face. The real controller moved only these two joints, so it is not the 5-axis controller, and without the true face position the same trajectory cannot be replayed. Only the settings and the magnitude of the image error are compared.

| Item | Experiment settings (`--real`) | Real logs (3 sessions) |
|---|---|---|
| Detection | 18 fps, 10 % missed | 18 to 49 % of the logged rows (time with the face outside the image included), median interval 0.09 to 0.11 s (about 10 Hz) |
| Pan servo speed | 45°/s | commands up to 32 to 90°/s, measured up to 48 to 188°/s |
| Detection latency / time constant | 0.30 s / 0.20 s | not logged / 0.18 to 0.24 s (Section 6) |
| Image error rms while detected | 6.0 to 6.1° for slow faces | 6.6 to 12.3° (within 3° for 14 to 42 %) |

The servo speed and the detection rate do not agree with the logs. The variant with the logged values (90°/s, 10 fps) gives 12/67, no different from the unchanged settings ($p$ = 1.0), so the conclusions do not depend on these two values. The detection latency, to which the conclusions are most sensitive, cannot be checked from the logs. The image error of the simulation is smaller than even the smallest real session, so the simulation may be optimistic (a comparison of magnitude that assumes the phone has the field of view of the simulated camera).

**Noise and model errors** (`model_error_study.py`). With 2 cm position noise and 10 % dropouts on the ideal perception, predictive ($\tau$ 50 ms, 30 Hz) falls from 93 % to 41 %. With camera perception ($L$ = 0.1 s, the 37 slow trajectories) and one error at a time in the controller's model, a field of view wrong by ±10 % or a mounting angle wrong by 5° leaves 33/37 unchanged. A latency wrong by up to ±0.03 s also gives 33/37; beyond that the result degrades fast, more so when the latency is believed too long (+0.04 s 23/37, +0.05 s 0/37; −0.05 s 27/37, −0.07 s 2/37). Believed too long, the latency makes the reconstruction use a pose older than the capture and extrapolate further, so the reconstructed position moves with the arm and this grows into an oscillation.

![Tracking a slow walk with the experiment settings](figures/camera_line_slow_real_success.png)

**Figure 3.** One run with the experiment settings on a slow walk (0.3 m/s): pointing error with the 3° target, the face as seen by the camera, joint angles. Success is uncommon with the experiment settings (11 of 67 slow trajectories); this run is one of those uncommon successes. The first 2.5 s or so (before the face is found and the second after) lie outside the evaluation window. The commands and outputs of 15 successful and unsuccessful examples are in `figures/README_figures.txt`.

**Are the requirements met?**

| Requirement | Result | Verdict |
|---|---|---|
| C1 | 0 angle, speed or acceleration violations in every period of 400 random command sequences and of 10 random trajectories (4 of them with the experiment settings, acceleration limit included) | Met |
| F1 | Ideal perception, predictive, $\tau \le$ 100 ms: 88 to 98 % at 30 to 60 Hz (87 to 96 % with seed 2027), 69 to 87 % at 15 Hz | **Partly met.** 5 of 6 cells reach 90 %; $\tau$ = 100 ms at 30 Hz gives 88 % (87 % with seed 2027) |
| F2 | $\tau$ = 100 ms, 30 Hz: ik 49 %, jacobian 37 %, predictive 88 % (moving part alone 26 / 16 / 86 %); with seed 2027 jacobian 38 %, predictive 87 % | Met (+51 points, +49 with seed 2027) |
| F3 | A face 60° outside the image, a face entering from behind and a face leaving and returning are all found again. Starting from the neutral posture, the scan brings the face into the image on 96 of 100 random trajectories (median 1.8 s, maximum 5.9 s; before the first detection, so the same for every strategy and latency). The error is within 3° after a median of 2.4 s and at most 6.3 s (predictive, $L$ = 0.3 s) | Met for the specified cases; 96 % of random trajectories |
| F4 | 9 trajectory-file tests and command-line error tests: no exception, an invalid file is reported with its cause in one line | Met |
| A1 | Experiment settings: 6 % overall, 24 % for slow faces. A detection latency of 0.1 s gives 60 % for slow faces, idealised servos 42 to 43 % (factor isolation) | Met |
| P1 | Mean 1.3 to 2.4 ms per period, slowest period 12.3 ms (maximum over all periods of 7 repetitions). The computation per period is 1.8 to 2.1 ms whatever the control rate | Met at 30 Hz (on mains power). $\Delta t/5$ holds up to about 50 to 85 Hz, depending on the measurement |
| P2 | Same seed run twice gives bit-identical results, Python engine = JS engine, `reproduce_check.py` re-runs rows of the 13 stored benchmarks and finds every field except the wall-clock time unchanged (`results/reproduce_check.txt`, also a test) | Met |

## 6. Identifying the servo model with a PINN

The predictive strategy aims $\tau$ ahead, so a wrong $\tau$ makes the aim lag. It was first assumed to be 0.08 s. It was then identified from three sessions of the real arm (commanded angle $u$ and actual angle $q$ about 60 ms apart; the 20 s of each session in which the pan command moves most). A single $\tau$ is found by a least-squares grid search in under 1 s, so that is the main method. For comparison it was also identified with a physics-informed neural network (PINN): a network $q_\theta(t)$ (Fourier features + 3 hidden layers × 64) represents the angle and $\tau$ is a trainable parameter.

$$\mathcal{L} = \frac{1}{N_f} \sum_{j} \left[ \tau\, \dot{q}_\theta(t_j) + q_\theta(t_j) - u(t_j) \right]^2 + 10 \left[ q_\theta(t_0) - q(t_0) \right]^2 + \frac{1}{N_d} \sum_{i} \left[ q_\theta(t_i) - q_i \right]^2$$

On the real sessions the first implementation scattered $\tau$ over 0.02 to 0.17 s: before the network had learnt the signal, $\tau$ shrank towards 0 to lower the residual ($q = u$ is a trivial solution). Freezing $\tau$ for the first 800 steps, lowering the data weight and limiting the Fourier features to 1 Hz fixed it.

| Experiment | Result |
|---|---|
| Synthetic check (true $\tau$ = 0.10 / 0.20 / 0.30 s) | 0.0995 / 0.2003 / 0.2995 s |
| Three real sessions | 0.244 / 0.187 / 0.176 s, mean **0.20 s**; agrees with least squares, 0.245 / 0.195 / 0.175 s |
| Sparse data (1 of 8 given), error at the withheld samples | Data-only NN 11.6° / 4.3° / 2.6°, linear interpolation 0.69° / 1.34° / 0.13°, **PINN 0.47° / 1.01° / 0.13°**. For the signal the PINN is only slightly better than interpolation; its advantage is that it also yields $\tau$ (0.21 / 0.17 / 0.18 s) from the same data |
| Cross-validation (whole session reproduced with the $\tau$ of the other sessions) | Assumed 0.08 s: 0.63° / 1.90° / 0.42°; identified: **0.36° / 1.07° / 0.22°** |

![A real session and the PINN](figures/pinn_servo_identification.png)

**Figure 4.** Left: command, measured angle, PINN curve and the response with the assumed 0.08 s for a real session. Right: convergence of $\tau$ during training.

**Effect on tracking** (`tau_study.py`; world with true $\tau$ = 0.20 s, the same 100 trajectories, camera on the face at the start; success rate, settled rms, in brackets the success rate of the 37 slow faces)

| Condition | Controller $\tau$ = 0.08 s | Controller $\tau$ = 0.20 s |
|---|---|---|
| oracle, servos 3 rad/s | 55 %, 4.55° (70 %) | **84 %, 2.79°** (97 %) |
| oracle, servo limits of the real arm (45°/s) | 36 %, 9.52° (68 %) | 48 %, 8.84° (89 %) |
| camera, experiment settings, $L$ = 0.1 s | 22 %, 13.28° (51 %) | 25 %, 13.65° (62 %) |
| camera, experiment settings, $L$ = 0.3 s | 9 %, 16.70° (22 %) | 10 %, 16.96° (24 %) |

With oracle perception the identified value is clearly better (with fast servos the error drops on 93 of 100 trajectories, 30 runs turn to success and 1 to failure, $p$ < 0.001). With the camera and the experiment settings the change in successes is not significant ($p$ = 0.38 and 1.0), and at $L$ = 0.3 s the error even drops on only 39 of 100 trajectories (sign test $p$ = 0.035, 0.26° larger on average). The servo speed limit and the detection latency bind first, and predicting further ahead with the correct $\tau$ seems to amplify the noise instead (the cause was not checked).

## 7. Computation time and profiling (`profile_run.py`, `results/profile_summary.txt`)

The PINN experiments ran on a Google Colab CPU (2 logical cores), everything else on a laptop CPU (22 logical cores), Python 3.13, NumPy. The values in the table are measurements recorded in the result files, taken on 2026-12-17 and 18 on mains power. Measurements on the same laptop differed by a factor of about 2: the earlier one (`results/profile_summary.txt` of Git commit 0acc779) gave 2.2 to 4.0 ms per period and exceeded the budget at 60 and 100 Hz. On battery even 30 Hz exceeds the budget. The ms/period in the benchmark summary files (up to 15 ms) was measured while many runs shared the processor, so it is not used for P1.

| Job | Time |
|---|---|
| One tracking run (2 trajectories × 2 perception modes × 3 strategies, 301 to 361 periods, 7 repetitions) | **Mean 1.3 to 2.4 ms per period** (budget 6.67 ms). Slowest period 3.1 to 7.6 ms in the quietest run, 12.3 ms as the maximum over all 7 (limit 33 ms) |
| Other control rates (predictive, best of 5) | 30 Hz 1.93 to 2.00 ms, 60 Hz 1.84 to 2.00 ms, 100 Hz 1.93 to 2.10 ms (budget 2.00 ms). The computation per period does not depend on the rate, so the camera mode exceeded the budget at 100 Hz. Measurements differ by a factor of 2, so only 30 Hz is certain |
| 13 benchmarks (parallel) | 1818 s (oracle 2700 runs 359 s, camera 1200 runs 221 s, experiment settings 1200 runs 155 s, and others) |
| Whole test suite, 180 tests | 73 s |
| PINN training of one session (3000 Adam + 300 L-BFGS) / all PINN experiments (12 trainings) | 98 to 104 s / 924 s |
| Effect of $\tau$ 800 runs, factor isolation 670 runs, model errors 592 runs (parallel) | 105 s, 88 s, 54 s |
| Sum of all jobs above | 3062 s = about 51 minutes |

**Profiling** (cProfile; camera mode, experiment settings, predictive, 361 periods): 74.8 % of the cumulative time is spent in the forward kinematics `kinematics.frames` (22 calls per period), 47.9 % in the rotation matrices inside it, and 35.1 % in the numerical gradient of the levelling objective, `tracker.level_gradient`. The own time of `perception`, `ik` and `trajectories` is under 2 % together. The bottleneck is not the control law but the repeated forward kinematics. An analytic gradient or caching the transforms of a posture would cut it, but the mean is inside the budget and the change would alter validated code, so it was not optimised; the price is that $\Delta t/5$ holds only up to about 50 to 85 Hz (50 Hz for the earlier measurement of 4.0 ms, 85 Hz for this one of 2.4 ms). The one place that really exceeded the budget was fixed: with the face behind the arm, the global inverse kinematics used to be solved completely within one period and broke the 33 ms limit; it is now spread over the periods (the corresponding mutant is caught by the tests).

## 8. Conclusions and limitations

1. **Delay dominates, and the detection latency is the largest part.** With the experiment settings most slow faces stay in view (53/67), but only 16 % meet the 3° criterion. A detection latency of 0.1 s gives 60 %, idealised servos 42 to 43 %, while frame rate and noise show no effect. Reducing the phone-to-PC latency comes first.
2. **Latency compensation works only when the latency is known.** Reconstructing with the capture-time pose and extrapolating reduces a lag of 0.15 m to within 3 cm. A latency believed wrong by more than ±0.03 s, however, degrades fast, and one believed 0.05 s too long makes all slow trajectories fail: far more dangerous than an error in the field of view or the mounting angle.
3. **Predictive compensation is decisive under servo lag.** At $\tau$ = 100 ms and 30 Hz: ik 49 %, jacobian 37 %, predictive 88 %; on the moving part alone 26 %, 16 % and 86 %.
4. **The servo model must be measured.** The assumed 0.08 s was less than half of the real 0.20 s. With the identified value the oracle success rate rises from 55 % to 84 %. With the real value in the world, the success rate of the experiment settings falls from 27 % to 24 %. Matching the model to the real arm makes the controller better and the prediction honest.
5. **A lost face must be searched for.** A robot with only a camera cannot know where a face outside the image is, so a loss decision and a scan are needed for arbitrary trajectories.

**Limitations.** Dynamics and servo non-linearity are ignored and only the pan joint was identified; the latency is constant, and camera frames are taken only at control periods, so they always coincide with a joint reading (an idealisation that is optimistic compared with the real arm); the comparison with the real arm is only one of image-error magnitude, the latency of `--real` is not confirmed by the logs, and its speed limit and detection rate differ from them; the success rate is sensitive to the stand-still phase in front of a trajectory and to the time needed to find the face (the verdict on the moving part and the time the face entered the image are given as well); the oracle table and the first row of the camera table use the $\tau$ from before the identification (0 to 100 ms).

## 9. How to reproduce

Everything is reproduced by the commands in `README.md`: `python -m pytest tests`, `python mutation_check.py`, `python reproduce_check.py`, `python main.py benchmark …`, `python factor_isolation.py`, `python real_log_stats.py`, `python model_error_study.py`, `python pinn_experiments.py`, `python tau_study.py`, `python profile_run.py`, `python make_figures.py`. Example inputs are in `data/` and the random seeds are fixed. Changes are tracked with Git (https://github.com/Ohsangguen/me20100-git).

**References.** SO-101 URDF: TheRobotStudio, SO-ARM100 repository, `so101_new_calib.urdf`. PINN: M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks", *Journal of Computational Physics* 378 (2019) 686–707.
