# ME20100 Final Project Guide

**Face-Tracking Camera on a Robot Arm**

Written by Sanggeun Oh (20220416)

## 1. Project Overview

In this project you will develop a kinematic simulator of a small 5-axis robot arm (the SO-101) that carries a smartphone, and use it to solve an inverse problem in real time:

> A person moves in front of the robot. At every control period, how should the five joints move so that the person's face stays at the centre of the phone camera's image, without ever violating the joint limits or the joint speed limits of the servos?

The robot does not know where the person is going. The person's trajectory is an input of the *world* (a file that the grader may replace by their own); the controller learns about the face only through the phone camera: a face detector returns the position of the face in the image, at the camera's frame rate, a fraction of a second after the frame was taken, and only while the face is inside the image. Your program must therefore contain two clearly separated parts: the world (trajectory, true joint angles, camera) and the controller (what it is told, what it estimates, what it commands).

The goal is not to build a vision system or to control the real hardware. Instead you will construct a simplified but physically consistent model of the arm, its servos and its camera, and use it to compare control strategies and to find the conditions (person's speed, servo lag, camera latency, control rate) under which tracking is possible. The structure follows the midterm project: implement and test the mechanics first, then build the complete simulator with an ideal measurement, then the realistic camera perception, then evaluate on many random cases.

## 2. Simplifying Assumptions

The following assumptions should be used unless otherwise specified.

- The arm is a serial chain of rigid links connected by revolute joints. Its geometry, joint axes and joint angle limits are taken from the official SO-101 URDF (`so101_new_calib.urdf`, repository TheRobotStudio/SO-ARM100); the gripper is replaced by a phone holder and is not modelled.
- Dynamics (inertia, torque, gravity load) are neglected. The servos are modelled as a first-order lag with time constant $\tau$ behind the commanded angle, with a maximum joint speed $v_\mathrm{max}$ (identical for all joints).
- The phone camera is a pinhole camera rigidly attached to the tool frame: optical axis along the gripper's approach direction, horizontal field of view 70°, vertical 55°, image 1920 × 1080.
- The face is a point $p_f(t)$ in the robot base frame, of known width $w_f = 0.16$ m. Two levels of perception are to be implemented and kept selectable:
  - **oracle** - the true position is handed to the controller every control period (optionally with Gaussian noise and missed measurements). This is the idealised setting for developing and comparing the control laws.
  - **camera** - the controller receives only *detections*: the pixel position (u, v) of the face centre and its apparent width in pixels, produced from frames taken at the camera frame rate $f_\mathrm{cam}$ (not the control rate), delivered a latency L after the frame was taken, and only when the face is inside the image (with a detection probability below one and pixel noise if requested). Nothing in metres is ever given to the controller.
- The base is fixed on a table. The person stays 0.35–1.5 m in front of the base, at face heights 0.1–0.9 m above the table.
- Image rotation (roll about the optical axis) does not affect whether the face is centred; the wrist-roll joint may be used to keep the image horizontal.

## 3. Part I: Kinematics Implementation

### 3.1 Forward kinematics

Joint i has a fixed origin transform (xyz, rpy from the URDF, with $R = R_z(\mathrm{yaw})\, R_y(\mathrm{pitch})\, R_x(\mathrm{roll})$) followed by a rotation of $q_i$ about its axis. The pose of the camera frame is

$$T_\mathrm{cam}(q) = T_{\mathrm{origin},1}\, \mathrm{Rot}(a_1, q_1)\; T_{\mathrm{origin},2}\, \mathrm{Rot}(a_2, q_2) \cdots T_{\mathrm{origin},5}\, \mathrm{Rot}(a_5, q_5)\; T_\mathrm{tool}\, T_\mathrm{mount}$$

where $T_\mathrm{tool}$ is the fixed gripper frame of the URDF and $T_\mathrm{mount}$ the camera mounting offset. Write $p_c(q)$ for the camera position and $R(q)$ for its rotation matrix.

### 3.2 Camera model and tracking error

With $r = p_f - p_c$ and the face in camera coordinates $f = R^\top r = (X, Y, Z)$, the face appears at the view angles

$$\mathrm{yaw} = \operatorname{atan2}(X, Z), \qquad \mathrm{pitch} = \operatorname{atan2}(Y, Z)$$

and at the pixel $(u, v) = (c_x + f_x X/Z,\ c_y + f_y Y/Z)$ with $f_x = (W/2)/\tan(\mathrm{hfov}/2)$. The face is centred when $\mathrm{yaw} = \mathrm{pitch} = 0$ and is inside the image when $|\mathrm{yaw}| \le \mathrm{hfov}/2$ and $|\mathrm{pitch}| \le \mathrm{vfov}/2$ (and $Z > 0$). The **pointing error** is the angle between the optical axis and r.

### 3.3 Jacobians

Implement the geometric Jacobian of the camera frame, $J_{v,i} = z_i \times (p_c - o_i)$, $J_{\omega,i} = z_i$ ($z_i$, $o_i$ = axis and origin of joint i in the base frame), and the Jacobian of the tracking error $e(q) = [\mathrm{yaw}, \mathrm{pitch}]^\top$. For the latter use the chain rule: $\partial f / \partial q_i = -R^\top (z_i \times r + J_{v,i})$. Your implementation should ensure that

- both Jacobians agree with finite differences,
- rigid-body invariants hold (link lengths independent of q, $R^\top R = I$),
- the zero configuration agrees with the product of the URDF origin transforms computed independently.

## 4. Part II: Testing the Kinematics

Before constructing the tracker, each component must be tested independently. Implement automated tests for at least the following cases, with expected values from hand calculation, the URDF numbers, rotation identities or finite differences — never from the code under test.

1. **Rotation test.** Elementary rotations map the axes correctly; the URDF roll-pitch-yaw order is $R_z R_y R_x$.
2. **Model-file test.** The joint origins, axes and limits in your parameter file equal the URDF values.
3. **Zero-configuration test.** The camera pose at $q = 0$ equals the independently composed origin transforms.
4. **Pan-rotation test.** Rotating only the first joint rotates the camera pose about the base z axis.
5. **Jacobian test.** Geometric and error Jacobians agree with finite differences at random configurations.
6. **Camera test.** A point on the optical axis has $\mathrm{yaw} = \mathrm{pitch} = 0$ and lands at the image centre; a point at a known offset gives the hand-computed angles and pixels; the field-of-view boundary is handled exactly; a point behind the camera is never "in view".
7. **Inverse-kinematics test.** Starting from a different configuration, the solver recovers a configuration that points at a face placed on a known optical axis (round trip); an unreachable face returns a best-effort configuration and a flag, never an exception; the solution never leaves the joint limits.

Your test results should be reported clearly.

## 5. Part III: Inverse Kinematics and Tracking Controller

### 5.1 Inverse kinematics of the pointing task

The task has two constraints ($\mathrm{yaw} = \mathrm{pitch} = 0$) and the arm has five joints, so three degrees of freedom are redundant. Solve it with damped least squares,

$$\Delta q = J^{+}(-e) + \left( I - J^{+} J \right) k_\mathrm{null}\, (q_\mathrm{ref} - q), \qquad J^{+} = J^\top \left( J J^\top + \lambda^2 I \right)^{-1}$$

raising $\lambda$ near singularities (smallest singular value below a threshold) and clamping q to the joint limits after every step. The null-space term keeps the posture near a reference (the middle of the joint ranges) and may also keep the image horizontal. Because the iteration is local, it can stall against the joint limits when the arm starts looking away from the face; provide a global fallback (for example a coarse scan of the shoulder joints) so that a reachable face is always found.

### 5.2 Servo model and command limits

Every control period $\Delta t$ the controller produces a joint command $q_\mathrm{cmd}$. The command must be rate-limited, $|q_\mathrm{cmd}(t + \Delta t) - q_\mathrm{cmd}(t)| \le v_\mathrm{max} \Delta t$, and clamped to the joint ranges. The servos follow with

$$q_\mathrm{act}(t + \Delta t) = q_\mathrm{act}(t) + \left( 1 - e^{-\Delta t / \tau} \right) \left( q_\mathrm{cmd} - q_\mathrm{act}(t) \right)$$

again limited by $v_\mathrm{max} \Delta t$. All performance metrics are evaluated on $q_\mathrm{act}$, not on the command.

### 5.3 Camera-only perception (the realistic case)

Measured on a real SO-101 holding an iPhone that streams video to a PC: the phone delivers about 18 frames per second, a detection becomes available about 0.3 s after its frame was taken (camera, transfer and detector), and the servos were run at 45 deg/s with 250 deg/s² to keep the phone safe. With these numbers a controller that aims at where the face *was* oscillates with a period of about one second. Your camera-mode controller must therefore

- reconstruct the face position from a detection with the joint angles the arm had **when the frame was taken** (keep a history of your own joint readings), $p = p_\mathrm{cam}(q(t_c)) + R(q(t_c))\, Z\, [\, (u - c_x)/f_x,\ (v - c_y)/f_y,\ 1 \,]^\top$ with $Z = f_x w_f / w_\mathrm{px}$;
- estimate the face velocity from the recent reconstructions and extrapolate the estimate over the age of the last detection (latency compensation), then apply the strategies of 5.4 to the estimate;
- behave sensibly without detections: keep moving along the last velocity for a short coast time (fading out), then hold, and after a few seconds without a face declare it lost and **search** for it (for example sweep the shoulder pan across its range) until a detection arrives again; it must never need the true position to recover;
- optionally limit the acceleration of the command (real servos are not infinitely stiff) and apply a dead band below which no correction is sent.

The controller may be given a wrong model of its own camera (field-of-view scale, mounting tilt, assumed latency); report how sensitive tracking is to such errors.

### 5.4 Control strategies

Implement at least the following three strategies and make them selectable:

- **ik**: solve the pointing IK to convergence every period and move towards the solution as fast as the limits allow.
- **jacobian** (resolved-rate control): one damped-least-squares step per period, $\dot{q} = J^{+}(-K e)$ + null-space terms, with $K = \kappa / \Delta t$ ($\kappa$ = fraction of the error removed per period).
- **predictive**: as jacobian, but aim at the face position predicted for the moment the camera will get there: $p_f + \hat{v}_f\, h$ with $h = \tau + \Delta t\, (1 - \kappa)/\kappa$, where $\hat{v}_f$ is a filtered velocity estimate.

The simulator must record, for every period, the command, the actual joint angles, the pointing error, the view angles, whether the face is inside the image, and whether any joint saturated its speed or reached a range limit.

## 6. Tracking Success Criterion

A tracking run is successful when, from one second after the face is first inside the image (a face that starts behind the robot first has to be found), the face is outside the image for at most 1 % of the periods and the root-mean-square pointing error is at most 3°. The program must return a Boolean result together with diagnostic information, for example

```
trajectory: csv, duration 12.0 s, max face speed 0.22 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 80 ms, v_max 45 deg/s, camera 18 fps, latency 300 ms
acquired at 0.00 s, locked (< 3 deg) at 0.57 s, face lost 2.5 % of the time
rms error 5.10 deg, max 24.6 deg, settled 2.28 deg, out of view 0.0 %, saturated 7.2 %
result: SUCCESS
```

The grader will run your program on trajectory files of their own: a CSV with columns t, x, y, z (any sampling rate, any column order, comment lines allowed), including faces that start outside the image, leave it and come back, or stand still far to one side. The controller must not read the file; only the world does.

## 7. Part IV: Evaluation

Generate face trajectories of several kinds (walking in a line, swaying sideways, stop-and-go, walking on an arc in front of the robot, random waypoints) with speeds between 0.3 and 1.5 m/s, using a fixed random seed.

1. **Oracle perception.** Evaluate every strategy on at least 100 random trajectories for servo lags $\tau \in \{0, 50, 100\ \mathrm{ms}\}$ and control rates {15, 30, 60 Hz}, and report the success rate, the settled error and the saturation rate of every cell. Then answer, with numbers: up to which face speed is tracking possible, which strategy is best under servo lag, and how the control rate matters. Repeat one cell with measurement noise ($\sigma$ = 2 cm) and 10 % missed measurements.
2. **Camera perception.** With every trajectory preceded by a stand-still phase so that it lasts at least 10 s (the robot may have to find the face first, and must then still see the whole motion), evaluate every strategy at 18 fps for latencies $L \in \{0, 100, 300, 500\ \mathrm{ms}\}$, and once with the measured real-arm settings (45 deg/s, 250 deg/s², 18 fps, 300 ms, 8 px noise, 90 % detection rate). Report the success rate, the settled error, the mean time to acquire the face and the saturation rate. Then answer: how much does latency cost, is latency compensation worth it, does a slower person make the real arm succeed, and which model errors (field of view, mounting, assumed latency) matter most.

Your evaluation will be judged on the quality of the engineering conclusions, not on the amount of computation.

## 8. Visualization

Provide, for at least one successful and one unsuccessful run: the pointing error over time with the 3° target, the face position in the image with the field-of-view rectangle, and the joint angles (command and actual). An animation of the arm in 3D with the camera view is strongly recommended.

## 9. Submission Requirements

Submit (1) the complete source code, (2) the automated test code, (3) instructions for running the program, including the command that runs it on a grader's trajectory file with camera perception, (4) a short project report and (5) example visualizations of successful and unsuccessful runs. The report should briefly describe your code structure, the kinematic model, any numerical methods not specified here, the inverse-kinematics and control strategies, your testing strategy and test data, the evaluation results for the random trajectories, and the limitations of your model.

To make your results reproducible, fix the seed and use

$$\Delta t = 1/30\ \mathrm{s}, \quad \tau = 50\ \mathrm{ms}, \quad v_\mathrm{max} = 3\ \mathrm{rad/s}, \quad \mathrm{hfov} = 70^\circ, \quad \mathrm{vfov} = 55^\circ, \quad \kappa = 0.5$$

for the required evaluation; other values may be used for additional experiments.

## 10. Important Notes

- The SO-101 joint limits are those of the URDF (shoulder pan ±110°, shoulder lift ±100°, elbow ±97°, wrist flex ±95°, wrist roll −157° … +163°). The URDF's velocity limit of 10 rad/s is a placeholder; use $v_\mathrm{max} = 3$ rad/s unless you justify another value.
- The camera must look along the gripper's approach direction; the mounting offset is a parameter.
- The control period is user-defined. The computation of one period must take less than $\Delta t / 5$ in pure Python.
- Hard-coding solutions for specific trajectories is not allowed; the program must work for arbitrary valid trajectories. In camera mode the controller must not access the trajectory or the true joint angles of the world except through the detections and its own joint readings.
- Correctness and testing are more important than graphical sophistication, and the kinematics must be tested before the controller is built.
