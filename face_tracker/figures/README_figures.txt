== success_lateral_predictive: python main.py track --trajectory lateral --speed 0.8 --strategy predictive --animate figures/success_lateral_predictive.gif
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 1.54 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.20 s, face lost 0.0 % of the time
rms error 2.85 deg, max 29.2 deg, settled 0.92 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/success_lateral_predictive.png
animation saved to figures/success_lateral_predictive.gif

== fail_line_fast_ik: python main.py track --trajectory line --speed 1.2 --strategy ik
trajectory: line, duration 3.3 s, max face speed 1.20 m/s
strategy ik, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 1.29 ms per period
face in view at 0.17 s, locked (< 3 deg) at 0.30 s, face lost 0.0 % of the time
rms error 10.90 deg, max 55.1 deg, settled 4.60 deg, out of view 0.0 %, saturated 5.9 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 2.2 s)
plot saved to figures/fail_line_fast_ik.png

== success_circle_predictive: python main.py track --trajectory circle --speed 0.5 --strategy predictive
trajectory: circle, duration 5.6 s, max face speed 0.50 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 1.51 ms per period
face in view at 0.30 s, locked (< 3 deg) at 0.47 s, face lost 0.0 % of the time
rms error 14.37 deg, max 84.7 deg, settled 0.83 deg, out of view 0.0 %, saturated 5.3 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 4.3 s)
plot saved to figures/success_circle_predictive.png

== csv_noisy_predictive: python main.py track --csv data/face_example.csv --strategy predictive --noise 0.02 --dropout 0.1
trajectory: csv, duration 12.0 s, max face speed 0.22 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 1.55 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.17 s, face lost 0.0 % of the time
rms error 2.92 deg, max 24.6 deg, settled 2.23 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 11.0 s)
plot saved to figures/csv_noisy_predictive.png

== fail_lateral_jacobian_lag100ms: python main.py track --trajectory lateral --speed 0.8 --strategy jacobian --tau 0.1 --rate 15
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy jacobian, perception oracle, rate 15 Hz, servo lag 100 ms, v_max 172 deg/s, 1.71 ms per period
face in view at 0.00 s, locked (< 3 deg) at 1.00 s, face lost 0.0 % of the time
rms error 11.28 deg, max 29.2 deg, settled 10.75 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/fail_lateral_jacobian_lag100ms.png

== fail_lateral_fast_ik_lag100ms: python main.py track --trajectory lateral --speed 1.5 --strategy ik --tau 0.1 --rate 15
trajectory: lateral, duration 8.0 s, max face speed 1.50 m/s
strategy ik, perception oracle, rate 15 Hz, servo lag 100 ms, v_max 172 deg/s, 1.89 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.60 s, face lost 0.0 % of the time
rms error 13.36 deg, max 29.2 deg, settled 13.34 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/fail_lateral_fast_ik_lag100ms.png

== camera_csv_real_success: python main.py track --csv data/face_example.csv --real --strategy predictive
trajectory: csv, duration 12.0 s, max face speed 0.22 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 200 ms, v_max 45 deg/s, camera 18 fps, latency 300 ms, detections in 51 % of periods, 1.68 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.87 s, face lost 2.5 % of the time
rms error 5.67 deg, max 24.6 deg, settled 2.52 deg, out of view 0.0 %, saturated 10.0 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 11.0 s)
plot saved to figures/camera_csv_real_success.png

== camera_line_slow_real_success: python main.py track --trajectory line --speed 0.3 --real --strategy predictive --animate figures/camera_line_slow_real_success.gif
trajectory: line, duration 7.3 s, max face speed 0.30 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 200 ms, v_max 45 deg/s, camera 18 fps, latency 300 ms, detections in 39 % of periods, 1.34 ms per period
face in view at 1.57 s, locked (< 3 deg) at 2.83 s, face lost 25.3 % of the time
rms error 25.50 deg, max 55.1 deg, settled 2.48 deg, out of view 0.0 %, saturated 25.8 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 4.8 s)
plot saved to figures/camera_line_slow_real_success.png
animation saved to figures/camera_line_slow_real_success.gif

== camera_lateral_latency300_fail: python main.py track --trajectory lateral --speed 0.8 --perception camera --latency 0.3 --strategy predictive
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 300 ms, detections in 57 % of periods, 1.69 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.60 s, face lost 3.7 % of the time
rms error 12.73 deg, max 36.2 deg, settled 10.47 deg, out of view 0.0 %, saturated 1.2 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/camera_lateral_latency300_fail.png

== camera_lateral_latency100_fail: python main.py track --trajectory lateral --speed 0.8 --perception camera --latency 0.1 --strategy predictive
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 100 ms, detections in 59 % of periods, 1.73 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.37 s, face lost 1.2 % of the time
rms error 5.99 deg, max 30.3 deg, settled 3.77 deg, out of view 0.0 %, saturated 0.4 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/camera_lateral_latency100_fail.png

== camera_lateral_nocompensation_fail: python main.py track --trajectory lateral --speed 0.5 --perception camera --latency 0.3 --strategy jacobian --no-latency-compensation
trajectory: lateral, duration 8.0 s, max face speed 0.50 m/s
strategy jacobian, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 300 ms, detections in 58 % of periods, 1.72 ms per period
face in view at 0.00 s, locked (< 3 deg) at 1.60 s, face lost 3.7 % of the time
rms error 14.98 deg, max 32.5 deg, settled 13.44 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/camera_lateral_nocompensation_fail.png

== camera_scan_from_behind: python main.py track --csv data/face_from_behind.csv --perception camera --strategy predictive --animate figures/camera_scan_from_behind.gif
trajectory: csv, duration 10.0 s, max face speed 0.31 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 300 ms, detections in 27 % of periods, 0.89 ms per period
face in view at 5.23 s, locked (< 3 deg) at 5.83 s, face lost 55.1 % of the time
rms error 92.55 deg, max 162.1 deg, settled 1.95 deg, out of view 0.0 %, saturated 1.0 %, joint limit 0.0 %
note: the face leaves the workspace the model assumes: x -0.60 to 1.00 m (assumed 0.35 to 1.5 m)
note: the verdict covers only the last 3.8 s of 10.0 s (the face was first in view at 5.2 s)
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 3.8 s)
plot saved to figures/camera_scan_from_behind.png
animation saved to figures/camera_scan_from_behind.gif

== camera_wander_latency100_success: python main.py track --trajectory wander --speed 0.5 --duration 12 --perception camera --latency 0.1 --strategy predictive
trajectory: wander, duration 12.0 s, max face speed 0.48 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 100 ms, detections in 38 % of periods, 1.18 ms per period
face in view at 4.27 s, locked (< 3 deg) at 4.57 s, face lost 36.6 % of the time
rms error 45.78 deg, max 111.3 deg, settled 1.51 deg, out of view 0.0 %, saturated 0.8 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 6.7 s)
plot saved to figures/camera_wander_latency100_success.png

== tau_assumed_008_fail: python main.py track --trajectory lateral --speed 1.0 --strategy predictive --tau 0.2 --tau-model 0.08
trajectory: lateral, duration 8.0 s, max face speed 1.00 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 200 ms, v_max 172 deg/s, 1.53 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.73 s, face lost 0.0 % of the time
rms error 7.97 deg, max 29.2 deg, settled 7.05 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/tau_assumed_008_fail.png

== tau_identified_020_success: python main.py track --trajectory lateral --speed 1.0 --strategy predictive --tau 0.2
trajectory: lateral, duration 8.0 s, max face speed 1.00 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 200 ms, v_max 172 deg/s, 1.52 ms per period
face in view at 0.00 s, locked (< 3 deg) at 0.57 s, face lost 0.0 % of the time
rms error 4.65 deg, max 29.2 deg, settled 2.24 deg, out of view 0.0 %, saturated 0.4 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; evaluated over 7.0 s)
plot saved to figures/tau_identified_020_success.png

== pinn_servo_identification, pinn_servo_sparse: python pinn_experiments.py
1. Synthetic check: command of session 014608, response simulated with a known tau + 0.1 deg noise
   true tau [s]   PINN tau [s]   error [%]   reconstruction rms [deg]
         0.10         0.0995        -0.5        0.029
         0.20         0.2003        +0.2        0.020
         0.30         0.2995        -0.2        0.019

2. Real sessions (pan joint, most active 20 s window)
   session   window [s]    samples   LS tau [s] (rms deg)   PINN tau [s]   PINN fit rms [deg]
   014406     42- 62       236    0.245 (0.48)             0.244           0.35
   014608     15- 35       347    0.195 (1.20)             0.187           0.83
   014804     39- 59       377    0.175 (0.16)             0.176           0.12
   PINN tau: mean 0.202 s, range 0.176-0.244 s   (assumed before: 0.08 s)

3. Sparse data: only every 8th measured angle is given (about one sample per 0.5 s); rms error at the withheld samples
   session   given / withheld   linear interp. [deg]   NN rms [deg]   PINN rms [deg]   PINN tau [s]
   014406      30 /  206               0.69            11.58           0.47        0.212
   014608      44 /  303               1.34             4.31           1.01        0.171
   014804      48 /  329               0.13             2.64           0.13        0.177

4. Cross-validation on whole sessions: servo ODE simulated from the logged commands; rms error against
   the measured angle [deg].  'other sessions' = mean PINN tau of the two sessions not being tested
   session   duration [s]   no model (q = u)   tau = 0.08 s (assumed)   tau from other sessions
   014406           62             0.93                 0.63             0.36  (tau 0.181 s)
   014608           52             3.03                 1.90             1.07  (tau 0.210 s)
   014804           89             0.68                 0.42             0.22  (tau 0.215 s)

total wall time 924 s (12 trainings on a CPU: 9 PINN, 3 data-only NN)
