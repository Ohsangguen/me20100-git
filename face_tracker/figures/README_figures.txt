== success_lateral_predictive: python main.py track --trajectory lateral --speed 0.8 --strategy predictive --animate figures/success_lateral_predictive.gif
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 1.39 ms per period
acquired at 0.00 s, locked (< 3 deg) at 0.17 s, face lost 0.0 % of the time
rms error 2.04 deg, max 22.1 deg, settled 0.81 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/success_lateral_predictive.png
animation saved to figures/success_lateral_predictive.gif

== success_line_fast_ik: python main.py track --trajectory line --speed 1.5 --strategy ik
trajectory: line, duration 3.1 s, max face speed 1.50 m/s
strategy ik, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 5.74 ms per period
acquired at 0.13 s, locked (< 3 deg) at 0.27 s, face lost 0.0 % of the time
rms error 9.26 deg, max 49.6 deg, settled 2.79 deg, out of view 0.0 %, saturated 6.5 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/success_line_fast_ik.png

== success_circle_fast_predictive: python main.py track --trajectory circle --speed 1.5 --strategy predictive
trajectory: circle, duration 1.2 s, max face speed 1.50 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 7.66 ms per period
acquired at 0.17 s, locked (< 3 deg) at 0.40 s, face lost 0.0 % of the time
rms error 22.79 deg, max 78.9 deg, settled 2.57 deg, out of view 0.0 %, saturated 13.5 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/success_circle_fast_predictive.png

== csv_noisy_predictive: python main.py track --csv data/face_example.csv --strategy predictive --noise 0.02 --dropout 0.1
trajectory: csv, duration 12.0 s, max face speed 0.22 m/s
strategy predictive, perception oracle, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, 6.70 ms per period
acquired at 0.00 s, locked (< 3 deg) at 0.13 s, face lost 0.0 % of the time
rms error 2.29 deg, max 18.5 deg, settled 1.87 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/csv_noisy_predictive.png

== fail_lateral_jacobian_lag100ms: python main.py track --trajectory lateral --speed 0.8 --strategy jacobian --tau 0.1 --rate 15
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy jacobian, perception oracle, rate 15 Hz, servo lag 100 ms, v_max 172 deg/s, 6.31 ms per period
acquired at 0.00 s, locked (< 3 deg) at 0.93 s, face lost 0.0 % of the time
rms error 7.67 deg, max 22.1 deg, settled 7.28 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/fail_lateral_jacobian_lag100ms.png

== fail_lateral_fast_ik_lag100ms: python main.py track --trajectory lateral --speed 1.5 --strategy ik --tau 0.1 --rate 15
trajectory: lateral, duration 8.0 s, max face speed 1.50 m/s
strategy ik, perception oracle, rate 15 Hz, servo lag 100 ms, v_max 172 deg/s, 7.32 ms per period
acquired at 0.00 s, locked (< 3 deg) at 0.53 s, face lost 0.0 % of the time
rms error 6.90 deg, max 15.2 deg, settled 6.89 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/fail_lateral_fast_ik_lag100ms.png

== camera_csv_real_success: python main.py track --csv data/face_example.csv --real --strategy predictive
trajectory: csv, duration 12.0 s, max face speed 0.22 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 80 ms, v_max 45 deg/s, camera 18 fps, latency 300 ms, detections in 51 % of periods, 2.48 ms per period
acquired at 0.00 s, locked (< 3 deg) at 0.57 s, face lost 2.5 % of the time
rms error 5.04 deg, max 24.6 deg, settled 2.12 deg, out of view 0.0 %, saturated 2.8 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/camera_csv_real_success.png

== camera_line_slow_real_success: python main.py track --trajectory line --speed 0.3 --real --strategy predictive --animate figures/camera_line_slow_real_success.gif
trajectory: line, duration 7.3 s, max face speed 0.30 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 80 ms, v_max 45 deg/s, camera 18 fps, latency 300 ms, detections in 39 % of periods, 6.79 ms per period
acquired at 1.47 s, locked (< 3 deg) at 2.40 s, face lost 24.4 % of the time
rms error 24.35 deg, max 55.1 deg, settled 1.71 deg, out of view 0.0 %, saturated 17.6 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/camera_line_slow_real_success.png
animation saved to figures/camera_line_slow_real_success.gif

== camera_lateral_latency300_fail: python main.py track --trajectory lateral --speed 0.8 --perception camera --latency 0.3 --strategy predictive
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 300 ms, detections in 57 % of periods, 7.54 ms per period
acquired at 0.00 s, locked (< 3 deg) at 0.60 s, face lost 3.7 % of the time
rms error 11.51 deg, max 35.1 deg, settled 9.32 deg, out of view 0.0 %, saturated 0.8 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/camera_lateral_latency300_fail.png

== camera_lateral_latency100_success: python main.py track --trajectory lateral --speed 0.8 --perception camera --latency 0.1 --strategy predictive
trajectory: lateral, duration 8.0 s, max face speed 0.80 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 100 ms, detections in 59 % of periods, 7.74 ms per period
acquired at 0.00 s, locked (< 3 deg) at 0.33 s, face lost 1.2 % of the time
rms error 5.00 deg, max 29.7 deg, settled 2.89 deg, out of view 0.0 %, saturated 0.4 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/camera_lateral_latency100_success.png

== camera_lateral_nocompensation_fail: python main.py track --trajectory lateral --speed 0.5 --perception camera --latency 0.3 --strategy jacobian --no-latency-compensation
trajectory: lateral, duration 8.0 s, max face speed 0.50 m/s
strategy jacobian, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 300 ms, detections in 58 % of periods, 7.37 ms per period
acquired at 0.00 s, locked (< 3 deg) at 1.57 s, face lost 3.7 % of the time
rms error 13.91 deg, max 31.9 deg, settled 12.38 deg, out of view 0.0 %, saturated 0.0 %, joint limit 0.0 %
result: FAIL  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/camera_lateral_nocompensation_fail.png

== camera_scan_from_behind: python main.py track --csv data/face_from_behind.csv --perception camera --strategy predictive --animate figures/camera_scan_from_behind.gif
trajectory: csv, duration 10.0 s, max face speed 0.31 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 300 ms, detections in 27 % of periods, 3.54 ms per period
acquired at 5.20 s, locked (< 3 deg) at 5.80 s, face lost 55.1 % of the time
rms error 92.50 deg, max 162.5 deg, settled 1.45 deg, out of view 0.0 %, saturated 1.0 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/camera_scan_from_behind.png
animation saved to figures/camera_scan_from_behind.gif

== camera_wander_latency100_success: python main.py track --trajectory wander --speed 0.5 --duration 12 --perception camera --latency 0.1 --strategy predictive
trajectory: wander, duration 12.0 s, max face speed 0.48 m/s
strategy predictive, perception camera, rate 30 Hz, servo lag 50 ms, v_max 172 deg/s, camera 18 fps, latency 100 ms, detections in 38 % of periods, 4.81 ms per period
acquired at 4.23 s, locked (< 3 deg) at 4.53 s, face lost 36.6 % of the time
rms error 45.97 deg, max 111.9 deg, settled 1.05 deg, out of view 0.0 %, saturated 0.8 %, joint limit 0.0 %
result: SUCCESS  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg)
plot saved to figures/camera_wander_latency100_success.png

