"""Statistics of the real-arm session logs (run: python real_log_stats.py).

Reads data/real_sessions/*.csv (columns t, cx, cy, src, pan_cmd, wrist_cmd,
pan_present, wrist_present; cx, cy = detected face centre as a fraction of
the image, empty when no detection was logged) and writes
results/real_log_stats.txt: what the logs say about the detection stream,
the image error and the commanded joint speeds.  The image error is also
given as an angle, with the field of view of the simulated camera, so that
it can be put next to the simulated pointing error.
"""

import csv
import glob
import math
import os

import numpy as np

from kinematics import Robot

GAP = 0.5          # s; detections further apart than this are counted as "face not detected"


def column(rows, name):
    out = []
    for r in rows:
        try:
            out.append(float(r[name]))
        except (KeyError, TypeError, ValueError):
            out.append(math.nan)
    return np.array(out)


def session_stats(path, hfov, vfov):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    t = column(rows, "t")
    t = t - t[0]
    cx, cy = column(rows, "cx"), column(rows, "cy")
    det = np.isfinite(cx) & np.isfinite(cy)
    gaps = np.diff(t[det])
    # angle of the face off the optical axis, from the image fraction (pinhole camera)
    ax = np.degrees(np.arctan(2.0 * (cx[det] - 0.5) * math.tan(0.5 * hfov)))
    ay = np.degrees(np.arctan(2.0 * (cy[det] - 0.5) * math.tan(0.5 * vfov)))
    angle = np.hypot(ax, ay)
    out = dict(name=os.path.basename(path), duration=float(t[-1]), rows=len(rows), log_rate=len(rows) / t[-1],
               detections=int(det.sum()), detected_rows=float(det.mean()),
               gap_median=float(np.median(gaps)), gap_p90=float(np.percentile(gaps, 90)),
               tracked_time=float(gaps[gaps <= GAP].sum() / t[-1]),
               rms_x=float(np.sqrt(np.mean((cx[det] - 0.5) ** 2))), rms_y=float(np.sqrt(np.mean((cy[det] - 0.5) ** 2))),
               rms_angle=float(np.sqrt(np.mean(angle ** 2))), median_angle=float(np.median(angle)),
               within_3deg=float(np.mean(angle <= 3.0)))
    for joint in ("pan", "wrist"):
        u, q = column(rows, f"{joint}_cmd"), column(rows, f"{joint}_present")
        ok = np.isfinite(u) & np.isfinite(q)
        dt = np.diff(t[ok])
        du, dq = np.abs(np.diff(u[ok])) / dt, np.abs(np.diff(q[ok])) / dt
        out[joint] = dict(cmd_p99=float(np.percentile(du, 99)), cmd_max=float(du.max()),
                          present_p99=float(np.percentile(dq, 99)), present_max=float(dq.max()),
                          range=float(q[ok].max() - q[ok].min()))
    return out


def main(out=os.path.join("results", "real_log_stats.txt")):
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    robot = Robot()
    files = sorted(glob.glob(os.path.join("data", "real_sessions", "*.csv")))
    if not files:
        raise SystemExit("no session logs in data/real_sessions")
    lines = ["Real-arm session logs (data/real_sessions): what was recorded on the SO-101 with the phone camera",
             f"  image error as an angle: pinhole camera with the simulated field of view "
             f"({math.degrees(robot.hfov):.0f} x {math.degrees(robot.vfov):.0f} deg); the field of view of the phone was not measured",
             f"  tracked time: share of the session in which consecutive detections are at most {GAP} s apart",
             "  the logs hold no ground-truth face position, so they give the image error, not the face motion",
             ""]
    stats = [session_stats(f, robot.hfov, robot.vfov) for f in files]
    lines.append(f"  {'session':28s} {'length':>7s} {'log rate':>9s} {'detections':>11s} {'gap med':>8s} {'gap p90':>8s} {'tracked':>8s}")
    for s in stats:
        lines.append(f"  {s['name']:28s} {s['duration']:6.1f}s {s['log_rate']:7.1f}Hz {s['detections']:5d} ({100 * s['detected_rows']:2.0f} %) "
                     f"{s['gap_median']:7.3f}s {s['gap_p90']:7.3f}s {100 * s['tracked_time']:7.0f}%")
    lines += ["", f"  {'session':28s} {'rms x':>7s} {'rms y':>7s} {'rms angle':>10s} {'median':>8s} {'within 3 deg':>13s}   (while the face is detected)"]
    for s in stats:
        lines.append(f"  {s['name']:28s} {s['rms_x']:7.3f} {s['rms_y']:7.3f} {s['rms_angle']:7.1f}deg {s['median_angle']:5.1f}deg {100 * s['within_3deg']:12.0f}%")
    lines += ["", f"  {'session':28s} {'joint':6s} {'cmd speed p99':>14s} {'max':>8s} {'measured p99':>13s} {'max':>8s} {'range':>8s}   [deg/s, deg]"]
    for s in stats:
        for joint in ("pan", "wrist"):
            j = s[joint]
            lines.append(f"  {s['name']:28s} {joint:6s} {j['cmd_p99']:14.1f} {j['cmd_max']:8.1f} {j['present_p99']:13.1f} {j['present_max']:8.1f} {j['range']:8.1f}")
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")
    return stats


if __name__ == "__main__":
    main()
