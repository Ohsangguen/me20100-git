"""SO-101 face-tracking camera: command-line entry point.

    python main.py fk --q 0 -30 40 20 0                 # camera pose for joint angles [deg]
    python main.py point --face 1.0 0.3 0.5             # joint angles that aim the camera at a face
    python main.py track --trajectory lateral --strategy predictive --plot figures/lateral.png
    python main.py track --trajectory line --speed 1.2 --animate figures/line.gif
    python main.py track --csv data/face.csv --strategy ik --tau 0.1 --rate 15
    python main.py track --csv grader.csv --perception camera --real     # phone camera, real-arm settings
    python main.py benchmark --n 200 --seed 2026
    python main.py benchmark --n 100 --perception camera --latencies 0.1 0.3 --fps 18
    python main.py identify --session data/real_sessions/track_20261103_014608.csv   # servo tau by PINN (needs PyTorch)

Trajectories: static, line, lateral, stop_go, circle, waypoints, approach, bob,
wander, diagonal, random, or --csv (t,x,y,z).
Perception: oracle (true face position every period) or camera (pixel detections
from the phone, at the camera frame rate, a latency later, only while in view).
"""

import argparse
import math
import os
import sys

import numpy as np

import trajectories as traj
from ik import solve_pointing
from kinematics import Robot
from simulate import MIN_WINDOW, run
from tracker import PERCEPTIONS, REAL, STRATEGIES, TrackerConfig


def make_trajectory(args):
    """The trajectory the options ask for; one that lasts longer than MAX_DURATION is refused
    (a tiny --speed or a long file would otherwise ask for an absurd number of periods)."""
    if args.seed < 0:
        sys.exit("invalid option: --seed must be non-negative")
    tr = build_trajectory(args)
    if not 0 < tr.duration <= MAX_DURATION:
        sys.exit(f"invalid option: the trajectory lasts {tr.duration:.3g} s; it must be longer than 0 and at most "
                 f"{MAX_DURATION:.0f} s (check --speed, --duration or the time column of the file)")
    return tr


def build_trajectory(args):
    rng = np.random.default_rng(args.seed)
    speed = args.speed
    if not (0 < speed < math.inf and 0 < args.duration <= MAX_DURATION):
        sys.exit(f"invalid option: --speed must be positive and --duration in (0, {MAX_DURATION:.0f}] s")
    if args.csv:
        try:
            return traj.from_csv(args.csv)
        except (OSError, ValueError) as exc:
            sys.exit(f"cannot use the trajectory file: {exc}")
    if args.trajectory == "static":
        return traj.static([1.0, 0.0, 0.5], args.duration)
    if args.trajectory == "line":
        return traj.line([1.0, -0.8, 0.5], [1.0, 0.8, 0.5], speed)
    if args.trajectory == "lateral":
        return traj.lateral([0.9, 0.0, 0.5], 0.5, 2 * math.pi * 0.5 / speed, args.duration)
    if args.trajectory == "stop_go":
        return traj.stop_go([0.9, -0.6, 0.5], [0.0, 0.4, 0.0], speed)
    if args.trajectory == "circle":
        return traj.pad(traj.circle([0.0, 0.0], 0.9, speed, 0.5, duration=min(args.duration, 1.0 * 0.9 / speed * 2),
                                    start_angle=-1.0), 1.0, 1.0)
    if args.trajectory == "waypoints":
        return traj.waypoints(rng, speed=speed)
    if args.trajectory == "approach":
        return traj.approach([0.95, 0.0, 0.5], 0.45, 2 * math.pi * 0.45 / speed, args.duration, drift=0.15)
    if args.trajectory == "bob":
        return traj.bob([0.9, 0.0, 0.5], 0.35, 2 * math.pi * 0.35 / speed, args.duration)
    if args.trajectory == "wander":
        return traj.wander([0.9, 0.0, 0.5], [0.3, 0.6, 0.3], speed, args.duration)
    if args.trajectory == "diagonal":
        return traj.line([1.4, -0.7, 0.2], [0.5, 0.7, 0.85], speed, kind="diagonal")
    if args.trajectory == "random":
        return traj.random_trajectory(rng)
    sys.exit(f"unknown trajectory {args.trajectory}")


MAX_RATE = 1000.0       # Hz; the largest control rate the command line accepts
MAX_DURATION = 3600.0   # s; the longest built-in trajectory the command line accepts

# command-line option of each REAL setting (tracker.REAL, the real-arm settings): --real fills in only what the user did not give
REAL_OPTIONS = dict(max_velocity="--max-velocity", max_accel="--accel", camera_fps="--fps", latency="--latency",
                    pixel_noise="--pixel-noise", size_noise="--size-noise", detect_prob="--detect-prob", servo_tau="--tau")


def config_from_args(args):
    if not 0 < args.rate <= MAX_RATE:
        sys.exit(f"invalid option: --rate must lie in (0, {MAX_RATE:.0f}] Hz")
    kw = dict(strategy=args.strategy, dt=1.0 / args.rate, servo_tau=args.tau, max_velocity=args.max_velocity,
              max_accel=args.accel, noise_std=args.noise, dropout=args.dropout, seed=args.seed,
              perception=args.perception, camera_fps=args.fps, latency=args.latency,
              pixel_noise=args.pixel_noise, size_noise=args.size_noise, detect_prob=args.detect_prob,
              estimator_order=args.order, compensate_latency=not args.no_latency_compensation,
              coast=args.coast, lost_after=args.lost_after, scan=not args.no_scan, deadband_deg=args.deadband,
              fov_scale=args.fov_scale, mount_error_deg=args.mount_error, latency_error=args.latency_error,
              tau_model=args.tau_model)
    if args.real:
        given = getattr(args, "given_options", set())
        kw.update({key: value for key, value in REAL.items() if REAL_OPTIONS[key] not in given})
        if "--perception" not in given:
            kw["perception"] = "camera"
    try:
        return TrackerConfig(**kw)
    except ValueError as exc:
        sys.exit(f"invalid option: {exc}")


def cmd_fk(args):
    robot = Robot()
    if not np.all(np.isfinite(args.q)):
        sys.exit("invalid option: --q needs five finite angles")
    q = np.radians(args.q)
    p, R = robot.camera_pose(q)
    print("joint angles [deg]:", np.round(args.q, 2))
    print(f"camera position [m]: {np.round(p, 4)}")
    print(f"optical axis (base frame): {np.round(R[:, 2], 4)}")
    print(f"inside joint limits: {robot.inside_limits(q)}")


def cmd_point(args):
    robot = Robot()
    if not np.all(np.isfinite(args.face)):
        sys.exit("invalid option: --face needs three finite coordinates")
    res = solve_pointing(robot, robot.mid(), args.face)
    print(f"face at {args.face} m")
    print(f"joint angles [deg]: {np.round(np.degrees(res.q), 2)}  ({', '.join(robot.joint_names)})")
    print(f"pointing error {math.degrees(res.error_norm):.4f} deg after {res.iterations} iterations, "
          f"converged: {res.converged}, joints on a limit: {int(res.at_limit.sum())}")


def cmd_track(args):
    tr = make_trajectory(args)
    cfg = config_from_args(args)
    res = run(tr, cfg)
    m = res.metrics()
    ok = res.success()
    vmax = cfg.max_velocity if cfg.max_velocity is not None else float(Robot().max_velocity[0])
    print(f"trajectory: {tr.kind}, duration {tr.duration:.1f} s, max face speed {tr.max_speed():.2f} m/s")
    line2 = (f"strategy {cfg.strategy}, perception {cfg.perception}, rate {args.rate:g} Hz, "
             f"servo lag {1000 * cfg.servo_tau:.0f} ms, v_max {math.degrees(vmax):.0f} deg/s")
    if cfg.perception == "camera":
        line2 += (f", camera {cfg.camera_fps:g} fps, latency {1000 * cfg.latency:.0f} ms, "
                  f"detections in {100 * m['detected']:.0f} % of periods")
    print(line2 + f", {m['compute_ms']:.2f} ms per period")
    at = lambda v: "never" if math.isnan(v) else f"at {v:.2f} s"
    print(f"face in view {at(m['acquire_time'])}, locked (< 3 deg) {at(m['lock_time'])}, "
          f"face lost {100 * m['lost']:.1f} % of the time")
    judged = m["eval_window"] > 0        # with an empty evaluation window there is nothing to report
    settled = f"{m['settled_error_deg']:.2f} deg" if judged else "n/a"
    outside = f"{100 * m['settled_out_of_view']:.1f} %" if judged else "n/a"
    print(f"rms error {m['rms_error_deg']:.2f} deg, max {m['max_error_deg']:.1f} deg, "
          f"settled {settled}, out of view {outside}, "
          f"saturated {100 * m['saturated']:.1f} %, joint limit {100 * m['at_limit']:.1f} %")
    outside = [f"{axis} {res.face[:, i].min():.2f} to {res.face[:, i].max():.2f} m (assumed {lo} to {hi} m)"
               for i, (axis, (lo, hi)) in enumerate(zip("xyz", (traj.X_RANGE, traj.Y_RANGE, traj.Z_RANGE)))
               if res.face[:, i].min() < lo - 1e-9 or res.face[:, i].max() > hi + 1e-9]
    if outside:
        print("note: the face leaves the workspace the model assumes: " + "; ".join(outside))
    if judged and m["eval_window"] < 0.5 * tr.duration:
        print(f"note: the verdict covers only the last {m['eval_window']:.1f} s of {tr.duration:.1f} s "
              f"(the face was first in view at {m['acquire_time']:.1f} s)")
    print("result: " + ("SUCCESS" if ok else "FAIL")
          + "  (one second after the face was first in view: out of view <= 1 % and rms error <= 3 deg; "
          + f"evaluated over {m['eval_window']:.1f} s"
          + ("" if m["eval_window"] >= MIN_WINDOW else f", too short to judge: at least {MIN_WINDOW:.0f} s needed") + ")")
    try:
        for path in (args.plot, args.animate):
            if path:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if args.plot:
            from visualize import plot_run
            plot_run(res, args.plot)
            print(f"plot saved to {args.plot}")
        if args.animate:
            from visualize import animate_run
            animate_run(res, args.animate)
            print(f"animation saved to {args.animate}")
    except (OSError, ValueError) as exc:
        sys.exit(f"cannot write the figure: {exc}")


def cmd_benchmark(args):
    from benchmark import run_benchmark
    numbers = [*args.taus, *args.rates, *args.latencies, *args.fps, args.noise, args.dropout, args.min_duration]
    if args.seed < 0:
        sys.exit("invalid option: --seed must be non-negative")
    if (args.n < 1 or not all(math.isfinite(v) and v >= 0 for v in numbers) or args.dropout > 1
            or not all(0 < r <= MAX_RATE for r in args.rates) or (args.workers is not None and args.workers < 1)
            or (args.perception == "camera" or args.real) and min(args.fps) <= 0):
        sys.exit(f"invalid option: --n and --workers >= 1, --rates in (0, {MAX_RATE:.0f}] Hz, --fps positive, "
                 "all other numbers finite and non-negative, --dropout <= 1")
    run_benchmark(n=args.n, seed=args.seed, strategies=args.strategies, taus=args.taus, rates=args.rates,
                  noise=args.noise, dropout=args.dropout, workers=args.workers, out=args.out,
                  perception="camera" if args.real and "--perception" not in args.given_options else args.perception,
                  latencies=args.latencies, fps=args.fps,
                  real=args.real, min_duration=args.min_duration, start_in_view=args.start_in_view)


def add_tracker_args(p):
    p.add_argument("--strategy", default="predictive", choices=STRATEGIES)
    p.add_argument("--rate", type=float, default=30.0, help="control rate [Hz]")
    p.add_argument("--tau", type=float, default=0.05, help="servo lag time constant [s]")
    p.add_argument("--tau-model", type=float, default=None,
                   help="servo lag the controller believes [s] (default: the true one); e.g. 0.08 = before the PINN identification")
    p.add_argument("--max-velocity", type=float, default=None, help="joint speed limit [rad/s]")
    p.add_argument("--accel", type=float, default=None, help="joint acceleration limit of the command [rad/s^2]")
    p.add_argument("--noise", type=float, default=0.0, help="oracle: face measurement noise [m]")
    p.add_argument("--dropout", type=float, default=0.0, help="oracle: probability of a missed measurement")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--perception", default="oracle", choices=PERCEPTIONS,
                   help="oracle: true face position; camera: pixel detections from the phone")
    p.add_argument("--fps", type=float, default=18.0, help="camera frame rate")
    p.add_argument("--latency", type=float, default=0.3, help="frame -> detection latency [s]")
    p.add_argument("--pixel-noise", type=float, default=0.0, help="detector noise [px]")
    p.add_argument("--size-noise", type=float, default=0.0, help="relative noise of the apparent face width")
    p.add_argument("--detect-prob", type=float, default=1.0, help="detection probability of a face in view")
    p.add_argument("--order", type=int, default=1, choices=[1, 2],
                   help="estimator: 1 constant velocity, 2 constant acceleration")
    p.add_argument("--no-latency-compensation", action="store_true")
    p.add_argument("--coast", type=float, default=TrackerConfig.coast, help="s of coasting after the face is lost")
    p.add_argument("--lost-after", type=float, default=TrackerConfig.lost_after,
                   help="s without detection before the face is lost")
    p.add_argument("--no-scan", action="store_true", help="do not sweep the shoulder when the face is lost")
    p.add_argument("--deadband", type=float, default=0.0, help="deg; no correction below this error")
    p.add_argument("--fov-scale", type=float, default=1.0, help="controller model error: field-of-view factor")
    p.add_argument("--mount-error", type=float, default=0.0, help="controller model error: camera tilt [deg]")
    p.add_argument("--latency-error", type=float, default=0.0,
                   help="controller believes detections are this much older [s]")
    p.add_argument("--real", action="store_true",
                   help="settings of the experiment with the real SO-101 + iPhone: 45 deg/s, 250 deg/s^2, 18 fps, "
                        "0.3 s latency, 8 px noise, 90 %% detection; camera perception unless --perception is given")


def cmd_identify(args):
    import pinn_servo as ps
    if not (args.window > 0 and args.steps > ps.WARMUP):
        sys.exit(f"invalid option: --window must be positive and --steps more than {ps.WARMUP} "
                 f"(tau is frozen during the first {ps.WARMUP} steps)")
    try:
        t, u, q = ps.load_session(args.session, args.joint)
        t0, t1 = ps.active_window(t, u, args.window)
        tw, uw, qw = ps.window(t, u, q, t0, t1)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        sys.exit(f"cannot use the session file: {exc}")
    print(f"session: {args.session}, joint {args.joint}, {len(t)} samples over {t[-1]:.0f} s; "
          f"window {t0:.0f}-{t1:.0f} s ({len(tw)} samples)")
    tau_ls, e_ls = ps.fit_tau_least_squares(tw, uw, qw)
    print(f"least squares: tau {tau_ls:.3f} s (simulated response rms {e_ls:.2f} deg)")
    try:
        r = ps.fit_pinn(tw, uw, qw, adam_steps=args.steps, verbose=True)
    except ImportError:
        sys.exit("the PINN needs PyTorch: pip install torch")
    print(f"PINN: tau {r['tau']:.3f} s (network rms {ps.rms(r['predict'](tw), qw):.2f} deg against the measurement, "
          f"{r['history']['seconds']:.0f} s of training)")
    e_tau = ps.rms(ps.simulate_servo(t, u, r["tau"], q[0]), q)
    print(f"whole session: servo ODE with the PINN tau reproduces the measured angle with rms {e_tau:.2f} deg "
          f"(command alone: {ps.rms(u, q):.2f} deg)")


def main(argv=None):
    # no abbreviations: every option is spelled out, so --real can tell which ones the user gave
    parser = argparse.ArgumentParser(description="SO-101 face-tracking camera simulator", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fk", help="forward kinematics", allow_abbrev=False)
    p.add_argument("--q", nargs=5, type=float, required=True, metavar="DEG")
    p.set_defaults(func=cmd_fk)

    p = sub.add_parser("point", help="inverse kinematics: aim the camera at a point", allow_abbrev=False)
    p.add_argument("--face", nargs=3, type=float, required=True, metavar="M")
    p.set_defaults(func=cmd_point)

    p = sub.add_parser("track", help="simulate tracking of a face trajectory", allow_abbrev=False)
    p.add_argument("--trajectory", default="lateral")
    p.add_argument("--csv", default=None, help="CSV with t,x,y,z instead of a built-in trajectory")
    p.add_argument("--speed", type=float, default=0.8, help="face speed [m/s]")
    p.add_argument("--duration", type=float, default=8.0)
    add_tracker_args(p)
    p.add_argument("--plot", metavar="PNG")
    p.add_argument("--animate", metavar="GIF")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("benchmark", help="random trajectories x strategies x servo lag x rate", allow_abbrev=False)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    p.add_argument("--taus", nargs="+", type=float, default=[0.0, 0.05, 0.1])
    p.add_argument("--rates", nargs="+", type=int, default=[15, 30, 60])
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out", default=None,
                   help="result CSV (default: results/benchmark_n<n>_seed<seed>.csv)")
    p.add_argument("--perception", default="oracle", choices=PERCEPTIONS)
    p.add_argument("--latencies", nargs="+", type=float, default=[0.3], help="camera: latencies [s]")
    p.add_argument("--fps", nargs="+", type=float, default=[18.0], help="camera: frame rates")
    p.add_argument("--real", action="store_true",
                   help="settings of the real-arm experiment (camera perception unless --perception is given)")
    p.add_argument("--min-duration", type=float, default=0.0,
                   help="precede every trajectory by a stand-still phase so that it lasts at least this long [s]")
    p.add_argument("--start-in-view", action="store_true", help="point the camera at the face at t = 0")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("identify", help="identify the servo time constant from a real session log with a PINN", allow_abbrev=False)
    p.add_argument("--session", required=True, help="CSV with t, <joint>_cmd, <joint>_present")
    p.add_argument("--joint", default="pan")
    p.add_argument("--window", type=float, default=20.0, help="length of the most active window used [s]")
    p.add_argument("--steps", type=int, default=3000, help="Adam steps before L-BFGS")
    p.set_defaults(func=cmd_identify)

    args = parser.parse_args(argv)
    args.given_options = {token.split("=")[0] for token in (sys.argv[1:] if argv is None else argv) if token.startswith("--")}
    args.func(args)


if __name__ == "__main__":
    main()
