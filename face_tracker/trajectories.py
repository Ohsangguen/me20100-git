"""Face trajectories: where the face centre is at time t, in the base frame.

The arm stands on a table at the origin; a person sits or walks in front of
it.  Coordinates: x forward from the base, y to the left, z up (metres).
Faces are 0.3-1.5 m away and 0.1-0.9 m above the table.  Every generator is
deterministic for a given seed, and every trajectory can report its speed so
that tests can check the speed limits.

Kinds
    static          face does not move
    line            straight walk from A to B at constant speed, then stops
    lateral         sinusoidal side-to-side motion (swaying, pacing)
    stop_go         walks, stops, walks again (sharp accelerations)
    circle          walks round the robot at constant angular speed
    waypoints       random waypoints joined at constant speed (seeded)
    approach        walks towards the robot and back (depth, so the face size, changes)
    bob             crouches and stands up (vertical motion only)
    wander          smooth 3-D motion, three sinusoids with different periods
    diagonal        straight walk that comes closer while rising (line with other endpoints)
    csv             times and positions read from a file
"""

import csv
import math
from dataclasses import dataclass, field

import numpy as np

X_RANGE = (0.35, 1.5)
Y_RANGE = (-1.0, 1.0)
Z_RANGE = (0.1, 0.9)


@dataclass
class Trajectory:
    kind: str
    duration: float
    position: callable                 # t -> np.array(3)
    params: dict = field(default_factory=dict)

    def velocity(self, t, h=1e-3):
        return (self.position(t + h) - self.position(t - h)) / (2 * h)

    def sample(self, dt):
        times = np.arange(0.0, self.duration + 1e-12, dt)
        return times, np.array([self.position(t) for t in times])

    def max_speed(self, dt=0.01):
        times = np.arange(dt, self.duration, dt)
        return max((np.linalg.norm(self.velocity(t)) for t in times), default=0.0)


def static(point, duration=5.0):
    p = np.asarray(point, dtype=float)
    return Trajectory("static", duration, lambda t: p.copy(), dict(point=p.tolist()))


def line(start, end, speed, pause=1.0, kind="line"):
    a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    length = np.linalg.norm(b - a)
    t_move = length / speed if speed > 0 else 0.0

    def pos(t):
        s = min(max((t - pause) / t_move, 0.0), 1.0) if t_move > 0 else 1.0
        return a + s * (b - a)

    return Trajectory(kind, pause + t_move + pause, pos,
                      dict(start=a.tolist(), end=b.tolist(), speed=speed))


def lateral(centre, amplitude, period, duration=10.0):
    c = np.asarray(centre, dtype=float)

    def pos(t):
        return c + np.array([0.0, amplitude * math.sin(2 * math.pi * t / period), 0.0])

    return Trajectory("lateral", duration, pos,
                      dict(centre=c.tolist(), amplitude=amplitude, period=period))


def stop_go(start, step, speed, n_moves=3, pause=1.0):
    """Move `step` at `speed`, wait `pause`, repeat n_moves times."""
    a = np.asarray(start, dtype=float)
    d = np.asarray(step, dtype=float)
    t_move = np.linalg.norm(d) / speed
    period = t_move + pause

    def pos(t):
        k = min(int(t // period), n_moves)
        tau = t - k * period
        if k >= n_moves:
            return a + n_moves * d
        s = min(tau / t_move, 1.0)
        return a + k * d + s * d

    return Trajectory("stop_go", n_moves * period + pause, pos,
                      dict(start=a.tolist(), step=d.tolist(), speed=speed, n_moves=n_moves))


def circle(centre, radius, speed, height, duration=None, start_angle=0.0):
    """Walk on a circle around `centre` (x, y) at tangential `speed`."""
    omega = speed / radius
    duration = 2 * math.pi / omega if duration is None else duration

    def pos(t):
        a = start_angle + omega * t
        return np.array([centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a), height])

    return Trajectory("circle", duration, pos,
                      dict(centre=list(centre), radius=radius, speed=speed, height=height))


def approach(centre, amplitude, period, duration=10.0, drift=0.0):
    """Walks towards the robot and back along x (optionally drifting sideways
    by `drift`); the face size in the image changes with the distance."""
    c = np.asarray(centre, dtype=float)

    def pos(t):
        a = 2 * math.pi * t / period
        return np.array([c[0] + amplitude * math.cos(a), c[1] + drift * math.sin(a), c[2]])

    return Trajectory("approach", duration, pos,
                      dict(centre=c.tolist(), amplitude=amplitude, period=period, drift=drift))


def bob(centre, amplitude, period, duration=10.0):
    """Crouches and stands up: sinusoidal vertical motion."""
    c = np.asarray(centre, dtype=float)

    def pos(t):
        return np.array([c[0], c[1], c[2] + amplitude * math.sin(2 * math.pi * t / period)])

    return Trajectory("bob", duration, pos, dict(centre=c.tolist(), amplitude=amplitude, period=period))


def wander(centre, amplitudes, speed, duration=10.0, ratios=(0.7, 1.0, 1.3), phases=(0.0, 1.0, 2.0)):
    """Smooth 3-D motion: one sinusoid per axis with different periods, so the
    face moves sideways, up and down and closer at the same time.  The speed
    never exceeds `speed` (|v| <= |A * omega|)."""
    c, amp = np.asarray(centre, dtype=float), np.asarray(amplitudes, dtype=float)
    ratio, phase = np.asarray(ratios, dtype=float), np.asarray(phases, dtype=float)
    omega = speed / np.linalg.norm(amp * ratio)

    def pos(t):
        return c + amp * np.sin(omega * ratio * t + phase)

    return Trajectory("wander", duration, pos,
                      dict(centre=c.tolist(), amplitudes=amp.tolist(), speed=speed, omega=omega))


def waypoints(rng, n_points=5, speed=None, pause=0.5):
    """Random waypoints inside the face region joined at constant speed."""
    speed = rng.uniform(0.3, 1.5) if speed is None else speed
    pts = np.column_stack([rng.uniform(*X_RANGE, n_points), rng.uniform(*Y_RANGE, n_points),
                           rng.uniform(*Z_RANGE, n_points)])
    segs = []
    t = pause
    for a, b in zip(pts[:-1], pts[1:]):
        dur = np.linalg.norm(b - a) / speed
        segs.append((t, t + dur, a, b))
        t += dur + pause
    duration = t

    def pos(time):
        if time <= segs[0][0]:
            return pts[0].copy()
        for t0, t1, a, b in segs:
            if time <= t1:
                s = (time - t0) / (t1 - t0)
                return a + s * (b - a) if time >= t0 else a.copy()
        return pts[-1].copy()

    return Trajectory("waypoints", duration, pos,
                      dict(points=pts.tolist(), speed=speed, pause=pause))


def from_csv(path):
    """Face trajectory from a file with columns t, x, y, z (header required,
    any order, extra columns ignored, '#' comment lines allowed, any sampling
    rate); linear interpolation between rows.  This is the format a grader
    uses to supply their own trajectory: the controller never reads it."""
    with open(path, encoding="utf-8-sig") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.DictReader(lines, skipinitialspace=True))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    cols = {k.strip().lower(): k for k in rows[0].keys() if k}
    missing = [c for c in ("t", "x", "y", "z") if c not in cols]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; need t,x,y,z")
    try:
        times = np.array([float(r[cols["t"]]) for r in rows])
        pts = np.array([[float(r[cols[c]]) for c in ("x", "y", "z")] for r in rows])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: non-numeric value ({exc})") from None
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(pts)):
        raise ValueError(f"{path}: NaN or inf in the data")
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: times must increase (no repeated or decreasing time)")
    if times[-1] <= times[0]:
        raise ValueError(f"{path}: the trajectory needs at least two distinct times")
    t0 = times[0]
    times = times - t0                                   # the run starts at the first row

    def pos(t):
        return np.array([np.interp(t, times, pts[:, k]) for k in range(3)])

    return Trajectory("csv", float(times[-1]), pos, dict(path=path, rows=len(rows), t0=float(t0)))


def pad(trajectory, before, after):
    """The same trajectory with the face standing still for `before`
    seconds at its start and `after` seconds at its end."""
    d = trajectory.duration
    return Trajectory(trajectory.kind, before + d + after,
                      lambda t: trajectory.position(min(max(0.0, t - before), d)),
                      dict(trajectory.params, pause=before))


def extend(trajectory, min_duration):
    """The same trajectory preceded by a stand-still phase so that it lasts
    at least min_duration: the face waits where the trajectory starts, then
    moves.  (A robot that first has to find the face then still sees the
    whole motion, which keeps the evaluation window comparable.)"""
    if trajectory.duration >= min_duration:
        return trajectory
    hold = min_duration - trajectory.duration
    return Trajectory(trajectory.kind, float(min_duration), lambda t: trajectory.position(max(0.0, t - hold)),
                      dict(trajectory.params, hold_before=hold))


def random_trajectory(rng):
    """One random trajectory of a random kind (for the benchmark)."""
    kind = rng.choice(["line", "lateral", "stop_go", "circle", "waypoints"])
    h = rng.uniform(*Z_RANGE)
    if kind == "line":
        a = [rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE), h]
        b = [rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE), h]
        return line(a, b, rng.uniform(0.3, 1.5))
    if kind == "lateral":
        amplitude, speed = rng.uniform(0.2, 0.8), rng.uniform(0.3, 1.5)
        return lateral([rng.uniform(0.5, 1.2), 0.0, h], amplitude, 2 * math.pi * amplitude / speed)
    if kind == "stop_go":
        a = [rng.uniform(0.5, 1.2), rng.uniform(-0.8, 0.2), h]
        return stop_go(a, [rng.uniform(-0.2, 0.2), rng.uniform(0.1, 0.4), 0.0], rng.uniform(0.3, 1.5))
    if kind == "circle":
        # an arc in front of the robot (the pan joint cannot turn round)
        radius = rng.uniform(0.5, 1.2)
        start = rng.uniform(-1.2, 0.2)
        sweep = rng.uniform(0.5, 1.0)                    # rad, stays within +-1.2 rad
        speed = min(rng.uniform(0.3, 1.5), sweep * radius / 2.0)   # at least 2 s on the arc
        return circle([0.0, 0.0], radius, speed, h, duration=sweep * radius / speed,
                      start_angle=start)
    return waypoints(rng)
