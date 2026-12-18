"""Unit tests of the face trajectories."""

import math

import numpy as np
import pytest

from trajectories import (X_RANGE, Y_RANGE, Z_RANGE, approach, bob, circle, from_csv, lateral, line, pad,
                          random_trajectory, static, stop_go, wander, waypoints)


def test_static():
    tr = static([1, 0, 0.5], 3.0)
    assert tr.position(0.0) == pytest.approx([1, 0, 0.5]) and tr.position(2.9) == pytest.approx([1, 0, 0.5])
    assert tr.max_speed() == pytest.approx(0.0, abs=1e-9)


def test_line_speed_and_endpoints():
    tr = line([1, -1, 0.5], [1, 1, 0.5], speed=0.5, pause=1.0)
    assert tr.duration == pytest.approx(1 + 4 + 1)
    assert tr.position(0.5) == pytest.approx([1, -1, 0.5])           # still paused
    assert tr.position(3.0) == pytest.approx([1, 0, 0.5])            # halfway at t = 1 + 2
    assert tr.position(5.5) == pytest.approx([1, 1, 0.5])            # arrived
    assert np.linalg.norm(tr.velocity(3.0)) == pytest.approx(0.5, rel=1e-6)
    assert tr.max_speed() == pytest.approx(0.5, rel=1e-3)


def test_lateral_is_a_sine_with_the_given_period():
    tr = lateral([0.8, 0, 0.5], amplitude=0.3, period=2.0, duration=4.0)
    assert tr.position(0.5) == pytest.approx([0.8, 0.3, 0.5])
    assert tr.position(1.0) == pytest.approx([0.8, 0.0, 0.5], abs=1e-12)
    assert tr.max_speed() == pytest.approx(0.3 * 2 * math.pi / 2.0, rel=1e-3)


def test_stop_go_moves_in_steps():
    tr = stop_go([0.8, 0, 0.5], [0, 0.4, 0], speed=1.0, n_moves=2, pause=1.0)
    assert tr.position(0.2) == pytest.approx([0.8, 0.2, 0.5])         # moving in the first 0.4 s
    assert tr.position(1.0) == pytest.approx([0.8, 0.4, 0.5])         # first pause
    assert tr.position(1.6) == pytest.approx([0.8, 0.6, 0.5])         # second move
    assert tr.position(10.0) == pytest.approx([0.8, 0.8, 0.5])
    assert tr.max_speed() == pytest.approx(1.0, rel=1e-3)


def test_pad_stands_still_before_and_after():
    tr = pad(line([1.0, -0.5, 0.5], [1.0, 0.5, 0.5], 0.5, pause=0.0), 1.0, 0.5)
    assert tr.duration == pytest.approx(3.5)
    assert tr.position(0.5) == pytest.approx([1.0, -0.5, 0.5])
    assert tr.position(2.0) == pytest.approx([1.0, 0.0, 0.5])
    assert tr.position(3.3) == pytest.approx([1.0, 0.5, 0.5])


def test_circle_radius_and_speed():
    tr = circle([0, 0], radius=1.0, speed=0.5, height=0.5, duration=2.0)
    for t in (0.0, 0.7, 1.9):
        p = tr.position(t)
        assert math.hypot(p[0], p[1]) == pytest.approx(1.0) and p[2] == 0.5
    assert tr.max_speed() == pytest.approx(0.5, rel=1e-3)


def test_waypoints_are_inside_the_region_and_seeded():
    a = waypoints(np.random.default_rng(5), speed=1.0)
    b = waypoints(np.random.default_rng(5), speed=1.0)
    for t in np.linspace(0, a.duration, 50):
        assert a.position(t) == pytest.approx(b.position(t))
        p = a.position(t)
        assert X_RANGE[0] <= p[0] <= X_RANGE[1] and Y_RANGE[0] <= p[1] <= Y_RANGE[1] and Z_RANGE[0] <= p[2] <= Z_RANGE[1]
    assert a.max_speed() == pytest.approx(1.0, rel=1e-2)


def test_approach_changes_the_distance_only():
    tr = approach([0.95, 0.0, 0.5], 0.45, 2 * math.pi * 0.45 / 0.9, 10.0, drift=0.15)
    xs = np.array([tr.position(t)[0] for t in np.arange(0, 10, 0.01)])
    assert xs.min() == pytest.approx(0.5, abs=1e-3) and xs.max() == pytest.approx(1.4, abs=1e-3)
    assert all(tr.position(t)[2] == pytest.approx(0.5) for t in (0.0, 1.3, 4.7))
    assert tr.max_speed() == pytest.approx(0.9, rel=1e-3)


def test_bob_is_vertical_only():
    tr = bob([0.9, 0.0, 0.5], 0.35, 2 * math.pi * 0.35 / 0.7, 8.0)
    zs = np.array([tr.position(t)[2] for t in np.arange(0, 8, 0.01)])
    assert zs.min() == pytest.approx(0.15, abs=1e-3) and zs.max() == pytest.approx(0.85, abs=1e-3)
    assert all(tr.position(t)[:2] == pytest.approx([0.9, 0.0]) for t in (0.0, 1.1, 3.3))
    assert tr.max_speed() == pytest.approx(0.7, rel=1e-3)


def test_wander_moves_on_all_three_axes_within_the_speed():
    tr = wander([0.9, 0.0, 0.5], [0.3, 0.6, 0.3], 1.2, 12.0)
    pts = np.array([tr.position(t) for t in np.arange(0, 12, 0.01)])
    assert (pts.max(axis=0) - pts.min(axis=0) > [0.5, 1.0, 0.5]).all()
    assert pts[:, 0].min() >= X_RANGE[0] and pts[:, 2].min() >= Z_RANGE[0] and pts[:, 2].max() <= Z_RANGE[1]
    assert 0.8 * 1.2 <= tr.max_speed() <= 1.2 * 1.001


def test_line_can_carry_another_kind_name():
    tr = line([1.4, -0.7, 0.2], [0.5, 0.7, 0.85], 1.0, kind="diagonal")
    assert tr.kind == "diagonal" and tr.position(tr.duration) == pytest.approx([0.5, 0.7, 0.85])


def test_random_trajectories_respect_the_speed_range():
    rng = np.random.default_rng(0)
    kinds = set()
    for _ in range(40):
        tr = random_trajectory(rng)
        kinds.add(tr.kind)
        assert tr.max_speed() <= 1.5 * 1.01 + 1e-9
        assert tr.duration > 0.5
    assert kinds == {"line", "lateral", "stop_go", "circle", "waypoints"}


def test_csv(tmp_path):
    f = tmp_path / "face.csv"
    f.write_text("t,x,y,z\n0,1,0,0.5\n2,1,1,0.5\n", encoding="utf-8")
    tr = from_csv(str(f))
    assert tr.duration == 2.0
    assert tr.position(1.0) == pytest.approx([1, 0.5, 0.5])
