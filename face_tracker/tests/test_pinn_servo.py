"""Tests of the servo model reference solution and of the PINN that identifies
its time constant.  Expected values come from the analytical solution of
tau q' + q = u, not from the code under test."""

import math
import os

import numpy as np
import pytest

import pinn_servo as ps

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION = os.path.join(HERE, "data", "real_sessions", "track_20261103_014608.csv")


def test_step_response_matches_the_analytical_solution():
    # u = 0 -> 10 deg step at t = 0: q(t) = 10 (1 - exp(-t / tau))
    t = np.linspace(0.0, 2.0, 201)
    u = np.full_like(t, 10.0)
    q = ps.simulate_servo(t, u, tau=0.25, q0=0.0)
    assert q == pytest.approx(10.0 * (1.0 - np.exp(-t / 0.25)), abs=1e-12)
    assert q[25] == pytest.approx(10.0 * (1.0 - math.exp(-1.0)), abs=1e-12)      # 63.2 % after one time constant


def test_ramp_response_lags_by_tau_times_the_slope():
    # u = 5 t: after the transient q = 5 (t - tau), i.e. a lag of tau * slope = 1 deg
    t = np.linspace(0.0, 4.0, 401)
    q = ps.simulate_servo(t, 5.0 * t, tau=0.2, q0=0.0)
    assert q[-1] == pytest.approx(5.0 * (4.0 - 0.2), abs=1e-6)
    assert (5.0 * t - q)[-1] == pytest.approx(1.0, abs=1e-6)


def test_uneven_sampling_gives_the_same_response():
    rng = np.random.default_rng(0)
    t = np.sort(np.concatenate([[0.0, 3.0], rng.uniform(0.0, 3.0, 150)]))
    q = ps.simulate_servo(t, np.full_like(t, 4.0), tau=0.3, q0=1.0)
    assert q == pytest.approx(4.0 + (1.0 - 4.0) * np.exp(-t / 0.3), abs=1e-12)


def test_least_squares_recovers_a_known_tau():
    t = np.arange(0.0, 20.0, 0.06)
    u = 15.0 * np.sin(0.9 * t) + 6.0 * np.sin(2.3 * t)
    q = ps.simulate_servo(t, u, tau=0.185)
    tau, err = ps.fit_tau_least_squares(t, u, q)
    assert tau == pytest.approx(0.185, abs=0.0026) and err < 0.02


def test_load_session_and_window():
    t, u, q = ps.load_session(SESSION)
    assert t[0] == 0.0 and (np.diff(t) >= 0).all() and len(t) == len(u) == len(q) > 500
    assert np.isfinite(u).all() and np.isfinite(q).all() and abs(u).max() < 110
    tw, uw, qw = ps.window(t, u, q, 15.0, 35.0)
    assert tw[0] == 0.0 and 19.0 < tw[-1] <= 20.0 and len(tw) == len(uw) == len(qw)
    a, b = ps.active_window(t, u, 20.0)
    assert b - a == pytest.approx(20.0) and np.std(ps.window(t, u, q, a, b)[1]) >= np.std(uw) - 1e-9


def test_load_session_rejects_a_file_without_the_joint(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("t,pan_cmd\n0,1\n1,2\n")
    with pytest.raises(ValueError):
        ps.load_session(str(p))


def test_real_servo_is_slower_than_the_value_assumed_at_first():
    # independent of the PINN: on the logged session a first-order lag with tau near 0.2 s
    # explains the measurement better than the 0.08 s assumed before the measurement
    t, u, q = ps.load_session(SESSION)
    tau, err = ps.fit_tau_least_squares(t, u, q)
    assert 0.12 < tau < 0.30
    assert err < ps.rms(ps.simulate_servo(t, u, 0.08, q[0]), q) < ps.rms(u, q)


torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def synthetic():
    t = np.arange(0.0, 8.0, 0.06)
    u = 12.0 * np.sin(1.1 * t) + 5.0 * np.sin(2.9 * t + 0.4)
    q_true = ps.simulate_servo(t, u, tau=0.2)
    q_meas = q_true + np.random.default_rng(1).normal(0.0, 0.05, len(t))
    return t, u, q_true, q_meas


def test_command_interpolation_is_piecewise_linear():
    tk = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
    uk = torch.tensor([0.0, 10.0, -10.0], dtype=torch.float64)
    t = torch.tensor([[0.0], [0.5], [1.0], [2.0], [3.0]], dtype=torch.float64)
    assert ps._interp(t, tk, uk).ravel().tolist() == pytest.approx([0.0, 5.0, 10.0, 0.0, -10.0])


def test_network_derivative_by_autograd_matches_a_finite_difference():
    net = ps.make_network(8.0, seed=3)
    t = torch.tensor([[1.3], [4.1]], dtype=torch.float64, requires_grad=True)
    q = net(t)
    dq = torch.autograd.grad(q, t, torch.ones_like(q))[0]
    h = 1e-6
    fd = (net(t.detach() + h) - net(t.detach() - h)) / (2 * h)
    assert dq.ravel().tolist() == pytest.approx(fd.ravel().tolist(), rel=1e-5, abs=1e-6)


def test_pinn_recovers_tau_from_synthetic_data(synthetic):
    t, u, q_true, q_meas = synthetic
    r = ps.fit_pinn(t, u, q_meas, adam_steps=1500, lbfgs_iters=150, n_colloc=800, warmup=400, seed=0)
    assert r["tau"] == pytest.approx(0.2, rel=0.08)                    # true value 0.2 s, start value 0.05 s
    assert ps.rms(r["predict"](t), q_true) < 0.15                      # deg, against the noise-free response
    assert r["history"]["tau_path"][0] == pytest.approx(0.05)


def test_pinn_with_sparse_data_beats_the_data_only_network(synthetic):
    t, u, q_true, q_meas = synthetic
    idx = ps.sparse_indices(len(t), 10)                                # one sample per 0.6 s
    held = np.setdiff1d(np.arange(len(t)), idx)
    kw = dict(adam_steps=1500, lbfgs_iters=150, seed=0)
    e_nn = ps.rms(ps.fit_nn(t, q_meas, idx, **kw)["predict"](t[held]), q_true[held])
    e_pinn = ps.rms(ps.fit_pinn(t, u, q_meas, idx, n_colloc=800, warmup=400, **kw)["predict"](t[held]), q_true[held])
    assert e_pinn < 0.5 and e_pinn < 0.5 * e_nn
