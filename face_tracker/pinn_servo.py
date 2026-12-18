"""Physics-informed neural network (PINN) for the servo model of the tracker.

The simulator assumes that a joint follows its command as a first-order lag,

    tau * dq/dt + q = u(t),                                   (servo ODE)

where u is the commanded angle and q the actual angle.  The time constant
tau decides how far the controller has to look ahead, so it should come from
the real arm and not from a guess.  This module identifies tau from logged
sessions of the real SO-101 (time, commanded pan angle, measured pan angle):

    q_theta(t)   a small network that represents the joint angle over time
    L_PDE        mean of (tau * dq_theta/dt + q_theta - u)^2 at collocation
                 times, dq_theta/dt by automatic differentiation
    L_IC         (q_theta(t0) - q_meas(t0))^2, the initial condition
    L_Data       mean of (q_theta(t_i) - q_meas(t_i))^2 at the measurements
    L            L_PDE + w_ic * L_IC + w_data * L_Data

tau is a trainable parameter (an inverse problem): the optimiser finds the
network and the time constant that satisfy the ODE and the data together.
A data-only network with the same architecture (fit_nn) is the baseline.

Three choices matter on real (noisy, quantised) measurements, where the first
version returned tau between 0.02 and 0.17 s for a servo whose least-squares
tau is 0.18-0.25 s:
    - tau is frozen for the first `warmup` Adam steps.  While the network
      has not learnt the signal its derivative is meaningless, and the
      optimiser lowers the residual by shrinking tau towards 0 (q = u).
    - the data weight is 1, not 10, and the Fourier features stop at 1 Hz.
      A network that follows the measurement noise has a noisy derivative,
      and noise in dq/dt biases tau towards 0 (errors in variables).

Units: time in seconds, angles in degrees.  PyTorch is only needed for this
module; the rest of the package runs without it.
"""

import csv
import math
import time

import numpy as np

ANGLE_SCALE = 10.0          # degrees per network output unit


# ---------------------------------------------------------------- data and reference model
def load_session(path, joint="pan"):
    """Read a session log (columns t, <joint>_cmd, <joint>_present) and return
    times starting at 0 [s], commanded and measured angles [deg]."""
    t, u, q = [], [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                a, b, c = float(row["t"]), float(row[f"{joint}_cmd"]), float(row[f"{joint}_present"])
            except (KeyError, ValueError):
                continue
            if math.isfinite(a) and math.isfinite(b) and math.isfinite(c):
                t.append(a), u.append(b), q.append(c)
    if len(t) < 10:
        raise ValueError(f"{path}: fewer than 10 valid rows for joint {joint!r}")
    t = np.asarray(t) - t[0]
    return t, np.asarray(u), np.asarray(q)


def window(t, u, q, t0, t1):
    """The samples with t0 <= t <= t1, time shifted to start at 0."""
    m = (t >= t0) & (t <= t1)
    return t[m] - t[m][0], u[m], q[m]


def simulate_servo(t, u, tau, q0=None):
    """Exact solution of tau q' + q = u for a command that is linear between
    the samples (the reference the PINN is compared with)."""
    t, u = np.asarray(t, float), np.asarray(u, float)
    q = np.empty_like(u)
    q[0] = u[0] if q0 is None else q0
    for k in range(1, len(t)):
        h = t[k] - t[k - 1]
        if h <= 0:
            q[k] = q[k - 1]
            continue
        a = math.exp(-h / tau)
        slope = (u[k] - u[k - 1]) / h
        # q(t) = u(t) - tau*slope + (q0 - u0 + tau*slope) * exp(-(t - t0)/tau)
        q[k] = u[k] - tau * slope + (q[k - 1] - u[k - 1] + tau * slope) * a
    return q


def fit_tau_least_squares(t, u, q, taus=None):
    """Classical baseline: the tau whose simulated response has the smallest
    rms error against the measurement (grid search)."""
    taus = np.arange(0.02, 0.61, 0.005) if taus is None else taus
    errs = [float(np.sqrt(np.mean((simulate_servo(t, u, tau, q[0]) - q) ** 2))) for tau in taus]
    k = int(np.argmin(errs))
    return float(taus[k]), errs[k]


def active_window(t, u, length=20.0, step=1.0):
    """Start and end time of the `length`-second window in which the command
    moves the most (largest standard deviation)."""
    best, t0 = -1.0, 0.0
    for a in np.arange(0.0, max(t[-1] - length, 0.0) + 1e-9, step):
        m = (t >= a) & (t <= a + length)
        if m.sum() > 10 and np.std(u[m]) > best:
            best, t0 = float(np.std(u[m])), float(a)
    return t0, min(t0 + length, float(t[-1]))


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ---------------------------------------------------------------- networks
def _torch():
    import torch
    return torch


def make_network(duration, hidden=64, layers=3, n_freq=24, f_max=1.0, seed=0):
    """q_theta(t): Fourier features of time (so that a plain MLP can follow a
    signal lasting tens of seconds) followed by a tanh MLP."""
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            freqs = torch.linspace(1.0 / duration, f_max, n_freq, dtype=torch.float64)
            self.register_buffer("omega", 2 * math.pi * freqs.reshape(1, -1))
            self.duration = duration
            dims = [2 * n_freq + 1] + [hidden] * layers + [1]
            blocks = []
            for i in range(len(dims) - 1):
                blocks.append(nn.Linear(dims[i], dims[i + 1]).double())
                if i < len(dims) - 2:
                    blocks.append(nn.Tanh())
            self.mlp = nn.Sequential(*blocks)

        def forward(self, t):
            x = torch.cat([t / self.duration, torch.sin(t * self.omega), torch.cos(t * self.omega)], dim=1)
            return ANGLE_SCALE * self.mlp(x)

    torch.manual_seed(seed)
    net = Net()
    for m in net.mlp:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


def _col(a):
    torch = _torch()
    return torch.as_tensor(np.asarray(a, dtype=np.float64).reshape(-1, 1))


def _interp(t, tk, uk):
    """Piecewise-linear command u(t) as a torch function of t (tk, uk tensors)."""
    torch = _torch()
    idx = torch.clamp(torch.searchsorted(tk, t.detach().reshape(-1).contiguous()), 1, len(tk) - 1)
    t0, t1, u0, u1 = tk[idx - 1], tk[idx], uk[idx - 1], uk[idx]
    w = (t.reshape(-1) - t0) / torch.clamp(t1 - t0, min=1e-9)
    return (u0 + w * (u1 - u0)).reshape(-1, 1)


def _train(net, params, loss_fn, adam_steps, lbfgs_iters, lr, verbose, name, extra=(), warmup=0):
    torch = _torch()
    history = {"total": []}
    t_start = time.time()

    def record(total, parts):
        history["total"].append(float(total.detach()))
        for k, v in parts.items():
            history.setdefault(k, []).append(float(v.detach()))

    # physical parameters (extra) get a 10 times larger step: they are single numbers far from their start value
    groups = [{"params": [p for p in params if not any(p is e for e in extra)]}]
    if extra:
        groups.append({"params": list(extra), "lr": 10 * lr})
    opt = torch.optim.Adam(groups, lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.05 ** (1 / max(adam_steps, 1)))
    for step in range(adam_steps):
        for e in extra:                      # physical parameters stay fixed while the network first learns the signal
            e.requires_grad_(step >= warmup)
        opt.zero_grad()
        total, parts = loss_fn()
        total.backward()
        opt.step()
        sched.step()
        record(total, parts)
        if verbose and step % 1000 == 0:
            print(f"[{name}] Adam {step:5d}  loss {float(total):.3e}  " + "  ".join(f"{k} {float(v):.3g}" for k, v in parts.items()))
    if lbfgs_iters:
        lbfgs = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_iters, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            total, parts = loss_fn()
            total.backward()
            record(total, parts)
            return total

        lbfgs.step(closure)
    total, parts = loss_fn()
    if verbose:
        print(f"[{name}] final loss {float(total):.3e}  " + "  ".join(f"{k} {float(v):.3g}" for k, v in parts.items())
              + f"  ({time.time() - t_start:.0f} s)")
    history["adam_steps"] = adam_steps
    history["seconds"] = time.time() - t_start
    return history


def _predictor(net):
    torch = _torch()

    def predict(t):
        with torch.no_grad():
            return net(_col(t)).numpy().ravel()
    return predict


def fit_nn(t, q, data_idx=None, adam_steps=3000, lbfgs_iters=300, lr=2e-3, seed=0, verbose=False):
    """Data-only baseline: the same network trained on the measurements alone."""
    torch = _torch()
    idx = np.arange(len(t)) if data_idx is None else np.asarray(data_idx)
    net = make_network(float(t[-1] - t[0]), seed=seed)
    td, qd = _col(t[idx]), _col(q[idx])

    def loss_fn():
        loss = torch.mean(((net(td) - qd) / ANGLE_SCALE) ** 2)
        return loss, {"data": loss}

    history = _train(net, list(net.parameters()), loss_fn, adam_steps, lbfgs_iters, lr, verbose, "NN")
    return {"predict": _predictor(net), "history": history, "net": net}


WARMUP = 800    # Adam steps with tau frozen (see the module docstring)


def fit_pinn(t, u, q, data_idx=None, tau0=0.05, n_colloc=2000, w_data=1.0, w_ic=10.0,
             adam_steps=3000, lbfgs_iters=300, lr=2e-3, seed=0, verbose=False, warmup=WARMUP, f_max=1.0):
    """PINN with trainable tau.  t, u, q: the session (command known at every
    sample); data_idx: the samples whose measured angle is used as data."""
    torch = _torch()
    idx = np.arange(len(t)) if data_idx is None else np.asarray(data_idx)
    duration = float(t[-1] - t[0])
    net = make_network(duration, seed=seed, f_max=f_max)
    log_tau = torch.nn.Parameter(torch.tensor(math.log(tau0), dtype=torch.float64))
    tk, uk = torch.as_tensor(t, dtype=torch.float64), torch.as_tensor(u, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    tc = _col(np.sort(np.concatenate([rng.uniform(t[0], t[-1], n_colloc), t]))).requires_grad_(True)
    uc = _interp(tc, tk, uk).detach()
    td, qd = _col(t[idx]), _col(q[idx])
    t0, q0 = _col(t[:1]), _col(q[:1])
    tau_path = []

    def loss_fn():
        tau = torch.exp(log_tau)
        qc = net(tc)
        dq = torch.autograd.grad(qc, tc, torch.ones_like(qc), create_graph=True)[0]
        l_pde = torch.mean(((tau * dq + qc - uc) / ANGLE_SCALE) ** 2)
        l_ic = torch.mean(((net(t0) - q0) / ANGLE_SCALE) ** 2)
        l_data = torch.mean(((net(td) - qd) / ANGLE_SCALE) ** 2)
        tau_path.append(float(tau.detach()))
        return l_pde + w_ic * l_ic + w_data * l_data, {"PDE": l_pde, "IC": l_ic, "data": l_data, "tau": tau.detach()}

    history = _train(net, list(net.parameters()) + [log_tau], loss_fn, adam_steps, lbfgs_iters, lr, verbose, "PINN", extra=[log_tau], warmup=warmup)
    history["tau_path"] = tau_path
    return {"tau": float(torch.exp(log_tau)), "predict": _predictor(net), "history": history, "net": net}


def sparse_indices(n, every):
    """Every `every`-th sample (always including the first)."""
    return np.arange(0, n, every)
