"""PINN experiments on the servo model (run: python pinn_experiments.py).

    1. Synthetic check   data generated with a known tau -> does the PINN recover it?
    2. Real sessions     identify tau from three logged sessions of the real SO-101,
                         compare with a classical least-squares fit
    3. Sparse data       data-only NN vs PINN when only every 8th measurement is given
                         (the same comparison as a data-driven NN vs a PINN in general)
    4. Cross-validation  simulate the servo ODE on each session with the tau identified
                         from the other sessions, and with the tau assumed before (0.08 s)

Writes results/pinn_servo.json, results/pinn_servo_summary.txt and figures/pinn_*.png.
"""

import json
import os
import sys
import time

import numpy as np

import pinn_servo as ps

HERE = os.path.dirname(os.path.abspath(__file__))
SESSIONS = ["track_20261103_014406", "track_20261103_014608", "track_20261103_014804"]
TAU_ASSUMED = 0.08
WINDOW = 20.0
SPARSE_EVERY = 8
QUICK = "--quick" in sys.argv
KW = dict(adam_steps=600, lbfgs_iters=60) if QUICK else {}


def session(name):
    return ps.load_session(os.path.join(HERE, "data", "real_sessions", name + ".csv"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_start = time.time()
    out = {"window_s": WINDOW, "tau_assumed": TAU_ASSUMED}
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    data = {}
    for name in SESSIONS:
        t, u, q = session(name)
        t0, t1 = ps.active_window(t, u, WINDOW)
        data[name] = dict(full=(t, u, q), win=ps.window(t, u, q, t0, t1), t0=t0, t1=t1)

    # 1. synthetic ------------------------------------------------------------------
    say("1. Synthetic check: command of session 014608, response simulated with a known tau + 0.1 deg noise")
    say("   true tau [s]   PINN tau [s]   error [%]   reconstruction rms [deg]")
    tw, uw, _ = data[SESSIONS[1]]["win"]
    rng = np.random.default_rng(0)
    out["synthetic"] = []
    for tau_true in (0.10, 0.20, 0.30):
        qs = ps.simulate_servo(tw, uw, tau_true) + rng.normal(0.0, 0.1, len(tw))
        r = ps.fit_pinn(tw, uw, qs, **KW)
        row = dict(tau_true=tau_true, tau_pinn=r["tau"], rms=ps.rms(r["predict"](tw), ps.simulate_servo(tw, uw, tau_true)))
        out["synthetic"].append(row)
        say(f"   {tau_true:10.2f}   {r['tau']:12.4f}   {100 * (r['tau'] / tau_true - 1):+9.1f}   {row['rms']:10.3f}")

    # 2. real sessions --------------------------------------------------------------
    say()
    say(f"2. Real sessions (pan joint, most active {WINDOW:.0f} s window)")
    say("   session   window [s]    samples   LS tau [s] (rms deg)   PINN tau [s]   PINN fit rms [deg]")
    out["real"] = {}
    fits = {}
    for name in SESSIONS:
        tw, uw, qw = data[name]["win"]
        tau_ls, e_ls = ps.fit_tau_least_squares(tw, uw, qw)
        r = ps.fit_pinn(tw, uw, qw, **KW)
        fits[name] = r
        out["real"][name] = dict(t0=data[name]["t0"], t1=data[name]["t1"], samples=len(tw), tau_ls=tau_ls, rms_ls=e_ls,
                                 tau_pinn=r["tau"], rms_pinn=ps.rms(r["predict"](tw), qw), seconds=r["history"]["seconds"])
        say(f"   {name[-6:]}   {data[name]['t0']:4.0f}-{data[name]['t1']:3.0f}   {len(tw):7d}   {tau_ls:6.3f} ({e_ls:.2f})"
            f"          {r['tau']:8.3f}       {out['real'][name]['rms_pinn']:8.2f}")
    taus = [out["real"][n]["tau_pinn"] for n in SESSIONS]
    out["tau_pinn_mean"] = float(np.mean(taus))
    say(f"   PINN tau: mean {np.mean(taus):.3f} s, range {min(taus):.3f}-{max(taus):.3f} s   (assumed before: {TAU_ASSUMED:.2f} s)")

    # 3. sparse data: NN vs PINN ------------------------------------------------------
    say()
    say(f"3. Sparse data: only every {SPARSE_EVERY}th measured angle is given (about one sample per "
        f"{SPARSE_EVERY * 0.06:.1f} s); rms error at the withheld samples")
    say("   session   given / withheld   linear interp. [deg]   NN rms [deg]   PINN rms [deg]   PINN tau [s]")
    out["sparse"] = {}
    sparse_fits = {}
    for name in SESSIONS:
        tw, uw, qw = data[name]["win"]
        idx = ps.sparse_indices(len(tw), SPARSE_EVERY)
        held = np.setdiff1d(np.arange(len(tw)), idx)
        rn = ps.fit_nn(tw, qw, idx, **KW)
        rp = ps.fit_pinn(tw, uw, qw, idx, **KW)
        sparse_fits[name] = (idx, held, rn, rp)
        out["sparse"][name] = dict(given=len(idx), withheld=len(held), rms_nn=ps.rms(rn["predict"](tw[held]), qw[held]),
                                   rms_pinn=ps.rms(rp["predict"](tw[held]), qw[held]), tau_pinn=rp["tau"],
                                   rms_linear=ps.rms(np.interp(tw[held], tw[idx], qw[idx]), qw[held]))
        o = out["sparse"][name]
        say(f"   {name[-6:]}   {len(idx):5d} / {len(held):4d}     {o['rms_linear']:14.2f}   {o['rms_nn']:14.2f}   {o['rms_pinn']:12.2f}   {rp['tau']:10.3f}")

    # 4. cross-validation -----------------------------------------------------------
    say()
    say("4. Cross-validation on whole sessions: servo ODE simulated from the logged commands; rms error against")
    say("   the measured angle [deg].  'other sessions' = mean PINN tau of the two sessions not being tested")
    say(f"   session   duration [s]   no model (q = u)   tau = {TAU_ASSUMED:.2f} s (assumed)   tau from other sessions")
    out["cross"] = {}
    for name in SESSIONS:
        t, u, q = data[name]["full"]
        tau_other = float(np.mean([out["real"][n]["tau_pinn"] for n in SESSIONS if n != name]))
        e0, e1, e2 = ps.rms(u, q), ps.rms(ps.simulate_servo(t, u, TAU_ASSUMED, q[0]), q), ps.rms(ps.simulate_servo(t, u, tau_other, q[0]), q)
        out["cross"][name] = dict(duration=float(t[-1]), rms_no_model=e0, rms_assumed=e1, tau_other=tau_other, rms_identified=e2)
        say(f"   {name[-6:]}   {t[-1]:10.0f}   {e0:14.2f}   {e1:18.2f}   {e2:14.2f}  (tau {tau_other:.3f} s)")

    out["total_seconds"] = time.time() - t_start
    say()
    say(f"total wall time {out['total_seconds']:.0f} s (12 trainings on a CPU: 9 PINN, 3 data-only NN)")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    tag ="_quick" if QUICK else ""
    json.dump(out, open(os.path.join(HERE, "results", f"pinn_servo{tag}.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", f"pinn_servo{tag}_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # figures ------------------------------------------------------------------------
    name = SESSIONS[1]
    tw, uw, qw = data[name]["win"]
    r = fits[name]
    tt = np.linspace(tw[0], tw[-1], 2000)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})
    ax[0].plot(tw, uw, color="0.55", lw=1.2, label="Command $u$ (logged)")
    ax[0].plot(tw, qw, ".", color="k", ms=4, label="Measured angle $q$ (real servo)")
    ax[0].plot(tt, r["predict"](tt), color="tab:red", lw=1.8, label=fr"PINN $q_\theta(t)$, identified $\tau$ = {r['tau']:.3f} s")
    ax[0].plot(tw, ps.simulate_servo(tw, uw, TAU_ASSUMED, qw[0]), "--", color="tab:blue", lw=1.2,
               label=fr"ODE with the assumed $\tau$ = {TAU_ASSUMED:.2f} s")
    ax[0].set(xlabel="Time [s]", ylabel="Pan angle [deg]", title=f"Real SO-101 session {name[-6:]}: servo response and PINN")
    ax[0].legend(fontsize=9)
    ax[0].grid(alpha=0.3)
    for n, c in zip(SESSIONS, ["tab:green", "tab:red", "tab:purple"]):
        path = fits[n]["history"]["tau_path"]
        ax[1].plot(path, color=c, label=f"session {n[-6:]}: {fits[n]['tau']:.3f} s")
    ax[1].axhline(TAU_ASSUMED, color="tab:blue", ls="--", lw=1, label=f"assumed before: {TAU_ASSUMED:.2f} s")
    ax[1].axvline(fits[name]["history"]["adam_steps"], color="0.6", ls=":", lw=1)
    ax[1].set(xlabel="Loss evaluation (Adam, then L-BFGS)", ylabel=r"Identified $\tau$ [s]", title=r"Convergence of $\tau$ (start 0.05 s)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", f"pinn_servo_identification{tag}.png"), dpi=170)
    plt.close(fig)

    idx, held, rn, rp = sparse_fits[name]
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(tw, qw, "-", color="0.6", lw=1, label="Measured angle (all samples)")
    ax[0].plot(tw[idx], qw[idx], "o", color="k", ms=5, label=f"Given to the networks (every {SPARSE_EVERY}th sample)")
    ax[0].plot(tt, rn["predict"](tt), color="tab:blue", lw=1.5, label="NN (data only)")
    ax[0].set_ylim(qw.min() - 8, qw.max() + 8)
    ax[0].plot(tt, rp["predict"](tt), color="tab:red", lw=1.5, label="PINN (data + servo ODE + logged command)")
    ax[0].set(ylabel="Pan angle [deg]", title=f"Sparse data, session {name[-6:]}: NN vs PINN")
    ax[0].legend(fontsize=9)
    ax[1].plot(tw[held], rn["predict"](tw[held]) - qw[held], ".", color="tab:blue", ms=4,
               label=f"NN error, rms {out['sparse'][name]['rms_nn']:.2f} deg")
    ax[1].plot(tw[held], rp["predict"](tw[held]) - qw[held], ".", color="tab:red", ms=4,
               label=f"PINN error, rms {out['sparse'][name]['rms_pinn']:.2f} deg")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="Time [s]", ylabel="Error at withheld samples [deg]")
    ax[1].legend(fontsize=9)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", f"pinn_servo_sparse{tag}.png"), dpi=170)
    plt.close(fig)
    say()
    say("figures: figures/pinn_servo_identification.png, figures/pinn_servo_sparse.png")


if __name__ == "__main__":
    main()
