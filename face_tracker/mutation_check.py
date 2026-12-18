"""Mutation check of the test suite: plant one realistic bug at a time in a
temporary copy of the code and confirm that the tests fail.
    python mutation_check.py      # writes results/mutation_check.txt
"""

import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

MUTANTS = [
    ("rpy order x-y-z instead of z-y-x", "kinematics.py", "    return rz @ ry @ rx", "    return rx @ ry @ rz"),
    ("Rodrigues sign of the sine term", "kinematics.py",
     "    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)",
     "    return np.eye(3) - math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)"),
    ("joint rotation applied before its origin", "kinematics.py",
     "            T = T @ self.origins[i] @ transform(axis_angle_to_matrix(self.axes[i], q[i]), [0, 0, 0])",
     "            T = T @ transform(axis_angle_to_matrix(self.axes[i], q[i]), [0, 0, 0]) @ self.origins[i]"),
    ("Jacobian linear part without the lever arm", "kinematics.py",
     "            J[:3, i] = np.cross(zs[i], p_cam - os_[i])", "            J[:3, i] = np.cross(zs[i], p_cam)"),
    ("task Jacobian missing the rotation term", "kinematics.py",
     "            df = -R.T @ (np.cross(zs[i], r) + J[:3, i])", "            df = -R.T @ J[:3, i]"),
    ("yaw and pitch swapped", "kinematics.py",
     "        return math.atan2(X, Z), math.atan2(Y, Z)", "        return math.atan2(Y, Z), math.atan2(X, Z)"),
    ("field of view check uses the full angle", "kinematics.py",
     "        return Z > 0 and abs(yaw) <= 0.5 * self.hfov and abs(pitch) <= 0.5 * self.vfov",
     "        return Z > 0 and abs(yaw) <= self.hfov and abs(pitch) <= self.vfov"),
    ("joint limits not enforced by the IK step", "ik.py",
     "    return robot.clamp(q + dq), e", "    return q + dq, e"),
    ("no damping near singularities", "ik.py",
     "        lam = max(lam, sigma_min * (1.0 - s[-1] / sigma_min))", "        lam = lam"),
    ("servo lag ignored", "tracker.py",
     "            alpha = 1.0 - np.exp(-cfg.dt / cfg.servo_tau)", "            alpha = 1.0"),
    ("speed limit doubled", "tracker.py",
     "        step = np.clip(q_to - q_from, -self.vmax * dt, self.vmax * dt)",
     "        step = np.clip(q_to - q_from, -2 * self.vmax * dt, 2 * self.vmax * dt)"),
    ("task step clipped joint by joint instead of scaled", "tracker.py",
     "        step = step_task * scale", "        step = np.clip(step_task, -lim, lim)"),
    ("prediction horizon ignores the servo lag", "tracker.py",
     "        return tau + self.dt * (1.0 / k + self.lead)",
     "        return self.dt * (1.0 / k + self.lead)"),
    ("prediction horizon without the lag of the control law (old formula, one period short)", "tracker.py",
     "        return tau + self.dt * (1.0 / k + self.lead)",
     "        return tau + self.dt * ((1.0 - k) / k + self.lead)"),
    ("pointing error recorded with the pose after the step", "simulate.py",
     "        q_cmd[k], q_act[k] = out[\"q_cmd\"], q_now",
     "        q_cmd[k], q_act[k] = out[\"q_cmd\"], out[\"q_act\"]"),
    ("velocity faded already over the normal detection age", "perception.py",
     "        fresh = min(self.fresh, age)",
     "        fresh = 0.0"),
    ("velocity estimate never updated", "tracker.py",
     "            st.face_vel = a * v + (1 - a) * st.face_vel", "            st.face_vel = st.face_vel"),
    ("line trajectory ignores the pause", "trajectories.py",
     "        s = min(max((t - pause) / t_move, 0.0), 1.0) if t_move > 0 else 1.0",
     "        s = min(max(t / t_move, 0.0), 1.0) if t_move > 0 else 1.0"),
    ("pointing error measured on the command instead of the servo", "simulate.py",
     "        err[k] = math.degrees(robot.pointing_error(q_act[k], face[k]))",
     "        err[k] = math.degrees(robot.pointing_error(q_cmd[k], face[k]))"),
    ("camera latency ignored (detections delivered at once)", "perception.py",
     "        due = [d for d in self.pending if d.t_capture + self.latency <= t + 1e-9]",
     "        due = list(self.pending)"),
    ("capture pose taken from the nearest joint reading, not interpolated", "perception.py",
     "        return q0 + (t - t0) / (t1 - t0) * (q1 - q0)",
     "        return q0 if t - t0 < t1 - t else q1"),
    ("estimator uses the current pose instead of the capture pose", "perception.py",
     "        q = self.pose_at(det.t_capture)", "        q = self.poses[-1][1]"),
    ("estimator does not extrapolate over the detection age", "perception.py",
     "            return p_last + self.velocity * (fresh + gap * fade) + 0.5 * acc * min(age, 0.5), v_now + acc, age",
     "            return p_last, v_now + acc, age"),
    ("lost face never triggers the scan", "tracker.py",
     "        self.scanning = cfg.scan and since >= cfg.scan_after", "        self.scanning = False"),
    ("no braking before a joint end", "tracker.py",
     "            step = np.clip(step, -room_down, room_up)", "            step = step"),
    ("global IK solved completely in one period while acquiring", "tracker.py",
     "        res = solve_pointing(self.model, a[\"q\"], face, q_ref=self.q_ref, max_iter=ACQUIRE_STEPS, restarts=False)",
     "        res = solve_pointing(self.model, a[\"q\"], face, q_ref=self.q_ref, max_iter=50, restarts=False)"),
    ("success judged on any evaluation window, however short", "simulate.py",
     "        return bool(m[\"eval_window\"] >= min_window and m[\"settled_out_of_view\"] <= SUCCESS_OUT_OF_VIEW",
     "        return bool(m[\"settled_out_of_view\"] <= SUCCESS_OUT_OF_VIEW"),
    ("success with an rms error of up to 5 deg", "simulate.py",
     "SUCCESS_ERROR_DEG = 3.0 ", "SUCCESS_ERROR_DEG = 5.0 "),
    ("success with the face out of view up to 10 % of the time", "simulate.py",
     "SUCCESS_OUT_OF_VIEW = 0.01 ", "SUCCESS_OUT_OF_VIEW = 0.1 "),
    ("benchmark seeds share trajectories (seed + k)", "benchmark.py",
     "    return np.random.default_rng([seed, k])", "    return np.random.default_rng(seed + k)"),
    ("moving-part verdict judged from the start of the run", "simulate.py",
     "        start = max(start, eval_from)", "        start = start"),
    ("acceleration limit ignored", "tracker.py",
     "        if accel and self.cfg.max_accel is not None:", "        if False:"),
    ("controller ignores its own servo model (tau_model)", "tracker.py",
     "        tau = self.servo_tau if self.tau_model is None else self.tau_model", "        tau = self.servo_tau"),
    ("servo reference solution without the ramp term", "pinn_servo.py",
     "        q[k] = u[k] - tau * slope + (q[k - 1] - u[k - 1] + tau * slope) * a",
     "        q[k] = u[k] + (q[k - 1] - u[k - 1]) * a"),
    ("PINN residual with the wrong sign of the lag term", "pinn_servo.py",
     "        l_pde = torch.mean(((tau * dq + qc - uc) / ANGLE_SCALE) ** 2)",
     "        l_pde = torch.mean(((-tau * dq + qc - uc) / ANGLE_SCALE) ** 2)"),
]

# the two tests that train a PINN take minutes; they only run for mutants of pinn_servo.py
SLOW = "not pinn_recovers_tau and not pinn_with_sparse_data"


def run_tests(folder, slow=True):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"] + ([] if slow else ["-k", SLOW]),
                         cwd=folder, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    lines = [l for l in out.stdout.splitlines() if " passed" in l or " failed" in l]
    return out.returncode, (lines[-1].strip() if lines else out.stdout[-200:])


def main():
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in os.listdir(HERE):
            if f.endswith(".py"):
                shutil.copy(os.path.join(HERE, f), tmp)
        shutil.copytree(os.path.join(HERE, "tests"), os.path.join(tmp, "tests"))
        shutil.copytree(os.path.join(HERE, "data"), os.path.join(tmp, "data"))
        shutil.copytree(os.path.join(HERE, "web"), os.path.join(tmp, "web"))
        shutil.copytree(os.path.join(HERE, "results"), os.path.join(tmp, "results"))   # stored rows re-run by a test
        code, line = run_tests(tmp)
        if code != 0:
            sys.exit("the unmodified code does not pass its tests: " + line)
        caught = 0
        for name, fname, old, new in MUTANTS:
            path = os.path.join(tmp, fname)
            original = open(path, encoding="utf-8").read()
            if original.count(old) != 1:
                sys.exit(f"mutant '{name}': expected text not found once in {fname}")
            open(path, "w", encoding="utf-8").write(original.replace(old, new))
            code, line = run_tests(tmp, slow=fname == "pinn_servo.py")
            open(path, "w", encoding="utf-8").write(original)
            status = "caught  " if code != 0 else "SURVIVED"
            caught += code != 0
            report.append(f"{status} {name:55s} {line}")
            print(report[-1], flush=True)
    summary = f"{caught} of {len(MUTANTS)} mutants caught by the test suite"
    print(summary)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "mutation_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report + [summary]) + "\n")


if __name__ == "__main__":
    main()
