"""Plots and animations of a tracking run.

    plot_run(result, path)       3 panels: pointing error over time, face
                                 position in the camera image, joint angles
    animate_run(result, path)    3D arm + face path + camera axis, with the
                                 camera view in a second panel (GIF or MP4)
"""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from kinematics import Robot

JOINT_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")


def _arm_points(robot, q):
    joint_frames, tool, cam = robot.frames(q)
    pts = [np.zeros(3)] + [T[:3, 3] for T in joint_frames] + [tool[:3, 3], cam[:3, 3]]
    return np.array(pts), cam


def plot_run(result, path=None, title=None):
    robot = Robot()
    t = result.times
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.plot(t, result.error_deg, color="#1f77b4", lw=1.4, label="pointing error")
    ax.axhline(3.0, color="#d62728", ls="--", lw=1, label="3° target")
    ax.axhline(math.degrees(0.5 * robot.vfov), color="gray", ls=":", lw=1, label="half vertical FOV")
    out = ~result.in_view
    top = max(ax.get_ylim()[1], 10.0)
    if out.any():
        ax.fill_between(t, 0, top, where=out, color="#d62728", alpha=0.12, label="face out of view")
    if result.acquiring is not None and result.acquiring.any():
        ax.fill_between(t, 0, top, where=result.acquiring, color="#ff7f0e", alpha=0.15,
                        label="scanning" if result.config.perception == "camera" else "global IK")
    if result.lost is not None and result.config.perception == "camera" and result.lost.any():
        ax.fill_between(t, 0, 0.04 * top, where=result.lost, color="#9467bd", alpha=0.6, label="no estimate")
    ax.set_xlabel("time [s]"); ax.set_ylabel("error [deg]"); ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper right"); ax.set_title("camera pointing error", fontsize=10)

    ax = axes[1]
    hw, hv = math.degrees(0.5 * robot.hfov), math.degrees(0.5 * robot.vfov)
    ax.add_patch(Rectangle((-hw, -hv), 2 * hw, 2 * hv, fill=False, color="black", lw=1.2))
    sc = ax.scatter(result.yaw_deg, -result.pitch_deg, c=t, cmap="viridis", s=6)
    if result.face_est is not None and result.config.perception == "camera":
        ok = ~np.isnan(result.face_est[:, 0])
        est_yaw = np.full(len(t), np.nan); est_pitch = np.full(len(t), np.nan)
        for k in np.flatnonzero(ok):
            yy, pp = robot.view_angles(result.q_act[k], result.face_est[k])
            est_yaw[k], est_pitch[k] = math.degrees(yy), math.degrees(pp)
        ax.plot(est_yaw, -est_pitch, ".", color="#ff7f0e", ms=2, alpha=0.5, label="controller's estimate")
        ax.legend(fontsize=7, loc="upper right")
    ax.plot(0, 0, "r+", ms=10)
    ax.set_xlim(-hw * 1.6, hw * 1.6); ax.set_ylim(-hv * 1.6, hv * 1.6); ax.set_aspect("equal")
    ax.set_xlabel("yaw in image [deg]"); ax.set_ylabel("pitch in image [deg]")
    ax.set_title("face position seen by the camera (box = field of view)", fontsize=10)
    fig.colorbar(sc, ax=ax, label="time [s]", fraction=0.046)

    ax = axes[2]
    for i, name in enumerate(robot.joint_names):
        ax.plot(t, np.degrees(result.q_act[:, i]), color=JOINT_COLORS[i], lw=1.2, label=name)
        ax.plot(t, np.degrees(result.q_cmd[:, i]), color=JOINT_COLORS[i], lw=0.6, ls="--")
    ax.set_xlabel("time [s]"); ax.set_ylabel("joint angle [deg] (solid actual, dashed command)")
    ax.legend(fontsize=7, ncol=2); ax.set_title("joint angles", fontsize=10)

    m = result.metrics()
    cam = (f", camera {result.config.camera_fps:.0f} fps / latency {1000 * result.config.latency:.0f} ms"
           if result.config.perception == "camera" else "")
    fig.suptitle(title or f"{result.trajectory_kind}, {result.config.strategy}, {result.config.perception}{cam}, "
                 f"dt {result.config.dt*1000:.0f} ms, servo lag {result.config.servo_tau*1000:.0f} ms: "
                 f"settled rms {m['settled_error_deg']:.2f}°, max {m['max_error_deg']:.1f}°, "
                 f"out of view {100*m['settled_out_of_view']:.1f} % -> {'SUCCESS' if result.success() else 'FAIL'}", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140)
        plt.close(fig)
        return path
    return fig


def animate_run(result, path, fps=20, speed=1.0, trail=60):
    from matplotlib.animation import FuncAnimation, PillowWriter

    robot = Robot()
    t = result.times
    frame_dt = speed / fps
    idx = np.clip(np.searchsorted(t, np.arange(0.0, t[-1] + frame_dt, frame_dt)), 0, len(t) - 1)

    fig = plt.figure(figsize=(12, 5.2))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    axc = fig.add_subplot(1, 2, 2)
    face = result.face
    lim = max(1.6, np.abs(face).max() + 0.2)
    ax3.set_xlim(-0.6, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(0, 1.2)
    ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
    ax3.plot(face[:, 0], face[:, 1], face[:, 2], color="#999", lw=0.8, label="face path")
    (arm_line,) = ax3.plot([], [], [], "o-", color="#1f77b4", lw=3, ms=4, label="SO-101")
    (axis_line,) = ax3.plot([], [], [], "-", color="#d62728", lw=1.2, label="optical axis")
    (face_pt,) = ax3.plot([], [], [], "o", color="#2ca02c", ms=9, label="face")
    ax3.legend(fontsize=8, loc="upper left")

    hw, hv = math.degrees(0.5 * robot.hfov), math.degrees(0.5 * robot.vfov)
    axc.add_patch(Rectangle((-hw, -hv), 2 * hw, 2 * hv, fill=False, color="black", lw=1.2))
    axc.plot(0, 0, "r+", ms=10)
    (trail_line,) = axc.plot([], [], "-", color="#2ca02c", lw=1, alpha=0.6)
    (face_img,) = axc.plot([], [], "o", color="#2ca02c", ms=10)
    axc.set_xlim(-hw * 1.6, hw * 1.6); axc.set_ylim(-hv * 1.6, hv * 1.6); axc.set_aspect("equal")
    axc.set_xlabel("yaw [deg]"); axc.set_ylabel("pitch [deg]"); axc.set_title("camera view", fontsize=10)
    text = axc.text(0.02, 0.97, "", transform=axc.transAxes, va="top", fontsize=9)

    def update(f):
        k = idx[f]
        pts, cam = _arm_points(robot, result.q_act[k])
        arm_line.set_data(pts[:, 0], pts[:, 1]); arm_line.set_3d_properties(pts[:, 2])
        p, Rc = cam[:3, 3], cam[:3, :3]
        d = np.linalg.norm(face[k] - p)
        end = p + d * Rc[:, 2]
        axis_line.set_data([p[0], end[0]], [p[1], end[1]]); axis_line.set_3d_properties([p[2], end[2]])
        face_pt.set_data([face[k, 0]], [face[k, 1]]); face_pt.set_3d_properties([face[k, 2]])
        lo = max(0, k - trail)
        trail_line.set_data(result.yaw_deg[lo:k + 1], -result.pitch_deg[lo:k + 1])
        face_img.set_data([result.yaw_deg[k]], [-result.pitch_deg[k]])
        face_img.set_color("#2ca02c" if result.in_view[k] else "#d62728")
        text.set_text(f"t = {t[k]:5.2f} s   error {result.error_deg[k]:5.1f}°   "
                      f"{'in view' if result.in_view[k] else 'OUT OF VIEW'}")
        return arm_line, axis_line, face_pt, trail_line, face_img, text

    fig.suptitle(f"{result.trajectory_kind}, {result.config.strategy}", fontsize=11)
    anim = FuncAnimation(fig, update, frames=len(idx), interval=1000 / fps, blit=False)
    if path.lower().endswith(".mp4"):
        anim.save(path, fps=fps)
    else:
        anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
