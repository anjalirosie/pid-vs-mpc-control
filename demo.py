"""Run PID, PID + feedforward and MPC on the same track; write media/ and print a results table.

Run:  python demo.py
"""
from __future__ import annotations

import io

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from control import MPCController, PIDController, Track, metrics, simulate

COLORS = {"PID": "tab:red", "PID + feedforward": "tab:purple", "MPC": "tab:blue"}


def fig_to_array(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=70)
    buf.seek(0)
    return imageio.imread(buf)


def car_outline(x, L=2.5, w=1.4):
    """Rectangle around the rear axle position, for drawing."""
    px, py, yaw = x[:3]
    corners = np.array([[-0.8, -w / 2], [L + 0.8, -w / 2], [L + 0.8, w / 2], [-0.8, w / 2], [-0.8, -w / 2]])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return corners @ R.T + [px, py]


def make_gif(track, logs, path="media/tracking.gif"):
    pid, mpc = logs["PID"], logs["MPC"]
    xp, xm = np.array(pid.x), np.array(mpc.x)
    n = min(len(xp), len(xm))
    frames = []
    for k in range(0, n, 3):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
        for ax, name, xs in [(axes[0], "PID", xp), (axes[1], "MPC", xm)]:
            ax.plot(track.x, track.y, "k--", lw=1, alpha=0.6)
            ax.plot(xs[: k + 1, 0], xs[: k + 1, 1], c=COLORS[name], lw=2)
            ax.fill(*car_outline(xs[k]).T, c=COLORS[name], alpha=0.8)
            if name == "MPC":
                pred = mpc.predicted[k]
                ax.plot(pred[:, 0], pred[:, 1], "o-", c="tab:green", ms=3, lw=1, label="MPC plan (next 1.2 s)")
                ax.legend(loc="lower right", fontsize=8)
            cte = abs(logs[name].cte[k])
            ax.set_title(f"{name}   |cross-track error| = {cte:.2f} m")
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            # Zoom on the car so the error is visible.
            ax.set_xlim(xs[k, 0] - 18, xs[k, 0] + 18); ax.set_ylim(xs[k, 1] - 12, xs[k, 1] + 12)
        fig.tight_layout()
        frames.append(fig_to_array(fig)); plt.close(fig)
    imageio.mimsave(path, frames, duration=0.1, loop=0)
    print("wrote", path)


def make_plot(track, logs, path="media/comparison.png"):
    fig = plt.figure(figsize=(12, 7))
    ax0 = fig.add_subplot(1, 2, 1)
    ax0.plot(track.x, track.y, "k--", lw=1, label="reference")
    for name, log in logs.items():
        x = np.array(log.x)
        ax0.plot(x[:, 0], x[:, 1], c=COLORS[name], lw=1.5, label=name)
    ax0.set_aspect("equal"); ax0.legend(fontsize=8); ax0.set_title("Paths (start is 1.5 m off the line)")
    ax1 = fig.add_subplot(3, 2, 2); ax2 = fig.add_subplot(3, 2, 4); ax3 = fig.add_subplot(3, 2, 6)
    for name, log in logs.items():
        a = log.arrays()
        ax1.plot(a["t"], a["cte"], c=COLORS[name], lw=1, label=name)
        ax2.plot(a["t"], np.rad2deg(a["u"][:, 1]), c=COLORS[name], lw=1)
        ax3.plot(a["t"], a["x"][:, 3], c=COLORS[name], lw=1)
    ax3.plot(logs["MPC"].t, logs["MPC"].v_ref, "k--", lw=1, label="target speed")
    ax1.set_ylabel("cross-track\nerror (m)"); ax1.legend(fontsize=7); ax1.axhline(0, c="k", lw=0.5)
    ax2.set_ylabel("steering (deg)"); ax3.set_ylabel("speed (m/s)"); ax3.set_xlabel("time (s)")
    ax3.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    track = Track()
    controllers = [PIDController(track), PIDController(track, feedforward=True), MPCController(track)]
    logs = {}
    print(f"{'controller':18s} {'RMS CTE':>8s} {'max CTE':>8s} {'speed err':>9s} {'steer rate':>10s}")
    for c in controllers:
        logs[c.name] = simulate(c, track)
        m = metrics(logs[c.name])
        print(f"{c.name:18s} {m['rms_cte_m']:7.3f}m {m['max_cte_m']:7.3f}m {m['rms_speed_err']:8.2f}  "
              f"{m['steer_rate_rms_deg_s']:7.1f}°/s")
    mpc = controllers[-1]
    print(f"MPC QP solve time: mean {1000 * np.mean(mpc.solve_times):.2f} ms, "
          f"max {1000 * np.max(mpc.solve_times):.2f} ms")
    make_plot(track, logs)
    make_gif(track, logs)
