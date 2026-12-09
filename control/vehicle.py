"""Kinematic bicycle model, the standard model for car-like robots at low speed.

State  x = [px, py, yaw, v]       (m, m, rad, m/s), position of the REAR axle
Input  u = [a, delta]             (acceleration m/s^2, steering angle rad)

    px'  = v cos(yaw)
    py'  = v sin(yaw)
    yaw' = v / L * tan(delta)
    v'   = a
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VehicleParams:
    wheelbase: float = 2.5             # L, metres
    max_steer: float = np.deg2rad(30)  # steering angle limit
    max_steer_rate: float = np.deg2rad(60)  # rad/s, a real steering motor can't jump
    max_accel: float = 2.0
    max_decel: float = 3.0
    max_speed: float = 12.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Vehicle:
    def __init__(self, state, params: VehicleParams | None = None):
        self.x = np.asarray(state, dtype=float)
        self.p = params or VehicleParams()
        self.delta = 0.0  # actual steering angle (rate-limited)

    def step(self, a, delta_cmd, dt):
        """Apply limits (like real actuators would), then integrate one Euler step."""
        p = self.p
        a = float(np.clip(a, -p.max_decel, p.max_accel))
        delta_cmd = float(np.clip(delta_cmd, -p.max_steer, p.max_steer))
        max_change = p.max_steer_rate * dt
        self.delta += float(np.clip(delta_cmd - self.delta, -max_change, max_change))
        self.x = f(self.x, np.array([a, self.delta]), p.wheelbase, dt)
        self.x[3] = np.clip(self.x[3], 0.0, p.max_speed)
        return self.x


def f(x, u, L, dt):
    px, py, yaw, v = x
    a, delta = u
    return np.array([px + v * np.cos(yaw) * dt,
                     py + v * np.sin(yaw) * dt,
                     wrap(yaw + v / L * np.tan(delta) * dt),
                     v + a * dt])


def linearize(x_bar, u_bar, L, dt):
    """Discrete-time linearisation  x_{k+1} ≈ A x_k + B u_k + c  around (x_bar, u_bar).

    A = I + dt * df/dx,  B = dt * df/du,  c = f(x_bar, u_bar) - A x_bar - B u_bar
    """
    _, _, yaw, v = x_bar
    _, delta = u_bar
    A = np.eye(4)
    A[0, 2] = -v * np.sin(yaw) * dt
    A[0, 3] = np.cos(yaw) * dt
    A[1, 2] = v * np.cos(yaw) * dt
    A[1, 3] = np.sin(yaw) * dt
    A[2, 3] = np.tan(delta) / L * dt
    B = np.zeros((4, 2))
    B[2, 1] = v / (L * np.cos(delta) ** 2) * dt
    B[3, 0] = dt
    x_next = f(x_bar, u_bar, L, dt)
    x_next[2] = x_bar[2] + v / L * np.tan(delta) * dt  # no wrap inside the linear model
    c = x_next - A @ x_bar - B @ u_bar
    return A, B, c
