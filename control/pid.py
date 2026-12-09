"""PID controllers.

The lateral controller steers to drive the cross-track error (CTE) to zero.
The longitudinal controller tracks the target speed with acceleration.
"""
from __future__ import annotations

import numpy as np

from .vehicle import VehicleParams, wrap


class PID:
    """Textbook PID with two practical fixes:
    * anti-windup: the integral is clamped, so it can't grow huge while the actuator saturates;
    * derivative on measurement (not error), so a setpoint jump doesn't cause a 'kick'.
    """

    def __init__(self, kp, ki, kd, i_limit=np.inf):
        self.kp, self.ki, self.kd, self.i_limit = kp, ki, kd, i_limit
        self.integral = 0.0
        self.prev_meas = None

    def __call__(self, setpoint, measurement, dt):
        err = setpoint - measurement
        self.integral = float(np.clip(self.integral + err * dt, -self.i_limit, self.i_limit))
        d_meas = 0.0 if self.prev_meas is None else (measurement - self.prev_meas) / dt
        self.prev_meas = measurement
        return self.kp * err + self.ki * self.integral - self.kd * d_meas


class PIDController:
    """Path tracking with two independent PID loops."""

    def __init__(self, track, params: VehicleParams | None = None,
                 lat_gains=(0.8, 0.02, 0.2), heading_gain=2.0, lon_gains=(1.5, 0.1, 0.0),
                 feedforward=False):
        self.track = track
        self.p = params or VehicleParams()
        self.lat = PID(*lat_gains, i_limit=2.0)
        self.lon = PID(*lon_gains, i_limit=5.0)
        self.heading_gain = heading_gain
        self.feedforward = feedforward
        self.name = "PID + feedforward" if feedforward else "PID"
        self.idx = None

    def control(self, x, dt):
        tr = self.track
        self.idx = tr.nearest(x[0], x[1], self.idx)
        cte = tr.cross_track_error(x[0], x[1], self.idx)
        heading_err = wrap(tr.yaw[self.idx] - x[2])
        # PID pushes CTE to 0; a proportional heading term damps the weaving.
        delta = self.lat(0.0, cte, dt) + self.heading_gain * heading_err
        if self.feedforward:
            # Steering a bicycle needs on a curve of curvature kappa: tan(delta) = L * kappa.
            # Feedforward supplies it up front, so the PID only fixes the leftover error.
            delta += np.arctan(self.p.wheelbase * tr.kappa[self.idx])
        a = self.lon(tr.v[self.idx], x[3], dt)
        return a, delta
