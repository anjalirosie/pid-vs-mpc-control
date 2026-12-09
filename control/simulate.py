"""Closed-loop simulation and metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mpc import MPCController
from .vehicle import Vehicle, VehicleParams


@dataclass
class Log:
    t: list = field(default_factory=list)
    x: list = field(default_factory=list)
    u: list = field(default_factory=list)
    cte: list = field(default_factory=list)
    v_ref: list = field(default_factory=list)
    predicted: list = field(default_factory=list)

    def arrays(self):
        return {k: np.array(v) for k, v in self.__dict__.items() if k != "predicted"}


def simulate(controller, track, laps=1.0, dt=0.1, params=None, start_offset=(0.0, 1.5), t_max=120):
    params = params or VehicleParams()
    # Start slightly off the path (lateral offset) to show how each controller recovers.
    lat = start_offset[1]
    x0 = [track.x[0] - np.sin(track.yaw[0]) * lat, track.y[0] + np.cos(track.yaw[0]) * lat,
          track.yaw[0] + start_offset[0], 0.0]
    car = Vehicle(x0, params)
    log = Log()
    travelled, last_xy, u_last = 0.0, car.x[:2].copy(), np.zeros(2)
    t = 0.0
    while travelled < laps * track.length and t < t_max:
        if isinstance(controller, MPCController):
            a, delta = controller.control(car.x.copy(), u_last)
            log.predicted.append(controller.predicted[:2].T.copy())
        else:
            a, delta = controller.control(car.x.copy(), dt)
        car.step(a, delta, dt)
        u_last = np.array([a, car.delta])
        i = controller.idx
        log.t.append(t); log.x.append(car.x.copy()); log.u.append(u_last.copy())
        log.cte.append(track.cross_track_error(car.x[0], car.x[1], track.nearest(car.x[0], car.x[1], i)))
        log.v_ref.append(track.v[i])
        travelled += np.hypot(*(car.x[:2] - last_xy)); last_xy = car.x[:2].copy()
        t += dt
    return log


def metrics(log, settle_time=5.0):
    a = log.arrays()
    after = a["t"] >= settle_time            # ignore the initial recovery from the offset
    cte = np.abs(a["cte"][after])
    steer = a["u"][:, 1]
    return {
        "lap_time_s": float(a["t"][-1]),
        "rms_cte_m": float(np.sqrt(np.mean(cte ** 2))),
        "max_cte_m": float(cte.max()),
        "rms_speed_err": float(np.sqrt(np.mean((a["x"][after, 3] - a["v_ref"][after]) ** 2))),
        "steer_rate_rms_deg_s": float(np.rad2deg(np.sqrt(np.mean((np.diff(steer) / 0.1) ** 2)))),
    }
