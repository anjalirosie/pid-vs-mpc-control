"""Reference path: a smooth closed spline through waypoints, with a speed profile."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

DEFAULT_WAYPOINTS = np.array([
    [0, 0], [20, 0], [35, 5], [40, 20], [30, 30], [20, 22],
    [10, 30], [-5, 30], [-12, 15], [-8, 4]], dtype=float)


class Track:
    def __init__(self, waypoints=DEFAULT_WAYPOINTS, ds=0.2, v_max=10.0, a_lat_max=3.0):
        pts = np.vstack([waypoints, waypoints[:1]])            # close the loop
        seg = np.hypot(*np.diff(pts, axis=0).T)
        t = np.concatenate([[0], np.cumsum(seg)])
        sx = CubicSpline(t, pts[:, 0], bc_type="periodic")
        sy = CubicSpline(t, pts[:, 1], bc_type="periodic")
        tt = np.arange(0, t[-1], ds / 2)
        x, y = sx(tt), sy(tt)
        dx, dy = sx(tt, 1), sy(tt, 1)
        ddx, ddy = sx(tt, 2), sy(tt, 2)
        # Re-sample uniformly by arc length so index i <-> distance i*ds.
        s_raw = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        self.s = np.arange(0, s_raw[-1], ds)
        self.length = s_raw[-1]
        self.ds = ds
        interp = lambda arr: np.interp(self.s, s_raw, arr)
        self.x, self.y = interp(x), interp(y)
        self.yaw = np.unwrap(np.arctan2(interp(dy), interp(dx)))
        self.kappa = interp((dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** 1.5)
        # Speed profile: slow down where the curve is tight, so the lateral
        # acceleration v^2 * kappa stays below a_lat_max.
        v = np.minimum(v_max, np.sqrt(a_lat_max / np.maximum(np.abs(self.kappa), 1e-6)))
        self.v = _smooth_min(v, window=int(15 / ds))
        self.n = len(self.s)

    def nearest(self, px, py, hint=None, search=200):
        """Index of the closest path point. Searching near the last index is faster
        and stops the car 'jumping' to another part of a self-crossing path."""
        if hint is None:
            idx = np.arange(self.n)
        else:
            idx = (hint + np.arange(-20, search)) % self.n
        d = (self.x[idx] - px) ** 2 + (self.y[idx] - py) ** 2
        return int(idx[np.argmin(d)])

    def cross_track_error(self, px, py, i):
        """Signed lateral distance from the path (positive = left of the path)."""
        dx, dy = px - self.x[i], py - self.y[i]
        return -np.sin(self.yaw[i]) * dx + np.cos(self.yaw[i]) * dy


def _smooth_min(v, window):
    """Look ahead and behind: brake *before* a corner, not in it (circular, since the track loops)."""
    n = len(v)
    out = v.copy()
    for k in range(-window, window + 1):
        out = np.minimum(out, np.roll(v, k) + abs(k) * 0.02)
    return out
