"""Linear time-varying Model Predictive Control (LTV-MPC) for path tracking.

Every control step:
  1. Build a reference for the next T steps by sliding along the path at the target speed.
  2. Linearise the bicycle model around a guess of the future trajectory
     (last solution shifted by one step).
  3. Solve a convex quadratic program (QP): minimise tracking error + control effort
     + control *changes*, subject to the linearised dynamics and actuator limits.
  4. Apply only the FIRST control, throw the rest away, and repeat (receding horizon).

The QP is built once with cvxpy Parameters and re-solved with new numbers each
step, which is much faster than rebuilding it.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np

from .vehicle import VehicleParams, f, linearize, wrap


class MPCController:
    name = "MPC"

    def __init__(self, track, params: VehicleParams | None = None, horizon=12, dt=0.1,
                 Q=(1.0, 1.0, 0.5, 0.5), Qf=(2.0, 2.0, 1.0, 0.5), R=(0.01, 0.01), Rd=(0.01, 5.0)):
        self.track = track
        self.p = params or VehicleParams()
        self.T, self.dt = horizon, dt
        self.idx = None
        self.u_prev_seq = np.zeros((horizon, 2))
        self.solve_times = []
        self._build(np.diag(Q), np.diag(Qf), np.diag(R), np.diag(Rd))

    def _build(self, Q, Qf, R, Rd):
        T, p = self.T, self.p
        self.x = cp.Variable((4, T + 1))
        self.u = cp.Variable((2, T))
        self.x0 = cp.Parameter(4)
        self.ref = cp.Parameter((4, T + 1))
        self.u_last = cp.Parameter(2)            # control applied in the previous step
        self.A = [cp.Parameter((4, 4)) for _ in range(T)]
        self.B = [cp.Parameter((4, 2)) for _ in range(T)]
        self.c = [cp.Parameter(4) for _ in range(T)]

        cost, cons = 0, [self.x[:, 0] == self.x0]
        for k in range(T):
            cost += cp.quad_form(self.x[:, k] - self.ref[:, k], Q)
            cost += cp.quad_form(self.u[:, k], R)
            prev = self.u_last if k == 0 else self.u[:, k - 1]
            cost += cp.quad_form(self.u[:, k] - prev, Rd)   # smoothness
            cons += [
                self.x[:, k + 1] == self.A[k] @ self.x[:, k] + self.B[k] @ self.u[:, k] + self.c[k],
                self.u[0, k] <= p.max_accel, self.u[0, k] >= -p.max_decel,
                cp.abs(self.u[1, k]) <= p.max_steer,
                cp.abs(self.u[1, k] - prev[1]) <= p.max_steer_rate * self.dt,
                self.x[3, k + 1] >= 0, self.x[3, k + 1] <= p.max_speed,
            ]
        cost += cp.quad_form(self.x[:, T] - self.ref[:, T], Qf)
        self.prob = cp.Problem(cp.Minimize(cost), cons)

    def _reference(self, x):
        """Sample the path ahead of the car, spaced by the distance driven each step."""
        tr = self.track
        self.idx = tr.nearest(x[0], x[1], self.idx)
        ref = np.zeros((4, self.T + 1))
        s = float(self.idx)
        for k in range(self.T + 1):
            i = int(round(s)) % tr.n
            ref[:, k] = tr.x[i], tr.y[i], tr.yaw[i], tr.v[i]
            s += max(x[3], 1.0) * self.dt / tr.ds
        # Path yaw is unwrapped (continuous). Keep it continuous along the horizon, then
        # express the car's yaw in the same "turn count" so the error is small.
        ref[2] = np.unwrap(ref[2])
        return ref

    def control(self, x, u_last):
        ref = self._reference(x)
        x0 = x.copy()
        x0[2] = ref[2, 0] + wrap(x[2] - ref[2, 0])

        # Guess the future trajectory to linearise around: roll the model forward
        # with last step's optimal inputs (shifted by one).
        u_guess = np.vstack([self.u_prev_seq[1:], self.u_prev_seq[-1:]])
        xs = [x0]
        for k in range(self.T):
            nxt = f(xs[-1], u_guess[k], self.p.wheelbase, self.dt)
            nxt[2] = xs[-1][2] + wrap(nxt[2] - xs[-1][2])
            xs.append(nxt)
        for k in range(self.T):
            A, B, c = linearize(xs[k], u_guess[k], self.p.wheelbase, self.dt)
            self.A[k].value, self.B[k].value, self.c[k].value = A, B, c

        self.x0.value, self.ref.value, self.u_last.value = x0, ref, np.asarray(u_last, float)
        self.prob.solve(solver=cp.CLARABEL, ignore_dpp=True)
        self.solve_times.append(self.prob.solver_stats.solve_time or 0.0)
        if self.u.value is None:                 # solver failed: keep last command
            return tuple(u_last)
        self.u_prev_seq = self.u.value.T.copy()
        self.predicted = self.x.value.copy()     # for plotting
        return float(self.u.value[0, 0]), float(self.u.value[1, 0])
