# Path Tracking Control: PID vs Model Predictive Control

A car-like robot (kinematic bicycle model) has to follow a closed track as closely as
possible while slowing down for corners, starting 1.5 m off the line. I compare three
controllers on the same simulation with the same actuator limits:

1. **PID** on cross-track error, plus a heading term;
2. **PID + curvature feedforward**;
3. **Linear time-varying MPC**: a quadratic program (QP) solved every 0.1 s over a 1.2 s
   horizon, with steering, steering-rate, acceleration and speed constraints.

![PID vs MPC](media/tracking.gif)

*The green dots are MPC's plan for the next 1.2 s. It starts turning before the corner,
while PID only reacts once the error appears.*

![Comparison plots](media/comparison.png)

## Results (one lap, 148 m, after the first 5 s of recovery)

| Controller | RMS cross-track error | Max cross-track error | RMS steering rate |
|---|---|---|---|
| PID (tuned by grid search) | 0.48 m | 1.50 m | 22.6 °/s |
| PID + feedforward | 0.22 m | 0.86 m | 21.8 °/s |
| **MPC** | **0.12 m** | **0.45 m** | **20.2 °/s** |

MPC cuts tracking error by **4x** compared with PID, and its steering is smoother.
The QP solves in about **0.9 ms** (Clarabel). The whole control step takes about 35 ms
in Python because cvxpy rebuilds the problem each step. A real-time version would use a
code-generated solver such as acados or OSQP codegen.

## What's inside

| File | What it does |
|---|---|
| `control/vehicle.py` | Kinematic bicycle model, actuator limits, analytic linearisation (A, B, c) |
| `control/track.py` | Periodic cubic-spline track, curvature, curvature-based speed profile, cross-track error |
| `control/pid.py` | PID with anti-windup and derivative-on-measurement, lateral and longitudinal loops, optional feedforward |
| `control/mpc.py` | LTV-MPC formulated in cvxpy with constraints and a receding horizon |
| `control/simulate.py` | Closed-loop simulation and metrics |
| `demo.py` | Runs all three controllers, prints the table, writes `media/` |
| `tests/` | 8 tests: model, linearisation accuracy, limits, anti-windup, MPC vs PID |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest           # about 15 s (includes a full MPC lap)
python demo.py             # about 20 s
```

## Design choices

- **Kinematic bicycle model.** It's the standard model for car-like robots below about
  5 to 10 m/s, where tyres don't slip much. It's nonlinear (because of the sin, cos and tan
  terms) but simple enough to linearise by hand. `test_linearization_matches_model...`
  checks the Jacobians numerically.
- **The simulator enforces limits, not the controller.** Steering angle, steering *rate*
  and acceleration are clipped in `Vehicle.step` like real actuators would be. PID doesn't
  know about them. MPC includes them as constraints, which is one of MPC's main advantages.
- **Speed profile from curvature.** `v ≤ sqrt(a_lat_max / |κ|)` keeps lateral acceleration
  bounded, and the profile is smoothed so braking starts *before* the corner.
- **Fair comparison.** I grid-searched the PID gains (64 combinations) and used the best
  ones, rather than comparing MPC against a bad PID.
- **Feedforward as a middle step.** Geometry says a bicycle on a curve of curvature κ needs
  `δ = atan(L·κ)`. Adding that halves PID's error and shows *why* MPC wins: it's about
  knowing what's coming, not magic.
- **LTV linearisation around the previous plan.** Each step, I roll the model forward with
  last step's optimal inputs (shifted by one) and linearise around that trajectory. That's
  more accurate than linearising around the reference when the car is off the path.
- **Penalising input *changes*** (`Rd`) as well as inputs gives smooth steering. Raising the
  steering `Rd` from 1 to 20 cut the steering rate by 32% and raised the error by only 10%.
- **Yaw continuity.** The reference yaw is unwrapped, and the car's yaw is shifted by
  multiples of 2π to match. Otherwise a 359° vs 1° comparison would look like a huge error.
- **cvxpy over a hand-written QP.** It keeps the formulation readable and close to the
  maths, which matters more here than speed.

## Limitations and next steps

- Kinematic model only. At higher speeds you'd need a dynamic bicycle model with tyre slip.
- No obstacles. MPC could add them as (linearised) constraints.
- The control step is too slow for embedded real-time use in Python. Next would be a C++
  port with OSQP or acados code generation.
- Compare with geometric controllers (Pure Pursuit, Stanley) and LQR.

## License

MIT
