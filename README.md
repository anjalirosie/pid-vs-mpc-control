# pid-vs-mpc-control

Two ways to keep a self-driving car on the road. One just reacts when it drifts off the line. The other looks ahead and starts turning before the corner. I ran both on the same track to see which stays closer to the line.

**Technical side:** Comparing PID and MPC (model predictive control) for making a car-like robot follow a track. The car uses a kinematic bicycle model, and steering angle, steering rate and acceleration are all limited. It starts 1.5 m off the line.

![PID vs MPC](media/tracking.gif)

The green dots are the MPC's plan for the next 1.2 seconds. You can see it starts turning before the corner, while the PID only reacts once it's already off the line.

## Results (one lap, ignoring the first 5 s)

| controller | RMS cross-track error | max error |
|---|---|---|
| PID | 0.48 m | 1.50 m |
| PID + curvature feedforward | 0.22 m | 0.86 m |
| MPC | 0.12 m | 0.45 m |

![plots](media/comparison.png)

To keep it fair I tuned the PID gains with a grid search (64 combinations) instead of guessing. Adding feedforward (steering `atan(L * curvature)` up front) already halves the PID error, which shows that most of MPC's advantage comes from looking ahead.

The MPC solves a QP every 0.1 s. The solve itself takes about 0.9 ms, but each step takes about 35 ms in total because cvxpy rebuilds the problem every time.

## Files

- `control/vehicle.py`: bicycle model and its linearization
- `control/track.py`: spline track, curvature, speed profile
- `control/pid.py`: PID with anti-windup
- `control/mpc.py`: the MPC (cvxpy)
- `control/simulate.py`: simulation loop and metrics
- `demo.py`: runs all three and makes the plots

## Running it

```
pip install -r requirements.txt
python -m pytest     # ~15 s, it runs a full MPC lap
python demo.py
```

## Notes

- The MPC linearizes the model around its previous plan, shifted by one step.
- It also penalizes changes in steering. Raising that weight made steering smoother for a small increase in error.
- The kinematic model is only realistic at low speeds. A dynamic model with tire slip would be the next step, and so would trying Pure Pursuit and Stanley.
