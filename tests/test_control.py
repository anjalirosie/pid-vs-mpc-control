import numpy as np
import pytest

from control import PID, MPCController, PIDController, Track, Vehicle, metrics, simulate
from control.vehicle import f, linearize


@pytest.fixture(scope="module")
def track():
    return Track()


def test_bicycle_drives_straight_and_turns():
    x = f(np.array([0, 0, 0, 2.0]), np.array([0, 0]), 2.5, 0.5)
    assert x[:2] == pytest.approx([1.0, 0.0])
    x = f(np.array([0, 0, 0, 2.0]), np.array([0, 0.3]), 2.5, 0.1)
    assert x[2] > 0  # positive steering turns left


def test_linearization_matches_model_for_small_changes():
    x_bar, u_bar = np.array([1.0, 2.0, 0.4, 5.0]), np.array([0.5, 0.1])
    A, B, c = linearize(x_bar, u_bar, 2.5, 0.1)
    dx, du = np.array([0.01, -0.02, 0.01, 0.05]), np.array([0.05, 0.01])
    exact = f(x_bar + dx, u_bar + du, 2.5, 0.1)
    approx = A @ (x_bar + dx) + B @ (u_bar + du) + c
    assert np.allclose(exact, approx, atol=1e-3)


def test_actuator_limits_are_enforced():
    car = Vehicle([0, 0, 0, 5.0])
    car.step(a=100, delta_cmd=10, dt=0.1)
    assert car.delta == pytest.approx(car.p.max_steer_rate * 0.1)   # rate-limited
    assert car.x[3] == pytest.approx(5.0 + car.p.max_accel * 0.1)    # accel-limited


def test_pid_anti_windup():
    pid = PID(1.0, 1.0, 0.0, i_limit=2.0)
    for _ in range(1000):
        pid(10.0, 0.0, 0.1)
    assert pid.integral == pytest.approx(2.0)


def test_track_cross_track_error_sign(track):
    i = 0
    left = (track.x[i] - np.sin(track.yaw[i]), track.y[i] + np.cos(track.yaw[i]))
    assert track.cross_track_error(*left, i) == pytest.approx(1.0, abs=1e-6)


def test_all_controllers_complete_a_lap(track):
    for c in [PIDController(track), PIDController(track, feedforward=True)]:
        m = metrics(simulate(c, track))
        assert m["lap_time_s"] < 40 and m["max_cte_m"] < 2.0


@pytest.mark.slow
def test_mpc_beats_pid_on_tracking(track):
    pid = metrics(simulate(PIDController(track), track))
    mpc_ctrl = MPCController(track)
    mpc = metrics(simulate(mpc_ctrl, track))
    assert mpc["rms_cte_m"] < 0.5 * pid["rms_cte_m"]
    assert mpc["max_cte_m"] < pid["max_cte_m"]
    assert np.mean(mpc_ctrl.solve_times) < 0.05     # QP itself solves in milliseconds


def test_feedforward_helps_pid(track):
    plain = metrics(simulate(PIDController(track), track))
    ff = metrics(simulate(PIDController(track, feedforward=True), track))
    assert ff["rms_cte_m"] < plain["rms_cte_m"]
