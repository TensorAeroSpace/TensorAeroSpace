"""Boeing reduced dynamics and episode boundaries."""

import numpy as np
import pytest

from tensoraerospace.aerospacemodel.b737.nonlinear.model import NonlinearB737
from tensoraerospace.aerospacemodel.b747.nonlinear.damage.events import (
    DamageProfile,
    SurfaceJamEvent,
)
from tensoraerospace.aerospacemodel.b747.nonlinear.model import NonlinearB747


def flight():
    x = np.zeros(12)
    x[0], x[2], x[11] = 500.0, 20.0, -10000.0
    return x


@pytest.mark.parametrize("beta", [10.0, 20.0, -20.0])
def test_b747_beta_round_trip(beta):
    model = NonlinearB747(flight())
    initial = np.zeros(7)
    initial[0] = beta
    predicted = model.lateral_transition(
        initial, [0.0, 0.0], [0.0, 0.0, 0.0, 0.5], dt=1.0e-10
    )
    assert predicted[0] == pytest.approx(beta, abs=1.0e-6)


@pytest.mark.parametrize("cls", [NonlinearB737, NonlinearB747])
def test_reject_nan_control_without_advancing(cls):
    model = cls(flight())
    with pytest.raises(ValueError):
        model.run_step([np.nan, 0.0, 0.0, 0.5])
    np.testing.assert_array_equal(model.current_state, flight())
    assert model.current_time == 0.0
    assert not model.u_history


@pytest.mark.parametrize("cls", [NonlinearB737, NonlinearB747])
@pytest.mark.parametrize("dt", [-0.01, 0.0, np.inf, np.nan])
def test_reject_invalid_time_step(cls, dt):
    with pytest.raises(ValueError):
        cls(flight(), dt=dt)


def test_b747_lateral_matches_full_model():
    base = flight()
    model = NonlinearB747(base)
    beta = np.deg2rad(20.0)
    target = np.zeros(7)
    target[0] = 20.0
    command = [0.0, 0.0, 0.0, 0.5]
    actual = model.lateral_transition(target, [0.0, 0.0], command)
    physical = base.copy()
    physical[[0, 2]] *= np.cos(beta)
    physical[1] = np.linalg.norm(base[:3]) * np.sin(beta)
    reference = NonlinearB747(physical)
    reference.run_step(command)
    expected = reference.lateral_state(reference.current_state)
    np.testing.assert_allclose(actual[:5], expected[:5], atol=1e-10)


def test_b747_restart_replays_damage():
    x = np.zeros(12)
    x[0], x[11] = 500.0, -10000.0
    command = [0.1, 0.0, 0.0, 0.5]
    profile = DamageProfile(events=[SurfaceJamEvent(0.01, "elevator", jam_value=0.0)])
    aircraft = NonlinearB747(x, dt=0.01, damage_profile=profile)
    first = aircraft.run_step(command)
    second = aircraft.run_step(command)
    assert aircraft.applied_action[0] == 0.0
    aircraft.restart()
    replayed = aircraft.run_step(command)
    assert aircraft.applied_action[0] == pytest.approx(0.1)
    np.testing.assert_array_equal(replayed, first)
    assert not aircraft.damage_events_log
    np.testing.assert_array_equal(aircraft.run_step(command), second)
    assert len(aircraft.damage_events_log) == 1
