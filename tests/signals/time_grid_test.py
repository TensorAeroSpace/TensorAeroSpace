"""Consistent sample positions in signals and tuning experiments."""

import numpy as np
import pytest

from tensoraerospace.optimization import ControllerTuner, Step
from tensoraerospace.signals.random import full_random_signal
from tensoraerospace.signals.standard import doublet, pulse
from tensoraerospace.utils import generate_time_period


def make_tuner(duration, at):
    return ControllerTuner(
        env="LinearLongitudinalF16-v0",
        env_kwargs=dict(initial_state=[0.0, 0.0], state_space=["alpha", "q"], dt=0.02),
        reference={"alpha": Step(0.1, at=at, unit="deg")},
        duration=duration,
        controller="iadp",
    )


def test_aligned_tuner():
    tuner = make_tuner(40.0, 20.0)
    signal = tuner.reference["alpha"].values(tuner.time, 0.0, "rad")
    assert tuner.time[-1] == 40.0
    assert tuner.time[np.flatnonzero(signal)[0]] == 20.0


@pytest.mark.parametrize(("duration", "at"), [(40.0002, 20.0), (40.0, 20.0001)])
def test_fractional_step(duration, at):
    with pytest.raises(ValueError, match="integer number of steps|align with dt"):
        make_tuner(duration, at)


@pytest.mark.parametrize(
    ("generator", "expected"),
    [
        (pulse, [1.0, 1.0, 0.0, 0.0]),
        (doublet, [1.0, 1.0, -1.0, -1.0]),
    ],
)
def test_decimal_edges(generator, expected):
    for grid in (np.arange(1, 5) * 0.1, np.array([0.1, 0.2, 0.3, 0.4])):
        result = generator(grid, amplitude=1.0, time_start=0.1, width=0.2)
        np.testing.assert_array_equal(result, expected)


def test_sample_count():
    signal = full_random_signal(0.0, 0.1, 0.3, (0.2, 0.2), (1.0, 1.0))
    grid = generate_time_period(0.3, 0.1)
    assert len(signal) == len(grid) == 4


def test_off_grid_duration():
    with pytest.raises(ValueError, match="integer multiple"):
        generate_time_period(1.0, 0.3)


def test_pulse_keeps_distinct_nearby_samples():
    grid = np.array([0.3 - 1e-10, 0.3, 0.3 + 1e-10])
    np.testing.assert_array_equal(
        pulse(grid, amplitude=1.0, time_start=0.1, width=0.2), [1, 0, 0]
    )


@pytest.mark.parametrize("start", [0.0, 100.0])
def test_random_signal_changes_on_the_requested_sample(start, monkeypatch):
    values = iter([0.2, 1, 0.2, 2, 0.2, 3, 0.2, 4])
    monkeypatch.setattr(np.random, "uniform", lambda *_: next(values))
    signal = full_random_signal(start, 0.1, start + 0.6, (0.2, 0.2), (1, 4))
    np.testing.assert_array_equal(signal, [1, 1, 2, 2, 3, 3, 4])
