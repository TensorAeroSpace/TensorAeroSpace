"""Numeric benchmarks must respect step direction, sampling time and observation horizon."""

import re

import numpy as np
import pytest

from tensoraerospace.benchmark import ControlBenchmark
from tensoraerospace.benchmark.function import (
    find_step_function,
    get_lower_upper_bound,
    integral_absolute_error,
    integral_squared_error,
    integral_time_absolute_error,
    oscillation_count,
    overshoot,
    rise_time,
    settling_time,
)


def test_integral_metrics_are_in_seconds():
    reference = np.ones(10)
    response = np.zeros(10)
    metrics = ControlBenchmark().benchmarking_one_step(reference, response, 0.0, 0.1)
    assert metrics["iae"] == pytest.approx(1.0)
    assert metrics["ise"] == pytest.approx(1.0)
    assert metrics["itae"] == pytest.approx(0.45)
    assert metrics["performance_index"] == pytest.approx(0.58)


def test_never_settled_returns_none_instead_of_index_past_horizon():
    response = np.ones(20)
    response[-1] = 5
    assert settling_time(np.ones(20), response) is None
    metrics = ControlBenchmark().benchmarking_one_step(np.ones(20), response, 0, 0.1)
    assert metrics["settling_time"] is None


@pytest.mark.parametrize("metric", [overshoot, rise_time, settling_time])
def test_metrics_are_invariant_under_sign_reversal(metric):
    response = np.r_[0.0, 0.2, 0.6, 1.2, np.ones(36)]
    reference = np.ones_like(response)
    assert metric(-reference, -response) == pytest.approx(metric(reference, response))


@pytest.mark.parametrize("dtype", [int, float])
def test_negative_setpoint_tolerance_band_is_ordered_and_fractional(dtype):
    lower, upper = get_lower_upper_bound(np.array([0, -2, -2], dtype=dtype))
    np.testing.assert_allclose(lower, [-2.1] * 3)
    np.testing.assert_allclose(upper, [-1.9] * 3)


def test_downward_step_is_detected_at_crossing():
    reference = np.array([0, 0, -1, -1])
    response = np.array([0.0, 0.0, -0.2, -0.8])
    actual_reference, actual_response = find_step_function(reference, response, -0.5)
    np.testing.assert_array_equal(actual_reference, [-1, -1])
    np.testing.assert_array_equal(actual_response, [-0.2, -0.8])


def test_immediate_settling_is_not_reported_as_slow():
    report = ControlBenchmark().generate_report(np.ones(20), np.ones(20), 0.0, 0.1)
    assert re.search(r"Быстродействие:\s+Быстро\b", report)


def test_signed_steps_have_matching_peak_times_and_damping():
    response = np.r_[0, 0.5, 1.4, 0.8, 1.1, np.ones(15)]
    reference = np.ones_like(response)
    bench = ControlBenchmark()
    up = bench.benchmarking_one_step(reference, response, 0, 0.1)
    down = bench.benchmarking_one_step(-reference, -response, 0, 0.1)
    assert down["peak_time"] == pytest.approx(0.2)
    assert down["damping_degree"] == pytest.approx(up["damping_degree"])


@pytest.mark.parametrize("tail", [[0.7, 0.9], [0.79, 0.81]])
def test_static_error_and_steady_output_use_the_same_final_tenth(tail):
    response = np.r_[np.zeros(18), tail]
    metrics = ControlBenchmark().benchmarking_one_step(np.ones(20), response, 0, 0.1)
    assert metrics["static_error"] == pytest.approx(0.2)
    assert metrics["steady_state_value"] == pytest.approx(0.8)


def test_integer_measurements_do_not_wrap_around_in_integral_metrics():
    reference = np.full(10, 10, dtype=np.uint8)
    response = np.full(10, 30, dtype=np.uint8)
    metrics = ControlBenchmark().benchmarking_one_step(reference, response, 0, 0.1)
    assert metrics["iae"] == pytest.approx(20)
    assert metrics["ise"] == pytest.approx(400)
    assert integral_absolute_error(reference, response, 0.1) == pytest.approx(20)
    assert integral_squared_error(reference, response, 0.1) == pytest.approx(400)
    assert integral_time_absolute_error(reference, response, 0.1) == pytest.approx(9)


@pytest.mark.parametrize("dt", [0.0, -0.01, np.inf, np.nan])
def test_invalid_sampling_period_cannot_produce_step_metrics(dt):
    with pytest.raises(ValueError, match="dt"):
        ControlBenchmark().benchmarking_one_step(np.ones(3), np.zeros(3), 0, dt)


def test_falling_step_plot_marks_the_output_minimum(monkeypatch):
    from plotly.graph_objects import Figure

    shown = []
    monkeypatch.setattr(Figure, "show", lambda fig: shown.append(fig))
    reference = np.r_[0, 0, -np.ones(8)]
    response = np.r_[0, 0, 0, -0.4, -1.2, -np.ones(5)]
    metrics = ControlBenchmark().plot(reference, response, 0, 0.1, np.arange(10) * 0.1)
    marker = next(t for t in shown[0].data if getattr(t, "mode", None) == "markers")
    assert marker.x[0] == pytest.approx(metrics["peak_time"])
    assert marker.y[0] == pytest.approx(-1.2)


@pytest.mark.parametrize("offset", [0.0, 1.0e4])
def test_reject_two_step_reference(offset):
    ref = offset + np.array([0.0, 0.05, 0.05, 0.1, 0.1, 0.1, 0.1])
    with pytest.raises(ValueError):
        ControlBenchmark().benchmarking_step_response(
            ref, ref.copy(), signal_val=offset, dt=0.1
        )


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_one_complete_cycle(offset):
    signal = offset + np.array([0.0, 0.2, 0.0, -0.2, 0.0])
    assert oscillation_count(signal, threshold=0.1) == 1


def test_noise_around_nonzero_setpoint_has_no_prominent_cycle():
    assert oscillation_count(np.array([5.0, 5.01, 4.99, 5.01, 5.0]), threshold=0.1) == 0
