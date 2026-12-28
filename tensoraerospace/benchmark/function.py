"""Functions module for control system quality analysis.

This module contains a set of functions for calculating various quality metrics
of transient processes in automatic control systems, including:
- Overshoot
- Settling time
- Damping degree
- Static error
- Rise time
- Peak time
- Integral quality criteria (IAE, ISE, ITAE)
- Other metrics for control quality assessment
"""

from typing import Optional, Tuple

import numpy as np
from scipy.signal import find_peaks


def find_longest_repeating_series(numbers: list):
    """Find the longest series of repeating numbers in an array.

    Args:
        numbers: list
            Array of numbers in which to find the longest series of repeating numbers.

    Returns:
        tuple: Tuple of the form (start, end) representing the longest series of repeating numbers.
               If the array is empty, returns (0, 0).
    """
    if len(numbers) == 0:
        return (0, 0)

    if len(numbers) == 1:
        return (numbers[0], numbers[0])

    longest_series = (numbers[0], numbers[0])
    current_series = (
        numbers[0],
        numbers[0],
    )  # Current series starts and ends with the first number
    max_length = 1

    for i in range(1, len(numbers)):
        if numbers[i] == numbers[i - 1] + 1:
            current_series = (current_series[0], numbers[i])
        else:
            if current_series[1] - current_series[0] + 1 > max_length:
                max_length = current_series[1] - current_series[0] + 1
                longest_series = current_series
            current_series = (numbers[i], numbers[i])

    # Check the last current series after loop completion
    if current_series[1] - current_series[0] + 1 > max_length:
        longest_series = current_series

    return longest_series


def _falling_step(reference: np.ndarray, signal_val: float) -> bool:
    """Infer direction even if the recording starts after the command changed."""
    initial = reference[0] if reference[0] != reference[-1] else signal_val
    if initial == reference[-1]:
        return bool(reference[-1] < 0)
    return bool(reference[-1] < initial)


def find_step_function(
    control_signal: np.ndarray, system_signal: np.ndarray, signal_val: float = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find control system step function based on control and system signals.

    Args:
        control_signal: numpy.ndarray
            System control signal.
        system_signal: numpy.ndarray
            System signal that is affected by control.
        signal_val: float, optional (default: 0)
            Signal value from which the step function begins.

    Returns:
        Tuple[numpy.ndarray, numpy.ndarray]: Tuple of two arrays: updated control signal and system signal.
    """
    control_signal = np.asarray(control_signal, dtype=float)
    system_signal = np.asarray(system_signal, dtype=float)
    if control_signal.ndim != 1 or system_signal.ndim != 1:
        raise ValueError("Expected one-dimensional signals")
    if len(control_signal) != len(system_signal):
        raise ValueError(
            "Arrays control_signal and system_signal must have the same length."
        )

    if not len(control_signal):
        return control_signal, system_signal
    falling = _falling_step(control_signal, signal_val)
    crossed = control_signal < signal_val if falling else control_signal > signal_val
    indices = np.where(crossed)[0]
    if len(indices) == 0:
        # If there are no values greater than signal_val, return original arrays
        return control_signal, system_signal
    index_where_step_signal_start = indices[0]
    control_signal = control_signal[index_where_step_signal_start:]
    system_signal = system_signal[index_where_step_signal_start:]
    return control_signal, system_signal


def overshoot(control_signal: np.ndarray, system_signal: np.ndarray) -> float:
    """
    Calculate control system overshoot based on control and system signals.

    Args:
        control_signal: numpy.ndarray
            System control signal.
        system_signal: numpy.ndarray
            System signal that is affected by control.

    Returns:
        float: Overshoot value in percent.

    """
    # Steady-state value is the average value of last 10% of system response
    y_final = np.mean(system_signal[int(0.9 * len(system_signal)) :])

    # Maximum value of system response function
    M = np.max(np.sign(y_final) * system_signal)

    # Overshoot calculation
    if y_final == 0:
        return 0.0
    output = max(0.0, (M - abs(y_final)) / abs(y_final) * 100)

    return float(output)


def settling_time(
    control_signal: np.ndarray, system_signal: np.ndarray, threshold: float = 0.05
) -> Optional[int]:
    """
    Calculate control system settling time based on control and system signals.

    Args:
        control_signal: numpy.ndarray
            System control signal.
        system_signal: numpy.ndarray
            System signal that is affected by control.
        threshold: float, optional (default: 0.05)
            Threshold value of relative deviation for determining steady-state value range.

    Returns:
        Optional[int]: System settling time in system_signal array indices.
        If system did not reach steady-state value in given threshold range,
        returns None.
    """
    # Steady-state value is the average value of last 10% of system response
    y_final = np.mean(system_signal[int(0.9 * len(system_signal)) :])

    # Define range boundaries within steady-state value
    lower_bound = y_final - abs(y_final) * threshold
    upper_bound = y_final + abs(y_final) * threshold

    # Find indices where signal is OUTSIDE the ±threshold band
    out_of_range = np.where(
        (system_signal < lower_bound) | (system_signal > upper_bound)
    )[0]

    # If signal never left the band, it was already settled from the start
    if len(out_of_range) == 0:
        return 0

    # Settling time is the moment immediately after the signal last exited
    # the band (after which it stays inside forever).
    index = int(out_of_range[-1]) + 1
    return index if index < len(system_signal) else None


def damping_degree(system_signal: np.ndarray) -> float:
    """
    Calculate system damping degree based on system signal.

    Args:
        system_signal: numpy.ndarray
            System signal for which damping degree is calculated.

    Returns:
        float:
            Average damping degree values between all peaks of system signal.

    Raises:
        ValueError: If number of peaks is less than two, cannot calculate damping degree.
    """
    # Find peaks in system signal
    peaks, _ = find_peaks(system_signal)

    # If less than two peaks, cannot calculate damping degree
    if len(peaks) < 2:
        return 0.0  # Return 0 as default value

    # Calculate peak amplitudes
    amplitudes = system_signal[peaks]

    # Damping degree calculation
    denom = amplitudes[:-1]
    # Guard against division by (near-)zero peaks
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, np.nan)
    y_values = 1 - (amplitudes[1:] / safe_denom)
    if np.all(np.isnan(y_values)):
        return 0.0
    return float(np.nanmean(y_values))


def static_error(control_signal: np.ndarray, system_signal: np.ndarray) -> float:
    """
    Calculate control system static error based on control and system signals.

    Args:
        control_signal: numpy.ndarray
            System control signal.
        system_signal: numpy.ndarray
            System signal that is affected by control.

    Returns:
        float: Static error value.
    """
    # Steady-state value is the average value of last 5-10% of system response
    y_final = np.mean(system_signal[int(0.9 * len(system_signal)) :])

    # Target value is the average value of last 5-10% of given control signal
    r_final = np.mean(control_signal[int(0.9 * len(control_signal)) :])

    # Static error is the difference between target value and steady-state value
    return float(r_final - y_final)


def get_lower_upper_bound(
    control_signal: np.ndarray, epsilon: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return lower and upper bounds for control signal.

    Args:
        control_signal: numpy.ndarray
            System control signal.
        epsilon: float, optional (default: 0.05)
            Value for determining bounds.

    Returns:
        Tuple[numpy.ndarray, numpy.ndarray]: Tuple of two arrays: lower and upper bounds for control signal.
    """
    final_value = control_signal[-1]
    band = abs(final_value) * epsilon
    upper = np.full_like(control_signal, final_value + band, dtype=float)
    lower = np.full_like(control_signal, final_value - band, dtype=float)
    return lower, upper


def rise_time(
    control_signal: np.ndarray,
    system_signal: np.ndarray,
    low_threshold: float = 0.1,
    high_threshold: float = 0.9,
) -> Optional[float]:
    """Compute rise time between two relative thresholds.

    Rise time is defined as the time (in samples) required for the system
    response to go from ``low_threshold`` to ``high_threshold`` of the final
    (steady-state) value.

    Args:
        control_signal: Reference/command signal.
        system_signal: System response signal.
        low_threshold: Lower fraction of the final value. Defaults to ``0.1``.
        high_threshold: Upper fraction of the final value. Defaults to ``0.9``.

    Returns:
        Optional[float]: Rise time expressed in array indices (samples). Returns
        ``None`` if thresholds cannot be detected.
    """
    # Установившееся значение (по отклику системы)
    y_final = np.mean(system_signal[int(0.9 * len(system_signal)) :])

    # Пороговые значения
    low_val = y_final * low_threshold
    high_val = y_final * high_threshold

    # Находим индексы пересечения порогов
    direction = -1 if y_final < 0 else 1
    low_idx = np.where(direction * system_signal >= direction * low_val)[0]
    high_idx = np.where(direction * system_signal >= direction * high_val)[0]

    if len(low_idx) == 0 or len(high_idx) == 0:
        return None

    return float(high_idx[0] - low_idx[0])


def peak_time(system_signal: np.ndarray) -> Optional[int]:
    """Return the sample index of the first peak in the response.

    Args:
        system_signal: System response signal.

    Returns:
        Optional[int]: Index of the first detected peak. If no peaks are
        detected, returns the index of the maximum value.
    """
    peaks, _ = find_peaks(system_signal)

    if len(peaks) == 0:
        # Если нет пиков, возвращаем индекс максимального значения
        return int(np.argmax(system_signal))

    return int(peaks[0])


def maximum_deviation(control_signal: np.ndarray, system_signal: np.ndarray) -> float:
    """Compute maximum absolute deviation from the steady-state reference.

    Args:
        control_signal: Reference/command signal.
        system_signal: System response signal.

    Returns:
        float: Maximum absolute deviation from the steady-state value.
    """
    y_final = np.mean(control_signal[int(0.9 * len(control_signal)) :])
    return float(np.max(np.abs(system_signal - y_final)))


def integral_absolute_error(
    control_signal: np.ndarray, system_signal: np.ndarray, dt: float = 1.0
) -> float:
    """Compute the Integral Absolute Error (IAE).

    Args:
        control_signal: Reference/command signal.
        system_signal: System response signal.
        dt: Sampling interval in seconds. Defaults to 1.0 for compatibility.

    Returns:
        float: IAE value, computed as dt * sum(abs(r - y)) (rectangle rule).
    """
    error = np.subtract(control_signal, system_signal, dtype=float)
    return float(np.sum(np.abs(error)) * dt)


def integral_squared_error(
    control_signal: np.ndarray, system_signal: np.ndarray, dt: float = 1.0
) -> float:
    """Compute the Integral Squared Error (ISE).

    Args:
        control_signal: Reference/command signal.
        system_signal: System response signal.
        dt: Sampling interval in seconds. Defaults to 1.0 for compatibility.

    Returns:
        float: ISE value, computed as dt * sum((r - y)**2) (rectangle rule).
    """
    error = np.subtract(control_signal, system_signal, dtype=float)
    return float(np.sum(error**2) * dt)


def integral_time_absolute_error(
    control_signal: np.ndarray, system_signal: np.ndarray, dt: float = 1.0
) -> float:
    """Compute the Integral Time Absolute Error (ITAE).

    Args:
        control_signal: Reference/command signal.
        system_signal: System response signal.
        dt: Time step used to weight the error by time. Defaults to ``1.0``.

    Returns:
        float: ITAE value, computed as dt * sum(t * abs(r - y)) (rectangle rule).
    """
    error = np.abs(np.subtract(control_signal, system_signal, dtype=float))
    time_weights = np.arange(len(error)) * dt
    return float(np.sum(time_weights * error) * dt)


def oscillation_count(system_signal: np.ndarray, threshold: float = 0.01) -> int:
    """Estimate number of oscillations in the transient response.

    The function counts peaks and valleys above ``threshold`` and estimates the
    number of full oscillation cycles.

    Args:
        system_signal: System response signal.
        threshold: Minimum peak magnitude to be considered. Defaults to ``0.01``.

    Returns:
        int: Estimated oscillation count.
    """
    # Находим пики и впадины
    peaks, _ = find_peaks(system_signal, height=threshold)
    valleys, _ = find_peaks(-system_signal, height=threshold)

    # Общее количество экстремумов
    extrema = len(peaks) + len(valleys)

    # Количество полных колебаний (пара пик-впадина)
    return extrema // 2


def steady_state_value(control_signal: np.ndarray, percentage: float = 0.1) -> float:
    """Estimate steady-state value from the tail of a signal.

    Args:
        control_signal: Signal to summarize.
        percentage: Fraction of the tail used for averaging. Defaults to ``0.1``
            (last 10% of samples).

    Returns:
        float: Estimated steady-state value.
    """
    start_idx = int((1 - percentage) * len(control_signal))
    return float(np.mean(control_signal[start_idx:]))


def performance_index(
    control_signal: np.ndarray, system_signal: np.ndarray, dt: float = 1.0
) -> float:
    """Compute a composite transient-quality index (lower is better).

    The current implementation combines several criteria with fixed weights:
    ISE, ITAE, and overshoot.

    Args:
        control_signal: Reference/command signal.
        system_signal: System response signal.
        dt: Time step used by the time-weighted error term. Defaults to ``1.0``.

    Returns:
        float: Composite quality index (lower is better).
    """
    # Комбинируем различные критерии качества
    ise = integral_squared_error(control_signal, system_signal, dt)
    itae = integral_time_absolute_error(control_signal, system_signal, dt)
    overshoot_val = overshoot(control_signal, system_signal)

    # Нормализованный индекс (веса можно настраивать)
    return float(0.4 * ise + 0.4 * itae + 0.2 * abs(overshoot_val))
