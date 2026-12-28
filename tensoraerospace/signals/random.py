"""Random signal generation module.

This module contains functions for creating random signals of various types,
used for control system testing and agent training.
"""

import math

import numpy as np

from tensoraerospace.utils import _sample_position


def full_random_signal(
    t0: float, dt: float, tn: float, sd: tuple, sv: tuple
) -> np.ndarray:
    """Random signal with variable frequency and amplitude.

    Args:
        t0: Initial time.
        dt: Discretization step.
        tn: Final timestamp, included when it lies on the sampling grid.
        sd: Signal duration constraints (min, max).
        sv: Signal value constraints (min, max).

    Returns:
        np.ndarray: Array with random signal by frequency and amplitude.
    """
    sd_min, sd_max = sd
    sv_min, sv_max = sv
    if not np.isfinite(dt) or dt <= 0 or tn < t0:
        raise ValueError("Expected finite dt > 0 and tn >= t0")
    # Subtracting two large timestamps can lose several ulps of the
    # duration. Compare in timestamp units before dropping the endpoint.
    duration = tn - t0
    steps = _sample_position(duration, dt)
    nearest = round(steps)
    tolerance = 4 * max(math.ulp(t0), math.ulp(tn), math.ulp(duration))
    if abs(duration - nearest * dt) <= tolerance:
        steps = float(nearest)
    signal = np.empty(math.floor(steps) + 1)
    start = 0
    while start < signal.size:
        seconds = np.random.uniform(sd_min, sd_max)
        count = max(1, math.ceil(_sample_position(seconds, dt)))
        signal[start : start + count] = np.random.uniform(sv_min, sv_max)
        start += count
    return signal
