"""Derived Peak events computed from differences of an already smoothed waveform."""
import numpy as np


def encode_dp1(smoothed):
    return _encode_difference(smoothed, order=1)


def encode_dp2(smoothed):
    """Encode crossings of the waveform's second difference, not of DP1 events."""
    return _encode_difference(smoothed, order=2)


def _encode_difference(smoothed, order):
    delta = np.diff(smoothed.astype(np.float64), n=order, axis=1)
    positive = (delta[:, 1:] > 0) & (delta[:, :-1] <= 0)
    negative = (delta[:, 1:] < 0) & (delta[:, :-1] >= 0)
    events = np.zeros(smoothed.shape, dtype=np.int8)
    # A crossing belongs to the sample that completes the newer difference.
    events[:, order + 1:] = positive.astype(np.int8) - negative.astype(np.int8)
    return events
