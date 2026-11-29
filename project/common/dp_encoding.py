"""First-order Derived Peak events computed on an already smoothed waveform."""
import numpy as np


def encode_dp1(smoothed):
    delta = np.diff(smoothed.astype(np.float64), axis=1)
    positive = (delta[:, 1:] > 0) & (delta[:, :-1] <= 0)
    negative = (delta[:, 1:] < 0) & (delta[:, :-1] >= 0)
    events = np.zeros(smoothed.shape, dtype=np.int8)
    events[:, 2:] = positive.astype(np.int8) - negative.astype(np.int8)
    return events
