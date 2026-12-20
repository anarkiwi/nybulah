"""Half-open intervals in one-dimensional masks."""

import numpy as np


def runs(mask):
    """Start and exclusive end indices of each contiguous run of True."""
    edges = np.flatnonzero(np.diff(np.asarray(mask, bool), prepend=False, append=False))
    return edges[::2], edges[1::2]
