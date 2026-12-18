"""GCR test media and the read chain's log for the simulated drives.

Tracks are vagrant-moses ``Track`` cells keyed ``(side, halftrack)``; the log is the
native drive's ``mech`` trace: a byte's media time in ``t0``, a sync's start and end in
``t0``/``t1`` and its run of ones in ``value``.
"""

import numpy as np
from vagrant_moses.drive import MECH_BYTE, MECH_SYNC, Disk, Track
from vagrant_moses.images import disks
from vagrant_moses.images.gcr import encode_bits

HT_STOP, HT_MAX, HT_TRACK1 = 0, 84, 2
PHASES = 4
SENSOR_EDGES = range(HT_TRACK1, HT_TRACK1 + PHASES)
SENSOR_STUCK_ON, SENSOR_STUCK_OFF = HT_MAX, HT_STOP - 1


def media(tracks=None, **kw):
    """A ``Disk`` of ``{halftrack or (side, halftrack): cells}``; ``kw`` for ``Disk``."""
    keyed = {
        (k if isinstance(k, tuple) else (0, k)): Track(np.asarray(v, np.uint8))
        for k, v in (tracks or {}).items()
    }
    return Disk(keyed, **kw)


def g64_media(image, side=0, **kw):
    """A ``Disk`` holding every G64 halftrack on ``side``, each track's bytes as cells."""
    cells = {(side, ht): c for (_, ht), c in disks.g64_tracks(image).items()}
    return media(cells, **kw)


def track_cells(drive, halftrack, side=0):
    """The cells the drive's disk holds at a halftrack, None where never given."""
    track = drive.disk().tracks.get((side, halftrack))
    return None if track is None else track.cells


def log_bytes(log):
    """``(bytes, times)`` of the byte-ready events in a ``mech`` trace."""
    events = log[log["kind"] == MECH_BYTE]
    return bytes(events["value"].astype(np.uint8)), events["t0"].copy()


def true_syncs(log, data):
    """``(positions, runs)`` of the logged syncs inside a capture of ``data``.

    The capture must be one contiguous run of the latched bytes.
    """
    stream, times = log_bytes(log)
    first = stream.find(bytes(data))
    if first < 0:
        raise ValueError("capture is not a contiguous run of latched bytes")
    syncs = log[log["kind"] == MECH_SYNC]
    pos = np.searchsorted(times, syncs["t1"]) - first
    runs = syncs["value"].astype(np.int64)
    keep = (pos > 0) & (pos < len(data))
    return pos[keep], runs[keep]


def sync_track(runs, cells, seed=0, gaps=(1, 40)):
    """A track of GCR data with syncs of the given run lengths, ``cells`` long.

    Each sync sits between zero bits; ``gaps`` bounds the data bytes after one.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for run in runs:
        data = rng.integers(0, 256, int(rng.integers(*gaps)), dtype=np.uint8)
        parts += [np.zeros(1, np.uint8), np.ones(run, np.uint8), np.zeros(1, np.uint8)]
        parts.append(encode_bits(data))
    bits = np.concatenate(parts)
    if len(bits) > cells:
        raise ValueError(f"{len(bits)} bits do not fit {cells} cells")
    fill = encode_bits(
        rng.integers(0, 256, (cells - len(bits)) // 10 + 1, dtype=np.uint8)
    )
    return np.concatenate((bits, fill))[:cells]
