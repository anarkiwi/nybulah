"""Nibbler read records as :class:`vagrant_moses.images.image.Capture` lists, and
:func:`load`, which reads a directory of them before any image vagrant-moses reads."""

import importlib
import pathlib

from vagrant_moses.images import image as images
from vagrant_moses.images.capture import segments
from vagrant_moses.images.g64 import SIDE1
from vagrant_moses.images.gcr import runs_of_ones

CAPTURE_PATTERN = "read-*.npz"


def from_nibbler(cap):
    """``(key, Capture)`` of a :class:`nybulah.nibbler.Capture`: a stream with two
    index edges keeps them, anything else keeps its record as ``framed``, so
    revolutions are found per segment."""
    key = cap.halftrack | (SIDE1 if cap.side else 0)
    index = getattr(cap, "index_bits", lambda: None)()
    if index is not None and len(index) > 1:
        return key, images.Capture(segments(cap).bits, cap.density, index=index)
    return key, images.Capture(segments(cap).bits, cap.density, framed=cap)


def most_synced(captures):
    """The captures whose revolution holds the most syncs: a capture can miss a
    sync, and then holds its latched ones as data."""
    counts = [
        len(runs_of_ones(images.revolution(c)[0], circular=True)[0]) for c in captures
    ]
    return [c for c, n in zip(captures, counts) if n == max(counts)]


def load_captures(folder, pattern=CAPTURE_PATTERN):
    """``{halftrack | side: [Capture]}`` from saved nibbler capture records."""
    nibbler = importlib.import_module(f"{__package__.rpartition('.')[0]}.nibbler")
    captures = {}
    for path in sorted(pathlib.Path(folder).glob(pattern)):
        key, cap = from_nibbler(nibbler.Capture.load(path))
        captures.setdefault(key, []).append(cap)
    return {key: most_synced(caps) for key, caps in captures.items()}


def load(path, **options):
    """Load any supported image; a directory of nibbler read records loads as
    their captures (:func:`vagrant_moses.images.image.load` otherwise)."""
    path = pathlib.Path(path)
    captures = load_captures(path) if path.is_dir() else None
    if captures:
        return images.DiskImage("capture", captures, source=path)
    return images.load(path, **options)
