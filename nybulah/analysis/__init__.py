"""Capture analysis on top of :mod:`vagrant_moses.images`: faults, disk maps, flux
views and synthetic captures."""

from .faults import FaultKind, capture_faults, gcr_faults

__all__ = [
    "FaultKind",
    "capture_faults",
    "gcr_faults",
]
