"""xum1541 burst loops as vagrant-moses host programs: line masks, adapter clocks and
periodic write schedules (vagrant-moses docs/drives.md, "Host programs").

A program counts whole adapter clocks from its origin; a crystal error of ppm runs the
same clocks at ``clock_hz(ppm)``.
"""

import dataclasses
import functools

from vagrant_moses import hostprog as hp

from .opencbm import IEC_CLOCK, IEC_DATA, IEC_SRQ
from .sim import IEC_LOW

CLOCK_HZ = hp.CLOCK_HZ
CLK, DATA, SRQ = IEC_LOW[IEC_CLOCK], IEC_LOW[IEC_DATA], IEC_LOW[IEC_SRQ]


def clocks(us):
    """Nominal adapter clocks in us."""
    return round(us * CLOCK_HZ / 1e6)


def clock_hz(ppm):
    """The adapter's clock rate with a crystal error of ppm (offsets stretch by it)."""
    return round(CLOCK_HZ / (1 + ppm * 1e-6))


class Clock:
    """Adapter clocks from an origin as wire times, rounded as ``run_host`` rounds."""

    def __init__(self, origin_us, hz=CLOCK_HZ):
        self.origin, self.hz = round(origin_us * 1000), hz

    def tick(self, c):
        """Clock c's tick (ns), rounded to the nearest, half up."""
        return max(0, self.origin + (c * 2_000_000_000 + self.hz) // (2 * self.hz))

    def us(self, c):
        """Clock c's time in us."""
        return self.tick(c) / 1000


def fault_mask(fault, k, bits, strict=False):
    """Byte bits a (pair, line) fault flips at pair k; bits[k] is (DATA bit, CLK bit or
    None). A line carrying no bit there flips nothing, or with strict is refused."""
    if not fault or fault[0] != k:
        return 0
    data, clk = bits[k]
    carried = IEC_DATA | (0 if clk is None else IEC_CLOCK)
    if strict and fault[1] & ~carried:
        raise ValueError(f"fault {fault} flips a line carrying no byte bit")
    return (1 << data if fault[1] & IEC_DATA else 0) | (
        1 << clk if fault[1] & carried & IEC_CLOCK else 0
    )


def flips(faults, ordinal, bits, strict=False):
    """Byte bits the fault on byte ordinal flips (``SimX.faults``)."""
    fault = faults.get(ordinal)
    return sum(fault_mask(fault, k, bits, strict) for k in range(len(bits)))


def put(line, bit, held_when=1):
    """A PUT row holding line while accumulator bit ``bit`` is ``held_when``."""
    return (hp.PUT, line, bit | (0 if held_when else 1 << 8))


@dataclasses.dataclass(frozen=True)
class Schedule:
    """A write repeating every period clocks as frames of host program rows.

    events: (clocks from its byte's start, row) of every byte; first: byte 0's own in
    place of those before the window's end; last: after the final byte, from where a
    next byte would start. Each frame's accumulator carries the bits its PUTs read.
    """

    period: int
    events: tuple
    last: tuple
    first: tuple = None

    @property
    def start(self):
        """The window's start, clocks from a byte's start."""
        return min(at for at, _ in self.events + self.last)

    def _split(self):
        end = self.start + self.period
        inside = [e for e in self.events if e[0] < end]
        return inside, [e for e in self.events if e[0] >= end]

    @staticmethod
    def _rows(events):
        out = []
        for at, row in sorted(events, key=lambda e: e[0]):
            out += [(hp.AT, at), row]
        return out

    @property
    def carried(self):
        """Accumulator bits a frame takes from the byte before it."""
        return sum(
            1 << (row[2] & 0xFF) for _, row in self._split()[1] if row[0] == hp.PUT
        )

    @functools.cached_property
    def head(self):
        """Byte 0's frame from the detection, none before it; mark to frame 1."""
        w, own = self.start, self.first or self._split()[0]
        if any(at >= w + self.period for at, _ in own):
            raise ValueError("byte 0 changes past its frame")
        own = sorted(own, key=lambda e: e[0])
        rows = self._rows([(max(0, at), row) for at, row in own])
        return hp.prepare(rows + [(hp.MARK, self.period + w, 0)])

    @functools.cached_property
    def body(self):
        """Frames 1 to n - 1."""
        inside, over = self._split()
        w, p = self.start, self.period
        rows = self._rows(
            [(at - w, r) for at, r in inside] + [(at - p - w, r) for at, r in over]
        )
        return hp.prepare(rows + [(hp.MARK, p, 0)])

    @functools.cached_property
    def tail(self):
        """The frame after the last byte."""
        w, p = self.start, self.period
        over = [(at - p - w, r) for at, r in self._split()[1]]
        return hp.prepare(self._rows(over + [(at - w, r) for at, r in self.last]))

    def frames(self, burst):
        """Accumulators of the head, the body frames and the tail for burst."""
        c = self.carried
        body = bytes(b & ~c | a & c for a, b in zip(burst, burst[1:]))
        return burst[:1], body, bytes([burst[-1] & c])
