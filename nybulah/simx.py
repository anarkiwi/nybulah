"""Timed co-simulation of X (drive/proto_x.inc) and burst X (proto_xb.inc) with xum1541.

Times in us on a native drive's timed wires: the X adapter's line changes go on them at
their times and it samples them with ``lines_at``; burst X runs as host programs
(adapterprog) in the firmware's integer clocks. `python -m nybulah.simx` prints the
timing tables.
"""

import argparse
import bisect
import dataclasses
import math
from collections import Counter
from functools import cached_property

import numpy as np
from vagrant_moses import hostprog as hp
from vagrant_moses.drive import WATCHED_MASK
from vagrant_moses.iec import LINES

from . import adapterprog as prog
from .opencbm import IEC_CLOCK, IEC_DATA, OpenCBMError
from .sim import IEC_LOW, PA_2MHZ, VIA1, Bus, HostGone, IdleDOSDrive, bits
from .sim import make as make_drive
from .simhost import SimCBM

SEND_SCHEDULE = (0, 13, 25, 35, 47, 57)
RECV_SCHEDULE = (0, 6, 12, 21, 34, 43)
SEND_PAIRS = ((1, 3), (5, 7), (0, 2), (4, 6))
RECV_PAIRS = ((0, 2), (1, 3), (4, 6), (5, 7))
GRACE = 32
AVR_HZ = 16_000_000
XB_BURST = 64
XB_BANK = 32
XB_SEND = (14, 26, 50, 62, 74)
XB_SEND_PERIOD = 67
XB_RECV = (6, 12, 20, 30, 38)
XB_RECV_PERIOD = 52
XB_SEND_PAIRS = ((1, 3), (5, 7), (0, 2), (4, 6))
XB_RECV_PAIRS = ((5, 7), (4, 6), (1, 3), (0, 2))
AVR_RISE, AVR_POLL, AVR_SYNC, AVR_FOUND = 16, 6, 1, 4
FOUND_AT = AVR_FOUND + 2  # clocks from SYNC detection to go released
# drive cycles from a line change to the instruction boundary run_until stops at
STOP_LAG = 8
HOST_KEEP_US = 100.0
DRIVE_KW = ("read_jitter", "disk", "halftrack", "expansion", "wd")
SRQ_LINE = LINES["srq"]


class XError(OpenCBMError):
    """The adapter gave up on an X transfer; partial holds the bytes moved."""

    def __init__(self, msg, partial=b""):
        super().__init__(msg)
        self.partial = bytes(partial)


class XTimeout(XError):
    """The drive never produced SYNC within the adapter's I/O timeout."""


def encode(byte, pairs):
    """Bus line masks (IEC_DATA, IEC_CLOCK) carrying byte in pair order."""
    return tuple(
        (IEC_DATA if byte >> d & 1 else 0) | (IEC_CLOCK if byte >> c & 1 else 0)
        for d, c in pairs
    )


def decode(samples, pairs):
    """Inverse of encode."""
    return sum(
        (bool(s & IEC_DATA) << d) | (bool(s & IEC_CLOCK) << c)
        for s, (d, c) in zip(samples, pairs)
    )


@dataclasses.dataclass(frozen=True)
class Timing:
    """Adapter offsets from the SYNC detection, centred in the drive's windows.

    cyc: drive cycle in us; rise: release budget; poll, sync: adapter edge loop and
    synchroniser; via: drive sampling error (cyc/2); turn: adapter time from the last
    sample to the next go; slice, timeout: go retraction slice and I/O timeout.
    """

    cyc: float = 1.0
    rise: float = 1.0
    poll: float = 6 / 16
    sync: float = 1 / 16
    via: float | None = None
    turn: float = 3.0
    slice: float = 20_000.0
    timeout: float = 200_000.0

    @property
    def v(self):
        """Drive port sampling uncertainty."""
        return 0.5 * self.cyc if self.via is None else self.via

    @cached_property
    def _send_window(self):
        """Drive -> host: ``(first, last)`` times P0..P3 can be sampled."""
        w = np.array(SEND_SCHEDULE) * self.cyc
        return w[1:5] + self.rise, w[2:6] - self.poll

    @cached_property
    def sample(self):
        """Drive -> host: sampling offsets for P0..P3."""
        first, last = self._send_window
        return tuple((first + last) / 2)

    @cached_property
    def send_margin(self):
        """Slack on each side of every drive -> host sample."""
        first, last = self._send_window
        return tuple((last - first) / 2)

    @cached_property
    def drive(self):
        """Host -> drive: output change offsets for P0..P3 and the final release."""
        r = np.array(RECV_SCHEDULE) * self.cyc
        c = (r[1:5] + r[2:6] - self.poll - self.rise) / 2 - self.sync
        c[0] = 4 / 16
        return tuple(c) + (r[5] + 4 * self.cyc,)

    @cached_property
    def recv_margin(self):
        """Slack on each side of every drive read."""
        r = np.array(RECV_SCHEDULE) * self.cyc
        m = (r[2:6] - r[1:5] - 2 * self.v - self.poll - self.rise) / 2
        m[0] = r[2] - r[1] - self.v - self.rise
        return tuple(m)

    def avr_cycles(self):
        """Offsets in adapter clocks."""
        f = AVR_HZ / 1e6
        return {
            "sample": [round(x * f) for x in self.sample],
            "drive": [round(x * f) for x in self.drive],
        }


def out_ready(k, current, busy):
    """Firmware rule for starting a k-byte write burst on the OUT endpoint: the CPU
    sees only the current bank (current bytes); busy is NBUSYBK, a count of filled
    banks (two read 0b10). A burst past one bank needs it full and the next filled."""
    return current == XB_BANK and busy == 2 if k > XB_BANK else current >= k


def out_banks(k):
    """(current bank bytes, NBUSYBK) once the host's packets for k bytes arrived."""
    return min(k, XB_BANK), min(-(-k // XB_BANK), 2)


@dataclasses.dataclass(frozen=True)
class BurstTiming:
    """Firmware v10 burst offsets in adapter clocks (x.c X_SAMPLE/X_CHANGE).

    f: clocks per drive cycle (16 at 1 MHz, 8 at 2 MHz); offsets count from the SYNC
    poll, byte i adds i periods, against XB_SEND/XB_RECV (drive cycles after SYNC).
    rise, poll, sync: adapter budgets in clocks; via: drive sampling error in us.
    """

    f: int = 16
    rise: int = AVR_RISE
    poll: int = AVR_POLL
    sync: int = AVR_SYNC
    via: float | None = None

    @property
    def cyc(self):
        """Drive cycle in us."""
        return self.f / 16

    @property
    def v(self):
        """Drive port sampling uncertainty (us)."""
        return 0.5 * self.cyc if self.via is None else self.via

    @property
    def send_period(self):
        """Clocks per drive -> host byte."""
        return XB_SEND_PERIOD * self.f

    @property
    def recv_period(self):
        """Clocks per host -> drive byte."""
        return XB_RECV_PERIOD * self.f

    @cached_property
    def sample(self):
        """Drive -> host: sample clocks of P0..P3, centred in [write + rise, next)."""
        w = XB_SEND
        return tuple(
            ((w[k] + w[k + 1]) * self.f + self.rise - self.poll) // 2 for k in range(4)
        )

    def _mid(self, a, b):
        return ((a + b) * self.f - self.poll - self.rise) // 2 - self.sync

    @cached_property
    def change(self):
        """Host -> drive: P0 at detection, P1..P3, the next byte's P0, release."""
        r, n = XB_RECV, XB_RECV_PERIOD
        mids = tuple(self._mid(r[k], r[k + 1]) for k in (1, 2, 3))
        return (AVR_FOUND,) + mids + (self._mid(r[4], r[1] + n), (r[4] + 4) * self.f)

    def send_slack(self, ppm=0.0, n=XB_BURST):
        """Per pair (left, right) slack in us of the worst byte of an n-byte burst."""
        w, c, e = XB_SEND, self.cyc, abs(ppm) * 1e-6
        d = (self.sample[3] + (n - 1) * self.send_period) / 16 * e
        return tuple(
            (
                self.sample[k] / 16 - (w[k] * c + self.rise / 16) - d,
                w[k + 1] * c - (self.sample[k] + self.poll) / 16 - d,
            )
            for k in range(4)
        )

    def recv_slack(self, ppm=0.0, n=XB_BURST):
        """Per change (left, right) slack in us: P0 of byte 0, P1..P3, P0 of the next
        byte, and the left slack of the final release."""
        r, ch = np.array(XB_RECV) * self.cyc, np.array(self.change) / 16
        d = (self.change[5] + (n - 1) * self.recv_period) / 16 * abs(ppm) * 1e-6
        early, late = self.sync / 16, (self.sync + self.poll + self.rise) / 16
        prev = r[1:] + self.v
        nxt = np.append(r[2:], r[1] + XB_RECV_PERIOD * self.cyc) - self.v
        left, right = early + ch[1:5] - prev - d, nxt - late - ch[1:5] - d
        first = (
            r[1] - self.v - max(r[0], late - self.rise / 16 + ch[0]) - self.rise / 16
        )
        return (
            ((math.inf, first),)
            + tuple(zip(left, right))
            + ((early + ch[5] - prev[3] - d, math.inf),)
        )

    def margin(self, ppm=0.0, n=XB_BURST):
        """Smallest (send, recv) slack in us."""
        return (
            min(min(p) for p in self.send_slack(ppm, n)),
            min(min(p) for p in self.recv_slack(ppm, n)),
        )


class SimX(SimCBM):  # pylint: disable=too-many-instance-attributes
    """SimCBM plus the xum1541 X model (x_*, x2_* at 2 MHz) and burst X (xb_*, xb2_*).

    skew shifts adapter offsets; ppm, the adapter's clock error, its burst clocks; faults:
    byte ordinal -> (pair, line) flipped; pause: byte ordinal -> wait (us) before go;
    vanish_at: byte ordinal; stall: (write byte ordinal, line changes) then the adapter stops.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self, drive, dev=8, timing=None, seed=0, bus=None, **kw
    ):
        super().__init__(drive, dev, kw.pop("budget", 4_000_000), bus=bus)
        slice_us = kw.pop("slice_us", Timing.slice)
        timeout_us = kw.pop("timeout_us", Timing.timeout)
        self.timing = timing or Timing(self.cyc, slice=slice_us, timeout=timeout_us)
        self.rng = np.random.default_rng(seed)
        self.firmware = kw.pop("firmware", 10)
        if kw:
            raise TypeError(f"unexpected {sorted(kw)}")
        self.skew, self.ppm, self.faults, self.pause = 0.0, 0.0, {}, {}
        self.vanish_at = self.stall = None
        self.now, self.ordinal, self._go = 0.0, 0, False
        self.count = Counter()
        self._events = []
        self._tables = {}

    @property
    def cyc(self):
        """The drive's cycle in us."""
        return 1e6 / self.drive.hz

    @property
    def retracts(self):
        """Go withdrawals after a slice without SYNC."""
        return self.count["retracts"]

    @property
    def bursts(self):
        """Burst transfers started."""
        return self.count["bursts"]

    out_ready = staticmethod(out_ready)

    def supports(self, protocol):
        """Whether this adapter speaks protocol ("xb" needs firmware 10)."""
        if protocol == "xb":
            return self.firmware >= 10
        return hasattr(self, f"{protocol}_read")

    def level(self, t):
        """IEC bits asserted on the bus at t, as the wires know it now."""
        return bits(self.drive.lines_at(t))

    def drive_host(self, value, t):
        """Hold the adapter's lines ``value`` (IEC bits) from t."""
        self.bus.set_host(value, at_us=t)
        self._events = [e for e in self._events if e > t - HOST_KEEP_US]
        for e in (t, t + self.drive.rise_us):
            bisect.insort(self._events, e)

    def iec_poll(self):
        """Bus lines; a halted drive's clock catches up with the host's and on
        until the last changes, the host's and its own, have settled."""
        d = self.drive
        if d.halted:
            self._advance(max(self.now, d.settled_us))
        return super().iec_poll()

    def host_wait(self, seconds):
        """Let the drive run seconds with the host's lines unchanged."""
        self.now += seconds * 1e6
        self._advance(self.now)

    def _advance(self, t):
        """Run the drive to just before t, its line changes up to t on the wires."""
        d = self.drive
        while d.now_us < t:
            if d.halted:
                d.run(math.ceil((t - d.now_us) * d.hz * 1e-6))
                continue
            if d.run_until_low(WATCHED_MASK, until_us=t)[0] == "until":
                return

    def _steady(self, at, end):
        """Time up to which the bus level from ``at`` holds (at most end), inf when
        nothing can change it again: the drive runs to its next change, by cycle count,
        as an ``until_us`` run can report a CIA serial edge instructions late."""
        d = self.drive
        if at < d.settled_us:
            return at
        i = bisect.bisect_right(self._events, at)
        host = self._events[i] if i < len(self._events) else math.inf
        if d.halted:
            return host
        bound = min(host, end)
        while d.now_us < bound and not d.halted:
            n = math.ceil((bound - d.now_us) * d.hz * 1e-6)
            if d.run_until_low(WATCHED_MASK, n)[0] == "changed":
                return max(at, d.now_us - STOP_LAG * self.cyc)
        return host if d.halted else max(at, min(d.now_us, host))

    def _poll_until(  # pylint: disable=too-many-arguments
        self, line, state, t0, deadline, poll=None, phase=None
    ):
        """First poll instant in [t0, deadline] seeing line in state, else None; polls
        every poll us (the timing's by default) from t0 + phase (random by default)."""
        p, s = poll or self.timing.poll, self.timing.sync
        t = t0 + (self.rng.uniform(0, p) if phase is None else phase)
        while t <= deadline:
            self._advance(t - s)
            if bool(self.level(t - s) & line) == state:
                return t
            steady = self._steady(t - s, deadline - s)
            if steady == math.inf:
                return None
            t += max(1, math.ceil((steady - (t - s)) / p)) * p
        return None

    def unplug(self, after_bytes, edges=3):
        """Make the adapter vanish before X byte after_bytes from now."""
        del edges
        self.vanish_at = self.ordinal + after_bytes

    def _sync(self, n=1, go=IEC_DATA, line=IEC_CLOCK):
        """Assert go for the next n bytes and return the detection time of SYNC (line
        released, then asserted), retracting go on slices."""
        if self.gap:
            self.idle(self.gap)
        span = range(self.ordinal, self.ordinal + n)
        if self.vanish_at in span:
            self.vanish_at = None
            raise HostGone("adapter vanished")
        d = self.drive
        self.now = max(self.now, d.now_us)
        self.now += sum(self.pause.pop(i, 0.0) for i in span)
        start = self.now
        grace = GRACE * self.timing.cyc
        while True:
            if not self._go:
                self.drive_host(go, self.now)
                self._go = True
            end = self.now + self.timing.slice
            t = self._poll_until(line, False, self.now, end)
            if t is not None:
                t = self._poll_until(line, True, t, end)
            if t is None:
                self.drive_host(0, end)
                self._go = False
                self.count["retracts"] += 1
                t = self._poll_until(line, True, end, end + grace)
            if t is not None:
                self.now = t
                self.ordinal += n
                return t
            self.now = end + grace
            if self.now - start > self.timing.timeout:
                raise XTimeout("no SYNC from drive")

    def _flip(self, k, ordinal=None):
        f = self.faults.get(self.ordinal - 1 if ordinal is None else ordinal)
        return f[1] if f and f[0] == k else 0

    def _fail(self, e, partial):
        self.drive_host(0, self.now)
        self._go = False
        e.partial = bytes(partial)
        return e

    def _sample_at(self, at):
        """Bus at the adapter's sample instant at."""
        self._advance(at)
        return self.level(at)

    def x_read(self, size, timing=None):
        """Drive -> host transfer of size bytes."""
        tm = timing or self.timing
        out = bytearray()
        for _ in range(size):
            try:
                t = self._sync()
            except (XTimeout, HostGone) as e:
                raise self._fail(e, out)
            self.drive_host(0, t + 2 / 16)
            self._go = False
            samples = [
                self._sample_at(t + off + self.skew - tm.sync) ^ self._flip(k)
                for k, off in enumerate(tm.sample)
            ]
            out.append(decode(samples, SEND_PAIRS))
            self.now = t + tm.sample[3] + tm.turn
        return bytes(out)

    def x_write(self, data, timing=None):
        """Host -> drive transfer."""
        tm = timing or self.timing
        data = bytes(data)
        for i, b in enumerate(data):
            try:
                t = self._sync()
            except (XTimeout, HostGone) as e:
                raise self._fail(e, data[:i])
            for k, v in enumerate(encode(b, RECV_PAIRS)):
                self.drive_host(v ^ self._flip(k), t + tm.drive[k] + self.skew)
            self.now = t + tm.drive[4] + self.skew
            self._go = False
            self.drive_host(0, self.now)
            self.now += tm.turn
        self._advance(self.now)

    def x2_read(self, size):
        """2 MHz schedule read (1571 in fast mode)."""
        return self.x_read(size, dataclasses.replace(self.timing, cyc=0.5))

    def x2_write(self, data):
        """2 MHz schedule write (1571 in fast mode)."""
        self.x_write(data, dataclasses.replace(self.timing, cyc=0.5))

    s3_read, s3_write = x_read, x_write

    def _burst_timing(self, f):
        return BurstTiming(f or round(16 * self.timing.cyc), via=self.timing.via)

    def _run(self, ops, n, data=None, **kw):
        """``run_host`` on the drive, the bus told the lines and SRQ rises it left."""
        before = kw["after"].releases[SRQ_LINE] if "after" in kw else 0
        r = self.drive.run_host(ops, n, data, **kw)
        self.bus.hosted(r.host_low, r.releases[SRQ_LINE] - before)
        return r

    def _prepared(self, key, build):
        """build()'s tables, made once per transfer shape key."""
        if key not in self._tables:
            self._tables[key] = build()
        return self._tables[key]

    def _sync_tables(self, go, line, found):
        """Prepared go and SYNC wait, retract and next slice tables, each then found."""
        poll, part = prog.clocks(self.timing.poll), prog.clocks(self.timing.slice)
        grace = prog.clocks(GRACE * self.timing.cyc)
        g, w = IEC_LOW[go], IEC_LOW[line]
        head = [
            (hp.OUT, g, 0),
            hp.wait(w, 0, 0, poll, part // poll + 1),
            hp.wait(w, w, 0, poll, part // poll + 1, cont=True),
        ]
        retract = [
            (hp.AT, part),
            (hp.OUT, 0, g),
            hp.wait(w, w, part, poll, grace // poll + 1),
        ]
        again = [(hp.AT, part + grace), (hp.MARK, 0, 1)]
        found = list(found)
        return part + grace, tuple(
            hp.prepare(t + found) for t in (head, retract, again + head)
        )

    def _go_sync(self, n, go, line, found, data=None):
        """Assert go, wait for SYNC (line released, then asserted) and run the prepared
        found, as host programs retracting go on slices: (result, clock, options)."""
        if self.gap:
            self.idle(self.gap)
        span = range(self.ordinal, self.ordinal + n)
        if self.vanish_at in span:
            self.vanish_at = None
            raise HostGone("adapter vanished")
        start = max(self.now, self.drive.now_us)
        start += sum(self.pause.pop(i, 0.0) for i in span)
        clk = prog.Clock(start, prog.clock_hz(self.ppm))
        kw = {"sync": prog.clocks(self.timing.sync), "clock_hz": clk.hz}
        key = ("sync", go, line, self.timing, found)
        each, (head, retract, again) = self._prepared(
            key, lambda: self._sync_tables(go, line, found)
        )
        r = self._run(head, 1, data, at_us=start, **kw)
        slices = 0
        while r.why == "timeout":
            self.count["retracts"] += 1
            r = self._run(retract, 1, data, after=r, **kw)
            if r.why != "timeout":
                break
            slices += 1
            self.now = clk.us(slices * each)
            if self.now - start > self.timing.timeout:
                self._advance(self.now)
                raise XTimeout("no SYNC from drive")
            r = self._run(again, 1, data, after=r, **kw)
        self._ended(r, "done", "match")
        self._go = False
        self.ordinal += n
        self.count["bursts"] += 1
        return r, clk, kw

    @staticmethod
    def _ended(r, *expected):
        """r, or XError when its program stopped otherwise."""
        if r.why not in expected:
            raise XError(f"host program stopped: {r.why}")
        return r

    @staticmethod
    def _found(go):
        """Rows releasing go after the SYNC detection."""
        return [(hp.AT, FOUND_AT), (hp.OUT, 0, IEC_LOW[go])]

    @staticmethod
    def _xb_read_tables(bt, skew):
        rows = []
        for off, (d, c) in zip(bt.sample, XB_SEND_PAIRS):
            at = max(FOUND_AT, off + skew)
            rows += [(hp.AT, at), (hp.GET, prog.DATA, d), (hp.GET, prog.CLK, c)]
        rows.append((hp.MARK, bt.send_period, 0))
        return hp.prepare(SimX._found(IEC_DATA)), hp.prepare(rows)

    def xb_read(self, size, f=None):
        """Drive -> host burst transfer of size bytes (f defaults to the timing's
        drive clock, as x_read does)."""
        bt, skew = self._burst_timing(f), prog.clocks(self.skew)
        tables = self._prepared(
            ("xb_read", bt, skew), lambda: self._xb_read_tables(bt, skew)
        )
        return self._read_program(size, IEC_DATA, IEC_CLOCK, tables, XB_SEND_PAIRS)

    def _read_program(  # pylint: disable=too-many-arguments
        self, size, go, line, tables, pairs, head=0, invert=0
    ):
        """Drive -> host transfer in bursts of the prepared (found, body) tables, found
        reading the first head bytes, each byte xor invert; pairs[k] are the byte bits
        pair k carries. A byte whose wait runs out fails at its last poll."""
        found, body = tables
        out = bytearray()
        while len(out) < size:
            n, first = min(XB_BURST, size - len(out)), self.ordinal
            try:
                r, clk, kw = self._go_sync(n, go, line, found)
            except (XTimeout, HostGone) as e:
                raise self._fail(e, out)
            got = r.data[:head]
            if n > head:
                r = self._run(body, n - head, after=r, **kw)
                got += r.data
            out += bytes(
                b ^ invert ^ prog.flips(self.faults, first + i, pairs)
                for i, b in enumerate(got)
            )
            if self._ended(r, "done", "timeout").why == "timeout":
                self.now = r.state.last_poll_us
                raise self._fail(XError("byte missing"), out)
            self.now = clk.us(r.state.h - kw["sync"]) + self.timing.turn
        return bytes(out)

    def _write_program(self, data, sched, carried):
        """Host -> drive transfer in bursts of the write schedule sched; carried[k] are
        the byte bits pair k carries (DATA, CLK) for faults."""
        data = bytes(data)
        for j in range(0, len(data), XB_BURST):
            burst, first = data[j : j + XB_BURST], self.ordinal
            burst = bytes(
                b ^ prog.flips(self.faults, first + i, carried, strict=True)
                for i, b in enumerate(burst)
            )
            head, body, tail = sched.frames(burst)
            try:
                if not self.out_ready(len(burst), *out_banks(len(burst))):
                    self.now += self.timing.timeout
                    raise XTimeout("OUT endpoint never ready")
                r, clk, kw = self._go_sync(
                    len(burst), IEC_DATA, IEC_CLOCK, sched.head, head
                )
            except (XTimeout, HostGone) as e:
                raise self._fail(e, data[:j])
            if body:
                cut = self._cut_at(first, len(burst))
                r = self._run(sched.body, len(body), body, after=r, cut=cut, **kw)
            if self._ended(r, "done", "cut").why == "done":
                r = self._ended(self._run(sched.tail, 1, tail, after=r, **kw), "done")
            self.now = clk.us(r.state.h) + self.timing.turn
        self._advance(self.now)

    def _cut_at(self, first, n):
        """run_host's cut for the body frames of an n-byte write burst from byte first:
        the stall (byte ordinal, outputs into its frame), once, if it falls there."""
        if not self.stall or not 1 <= self.stall[0] - first < n:
            return None
        (ordinal, outputs), self.stall = self.stall, None
        return ordinal - first - 1, outputs

    def xb_write(self, data, f=None):
        """Host -> drive burst transfer."""
        bt, skew = self._burst_timing(f), prog.clocks(self.skew)
        sched = self._prepared(
            ("xb_write", bt, skew), lambda: self._xb_schedule(bt, skew)
        )
        self._write_program(data, sched, XB_RECV_PAIRS)

    @staticmethod
    def _xb_schedule(bt, skew):
        period, ch = bt.recv_period, bt.change

        def pair(at, k):
            d, c = XB_RECV_PAIRS[k]
            return (
                (at + skew, prog.put(prog.DATA, d)),
                (at + skew, prog.put(prog.CLK, c)),
            )

        rest = pair(ch[1], 1) + pair(ch[2], 2) + pair(ch[3], 3)
        return prog.Schedule(
            period,
            pair(ch[4] - period, 0) + rest,
            ((ch[5] - period + skew, (hp.OUT, 0, prog.DATA | prog.CLK)),),
            pair(ch[0], 0) + rest,
        )

    def xb2_read(self, size):
        """Burst read timed for a 1571 at 2 MHz."""
        return self.xb_read(size, 8)

    def xb2_write(self, data):
        """Burst write timed for a 1571 at 2 MHz."""
        self.xb_write(data, 8)


def native(model="1541", dev=8, cyc=1.0, **kw):
    """A native drive for the adapter at device dev; a 1571 with cyc 0.5 has DOS
    at 2 MHz. ``kw`` for ``sim.make``."""
    drive = make_drive(model, unit=dev, **kw)
    if model == "1571" and cyc < 1:
        drive.poke(VIA1 + 1, drive.peek(VIA1 + 1) | PA_2MHZ)
    return drive


def adapter(protocol, model="1541", device=8, **drive_kw):
    """SimX (timed, with line rise) for s3, else SimCBM, around a new native drive."""
    if protocol != "s3":
        return SimCBM(native(model, device, **drive_kw), dev=device)
    drive_kw.setdefault("rise_us", 0.5)
    return SimX(native(model, device, **drive_kw), device)


def timed(model, cyc, rise, dev, kw):
    """(drive, bus): a timed native drive alone on a new bus, taking read_jitter
    (us), disk, halftrack, expansion, wd and delay (the CIA's serial start delay in
    cycles) out of kw; the jitter seeded by kw's seed."""
    drive_kw = {k: kw.pop(k) for k in DRIVE_KW if k in kw}
    jitter = drive_kw.pop("read_jitter", 0.0)
    delay = kw.pop("delay", 0)
    drive = native(model, dev, cyc, rise_us=rise, cia_delay=delay, **drive_kw)
    drive.set_jitter(jitter, kw.get("seed", 0))
    return drive, Bus([drive])


def make(model="1541", cyc=1.0, rise=0.5, peers=0, dev=8, **kw):
    """SimX with a timed drive (and idle DOS peers) on a fresh bus; ``kw`` for SimX
    and ``timed``."""
    drive, bus = timed(model, cyc, rise, dev, kw)
    for _ in range(peers):
        IdleDOSDrive(bus)
    return SimX(drive, dev, bus=bus, **kw)


def report(cyc):
    """Derived offsets and margins for one drive clock (v9 and burst)."""
    t = Timing(cyc=cyc)
    r = {"cyc_us": cyc}
    for k in ("sample", "send_margin", "drive", "recv_margin"):
        r[k + "_us"] = [round(float(x), 3) for x in getattr(t, k)]
    r["avr_cycles"] = t.avr_cycles()
    b = BurstTiming(round(16 * cyc))
    r["burst"] = {
        "sample": list(b.sample),
        "change": list(b.change),
        "period": [b.send_period, b.recv_period],
        "margin_us": [round(float(x), 3) for x in b.margin()],
        "margin_200ppm_us": [round(float(x), 3) for x in b.margin(200)],
    }
    return r


def main(argv=None):
    """Print the derived timing table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cyc", type=float, nargs="*", default=[1.0, 0.5])
    for cyc in ap.parse_args(argv).cyc:
        print(report(cyc))


if __name__ == "__main__":
    main()
