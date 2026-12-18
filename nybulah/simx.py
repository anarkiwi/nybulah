"""Timed co-simulation of X (drive/proto_x.inc) and burst X (proto_xb.inc) with xum1541.

Times in us on a native drive's timed wires: the adapter's line changes go on them at
their times and it samples them with ``lines_at``. SimX mirrors the firmware's go, SYNC
detection and pair timing (the burst model in its integer clocks); `python -m
nybulah.simx` prints the timing tables.
"""

import argparse
import bisect
import dataclasses
import math
from collections import Counter
from functools import cached_property

import numpy as np

from .opencbm import IEC_CLOCK, IEC_DATA, IEC_SRQ, OpenCBMError
from .sim import PA_2MHZ, VIA1, Bus, HostGone, IdleDOSDrive, bits, names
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
WATCH = ("atn", "clk", "data", "srq")
# drive cycles from a line change to the instruction boundary run_until stops at
STOP_LAG = 8
HOST_KEEP_US = 100.0
DRIVE_KW = ("read_jitter", "disk", "halftrack", "expansion", "wd")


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
    def sample(self):
        """Drive -> host: sampling offsets for P0..P3."""
        w = np.array(SEND_SCHEDULE) * self.cyc
        return tuple((w[1:5] + self.rise + w[2:6] - self.poll) / 2)

    @cached_property
    def send_margin(self):
        """Slack on each side of every drive -> host sample."""
        w = np.array(SEND_SCHEDULE) * self.cyc
        return tuple((w[2:6] - w[1:5] - self.rise - self.poll) / 2)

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

    skew shifts adapter offsets; ppm scales burst offsets (adapter clock error); faults:
    byte ordinal -> (pair, line) flipped; pause: byte ordinal -> stall (us) before go;
    vanish_at: byte ordinal. firmware < 10 lacks burst X.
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
        self.vanish_at = None
        self.now, self.ordinal, self._go = 0.0, 0, False
        self.count = Counter()
        self._events, self._calm = [], 0.0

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
        bus = self.bus
        released = bus.host_lines & ~value
        bus._host = value  # pylint: disable=protected-access
        bus.wires.set_lines(at_us=t, **names(value | bus.peer_lines()))
        if released & IEC_SRQ:
            for p in bus.peers:
                p.srq_rise()
        self._events = [e for e in self._events if e > t - HOST_KEEP_US]
        for e in (t, t + self.drive.rise_us):
            bisect.insort(self._events, e)

    def _settled(self):
        """When the adapter's last change has settled on the bus."""
        return self._events[-1] if self._events else 0.0

    def iec_poll(self):
        """Bus lines; a halted drive's clock catches up with the host's and on
        until the last changes, the host's and its own, have settled."""
        d = self.drive
        if d.halted:
            self._advance(max(self.now, self._settled(), d.now_us + d.rise_us))
        return super().iec_poll()

    def host_wait(self, seconds):
        """Let the drive run seconds with the host's lines unchanged."""
        self.now += seconds * 1e6
        self._advance(self.now)

    def _advance(self, t):
        """Run the drive until its line changes up to t are on the wires."""
        d = self.drive
        while d.now_us < t:
            n = math.ceil((t - d.now_us) * d.hz * 1e-6)
            if d.halted:
                d.run(n)
            elif d.run_until(WATCH, n)[0] == "changed":
                self._calm = d.now_us + d.rise_us

    def _steady(self, at, end):
        """Time up to which the bus level from ``at`` holds (at most end), inf when
        nothing can change it again: the drive runs to its next change."""
        d = self.drive
        if at < self._calm:
            return at
        i = bisect.bisect_right(self._events, at)
        host = self._events[i] if i < len(self._events) else math.inf
        if d.halted:
            return host
        bound = min(host, end)
        while d.now_us < bound and not d.halted:
            n = math.ceil((bound - d.now_us) * d.hz * 1e-6)
            if d.run_until(WATCH, n)[0] == "changed":
                self._calm = d.now_us + d.rise_us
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
        self._calm = max(self._calm, d.now_us + d.rise_us)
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

    def _clock(self, t, clocks):
        """Time of an adapter offset from the detection at t."""
        return t + clocks * (1 + self.ppm * 1e-6) / 16 + self.skew

    def _burst_timing(self, f):
        return BurstTiming(f or round(16 * self.timing.cyc), via=self.timing.via)

    def _read_bursts(self, size, burst, go=IEC_DATA, line=IEC_CLOCK):
        """Drive -> host transfer in bursts: burst(t, n, first, out) appends the n
        bytes timed from the detection t to out and returns its last sample time."""
        out = bytearray()
        while len(out) < size:
            n, first = min(XB_BURST, size - len(out)), self.ordinal
            try:
                t = self._sync(n, go, line)
            except (XTimeout, HostGone) as e:
                raise self._fail(e, out)
            self.drive_host(0, t + (AVR_FOUND + 2) / 16)
            self._go = False
            self.count["bursts"] += 1
            self.now = burst(t, n, first, out) + self.timing.turn
        return bytes(out)

    def _write_bursts(self, data, changes):
        """Host -> drive transfer in bursts: changes(t, burst, first) gives the
        (time, lines) writes from the detection t."""
        data = bytes(data)
        for j in range(0, len(data), XB_BURST):
            burst, first = data[j : j + XB_BURST], self.ordinal
            try:
                if not self.out_ready(len(burst), *out_banks(len(burst))):
                    self.now += self.timing.timeout
                    raise XTimeout("OUT endpoint never ready")
                t = self._sync(len(burst))
            except (XTimeout, HostGone) as e:
                raise self._fail(e, data[:j])
            self.count["bursts"] += 1
            at = t
            for at, lines in changes(t, burst, first):
                self.drive_host(lines, at)
            self._go = False
            self.now = at + self.timing.turn
        self._advance(self.now)

    def xb_read(self, size, f=None):
        """Drive -> host burst transfer of size bytes (f defaults to the timing's
        drive clock, as x_read does)."""
        bt = self._burst_timing(f)

        def burst(t, n, first, out):
            at = t
            for i in range(n):
                samples = []
                for k, off in enumerate(bt.sample):
                    at = self._clock(t, off + i * bt.send_period) - bt.sync / 16
                    samples.append(self._sample_at(at) ^ self._flip(k, first + i))
                out.append(decode(samples, XB_SEND_PAIRS))
            return at

        return self._read_bursts(size, burst)

    def _xb_changes(self, bt, burst, first):
        """(clock, lines) of a host -> drive burst: P0 at detection, P1..P3, the next
        byte's P0 and, after the last byte, the release."""
        pairs = [
            [
                v ^ self._flip(k, first + i)
                for k, v in enumerate(encode(b, XB_RECV_PAIRS))
            ]
            for i, b in enumerate(burst)
        ]
        out = [(bt.change[0], pairs[0][0])]
        for i, p in enumerate(pairs):
            base = i * bt.recv_period
            out += [(base + bt.change[k], p[k]) for k in (1, 2, 3)]
            more = i + 1 < len(pairs)
            out.append(
                (base + bt.change[4 if more else 5], pairs[i + 1][0] if more else 0)
            )
        return out

    def xb_write(self, data, f=None):
        """Host -> drive burst transfer."""
        bt = self._burst_timing(f)
        self._write_bursts(
            data,
            lambda t, burst, first: [
                (self._clock(t, c), v) for c, v in self._xb_changes(bt, burst, first)
            ],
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
    """SimX (timed, rise 0.5 us) for s3, else SimCBM, around a new native drive."""
    if protocol != "s3":
        return SimCBM(native(model, device, **drive_kw), dev=device)
    drive_kw.setdefault("rise_us", 0.5)
    return SimX(native(model, device, **drive_kw), device)


def timed(model, cyc, rise, dev, kw):
    """(drive, bus): a timed native drive alone on a new bus, taking read_jitter
    (us), disk, halftrack, expansion and wd out of kw; the jitter seeded by kw's seed.
    """
    drive_kw = {k: kw.pop(k) for k in DRIVE_KW if k in kw}
    jitter = drive_kw.pop("read_jitter", 0.0)
    drive = native(model, dev, cyc, rise_us=rise, **drive_kw)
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
