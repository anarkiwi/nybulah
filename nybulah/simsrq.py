"""Timed co-simulation of SRQ fast serial (drive/proto_srq.inc) with xum1541 firmware v11.

The adapter times each drive -> host byte from its first SRQ fall and samples DATA
mid-window; towards the drive it clocks SRQ at a fixed bit and byte period. SrqTiming
derives the firmware's clocks (x.c SRQ_*); `python -m nybulah.simsrq` prints them.
"""

import argparse
import dataclasses
from functools import cached_property

from vagrant_moses import hostprog as hp

from . import adapterprog as prog
from . import stream as fmt
from .opencbm import IEC_ATN, IEC_CLOCK, IEC_SRQ
from .sim import IdleDOSDrive, IdleFastDrive
from .simx import AVR_FOUND, AVR_HZ, AVR_POLL, AVR_RISE, AVR_SYNC, FOUND_AT
from .simx import SimX, XError, timed

SRQ_U = 2  # cycles per CNT phase: timer A latch 1
SRQ_LAST = 15 * SRQ_U  # first fall of a byte to its last rise
SRQ_GMIN, SRQ_GMAX = 7, 14  # drive: last rise to the next byte's first fall
CIA_FLAG_MAX = 39  # latest ICR flag after an SDR write on a 1571: 45 cycles/byte at v11
SRQ_SEND = CIA_FLAG_MAX + 1  # drive cycles per sent byte (proto_srq.inc SR_PERIOD)
SRQ_RLOOP = 39  # drive receive loop: cycles between ICR polls once behind
SRQ_POLL = 5  # adapter clocks per in-burst SRQ poll
SRQ_ENCODE = 3  # adapter clocks to build a bit's port value
FIRMWARE = 11
STREAM_FIRMWARE = 12
SR_PERIOD = SRQ_SEND  # drive/stream.s: cycles between SDR writes
USB_BANK = 32
# A 32-byte full-speed bulk IN transaction: token, data (SYNC PID data CRC16 EOP)
# and handshake packets plus two turnarounds of 7.5 bit times, at 12 Mbit/s.
USB_PACKET_US = (35 + (8 + 8 + 8 * USB_BANK + 16 + 3) + 19 + 15) / 12
STREAM_TIMEOUT_US = 20_000.0  # no SRQ fall: drive gone (metadata every <256 cycles)
SRQ_BITS = tuple((7 - k, None) for k in range(8))  # (DATA, CLK) byte bit of bit k
# ATN hold (x.c stream_stop): the drive's longest wait between ATN checks, 256
# bytes of 8 cells at zone 0 and 285 rpm, then until SRQ stays released this long.
STREAM_ATN_MIN_US = 256 * 8 * 4.0 * 300 / 285
STREAM_QUIET_US = 1_000.0
STREAM_ATN_US = 50_000.0  # longest ATN hold


@dataclasses.dataclass(frozen=True)
class SrqTiming:
    """Firmware v11 SRQ clocks (16 per us) at f clocks per drive cycle.

    Reads centre each sample and the next byte's first poll in their windows; writes
    give the DATA set-up and hold sides of every bit the tightest 2 MHz read slack
    (sigma), with the byte period no shorter than the drive's receive loop.
    """

    f: int = 16
    rise: int = AVR_RISE
    poll: int = AVR_POLL
    sync: int = AVR_SYNC

    def _sample(self, a, b):
        return ((a + b) * self.f + self.rise - self.poll) // 2

    @cached_property
    def sample(self):
        """Read: sample clocks of bits 7..0 from the detecting poll."""
        return tuple(self._sample(2 * j * SRQ_U, (2 * j + 2) * SRQ_U) for j in range(8))

    @property
    def frame(self):
        """Stream (x_timing.h SRQ_FRAME, SRQ_WAIT): earliest clock of the poll that must
        see SRQ released, latest of the first poll for the next fall."""
        return SRQ_LAST * self.f + self.rise, (SR_PERIOD - 1) * self.f - self.poll

    @property
    def start(self):
        """Read: first poll for the next byte's fall."""
        return self._sample(SRQ_LAST, SRQ_LAST + SRQ_GMIN)

    @property
    def polls(self):
        """Read: polls before giving up on the next byte (one byte beyond the latest)."""
        return (
            (SRQ_LAST + SRQ_GMAX + 16 * SRQ_U) * self.f - self.start
        ) // SRQ_POLL + 2

    @property
    def sigma(self):
        """Slack each side of the 2 MHz read windows, the write design slack."""
        return (2 * SRQ_U * 8 - self.rise - self.poll) // 2

    @property
    def bit(self):
        """Write: bit period."""
        floor = -(-((SRQ_RLOOP + 1) * self.f + self.rise + self.sigma) // 8)
        return max(2 * (self.rise + self.sigma) + self.f, floor)

    @property
    def low(self):
        """Write: SRQ low per bit."""
        return (self.bit - self.f) // 2

    @property
    def period(self):
        """Write: byte period."""
        return 8 * self.bit

    @property
    def first(self):
        """Write: first SRQ assertion after the detecting poll."""
        return AVR_FOUND + SRQ_ENCODE

    def read_slack(self, ppm=0.0):
        """Per sample, then the next byte's first poll: (left, right) slack in us."""
        e, c = abs(ppm) * 1e-6, self.f
        windows = [(4 * j, 4 * j + 4, s) for j, s in enumerate(self.sample)]
        windows.append((SRQ_LAST, SRQ_LAST + SRQ_GMIN, self.start))
        return tuple(
            ((s - a * c - self.rise - s * e) / 16, (b * c - s - self.poll - s * e) / 16)
            for a, b, s in windows
        )

    def write_slack(self):
        """(set-up, hold) slack of every bit and the drive loop's slack, in us."""
        hold = self.bit - self.low - self.rise - self.f
        loop = self.period - (SRQ_RLOOP + 1) * self.f - self.rise
        return (self.low - self.rise) / 16, hold / 16, loop / 16

    def margin(self, ppm=0.0):
        """Smallest (read, write) slack in us."""
        return min(min(p) for p in self.read_slack(ppm)), min(self.write_slack())

    def rate(self):
        """(read, write) bytes/s within a burst."""
        return AVR_HZ / (SRQ_SEND * self.f), AVR_HZ / self.period


class SimSRQ(SimX):
    """SimX plus the firmware v11 SRQ transfers (srq_*, srq2_* at 2 MHz); data_skew
    (us) delays the adapter's DATA changes against its SRQ changes."""

    def __init__(self, drive, dev=8, timing=None, seed=0, **kw):
        kw.setdefault("firmware", FIRMWARE)
        super().__init__(drive, dev, timing, seed, **kw)
        self.data_skew = 0.0

    def supports(self, protocol):
        """Whether this adapter speaks protocol ("srq"/"s4" need firmware 11,
        "stream" 12)."""
        if protocol == "stream":
            return self.firmware >= STREAM_FIRMWARE
        if protocol in ("srq", "s4"):
            return self.firmware >= FIRMWARE
        return super().supports(protocol)

    def _srq_timing(self, f):
        return SrqTiming(f or round(16 * self.timing.cyc))

    @staticmethod
    def _samples(st, skew, floor=0, meta=False):
        """GET rows of a byte's DATA samples (inverted: held low reads 1), none before
        floor clocks from its detection; meta takes CLK beside the first into bit 8."""
        rows = []
        for j, off in enumerate(st.sample):
            rows += [(hp.AT, max(floor, off + skew)), (hp.GET, prog.DATA, 7 - j)]
            rows += [(hp.GET, prog.CLK, 8)] if meta and j == 0 else []
        return rows

    def _read_tables(self, st, skew):
        found = self._found(IEC_CLOCK) + self._samples(st, skew, FOUND_AT)
        body = [
            hp.wait(prog.SRQ, 0, st.start + skew, SRQ_POLL, st.polls),
            hp.wait(prog.SRQ, prog.SRQ, 0, SRQ_POLL, st.polls, cont=True),
        ] + self._samples(st, skew)
        return hp.prepare(found), hp.prepare(body)

    def srq_read(self, size, f=None):
        """Drive -> host SRQ transfer of size bytes."""
        st, skew = self._srq_timing(f), prog.clocks(self.skew)
        tables = self._prepared(
            ("srq_read", st, skew), lambda: self._read_tables(st, skew)
        )
        return self._read_program(
            size, IEC_CLOCK, IEC_SRQ, tables, SRQ_BITS, head=1, invert=0xFF
        )

    def srq_write(self, data, f=None):
        """Host -> drive SRQ transfer."""
        st, skew = self._srq_timing(f), prog.clocks(self.skew)
        lag = prog.clocks(self.data_skew)
        sched = self._prepared(
            ("srq_write", st, skew, lag), lambda: self._schedule(st, skew, lag)
        )
        self._write_program(data, sched, SRQ_BITS)

    @staticmethod
    def _schedule(st, skew, lag):
        events = []
        for k in range(8):
            at = st.first + k * st.bit + skew
            events += [
                (at, (hp.OUT, prog.SRQ, 0)),
                (at + lag, prog.put(prog.DATA, 7 - k, 0)),
                (at + st.low, (hp.OUT, 0, prog.SRQ)),
            ]
        last = ((st.first + skew + lag, (hp.OUT, 0, prog.DATA)),)
        return prog.Schedule(st.period, tuple(events), last)

    def srq2_stream(self, size, packet_us=USB_PACKET_US, frame=None):
        """Firmware v12 streaming receive (2 MHz): adapter output, at most size bytes.

        The host drains one 32-byte packet per packet_us; frame is the clock of the
        poll after each byte that must see SRQ high (default: the latest allowed).
        """
        if self.firmware < STREAM_FIRMWARE:
            raise XError("firmware lacks streaming")
        st, skew = self._srq_timing(8), prog.clocks(self.skew)
        frame = (st.frame[1] if frame is None else frame) + skew
        found, body = self._prepared(
            ("stream", st, skew, frame), lambda: self._stream_tables(st, skew, frame)
        )
        usb = UsbIn(size, packet_us)
        try:
            r, clk, kw = self._go_sync(1, IEC_CLOCK, IEC_SRQ, found)
        except XError as e:
            raise self._fail(e, b"")
        gap = frame * 1e6 / clk.hz - 1e-3
        code = self._stream_put(usb, r.words, [r.mark_us])
        while code is None and r.why == "done":
            r = self._run(body, usb.ahead(gap), after=r, stamps=True, **kw)
            code = self._stream_put(usb, r.words, r.marks_us)
        self._ended(r, "done", "match", "expect", "timeout")
        self.now = clk.us(r.state.mark + frame)
        if code is None:
            code = fmt.A_FRAMING if r.why == "expect" else fmt.A_TIMEOUT
            if r.why == "timeout":
                self.now = r.state.last_poll_us
        if code != fmt.A_DONE:
            self._stop_drive()
        return usb.close(code)

    def _stream_tables(self, st, skew, frame):
        polls = prog.clocks(STREAM_TIMEOUT_US) // st.poll + 1
        ends = (0x100 | ~v & 0xFF for v in fmt.DRIVE_END)
        byte = self._samples(st, skew, FOUND_AT, True) + [hp.stop(0x1FF, *ends)]
        body = [
            (hp.AT, frame),
            hp.expect(prog.SRQ, 0),
            hp.wait(prog.SRQ, prog.SRQ, frame, st.poll, polls),
        ] + byte
        return hp.prepare(self._found(IEC_CLOCK) + byte), hp.prepare(body)

    @staticmethod
    def _stream_put(usb, words, marks_us):
        """Put a stream program's bytes at their detection times: an adapter code
        ends it."""
        for w, t in zip(words.tolist(), list(marks_us)):
            b, meta = ~w & 0xFF, bool(w & 0x100)
            code = usb.put(t, b, meta)
            if code is None and meta and b in fmt.DRIVE_END:
                code = fmt.A_DONE
            if code is not None:
                return code
        return None

    def _stop_drive(self):
        """Hold ATN STREAM_ATN_MIN_US, then until SRQ stays released STREAM_QUIET_US
        (at most STREAM_ATN_US), then release it."""
        t0 = self.now
        self.drive_host(IEC_ATN, t0)
        last = t0 + STREAM_ATN_MIN_US - STREAM_QUIET_US
        self.now = max(self.now, last)
        while self.now - last < STREAM_QUIET_US and self.now - t0 < STREAM_ATN_US:
            nxt = self._poll_until(
                IEC_SRQ, True, self.now, last + STREAM_QUIET_US, SRQ_POLL / 16, 0.0
            )
            if nxt is None:
                self.now = last + STREAM_QUIET_US
                break
            last = self.now = nxt + 1.0
        self.drive_host(0, self.now)
        self.count["atn_stops"] += 1

    def srq2_read(self, size):
        """SRQ read timed for a 1571 at 2 MHz."""
        return self.srq_read(size, 8)

    def srq2_write(self, data):
        """SRQ write timed for a 1571 at 2 MHz."""
        self.srq_write(data, 8)

    s4_read, s4_write = srq_read, srq_write


class UsbIn:
    """The adapter's double-banked IN endpoint with a host draining one packet per
    packet_us after hand-off; a bank still waiting when needed is an overrun."""

    def __init__(self, size, packet_us):
        self.size, self.packet_us = size, packet_us
        self.out = bytearray()
        self.flight = []
        self.stopped = None

    def _byte(self, t, b):
        if len(self.out) % USB_BANK == 0:
            self.flight = [d for d in self.flight if d > t]
            if len(self.flight) >= 2:
                return fmt.A_OVERRUN
        self.out.append(b)
        if len(self.out) % USB_BANK == 0:
            last = self.flight[-1] if self.flight else t
            self.flight.append(max(t, last) + self.packet_us)
        return None

    def ahead(self, gap_us):
        """Bytes to put before, and including, the first that may be truncated or, with
        bytes at least gap_us apart, overrun: each before it can be put at any time.
        A packet in USB_BANK / 2 such gaps never leaves two banks waiting."""
        n = len(self.out)
        room = max(0, (self.size - 5 - n) // 2 + 1)
        if self.packet_us <= USB_BANK // 2 * gap_us:
            return room + 1
        edge = n if n % USB_BANK == 0 else n + USB_BANK - 1 - n % USB_BANK
        bank = max(0, -(-(edge - n - 1) // 2))
        return min(bank, room) + 1

    def put(self, t, b, meta):
        """Store a received byte (escaped) at time t; an adapter code stops it."""
        pair = meta or b == fmt.ESC
        if len(self.out) + 2 + pair > self.size - 2:
            return fmt.A_TRUNCATED
        for x in ((fmt.ESC, b) if pair else (b,)):
            code = self._byte(t, x)
            if code is not None:
                return code
        return None

    def close(self, code):
        """Output with the trailer; a dangling ESC takes the code as its second byte."""
        if len(self.out) % USB_BANK and self.out[-1] == fmt.ESC and self._open_esc():
            self.out.append(code)
        else:
            self.out += bytes((fmt.ESC, code))
        return bytes(self.out)

    def _open_esc(self):
        i = len(self.out)
        while i and self.out[i - 1] == fmt.ESC:
            i -= 1
        return (len(self.out) - i) % 2 == 1


def make(cyc=1.0, rise=0.5, peers=0, dev=8, **kw):
    """SimSRQ around a timed 1571 (model="1581": a 1581) and idle DOS peers
    (fast_peers: IdleFastDrive); ``kw`` for SimSRQ and ``simx.timed``."""
    drive, bus = timed(kw.pop("model", "1571"), cyc, rise, dev, kw)
    for _ in range(kw.pop("fast_peers", 0)):
        IdleFastDrive(bus)
    for _ in range(peers):
        IdleDOSDrive(bus)
    return SimSRQ(drive, dev, bus=bus, **kw)


def report(f):
    """Derived clocks, slack and rates at f clocks per drive cycle."""
    t = SrqTiming(f)
    return {
        "f": f,
        "sample": list(t.sample),
        "start": t.start,
        "polls": t.polls,
        "bit": [t.bit, t.low, t.bit - t.low],
        "period": t.period,
        "margin_us": [round(x, 3) for x in t.margin()],
        "margin_200ppm_us": [round(x, 3) for x in t.margin(200)],
        "rate_bps": [round(x) for x in t.rate()],
    }


def main(argv=None):
    """Print the derived SRQ timing."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--f", type=int, nargs="*", default=[16, 8])
    for f in ap.parse_args(argv).f:
        print(report(f))


if __name__ == "__main__":
    main()
