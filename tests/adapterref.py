"""The adapter's burst loops in Python, poll by poll: the reference SimX and SimSRQ's host
programs must match (go and SYNC, burst X, SRQ and the stream), on the same clocks.

Each loop steps its own polls, samples and line changes over ``run_until``,
``lines_low_at`` and ``set_host_low``; none goes through a host program.
"""

# pylint: disable=protected-access
from nybulah import adapterprog as prog
from nybulah import stream as fmt
from nybulah.opencbm import IEC_CLOCK, IEC_DATA, IEC_SRQ
from nybulah.sim import IEC_LOW, LOW_IEC, HostGone
from nybulah.simsrq import SRQ_POLL, STREAM_TIMEOUT_US, USB_PACKET_US, UsbIn
from nybulah.simx import FOUND_AT, GRACE, XB_BURST, XB_RECV_PAIRS, XB_SEND_PAIRS
from nybulah.simx import XError, XTimeout, encode, out_banks

ALL = prog.CLK | prog.DATA | prog.SRQ


class Adapter:
    """One transfer's adapter clock on a SimX, from an origin (us), stepped by hand."""

    def __init__(self, sim, origin):
        self.sim, self.d = sim, sim.drive
        self.clk = prog.Clock(origin, prog.clock_hz(sim.ppm))
        self.sync = prog.clocks(sim.timing.sync)
        self.held = IEC_LOW[sim.bus.host_lines]
        self.rises = 0

    def _to(self, t):
        if not self.d.halted:
            self.d.run_until((), until_us=t)

    def read(self, c):
        """The lines low as clock c's read sees them."""
        t = self.clk.us(c - self.sync)
        self._to(t)
        return self.d.lines_low_at(t)

    def out(self, c, hold=0, release=0):
        """Hold and release lines at clock c."""
        t = self.clk.us(c)
        self._to(t)
        new = (self.held | hold) & ~release
        self.rises += bool(self.held & ~new & prog.SRQ)
        self.held = new
        self.d.set_host_low(new, at_us=t)

    def poll(self, mask, low, first, period, polls):
        """(first clock from first seeing the lines in mask read low, polls left)."""
        for i in range(polls):
            c = first + i * period
            if self.read(c) & mask == low:
                return c, polls - i - 1
            settled = round(self.d.settled_us * 1000)
            if self.d.halted and self.clk.tick(c - self.sync) >= settled:
                break
        return None, 0

    def edge(self, mask, first, period, polls):
        """(The poll seeing mask released, then held, in polls polls from first; the
        one seeing it released)."""
        c, left = self.poll(mask, 0, first, period, polls)
        if c is None:
            return None, None
        return self.poll(mask, mask, c + period, period, left)[0], c

    def done(self):
        """Hand the bus the lines left held and the SRQ releases made."""
        self.sim.bus.hosted(self.held, self.rises)


def go_sync(sim, n, go, line):
    """Go, SYNC and its slices as SimX._go_sync: (adapter, detection clock)."""
    if sim.gap:
        sim.idle(sim.gap)
    span = range(sim.ordinal, sim.ordinal + n)
    if sim.vanish_at in span:
        sim.vanish_at = None
        raise HostGone("adapter vanished")
    start = max(sim.now, sim.drive.now_us) + sum(sim.pause.pop(i, 0.0) for i in span)
    a = Adapter(sim, start)
    poll, part = prog.clocks(sim.timing.poll), prog.clocks(sim.timing.slice)
    grace = prog.clocks(GRACE * sim.timing.cyc)
    g, w = IEC_LOW[go], IEC_LOW[line]
    base, slices = 0, 0
    while True:
        a.out(base, g, ALL & ~g)
        c = a.edge(w, base, poll, part // poll + 1)[0]
        if c is not None:
            break
        sim.count["retracts"] += 1
        a.out(base + part, 0, g)
        c = a.poll(w, w, base + part, poll, grace // poll + 1)[0]
        if c is not None:
            break
        slices += 1
        base = slices * (part + grace)
        sim.now = a.clk.us(base)
        if sim.now - start > sim.timing.timeout:
            a.done()
            sim._advance(sim.now)
            raise XTimeout("no SYNC from drive")
    sim._go = False
    sim.ordinal += n
    sim.count["bursts"] += 1
    return a, c


def _level(a, c, ordinal, k):
    """IEC lines asserted at clock c's sample, the fault on (ordinal, k) flipped."""
    return LOW_IEC[a.read(c) & 0x1F] ^ a.sim._flip(k, ordinal)


def xb_read(sim, size, f=None):
    """Burst X, drive -> host."""
    bt, skew = sim._burst_timing(f), prog.clocks(sim.skew)
    out = bytearray()
    while len(out) < size:
        n, first = min(XB_BURST, size - len(out)), sim.ordinal
        try:
            a, det = go_sync(sim, n, IEC_DATA, IEC_CLOCK)
        except (XTimeout, HostGone) as e:
            raise sim._fail(e, out)
        a.out(det + FOUND_AT, 0, prog.DATA)
        for i in range(n):
            b = 0
            for k, (off, (d, c)) in enumerate(zip(bt.sample, XB_SEND_PAIRS)):
                at = det + i * bt.send_period + max(FOUND_AT, off + skew)
                level = _level(a, at, first + i, k)
                b |= bool(level & IEC_DATA) << d | bool(level & IEC_CLOCK) << c
            out.append(b)
        a.done()
        sim.now = a.clk.us(at - a.sync) + sim.timing.turn
    return bytes(out)


def _write(sim, data, events):
    """Bursts of the (clock, hold, release) changes events(burst, first) gives from
    the detection, none before it."""
    data = bytes(data)
    for j in range(0, len(data), XB_BURST):
        burst, first = data[j : j + XB_BURST], sim.ordinal
        try:
            if not sim.out_ready(len(burst), *out_banks(len(burst))):
                sim.now += sim.timing.timeout
                raise XTimeout("OUT endpoint never ready")
            a, det = go_sync(sim, len(burst), IEC_DATA, IEC_CLOCK)
        except (XTimeout, HostGone) as e:
            raise sim._fail(e, data[:j])
        changes = sorted(events(burst, first), key=lambda e: e[0])
        for at, hold, release in changes:
            a.out(det + max(0, at), hold, release)
        a.done()
        sim.now = a.clk.us(det + max(0, changes[-1][0])) + sim.timing.turn
    sim._advance(sim.now)


def _lines(iec):
    """(hold, release) of DATA and CLK for asserted IEC lines."""
    hold = (prog.DATA if iec & IEC_DATA else 0) | (prog.CLK if iec & IEC_CLOCK else 0)
    return hold, (prog.DATA | prog.CLK) & ~hold


def xb_write(sim, data, f=None):
    """Burst X, host -> drive."""
    bt, skew = sim._burst_timing(f), prog.clocks(sim.skew)
    ch, period = bt.change, bt.recv_period

    def events(burst, first):
        out = []
        for i, b in enumerate(burst):
            pairs = encode(b, XB_RECV_PAIRS)
            for k, v in enumerate(pairs):
                at = (ch[0] if i == 0 else ch[4] - period) if k == 0 else ch[k]
                out.append(
                    (i * period + at + skew, *_lines(v ^ sim._flip(k, first + i)))
                )
        out.append(((len(burst) - 1) * period + ch[5] + skew, 0, prog.DATA | prog.CLK))
        return out

    _write(sim, data, events)


def srq_read(sim, size, f=None):
    """SRQ fast serial, drive -> host."""
    st, skew = sim._srq_timing(f), prog.clocks(sim.skew)
    out = bytearray()
    while len(out) < size:
        n, first = min(XB_BURST, size - len(out)), sim.ordinal
        try:
            a, det = go_sync(sim, n, IEC_CLOCK, IEC_SRQ)
        except (XTimeout, HostGone) as e:
            raise sim._fail(e, out)
        a.out(det + FOUND_AT, 0, prog.CLK)
        for i in range(n):
            floor = FOUND_AT if i == 0 else 0
            if i:
                det, released = a.edge(
                    prog.SRQ, det + st.start + skew, SRQ_POLL, st.polls
                )
                if det is None:
                    a.done()
                    sim.now = a.clk.us(at if released is None else released)
                    raise sim._fail(XError("SRQ byte missing"), out)
            b = 0
            for j, off in enumerate(st.sample):
                at = det + max(floor, off + skew)
                b |= (0 if _level(a, at, first + i, j) & IEC_DATA else 1) << 7 - j
            out.append(b)
        a.done()
        sim.now = a.clk.us(at - a.sync) + sim.timing.turn
    return bytes(out)


def srq_write(sim, data, f=None):
    """SRQ fast serial, host -> drive."""
    st, skew = sim._srq_timing(f), prog.clocks(sim.skew)
    lag = prog.clocks(sim.data_skew)

    def events(burst, first):
        out = []
        for i, b in enumerate(burst):
            for k in range(8):
                at = i * st.period + st.first + k * st.bit + skew
                one = b >> 7 - k & 1 ^ bool(sim._flip(k, first + i) & IEC_DATA)
                data = (0, prog.DATA) if one else (prog.DATA, 0)
                out += [
                    (at, prog.SRQ, 0),
                    (at + lag, *data),
                    (at + st.low, 0, prog.SRQ),
                ]
        out.append((len(burst) * st.period + st.first + skew + lag, 0, prog.DATA))
        return out

    _write(sim, data, events)


def srq2_stream(sim, size, packet_us=USB_PACKET_US, frame=None):
    """The firmware v12 stream."""
    st, skew = sim._srq_timing(8), prog.clocks(sim.skew)
    frame = (st.frame[1] if frame is None else frame) + skew
    polls = prog.clocks(STREAM_TIMEOUT_US) // st.poll + 1
    usb = UsbIn(size, packet_us)
    try:
        a, det = go_sync(sim, 1, IEC_CLOCK, IEC_SRQ)
    except XError as e:
        raise sim._fail(e, b"")
    a.out(det + FOUND_AT, 0, prog.CLK)
    while True:
        b, meta = 0, False
        for j, off in enumerate(st.sample):
            low = a.read(det + max(FOUND_AT, off + skew))
            b |= (0 if low & prog.DATA else 1) << 7 - j
            meta |= j == 0 and bool(low & prog.CLK)
        code = usb.put(a.clk.us(det), b, meta)
        if code is None and meta and b in fmt.DRIVE_END:
            code = fmt.A_DONE
        at = a.clk.us(det + frame)
        if code is None and a.read(det + frame) & prog.SRQ:
            code = fmt.A_FRAMING
        if code is None:
            det = a.poll(prog.SRQ, prog.SRQ, det + frame, st.poll, polls)[0]
            if det is None:
                code, at = fmt.A_TIMEOUT, at + STREAM_TIMEOUT_US
        if code is not None:
            break
    a.done()
    sim.now = at
    if code != fmt.A_DONE:
        sim._stop_drive()
    return usb.close(code)


def install(sim):
    """Route sim's burst transfers through this reference."""
    sim.xb_read = lambda size, f=None: xb_read(sim, size, f)
    sim.xb_write = lambda data, f=None: xb_write(sim, data, f)
    sim.xb2_read = lambda size: xb_read(sim, size, 8)
    sim.xb2_write = lambda data: xb_write(sim, data, 8)
    if hasattr(sim, "srq_read"):
        sim.srq_read = sim.s4_read = lambda size, f=None: srq_read(sim, size, f)
        sim.srq_write = sim.s4_write = lambda data, f=None: srq_write(sim, data, f)
        sim.srq2_read = lambda size: srq_read(sim, size, 8)
        sim.srq2_write = lambda data: srq_write(sim, data, 8)
        sim.srq2_stream = lambda size, packet_us=USB_PACKET_US, frame=None: (
            srq2_stream(sim, size, packet_us, frame)
        )
    return sim
