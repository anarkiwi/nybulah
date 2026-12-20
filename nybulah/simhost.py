"""Host stand-ins for the simulated drives: SimCBM (the OpenCBM API subset over the
simulated IEC bus, xum1541 transfers), SimMonitor (drive calls without a bus) and
DOSBus (DOS-level drives with boot and command times, for bus scripts).
"""

from .opencbm import IEC_ATN, IEC_CLOCK, IEC_DATA, OpenCBMError
from .sim import LSNADR, TLKADR, Bus, HostGone, SimTimeout, dos_call, make, returned
from .sim import reset as reset_drive

INF = float("inf")
NEVER = 1 << 62
IDENTITY = {
    "1541": (0, "1541", "CBM DOS V2.6 1541"),
    "1571": (2, "1571", "CBM DOS V3.0 1571"),
    "1581": (3, "1581", "COPYRIGHT CBM DOS V10 1581"),
}
LISTEN, TALK, SECOND, UNLISTEN, UNTALK = 0x20, 0x40, 0x60, 0x3F, 0x5F


class SimCBM:  # pylint: disable=too-many-instance-attributes,too-many-public-methods
    """OpenCBM stand-in driving native drives sharing one bus, DOS modelled host-side.

    DOS answers once a call has returned and, after RESET pulses, once
    ``resets_to_boot`` of them have passed; gap idles the drives that many cycles
    before each protocol byte; unplug() makes the host vanish part way into a byte.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self, drive=None, dev=8, budget=2_000_000, bus=None, resets_to_boot=1
    ):
        self.drive = drive if drive is not None else make(unit=dev)
        self.bus = bus if bus is not None else Bus()
        if self.drive not in self.bus.drives:
            self.bus.attach(self.drive)
        self.drives = {dev: self.drive}
        self.boots = {dev: resets_to_boot}
        self.pending = {dev: 0}
        self.dev = dev
        self.budget = budget
        self.gap = 0
        self._cut = None

    @property
    def dos(self):
        return self

    def read_memory(self, dev, addr, size, **_options):
        return self.download(dev, addr, size)

    def write_memory(self, dev, addr, data, **_options):
        self.upload(dev, addr, data)

    def attach(self, dev, drive, resets_to_boot=1):
        """Add another drive on the same bus."""
        if drive not in self.bus.drives:
            self.bus.attach(drive)
        self.drives[dev] = drive
        self.boots[dev], self.pending[dev] = resets_to_boot, 0

    def close(self):
        """No-op for API compatibility."""

    def responsive(self, dev):
        """Whether DOS would answer: no call running, no boot pending, and LSNADR and
        TLKADR still match the device number."""
        d = self.drives[dev]
        if returned(d):
            self.pending[dev] = 0
        return (
            d.halted
            and not self.pending[dev]
            and d.peek(LSNADR) == LISTEN | dev
            and d.peek(TLKADR) == TALK | dev
        )

    def _answering(self, dev, grace=10_000):
        """Drive dev if DOS answers within grace cycles (a bus command's duration)."""
        d = self.drives.get(dev)
        if d is not None and not d.halted:
            self.bus.run_until(grace, watch=0)
        return d if d is not None and self.responsive(dev) else None

    def _dos(self, dev):
        d = self._answering(dev)
        if d is None:
            raise OpenCBMError(f"device {dev} not responding")
        return d

    def _step(self, budget=0):
        """Cycles to the next possible bus change (running at most budget + 1)."""
        _, n = self.bus.run_until(budget + 1)
        if not n:
            raise SimTimeout("drive halted while host was waiting")
        return n

    def _run_until(self, cond):
        t = 0
        while not cond():
            t += self._step(self.budget - t)
            if t > self.budget:
                raise SimTimeout("cycle budget exceeded")

    def settle(self):
        """Run the drives until their programs return."""
        self._run_until(lambda: all(d.halted for d in self.drives.values()))

    def idle(self, cycles):
        """Let running drives execute for about cycles without host activity."""
        if not all(d.halted for d in self.drives.values()):
            self.bus.run_until(cycles, watch=0)

    def unplug(self, after_bytes, edges=3):
        """Freeze the host after edges line changes into protocol byte after_bytes."""
        self._cut = [after_bytes, edges, False]

    def _byte(self):
        if self.gap:
            self.idle(self.gap)
        if self._cut and not self._cut[2]:
            self._cut[2] = self._cut[0] == 0
            self._cut[0] -= 1

    def _edge(self):
        if self._cut and self._cut[2]:
            if self._cut[1] == 0:
                self._cut = None
                raise HostGone("adapter vanished")
            self._cut[1] -= 1

    def _atn(self, dev, talk=False):
        """Command bytes OpenCBM sends under ATN around a DOS call, as the DOS-level
        peers that decode them (IdleFastDrive) see them."""
        seq = [LISTEN | dev, SECOND | 15, UNLISTEN]
        seq += [TALK | dev, SECOND | 15, UNTALK] if talk else []
        for p in self.bus.peers:
            for b in seq:
                p.atn_command(b)

    def unlisten(self):
        """cbm_unlisten: UNLISTEN under ATN to every device."""
        for p in self.bus.peers:
            p.atn_command(UNLISTEN)

    def _asserted(self, line):
        return bool(self.bus.lines() & line)

    def identify(self, dev):
        """cbm_identify: (device type code, description)."""
        code, desc, _ = IDENTITY[self._dos(dev).model]
        self._atn(dev, True)
        return code, desc

    def status(self, dev):
        """Error channel; OpenCBM reports a silent drive as 99, DRIVER ERROR."""
        d = self._answering(dev)
        if d is None:
            return "99, DRIVER ERROR,00,00"
        self._atn(dev, True)
        return f"73,{IDENTITY[d.model][2]},00,00"

    def reset(self):
        """Pulse RESET; the adapter releases its lines and DOS reinitialises."""
        self.bus.host_lines = 0
        for dev, d in self.drives.items():
            reset_drive(d)
            self.pending[dev] = max(self.pending[dev] - 1, 0)

    def upload(self, dev, addr, data):
        """M-W."""
        self._dos(dev).write(addr, bytes(data))
        self._atn(dev)

    def download(self, dev, addr, size):
        """M-R."""
        out = self._dos(dev).read(addr, size)
        self._atn(dev, True)
        return out

    def command(self, dev, cmd):
        """Only M-E is modelled; like the xum1541, the host keeps CLK afterwards."""
        assert cmd[:3] == b"M-E"
        dos_call(self._dos(dev), cmd[3] | cmd[4] << 8)
        self.pending[dev] = self.boots[dev]
        self._atn(dev)
        self.bus.host_lines |= IEC_CLOCK

    def iec_poll(self):
        """Current bus state, after letting the drives run briefly."""
        self.idle(16)
        return self.bus.lines()

    def iec_set(self, lines):
        """Assert host lines."""
        if self._cut:
            self._edge()
        self.bus.set_host(self.bus.host_lines | lines)

    def iec_release(self, lines):
        """Release host lines; a released SRQ clocks DATA into listening serial ports."""
        if self._cut:
            self._edge()
        self.bus.set_host(self.bus.host_lines & ~lines)

    def iec_wait(self, line, state):
        """Run the drive until line is asserted (state=1) or released (state=0)."""
        self._wait(line, bool(state))
        return self.iec_poll()

    def _wait(self, line, state):
        t = 0
        while True:
            why, n = self.bus.wait(line, state, self.budget - t + 1)
            if why == "reached":
                return
            if not n:
                raise SimTimeout("drive halted while host was waiting")
            t += n
            if t > self.budget:
                raise SimTimeout("cycle budget exceeded")

    def _put(self, line, state):
        (self.iec_set if state else self.iec_release)(line)

    def _read(self, size, read_byte):
        out = bytearray()
        for _ in range(size):
            self._byte()
            out.append(read_byte())
        return bytes(out)

    def s1_read(self, size):
        """xum1541 s1_read_byte, size times."""
        return self._read(size, self._s1_byte)

    def _s1_byte(self):
        c = 0
        for _ in range(8):
            self._wait(IEC_DATA, False)
            self.iec_release(IEC_CLOCK)
            b = self._asserted(IEC_CLOCK)
            c = c >> 1 | (0x80 if b else 0)
            self.iec_set(IEC_DATA)
            self._wait(IEC_CLOCK, not b)
            self.iec_release(IEC_DATA)
            self._wait(IEC_DATA, True)
            self.iec_set(IEC_CLOCK)
        return c

    def s1_write(self, data):
        """xum1541 s1_write_byte for each byte."""
        for c in bytes(data):
            self._byte()
            for _ in range(8):
                bit = c & 0x80
                self._put(IEC_DATA, bit)
                self.iec_release(IEC_CLOCK)
                self._wait(IEC_CLOCK, True)
                self._put(IEC_DATA, not bit)
                self._wait(IEC_CLOCK, False)
                self.iec_set(IEC_CLOCK)
                self.iec_release(IEC_DATA)
                self._wait(IEC_DATA, True)
                c = c << 1 & 0xFF

    def _sample(self):
        return 0x80 if self._asserted(IEC_DATA) else 0

    def s2_read(self, size):
        """xum1541 s2_read_byte, size times."""
        return self._read(size, self._s2_byte)

    def _s2_byte(self):
        c = 0
        for _ in range(4):
            self._wait(IEC_CLOCK, True)
            c = c >> 1 | self._sample()
            self.iec_release(IEC_ATN)
            self._wait(IEC_CLOCK, False)
            c = c >> 1 | self._sample()
            self.iec_set(IEC_ATN)
        return c

    def s2_write(self, data):
        """xum1541 s2_write_byte for each byte."""
        for c in bytes(data):
            self._byte()
            for _ in range(4):
                self._put(IEC_DATA, c & 1)
                c >>= 1
                self.iec_release(IEC_ATN)
                self._wait(IEC_CLOCK, False)
                self._put(IEC_DATA, c & 1)
                c >>= 1
                self.iec_set(IEC_ATN)
                self._wait(IEC_CLOCK, True)
            self.iec_release(IEC_DATA)


class SimMonitor:
    """Monitor stand-in that runs drive code directly, without a bus transport.

    ``calls`` records ``(address, first cycle, last cycle)`` of every jsr.
    """

    def __init__(self, drive, budget=50_000_000):
        self.drive, self.budget = drive, budget
        self.calls = []

    def read(self, addr, size):
        """Read drive memory."""
        return self.drive.read(addr, size)

    def write(self, addr, data):
        """Write drive memory."""
        self.drive.write(addr, bytes(data))

    def jsr(self, addr):
        """Run a subroutine to its rts; return (A, X, Y)."""
        d = self.drive
        dos_call(d, addr)
        start = d.cycles
        d.run_until_low(0, self.budget + 1)
        if not d.halted:
            raise TimeoutError(f"jsr ${addr:04x} ran past {self.budget} cycles")
        self.calls.append((addr, start, d.cycles))
        return d.a, d.x, d.y


class DOSDrive:
    """A drive at DOS level for bus scripts, on DOSBus's clock.

    After RESET DOS is busy for boot_s and holds CLK and DATA over each
    (start, end) of holds (default the whole boot); command_s(cmd) is how long
    a command keeps it busy (inf: never) and reply(cmd) the status it leaves.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self, dev, model="1541", boot_s=0.0, command_s=None, reply=None, files=()
    ):
        self.dev, self.model, self.boot_s = dev, model, boot_s
        self.holds = ((0.0, boot_s),)
        self.command_s = command_s or (lambda cmd: 0.0)
        self.reply = reply or (lambda cmd: "00, OK,00,00")
        self.files = files
        self.held, self.busy = [], 0.0
        self.status = f"73,{IDENTITY[model][2]},00,00"

    def restart(self, now):
        """RESET or UJ: rerun the diagnostic, then the power-on message."""
        self.held = [(now + a, now + b) for a, b in self.holds]
        self.busy = max([now + self.boot_s] + [b for _, b in self.held])
        self.status = f"73,{IDENTITY[self.model][2]},00,00"

    def directory(self):
        """The directory as DOS sends it: a BASIC program."""
        lines = [(0, b'\x12"SIM" 00 2A')]
        lines += [(n, f'"{f}" PRG'.encode()) for f, n in self.files]
        lines.append((664, b"BLOCKS FREE."))
        body = b"".join(b"\1\1" + n.to_bytes(2, "little") + t + b"\0" for n, t in lines)
        return b"\1\4" + body + b"\0\0"


class DOSBus:  # pylint: disable=too-many-instance-attributes
    """OpenCBM stand-in over DOSDrives on a virtual clock (clock(), sleep()).

    ATN waits for every DOS to idle up to the I/O timeout. ``log``: ATN
    sequences; ``writes``: everything sent; ``aborts``: sequences given up on a
    busy DOS; ``violations``: misuse, including ATN before every hold has ended.
    """

    NO_ACK_S = 0.002

    def __init__(self, drives):
        self.drives = {d.dev: d for d in drives}
        self.now, self.timeout = 0.0, float("inf")
        self.host_lines = 0
        self.addressed = None
        self.log, self.violations, self.aborts, self.resets = [], [], [], 0
        self.writes = []
        self.hook, self.closed = None, False
        self._stream, self._eoi = b"", False

    def clock(self):
        """Virtual time."""
        return self.now

    def sleep(self, seconds):
        """Advance virtual time."""
        self.now += seconds

    def close(self):
        """Release the adapter."""
        self.closed = True

    def set_timeout(self, ms):
        """xum1541 I/O idle timeout, in deciseconds."""
        self.timeout = -(-ms // 100) / 10 if ms else float("inf")
        return True

    def reset(self):
        """RESET: the adapter releases its lines and every drive restarts; a
        reset while a DOS is busy is a violation."""
        busy = sorted(d.dev for d in self.drives.values() if d.busy > self.now)
        if busy:
            self.violations.append((self.now, "reset", None, busy, self.addressed))
        self.resets += 1
        self.writes.append((self.now, "reset"))
        self.host_lines, self.addressed = 0, None
        self.now += 0.1
        for d in self.drives.values():
            d.restart(self.now)

    def adapter_reset(self, reset_bus=True):
        """Control-endpoint adapter reset: abort, release the host's lines and,
        with reset_bus, pulse RESET."""
        self.writes.append((self.now, "adapter reset"))
        self.host_lines, self.addressed = 0, None
        if reset_bus:
            self.reset()

    def _lines(self, t):
        held = any(a <= t < b for d in self.drives.values() for a, b in d.held)
        return self.host_lines | (IEC_CLOCK | IEC_DATA if held else 0)

    def iec_poll(self):
        """Host lines plus CLK and DATA from any drive holding them."""
        return self._lines(self.now)

    def iec_wait(self, line, state):
        """Until line is asserted (state 1) or released, up to the I/O timeout."""
        edges = {x for d in self.drives.values() for iv in d.held for x in iv}
        for t in sorted({self.now} | {x for x in edges if self.now < x < INF}):
            if t - self.now > self.timeout:
                break
            if bool(self._lines(t) & line) == bool(state):
                self.now = t
                return self._lines(t)
        self.now += self.timeout
        raise OpenCBMError("iec_wait timeout")

    def iec_release(self, lines):
        """Release host lines."""
        self.writes.append((self.now, "release"))
        self.host_lines &= ~lines

    def _atn(self, kind, dev):
        """One ATN sequence; returns dev's drive or None when absent."""
        if self.hook:
            self.hook(kind, dev)
        busy = sorted(d.dev for d in self.drives.values() if d.busy > self.now)
        self.log.append((self.now, kind, dev, busy))
        self.writes.append((self.now, kind))
        settling = any(b > self.now for d in self.drives.values() for _, b in d.held)
        if self.addressed or (busy and kind == "listen") or settling:
            self.violations.append((self.now, kind, dev, busy, self.addressed))
        if not self.drives:
            self.now += self.NO_ACK_S
            raise OpenCBMError("no device acknowledged ATN")
        ready = max(d.busy for d in self.drives.values())
        if ready - self.now > self.timeout:
            self.aborts.append((self.now + self.timeout, kind, dev, busy))
            self.now += self.timeout
            self.host_lines = 0
            raise OpenCBMError("adapter I/O timeout")
        self.now = max(self.now, ready)
        return self.drives.get(dev)

    def _listener(self, dev):
        d = self._atn("listen", dev)
        if d is None:
            self.now += self.NO_ACK_S
            raise OpenCBMError(f"device {dev} not present")
        return d

    def _talker(self, dev):
        d = self._atn("talk", dev)
        if d is None:
            self.now += self.timeout
            raise OpenCBMError(f"device {dev} never took CLK")
        return d

    def status(self, dev):
        """TALK 15, read, UNTALK; reading resets the channel to 00, OK."""
        try:
            d = self._talker(dev)
        except OpenCBMError:
            return "99 DRIVER ERROR,01,00"
        status, d.status = d.status, "00, OK,00,00"
        return status

    def command(self, dev, cmd):
        """LISTEN 15, the command, UNLISTEN; DOS then runs it."""
        d = self._listener(dev)
        if cmd[:2] in (b"UJ", b"U:"):
            d.restart(self.now)
        else:
            d.busy, d.status = self.now + d.command_s(cmd), d.reply(cmd)

    def identify(self, dev):
        """cbm_identify: M-R of the ROM footprint, which leaves 00, OK."""
        d = self._listener(dev)
        d.status = "00, OK,00,00"
        code, desc, _ = IDENTITY[d.model]
        return code, desc

    def open_file(self, dev, sa, name):
        """OPEN: LISTEN, name, UNLISTEN; "$" builds the directory."""
        d = self._listener(dev)
        assert sa == 0 and name == b"$"
        d.busy = self.now + d.command_s(name)
        self._stream = d.directory()

    def close_file(self, dev, sa):
        """CLOSE: LISTEN, CLOSE sa, UNLISTEN."""
        assert sa == 0
        self._listener(dev)

    def talk(self, dev, sa):
        """Address dev as talker."""
        assert sa == 0
        self._talker(dev)
        self.addressed = ("talk", dev)

    def untalk(self):
        """UNTALK."""
        self.addressed = None
        self._atn("untalk", None)

    def raw_read(self, size):
        """Up to size bytes of the talker's stream."""
        assert self.addressed
        out, self._stream = self._stream[:size], self._stream[size:]
        self._eoi = not self._stream
        return out

    def get_eoi(self):
        """EOI on the last byte read."""
        return self._eoi
