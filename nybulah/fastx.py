"""Checked monitor bursts over 1541 XB and 1571/1581 SRQ."""

import struct

from retrochipmap import cbm1571
from xumer.monitor import block_check
from xumer.errors import XumerError

from .link import BASE, WATCHDOG_IDLE_S, BusError, HandshakeTimeout
from .iec import IEC_CLOCK, IEC_DATA
from .ramprobe import identify_model

XB_TAG = b"NYXB"
SRQ_TAG = b"NYSR"
XB_CHUNK = 0x2000
XB_BURST = 64
VIA1PA = cbm1571.VIA1_PA
PA_2MHZ = cbm1571.VIA1_PA_2MHZ
CLOCK_CODE = {
    True: bytes([0xA9, PA_2MHZ, 0x0D]) + struct.pack("<H", VIA1PA),
    False: bytes([0xA9, 0xFF ^ PA_2MHZ, 0x2D]) + struct.pack("<H", VIA1PA),
}
CLOCK_TAIL = bytes([0x8D]) + struct.pack("<H", VIA1PA) + b"\x60"


def clock_code(fast):
    """Drive routine that runs a 1571 at 2 MHz (fast) or 1 MHz and returns."""
    return CLOCK_CODE[fast] + CLOCK_TAIL


class ChecksumError(BusError):
    """A block failed its check after every retry."""


class XBLink:
    """Aligned bursts over the 1541 parallel port."""

    code_name = "monitor_xb"
    speeds = {False: "xb"}
    chunk = XB_CHUNK
    tag = XB_TAG
    retries = 3

    def __init__(self, mon):
        if self.tag not in mon.code:
            raise ValueError(f"monitor code lacks the {self.tag.decode()} tag")
        self.mon, self.cbm = mon, mon.cbm
        self.rejects = 0
        self.fast = mon.model == "1581"
        self.use_clock(self.fast)

    def use_clock(self, fast):
        """Select the link clock and corresponding idle window."""
        speed = self.speeds[fast]
        if fast != self.fast:
            self.mon.idle_s *= 0.5 if fast else 2.0
        self.fast = fast
        self.rx = getattr(self.cbm, f"{speed}_read")
        self.tx = getattr(self.cbm, f"{speed}_write")

    def drive_reset(self):
        if self.mon.model == "1571":
            self.use_clock(False)

    def response(self, size):
        return self.rx(size)

    def open(self):
        set_timeout = getattr(self.cbm, "set_timeout", None)
        if set_timeout:
            set_timeout(int(WATCHDOG_IDLE_S * 1000))
        self.cbm.iec_set(IEC_DATA)
        self.mon.wait(IEC_CLOCK, 0, "drive saw host DATA")
        self.cbm.iec_release(IEC_DATA)
        self.mon.wait(IEC_DATA, 0, "drive idle")

    def close(self):
        self.mon.wait(IEC_CLOCK, 1, "drive exit")
        self.cbm.iec_set(IEC_DATA)
        self.mon.wait(IEC_CLOCK, 0, "drive exit ack")
        self.cbm.iec_release(IEC_DATA)

    def send(self, payload):
        """Send bytes; a drive that takes none of them has left the monitor."""
        try:
            self.tx(self.packet(payload))
        except XumerError as e:
            if getattr(e, "partial", b""):
                raise
            self.mon.running = False
            raise HandshakeTimeout("drive left the monitor") from e

    def _checked(self, op):
        for _ in range(self.retries + 1):
            ok, value = op()
            if ok:
                return value
            self.rejects += 1
        raise ChecksumError(f"block failed after {self.retries} retries")

    @staticmethod
    def check(cmd, received=b"", sent=b""):
        """Expected (s1, s2) over a command and its data."""
        return block_check(cmd + received, sent, sent_by_xb=True)

    @staticmethod
    def packet(payload):
        """5-byte command burst for a payload (op, then addr and len)."""
        return payload[1:5].ljust(4, b"\0") + payload[:1]

    def _split(self, addr, n):
        head = min(n, XB_BURST - addr % XB_BURST)
        return [m for m in (head, n - head) if m]

    def _block(self, op, addr, n, data=None):
        payload = op + struct.pack("<HH", addr, n)
        cmd = self.packet(payload)
        self.mon.transact(payload)
        with self.mon.guard(self.mon.describe(payload)):
            if data is None:
                got = b"".join(self.rx(m) for m in self._split(addr, n))
                check = self.check(cmd, sent=got)
            else:
                got = None
                at = 0
                for m in self._split(addr, n):
                    self.tx(data[at : at + m])
                    at += m
                check = self.check(cmd, data)
            reply = self.rx(3)
        self.mon.touch()
        return check == tuple(reply[:2]), got

    def read(self, addr, size):
        """Read size bytes, chunk at a time, each checked."""
        out = bytearray()
        for a in range(addr, addr + size, self.chunk):
            n = min(self.chunk, addr + size - a)
            out += self._checked(lambda a=a, n=n: self._block(b"R", a, n))
        return bytes(out)

    def write(self, addr, data):
        """Write bytes, chunk at a time, each checked."""
        for i in range(0, len(data), self.chunk):
            block = bytes(data[i : i + self.chunk])
            self._checked(lambda a=addr + i, b=block: self._block(b"W", a, len(b), b))


class SrqLink(XBLink):
    """SRQ fast serial on a 1571 or 1581: XBLink's commands, bursts and
    chunks over the CIA shift register; checks cover command and data in both directions.
    """

    code_name = "monitor_s4"
    speeds = {False: "srq", True: "srq2"}
    tag = SRQ_TAG

    def __init__(self, mon):
        model = getattr(mon, "model", None) or identify_model(mon.cbm, mon.dev)
        if model not in ("1571", "1581"):
            raise ValueError(
                f"device {mon.dev}: s4 (SRQ fast serial) needs a 1571 or 1581"
            )
        super().__init__(mon)

    def set_fast(self, fast):
        """Switch a 1571 between 1 and 2 MHz; the reply already uses the new timing.

        The drive's watchdog windows scale with its clock, so idle_s follows.
        """
        if fast == self.fast:
            return
        code = clock_code(fast)
        addr = BASE + len(self.mon.code)
        if addr + len(code) > 0x0800:
            raise ValueError("no room for the clock switch after the monitor")
        self.write(addr, code)
        self.send(b"J" + struct.pack("<H", addr))
        self.use_clock(fast)
        self.response(3)
        self.mon.touch()

    @staticmethod
    def check(cmd, received=b"", sent=b""):
        return block_check(cmd, received + sent)
