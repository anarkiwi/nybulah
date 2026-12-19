"""nybulah's drive bench on VICE: a drive under :class:`DriveMonitor` and the
emulated C128 as the stream adapter, on a :class:`vice_driver.vice.Vice`.

:class:`DriveMonitor` stands in for the host monitor (docs/vice.md).
"""

import struct

import numpy as np
from vice_driver.binmon import MEMSPACE_MAIN, BinmonError
from vice_driver.history import HISTORY_MAX
from vice_driver.vice import DRIVE_HZ, memspace

IMAGE_ENV = "NYBULAH_VICE_IMAGE"
DEFAULT_IMAGE = "nybulah:test-vice"
JMP, INX = 0x4C, 0xE8
# delay: ldx #0; dex; bne *-1; dey; bne delay; rts: 2 + 256 * 5 - 1 + 2 + 3 per Y
DELAY = bytes([0xA2, 0x00, 0xCA, 0xD0, 0xFD, 0x88, 0xD0, 0xF8, 0x60])
DELAY_LOOP = 2 + 256 * 5 - 1 + 2 + 3
FLAG_I = 0x04
STACK = 0x0100
IRQ_VECTOR = 0xFFFE
PARK = 0x0500  # the monitor's own load address: free while it is not loaded
CIA1581 = 0x4000
# drive/monitor.s ciasave: timer A latch 1 continuous, timer B counting its underflows
CIA1581_SETUP = (
    (0x0E, 0x10),
    (0x0F, 0x10),
    (0x04, 0x01),
    (0x05, 0x00),
    (0x06, 0xFF),
    (0x07, 0xFF),
    (0x0E, 0x11),
    (0x0F, 0x51),
    (0x0D, 0x82),
)
RX_BASE, RX_DATA, RX_LINES = 0x1300, 0x2000, 0x7000  # drive/vicerx.s


class DriveMonitor:
    """:class:`nybulah.monitor.Monitor`'s read, write and jsr on an emulated drive: a
    call returns into a parked ``jmp *`` with interrupts masked, and on a 1581 the
    CIA timers run as drive/monitor.s sets them for J."""

    protocol = "vice"
    cbm = None

    def __init__(self, vice, unit, model="1581", park=PARK, call_timeout=120.0):
        self.vice, self.dev, self.model = vice, unit, model
        self.space = memspace(unit)
        self.park, self.call_timeout = park, call_timeout
        self.hz = DRIVE_HZ[model]
        self.running = False

    def start(self):
        """Once the DOS has finished its reset (its interrupt handler has run), park
        the drive CPU, interrupts masked, and set up its timers."""
        irq = struct.unpack("<H", self.read(IRQ_VECTOR, 2))[0]
        if not self.vice.run_until(self.space, irq, self.call_timeout):
            raise BinmonError("the drive DOS did not finish its reset")
        park = bytes([JMP, self.park & 0xFF, self.park >> 8])
        self.write(self.park, park + DELAY)
        regs = self.vice.registers(self.space)
        self.vice.set_registers(self.space, pc=self.park, fl=regs["FL"] | FLAG_I)
        if not self.vice.run_until(self.space, self.park, self.call_timeout):
            raise BinmonError("the drive did not park")
        if self.model == "1581":
            for reg, value in CIA1581_SETUP:
                self.poke(CIA1581 + reg, value)
        self.running = True
        return self

    def stop(self):
        """The drive stays parked."""
        self.running = False

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def read(self, addr, size):
        """Drive memory, I/O registers peeked without side effects."""
        return self.vice.mon.mem_get(addr, addr + size - 1, memspace=self.space)

    def write(self, addr, data):
        """Write drive RAM."""
        self.vice.mon.mem_set(addr, bytes(data), memspace=self.space)

    def poke(self, addr, value):
        """Write one byte through the drive's bus (I/O side effects)."""
        self.vice.mon.mem_set(
            addr, bytes([value]), side_effects=True, memspace=self.space
        )

    def call(self, addr, a=0, x=0, y=0):
        """Set the drive up to run the routine at addr (see :meth:`finish`)."""
        regs = self.vice.registers(self.space)
        sp, ret = regs["SP"], self.park - 1
        self.write(STACK + sp, bytes([ret >> 8]))
        self.write(STACK + ((sp - 1) & 0xFF), bytes([ret & 0xFF]))
        fl = regs["FL"] | FLAG_I
        self.vice.set_registers(
            self.space, pc=addr, a=a, x=x, y=y, sp=(sp - 2) & 0xFF, fl=fl
        )

    def finish(self, timeout=None):
        """Run until the routine returns: (A, X, Y); BinmonError, stopped, on timeout."""
        timeout = self.call_timeout if timeout is None else timeout
        if not self.vice.run_until(self.space, self.park, timeout):
            pc = self.vice.registers(self.space)["PC"]
            raise BinmonError(
                f"drive call did not return in {timeout} s (PC ${pc:04X})"
            )
        regs = self.vice.registers(self.space)
        return regs["A"], regs["X"], regs["Y"]

    def jsr(self, addr, a=0, x=0, y=0):
        """Call a drive subroutine; return its (A, X, Y)."""
        self.call(addr, a, x, y)
        return self.finish()

    def run_cycles(self, cycles):
        """Run the drive's delay loop for at least cycles (whole loops of DELAY_LOOP)."""
        loops = -(-int(cycles) // DELAY_LOOP)
        while loops > 0:
            self.jsr(self.park + 3, y=min(loops, 256) & 0xFF)
            loops -= 256

    def sleep(self, seconds):
        """Let seconds of drive time pass (:meth:`run_cycles`)."""
        self.run_cycles(seconds * self.hz)

    def history(self, count=HISTORY_MAX):
        """The drive CPU's last count instructions."""
        return self.vice.history(self.space, count)


def adapter_raw(data, lines, clk_bit=0x40):
    """xum1541 v12 adapter output (:mod:`nybulah.stream` framing) of received bytes
    and the CIA2 port A read before each (CLK asserted reads 0: metadata)."""
    data = np.asarray(data, np.uint8)
    esc = ((np.asarray(lines, np.uint8) & clk_bit) == 0) | (data == 0)
    at = np.arange(len(data)) + np.cumsum(esc)
    out = np.zeros(len(data) + int(esc.sum()) + 2, np.uint8)
    out[at] = data
    out[-1] = 0x80
    return out.tobytes()


class C128Receiver:
    """The emulated C128 as the stream adapter (drive/vicerx.s): host go, then every
    fast serial byte with the CLK line beside it."""

    def __init__(self, vice, code, boot_timeout=120.0):
        if vice.machine != "x128":
            raise ValueError("the fast serial receiver needs x128")
        self.vice, self.code = vice, bytes(code)
        self.boot_timeout = boot_timeout
        self.ram = vice.mon.banks_available().get("ram", 0)
        self.page_at = struct.unpack_from("<H", self.code, 3)[0]

    def start(self):
        """Once BASIC runs SYS into it, load the receiver; go is asserted when the
        emulator next resumes."""
        self.vice.mon.keyboard_feed(f"SYS{RX_BASE}\r")
        if not self.vice.run_until(MEMSPACE_MAIN, RX_BASE, self.boot_timeout):
            raise BinmonError("the C128 did not reach the receiver")
        self.vice.mon.mem_set(RX_BASE, self.code, memspace=MEMSPACE_MAIN, bank=self.ram)

    def received(self):
        """(data, lines) received so far, the emulator stopped; X comes from the CPU
        history, since VICE refreshes the 8502's registers only when it stopped it."""
        mon = self.vice.mon
        page = mon.mem_get(self.page_at, self.page_at, bank=self.ram)[0]
        last = self.vice.history(MEMSPACE_MAIN, 1)
        x = (int(last["x"][-1]) + (last["op"][-1, 0] == INX)) & 0xFF if len(last) else 0
        n = (page - (RX_DATA >> 8)) * 256 + x
        if n <= 0:
            return np.zeros(0, np.uint8), np.zeros(0, np.uint8)
        data = mon.mem_get(RX_DATA, RX_DATA + n - 1, bank=self.ram)
        lines = mon.mem_get(RX_LINES, RX_LINES + n - 1, bank=self.ram)
        return np.frombuffer(data, np.uint8), np.frombuffer(lines, np.uint8)
