"""Simulated drives for tests and dry runs: vagrant-moses' native 1541, 1571 and 1581 in
the state DOS leaves them, the serial bus as the host sees it, and DOS-level peers.

The ROMs are seeded noise (no DOS code runs); ``make`` programs the chips as DOS
initialisation leaves them, so drive code starts as it would after an M-E.
"""

import math

import numpy as np
from vagrant_moses.drive import RETURN_TRAP, Disk, Drive, Drives, MfmDisk
from vagrant_moses.iec import LINES

from .opencbm import IEC_ATN, IEC_CLOCK, IEC_DATA, IEC_RESET, IEC_SRQ, OpenCBMError

MODELS = ("1541", "1571", "1581")
ROM_SIZE = {"1541": 0x4000, "1571": 0x8000, "1581": 0x8000}
EXPANSION = {"1541": ((0x8000, 0xA000),), "1571": ((0x6000, 0x8000),), "1581": ()}
NAMES = ((IEC_ATN, "atn"), (IEC_CLOCK, "clk"), (IEC_DATA, "data"), (IEC_SRQ, "srq"))
IEC_ALL = IEC_ATN | IEC_CLOCK | IEC_DATA | IEC_SRQ
VM_BITS = tuple(
    (bit, 1 << LINES[name]) for bit, name in NAMES + ((IEC_RESET, "reset"),)
)
# vm line masks (bit LINES[name], set while low) of IEC bits, and IEC bits of vm masks
IEC_LOW = tuple(sum(vm for bit, vm in VM_BITS if v & bit) for v in range(32))
LOW_IEC = tuple(sum(bit for bit, vm in VM_BITS if v & vm) for v in range(32))
# DOS's LSNADR and TLKADR, compared with each ATN command byte (1541/1571 $E8A9)
LSNADR, TLKADR, LISTEN, TALK = 0x77, 0x78, 0x20, 0x40
DOS_TRACK = 0x22
HALFTRACK = 36
PHASE_OFFSET = 2
VIA1, VIA2, CIA_1581 = 0x1800, 0x1C00, 0x4000
PA_FSDIR, PA_SIDE, PA_2MHZ = 0x02, 0x04, 0x20
FLAG_I = 0x04
# VIA1 port B, the 1571's port A and VIA2 as DOS leaves them, the bus released
DOS_VIA1 = {2: 0x1A, 0: 0x00}
DOS_VIA1_1571 = {3: PA_FSDIR | PA_SIDE | PA_2MHZ, 1: 0x00}
DOS_DDRB2, DOS_PCR2, DENSITY = 0x6F, 0xEE, 0x60
# 1581 iodef.src ports, dskint.src TA/CRA/ICR, msub.src resetim TB latch and CRB
DOS_CIA = {0: 0xFE, 1: 0xD5, 2: 0x65, 3: 0x3A, 4: 6, 5: 0, 13: 0x9A, 14: 0x01}
DOS_CIA |= {6: 0x20, 7: 0x4E, 15: 0x11}


class SimTimeout(OpenCBMError):
    """A simulated wait ran past its cycle budget."""


class HostGone(OpenCBMError):
    """The simulated adapter vanished mid-transfer."""


def rom(model, seed=0):
    """The seeded noise standing in for a model's DOS ROM."""
    return np.random.default_rng(seed).bytes(ROM_SIZE[model])


def dos_state(drive, unit, halftrack=None):
    """Program the chips, LSNADR/TLKADR and DOS's current track as DOS leaves them."""
    if drive.model == "1581":
        for reg, value in DOS_CIA.items():
            drive.poke(CIA_1581 + reg, value)
    else:
        regs = DOS_VIA1 | (DOS_VIA1_1571 if drive.model == "1571" else {})
        for reg, value in regs.items():
            drive.poke(VIA1 + reg, value)
        ht = drive.halftrack if halftrack is None else halftrack
        drive.poke(VIA2 + 2, DOS_DDRB2)
        drive.poke(VIA2, DENSITY | (ht + PHASE_OFFSET) & 3)
        drive.poke(VIA2 + 12, DOS_PCR2)
        drive.halftrack = ht
        drive.poke(DOS_TRACK, ht // 2)
    drive.poke(LSNADR, LISTEN | unit)
    drive.poke(TLKADR, TALK | unit)


def dos_call(drive, addr):
    """Run ``addr`` as DOS's M-E does, the I flag set: the interrupts DOS's handler
    would serve (it is not simulated) wait for the code to take them."""
    drive.p |= FLAG_I
    drive.call(addr)


def reset(drive):
    """A RESET pulse DOS has come back from: the chips reset, the drive idle in DOS
    once the lines its reset pulled low have risen."""
    drive.reset()
    drive.halted = True
    dos_state(drive, drive.unit)
    drive.run(math.ceil((drive.settled_us - drive.now_us) * drive.hz * 1e-6))


def make(  # pylint: disable=too-many-arguments
    model="1541", disk=None, unit=8, seed=0, expansion=None, halftrack=HALFTRACK, **kw
):
    """A native drive holding ``disk`` (``Disk``, or ``MfmDisk`` for the 1581) in the
    state DOS leaves it, idle (halted) until a call, with the model's expansion RAM;
    ``kw`` for ``Drive``."""
    empty = MfmDisk({}) if model == "1581" else Disk({})
    drive = Drive(
        model,
        unit=unit,
        disk=empty if disk is None else disk,
        rom=rom(model, seed),
        expansion=EXPANSION[model] if expansion is None else expansion,
        **kw,
    )
    drive.unit = unit
    drive.halted = True
    dos_state(drive, unit, halftrack)
    return drive


def dos_peer(bus, model, unit, dos_rom, boot_s=2.0):
    """A drive running its DOS ROM (``dos_rom``) with no disk, attached to ``bus`` and
    run ``boot_s`` (with every drive already there) until DOS is idle."""
    drive = Drive(
        model,
        unit=unit,
        disk=MfmDisk({}) if model == "1581" else Disk({}),
        rom=dos_rom,
        rise_us=bus.drives[0].rise_us if bus.drives else 0.0,
    )
    bus.attach(drive)
    bus.run_until(boot_s * bus.drives[0].hz, watch=0)
    return drive


def bits(named):
    """IEC bits (opencbm) of the lines a ``{name: high}`` view shows low."""
    return (
        (0 if named["atn"] else IEC_ATN)
        | (0 if named["clk"] else IEC_CLOCK)
        | (0 if named["data"] else IEC_DATA)
        | (0 if named["srq"] else IEC_SRQ)
    )


class IdleDOSDrive:
    """A drive sitting in DOS: acknowledges ATN by holding DATA, else silent."""

    def __init__(self, bus):
        bus.add_peer(self)

    def lines(self, host):
        """DATA while the host asserts ATN."""
        return IEC_DATA if host & IEC_ATN else 0

    def srq_rise(self):
        """SRQ released by the host."""

    def atn_command(self, byte):
        """A command byte under ATN."""


class IdleFastDrive(IdleDOSDrive):
    """A 1571/1581 idle in DOS: ATN acknowledge and the "fast host" flag its SP
    interrupt latches after 8 SRQ rises (irq.src), cleared only by UNLISTEN or UNTALK
    under ATN (sieee.src); SRQ rises are those the host makes."""

    UNLISTEN, UNTALK = 0x3F, 0x5F

    def __init__(self, bus):
        super().__init__(bus)
        self.fast_host, self.count = False, 0

    def srq_rise(self):
        """SRQ released: one bit into the CIA's serial port."""
        self.count += 1
        if self.count == 8:
            self.count, self.fast_host = 0, True

    def atn_command(self, byte):
        """A command byte under ATN."""
        if byte in (self.UNLISTEN, self.UNTALK):
            self.fast_host = False


class Bus:
    """The serial bus as the host sees it: native drives on one set of wires (a
    ``Drives`` once there are several), the host's lines and DOS-level peers, whose
    lines the host end carries."""

    def __init__(self, drives=()):
        self.drives, self.peers = [], []
        self.wires = None
        self._host, self.at = 0, 0.0
        for d in drives:
            self.attach(d)

    def attach(self, drive):
        """Put a native drive on the bus, before it runs with the others."""
        self.drives.append(drive)
        self.wires = drive if len(self.drives) == 1 else Drives(self.drives)
        self._apply()

    def add_peer(self, peer):
        """Put a DOS-level peer on the bus, its lines on the wires at once."""
        self.peers.append(peer)
        self._apply()

    @property
    def host_lines(self):
        """IEC bits the host asserts."""
        return self._host

    @host_lines.setter
    def host_lines(self, value):
        self.set_host(value)

    def _ahead(self):
        """The host's time when a wait saw its level past the drives' now, else None."""
        return self.at if self.at > self.wires.now_us else None

    def set_host(self, value, at_us=None):
        """Hold the host's lines ``value`` (IEC bits) from ``at_us``, by default now or
        where the last wait saw its level."""
        released = self._host & ~value
        self._host = value
        if self.wires is not None:
            wired = value | self.peer_lines() if self.peers else value
            at = self._ahead() if at_us is None else at_us
            self.wires.set_host_low(IEC_LOW[wired & IEC_ALL], at)
        if released & IEC_SRQ:
            for p in self.peers:
                p.srq_rise()

    def hosted(self, low, srq_rises=0):
        """Take the lines a host program left held (a vm mask) and its SRQ releases."""
        self._host = LOW_IEC[low & IEC_LOW[IEC_ALL]]
        for _ in range(srq_rises):
            for p in self.peers:
                p.srq_rise()

    def peer_lines(self):
        """IEC bits the DOS-level peers assert."""
        out = 0
        for p in self.peers:
            out |= p.lines(self._host)
        return out

    def _apply(self):
        if self.wires is not None:
            self.wires.set_host_low(IEC_LOW[(self._host | self.peer_lines()) & IEC_ALL])

    def lines(self):
        """Wired-OR state (IEC bits asserted), now or where the last wait saw its level."""
        if self.wires is None:
            return self._host | self.peer_lines()
        at = self._ahead()
        if at is None:
            return LOW_IEC[self.wires.lines_low] & IEC_ALL
        return bits(self.drives[0].lines_at(at))

    def run_until(self, limit, watch=0xFF):
        """Run the drives until one changes a watched line it drives, a call returns or
        ``limit`` cycles pass: (reason, cycles run)."""
        c0 = self.drives[0].cycles
        why, cycle, _ = self.wires.run_until_low(IEC_LOW[watch & IEC_ALL], int(limit))
        return why, cycle - c0

    def wait(self, line, state, limit):
        """Run the drives until ``line`` (an IEC bit) reads ``state`` (asserted), rise
        included, a call returns or ``limit`` cycles pass: (reason, cycles run)."""
        c0, mask = self.drives[0].cycles, IEC_LOW[line & IEC_ALL]
        why, cycle, _, at = self.wires.wait_low(mask, mask if state else 0, int(limit))
        if why == "reached":
            self.at = at
        return why, cycle - c0


def returned(drive):
    """Whether the drive's call returned (its RTS reached the return trap)."""
    return drive.halted and drive.pc == RETURN_TRAP
