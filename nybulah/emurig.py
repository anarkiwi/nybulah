"""xumer's simulated adapter on vagrant-moses drives running their DOS ROMs on one bus.

Standard IEC ops follow xumer's step list (xumer.emubus) on the wires, line ops act on
the same wires, and the XB and SRQ transports run nybulah's timed host programs
(simx, simsrq) against the code of the drive last sent an M-E.
"""

import dataclasses

from vagrant_moses.drive import Disk, Drive, MfmDisk
from vagrant_moses.roms import drive_rom
from xumer.adapter import Adapter
from xumer.constants import BANK_BYTES, IEC, Lines, Op, Status
from xumer.emubus import BOOT_US, MODELS, BusError, EmuBus
from xumer.fake import MODEL_OPS, FakeApp, FakeBackend, FakeBoard, Outcome
from xumer.fakebus import FakeIec
from xumer.models import FakeClock

from .nibbler import PB_PHASE, PHASE_NUDGE, PHASE_OFFSET, VIA2PB
from .sim import EXPANSION, Bus
from .simmodel import TimedDrive
from .simsrq import SimSRQ
from .simx import SimX

BUS_LINES = 0x1F
EOI_FLAG = 1 << 1
STATUS_EOI = 1 << 0
TRACE_FLAG = 1 << 7
UNADDRESSED = 0xFF
AFTER = ("listen", "talk", "release")
LAYOUT = dict(sorted(MODELS.items()))
BOOT_TRIES = 5


def blank(model):
    """An unformatted disk for model."""
    return MfmDisk({}) if model == "1581" else Disk({})


def expansion(model, expanded):
    """The RAM expansion of model when expanded (the 1581 has none)."""
    return EXPANSION[model] if expanded else ()


@dataclasses.dataclass
class Transfer:
    """One drive's timed transports, its host program sharing the wires."""

    drive: Drive
    sim: SimX
    timed: TimedDrive


class EmuApp(FakeApp):
    """The full image's ops on the rig's wires (time from the board's clock)."""

    @property
    def rig(self):
        return self.board.rig

    def lines(self, at=None):
        if self.rig is None:
            return super().lines(at)
        self.rig.sync(self.clock.now if at is None else at)
        return Lines(self.rig.bus.lines() & BUS_LINES)

    def release(self):
        super().release()
        if self.rig is not None:
            self.rig.sync(self.clock.now)
            self.rig.bus.put(0)

    def _in_data(self, data, due):
        for start in range(0, len(data), BANK_BYTES):
            self._push(data[start : start + BANK_BYTES], due)
        self.running.sent = len(data)
        if len(data) % BANK_BYTES == 0 and len(data) < self.running.in_len:
            self._push(b"", due)

    def _iec(self, params):
        run, rig = self.running, self.rig
        rig.sync(self.clock.now)
        if self.lines() & (Lines.ATN | Lines.RESET):
            self.release()
            self._status(Status.bus_busy)
            return
        if run.flags & TRACE_FLAG:
            self._status(Status.not_supported)
            return
        eoi_last = bool(run.flags & EOI_FLAG)
        code, data, count, eoi = rig.iec(
            Op(run.op), params, bytes(run.out), run.in_len, (eoi_last, run.timeout_s)
        )
        self.outputs = Lines(rig.bus.out & BUS_LINES)
        self.role = rig.role()
        due = rig.due()
        if data:
            self._in_data(data, due)
        self.last = (run.tag, run.op, count)
        self._status(code, count=count, flags=STATUS_EOI if eoi else 0, due=due)

    def _op_lines_set(self, params):
        mask, value = params
        self.rig.sync(self.clock.now)
        self.outputs = Lines((int(self.outputs) & ~mask | value & mask) & BUS_LINES)
        self.rig.bus.put(int(self.outputs))
        self._status(Status.ok, detail=int(self.outputs))

    def _op_lines_wait(self, params):
        mask, value = params
        rig = self.rig
        rig.sync(self.clock.now)
        start = rig.bus.t
        seen = rig.bus.wait(mask, value, self.running.timeout_s * 1e6)
        if seen is None:
            self.release()
            self._status(
                Status.timeout, detail=int(self.running.timeout_s * 1e6), due=rig.due()
            )
            return
        self._status(Status.ok, detail=int(round(rig.bus.t - start)), due=rig.due())

    def _op_bus_reset(self, params):
        hold_ms = int.from_bytes(params[:2], "little")
        settle_ms = int.from_bytes(params[2:4], "little")
        rig = self.rig
        if self.lines() & Lines.RESET:
            self._status(Status.bus_busy)
            return
        rig.reset(hold_ms)
        released = rig.bus.t
        if not settle_ms:
            self._status(Status.ok, due=rig.due())
            return
        seen = rig.bus.wait(int(Lines.CLK | Lines.DATA), 0, settle_ms * 1000)
        code = Status.ok if seen is not None else Status.timeout
        detail = int((rig.bus.t - released) / 1000) if seen is not None else settle_ms
        self._status(code, detail=detail, due=rig.due())


class EmuBoard(FakeBoard):
    """A FakeBoard whose application is an EmuApp on rig."""

    rig = None

    def _become(self, mode, reset_cause, at=None):
        super()._become(mode, reset_cause, at)
        if isinstance(self.device, FakeApp) and not isinstance(self.device, EmuApp):
            self.device = EmuApp(self, self.device.identify_block, reset_cause)


def open_adapter(board, clock=None):
    """A raw xumer Adapter on a simulated board, on its clock unless one is given."""
    clock = board.clock if clock is None else clock
    return Adapter.open(raw=True, backend=FakeBackend(clock, [board]), clock=clock)


class Rig:  # pylint: disable=too-many-instance-attributes
    """Drives ({unit: model}) with their DOS ROMs and disks on one bus behind xumer.

    expanded: units given their model's RAM expansion. Open adapters with adapter().
    """

    def __init__(self, layout=None, disks=None, expanded=(), roms=None):
        layout = layout or LAYOUT
        disks = disks or {}
        roms = roms or {}
        self.drives = {
            unit: Drive(
                model,
                unit,
                disk=disks.get(unit) or blank(model),
                rom=roms.get(model) or drive_rom(model),
                expansion=expansion(model, unit in expanded),
            )
            for unit, model in layout.items()
        }
        # Align the initial head with the stepper inputs before DOS drives them.
        for drive in self.drives.values():
            if drive.model != "1581":
                phase = drive.read(VIA2PB, 1)[0] & PB_PHASE
                drive.halftrack += PHASE_NUDGE[
                    (phase - drive.halftrack - PHASE_OFFSET) & PB_PHASE
                ]
        self.models = dict(layout)
        self.bus = EmuBus(self.drives)
        self.timing = self.bus.timing
        wires = Bus(self.bus.bus)
        self.transfers = {unit: self._transfer(unit, wires) for unit in self.drives}
        self.clock = FakeClock()
        self.origin = self.clock.now
        self.active = None
        self.listening = None
        self.board = EmuBoard.full(self.clock)
        self.board.rig = self
        self.board.models = dict.fromkeys(MODEL_OPS, self.transfer)
        self.boot()
        self.clock.now = self.due()

    def boot(self):
        """Run until every drive's DOS answers its error channel."""
        waiting = set(self.drives)
        for _ in range(BOOT_TRIES):
            self.bus.idle(BOOT_US)
            for unit in sorted(waiting):
                try:
                    self.bus.talk(unit)
                    waiting.discard(unit)
                except BusError:
                    break
            if not waiting:
                return
        raise BusError("no_device", f"units {sorted(waiting)} did not boot")

    def _transfer(self, unit, wires):
        drive, model = self.drives[unit], self.models[unit]
        if model == "1541":
            sim = SimX(drive, unit, bus=wires)
        else:
            sim = SimSRQ(drive, unit, streaming=True, bus=wires)
        return Transfer(drive, sim, TimedDrive(sim, FakeIec()))

    def snapshot(self):
        """The drives, their media and the wires, for restore() on a rig built alike."""
        bus = self.bus
        return {
            "reset": bus.reset_state,
            "bus": bus.bus.save(),
            "t": bus.t,
            "out": bus.out,
            "end": bus.bus_end,
        }

    def restore(self, snap):
        """Go back to a snapshot()."""
        bus = self.bus
        bus.reset_state = snap["reset"]
        bus.bus.load(snap["bus"])
        bus.t, bus.out, bus.bus_end = snap["t"], snap["out"], snap["end"]
        bus.frame = None
        for part in self.transfers.values():
            part.sim.now = bus.t
        self.active = self.listening = None
        self.clock.now = self.due()

    def adapter(self):
        """A newly opened xumer Adapter on this rig."""
        return open_adapter(self.board, self.clock)

    def due(self):
        """The board clock time of the wires' now."""
        return self.origin + self.bus.t * 1e-6

    def sync(self, at):
        """Run the drives up to board clock time at, the host's lines unchanged."""
        target = (at - self.origin) * 1e6
        if target > self.bus.t:
            self.bus.idle(target - self.bus.t)

    def role(self):
        """The adapter's IEC role from the lines it holds."""
        held = self.bus.out & int(Lines.CLK | Lines.DATA)
        return {int(Lines.CLK): "talker", int(Lines.DATA): "listener"}.get(held)

    def reset(self, hold_ms):
        """RESET held hold_ms, every drive reset, RESET released."""
        self.bus.put(int(Lines.RESET))
        self.bus.idle(hold_ms * 1000)
        self.bus.put(0)
        self.active = self.listening = None

    def iec(self, op, params, out, in_len, flags):
        """One standard IEC op on the wires, flags (EOI on the last byte, timeout in
        s): (status, data, count, eoi). Talker waits for DATA released run to the
        timeout (docs/spec/iec.md, each byte as talker, step 2)."""
        eoi_last, timeout_s = flags
        self.bus.timing = dataclasses.replace(
            self.timing, listener_ready_us=timeout_s * 1e6
        )
        data = bytearray()
        eoi = False
        try:
            if op == Op.iec_read:
                self.bus.timing = self.timing
                while len(data) < in_len and not eoi:
                    byte, eoi = self.bus.receive()
                    data.append(byte)
                self.bus.bus_end = self.bus.t
                return Status.ok, bytes(data), len(data), eoi
            count = self._iec(op, params, out, eoi_last)
        except BusError as err:
            return Status[err.status], bytes(data), len(data), False
        return Status.ok, b"", count, False

    def _iec(self, op, params, out, eoi_last):
        bus = self.bus
        if op in (Op.iec_listen, Op.iec_talk):
            dev, sa = params
            first = IEC["listen" if op == Op.iec_listen else "talk"] + dev
            second = [] if sa == UNADDRESSED else [IEC["second"] + sa]
            self.listening = (dev, sa) if op == Op.iec_listen else None
            bus.atn([first] + second, "listen" if op == Op.iec_listen else "talk")
        elif op in (Op.iec_unlisten, Op.iec_untalk):
            bus.atn([IEC["unlisten" if op == Op.iec_unlisten else "untalk"]], "release")
        elif op in (Op.iec_open, Op.iec_close):
            dev, sa = params
            kind = IEC["open" if op == Op.iec_open else "close"]
            name = (dev, sa) if op == Op.iec_open and out else None
            self.addressed([IEC["listen"] + dev, kind + sa], name, out)
        elif op == Op.iec_write:
            self.note(self.listening, out)
            bus.write(out, eoi_last)
        else:
            bus.atn(list(out), AFTER[params[0]])
        return len(out)

    def addressed(self, atn, name, out):
        """A listener addressed under ATN, the file name out sent when name is
        set, then UNLISTEN."""
        bus = self.bus
        bus.atn(atn, "listen")
        if name is not None:
            self.note(name, out)
            bus.write(out, True)
        bus.atn([IEC["unlisten"]], "release")

    def note(self, target, data):
        """Remember the drive an M-E went to: its code answers the timed transports."""
        if target is not None and target[1] == 15 and data.startswith(b"M-E"):
            self.active = target[0]

    def transfer(self, op, flags, out, in_len, bus):
        """A timed transport op on the active drive's host program."""
        del bus
        if self.active not in self.transfers:
            return b"", Outcome(Status.timeout)
        now = self.clock.now
        self.sync(now)
        part = self.transfers[self.active]
        sim = part.sim
        timeout_us = self.board.device.running.timeout_s * 1e6
        sim.timing = dataclasses.replace(sim.timing, timeout=timeout_us)
        sim.now = max(sim.now, self.bus.t)
        sim.bus.hosted(self.bus.out)
        sim._go = False  # pylint: disable=protected-access
        data, outcome = part.timed.transfer(op, flags, out, in_len, None)
        self.bus.t = max(self.bus.t, sim.now, part.drive.now_us)
        self.bus.out = sim.bus.host_lines
        seconds = max(self.due() - now, 0.0)
        return data, dataclasses.replace(outcome, seconds=seconds)
