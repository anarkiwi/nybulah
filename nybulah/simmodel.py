"""Timed vagrant-moses drives attached to xumer's USB and IEC simulation."""

from xumer import stream
from xumer.adapter import Adapter
from xumer.constants import Lines, Op, Status
from xumer.fake import FakeBackend, FakeBoard, Outcome
from xumer.fakedrive import FakeDrive
from xumer.fakefast import FLAG_CLK2, TRANSPORT_OPS, bursts

from . import r1581, simsrq
from .link import WATCHDOG_IDLE_S
from .simdisk import place_head
from .xhost import Monitor
from .opencbm import IEC_ATN, IEC_CLOCK, IEC_DATA
from .simx import XError, XTimeout


class TimedDrive(FakeDrive):
    """Serve DOS memory commands and timed transfers on one emulated CPU."""

    def __init__(self, sim, iec):
        self.sim, self.iec = sim, iec
        super().__init__(sim.drive.model)

    def reset(self):
        super().reset()
        self.sim.reset()
        self.iec.held = Lines(0)

    def command(self, cmd):
        sim = self.sim
        addr = int.from_bytes(cmd[3:5], "little")
        if cmd.startswith(b"M-R"):
            self.reply = sim.download(sim.dev, addr, cmd[5] or 256) + b"\r"
        elif cmd.startswith(b"M-W"):
            sim.upload(sim.dev, addr, cmd[6:])
            self.set_status(0)
        elif cmd.startswith(b"M-E"):
            sim.command(sim.dev, cmd)
            sim.iec_release(IEC_CLOCK | IEC_DATA | IEC_ATN)
            self.wait(IEC_CLOCK, 1)
            self.iec.held = Lines.CLK
            self.set_status(0)
        else:
            super().command(cmd)

    def wait(self, line, state):
        """Sample at the simulator's host polling cadence."""
        deadline = self.sim.drive.now_us + self.sim.timing.timeout
        while bool(self.sim.iec_poll() & line) != bool(state):
            if self.sim.drive.now_us >= deadline or self.sim.drive.halted:
                raise XTimeout("monitor handshake")

    def handshake(self, opening):
        sim = self.sim
        if not opening:
            self.wait(IEC_CLOCK, 1)
        sim.iec_set(IEC_DATA)
        self.wait(IEC_CLOCK, 0)
        sim.iec_release(IEC_DATA)
        if opening:
            self.wait(IEC_DATA, 0)
        self.iec.held = Lines(0)

    def transfer(self, op, flags, out_data, in_len, bus):
        """Run the adapter program at the requested drive clock."""
        del bus
        sim = self.sim
        start = sim.now
        data, code, detail = b"", Status.ok, 0
        count = len(out_data)
        try:
            if op in (Op.fast_open, Op.fast_close):
                self.handshake(op == Op.fast_open)
            elif op == Op.srq_stream:
                data = sim.srq2_stream(in_len)
                count = len(data)
                detail = data[-stream.UNIT + stream.END_UNIT["status_offset"]]
                if detail != stream.ENDS["done"]:
                    code = Status.stream_end
            else:
                move = getattr(sim, op.name)
                clocks = 8 if flags & FLAG_CLK2 else 16
                if in_len:
                    data = move(in_len, clocks)
                    count = len(data)
                else:
                    move(out_data, clocks)
                detail = bursts(count)
        except XError as exc:
            count = len(exc.partial)
            data = exc.partial if in_len else b""
            code = Status.timeout if isinstance(exc, XTimeout) else Status.sync_lost
        return data, Outcome(code, count, detail, seconds=(sim.now - start) * 1e-6)


def adapter_for(cbm):
    """Open xumer on a timed SimX or SimSRQ."""
    board = FakeBoard.full()
    drive = TimedDrive(cbm, board.iec)
    srq = cbm.drive.model != "1541"
    models = dict.fromkeys(TRANSPORT_OPS["srq" if srq else "xb"], drive.transfer)
    if srq:
        models[Op.srq_stream] = drive.transfer
    board.register(cbm.dev, drive, models)
    return Adapter.open(
        raw=True, backend=FakeBackend(board.clock, [board]), clock=board.clock
    )


def stream_drive(media, cylinder=0, dev=9):
    """(adapter, opened Mfm1581) on the timed 1581 behind xumer."""
    cbm = simsrq.make(
        model="1581",
        dev=dev,
        firmware=12,
        disk=media,
        timeout_us=WATCHDOG_IDLE_S * 1e6,
    )
    place_head(cbm.drive, cylinder)
    mon = Monitor(adapter_for(cbm), dev, "1581")
    mon.start()
    drive = r1581.Mfm1581(mon, sleep=lambda s: None, spinup_s=0).open()
    if not drive.streaming:
        raise RuntimeError("the rig does not stream")
    return cbm, drive
