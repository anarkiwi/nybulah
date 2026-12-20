"""Nybulah drive sessions over the xumer monitor protocol."""

import contextlib
from functools import cache
from pathlib import Path

from xumer import drivecode, monitor
from xumer.constants import Caps
from xumer.errors import XumerError
from xumer.stream import StreamResult

from .drivecode import MONITORS, entry, program_code
from .bus import DriveUnresponsive
from .link import BusError, DriveLost, WATCHDOG_IDLE_S


@cache
def programs(model):
    """The same manifest rows and bytes used by the stage 3 export."""
    rows = []
    for program in MONITORS:
        if program.model == model:
            data = program_code(program)
            rows.append(drivecode.program_from_bytes(entry(program, data), data))
    return drivecode.DriveCode(Path("nybulah.drivecode"), tuple(rows))


class Monitor:  # pylint: disable=too-many-instance-attributes
    """Watchdog and DOS zero-page lifetime for one xumer monitor session."""

    def __init__(self, adapter, dev, model):
        self.cbm, self.dev, self.model = adapter, dev, model
        self.session = monitor.Monitor(adapter, programs(model), dev, model)
        self.code = self.session.code.find(model, "monitor").data
        self.protocol = "s3" if model == "1541" else "s4"
        self.clock = adapter.clock.monotonic
        self.running = False
        self.holding = None
        self.touch()

    @property
    def fast(self):
        return self.session.mhz == 2

    @property
    def rejects(self):
        return self.session.retries

    @property
    def streaming(self):
        return self.protocol == "s4" and bool(self.cbm.caps & Caps.stream)

    def touch(self):
        self.last = self.clock()

    def start(self):
        self.session.start()
        self.running = True
        self.touch()
        return self

    def stop(self):
        if self.running:
            self.running = False
            self.session.stop()

    def recover(self):
        self.running = False
        try:
            self.cbm.reset_bus()
            return str(self.cbm.dos.status(self.dev))
        except XumerError as err:
            raise DriveUnresponsive(str(err)) from err

    def __enter__(self):
        try:
            return self.start()
        except XumerError as err:
            err.recovered = self.recover()
            raise

    def __exit__(self, kind, exc, tb):
        if isinstance(exc, (BusError, XumerError)) and not isinstance(exc, DriveLost):
            exc.recovered = self.recover()
        else:
            self.stop()

    def _lost(self, what, error):
        holder, self.holding = self.holding, None
        why = f"device {self.dev}: {what} while {holder} held DOS's zero page"
        try:
            status = self.recover()
        except DriveUnresponsive as err:
            raise DriveLost(f"{why}: {err}") from err
        lost = DriveLost(f"{why}: reset, drive status {status}")
        lost.recovered = status
        raise lost from error

    @contextlib.contextmanager
    def guard(self, what):
        if self.clock() - self.last > 0.9 * WATCHDOG_IDLE_S / self.session.mhz:
            if self.holding is not None:
                self._lost("idle watchdog", None)
            try:
                self.stop()
            except XumerError:
                self.recover()
            self.start()
        try:
            yield
        except XumerError as err:
            if self.holding is not None:
                self._lost(f"{what} failed ({err})", err)
            raise
        self.touch()

    def read(self, addr, size):
        with self.guard(f"R ${addr:04X}+{size}"):
            return self.session.read(addr, size)

    def write(self, addr, data):
        with self.guard(f"W ${addr:04X}+{len(data)}"):
            self.session.write(addr, data)

    def jsr(self, addr):
        with self.guard(f"J ${addr:04X}"):
            return self.session.call(addr)

    def set_fast(self, fast):
        if self.model != "1571":
            if fast != self.fast:
                raise ValueError(f"fixed clock on {self.model}")
            return
        with self.guard("clock switch"):
            self.session.set_clock(1 + int(fast))

    def capture(self, address, capacity, duration):
        """Capture the stream and drain the routine's response at the same clock."""
        with self.guard("stream"):
            run = self.session.stream(
                address, capacity, timeout=monitor.TRANSFER_S + duration
            )
            if not isinstance(run.result, StreamResult):
                raise XumerError(run.error or "missing stream terminal unit")
            return run.result, bytes(run.response)
