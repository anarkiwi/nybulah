import pytest

from nybulah.monitor import (
    BASE,
    CLOCK_HZ,
    WATCHDOG_IDLE_S,
    WATCHDOG_S,
    BusNotIdle,
    DriveUnresponsive,
    HandshakeTimeout,
    Monitor,
    answers,
    protocols,
    recover,
)
from nybulah.opencbm import IEC_DATA
from nybulah.sim import VIA1, Bus, HostGone, SimTimeout, make, reset
from nybulah.simx import adapter
from nybulah.simhost import SimCBM

TIMEOUT = CLOCK_HZ * WATCHDOG_S
IDLE = CLOCK_HZ * WATCHDOG_IDLE_S
ZP = bytes(range(0x11, 0x17))
VIA = (0x01, 0x42, 0x1234)
ACR, IFR, IER, T1L = VIA1 + 0xB, VIA1 + 0xD, VIA1 + 0xE, VIA1 + 6
PB_OUT = 0x1A


def via_state(d):
    """VIA1's (ACR, IER, T1 latch)."""
    return d.peek(ACR), d.peek(IER) & 0x7F, d.peek(T1L) | d.peek(T1L + 1) << 8


def armed(proto, model="1541", **kw):
    cbm = adapter(proto, model, device=10)
    d = cbm.drive
    d.write(0x30, ZP)
    acr, ier, latch = VIA
    d.write(T1L, latch.to_bytes(2, "little"))
    d.poke(ACR, acr)
    d.poke(IER, 0x80 | ier)
    mon = Monitor(cbm, 10, proto, **kw)
    mon.start()
    assert not d.peek(IER) & 0x40 and d.peek(ACR) & 0xC0 == 0x40
    return cbm, mon


def assert_returned(d):
    assert d.halted and d.peek(VIA1) & PB_OUT == 0
    assert d.read(0x30, len(ZP)) == ZP
    assert via_state(d) == VIA
    assert not d.peek(IFR) & 0x40


@pytest.mark.parametrize("proto", ["s1", "s2", "s3"])
@pytest.mark.parametrize(
    "op,after",
    [(lambda m: m.write(0x8000, b"abcd"), 2), (lambda m: m.read(0x8000, 4), 6)],
)
def test_host_vanishes_mid_byte(proto, op, after):
    cbm, mon = armed(proto)
    d = cbm.drive
    # burst X: a 5-byte command burst is atomic, so vanish in the data phase
    cbm.unplug(max(after, 6) if proto == "s3" else after)
    with pytest.raises(HostGone):
        op(mon)
    t0 = d.cycles
    cbm.settle()
    assert 0.9 * TIMEOUT <= d.cycles - t0 <= TIMEOUT + 200
    assert_returned(d)


@pytest.mark.parametrize("proto", ["s1", "s2", "s3"])
def test_progress_slower_than_timeout_survives(proto):
    cbm, mon = armed(proto)
    cbm.gap = int(0.7 * TIMEOUT)
    mon.write(0x8000, b"\x5a\xa5")
    cbm.gap = 0
    assert cbm.drive.cycles > 2 * TIMEOUT
    assert mon.read(0x8000, 2) == b"\x5a\xa5"
    mon.stop()
    cbm.settle()
    assert_returned(cbm.drive)


class Clock:
    """Host clock advanced by hand."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.mark.parametrize("proto", ["s1", "s2", "s3"])
def test_idle_window_between_commands(proto):
    clock = Clock()
    cbm, mon = armed(proto, clock=clock)
    d = cbm.drive
    mon.write(0x8000, b"\x42")
    t0 = d.cycles
    cbm.idle(int(0.98 * IDLE))
    assert not d.halted and mon.alive()
    cbm.settle()
    assert 0.99 * IDLE <= d.cycles - t0 <= IDLE + 200
    assert_returned(d)
    clock.t += 1.1 * WATCHDOG_IDLE_S
    assert mon.read(0x8000, 1) == b"\x42" and not d.halted
    mon.stop()
    cbm.settle()
    assert_returned(d)


def test_long_pause_restarts_live_monitor():
    clock = Clock()
    cbm, mon = armed("s1", clock=clock)
    uploads, upload = [], cbm.upload
    cbm.upload = lambda dev, addr, data: (uploads.append(addr), upload(dev, addr, data))
    mon.write(0x8000, b"\x17")
    clock.t += mon.idle_s + 0.01
    assert mon.read(0x8000, 1) == b"\x17" and uploads == [BASE]
    assert mon.running and not cbm.drive.halted


@pytest.mark.parametrize("proto", ["s2", "s3"])
def test_drive_left_inside_window_recovers(proto):
    cbm = adapter(proto, "1571", device=10)
    with pytest.raises(HandshakeTimeout, match="left the monitor") as e:
        with Monitor(cbm, 10, proto) as mon:
            reset(cbm.drive)
            mon.read(0x6000, 1)
    assert answers(e.value.recovered) and not mon.running
    assert cbm.bus.lines() == 0


@pytest.mark.parametrize("proto", ["s1", "s2", "s3"])
def test_stop_after_drive_exit_releases_host(proto):
    cbm, mon = armed(proto)
    reset(cbm.drive)
    mon.stop()
    assert cbm.bus.lines() == 0 and not mon.running


class StuckData:
    """A device holding DATA until RESET."""

    def __init__(self, cbm):
        self.bus, bus_reset = cbm.bus, cbm.reset
        self.bus.add_peer(self)

        def release():
            self.bus.peers.remove(self)
            bus_reset()

        cbm.reset = release

    @staticmethod
    def lines(_host):
        return IEC_DATA

    def srq_rise(self):
        """SRQ released by the host."""

    def atn_command(self, byte):
        """A command byte under ATN."""


def test_start_rejects_busy_bus_and_recovers():
    bus = Bus()
    cbm = SimCBM(make(unit=10), dev=10, bus=bus)
    StuckData(cbm)
    with pytest.raises(BusNotIdle, match="not idle") as e:
        with Monitor(cbm, 10, "s1", timeout=0.05):
            pass
    assert answers(e.value.recovered) and cbm.drive.halted


def test_recover_retries_reset():
    cbm = SimCBM(make(unit=10), dev=10, resets_to_boot=2)
    Monitor(cbm, 10, "s1").start()
    assert cbm.status(10).startswith("99")
    assert recover(cbm, 10, timeout=0.01).startswith("73,CBM DOS V2.6")
    wedged = SimCBM(make(unit=9), dev=9, resets_to_boot=3)
    Monitor(wedged, 9, "s1").start()
    with pytest.raises(DriveUnresponsive):
        recover(wedged, 9, timeout=0.01)


def test_answers():
    assert answers("00, OK,00,00") and not answers("99, DRIVER ERROR,00,00")
    assert not answers("") and not answers(None)


def test_protocols_and_unsupported():
    assert {"s1", "s2", "s3"} <= set(protocols())
    with pytest.raises(ValueError):
        Monitor(SimCBM(), 8, "s3")


def test_waiting_on_a_halted_drive_times_out():
    with pytest.raises(SimTimeout):
        SimCBM(make()).iec_wait(IEC_DATA, 1)
