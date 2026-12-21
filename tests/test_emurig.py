"""xumer's host stack on vagrant-moses drives running their DOS ROMs (nybulah.emurig)."""

import contextlib
import struct

import numpy as np
import pytest
from vagrant_moses.images.sector import header_tracks
from xumer.constants import IEC, Lines, Op
from xumer.errors import XumerError, XumerTimeout

from nybulah import cli, mfmstream, r1581, rehearse
from nybulah.emurig import Rig
from nybulah.nibbler import DOS_TRACK, Nibbler
from nybulah.sim import VIA1
from nybulah.xhost import Monitor

UNIT = 10


@pytest.fixture(name="rig")
def rig_fixture(dos_roms):
    return Rig({UNIT: "1541"}, expanded=(UNIT,), roms=dos_roms)


@pytest.fixture(name="adapter")
def adapter_fixture(rig):
    with contextlib.closing(rig.adapter()) as adapter:
        yield adapter


def test_dos_reads_drive_memory(rig, adapter):
    assert str(adapter.dos.status(UNIT)).startswith("00")
    got = adapter.dos.read_memory(UNIT, 0xFE80, 300)
    assert got == bytes(rig.drives[UNIT].read(0xFE80, len(got)))
    adapter.dos.write_memory(UNIT, 0x8000, b"rehearsal", allow_io=True)
    assert adapter.dos.read_memory(UNIT, 0x8000, 9, allow_io=True) == b"rehearsal"
    assert bytes(rig.drives[UNIT].read(0x8000, 9)) == b"rehearsal"


def test_absent_device_and_raw_atn(adapter):
    with pytest.raises(XumerError):
        adapter.dos.status(11)
    adapter.iec.atn(bytes([0x20 + UNIT, 0x6F]), after="release")
    adapter.iec.open(UNIT, 15, b"UI")
    adapter.iec.close(UNIT, 15)
    assert adapter.lines() & (Lines.CLK | Lines.ATN) == Lines.CLK


def test_line_ops_drive_the_wires(rig, adapter):
    adapter.set_lines(assert_=Lines.CLK)
    assert rig.bus.out == int(Lines.CLK) and adapter.lines() & Lines.CLK
    with pytest.raises(XumerTimeout):
        adapter.wait_lines(Lines.SRQ, Lines.SRQ, timeout=0.01)
    assert rig.bus.out == 0
    adapter.set_lines(assert_=Lines.ATN)
    with pytest.raises(XumerError, match="bus_busy|0x21"):
        adapter.iec.talk(UNIT, 15)
    adapter.set_lines(release=Lines.ATN)


def test_bus_reset_brings_back_the_power_on_status(rig, adapter):
    t0 = rig.bus.t
    result = adapter.reset_bus()
    assert result.lines & (Lines.CLK | Lines.DATA) == 0
    assert rig.bus.t > t0 and adapter.dos.status(UNIT).code == 73


def test_monitor_round_trip_on_the_expansion(rig, adapter):
    data = np.random.default_rng(0).bytes(1024)
    with Monitor(adapter, UNIT, "1541") as mon:
        mon.write(0x8000, data)
        assert mon.read(0x8000, len(data)) == data
        assert bytes(rig.drives[UNIT].read(0x8000, len(data))) == data
    assert rig.active == UNIT and str(adapter.dos.status(UNIT)).startswith("00")


def test_timed_ops_without_drive_code_time_out(adapter):
    with pytest.raises(XumerTimeout):
        adapter.xb().open(timeout=0.1)


def test_traced_iec_ops_are_not_modelled(adapter):
    with pytest.raises(XumerError, match="not_supported|0x2"):
        adapter.bus_command(
            Op.iec_listen, params=bytes([UNIT, 15]), flags=1 << 7, in_len=64
        )


def test_listener_ready_uses_command_timeout(rig, adapter):
    """ATN hardware acknowledges even when the CPU cannot release DATA."""
    rig.drives[UNIT].halted = True
    snap = rig.snapshot()

    def elapsed(timeout):
        rig.restore(snap)
        with pytest.raises(XumerTimeout):
            adapter.iec.talk(UNIT, 15, timeout=timeout)
        return rig.bus.t - snap["t"]

    assert elapsed(0.2) - elapsed(0.1) == pytest.approx(100_000)


def test_snapshot_preserves_pending_reset_release(rig):
    rig.reset(IEC["reset_hold_ms"])
    assert rig.drives[UNIT].halted
    snap = rig.snapshot()
    release, unit = rig.bus.reset_state.events[0]
    assert unit == UNIT
    rig.bus.idle(release - rig.bus.t)
    assert not rig.drives[UNIT].halted
    rig.restore(snap)
    assert rig.drives[UNIT].halted
    rig.bus.idle(release - rig.bus.t)
    assert not rig.drives[UNIT].halted


def test_snapshot_restores_memory_and_time(rig, adapter):
    snap = rig.snapshot()
    adapter.dos.write_memory(UNIT, 0x0300, b"\x55" * 4)
    assert rig.bus.t > snap["t"]
    rig.restore(snap)
    assert rig.bus.t == snap["t"] and rig.clock.now == rig.due()
    assert bytes(rig.drives[UNIT].read(0x0300, 4)) != b"\x55" * 4


def test_memory_write_command_reaches_dos(rig, adapter):
    adapter.dos.command(UNIT, b"M-W" + struct.pack("<HB", 0x8100, 2) + b"ok")
    assert bytes(rig.drives[UNIT].read(0x8100, 2)) == b"ok"


def test_stream_overrun_with_dos_peers(dos_roms, monkeypatch):
    image = rehearse.random_image(".d81", 5)
    rig = Rig(
        {9: "1581", 8: "1571", 10: "1541"},
        {9: rehearse.medium(".d81", image)},
        roms=dos_roms,
    )
    sim = rig.transfers[9].sim
    stream = sim.srq2_stream
    peer = rig.drives[10]

    def overrun(size):
        peer.set_trace(True)
        raw = stream(size, packet_us=4096)
        access = peer.take_trace()["access"]
        peer.set_trace(False)
        reads = access[(access["addr"] == VIA1) & (access["write"] == 0)]
        assert np.any(reads["value"] & 0x80)
        return raw

    with contextlib.closing(rig.adapter()) as adapter:
        with (
            Monitor(adapter, 9, "1581") as mon,
            r1581.Mfm1581(mon, sleep=lambda _: None, spinup_s=0) as drive,
        ):
            drive.motor(True)
            monkeypatch.setattr(sim, "srq2_stream", overrun)
            got = drive.stream([mfmstream.entry(mfmstream.OP_READ_TRACK, 0)])
            assert got.adapter == "overrun" and got.diagnosis()["drive"] == "atn"
        for dev in (8, 10):
            assert adapter.dos.status(dev).code == 0


def test_atn_during_the_monitor_exit_reaches_dos(dos_roms):
    rig = Rig({8: "1571"}, roms=dos_roms)
    with contextlib.closing(rig.adapter()) as adapter:
        with Monitor(adapter, 8, "1571") as mon:
            mon.write(0x0300, b"\x60")
        assert str(adapter.dos.status(8)).startswith("00")


@pytest.mark.parametrize("model", ["1541", "1571"])
@pytest.mark.parametrize("track", [17, 18, 31])
def test_dos_reads_after_a_capture_closes(dos_roms, model, track):
    """DOS keeps its motor's state in RAM ($3E, $20) and starts the motor only for a
    drive $3E does not name: after a DOS read the nibbler opens on a running motor,
    and close puts the motor, LED and density bits back as it found them, so the next
    DOS read finds the disk turning."""
    image = rehearse.random_image(".d64", 5)
    disks = {8: rehearse.medium(".d64", image)}
    rig = Rig({8: model}, disks, expanded=(8,), roms=dos_roms)
    want = image.data[image.span(18)]
    with contextlib.closing(rig.adapter()) as adapter:
        assert bytes(adapter.dos.read_sector(8, 18, 0)) == want[0].tobytes()
        with (
            Monitor(adapter, 8, model) as mon,
            Nibbler(mon, model, spinup_s=0, sleep=lambda s: None) as nib,
        ):
            capture = nib.capture(2 * track)
            assert set(header_tracks(capture.bits())) == {track}
        assert rig.drives[8].read(DOS_TRACK, 1)[0] == track
        assert bytes(adapter.dos.read_sector(8, 18, 1)) == want[1].tobytes()


@pytest.mark.parametrize("dev,model", [(8, "1571"), (9, "1581"), (10, "1541")])
def test_idle_exit_to_dos_and_restart(dos_roms, dev, model, monkeypatch):
    rig = Rig({dev: model}, roms=dos_roms)
    adapter = rig.adapter()
    adapter.dos.models[dev] = model
    monkeypatch.setattr(adapter, "reset_bus", lambda: pytest.fail("unexpected reset"))
    report = cli.main(["watchdog", "--dev", str(dev)], adapter)
    assert report["after_idle"].startswith("00,")
    assert report["after_quit"].startswith("00,")
