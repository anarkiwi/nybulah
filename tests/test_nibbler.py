import numpy as np
import pytest
from vagrant_moses.images.gcr import speed_zone, to_bits
from vagrant_moses.images.sector import SectorError, decode_track

from nybulah.nibbler import (
    NPAGES,
    ST_FULL,
    ST_KILLER,
    ST_NOSYNC,
    T2_HI_DELAY,
    Capture,
    Nibbler,
    SyncsNotLocated,
    ZP_SIZE,
    TrackError,
    unwrap,
)
from nybulah.sim import VIA1, VIA2, dos_call
from nybulah.simdisk import g64_media, log_bytes, media, track_cells, true_syncs
from nybulah.tss import t2_value

ZONE_TRACKS = (1, 18, 25, 31)
CPU_HZ = 1_000_000
STALL_SLICE = 1000
PCR2, PA_SIDE, PB_MOTOR = VIA2 + 12, 0x04, 0x04


def mech_log(drive):
    """The read chain's log since the trace was last taken."""
    return drive.take_trace()["mech"]


@pytest.mark.parametrize("model", ["1541", "1571"])
@pytest.mark.parametrize("track", ZONE_TRACKS)
def test_dos_capture_decodes(make_rig, g64, image, model, track):
    drive, nib = make_rig(model, g64_media(g64))
    drive.set_trace(True)
    cap = nib.capture(2 * track, start="now")
    pos, runs = true_syncs(mech_log(drive), cap.data)
    assert len(cap.data) == NPAGES * 256 and cap.status == 0 and cap.lost == 0
    assert (cap.positions == pos).all() and (np.abs(cap.sync_bits - runs) <= 1).all()
    assert cap.density == speed_zone(track) and not cap.overrun_risk
    assert cap.byte_cycles == pytest.approx(
        8 * CPU_HZ * 60 / (300 * len(to_bits(g64.tracks[2 * track].data))), rel=2e-3
    )
    dec = decode_track(cap.bits(), track, image.disk_id)
    assert (dec.errors == SectorError.OK).all()
    assert (dec.data == image.data[image.span(track)]).all()


def test_hidden_ones_complete_the_run(make_rig, g64):
    _, nib = make_rig("1541", g64_media(g64))
    cap = nib.capture(36, start="sync")
    assert cap.status == 0 and (cap.hidden == cap.sync_bits - cap.latched).all()
    bits = cap.bits()
    assert len(bits) == 8 * len(cap.data) + cap.hidden.sum() + 10
    cap = nib.capture(36, start="sync", timing="none")
    assert cap.tb is None and cap.ts is None and cap.timing == "none"
    with pytest.raises(SyncsNotLocated):
        _ = cap.positions
    with pytest.raises(ValueError):
        nib.capture(36, timing="later")


def test_index_start_and_period(make_rig, g64):
    drive, nib = make_rig("1571", g64_media(g64, rpm=297.0))
    drive.set_trace(True)
    cap = nib.capture(36, start="index")
    assert cap.rpm == pytest.approx(297.0, rel=1e-4)
    stream, times = log_bytes(mech_log(drive))
    t0 = times[stream.find(cap.data.tobytes())]
    rev = 60.0 * CPU_HZ / 297.0
    assert 0 <= t0 % rev < 0.03 * rev


def test_model_gates(make_rig):
    _, nib = make_rig("1541")
    with pytest.raises(ValueError):
        nib.capture(36, start="index")
    with pytest.raises(ValueError):
        nib.capture(36, side=1)
    with pytest.raises(ValueError):
        nib.capture(36, start="later")
    with pytest.raises(ValueError):
        nib.capture(90)
    with pytest.raises(ValueError):
        Nibbler(None, "1581")


def test_side_select_reads_the_other_head(make_rig, g64):
    disk = g64_media(g64)
    disk.tracks.update(g64_media(g64, side=1).tracks)
    disk.tracks[(1, 36)].cells[:] = 0
    drive, nib = make_rig("1571", disk)
    assert nib.capture(36, side=1, start="sync").status & ST_NOSYNC
    assert drive.peek(VIA1 + 1) & PA_SIDE
    assert nib.capture(36, side=0, start="sync").status == 0


def test_1541_locates_from_dos_track_without_bumping(make_rig):
    drive, nib = make_rig("1541")
    nib.capture(36, start="now")
    assert drive.halftrack == 36 == nib.halftrack and drive.bumps == 0
    nib.seek(71)
    assert drive.halftrack == 71


def test_headers_override_dos_track(make_rig, g64):
    drive, nib = make_rig("1541", g64_media(g64))
    drive.poke(0x22, 10)
    assert nib.locate() == 36 and drive.bumps == 0


def test_bump_needs_opt_in(make_rig):
    drive, nib = make_rig("1541")
    drive.poke(0x22, 0)
    with pytest.raises(TrackError, match="allow_bump"):
        nib.capture(36)
    nib.allow_bump = True
    nib.capture(36)
    assert drive.bumps > 0 and drive.halftrack == 36
    nib.bump()
    assert drive.halftrack == 2 == nib.halftrack


def test_write_then_capture(make_rig):
    drive, nib = make_rig("1541")
    payload = np.random.default_rng(3).integers(0, 256, 300, dtype=np.uint8)
    track = b"\x55" * 64 + b"\xff" * 5 + b"\x52" + payload.tobytes() + b"\x55" * 64
    nib.write_track(10, track, density=3, pad=0x55)
    assert drive.underruns <= 1 and not drive.writing
    cap = nib.capture(10, density=3, start="sync")
    assert b"\x52" + payload.tobytes() in cap.data.tobytes()
    with pytest.raises(ValueError):
        nib.write_track(10, b"\x00" * 100)


def stall_while_writing(drive, mon, budget=50_000_000):
    """Make the monitor's calls stop the spindle motor once the head writes."""

    def stalling(addr):
        dos_call(drive, addr)
        end = drive.cycles + budget
        while not drive.halted and not drive.writing and drive.cycles < end:
            drive.run(STALL_SLICE)
        drive.poke(VIA2, drive.peek(VIA2) & ~PB_MOTOR)
        while not drive.halted and drive.cycles < end:
            drive.run(STALL_SLICE)
        assert drive.halted
        return drive.a, drive.x, drive.y

    mon.jsr = stalling


def test_write_times_out_safely(make_rig):
    drive, nib = make_rig("1541")
    nib.seek(10)
    stall_while_writing(drive, nib.mon)
    with pytest.raises(TrackError, match="stopped"):
        nib.write_track(10, b"\x55" * 256)
    assert not drive.writing and drive.peek(PCR2) & 0x0E == 0x0C


def test_write_protect(make_rig):
    before = np.random.default_rng(4).integers(0, 2, 61538, np.uint8)
    drive, nib = make_rig("1541", media({36: before}, write_protect=True))
    with pytest.raises(TrackError, match="protected"):
        nib.write_track(36, b"\x00" * 256)
    assert (track_cells(drive, 36) == before).all()


@pytest.mark.xfail(
    reason="vagrant-moses: a 1571 whose index sensor never sees the hole",
    strict=True,
)
def test_index_write_needs_index(make_rig):
    _, nib = make_rig("1571")
    nib.write_track(36, b"\x55" * 256, start="index")
    _, nib = make_rig("1571", media(index=False))
    with pytest.raises(TrackError, match="index"):
        nib.write_track(36, b"\x55" * 256, start="index")


def test_killer_and_crowded_syncs(make_rig):
    crowded = np.tile(to_bits(np.frombuffer(b"\x55\x55\xff\xff", np.uint8)), 1923)
    disk = media({36: np.ones(61538, np.uint8), 38: crowded})
    drive, nib = make_rig("1541", disk)
    cap = nib.capture(36, start="now")
    assert cap.status & ST_KILLER and len(cap.data) < NPAGES * 256
    drive.set_trace(True)
    cap = nib.capture(38, start="sync")
    assert cap.status & ST_FULL
    pos, runs = true_syncs(mech_log(drive), cap.data)
    lo, hi = cap.sync_bounds
    assert (cap.positions == pos).all() and (lo <= runs).all()
    assert ((hi < 0) | (runs <= hi)).all() and (hi[-10:] == -1).all()
    tight = (hi >= 0) & (hi - lo <= 2)
    assert (
        tight.sum() > len(hi) // 20 and (np.abs(cap.sync_bits - runs)[tight] <= 1).all()
    )


def test_capture_record_round_trip(make_rig, g64, tmp_path):
    _, nib = make_rig("1571", g64_media(g64))
    cap = nib.capture(36, start="index")
    cap.save(tmp_path / "c.npz")
    back = Capture.load(tmp_path / "c.npz")
    assert (back.bits() == cap.bits()).all()
    assert back.rpm == cap.rpm and back.start == "index" and back.model == "1571"


def test_close_restores_state(make_rig):
    drive, nib = make_rig("1571")
    nib.close()
    drive.poke(VIA1 + 1, 0x20)
    zp = drive.read(0x60, ZP_SIZE)
    pcr = drive.peek(PCR2)
    nib.open()
    assert not drive.peek(VIA1 + 1) & 0x20
    nib.capture(36)
    nib.close()
    nib.close()
    assert drive.read(0x60, ZP_SIZE) == zp and drive.peek(PCR2) == pcr
    ora = drive.peek(VIA1 + 1) & drive.peek(VIA1 + 3)
    assert ora & 0xFE == 0x20 and not drive.peek(VIA2) & PB_MOTOR


def test_timer_helpers():
    assert t2_value(3, 0x11, T2_HI_DELAY) == 0x1203
    assert t2_value(4, 0x11, T2_HI_DELAY) == 0x1104
    assert unwrap(0x1000, 0x0F00, 0x100) == 0x100
    assert unwrap(0x1000, 0x0F00, 0x10100) == 0x10100


@pytest.mark.parametrize("proto", ["s1", "s3"])
def test_capture_through_monitor_transport(g64, image, proto):
    from nybulah.monitor import Monitor
    from nybulah.sim import make
    from nybulah.simhost import SimCBM
    from nybulah.simx import make as make_x

    if proto == "s1":
        cbm = SimCBM(make(disk=g64_media(g64), unit=10), dev=10)
    else:
        cbm = make_x("1541", dev=10, timeout_us=5e6, disk=g64_media(g64))
    zp = cbm.drive.read(0x60, ZP_SIZE)
    with (
        Monitor(cbm, 10, proto) as mon,
        Nibbler(
            mon, "1541", stepms=1, settle_ms=1, spinup_s=0, sleep=lambda s: None
        ) as nib,
    ):
        cap = nib.capture(36, start="sync")
    dec = decode_track(cap.bits(), 18, image.disk_id)
    assert (dec.data == image.data[image.span(18)]).all()
    cbm.settle()
    assert cbm.drive.read(0x60, ZP_SIZE) == zp and cbm.responsive(10)


def test_untimed_capture_refuses_a_bit_stream(make_rig, g64, image, tmp_path):
    """Bytes with unlocated syncs must not pass for a sync-less stream: decoding
    them used to report a formatted track as headerless."""
    _, nib = make_rig("1571", g64_media(g64))
    timed = nib.capture(6, start="sync", timing="syncs")
    assert (decode_track(timed, 3, image.disk_id).errors == SectorError.OK).all()
    untimed = nib.capture(6, start="sync", timing="none")
    for use in (untimed.bits, lambda: decode_track(untimed, 3)):
        with pytest.raises(SyncsNotLocated, match="timing='syncs'"):
            use()
    untimed.save(tmp_path / "none.npz")
    with pytest.raises(SyncsNotLocated):
        Capture.load(tmp_path / "none.npz").bits()


def test_nosyncs_capture_is_one_stream(make_rig):
    cells = 8 * 6000
    noise = (np.random.default_rng(3).random(cells) < 0.5).astype(np.uint8)
    noise[np.arange(cells) % 7 == 0] = 0
    _, nib = make_rig("1541", media({36: noise}))
    nib.halftrack = 36
    cap = nib.capture(36, density=2, timing="nosyncs")
    assert cap.positions.size == 0 and len(cap.bits()) == 8 * cap.valid_bytes
