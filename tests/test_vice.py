"""This tree's drive code on VICE's true drive emulation (real DOS ROMs, 6502, CIA,
VIA, WD177x) through the binary monitor; skipped unless NYBULAH_VICE_IMAGE names the
Dockerfile's test-vice image. NYBULAH_VICE_WORKDIR: where disks go, else tmp_path."""

import os
import pathlib
import shutil
import tempfile

import numpy as np
import pytest
from vagrant_moses.images import d71, d81, mfm
from vagrant_moses.images.mfmcap import ST_CRC
from vice_driver.vice import Vice, memspace

from nybulah import mfmstream as ms
from nybulah import r1581, vice
from nybulah import vicebench as vb
from nybulah.analysis.mfm import ST_LOST, ST_RNF, plan_track
from nybulah.monitor import drivecode
from nybulah.nibbler import CODE_BASE, PREP, RESULT, SEEK_CODE, ZP

IMAGE = os.environ.get(vice.IMAGE_ENV)
WORKDIR_ENV = "NYBULAH_VICE_WORKDIR"

pytestmark = [
    pytest.mark.vice,
    pytest.mark.skipif(not IMAGE, reason=f"{vice.IMAGE_ENV} names no VICE image"),
]

SCRATCH = 0x0600
TIMER_B = vice.CIA1581 + 6
CYL = 39
INDEX_REPEATS = 24


@pytest.fixture(name="image", scope="module")
def image_fixture():
    return vb.random_d81(3)


@pytest.fixture(name="workdir")
def workdir_fixture(tmp_path):
    """A directory Docker can bind: under NYBULAH_VICE_WORKDIR when set."""
    base = os.environ.get(WORKDIR_ENV)
    if base is None:
        yield tmp_path
        return
    path = pathlib.Path(tempfile.mkdtemp(dir=base))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def side_sectors(image, cylinder, side):
    return image.data[d81.side_rows(cylinder, side)].reshape(mfm.SECTORS, -1)


def test_drive_memspace_calls_and_cycles(image, workdir):
    """Memory, registers, calls, checkpoints, cycles and history on the drive CPU."""
    with vb.Bench(image, workdir, image=IMAGE) as b:
        v, mon = b.vice, b.mon
        assert v.mon.vice_info()[:2] >= (3, 5)
        mon.write(SCRATCH + 0x80, bytes(range(32)))
        assert mon.read(SCRATCH + 0x80, 32) == bytes(range(32))
        # clc; adc #$10; inx; dey; rts
        mon.write(SCRATCH, bytes([0x18, 0x69, 0x10, 0xE8, 0x88, 0x60]))
        # VICE does not check the instruction it resumes at: count the inx
        cp = v.mon.checkpoint_set(SCRATCH + 3, memspace=vb.SPACE).checknum
        assert mon.jsr(SCRATCH, a=1, x=2, y=3) == (0x11, 3, 2)
        assert v.mon.checkpoint_get(cp).hit_count == 1
        v.mon.checkpoint_delete(cp)
        history = mon.history()
        ran = history["pc"][(history["pc"] >= SCRATCH) & (history["pc"] < SCRATCH + 6)]
        assert ran.tolist() == [
            SCRATCH,
            SCRATCH + 1,
            SCRATCH + 3,
            SCRATCH + 4,
            SCRATCH + 5,
        ]
        c0, timer_b = v.clock(vb.SPACE), mon.read(TIMER_B, 2)
        mon.run_cycles(100_000)
        assert v.clock(vb.SPACE) - c0 >= 100_000
        assert mon.read(TIMER_B, 2) != timer_b


def test_1581_index_periods(image, workdir):
    """Every index period is one revolution: the wraps come from timer B itself, so
    none is lost to an ICR read racing its underflow, whatever the phase."""
    with vb.Bench(image, workdir, image=IMAGE) as b:
        b.drive.motor(True)
        periods = np.array([b.drive.index_period() for _ in range(INDEX_REPEATS)])
    assert np.all(np.abs(periods - r1581.NOMINAL_US) < r1581.NOMINAL_US // 100)


def test_1581_reads_match_d81(image, workdir):
    """Restore, Seek, Read Address and Read Sector of both sides against the D81."""
    with vb.Bench(image, workdir, image=IMAGE) as b:
        b.place(CYL, 0)
        assert abs(b.drive.period_us - r1581.NOMINAL_US) < r1581.NOMINAL_US // 100
        trace = b.drive.home_trace
        assert trace["result"] == 0 and trace["settled_t0"]
        assert b.mon.read(vb.WD_STATUS + 1, 1)[0] == CYL
        for side in (0, 1):
            b.drive.side(side)
            ident = b.drive.read_id()
            assert (ident["c"], ident["h"], ident["crc_ok"]) == (CYL, side, True)
            want = side_sectors(image, CYL, side)
            for r in range(1, mfm.SECTORS + 1):
                data, status = b.drive.read_sector(CYL, r)
                assert not status & (ST_RNF | ST_CRC | ST_LOST)
                assert np.array_equal(data, want[r - 1])


def test_1581_write_track_lands_in_d81(image, workdir):
    """Write Track of a standard layout with constant sectors; the D81 VICE writes
    back holds them and nothing else changed."""
    cyl, side = 12, 1
    fill = np.repeat(np.arange(1, mfm.SECTORS + 1, dtype=np.uint8), mfm.SECTOR_BYTES)
    fill = fill.reshape(mfm.SECTORS, -1)
    plan = plan_track(mfm.standard_layout(cyl, side, fill))
    assert not plan.writes
    b = vb.Bench(image, workdir, image=IMAGE)
    try:
        b.place(cyl, side)
        status = b.drive.write_track(plan.image)
        assert not status & (r1581.ST_WP | ST_LOST)
        for r in range(1, mfm.SECTORS + 1):
            assert np.array_equal(b.drive.read_sector(cyl, r)[0], fill[r - 1])
        back = b.image()
    finally:
        b.close()
    rows = d81.side_rows(cyl, side)
    assert np.array_equal(back.data[rows].reshape(fill.shape), fill)
    rest = np.setdiff1d(np.arange(d81.D81_SECTORS), rows)
    assert np.array_equal(back.data[rest], image.data[rest])


def test_1581_writes_report(workdir):
    """Write Track (pattern, layout) then Write Sector with both marks, every data
    byte served within its byte time; the D81 VICE writes back holds the sectors."""
    report = vb.writes(workdir, cylinder=CYL, side=0, seed=5, image=IMAGE)
    assert report["pattern"]["ok"] and report["layout"]["ok"] and report["d81_rest_ok"]
    for case in (report["sectors_deleted_1"], report["sectors_deleted_0"]):
        assert not case["lost_data"], case["last_commands"]
        assert case["written"] == mfm.SECTORS and case["data_ok"] and case["marks_ok"]
    assert report["d81_side_ok"]


KEEP_PASSES, W0_PASS = 256, 51  # drive/mfmstream.s


def test_1581_read_track_streams_to_c128(workdir):
    """mfmstream_1581 Read Track, two revolutions, to the emulated C128's fast serial
    port with a 1571 and a 1541 on the bus, called with the zero page the monitor's J
    leaves: the parsed stream ends cleanly, every sector matches the D81, and the
    first KEEP waits a full count of passes after START."""
    report = vb.stream(
        workdir,
        cylinder=CYL,
        side=1,
        revolutions=2,
        head_writes=2,
        seed=7,
        peers=True,
        image=IMAGE,
    )
    assert report["first_keep_cycles"] >= (KEEP_PASSES - 1) * W0_PASS
    assert report["returned"]["a"] == "$40"
    assert (report["adapter"], report["drive_end"]) == ("done", "done")
    assert [c["bytes"] for c in report["commands"]] == [mfm.TRACK_BYTES] * 2
    assert report["sectors_ok"] == [mfm.SECTORS] * 2
    assert report["metadata_head"][0] == "$04"
    assert any("SDR   $04" in line for line in report["head"])


def test_1581_stream_stamps_every_wrap(workdir):
    """mfmstream_1581 stamps a run of index edges, then Read Track twice: every index
    period and every revolution's span is one revolution, with no wrap lost to an ICR
    read racing timer B's underflow, whatever the phase."""
    report = vb.stream(
        workdir,
        cylinder=CYL,
        side=1,
        revolutions=2,
        index_waits=ms.REP_MAX,
        seed=11,
        image=IMAGE,
    )
    assert (report["adapter"], report["drive_end"]) == ("done", "done")
    assert report["sectors_ok"] == [mfm.SECTORS] * 2
    periods = np.diff(report["index_us"])
    spans = [c["t_end_us"] - c["t_first_us"] for c in report["commands"]]
    assert len(periods) == ms.REP_MAX - 1
    for got in (periods, spans):
        assert np.all(
            np.abs(np.asarray(got) - r1581.NOMINAL_US) < r1581.NOMINAL_US // 100
        )


def test_1571_via_registers_match_cpu(workdir):
    """On a 1571 the CPU's VIA reads equal the monitor's peeks; a call returns
    with the stack pointer at $00; cycles at 1 MHz."""
    path = workdir / "disk.d71"
    path.write_bytes(d71.write_d71(d71.D71(np.zeros((d71.D71_SECTORS, 256)))))
    with Vice({8: ("1571", str(path))}, image=IMAGE) as v:
        mon = vice.DriveMonitor(v, 8, model="1571").start()
        # lda $1c02; ldx $1802; ldy $1c03; rts
        mon.write(
            SCRATCH, bytes([0xAD, 0x02, 0x1C, 0xAE, 0x02, 0x18, 0xAC, 0x03, 0x1C])
        )
        mon.write(SCRATCH + 9, bytes([0x60]))
        a, x, y = mon.jsr(SCRATCH)
        assert (a, x, y) == (
            mon.read(0x1C02, 1)[0],
            mon.read(0x1802, 1)[0],
            mon.read(0x1C03, 1)[0],
        )
        space = memspace(8)
        v.set_registers(space, sp=0)
        mon.jsr(SCRATCH)
        assert v.registers(space)["SP"] == 0
        c0 = v.clock(space)
        mon.sleep(0.05)
        assert v.clock(space) - c0 >= 50_000


def test_1571_prep_takes_type_i_status(workdir):
    """prep (seek_1571) ends a stray type II command on VICE's WD1770: a force
    interrupt, then a Seek to the track register's own value, both seen through."""
    path = workdir / "disk.d71"
    path.write_bytes(d71.write_d71(d71.D71(np.zeros((d71.D71_SECTORS, 256)))))
    with Vice({8: ("1571", str(path))}, image=IMAGE) as v:
        mon = vice.DriveMonitor(v, 8, model="1571").start()
        mon.write(CODE_BASE, drivecode(SEEK_CODE))
        mon.write(ZP, bytes([0x0C, 0, 0, 1, 1]))
        mon.poke(0x2001, 0x11)
        mon.poke(0x2003, 0x22)
        mon.poke(0x2000, 0x80)
        mon.write(SCRATCH + 1, bytes([0xAD, 0x00, 0x20, 0x60]))  # lda $2000; rts
        mon.sleep(0.001)
        assert mon.jsr(SCRATCH + 1)[0] & 1
        assert mon.jsr(PREP)[0] == 0
        wdst = mon.read(ZP + RESULT["wdst"], 1)[0]
        regs = mon.read(0x2000, 4)
        assert not wdst & 1 and not regs[0] & 1
        assert regs[1] == regs[3] == 0x11
