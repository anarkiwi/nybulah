"""Burst transfers as host programs against the Python reference (adapterref): the same
bytes, adapter codes and drive memory, host times within one adapter clock."""

import numpy as np
import pytest
from adapterref import install
from test_proto_srq import init_dos
from test_r1581 import mfm_media, sectors
from xsim import rand
from vagrant_moses.iec import LINES
from vagrant_moses.images.sector import SectorError, decode_track
from xumer.constants import Lines
from xumer.errors import TransferError, XumerTimeout
from xumer.monitor import COMMAND, MonitorError, OP_R, OP_W, RETRIES

from nybulah import adapterprog as prog
from nybulah import r1581, simx, simsrq
from nybulah import stream as fmt
from nybulah.nibbler import Nibbler
from nybulah.simdisk import g64_media
from nybulah.simmodel import adapter_for, stream_drive
from nybulah.xhost import Monitor
from nybulah.iec import IEC_CLOCK, IEC_DATA, IEC_SRQ
from nybulah.sim import reset
from nybulah.simsrq import USB_PACKET_US, UsbIn

CLOCK_US = 1 / 16


def test_native_line_masks():
    assert {line.name.lower(): int(line) for line in Lines} == {
        name: 1 << bit for name, bit in LINES.items()
    }


def same(native, ref):
    """The two adapters stand alike: host time, counters and the lines they hold."""
    assert abs(native.now - ref.now) <= CLOCK_US
    assert (native.ordinal, native.count) == (ref.ordinal, ref.count)
    assert native.bus.host_lines == ref.bus.host_lines


def faults(cbm, seed, n=3, span=200, lines=(IEC_DATA, IEC_CLOCK)):
    """n random (pair, line) faults among the next span byte ordinals."""
    rng = np.random.default_rng(seed)
    for at in rng.choice(span, n, replace=False):
        cbm.faults[cbm.ordinal + int(at)] = (
            int(rng.integers(4)),
            lines[rng.integers(len(lines))],
        )


def outcome(op):
    """op's result, or its exception's type and partial bytes."""
    try:
        return op()
    except (TransferError, XumerTimeout, MonitorError) as e:
        return type(e).__name__, getattr(e, "partial", None)


def round_trip(pair, mon_of, base, seed, n=300):
    """Write and read back n random bytes over both: each pair alike, the reads too."""
    data = rand(n, seed)
    got = []
    for cbm in pair:
        mon = mon_of(cbm)
        wrote = outcome(lambda mon=mon: mon.write(base, data))
        read = outcome(lambda mon=mon: mon.read(base, n))
        got.append((wrote, cbm.drive.read(base, n), read, mon.rejects))
    assert got[0] == got[1]
    same(*pair)
    return got[0], data


def session(model, fast=False, **kw):
    factory = simx.make if model == "1541" else simsrq.make
    cbm = factory(model=model, dev=9, rise=1.0, **kw)
    if model == "1571":
        init_dos(cbm.drive)
    mon = Monitor(adapter_for(cbm), cbm.dev, model)
    mon.start()
    if fast:
        mon.set_fast(True)
    return cbm, mon


def both(make):
    """A native adapter and one on the reference, built alike: (pair, the handle make
    gave with each, a Monitor or an Mfm1581)."""
    native, handle = make()
    ref, ref_handle = make()
    install(ref)
    handles = {id(native): handle, id(ref): ref_handle}
    return (native, ref), lambda cbm: handles[id(cbm)]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("ppm", [0.0, -170.0, 170.0])
def test_xb_on_a_1541_matches_the_reference(seed, ppm):
    pair, mon_of = both(lambda: session("1541", seed=seed))
    for cbm in pair:
        faults(cbm, seed)
        cbm.ppm, cbm.skew = ppm, 0.3 * (seed - 1)
    (_, wrote, read, _), data = round_trip(pair, mon_of, 0x8000 + 17 * seed, seed)
    assert wrote == data == read


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_srq_on_a_1571_matches_the_reference(fast, seed):
    pair, mon_of = both(lambda: session("1571", fast, seed=seed))
    for cbm in pair:
        faults(cbm, seed, lines=(IEC_DATA,))
        cbm.ppm, cbm.skew = 150.0 * (seed - 1), 0.2 * (1 - seed)
        cbm.data_skew = 0.2 * (seed - 1)
    (_, wrote, read, _), data = round_trip(pair, mon_of, 0x6000 + 31 * seed, seed)
    assert wrote == data == read


@pytest.mark.parametrize("seed", range(2))
def test_margins_broken_fail_alike(seed):
    """Past the write hold slack the checks fail; both adapters fail the same way."""
    pair, mon_of = both(lambda: session("1571", True, seed=seed))

    def skew_payload(cbm):
        write = cbm.srq_write

        def send(data, clocks):
            # Preserve command framing so only the payload check can fail.
            timing = simsrq.SrqTiming(clocks)
            hold = timing.write_slack()[1]
            beyond = hold + (2 * timing.rise + timing.f) * CLOCK_US
            cbm.data_skew = 0 if len(data) == COMMAND.size else -beyond
            write(data, clocks)

        cbm.srq_write = send

    for cbm in pair:
        skew_payload(cbm)
    ((wrote, _), memory, read, rejects), data = round_trip(
        pair, mon_of, 0x6000, seed, 100
    )
    assert wrote == "MonitorError" and rejects == RETRIES + 1
    assert read == memory != data


@pytest.mark.parametrize("skew", [-6.0, -3.5, 2.5, 4.5])
def test_skews_past_the_margins_match_the_reference(skew):
    """Samples clamped to the detection and write frames overlapping their neighbours."""
    pair, mon_of = both(lambda: session("1571", True))
    got = []
    for cbm in pair:
        host = mon_of(cbm).session
        link = host.link
        cbm.drive.write(0x6000, rand(64, 3))
        host.send_command(0x6000, 64, OP_R)
        cbm.skew = skew
        got.append(outcome(lambda link=link: link.read(64, timeout=2)))
        cbm.skew = 0.0
        cbm.settle()
    assert got[0] == got[1] != rand(64, 3)
    same(*pair)


@pytest.mark.parametrize("lag", [-4.0, -2.5, 3.0])
def test_data_skews_past_the_margins_match_the_reference(lag):
    pair, mon_of = both(lambda: session("1571", True))
    got = []
    for cbm in pair:
        host = mon_of(cbm).session
        link = host.link
        host.send_command(0x6100, 64, OP_W)
        cbm.data_skew = lag
        link.write(rand(64, 4), timeout=2)
        cbm.data_skew = 0.0
        got.append((host.response(), cbm.drive.read(0x6100, 64)))
    assert got[0] == got[1] and got[0][1] != rand(64, 4)
    same(*pair)


@pytest.mark.parametrize("slice_us", [60.0, 80.0, 100.0, 120.0, 150.0, 200.0])
def test_slices_pauses_and_gaps_match_the_reference(slice_us):
    pair, mon_of = both(lambda: session("1541", slice_us=slice_us))
    for cbm in pair:
        cbm.pause = {cbm.ordinal + 5: 300.0, cbm.ordinal + 70: 120.0}
        cbm.gap = 50
    (_, wrote, read, _), data = round_trip(pair, mon_of, 0x8000, 4, 140)
    assert wrote == data == read and pair[0].retracts > 0


def test_a_drive_gone_times_out_alike():
    pair, mon_of = both(lambda: session("1541", timeout_us=900.0, slice_us=200.0))
    for cbm in pair:
        reset(cbm.drive)
        with pytest.raises(XumerTimeout):
            mon_of(cbm).session.link.write(b"\x01\x02", timeout=2)
    same(*pair)
    assert pair[0].retracts == pair[1].retracts > 2


def test_a_missing_srq_byte_fails_alike():
    pair, mon_of = both(lambda: session("1571", True))
    partial = []
    for cbm in pair:
        host = mon_of(cbm).session
        host.send_command(0x6000, 20, OP_R)
        with pytest.raises((TransferError, XumerTimeout)) as e:
            host.link.read(64, timeout=2)
        partial.append(e.value.partial)
    assert partial[0] == partial[1] and len(partial[0]) == 20
    same(*pair)


@pytest.fixture(name="media", scope="module")
def media_fixture():
    return mfm_media(sectors=sectors)


def rig_1581(media):
    cbm, drive = stream_drive(media, cylinder=20)
    drive.motor(True)
    drive.home(20)
    drive.seek(20)
    drive.side(0)
    return cbm, drive


@pytest.mark.parametrize("packet_us", [USB_PACKET_US, 900.0])
def test_srq_and_the_stream_on_a_1581_match_the_reference(media, packet_us):
    pair, drives = both(lambda: rig_1581(media))
    raw = []
    for cbm in pair:
        cbm.faults[cbm.ordinal + 5 + 20] = (2, IEC_DATA)  # a data byte of the write
        cbm.ppm = -120.0
        drv, seen = drives(cbm), recording(cbm, packet_us)
        drv.mon.write(r1581.BUFFER, rand(700, 2))
        raw.append((drv.mon.read(r1581.BUFFER, 700), drv.read_track(1).meta, seen))
    assert raw[0] == raw[1]
    assert raw[0][0] == rand(700, 2) and drives(pair[0]).mon.rejects == 1
    assert raw[0][1]["adapter"] == ("done" if packet_us < 100 else "overrun")
    same(*pair)


def recording(cbm, packet_us):
    """The outputs of cbm's streams, each draining one packet per packet_us."""
    stream, seen = cbm.srq2_stream, []

    def recorded(size):
        seen.append(stream(size, packet_us=packet_us))
        return seen[-1]

    cbm.srq2_stream = recorded
    return seen


def test_fault_on_a_line_without_a_bit_is_refused_for_writes():
    cbm, _ = session("1571", True)
    cbm.faults[cbm.ordinal] = (0, IEC_SRQ)
    with pytest.raises(ValueError, match="no byte bit"):
        cbm.srq2_write(b"\x55")
    assert prog.flips({3: (1, IEC_CLOCK)}, 3, ((7, None), (6, None))) == 0
    assert prog.flips({3: (1, IEC_CLOCK)}, 3, ((1, 3), (5, 7))) == 1 << 7


class Untimed:
    """A time no comparison may use."""

    def __gt__(self, other):
        raise AssertionError("a byte off a bank edge needed its time")

    __lt__ = __ge__ = __le__ = __gt__


@pytest.mark.parametrize("seed", range(4))
def test_usb_bytes_ahead_of_an_edge_need_no_time(seed):
    """Every byte UsbIn.ahead lets through before its last neither ends nor starts a
    bank nor is truncated, whatever the bytes; the last may."""
    rng = np.random.default_rng(seed)
    usb, t, codes = UsbIn(700, 40.0), 0.0, []
    while not codes:
        n = usb.ahead(0.0)
        assert n >= 1
        for i in range(n):
            t += 20.0
            b, meta = int(rng.choice([0, 0x55, 0xFF])), bool(rng.random() < 0.3)
            code = usb.put(t if i == n - 1 else Untimed(), b, meta)
            assert code is None or i == n - 1
            codes += [code] if code is not None else []
    assert codes == [fmt.A_TRUNCATED]


@pytest.mark.parametrize("seed", range(4))
def test_usb_bytes_a_gap_apart_never_overrun(seed):
    """With a packet in 16 gaps, bytes at least a gap apart go through, each call to
    the last ahead lets through, until one is truncated."""
    rng = np.random.default_rng(seed)
    gap = 2.0 + rng.random()
    usb, t, codes, calls = UsbIn(700, 16 * gap - 1e-9), 0.0, [], 0
    while not codes:
        n, calls = usb.ahead(gap), calls + 1
        for i in range(n):
            t += gap * (1 + float(rng.choice([0.0, 0.0, 0.5])))
            b, meta = int(rng.choice([0, 0x55, 0xFF])), bool(rng.random() < 0.3)
            code = usb.put(t, b, meta)
            assert code is None or i == n - 1
            codes += [code] if code is not None else []
    assert codes == [fmt.A_TRUNCATED] and calls < 6


def test_a_schedule_refuses_a_first_byte_past_its_frame():
    sched = prog.Schedule(100, ((0, (1, 0)),), ((0, (1, 0)),), ((150, (1, 0)),))
    with pytest.raises(ValueError, match="past its frame"):
        _ = sched.head


@pytest.mark.parametrize("model", ["1541", "1571", "1581"])
def test_monitor_stops_and_restarts_after_reset(model):
    cbm, mon = session(model, model == "1571")
    with mon.cbm as adapter:
        mon.stop()
        cbm.settle()
        assert cbm.drive.halted
        adapter.reset_bus()
        mon.start()
        assert mon.read(0x500, 16) == cbm.drive.read(0x500, 16)
        mon.stop()


def test_1571_nibbler_stream_through_xumer(g64):
    _, mon = session("1571", disk=g64_media(g64), halftrack=36, streaming=True)
    with mon.cbm:
        with Nibbler(mon, "1571", spinup_s=0, sleep=lambda _: None) as nib:
            cap = nib.stream(36)
        mon.stop()
        assert cap.stream_status == {"adapter": "done", "drive": "done"}
        assert (decode_track(cap.bits(), 18).errors == SectorError.OK).all()
        assert not mon.fast
