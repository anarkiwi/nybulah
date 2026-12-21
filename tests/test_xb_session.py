"""1541 monitor round trips and recovery over XB."""

import pytest
from xsim import (
    check_round_trip,
    SPARE,
    assert_returned,
    rand,
    session,
)
from xumer.errors import XumerError

from nybulah import simx
from nybulah.fastx import ChecksumError, XBLink
from nybulah.monitor import Monitor

from nybulah.iec import IEC_CLOCK, IEC_DATA
from nybulah.sim import HostGone


@pytest.mark.parametrize("peers", [0, 2])
@pytest.mark.parametrize("dev", [8, 9, 10, 11])
def test_block_round_trip(peers, dev):
    cbm, mon = session(peers=peers, dev=dev)
    assert isinstance(mon.link, XBLink)
    check_round_trip(cbm, mon, 0x8000, peers + dev)
    assert_returned(cbm)
    assert not cbm.bus.lines() & (IEC_DATA | IEC_CLOCK)


def test_reads_span_chunks():
    cbm, mon = session()
    mon.link.chunk = 0x200
    data = rand(mon.link.chunk + 17, 5)
    cbm.drive.write(0x8000, data)
    assert mon.read(0x8000, len(data)) == data


@pytest.mark.parametrize("op", ["read", "write"])
def test_corrupt_pair_is_retried(op):
    cbm, mon = session()
    data = rand(100, 3)
    cbm.drive.write(0x8000, data)
    cbm.faults[cbm.ordinal + 20] = (2, IEC_DATA)
    if op == "read":
        assert mon.read(0x8000, 100) == data
    else:
        mon.write(0x8100, data)
        assert cbm.drive.read(0x8100, 100) == data
    assert mon.link.rejects == 1


def test_persistent_corruption_raises():
    _, mon = session(retries=1)
    read = mon.link.rx

    def flipped(n):
        got = read(n)
        return bytes([got[0] ^ (n > 3)]) + got[1:]

    mon.link.rx = flipped
    with pytest.raises(ChecksumError):
        mon.read(0x8000, 16)
    assert mon.link.rejects == 2


def test_backpressure_and_slow_drive():
    cbm, mon = session(slice_us=300.0)
    data = rand(200, 9)
    cbm.drive.write(0x8000, data)
    cbm.pause[cbm.ordinal + 70] = 5000.0
    assert mon.read(0x8000, 200) == data
    # Nested decrement loops keep the drive busy across adapter slices.
    loop = bytes([0xA0, 0x04, 0xA2, 0x00, 0xCA, 0xD0, 0xFD, 0x88, 0xD0, 0xF8, 0x60])
    mon.write(SPARE, loop)
    assert mon.jsr(SPARE)[1:] == (0, 0)
    assert cbm.retracts > 0


def test_adapter_timeout_when_drive_gone():
    cbm, mon = session(timeout_us=2_000.0, slice_us=500.0)
    speed = mon.link.speeds[False]
    mon.stop()
    cbm.settle()
    with pytest.raises(simx.XTimeout) as e:
        getattr(cbm, f"{speed}_read")(4)
    assert e.value.partial == b""
    with pytest.raises(simx.XTimeout):
        getattr(cbm, f"{speed}_write")(b"Q")
    assert not cbm.bus.host_lines


def test_transport_error_is_recoverable():
    cbm, mon = session()
    data = rand(150, 4)
    cbm.drive.write(0x8000, data)
    cbm.vanish_at = cbm.ordinal + 70
    with pytest.raises(HostGone):
        mon.read(0x8000, 150)
    mon.recover()
    mon.start()
    assert mon.read(0x8000, 150) == data


def test_context_manager_recovers_on_error():
    cbm, mon = session()
    mon.stop()
    cbm.drive.write(SPARE, b"\x60")
    with pytest.raises(XumerError) as e:
        with Monitor(cbm, 9, "s3") as m:
            cbm.vanish_at = cbm.ordinal + 6  # first reply byte
            m.jsr(SPARE)
    assert e.value.recovered.startswith("73,")
    assert cbm.drive.halted and not m.running


def test_rejects_code_without_tag():
    with pytest.raises(ValueError, match="tag"):
        Monitor(simx.make(), 8, "s3", code=b"\x60")


def test_make_rejects_unknown_option():
    with pytest.raises(TypeError):
        simx.make(bogus=1)


def test_bench_counts_checksum_retries():
    from nybulah import bench

    cbm = simx.make("1541", 1.0, rise=1.0, dev=9)
    cbm.faults = {40: (0, IEC_DATA)}
    out = bench.run(cbm, 9, 0x8000, 64, 1, "s3")
    assert out["errors"] == 0 and out["rejects"] >= 1
