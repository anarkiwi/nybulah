import struct

import pytest
from xsim import (
    BURST_MODES,
    check_round_trip,
    SPARE,
    ZP,
    assert_returned,
    rand,
    reference_sum,
    session,
    steady_cycles,
    trace,
)
from xumer.errors import XumerError

from nybulah import simx
from nybulah.fastx import CHUNK, PA_2MHZ, ChecksumError, XBLink, xsum
from nybulah.monitor import CLOCK_HZ, VIA1_ORA, WATCHDOG_S, Monitor

from nybulah.iec import IEC_CLOCK, IEC_DATA
from nybulah.sim import HostGone

MODELS = [("1541", 1.0, 0x8000), ("1571", 0.5, 0x6000)]
DEVICES = [(False, 9), (True, 8), (True, 9), (True, 10), (True, 11)]


@pytest.mark.parametrize("n", [0, 1, 255, 256, 1000])
def test_xsum_matches_6502_semantics(n):
    data = rand(n, n)
    assert xsum(data) == reference_sum(data)


@pytest.mark.parametrize("model,cyc,base", MODELS)
@pytest.mark.parametrize("peers", [0, 2])
@pytest.mark.parametrize("burst,dev", DEVICES)
def test_block_round_trip(model, cyc, base, peers, burst, dev):
    cbm, mon = session(model, cyc, peers, burst=burst, dev=dev)
    assert isinstance(mon.link, XBLink) is burst
    check_round_trip(cbm, mon, base, peers + dev)
    assert_returned(cbm)
    assert not cbm.bus.lines() & (IEC_DATA | IEC_CLOCK)


def test_reads_span_chunks():
    cbm, mon = session()
    data = rand(CHUNK + 17, 5)
    cbm.drive.write(0x8000, data)
    assert mon.read(0x8000, len(data)) == data


@pytest.mark.parametrize("model,cyc,base", MODELS)
def test_monitor_byte_commands(model, cyc, base):
    _, mon = session(model, cyc)
    mon.link.tx(b"W" + struct.pack("<HH", base, 3) + b"\x00\xff\x5a")
    mon.link.tx(b"R" + struct.pack("<HH", base, 3))
    assert mon.link.rx(3) == b"\x00\xff\x5a"


@pytest.mark.parametrize("model,cyc,base", MODELS)
def test_drive_schedule_matches_timing_table(model, cyc, base):
    cbm, mon = session(model, cyc)
    data = rand(8)
    cbm.drive.write(base, data)
    writes = [f[0] for f in trace(cbm, lambda: mon.read(base, 8)) if f[0][3:]]
    assert len(writes) >= 8
    for w in writes:
        assert w[:4] == list(simx.SEND_SCHEDULE[1:5])
        assert w[4] >= simx.SEND_SCHEDULE[5]
    reads = [f for f in trace(cbm, lambda: mon.write(base, data)) if not f[0][1:]]
    assert len(reads) >= len(data) + 12
    for ws, rs in reads:
        assert ws == [simx.RECV_SCHEDULE[1]]
        assert rs[:4] == list(simx.RECV_SCHEDULE[2:])


def test_block_throughput():
    cbm, mon = session()
    rd = steady_cycles(cbm, lambda n: mon.read(0x8000, n), 256)
    wr = steady_cycles(cbm, lambda n: mon.write(0x8000, bytes(n)), 256)
    assert 107 <= rd <= 109.5
    assert 120 <= wr <= 122.5


def skewed(cbm, mon, op, base, skew):
    data = rand(64, 7)
    cbm.drive.write(base, bytes(64))
    if op == "read":
        cbm.drive.write(base, data)
        mon.link.tx(mon.link.params(base, 64, mon.link.xread))
        cbm.skew = skew
        got = mon.link.rx(67)
        cbm.skew = 0.0
        return got[:64] == data
    mon.link.tx(mon.link.params(base, 64, mon.link.xwrite))
    cbm.skew = skew
    mon.link.tx(data)
    cbm.skew = 0.0
    mon.link.rx(3)
    return cbm.drive.read(base, 64) == data


@pytest.mark.parametrize("model,cyc,base", MODELS)
@pytest.mark.parametrize("op", ["read", "write"])
@pytest.mark.parametrize("seed", range(3))
def test_margins_hold_with_worst_rise_and_jitter(model, cyc, base, op, seed):
    t = simx.Timing(cyc=cyc)
    cbm, mon = session(model, cyc, seed=seed, read_jitter=t.v)
    margin = min(t.send_margin if op == "read" else t.recv_margin)
    for skew in (-0.95 * margin, 0.0, 0.95 * margin):
        assert skewed(cbm, mon, op, base, skew)


@pytest.mark.parametrize("model,cyc,base", MODELS)
@pytest.mark.parametrize("op", ["read", "write"])
def test_violating_margins_corrupts(model, cyc, base, op):
    t = simx.Timing(cyc=cyc)
    cbm, mon = session(model, cyc)
    margin = max(t.send_margin if op == "read" else t.recv_margin)
    beyond = margin + t.poll + 2 * t.v + t.rise
    assert skewed(cbm, mon, op, base, 0.0)
    assert not skewed(cbm, mon, op, base, beyond)
    assert not skewed(cbm, mon, op, base, -beyond)


@pytest.mark.parametrize("op", ["read", "write"])
@pytest.mark.parametrize("burst", BURST_MODES)
def test_corrupt_pair_is_retried(op, burst):
    cbm, mon = session(burst=burst)
    data = rand(100, 3)
    cbm.drive.write(0x8000, data)
    cbm.faults[cbm.ordinal + 20] = (2, IEC_DATA)
    if op == "read":
        assert mon.read(0x8000, 100) == data
    else:
        mon.write(0x8100, data)
        assert cbm.drive.read(0x8100, 100) == data
    assert mon.link.rejects == 1


@pytest.mark.parametrize("burst", BURST_MODES)
def test_persistent_corruption_raises(burst):
    _, mon = session(retries=1, burst=burst)
    read = mon.link.rx

    def flipped(n):
        got = read(n)
        return bytes([got[0] ^ (n > 3)]) + got[1:]

    mon.link.rx = flipped
    with pytest.raises(ChecksumError):
        mon.read(0x8000, 16)
    assert mon.link.rejects == 2


@pytest.mark.parametrize("burst", BURST_MODES)
def test_backpressure_and_slow_drive(burst):
    cbm, mon = session(slice_us=300.0, burst=burst)
    data = rand(200, 9)
    cbm.drive.write(0x8000, data)
    cbm.pause[cbm.ordinal + 70] = 5000.0
    assert mon.read(0x8000, 200) == data
    # Nested decrement loops keep the drive busy across adapter slices.
    loop = bytes([0xA0, 0x04, 0xA2, 0x00, 0xCA, 0xD0, 0xFD, 0x88, 0xD0, 0xF8, 0x60])
    mon.write(SPARE, loop)
    assert mon.jsr(SPARE)[1:] == (0, 0)
    assert cbm.retracts > 0


@pytest.mark.parametrize("burst", BURST_MODES)
def test_adapter_timeout_when_drive_gone(burst):
    cbm, mon = session(timeout_us=2_000.0, slice_us=500.0, burst=burst)
    speed = mon.link.speeds[False]
    mon.stop()
    cbm.settle()
    with pytest.raises(simx.XTimeout) as e:
        getattr(cbm, f"{speed}_read")(4)
    assert e.value.partial == b""
    with pytest.raises(simx.XTimeout):
        getattr(cbm, f"{speed}_write")(b"Q")
    assert not cbm.bus.host_lines


@pytest.mark.parametrize("op", ["read", "write"])
def test_host_vanishes_drive_times_out(op):
    cbm, mon = session()
    cbm.vanish_at = cbm.ordinal + 30
    with pytest.raises(HostGone):
        if op == "read":
            mon.link.tx(mon.link.params(0x8000, 200, mon.link.xread))
            mon.link.rx(203)
        else:
            mon.link.tx(mon.link.params(0x8000, 200, mon.link.xwrite))
            mon.link.tx(bytes(200))
    t0 = cbm.drive.cycles
    cbm.settle()
    assert cbm.drive.cycles - t0 <= CLOCK_HZ * WATCHDOG_S + 500
    assert_returned(cbm)


@pytest.mark.parametrize("burst", BURST_MODES)
def test_transport_error_is_recoverable(burst):
    cbm, mon = session(burst=burst)
    data = rand(150, 4)
    cbm.drive.write(0x8000, data)
    cbm.vanish_at = cbm.ordinal + 70
    with pytest.raises(HostGone):
        mon.read(0x8000, 150)
    mon.recover()
    mon.start()
    assert mon.read(0x8000, 150) == data


@pytest.mark.parametrize("burst", BURST_MODES)
def test_context_manager_recovers_on_error(burst):
    cbm, mon = session(burst=burst)
    mon.stop()
    cbm.drive.write(SPARE, b"\x60")
    with pytest.raises(XumerError) as e:
        with Monitor(cbm, 9, "s3") as m:
            cbm.vanish_at = cbm.ordinal + (6 if burst else 4)  # first reply byte
            m.jsr(SPARE)
    assert e.value.recovered.startswith("73,")
    assert cbm.drive.halted and not m.running


@pytest.mark.parametrize("burst", BURST_MODES)
def test_rejects_code_without_tag(burst):
    with pytest.raises(ValueError, match="tag"):
        Monitor(simx.make(burst=burst), 8, "s3", code=b"\x60")


def test_make_rejects_unknown_option():
    with pytest.raises(TypeError):
        simx.make(bogus=1)


def test_timing_report(capsys):
    simx.main(["--cyc", "1.0"])
    out = capsys.readouterr().out
    r = simx.report(1.0)
    assert str(r["sample_us"]) in out
    assert min(r["send_margin_us"] + r["recv_margin_us"]) > 3
    assert min(simx.report(0.5)["recv_margin_us"]) > 1
    assert simx.Timing().avr_cycles() == {
        "sample": [309, 485, 661, 837],
        "drive": [4, 252, 428, 604, 752],
    }
    assert simx.Timing(cyc=0.5).avr_cycles() == {
        "sample": [157, 245, 333, 421],
        "drive": [4, 120, 208, 296, 376],
    }
    assert (
        simx.encode(0xA5, simx.SEND_PAIRS)
        and simx.decode(simx.encode(0xA5, simx.RECV_PAIRS), simx.RECV_PAIRS) == 0xA5
    )
    assert IEC_CLOCK


@pytest.mark.parametrize("burst", BURST_MODES)
def test_1571_switches_to_2mhz_and_back(burst):
    cbm, mon = session("1571", 1.0, burst=burst)
    idle = mon.idle_s
    mon.set_fast(True)
    assert cbm.drive.hz == 2_000_000 and mon.idle_s == idle / 2
    data = rand(0x300, 7)
    mon.write(0x6000, data)
    assert mon.read(0x6000, len(data)) == data
    assert mon.link.rejects == 0
    mon.set_fast(True)
    mon.stop()
    cbm.settle()
    assert cbm.drive.hz == 1_000_000
    assert_returned(cbm)


def test_1571_session_keeps_dos_at_2mhz():
    cbm = simx.make("1571", 1.0, dev=9)
    cbm.drive.write(0x30, ZP)
    cbm.drive.poke(VIA1_ORA, cbm.drive.peek(VIA1_ORA) | PA_2MHZ)
    mon = Monitor(cbm, 9, "s3")
    idle = mon.idle_s
    mon.start()
    assert mon.link.fast and mon.idle_s == idle / 2
    data = rand(0x100, 3)
    mon.write(0x6000, data)
    assert mon.read(0x6000, len(data)) == data
    mon.set_fast(False)
    mon.stop()
    cbm.settle()
    assert cbm.drive.hz == 2_000_000 and mon.link.rejects == 0
    assert_returned(cbm)


@pytest.mark.parametrize("burst", BURST_MODES)
def test_2mhz_needs_the_2mhz_adapter_timing(burst):
    cbm, mon = session("1571", 1.0, burst=burst)
    mon.set_fast(True)
    speed = mon.link.speeds[False]
    mon.link.rx = getattr(cbm, f"{speed}_read")
    mon.link.tx = getattr(cbm, f"{speed}_write")
    mon.link.retries = 0
    with pytest.raises((ChecksumError, XumerError)):
        mon.write(0x6000, rand(64))
        mon.read(0x6000, 64)


def test_clock_switch_is_s3_only():
    cbm = simx.make("1571", 1.0, dev=9)
    mon = Monitor(cbm, 9, "s1")
    with pytest.raises(ValueError, match="cannot change the drive clock"):
        mon.set_fast(True)


def test_bench_counts_checksum_retries():
    from nybulah import bench

    cbm = simx.make("1541", 1.0, rise=1.0, dev=9)
    cbm.faults = {40: (0, IEC_DATA)}
    out = bench.run(cbm, 9, 0x8000, 64, 1, "s3")
    assert out["errors"] == 0 and out["rejects"] >= 1
