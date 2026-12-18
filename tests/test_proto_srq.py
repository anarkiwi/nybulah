"""SRQ fast serial (s4, firmware v11) on a timed 1571 with the firmware's adapter model."""

import struct
import warnings

import numpy as np
import pytest
from xsim import vanish_mid_block, ZP, rand

from nybulah import bench, simsrq, simx
from nybulah.fastx import ChecksumError, SrqLink, XBLink, xsum
from nybulah.monitor import CLOCK_HZ, WATCHDOG_S, Monitor
from nybulah.opencbm import IEC_CLOCK, IEC_DATA, IEC_SRQ
from nybulah.sim import CIA_1581 as CIA
from nybulah.sim import PA_2MHZ, PA_FSDIR, VIA1, reset
from nybulah.simsrq import CIA_FLAG_MAX, SRQ_GMAX, SRQ_GMIN, SRQ_LAST, SRQ_RLOOP, SRQ_U
from nybulah.simsrq import SRQ_SEND, SrqTiming

BASE = 0x6000
CRA_START, CRA_LOAD, ICR_SP = 0x01, 0x10, 0x08
DOS_CIA = {"latch": 6, "cra": CRA_START, "mask": ICR_SP}
CLOCKS = [False, True]
SRQ_LOW = 0x08
NEEDS_DELAY = pytest.mark.xfail(
    reason="vagrant-moses: a 6526 SDR start delay (cycles before the first underflow)",
    raises=TypeError,
    strict=True,
)


def delayed(delay):
    """make keywords for a 6526 start delay, none for 0."""
    return {"delay": delay} if delay else {}


def latch(d):
    """Timer A's latch, through a forced load with the timer stopped; CRA kept."""
    cra = d.peek(CIA + 14)
    d.poke(CIA + 14, CRA_LOAD)
    value = d.peek(CIA + 4) | d.peek(CIA + 5) << 8
    d.poke(CIA + 14, cra)
    return value


def session(fast=False, peers=0, seed=0, rise=1.0, **kw):
    """Started s4 Monitor on a timed 1571 (DOS CIA state) at device 9."""
    retries = kw.pop("retries", 3)
    cbm = simsrq.make(1.0, rise=rise, peers=peers, dev=9, seed=seed, **kw)
    d = cbm.drive
    d.write(0x30, ZP)
    d.poke(CIA + 4, DOS_CIA["latch"])
    d.poke(CIA + 5, 0)
    d.poke(CIA + 13, 0x80 | DOS_CIA["mask"])
    d.poke(CIA + 14, DOS_CIA["cra"])
    mon = Monitor(cbm, 9, "s4")
    mon.link.retries = retries
    mon.start()
    if fast:
        mon.set_fast(True)
    return cbm, mon


def assert_returned(cbm):
    """Back in DOS: lines released, zero page, CIA and port A as DOS left them."""
    d = cbm.drive
    assert d.halted and not any(d.drive_lines.values())
    assert d.read(0x30, len(ZP)) == ZP
    assert not d.peek(CIA + 13) & ICR_SP and not d.peek(VIA1 + 1) & (PA_FSDIR | PA_2MHZ)
    assert not cbm.bus.lines() & (IEC_SRQ | IEC_DATA | IEC_CLOCK)
    assert (latch(d), d.peek(CIA + 14)) == (DOS_CIA["latch"], DOS_CIA["cra"])


def f_of(fast):
    return 8 if fast else 16


@pytest.mark.parametrize("fast", CLOCKS)
@pytest.mark.parametrize("peers", [0, 2])
@pytest.mark.parametrize("delay", [0, pytest.param(3, marks=NEEDS_DELAY)])
def test_round_trip_with_idle_peers(fast, peers, delay):
    cbm, mon = session(fast, peers, **delayed(delay))
    assert isinstance(mon.link, SrqLink)
    data = rand(0x1A5, peers + delay)
    mon.write(BASE + 0xF3, data)
    assert cbm.drive.read(BASE + 0xF3, len(data)) == data
    assert mon.read(BASE + 0xF3, len(data)) == data
    assert mon.read(BASE, 0) == b"" and mon.link.rejects == cbm.retracts == 0
    mon.write(0x0300, bytes([0xA9, 0x12, 0xA2, 0x34, 0xA0, 0x56, 0x60]))
    assert mon.jsr(0x0300) == (0x12, 0x34, 0x56)
    mon.stop()
    cbm.settle()
    assert_returned(cbm)


@pytest.mark.parametrize("n", [1, 31, 32, 33, 63, 64, 65, 200])
def test_bank_boundary_sizes(n):
    cbm, mon = session(True)
    data, before = rand(n, n), cbm.bursts
    mon.write(BASE + 64, data)
    assert mon.read(BASE + 64, n) == data
    assert cbm.bursts - before == 2 * (2 + -(-n // 64))


def traced(cbm, run):
    """The drive's trace (accesses and bus lines) over run."""
    d = cbm.drive
    d.set_trace(True)
    d.take_trace()
    run()
    out = d.take_trace()
    d.set_trace(False)
    return out


def cia_log(cbm, run):
    """[(op, reg, cycle)] of the CIA accesses during run."""
    acc = traced(cbm, run)["access"]
    acc = acc[(acc["addr"] & 0xFFF0 == CIA) & ~acc["dummy"].astype(bool)]
    return [
        ("w" if w else "r", int(a) & 0xF, int(c))
        for a, w, c in zip(acc["addr"], acc["write"], acc["cycle"])
    ]


def byte_starts(lines):
    """Cycles of the first SRQ fall of each byte the drive's shifter sends (its falls
    2 * SRQ_U apart) in a lines trace taken without rise time."""
    low = (lines["low"] & SRQ_LOW) != 0
    falls = lines["cycle"][1:][low[1:] & ~low[:-1]].astype(np.int64)
    step = np.diff(falls) == 2 * SRQ_U
    first = step & ~np.concatenate(([False], step[:-1]))
    return falls[:-1][first].tolist()


@pytest.mark.parametrize("fast", CLOCKS)
def test_drive_loops_match_timing_constants(fast):
    cbm, mon = session(fast, rise=0.0)
    cbm.drive.write(BASE, rand(64))
    starts = byte_starts(traced(cbm, lambda: mon.read(BASE, 64))["lines"])
    cbm, mon = session(fast)
    gaps = {b - a - SRQ_LAST for a, b in zip(starts[5:], starts[6:-3])}
    assert SRQ_GMIN <= min(gaps) and max(gaps) <= SRQ_GMAX
    sdr = [c for op, reg, c in cia_log(cbm, lambda: mon.read(BASE, 64)) if reg == 12]
    assert {b - a for a, b in zip(sdr[5:], sdr[6:-3])} == {SRQ_SEND}
    log = cia_log(cbm, lambda: mon.write(BASE, rand(64)))
    hits = [i for i, (op, reg, _) in enumerate(log) if (op, reg) == ("r", 12)]
    assert {log[i][2] - log[i - 1][2] for i in hits} == {7}
    nxt = {log[i + 1][2] - log[i - 1][2] for i in hits[:-1]}
    assert {d for d in nxt if d < 2 * SRQ_RLOOP} == {SRQ_RLOOP}  # within bursts


@pytest.mark.parametrize("fast", CLOCKS)
def test_block_throughput(fast):
    cbm, mon = session(fast)
    t = SrqTiming(f_of(fast))
    cyc = 0.5 if fast else 1.0

    def per_byte(op):
        start = cbm.drive.cycles
        op(512)
        a = cbm.drive.cycles - start
        start = cbm.drive.cycles
        op(1024)
        return (cbm.drive.cycles - start - a) / 512 * cyc

    rd = per_byte(lambda n: mon.read(BASE, n))
    wr = per_byte(lambda n: mon.write(BASE, bytes(n)))
    assert SRQ_SEND * cyc <= rd <= SRQ_SEND * cyc * 1.1
    assert t.period / 16 <= wr <= t.period / 16 * 1.1


@pytest.mark.parametrize(
    "delay",
    [0]
    + [pytest.param(d, marks=NEEDS_DELAY) for d in range(1, CIA_FLAG_MAX - SRQ_LAST)],
)
def test_send_period_covers_every_cia_delay_the_hardware_allows(delay):
    """Flags up to CIA_FLAG_MAX cycles after a write (start delay plus phase) leave
    the shifter idle at the next write, so bytes never run together."""
    cbm, mon = session(True, **delayed(delay))
    data = rand(256, delay)
    cbm.drive.write(BASE, data)
    assert mon.read(BASE, 256) == data and mon.link.rejects == 0


@NEEDS_DELAY
def test_send_period_too_short_for_the_cia_is_caught():
    """A shifter still busy at the next write runs bytes together; the check fails."""
    with pytest.raises(ChecksumError):
        session(True, delay=SRQ_SEND - SRQ_LAST + 1)


@pytest.mark.parametrize(
    "delay", [0] + [pytest.param(d, marks=NEEDS_DELAY) for d in (3, 8)]
)
def test_cia_probe_finds_the_flag(delay):
    """drive/ciaprobe.s: the flag shows one underflow after the start delay plus the
    eight bits, at either timer phase."""
    cbm = simx.make("1571", rise=1.0, dev=9, **delayed(delay))
    d = cbm.drive
    before = (d.peek(CIA + 14), latch(d))
    mon = Monitor(cbm, 9, "s3")
    mon.start()
    out = bench.cia_flag(mon)
    mon.stop()
    cbm.settle()
    assert (d.peek(CIA + 14), latch(d)) == before
    flag = SRQ_LAST + delay + np.array([1, 2])
    assert sorted(out["first"]) == flag.tolist()
    for phase, row in enumerate(out["table"]):
        assert row == [
            int(out["k0"] + k >= out["first"][phase]) for k in range(len(row))
        ]


@pytest.mark.parametrize("fast", CLOCKS)
def test_sweep_fits_the_drive_bound_rate(fast):
    """On the adapter's clock, the per-byte slope is the send period plus the burst
    overhead and the intercept the per-block command and reply."""
    cbm, mon = session(fast)
    cyc = 0.5 if fast else 1.0
    out = bench.sweep(mon, BASE, (256, 512, 1024), 1, lambda: cbm.now * 1e-6)
    assert SRQ_SEND * cyc < out["per_byte_us"] < (SRQ_SEND + 3) * cyc
    assert out["per_block_us"] > 0 and out["residual_us"] < SRQ_SEND * cyc


def skewed(cbm, mon, op, skew=0.0, ppm=0.0, data_skew=0.0):
    """Whether a 64-byte block survives the adapter offsets (no retry)."""
    data, link = rand(64, 7), mon.link
    cbm.drive.write(BASE, bytes(64))
    cmd = (b"R" if op == "read" else b"W") + struct.pack("<HH", BASE, 64)
    if op == "read":
        cbm.drive.write(BASE, data)
    link.send(cmd)
    cbm.skew, cbm.ppm, cbm.data_skew = skew, ppm, data_skew
    try:
        if op == "read":
            got = link.rx(64)
        else:
            link.tx(data)
    except simx.XError:
        return False
    finally:
        cbm.skew = cbm.ppm = cbm.data_skew = 0.0
    link.rx(3)
    return (got if op == "read" else cbm.drive.read(BASE, 64)) == data


def write_skews(t):
    """DATA-against-SRQ slack (set-up, hold) in us."""
    return t.write_slack()[:2]


@pytest.mark.parametrize("fast", CLOCKS)
@pytest.mark.parametrize("seed", range(3))
def test_read_margins_hold_with_worst_rise_and_jitter(fast, seed):
    t = SrqTiming(f_of(fast))
    low = t.margin()[0]
    cbm, mon = session(fast, seed=seed, read_jitter=t.f / 32)
    for skew in (-0.95 * low, 0.0, 0.95 * low):
        assert skewed(cbm, mon, "read", skew)


@pytest.mark.parametrize("fast", CLOCKS)
@pytest.mark.parametrize("seed", range(3))
def test_write_margins_hold_with_worst_rise_and_jitter(fast, seed):
    setup, hold = write_skews(SrqTiming(f_of(fast)))
    cbm, mon = session(fast, seed=seed, read_jitter=f_of(fast) / 32)
    for skew in (0.95 * setup, 0.0, -0.95 * hold):
        assert skewed(cbm, mon, "write", data_skew=skew)


@pytest.mark.parametrize("fast", CLOCKS)
@pytest.mark.parametrize(
    "op,side", [("read", 1), ("read", -1), ("write", 1), ("write", -1)]
)
def test_violating_margins_corrupts(fast, op, side):
    t = SrqTiming(f_of(fast))
    cbm, mon = session(fast)
    assert skewed(cbm, mon, op)
    rise, cyc = t.rise / 16, t.f / 16
    if op == "read":
        beyond = max(max(p) for p in t.read_slack()) + (t.poll + t.rise) / 16 + cyc
        assert not skewed(cbm, mon, op, side * beyond)
    else:
        slack = write_skews(t)[side < 0]
        assert not skewed(cbm, mon, op, data_skew=side * (slack + 2 * rise + cyc))


@pytest.mark.parametrize("fast", CLOCKS)
def test_crystal_drift(fast):
    t = SrqTiming(f_of(fast))
    assert min(t.margin(200)) > 0
    cbm, mon = session(fast, read_jitter=t.f / 32)
    for ppm in (-200.0, 200.0):
        assert skewed(cbm, mon, "read", ppm=ppm)
        assert skewed(cbm, mon, "write", ppm=ppm)
    beyond = max(max(p) for p in t.read_slack()) + (t.poll + t.rise + t.f) / 16
    assert not skewed(cbm, mon, "read", ppm=beyond / (t.sample[-1] / 16) * 1e6)


@pytest.mark.parametrize("op", ["read", "write"])
def test_corrupt_bit_is_retried(op):
    cbm, mon = session(True)
    data = rand(100, 3)
    cbm.drive.write(BASE, data)
    cbm.faults[cbm.ordinal + 5 + 20] = (2, IEC_DATA)
    if op == "read":
        assert mon.read(BASE, 100) == data
    else:
        mon.write(BASE + 0x100, data)
        assert cbm.drive.read(BASE + 0x100, 100) == data
    assert mon.link.rejects == 1


def test_check_is_xsum_over_command_and_data():
    cmd, data = b"R\0\x60\x04\0", rand(4)
    assert SrqLink.check(cmd, sent=data) == xsum(cmd + data) == SrqLink.check(cmd, data)
    assert XBLink.check(cmd, sent=data) != xsum(cmd + data)


@pytest.mark.parametrize("op", [b"R", b"W"])
def test_host_vanishes_drive_times_out(op):
    cbm, mon = session(True)
    partial, cycles = vanish_mid_block(cbm, mon, op, BASE)
    assert len(partial) == 2 * simx.XB_BURST
    assert cycles <= CLOCK_HZ * WATCHDOG_S + 500
    assert cbm.drive.hz == 1_000_000
    assert_returned(cbm)


@pytest.mark.parametrize("fast", CLOCKS)
def test_host_stops_mid_burst_drive_leaves(fast, monkeypatch):
    cbm, mon = session(fast)
    full = SrqTiming.changes
    monkeypatch.setattr(
        SrqTiming, "changes", lambda self, b, flip: full(self, b, flip)[:99]
    )
    mon.link.send(b"W" + struct.pack("<HH", BASE, 64))
    t0 = cbm.drive.cycles
    mon.link.tx(bytes(64))
    cbm.drive_host(0, cbm.now)  # adapter loses power mid-byte
    cbm.settle()
    assert cbm.drive.cycles - t0 < 300 * SRQ_RLOOP
    assert_returned(cbm)


@pytest.mark.parametrize("op", ["read", "write"])
def test_drive_vanishes(op):
    cbm, mon = session(True, timeout_us=2_000.0, slice_us=500.0)
    d = cbm.drive
    d.write(BASE, rand(200))
    run_until, dies = d.run_until, []

    def dying(*args):
        out = run_until(*args)
        if not dies and d.cycles >= cycle:
            dies.append(reset(d))
        return out

    d.run_until = dying
    cycle = d.cycles + 1500 * 4
    with pytest.raises(simx.XError) as e:
        if op == "read":
            mon.link.send(b"R" + struct.pack("<HH", BASE, 200))
            mon.link.rx(200)
        else:
            mon.link.send(b"W" + struct.pack("<HH", BASE, 200))
            mon.link.tx(bytes(200))
            mon.link.rx(3)
    assert dies and (0 < len(e.value.partial) < 200 or op == "write")
    assert not cbm.bus.host_lines
    settled = max(cbm.now, d.now_us) + d.rise_us
    assert not cbm.level(settled) & (IEC_SRQ | IEC_DATA)


def test_refused_on_a_1541():
    cbm = simx.make("1541", dev=9, firmware=11)
    cbm.supports = lambda p: True
    with pytest.raises(ValueError, match="needs a 1571"):
        Monitor(cbm, 9, "s4")


def test_older_firmware_falls_back_to_burst_x():
    cbm = simsrq.make(dev=9, firmware=10)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mon = Monitor(cbm, 9, "s4")
    assert mon.protocol == "s3" and isinstance(mon.link, XBLink)
    assert "firmware v11" in str(w[0].message)


def test_timing_report(capsys):
    simsrq.main(["--f", "8"])
    r = simsrq.report(8)
    assert str(r["sample"]) in capsys.readouterr().out
    assert SrqTiming(8).sample == (21, 53, 85, 117, 149, 181, 213, 245)
    assert (SrqTiming(8).start, SrqTiming(8).bit, SrqTiming(8).low) == (273, 50, 21)
    assert SrqTiming(16).sample[0] == 37 and SrqTiming(16).start == 541
    assert (SrqTiming(16).bit, SrqTiming(16).low) == (83, 33)
    assert min(r["margin_200ppm_us"]) > 0.3
    assert not simsrq.SrqTiming().changes(b"")
