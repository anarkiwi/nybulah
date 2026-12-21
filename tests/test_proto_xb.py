"""1541 XB timing and alignment."""

import struct

import pytest
from xumer.monitor import block_check
from xsim import (
    assert_returned,
    rand,
    reference_sum,
    session,
    steady_cycles,
    trace,
    vanish_mid_block,
)

from nybulah import simx
from nybulah.fastx import XB_CHUNK
from nybulah.monitor import CLOCK_HZ, WATCHDOG_S

BASE = 0x8000


@pytest.mark.parametrize("n", [0, 1, 255, 256, 1000])
def test_xbsum_matches_6502_semantics(n):
    cmd, data = rand(5, n + 1), rand(n, n)
    assert block_check(cmd, data, sent_by_xb=True) == reference_sum(cmd, data)
    assert block_check(cmd + data) == reference_sum(cmd + data, b"")


def test_bursts_align_to_addresses_and_chunks():
    cbm, mon = session()
    mon.link.chunk = 0x200
    data = rand(0x500, 5)
    cbm.drive.write(0x8000, data)
    before = cbm.bursts
    assert mon.read(0x8003, 0x400) == data[3:0x403]
    # per chunk: command, 61-byte head, 7 full bursts, 3-byte tail, reply
    assert cbm.bursts - before == 2 * (1 + 1 + 7 + 1 + 1)
    mon.write(0x8000 + 63, data[:130])
    assert cbm.drive.read(0x8000 + 63, 130) == data[:130]
    assert XB_CHUNK == 0x2000


def test_drive_schedule_matches_timing_table():
    cbm, mon = session()
    n = 5
    cbm.drive.write(BASE, rand(n))
    sends = [f[0] for f in trace(cbm, lambda: mon.read(BASE, n)) if len(f[0]) > 4]
    assert len(sends) == 1
    want = [w + i * simx.XB_SEND_PERIOD for i in range(n) for w in simx.XB_SEND[:4]] + [
        simx.XB_SEND[4] + (n - 1) * simx.XB_SEND_PERIOD
    ]
    assert sends[0] == want
    recvs = [f for f in trace(cbm, lambda: mon.write(BASE, rand(n))) if f[1]]
    assert len(recvs) == 2  # command and data, both 5 bytes, then go polls
    for ws, rs in recvs:
        assert ws == [simx.XB_RECV[0]]
        assert rs[: 4 * n] == [
            r + i * simx.XB_RECV_PERIOD for i in range(n) for r in simx.XB_RECV[1:]
        ]


def test_block_throughput():
    cbm, mon = session()
    rd = steady_cycles(cbm, lambda n: mon.read(BASE, n), 512)
    wr = steady_cycles(cbm, lambda n: mon.write(BASE, bytes(n)), 512)
    assert simx.XB_SEND_PERIOD <= rd <= simx.XB_SEND_PERIOD + 3
    assert simx.XB_RECV_PERIOD <= wr <= simx.XB_RECV_PERIOD + 3


def skewed(cbm, mon, op, skew, ppm=0.0):
    data = rand(simx.XB_BURST, 7)
    link = mon.link
    cbm.drive.write(BASE, bytes(len(data)))
    if op == "read":
        cbm.drive.write(BASE, data)
        link.send(b"R" + struct.pack("<HH", BASE, len(data)))
        cbm.skew, cbm.ppm = skew, ppm
        got = link.rx(len(data))
        cbm.skew = cbm.ppm = 0.0
        link.rx(3)
        return got == data
    link.send(b"W" + struct.pack("<HH", BASE, len(data)))
    cbm.skew, cbm.ppm = skew, ppm
    link.tx(data)
    cbm.skew = cbm.ppm = 0.0
    link.rx(3)
    return cbm.drive.read(BASE, len(data)) == data


def margins(op):
    """Burst timing and the smallest and largest finite slack (us) for op."""
    t = simx.BurstTiming()
    slack = [x for p in (t.send_slack() if op == "read" else t.recv_slack()) for x in p]
    return t, min(slack), max(x for x in slack if x < float("inf"))


@pytest.mark.parametrize("op", ["read", "write"])
@pytest.mark.parametrize("seed", range(3))
def test_margins_hold_with_worst_rise_and_jitter(op, seed):
    t, low, _ = margins(op)
    cbm, mon = session(seed=seed, read_jitter=t.v)
    for skew in (-0.95 * low, 0.0, 0.95 * low):
        assert skewed(cbm, mon, op, skew)


@pytest.mark.parametrize("op", ["read", "write"])
def test_violating_margins_corrupts(op):
    t, _, high = margins(op)
    cbm, mon = session()
    beyond = high + (t.poll + t.rise) / 16 + 2 * t.v
    assert skewed(cbm, mon, op, 0.0)
    assert not skewed(cbm, mon, op, beyond)
    assert not skewed(cbm, mon, op, -beyond)


@pytest.mark.parametrize("op", ["read", "write"])
def test_crystal_drift(op):
    t, _, high = margins(op)
    assert min(t.margin(200)) > 0
    cbm, mon = session(read_jitter=t.v)
    for ppm in (-200.0, 200.0):
        assert skewed(cbm, mon, op, 0.0, ppm)
    n = simx.XB_BURST - 1
    last = t.sample[3] + n * t.send_period if op == "read" else t.change[5]
    last += 0 if op == "read" else n * t.recv_period
    beyond = high + (t.poll + t.rise) / 16 + 2 * t.v
    assert not skewed(cbm, mon, op, 0.0, beyond / (last / 16) * 1e6)


@pytest.mark.parametrize("op", [b"R", b"W"])
def test_host_vanishes_drive_times_out(op):
    cbm, mon = session()
    partial, cycles = vanish_mid_block(cbm, mon, op, 0x8000)
    assert len(partial) == 2 * simx.XB_BURST
    assert cycles <= CLOCK_HZ * WATCHDOG_S + 500
    assert_returned(cbm)


def test_timing_report(capsys):
    simx.main(["--cyc", "1.0"])
    r = simx.report(1.0)
    assert str(r["burst"]["sample"]) in capsys.readouterr().out
    assert r["burst"]["period"] == [1072, 832]
    assert min(r["burst"]["margin_200ppm_us"]) > 0.5
    assert simx.BurstTiming().sample == (325, 613, 901, 1093)
    assert simx.BurstTiming().change == (4, 244, 388, 532, 804, 672)


@pytest.mark.parametrize("n", [1, 31, 32, 33, 48, 63, 64, 65, 200])
def test_write_bursts_wait_for_both_usb_banks(n):
    cbm, mon = session()
    data = rand(n, n)
    mon.write(0x8000, data)
    assert cbm.drive.read(0x8000, n) == data
    assert simx.out_banks(n) == (min(n, 32), min(-(-n // 32), 2))


def test_busy_banks_as_a_mask_stalls_bursts_past_one_bank():
    cbm, mon = session(timeout_us=2_000.0, retries=0)
    cbm.out_ready = lambda k, cur, busy: cur >= k if k <= 32 else busy == 3
    mon.write(0x8000, rand(32))
    with pytest.raises(simx.XTimeout):
        mon.write(0x8000, rand(33))
