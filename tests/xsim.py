"""Shared helpers for the X transport co-simulation tests."""

import struct
from itertools import groupby

import numpy as np
import pytest

from nybulah import simx
from nybulah.monitor import Monitor
from nybulah.sim import VIA1, HostGone

BURST_MODES = (False, True)
ZP = bytes(range(0x11, 0x18))
SPARE = 0x0300


def reference_sum(received, sent=b""):
    """6502 semantics of the drive's checksum loops: the receive loop adds each byte
    with C clear, the send loop enters adc with C = bit 3."""
    s1 = s2 = 0
    for b, c in [(b, 0) for b in received] + [(b, b >> 3 & 1) for b in sent]:
        t = s1 + b + c
        s1, c = t & 0xFF, t >> 8
        s2 = (s2 + s1 + c) & 0xFF
    return s1, s2


def rand(n, seed=0):
    return bytes(np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8))


def session(model="1541", cyc=1.0, peers=0, seed=0, rise=1.0, **kw):
    """Started s3 Monitor on a timed drive at device 9."""
    retries, dev = kw.pop("retries", 3), kw.pop("dev", 9)
    burst = kw.pop("burst", False)
    cbm = simx.make(
        model, cyc, rise=rise, peers=peers, dev=dev, seed=seed, burst=burst, **kw
    )
    cbm.drive.write(0x30, ZP)
    mon = Monitor(cbm, dev, "s3")
    mon.link.retries = retries
    mon.start()
    return cbm, mon


def check_round_trip(cbm, mon, base, seed):
    """Exercise monitor blocks, empty transfers and a subroutine across transports."""
    data = rand(0x1A5, seed)
    mon.write(base + 0xF3, data)
    assert cbm.drive.read(base + 0xF3, len(data)) == data
    assert mon.read(base + 0xF3, len(data)) == data
    assert mon.read(base, 0) == b""
    mon.write(base, b"")
    assert mon.link.rejects == cbm.retracts == 0
    mon.write(SPARE, bytes([0xA9, 0x12, 0xA2, 0x34, 0xA0, 0x56, 0x60]))
    assert mon.jsr(SPARE) == (0x12, 0x34, 0x56)
    mon.stop()
    cbm.settle()


def assert_returned(cbm):
    """The drive is back in DOS with its lines released and zero page restored."""
    assert cbm.drive.halted and not any(cbm.drive.drive_lines.values())
    assert cbm.drive.read(0x30, len(ZP)) == ZP


def trace(cbm, run):
    """Per SYNC (CLK-only write after a read): cycle offsets of VIA1 port B's writes,
    then reads, after it."""
    d = cbm.drive
    d.set_trace(True)
    d.take_trace()
    run()
    acc = d.take_trace()["access"]
    d.set_trace(False)
    acc = acc[(acc["addr"] == VIA1) & ~acc["dummy"].astype(bool)]
    log = [
        (int(c), "w" if w else "r", int(v) if w else None)
        for c, w, v in zip(acc["cycle"], acc["write"], acc["value"])
    ]
    runs = [list(g) for _, g in groupby(log, lambda e: e[1])]
    return [
        tuple([e[0] - ws[0][0] for e in x] for x in (ws[1:], rs))
        for ws, rs in zip(runs, runs[1:])
        if ws[0][1:] == ("w", 0x08) and ws is not runs[0]
    ]


def steady_cycles(cbm, op, n):
    """Drive cycles per byte of op beyond its fixed cost (from n and 2n bytes)."""
    start = cbm.drive.cycles
    op(n)
    a = cbm.drive.cycles - start
    start = cbm.drive.cycles
    op(2 * n)
    return (cbm.drive.cycles - start - a) / n


def vanish_mid_block(cbm, mon, op, base, at=135):
    """Adapter gone `at` transfer bytes after a 200-byte block's command; returns the
    partial bytes and the drive cycles until it is back in DOS."""
    cbm.vanish_at = cbm.ordinal + at
    with pytest.raises(HostGone) as e:
        mon.link.send(op + struct.pack("<HH", base, 200))
        if op == b"R":
            mon.link.rx(200)
        else:
            mon.link.tx(bytes(200))
    t0 = cbm.drive.cycles
    cbm.settle()
    return e.value.partial, cbm.drive.cycles - t0
