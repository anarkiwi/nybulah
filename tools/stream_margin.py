"""Byte-ready margins of drive/stream.s on the timed 1571 simulator.

Per read site (stream.s label): reads, longest arrival-to-read wait, shortest
read-to-next-arrival margin (--context: the reads and writes before it); then each
lost byte. Usage: python tools/stream_margin.py [--zones 3] [--kind index|syncs]
"""

import argparse
import bisect
import os
import pathlib
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm
from vagrant_moses.drive import MECH_BYTE
from vagrant_moses.images.gcr import bits_per_revolution

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

# pylint: disable=wrong-import-position,wrong-import-order,import-error
from test_stream import rig  # noqa: E402

from nybulah.sim import CIA_1581 as CIA  # noqa: E402
from nybulah.sim import PA_2MHZ, VIA1, VIA2  # noqa: E402
from nybulah.simdisk import media, sync_track  # noqa: E402

STREAM_MHZ = 2  # stream.s cycles per microsecond
MONITOR = 0x0500  # monitor.s origin: SDR writes below it are stream.s's
SYNC_RUNS = [10, 11, 12, 14, 20, 40, 80, 300, 1500]
VIA_SPAN = 0x400


def labels():
    """(addresses, names) of stream.s's labels as linked at $0300, sorted."""
    with tempfile.TemporaryDirectory() as tmp:
        obj, lbl = f"{tmp}/s.o", f"{tmp}/s.lbl"
        drive = ROOT / "drive"
        subprocess.run(
            ["ca65", "-t", "none", "-g", "-o", obj, "stream.s"], check=True, cwd=drive
        )
        subprocess.run(
            ["ld65", "-C", "stream.cfg", "-S", "$0300", "-Ln", lbl, "-o", os.devnull]
            + [obj],
            check=True,
            cwd=drive,
        )
        with open(lbl, encoding="ascii") as f:
            rows = sorted(
                (int(a, 16), n.lstrip("."))
                for _, a, n in (line.split() for line in f)
                if not n.startswith(".__")
            )
    return [a for a, _ in rows], [n for _, n in rows]


def site_of(addrs, names, pc):
    """The label at or before an instruction's address."""
    return names[max(bisect.bisect_right(addrs, pc) - 1, 0)]


def via_accesses(acc, base, regs, write):
    """A trace's accesses of a VIA's registers ``regs`` (writes or reads)."""
    addr = acc["addr"].astype(np.int64)
    hit = (addr & ~(VIA_SPAN - 1) == base) & np.isin(addr & 0xF, regs)
    return acc[hit & (acc["write"] == write) & (acc["dummy"] == 0)]


def cycle_times(acc, start, cycles):
    """Media microseconds of drive ``cycles`` from ``start``, ``(cycle, us, hz)`` at
    the trace's start, the clock following the traced VIA1 PA5 writes."""
    switch = via_accesses(acc, VIA1, (1, 15), 1)
    edges = np.r_[start[0], switch["cycle"].astype(np.int64) + 1]
    mhz = np.r_[start[2] / 1e6, np.where(switch["value"] & PA_2MHZ, 2.0, 1.0)]
    at = np.r_[start[1], start[1] + np.cumsum(np.diff(edges) / mhz[:-1])]
    k = np.searchsorted(edges, cycles, "right") - 1
    return at[k] + (np.asarray(cycles) - edges[k]) / mhz[k]


def traced(drive, work):
    """``(result, trace, start)`` of ``work()`` on the tracing ``drive``; ``start``
    is ``(cycle, us, hz)`` for :func:`cycle_times`."""
    drive.take_trace()
    start = drive.cycles, drive.now_us, drive.hz
    result = work()
    return result, drive.take_trace(), start


def pcs(tr, cycles):
    """Address of the instruction making each access at ``cycles``."""
    inst = tr["inst"]
    return inst["pc"][np.searchsorted(inst["cycle"], cycles, "right") - 1]


def port_reads(tr, start, regs):
    """``(times, pcs, regs)`` of VIA2 reads of ``regs``, times in stream cycles."""
    acc = via_accesses(tr["access"], VIA2, regs, 0)
    cyc = acc["cycle"].astype(np.int64)
    at = cycle_times(tr["access"], start, cyc) * STREAM_MHZ
    return at, pcs(tr, cyc), acc["addr"] & 0xF


def stream_writes(tr, start):
    """``(times, pcs, values)`` of stream.s's SDR writes, times in stream cycles."""
    acc = tr["access"]
    addr = acc["addr"].astype(np.int64)
    sdr = (addr & 0xFFF0 == CIA) & (addr & 0xF == 12)
    acc = acc[sdr & (acc["write"] == 1) & (acc["dummy"] == 0)]
    cyc = acc["cycle"].astype(np.int64)
    pc = pcs(tr, cyc)
    keep = pc < MONITOR
    at = cycle_times(tr["access"], start, cyc[keep]) * STREAM_MHZ
    return at, pc[keep], acc["value"][keep]


def track(zone, written, kind, phase):
    """Zone's cells at ``written`` rpm: one sync then GCR (index) or random syncs."""
    cells = int(round(bits_per_revolution(zone, written)))
    rng = np.random.default_rng(phase)
    if kind == "syncs":
        bits = sync_track(rng.choice(SYNC_RUNS, 30).tolist(), cells, phase, (1, 30))
    else:
        bits = sync_track([40], cells, seed=phase, gaps=(4, 5))
    return np.roll(bits, phase * cells // 7 + phase)


def match(arrivals, reads, events, edges):
    """Each read's byte: [(read pc, lag, margin, context)], [(lost, read pc)]."""
    sites, lost = [], []
    done = bisect.bisect_right(arrivals, reads[0][0]) - 2
    for c, pc in reads:
        k = bisect.bisect_right(arrivals, c) - 1
        if k <= done:
            continue
        for a in arrivals[done + 1 : k]:
            lost.append((a - edges[bisect.bisect_right(edges, a) - 1], pc))
        nxt = arrivals[k + 1] - c if k + 1 < len(arrivals) else np.inf
        e = bisect.bisect_left(events, (c,))
        context = [(t - c, kind, p) for t, kind, p in events[max(e - 6, 0) : e]]
        sites.append((pc, c - arrivals[k], nxt, context))
        done = k
    return sites, lost


def run(args):
    """(byte period, read sites, lost bytes) of one stream: see :func:`match`."""
    zone, rpm, written, kind, phase = args
    _, drive, nib = rig(media({2: track(zone, written, kind, phase)}, rpm=rpm), 4)
    nib.seek(2)
    _, tr, start = traced(drive, lambda: nib.stream(2, revolutions=3))
    wt, wpc, _ = stream_writes(tr, start)
    first, last = wt[0], wt[-1]
    log = tr["mech"]
    arrivals = log["t0"][log["kind"] == MECH_BYTE] * STREAM_MHZ
    arrivals = arrivals[(arrivals >= first) & (arrivals <= last)].tolist()
    rt, rpc, _ = port_reads(tr, start, (1, 15))
    keep = (rt >= first) & (rt <= last)
    reads = list(zip(rt[keep].tolist(), rpc[keep].tolist()))
    events = sorted(
        [(c, "read", pc) for c, pc in reads]
        + [(c, "write", pc) for c, pc in zip(wt.tolist(), wpc.tolist())]
    )
    turn_us = 60e6 / rpm
    turn = int(first / STREAM_MHZ // turn_us)
    edges = [k * turn_us * STREAM_MHZ for k in range(turn, turn + 5)]
    period = float(np.median(np.diff(arrivals))) if len(arrivals) > 1 else 0.0
    return (period, *match(arrivals, reads, events, edges))


def main():
    """Print per-site lags and margins, and every lost byte."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--zones", default="3")
    ap.add_argument("--rpm", type=float, default=310.0)
    ap.add_argument("--written-rpm", type=float, default=300.0)
    ap.add_argument("--kind", choices=("index", "syncs"), default="index")
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument(
        "--context", action="store_true", help="events before each worst read"
    )
    args = ap.parse_args()
    addrs, names = labels()

    def site(pc):
        return site_of(addrs, names, pc)

    jobs = [
        (int(z), args.rpm, args.written_rpm, args.kind, p)
        for z in args.zones.split(",")
        for p in range(args.phases)
    ]
    stats = {}
    with ProcessPoolExecutor(args.jobs) as ex:
        results = list(tqdm(ex.map(run, jobs), total=len(jobs), unit="stream"))
    for (zone, *_), (period, sites, lost) in zip(jobs, results):
        z = stats.setdefault(zone, {"period": period, "sites": {}, "lost": []})
        for pc, lag, nxt, context in sites:
            s = z["sites"].setdefault(site(pc), [0, 0.0, np.inf, []])
            if nxt < s[2]:
                s[2], s[3] = nxt, context
            s[0], s[1] = s[0] + 1, max(s[1], lag)
        z["lost"] += [(a, site(pc)) for a, pc in lost]
    for zone, z in sorted(stats.items()):
        print(f"zone {zone}: byte period {z['period']:.1f} cycles")
        print(f"  {'site':8} {'reads':>8} {'max lag':>8} {'margin':>8}")
        for name, (n, lag, nxt, context) in sorted(
            z["sites"].items(), key=lambda kv: kv[1][2]
        ):
            print(f"  {name:8} {n:8} {lag:8.1f} {nxt:8.1f}")
            if args.context:
                for t, kind, p in context:
                    print(f"           {t:7.1f} {kind:5} at {site(p)}")
        print(f"  lost {len(z['lost'])}")
        for a, name in z["lost"][:20]:
            print(f"    arrival {a:.1f} after an index edge, read past at {name}")


if __name__ == "__main__":
    main()
