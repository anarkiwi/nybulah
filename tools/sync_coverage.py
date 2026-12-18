"""SYNC coverage of drive/stream.s on the timed 1571: the logged syncs the stream reports.

Per logged sync of the pattern track (--pattern, --cells) or random sync tracks
(--runs, --phases): ones n, ones latched before it k, the SYNC pulse's start and end
in cycles after the last SDR write, reported or missed; then the reported share per n.
"""

import argparse
import bisect
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm
from vagrant_moses.drive import MECH_SYNC
from vagrant_moses.images.capture import trailing_ones
from vagrant_moses.images.gcr import bits_per_revolution, to_bits

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

# pylint: disable=wrong-import-position,wrong-import-order,import-error
from stream_margin import labels  # noqa: E402
from test_stream import rig, sdr_writes  # noqa: E402

from nybulah.analysis import pattern as pt  # noqa: E402
from nybulah.pattern import _load_truth  # noqa: E402  pylint: disable=protected-access
from nybulah.sim import PA_2MHZ, VIA1, VIA2  # noqa: E402
from nybulah.simdisk import log_bytes, media, sync_track  # noqa: E402

STREAM_MHZ = 2
VIA_SPAN = 0x400


def pattern_track(halftrack, cells, truth_path=None):
    """The pattern then $55 filler to ``cells``."""
    truth = _load_truth(truth_path) if truth_path else pt.make_truth(halftrack)
    return np.concatenate((truth.bits, pt.gap_bits(cells - len(truth.bits))))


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


def streamed(halftrack, track, rpm, revolutions):
    """(capture, mechanism log, SDR write times, SYNC reads (time, pc)) of one stream."""
    _, drive, nib = rig(media({halftrack: track}, rpm=rpm), halftrack=halftrack)
    nib.seek(halftrack)
    drive.take_trace()
    start = drive.cycles, drive.now_us, drive.hz
    cap = nib.stream(halftrack, revolutions=revolutions)
    assert cap.stream_status == {"adapter": "done", "drive": "done"}, cap.stream_status
    tr = drive.take_trace()
    acc, inst = tr["access"], tr["inst"]
    sync = via_accesses(acc, VIA2, (0,), 0)["cycle"].astype(np.int64)
    pcs = inst["pc"][np.searchsorted(inst["cycle"], sync, "right") - 1]
    reads = list(zip(cycle_times(acc, start, sync), pcs.tolist()))
    return cap, tr["mech"], cycle_times(acc, start, sdr_writes(tr)), reads


def coverage(halftrack, track, rpm, revolutions=2):
    """Rows (n, k, pulse start, pulse end, reported, read gap, read site) per
    logged sync of one stream; start, end and the gap in cycles after the last
    SDR write before the pulse."""
    cap, log, wtimes, reads = streamed(halftrack, track, rpm, revolutions)
    data, times = log_bytes(log)
    want = bytes(cap.data)
    first = data.find(want[:32])
    assert first >= 0 and data[first : first + len(want)] == want
    reported = set(cap.positions.tolist())
    bits = to_bits(np.frombuffer(data, np.uint8))
    rtimes = np.array([t for t, _ in reads])
    addrs, names = labels()
    rows = []
    syncs = log[log["kind"] == MECH_SYNC]
    for start, end, ones in zip(syncs["t0"], syncs["t1"], syncs["value"].tolist()):
        pos = int(np.searchsorted(times, end)) - first
        if not 0 < pos < len(want):
            continue
        w = wtimes[np.searchsorted(wtimes, start) - 1]
        i = np.searchsorted(rtimes, start) - 1
        rows.append(
            (
                ones,
                int(trailing_ones(bits, [8 * (pos + first)])[0]),
                STREAM_MHZ * (start - w),
                STREAM_MHZ * (end - w),
                pos in reported,
                STREAM_MHZ * (rtimes[i + 1] - rtimes[i]),
                names[max(bisect.bisect_right(addrs, reads[i][1]) - 1, 0)],
            )
        )
    return rows


def random_job(args):
    zone, runs, phase, rpm, written = args
    cells = int(round(bits_per_revolution(zone, written)))
    track = sync_track(np.random.default_rng(phase).choice(runs, 40).tolist(), cells)
    return coverage(4, np.roll(track, phase * 977), rpm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", type=int, help="halftrack of the pattern track")
    ap.add_argument("--cells", type=int, help="cells per revolution")
    ap.add_argument("--truth", type=pathlib.Path)
    ap.add_argument("--runs", default="10,11,12,13,14,16,20")
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--zone", type=int, default=3)
    ap.add_argument("--rpm", type=float, default=300.0)
    ap.add_argument("--written-rpm", type=float, default=300.0)
    ap.add_argument("--rows", action="store_true", help="print every sync")
    args = ap.parse_args()
    if args.pattern is not None:
        track = pattern_track(args.pattern, args.cells, args.truth)
        rows = coverage(args.pattern, track, args.rpm)
    else:
        runs = [int(r) for r in args.runs.split(",")]
        jobs = [
            (args.zone, runs, p, args.rpm, args.written_rpm) for p in range(args.phases)
        ]
        with ProcessPoolExecutor() as ex:
            rows = sum(
                tqdm(ex.map(random_job, jobs), total=len(jobs), unit="track"), []
            )
    if args.rows or args.pattern is not None:
        print(
            f"{'n':>5} {'k':>2} {'start':>7} {'end':>7} {'gap':>6}  {'site':8} reported"
        )
        for n, k, start, end, hit, gap, site in rows:
            flag = "yes" if hit else "MISSED"
            print(f"{n:5} {k:2} {start:7.1f} {end:7.1f} {gap:6.1f}  {site:8} {flag}")
    print(f"{'n':>5} {'syncs':>6} {'reported':>9}")
    for n in sorted({r[0] for r in rows}):
        hits = [r[4] for r in rows if r[0] == n]
        print(f"{n:5} {len(hits):6} {np.mean(hits):9.1%}")
    print("missed, by the read site before the pulse:")
    for site in sorted({r[6] for r in rows if not r[4]}):
        gaps = [r[5] for r in rows if r[6] == site and not r[4]]
        print(f"  {site:8} {len(gaps):5}  gap {min(gaps):5.1f} - {max(gaps):5.1f}")


if __name__ == "__main__":
    main()
