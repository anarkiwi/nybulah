"""Copy a raw image between simulated 1541s with the RAM expansion: capture it from a
drive holding the image, write the capture to a blank disk, verify, and recapture.

``python -m nybulah.emucopy IMAGE OUTDIR [--tracks N] [--rpm RPM] [--tolerance T]`` writes
``orig.g64``, ``copy.g64``, their capture archives and ``report.json`` to OUTDIR.
"""

import argparse
import json
import pathlib

import numpy as np
from vagrant_moses.images.g64 import write_g64
from vagrant_moses.images.gcr import NOMINAL_RPM, SYNC_MIN_BITS, bit_rate
from vagrant_moses.images.gcr import runs_of_ones, to_bits
from vagrant_moses.images.image import to_g64, track_name, track_zone
from vagrant_moses.images.regions import agreement, ranges

from . import disk, rawdisk
from .formats.image import load
from .nibbler import CELLS_PER_BYTE, Nibbler
from .sim import make
from .simdisk import g64_media, media
from .simhost import SimMonitor

WRITE_TOLERANCE = 0.001
SHORT_RUN = 7


def sim_nibbler(disk_media=None, model="1541", **kw):
    """``(drive, open Nibbler)`` on a simulated drive holding ``disk_media``, delays
    shortened for simulation; ``kw`` for ``sim.make``."""
    drive = make(model, disk_media, **kw)
    nib = Nibbler(
        SimMonitor(drive),
        model,
        stepms=1,
        settle_ms=1,
        spinup_s=0,
        sleep=lambda s: None,
    )
    return drive, nib.open()


def cut_runs(bits, ones):
    """A circular bit stream with every run of more than ``ones`` ones cut to ``ones``."""
    bits = np.asarray(bits, np.uint8)
    starts, lengths = runs_of_ones(bits, ones + 1, circular=True)
    keep = np.ones(len(bits), bool)
    if len(starts) and lengths[0] >= len(bits):
        keep[ones:] = False
        return bits[keep]
    keep[ranges(starts + ones, lengths - ones) % max(len(bits), 1)] = False
    return bits[keep]


def mismatched(ref, got, ones=SYNC_MIN_BITS):
    """Bits of ``ref``, from its longest sync, that disagree with the circular ``got``
    at the best rotation (the shorter inside the longer), every run of more than
    ``ones`` ones cut to ``ones``."""
    a = cut_runs(to_bits(rawdisk.sync_first(ref)), ones)
    b = cut_runs(to_bits(got), ones)
    mask = agreement(b, a)[3] if len(b) >= len(a) else agreement(a, b)[3]
    return int(mask.sum())


def compare(ref, got):
    """Per track of either G64: lengths, mismatched bits and whether ``got`` holds the
    whole of ``ref`` (equal up to rotation, sync length and added filler).

    ``loose`` counts mismatches with runs cut to SHORT_RUN ones: a missed short sync.
    """
    rows = []
    for key in sorted(set(ref.tracks) | set(got.tracks)):
        row = {"track": track_name(key)}
        if key in ref.tracks and key in got.tracks:
            a, b = ref.tracks[key].data, got.tracks[key].data
            bits_ref, bits_got = CELLS_PER_BYTE * len(a), CELLS_PER_BYTE * len(b)
            row |= {"bits": bits_ref, "delta": bits_got - bits_ref}
            row |= {"mismatched": mismatched(a, b)}
            row["loose"] = mismatched(a, b, SHORT_RUN) if row["mismatched"] else 0
            row["match"] = row["mismatched"] == 0 and bits_got >= bits_ref
        else:
            row |= {"match": False, "missing": "ref" if key in got.tracks else "got"}
        rows.append(row)
    return rows


def fit_rpm(g64, tolerance=WRITE_TOLERANCE, step=0.1):
    """Fastest spindle speed, at most 300 rpm and a multiple of ``step``, at which
    every track of ``g64`` fits a revolution ``tolerance`` fast."""
    lengths = np.array([len(t.data) for t in g64.tracks.values()], float)
    rates = np.array([bit_rate(track_zone(t.speed)) for t in g64.tracks.values()])
    fastest = (rates * 60.0 * (1 - tolerance) / (CELLS_PER_BYTE * lengths)).min()
    return float(np.floor(min(fastest, NOMINAL_RPM) / step + 1e-9) * step)


def _read(drive_media, tracks, archive, progress):
    """G64 captured from a simulated drive holding ``drive_media``."""
    _, nib = sim_nibbler(drive_media)
    return rawdisk.read_g64(nib, tracks, archive=archive, progress=progress)


def copy(
    image, outdir, tracks=35, rpm=None, tolerance=WRITE_TOLERANCE, progress=True
):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """Capture ``image`` (a G64 or anything ``formats.load`` reads), write the capture
    to a blank disk spinning at ``rpm`` (default :func:`fit_rpm` of the capture;
    ``tolerance``: as ``rawdisk.write_g64``), verify every track and recapture it.

    Returns the report: per-track comparisons and the write's attempts.
    """
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    ref = to_g64(load(image), progress)
    ref.tracks = {
        k: v for k, v in ref.tracks.items() if k % 2 == 0 and 2 <= k <= 2 * tracks
    }
    orig = _read(g64_media(ref), tracks, out / "caps", progress)
    (out / "orig.g64").write_bytes(write_g64(orig))
    rpm = fit_rpm(orig, tolerance) if rpm is None else rpm
    blank, nib = sim_nibbler(media(rpm=rpm))
    written = rawdisk.write_g64(
        nib, orig, archive=out / "verify", progress=progress, tolerance=tolerance
    )
    copied = _read(blank.disk(), tracks, out / "copy-caps", progress)
    (out / "copy.g64").write_bytes(write_g64(copied))
    report = {
        "image": str(image),
        "rpm": rpm,
        "tolerance": tolerance,
        "orig_vs_ref": compare(ref, orig),
        "write": written["tracks"],
        "failed": disk.failed(written),
        "copy_vs_orig": compare(orig, copied),
    }
    report["ok"] = not report["failed"] and all(
        r["match"] for r in report["copy_vs_orig"]
    )
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    """Command line entry: prints the report's summary as JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image", type=pathlib.Path)
    ap.add_argument("outdir", type=pathlib.Path)
    ap.add_argument("--tracks", type=int, default=35)
    ap.add_argument(
        "--rpm", type=float, help="the blank disk's spindle speed (default: fitted)"
    )
    ap.add_argument(
        "--tolerance",
        type=float,
        default=WRITE_TOLERANCE,
        help="speed change each track's write must survive (rawdisk.write_g64)",
    )
    args = ap.parse_args(argv)
    report = copy(args.image, args.outdir, args.tracks, args.rpm, args.tolerance)
    summary = {
        "ok": report["ok"],
        "orig_mismatched": [
            r["track"] for r in report["orig_vs_ref"] if not r["match"]
        ],
        "copy_mismatched": [
            r["track"] for r in report["copy_vs_orig"] if not r["match"]
        ],
        "failed": report["failed"],
    }
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
