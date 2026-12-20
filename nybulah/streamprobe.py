"""1571 or 1581 single-track stream probe (s4, xumer); never bumps.

Homes through Nibbler.home within --max-steps outward steps (homeprobe's plan),
streams one track and prints how it ended, its bytes, index edges and syncs.
"""

import contextlib
import json
import pathlib

import numpy as np
from vagrant_moses.images.mfmcap import save_captures

from . import disk1581, homeprobe, r1581
from .monitor import open_session as Monitor
from .nibbler import MAX_HALFTRACK, STREAM_REVS, Nibbler
from .ramcheck import locate
from .ramprobe import identify_model


def track_arguments(ap):
    """Options of a one-track probe that homes first."""
    ap.add_argument("--dev", type=int, default=8)
    ap.add_argument("--halftrack", type=int, default=36)
    ap.add_argument("--revolutions", type=int, default=STREAM_REVS)
    ap.add_argument("--side", type=int, choices=(0, 1), default=0)
    ap.add_argument("--headers", action="store_true", help="estimate from headers")
    ap.add_argument(
        "--max-steps",
        type=int,
        default=MAX_HALFTRACK,
        help="refuse when homing needs more outward steps",
    )
    ap.add_argument("--save", type=pathlib.Path, help="write the capture (.npz)")
    ap.add_argument(
        "--search-steps",
        type=int,
        default=0,
        help="halftracks to search outwards when nothing places the head;"
        " the head must be at least this plus 2 from the stop",
    )


def add_arguments(ap):
    """Command line options."""
    track_arguments(ap)
    ap.add_argument("--cylinder", type=int, default=40, help="1581 cylinder")
    ap.add_argument("--ids", type=int, default=24, help="1581 Read Address commands")


@contextlib.contextmanager
def homed(args, cbm, what="streaming"):
    """``(nibbler, report)`` of the 1571 at --dev homed within --max-steps."""
    model = identify_model(cbm, args.dev)
    if model != "1571":
        raise ValueError(f"device {args.dev} is a {model}: {what} needs a 1571")
    with (
        Monitor(cbm, args.dev, "s4") as mon,
        Nibbler(mon, model, stream=True) as nib,
    ):
        report = {"home": homeprobe.dry(nib, args.headers)}
        if report["home"]["estimate"] is None and args.search_steps:
            locate(nib, args.max_steps, args.search_steps)
            report["home"]["search_steps"] = args.search_steps
        else:
            outward = report["home"]["outward_steps"]
            if outward > args.max_steps:
                raise ValueError(
                    f"homing needs {outward} outward steps, over {args.max_steps}"
                )
            nib.home(report["home"]["estimate"])
        yield nib, report


def summary(cap):
    """JSON-ready digest of a stream capture."""
    pos, est, _, hi = cap.parsed.syncs(2 * cap.cell_cycles)
    done = hi >= 0
    return cap.stream_status | {
        "halftrack": cap.halftrack,
        "side": cap.side,
        "bytes": len(cap.data),
        "stream_bytes": len(cap.stream),
        "index": cap.index.tolist(),
        "revolution_bytes": cap.revolution_bytes(),
        "syncs": len(pos),
        "sync_cycles_median": float(np.median(est[done])) if done.any() else None,
    }


def summary_1581(track, ids):
    """JSON-ready digest of a 1581 Read Track and ID capture."""
    revs = [len(r) for r in track.revolutions()]
    return {
        "adapter": [track.meta["adapter"], ids.meta["adapter"]],
        "drive": [track.meta["drive_end"], ids.meta["drive_end"]],
        "revolution_bytes": revs,
        "revolution_us": (track.rev_end_us - track.rev_start_us).tolist(),
        "rev_status": track.rev_status.tolist(),
        "ids": ids.ids[:, :4].tolist(),
        "id_crc_errors": int((ids.id_status & 0x08 > 0).sum()),
        "index_us": ids.index_us.tolist(),
    }


def execute_1581(args, cbm):
    """Home within --max-steps, then a Read Track stream and a Read Address stream;
    the report so far (with how the Read Track stream ended) is printed also when a
    later step fails. A Read Track stream that falls short ends the probe with its
    diagnosis."""
    report = {}
    try:
        with r1581.session(cbm, args.dev, "s4") as drive:
            drive.motor(True)
            report["home"] = disk1581.dry(drive, args.headers)
            disk1581.home(drive, report["home"], args.max_steps)
            drive.seek(args.cylinder)
            drive.side(args.side)
            try:
                track = drive.read_track(args.revolutions)
            except r1581.StreamLost as e:
                report["track_stream"] = e.meta
                raise
            report["track_stream"] = track.meta | {
                "bytes": len(track.data),
                "rev_status": list(track.rev_status),
            }
            if "diagnosis" in track.meta:
                return report
            ids = drive.read_ids(args.ids)
            report |= summary_1581(track, ids)
            if args.save:
                save_captures(args.save, [track, ids])
                report["saved"] = str(args.save)
    finally:
        print(json.dumps(report, default=int))
    return report


def execute(args, cbm):
    """Home, stream and print the report as JSON."""
    if identify_model(cbm, args.dev) == "1581":
        return execute_1581(args, cbm)
    with homed(args, cbm) as (nib, report):
        cap = nib.stream(args.halftrack, args.revolutions, args.side)
        report |= summary(cap)
    return printed(report, cap, args.save)


def printed(report, cap, save):
    """The report, printed as JSON, after saving the capture to ``save`` if given."""
    if save:
        cap.save(save)
        report["saved"] = str(save)
    print(json.dumps(report))
    return report
