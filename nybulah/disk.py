"""D64/D71 imaging through a Nibbler: host-decoded captures, encoded and verified writes."""

import dataclasses
import pathlib
import sys
from collections import Counter

import numpy as np
from tqdm import tqdm
from vagrant_moses.images.cycle import MEASURED_TOLERANCE
from vagrant_moses.images.d64 import BAM_TRACK, D64
from vagrant_moses.images.d71 import D71, SIDE_TRACKS
from vagrant_moses.images.g64 import SIDE1
from vagrant_moses.images.gcr import bit_rate, sectors_per_track, speed_zone
from vagrant_moses.images.sector import (
    GAP_BYTE,
    SectorError,
    decode_track,
    format_track,
    header_tracks,
    merge_decodes,
)

from .nibbler import NPAGES, ST_NOSYNC, TrackError

SIDE1_TRACK_BASE = SIDE_TRACKS
PROBE_SYNC = 5
PROBE_TRIES = 3


@dataclasses.dataclass(frozen=True)
class TrackJob:
    """One physical track: head side, physical track, header track number, and
    ``half`` 1 for the halftrack inside it."""

    side: int
    track: int
    header: int
    half: int = 0

    @property
    def halftrack(self):
        """Head position."""
        return 2 * self.track + self.half

    @property
    def key(self):
        """Image track key: halftrack, with SIDE1 for the second side."""
        return self.halftrack | (SIDE1 if self.side else 0)

    @property
    def sectors(self):
        """DOS sectors on the track (by physical zone)."""
        return sectors_per_track(self.track)


def d64_jobs(tracks):
    """Tracks of a single-sided image."""
    return [TrackJob(0, t, t) for t in range(1, tracks + 1)]


def d71_jobs():
    """Tracks of a D71: side 1 headers carry track numbers 36-70."""
    return d64_jobs(SIDE_TRACKS) + [
        TrackJob(1, t, t + SIDE1_TRACK_BASE) for t in range(1, SIDE_TRACKS + 1)
    ]


class Archive:
    """Saves every capture as an .npz record when given a directory."""

    def __init__(self, root=None):
        self.root = None if root is None else pathlib.Path(root)
        self.count = Counter()
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)

    def __call__(self, kind, job, cap):
        if self.root is not None:
            key = (kind, job.side, job.halftrack)
            half = ".5" if job.half else ""
            name = f"{kind}-s{job.side}-t{job.track:02d}{half}-{self.count[key]}.npz"
            self.count[key] += 1
            cap.save(self.root / name)
        return cap


def _read_job(nib, job, disk_id, retries, archive, kind="read"):
    best = None
    for _ in range(retries + 1):
        cap = archive(kind, job, nib.scan(job.halftrack, side=job.side))
        dec = decode_track(cap.bits(), job.header, disk_id, job.sectors)
        best = dec if best is None else merge_decodes(best, dec)
        if (best.errors == SectorError.OK).all():
            break
    return best


def calibrate(nib, archive):
    """Relabel the head position from the headers found where track 18 should be."""
    job = TrackJob(0, BAM_TRACK, BAM_TRACK)
    cap = archive("locate", job, nib.scan(job.halftrack))
    found = header_tracks(cap.bits())
    if len(found):
        nib.halftrack = 2 * int(np.bincount(found).argmax())
    return len(found)


def format_id(nib, retries, archive):
    """Header disk ID of track 18 (BAM order), or None if unreadable."""
    job = TrackJob(0, BAM_TRACK, BAM_TRACK)
    dec = _read_job(nib, job, None, retries, archive)
    ok = dec.errors == SectorError.OK
    if not ok.any():
        return None
    ids, counts = np.unique(dec.ids[ok], axis=0, return_counts=True)
    return bytes(ids[counts.argmax()])


def read_jobs(nib, jobs, retries=2, archive=None, progress=True):
    """Decode every job's sectors; returns (data, errors) stacked in job order."""
    archive = archive if isinstance(archive, Archive) else Archive(archive)
    calibrate(nib, archive)
    disk_id = format_id(nib, retries, archive)
    data, errors = [], []
    for job in tqdm(jobs, desc="read", unit="trk", disable=not progress):
        dec = _read_job(nib, job, disk_id, retries, archive)
        data.append(dec.data)
        errors.append(dec.errors)
    return np.concatenate(data), np.concatenate(errors)


def read_d64(nib, tracks=35, **kw):
    """Read a 35 or 40 track single-sided disk into a D64 with error bytes."""
    return D64(*read_jobs(nib, d64_jobs(tracks), **kw))


def read_d71(nib, **kw):
    """Read a double-sided 1571 disk into a D71 with error bytes."""
    if nib.model != "1571":
        raise ValueError("D71 needs a 1571")
    return D71(*read_jobs(nib, d71_jobs(), **kw))


def probe_cells(cap):
    """Cells from a probe capture's start, the end of the probe sync, to the end
    of the sync's next pass; None unless the capture began on the sync and holds
    that pass whole."""
    whole = np.flatnonzero(cap.syncs.whole)
    if cap.status & ST_NOSYNC or not whole.size:
        return None
    return 8 * int(cap.positions[whole[0]]) + int(cap.hidden[whole[0]])


def revolution_cells(nib, halftrack, archive=None, density=0, side=0):
    """Bit cells per revolution this drive writes at ``density`` (destroys the track).

    Writes filler ending in a single sync over more than one revolution, then
    measures the distance from that sync to its next pass, retaking a capture
    that does not hold the pass whole up to PROBE_TRIES times.
    """
    archive = archive if isinstance(archive, Archive) else Archive(archive)
    stream = bytes([GAP_BYTE]) * (NPAGES * 256 - PROBE_SYNC) + b"\xff" * PROBE_SYNC
    nib.write_track(halftrack, stream, density=density, side=side)
    job = TrackJob(side, halftrack // 2, halftrack // 2)
    for attempt in range(1, PROBE_TRIES + 1):
        cap = nib.capture(halftrack, density=density, start="sync", side=side)
        cells = probe_cells(archive("probe", job, cap))
        if cells is not None:
            return cells
        tqdm.write(
            f"probe h{halftrack} d{density}: capture {attempt}/{PROBE_TRIES} holds"
            f" no whole sync pass ({cap.valid_bytes}/{len(cap.data)} bytes known)",
            file=sys.stderr,
        )
    raise TrackError(
        f"probe h{halftrack} d{density}: no capture of {PROBE_TRIES} held the"
        " probe sync's next pass whole"
    )


def cells_at(cells0, density):
    """Cells per revolution at a density, from those measured at density 0."""
    return cells0 * bit_rate(density) / bit_rate(0)


def revolution_stream(
    payload, cells, lead=None, fill=GAP_BYTE, tolerance=MEASURED_TOLERANCE
):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """Bytes to write so ``payload`` covers its place on a revolution of ``cells``.

    ``lead`` ``fill`` bytes precede the payload (default: all the filler, so the
    payload lands last); filler after it fills the stream to whole pages
    covering a revolution ``tolerance`` fast, ending before one as slow brings
    the payload back.
    """
    capacity = int(cells * (1 - tolerance) // 8)
    if len(payload) > capacity:
        raise TrackError(f"{len(payload)} bytes exceed a {capacity} byte revolution")
    cover = int(np.ceil(cells * (1 + tolerance) / 8))
    total = -(-max(cover, len(payload) + (lead or 0)) // 256) * 256
    if total > NPAGES * 256:
        raise TrackError(f"{total} bytes exceed the drive RAM")
    lead = total - len(payload) if lead is None else lead
    if total > lead + capacity:
        raise TrackError(
            f"a {lead} byte lead lets the {total} byte write reach the payload again;"
            f" leads of {total - capacity}..{total - len(payload)} fit"
        )
    tail = total - lead - len(payload)
    return bytes([fill]) * lead + bytes(payload) + bytes([fill]) * tail


def track_stream(job, data, errors, disk_id, cells0):
    """Formatted track for a drive writing cells0 cells per revolution at density 0."""
    cells = cells_at(cells0, speed_zone(job.track))
    capacity = int(cells * (1 - MEASURED_TOLERANCE) // 8)
    gcr = format_track(job.header, data, disk_id, errors, capacity)
    return revolution_stream(gcr.tobytes(), cells)


REPRODUCED = [
    int(e) for e in SectorError if e.dos_code in (0, 20, 21, 22, 23, 24, 27, 29)
]


def written_errors(errors):
    """Error bytes a written track reads back with: what format_track reproduces."""
    errors = np.asarray(errors, np.uint8)
    if (errors == SectorError.NO_SYNC).any():
        return np.full_like(errors, SectorError.NO_SYNC)
    return np.where(np.isin(errors, REPRODUCED), errors, SectorError.OK).astype(
        np.uint8
    )


def _verified(dec, data, errors):
    expect = written_errors(errors)
    ok = expect == SectorError.OK
    same = (dec.errors == expect).all()
    return bool(same and (dec.data[ok] == np.asarray(data)[ok]).all())


def _write_job(nib, job, track, cells0, retries, archive):
    """Attempts until verify passed, or None."""
    data, errors, disk_id = track
    stream = track_stream(job, data, errors, disk_id, cells0)
    for attempt in range(1, retries + 2):
        nib.write_track(job.halftrack, stream, side=job.side)
        if _verified(_read_job(nib, job, disk_id, 0, archive, "verify"), data, errors):
            return attempt
    return None


def write_jobs(
    nib, jobs, data, errors, disk_id, retries=2, archive=None, progress=True
):
    """Format, write and verify each job; returns per-track attempt records."""
    archive = archive if isinstance(archive, Archive) else Archive(archive)
    cells0 = revolution_cells(nib, jobs[0].halftrack, archive)
    offsets = np.cumsum([0] + [j.sectors for j in jobs])
    report = []
    for i, job in enumerate(tqdm(jobs, desc="write", unit="trk", disable=not progress)):
        rows = slice(offsets[i], offsets[i + 1])
        track = (data[rows], errors[rows], disk_id)
        report.append(
            {
                "side": job.side,
                "track": job.track,
                "attempts": _write_job(nib, job, track, cells0, retries, archive),
            }
        )
    return {"rpm": 60.0 * bit_rate(0) / cells0, "tracks": report}


def write_d64(nib, image, **kw):
    """Write a D64 (35 or 40 tracks) with its error bytes reproduced."""
    if image.tracks > 40:
        raise ValueError("at most 40 tracks can be written")
    jobs = d64_jobs(image.tracks)
    return write_jobs(nib, jobs, image.data, image.errors, image.disk_id, **kw)


def write_d71(nib, image, **kw):
    """Write a D71 to a 1571."""
    if nib.model != "1571":
        raise ValueError("D71 needs a 1571")
    return write_jobs(nib, d71_jobs(), image.data, image.errors, image.disk_id, **kw)


def failed(report):
    """Tracks whose verify never passed."""
    return [t for t in report["tracks"] if t["attempts"] is None]


SURVEY_TRACKS = (1, 18, 25, 31)


def survey(nib, tracks=SURVEY_TRACKS, archive=None):
    """Read-only check: one capture per density zone, plus the index period on a 1571.

    The head is located and calibrated first, as for a disk read; ``archive``
    saves every capture.
    """
    archive = archive if isinstance(archive, Archive) else Archive(archive)
    nib.locate()
    calibrate(nib, archive)
    out = []
    for track in tracks:
        job = TrackJob(0, track, track)
        cap = archive("survey", job, nib.capture(job.halftrack, start="now"))
        dec = decode_track(cap.bits(), track)
        runs = cap.sync_bits
        out.append(
            {
                "track": track,
                "zone": cap.density,
                "status": cap.status,
                "bytes": len(cap.data),
                "syncs": len(runs),
                "lost": cap.lost,
                "sync_bits": (
                    [int(f(runs)) for f in (np.min, np.median, np.max)]
                    if len(runs)
                    else None
                ),
                "byte_cycles": cap.byte_cycles,
                "overrun_risk": cap.overrun_risk,
                "sectors_ok": int((dec.errors == SectorError.OK).sum()),
            }
        )
    rpm = None
    if nib.model == "1571":
        job = TrackJob(0, BAM_TRACK, BAM_TRACK)
        rpm = archive("index", job, nib.capture(job.halftrack, start="index")).rpm
    return {"zones": out, "rpm": rpm}
