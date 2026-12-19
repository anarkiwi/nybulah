"""The 1581's WD177x side of MFM tracks: what Read Address, Read Sector, Read Track
and Write Track deliver and write, and how a track is planned for them. The media
codec is :mod:`vagrant_moses.images.mfm`.

Sources: WD1772 datasheet (J.L. Guerin edit v1.3: Type II/III commands, status
register); 1581 DOS 318045-01 (msub.src ``wdstatus``).
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from vagrant_moses.images.crc import SYNC3, TABLE, crc16
from vagrant_moses.images.mfm import (
    WEIGHTS,
    A1,
    BIT_RATE,
    C2,
    DAM,
    DELETED_DAM,
    GAP2,
    ID_BYTES,
    LEAD,
    LOGIC_ONES,
    SECTOR_DTYPE,
    SIZE_CODE,
    SYNC_BYTE_CELLS,
    SYNC_CELLS,
    SYNC_MARKS,
    SYNC_ZEROS,
    TRACK_BYTES,
    WRITE_A1,
    WRITE_C2,
    WRITE_CODES,
    WRITE_CRC,
    Flag,
    MfmTrack,
    build_track,
    layout_flags,
    cells,
    decode_track,
    sector_size,
)
from vagrant_moses.images.sector import SectorError

ST_BUSY, ST_DRQ, ST_LOST, ST_CRC, ST_RNF, ST_DELETED = 1, 2, 4, 8, 16, 32
BYTE_US = 8 * 1_000_000 // BIT_RATE


def size_code(size):
    """Size code of a 128/256/512/1024-byte sector."""
    code = int(size).bit_length() - 8
    if code not in range(4) or 128 << code != size:
        raise ValueError(f"{size} is not a WD sector size")
    return code


def _words(c):
    """The 16-cell word starting at each cell of ``c``."""
    return np.lib.stride_tricks.sliding_window_view(c, 16) @ WEIGHTS


def false_syncs(data, prev=0):
    """Cell offsets in data's MFM where an A1 or C2 sync pattern appears off the cell
    phase (valid MFM never carries one in phase): where Read Track, its mark
    detector on throughout, re-frames and from there delivers clock bits as data."""
    c = cells(data, prev)
    if len(c) < 16:
        return np.zeros(0, np.int64)
    return np.flatnonzero(np.isin(_words(c), SYNC_CELLS))


def read_track_view(data, mark=None):
    """``(bytes, end cells)`` Read Track delivers over one revolution from the index: a
    byte per 16 cells, the count restarting at every sync word at any cell phase (the mark
    detector stays on). A sync SYNC_BYTE_CELLS or more after the restart delivers the
    data bits at the old phase; modelled as certain. Cells before the index are the track's.
    """
    data = np.asarray(data, np.uint8)
    n = 16 * len(data)
    mark = np.zeros(len(data), bool) if mark is None else np.asarray(mark, bool)
    c = cells(np.r_[data[-1:], data], data[-2 % len(data)], np.r_[mark[-1:], mark])
    words = _words(c)
    syncs = np.flatnonzero(np.isin(words, SYNC_CELLS))
    syncs = syncs[syncs > 0]
    starts = np.r_[0, syncs]
    count = (np.r_[syncs, n + 1] - starts - 1) // 16
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 1
    frames = np.repeat(starts, count) + 16 * k
    b = (syncs - starts[:-1] - 1) % 16 + 1
    keep = b >= SYNC_BYTE_CELLS
    ends = np.r_[frames, syncs[keep]]
    order = np.argsort(ends, kind="stable")
    src = np.r_[frames, syncs[keep] - (b[keep] & 1)][order]
    out = np.packbits((words[src, None] >> np.arange(14, -1, -2)) & 1, axis=1)
    return out.ravel(), ends[order]


def decode_ids(ids, status, us, index_us=None, cylinder=None, side=None):
    """Read Address results (six ID bytes, WD status, time in us) as records.

    Positions count :data:`BYTE_US` bytes from the first index edge; with no
    data field read the error is 27 or OK, from the CRC status bit.
    """
    ids = np.asarray(ids, np.uint8).reshape(-1, 6)
    status = np.asarray(status, np.uint8)
    us = np.asarray(us, np.float64)
    t0 = index_us[0] if index_us is not None and len(index_us) else 0.0
    rec = np.zeros(len(ids), SECTOR_DTYPE)
    for i, name in enumerate("chrn"):
        rec[name] = ids[:, i]
    rec["id_ok"] = (status & ST_CRC) == 0
    rec["id_pos"] = np.round((us - t0) / BYTE_US)
    rec["time_us"] = us
    rec["data_pos"], rec["split"], rec["gap"], rec["gap_std"] = -1, -1, -1, -1
    rec["size"] = sector_size(rec["n"])
    rec["error"] = np.where(rec["id_ok"], SectorError.OK, SectorError.HEADER_CHECKSUM)
    odd = np.where(rec["n"] != SIZE_CODE, Flag.ODD_SIZE, 0)
    rec["flags"] = odd | layout_flags(rec, np.ones(len(rec), bool), cylinder, side)
    return MfmTrack(rec, np.zeros(0, np.uint8), TRACK_BYTES)


def status_error(status):
    """Error byte of Read Sector status: RNF+CRC 27 (ID CRC), RNF 20, CRC 23
    (datasheet status summary); lost data 27 as the DOS ``wdstatus`` maps it."""
    status = np.asarray(status, np.uint8)
    rnf, crc = (status & ST_RNF) > 0, (status & ST_CRC) > 0
    return np.select(
        [rnf & crc, rnf, (status & ST_LOST) > 0, crc],
        [
            SectorError.HEADER_CHECKSUM,
            SectorError.HEADER_NOT_FOUND,
            SectorError.HEADER_CHECKSUM,
            SectorError.DATA_CHECKSUM,
        ],
        SectorError.OK,
    ).astype(np.uint8)


def decode_reads(reads, side=None):
    """Read Sector results ``(track_id, sector, data, status)`` as records; the
    buffer holds each as mark, data and two CRC placeholder bytes."""
    reads = list(reads)
    rec = np.zeros(len(reads), SECTOR_DTYPE)
    parts, at = [], 0
    for i, (track_id, sector, data, status) in enumerate(reads):
        data = np.asarray(data, np.uint8)
        dam = DELETED_DAM if status & ST_DELETED else DAM
        parts.append(np.concatenate(([dam], data, [0, 0])).astype(np.uint8))
        rec[i]["c"], rec[i]["r"], rec[i]["dam"] = track_id, sector, dam
        rec[i]["h"] = 0 if side is None else side
        rec[i]["n"] = size_code(len(data)) if len(data) else 0
        rec[i]["size"], rec[i]["data_pos"] = len(data), at
        at += len(parts[-1])
    status = np.array([r[3] for r in reads], np.uint8)
    rec["error"] = status_error(status)
    rec["id_ok"] = rec["error"] != SectorError.HEADER_CHECKSUM
    rec["data_ok"] = rec["error"] == SectorError.OK
    rec["id_pos"], rec["split"], rec["gap"], rec["gap_std"] = -1, -1, -1, -1
    rec["time_us"] = np.nan
    rec["flags"] = np.where(status & ST_DELETED, Flag.DELETED, 0) | np.where(
        rec["n"] != SIZE_CODE, Flag.ODD_SIZE, 0
    )
    buf = np.concatenate(parts) if parts else np.zeros(0, np.uint8)
    return MfmTrack(rec, buf, TRACK_BYTES)


@njit(cache=True)
def _rle(dr):  # pragma: no cover
    n = len(dr)
    out = np.empty(n + n // 128 + 2, np.uint8)
    o, i = 0, 0
    while i < n:
        j = i
        while j < n and dr[j] == dr[i] and j - i < 127:
            j += 1
        if j - i >= 3:
            out[o], out[o + 1] = j - i, dr[i]
            o, i = o + 2, j
            continue
        s = i
        while i < n and i - s < 128:
            k = i
            while k < n and dr[k] == dr[i] and k - i < 3:
                k += 1
            if k - i >= 3:
                break
            i += 1
        out[o] = 127 + i - s
        out[o + 1 : o + 1 + i - s] = dr[s:i]
        o += 1 + i - s
    out[o] = 0
    return out[: o + 1]


def rle(dr):
    """Drive write-track image of register bytes: token 0 end, 1..127 repeat the
    next byte, 128..255 copy ``t - 127`` literals; the trailing run of the last
    byte is cut to one, as the drive repeats it until the index."""
    dr = np.asarray(dr, np.uint8)
    if len(dr) == 0:
        raise ValueError("empty write-track image")
    if dr[-1] in WRITE_CODES:
        raise ValueError("a write-track image cannot end in $F5-$F7")
    differ = np.flatnonzero(dr != dr[-1])
    keep = int(differ[-1]) + 1 if len(differ) else 0
    return _rle(dr[: keep + 1])


@njit(cache=True)
def _unrle(image):  # pragma: no cover
    out = np.empty(128 * len(image), np.uint8)
    o, i = 0, 0
    while i < len(image) and image[i] != 0:
        t = image[i]
        if t < 128:
            out[o : o + t] = image[i + 1]
            o, i = o + t, i + 2
        else:
            k = t - 127
            out[o : o + k] = image[i + 1 : i + 1 + k]
            o, i = o + k, i + 1 + k
    return out[:o]


def unrle(image):
    """Register bytes of a write-track image (inverse of :func:`rle`)."""
    return _unrle(np.asarray(image, np.uint8))


@njit(cache=True)
def _write_track(dr, n, sync_crc):  # pragma: no cover
    data = np.empty(n, np.uint8)
    mark = np.zeros(n, np.bool_)
    crc, o, i = 0xFFFF, 0, 0
    while o < n:
        b = dr[min(i, len(dr) - 1)]
        i += 1
        if b == WRITE_A1:
            data[o], mark[o], crc = A1, True, sync_crc
            o += 1
        elif b == WRITE_C2:
            data[o], mark[o] = C2, True
            o += 1
        elif b == WRITE_CRC:
            data[o] = crc >> 8
            if o + 1 < n:
                data[o + 1] = crc & 0xFF
            o += 2
        else:
            data[o] = b
            crc = ((crc << 8) & 0xFFFF) ^ TABLE[((crc >> 8) ^ b) & 0xFF]
            o += 1
    return data, mark


def wd_write_track(dr, n=TRACK_BYTES):
    """Media ``(data, mark)`` Write Track of register bytes ``dr`` leaves on ``n``
    bytes: $F5 A1* (CRC preset to three A1), $F6 C2*, $F7 the two CRC bytes;
    the last byte repeats to the index and bytes past it are not written."""
    return _write_track(np.asarray(dr, np.uint8), n, SYNC3)


def wd_write_sector(data, mark, id_end, payload, deleted=False):
    """Media after Write Sector on the ID ending at ``id_end``: from 22 bytes on,
    12 zeros, three A1*, the data mark, data, CRC and one byte of logic ones."""
    data, mark = np.array(data, np.uint8), np.array(mark, bool)
    body = np.concatenate(([DELETED_DAM if deleted else DAM], payload)).astype(np.uint8)
    crc = crc16(body, SYNC3)
    new = np.concatenate(
        (
            np.zeros(SYNC_ZEROS, np.uint8),
            np.full(SYNC_MARKS, A1, np.uint8),
            body,
            np.array([crc >> 8, crc & 0xFF, LOGIC_ONES], np.uint8),
        )
    )
    at = (id_end + GAP2 + np.arange(len(new))) % len(data)
    data[at] = new
    mark[at] = False
    mark[at[SYNC_ZEROS : SYNC_ZEROS + SYNC_MARKS]] = True
    return data, mark


@dataclass
class TrackPlan:
    """A layout as the drive writes it: Write Track of ``image``, then Write Sector
    of ``writes`` ``(track_id, sector, data, deleted)``, leaving ``data``/``mark``."""

    image: np.ndarray
    writes: list
    data: np.ndarray
    mark: np.ndarray


def _by_write_sector(specs):
    """Which sectors Write Sector can reproduce: a findable unique ID (the WD
    compares C and R only), a good data CRC and the fixed 22-byte gap 2."""
    keys = [(s.c, s.r) for s in specs if s.has_id and not s.bad_id_crc]
    return [
        s.has_id
        and not s.bad_id_crc
        and not s.bad_data_crc
        and s.data is not None
        and s.gap2 == GAP2
        and s.gap3 > 0
        and keys.count((s.c, s.r)) == 1
        for s in specs
    ]


def plan_track(specs, lead=LEAD, n=TRACK_BYTES):
    """:class:`TrackPlan` of a layout: constant data goes in the image, other data
    Write Sector can write is formatted as zeros and written after; data with
    $F5-$F7 it cannot write is rejected."""
    payloads, writes = [], []
    for spec, writable in zip(specs, _by_write_sector(specs)):
        data = None if spec.data is None else np.asarray(spec.data, np.uint8)
        coded = data is not None and np.isin(data, WRITE_CODES).any()
        inline = data is None or ((data == data[0]).all() and not coded)
        if writable and not inline:
            payloads.append(np.zeros_like(data))
            writes.append((spec.c, spec.r, data, spec.deleted))
        elif coded:
            raise ValueError(f"sector {spec.r}: data with $F5-$F7 needs Write Sector")
        else:
            payloads.append(data)
    _, _, dr, cmd = build_track(specs, lead, payloads)
    if np.isin(dr[~cmd], WRITE_CODES).any():
        raise ValueError(
            "ID, CRC or gap bytes $F5-$F7 cannot be written by Write Track"
        )
    data, mark = wd_write_track(dr, n)
    rec = decode_track(data, mark).sectors
    for c, r, payload, deleted in writes:
        pos = rec["id_pos"][(rec["c"] == c) & (rec["r"] == r) & rec["id_ok"]][0]
        data, mark = wd_write_sector(data, mark, int(pos) + ID_BYTES, payload, deleted)
    return TrackPlan(rle(dr), writes, data, mark)


def _mode_rows(rows):
    """Per column, the most common value among the rows (first on ties)."""
    counts = (rows[:, None, :] == rows[None, :, :]).sum(axis=1)
    return rows[np.argmax(counts, axis=0), np.arange(rows.shape[1])]


def runs(mask):
    """``(start, end)`` of the runs of True in a boolean array."""
    edges = np.diff(np.concatenate(([0], np.asarray(mask, np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


AGREE_DTYPE = np.dtype(
    [
        ("c", "u1"),
        ("h", "u1"),
        ("r", "u1"),
        ("copy", "<i4"),
        ("reads", "<i4"),
        ("ok", "<i4"),
        ("variants", "<i4"),
        ("stable", "?"),
    ]
)
WEAK_DTYPE = np.dtype(
    [
        ("c", "u1"),
        ("h", "u1"),
        ("r", "u1"),
        ("copy", "<i4"),
        ("rev", "<i4"),
        ("record", "<i4"),
        ("start", "<i4"),
        ("end", "<i4"),
    ]
)


def _reads(tracks):
    """``{(c, h, r, copy): [(rev, record)]}`` of the good IDs of every revolution;
    ``copy`` numbers a revolution's IDs of one (C, H, R) in rotational order."""
    out = {}
    for rev, track in enumerate(tracks):
        rec = track.sectors
        good = np.flatnonzero(rec["id_ok"] & (rec["id_pos"] >= 0))
        seen = {}
        for i in good[np.argsort(rec["id_pos"][good], kind="stable")]:
            chr_ = (int(rec["c"][i]), int(rec["h"][i]), int(rec["r"][i]))
            seen[chr_] = seen.get(chr_, -1) + 1
            out.setdefault((*chr_, seen[chr_]), []).append((rev, int(i)))
    return out


def _weak(tracks, key, reads):
    """Distinct contents of whole same-size payloads and their minority byte runs."""
    whole = [
        (rev, i, tracks[rev].payload(i))
        for rev, i in reads
        if not tracks[rev].sectors["flags"][i] & Flag.TRUNCATED
    ]
    size = max((len(p) for _, _, p in whole), default=0)
    whole = [w for w in whole if size and len(w[2]) == size]
    variants = len({p.tobytes() for _, _, p in whole})
    if variants < 2:
        return variants, []
    rows = np.stack([p for _, _, p in whole])
    differ = rows != _mode_rows(rows)
    return variants, [
        (*key, rev, i, s, e)
        for (rev, i, _), row in zip(whole, differ)
        for s, e in zip(*runs(row))
    ]


def compare_revolutions(tracks):
    """Agreement of each good ID's sector over revolutions, and weak byte runs.

    ``agree`` per (C, H, R) and copy: revolutions read, error-free reads, distinct data and
    stability. ``weak``: payload runs differing from the per-byte majority.
    """
    reads = _reads(tracks)
    agree = np.zeros(len(reads), AGREE_DTYPE)
    weak = []
    for j, key in enumerate(sorted(reads)):
        errors = [int(tracks[rev].sectors["error"][i]) for rev, i in reads[key]]
        revs = len({rev for rev, _ in reads[key]})
        variants, found = _weak(tracks, key, reads[key])
        weak += found
        stable = revs == len(tracks) and len(set(errors)) == 1 and variants <= 1
        agree[j] = (*key, revs, errors.count(SectorError.OK), variants, stable)
    return agree, np.array(weak, WEAK_DTYPE)
