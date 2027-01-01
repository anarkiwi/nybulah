"""1571 sync sensor pass (drive/tss.s): records, their timing and the sync pulses.

The drive reads SYNC every 6 to 13 cycles at 2 MHz and records each pulse with
VIA1 T2 stamps and the byte-ready count since the previous record; a rising index
edge is a record too. Cycle counts here are drive cycles at 2 MHz.
"""

import dataclasses

import numpy as np

from .passes import CELLS, DRIFT, _events_offsets, _low_rows, _placed
from .passes import placement_evidence, whole_syncs
from .stream import INDEX_SLACK

RECLEN = 8
K_SHORT, K_LONG, K_INDEX = 4, 5, 6
ST_KILLER, ST_TIMEOUT, ST_FULL, ST_SLOW = 0x04, 0x10, 0x40, 0x80
STATUS = {ST_KILLER: "killer", ST_TIMEOUT: "timeout", ST_FULL: "full", ST_SLOW: "slow"}
REC_PAGE, REC_END_PAGE = 0x60, 0x80
ZP, ZP_SIZE = 0x60, 13
PARAMS = {"revs": 0, "tmo": 1, "rend": 2, "status": 3, "ri": 4, "rpg": 5, "wdst": 6}
CPU_HZ = 2_000_000
NOMINAL_REV = 60.0 * CPU_HZ / 300.0

SEEN_GAP = 13  # SYNC reads at most this far apart outside a seen sequence
EXIT = np.array([0, 7, 17, 26, 36])  # short kind k: SYNC high at R + EXIT[k]
PREV = np.array([0, 0, 7, 17, 26])  # and still low at R + PREV[k]
STAMP_LO = np.array([0, 14, 13, 13, 13, 13, 0])  # R -> T2 lo read, per kind
STAMP_HI = np.array([0, 12, 19, 28, 19, 19, 7])  # T2 lo read -> hi read, per kind
RELEASE_FIRST = 50  # R -> the release loop's first read
RELEASE_GAP = 11  # release loop reads at most this far apart
END_LO, END_HI = 7, 4  # release read -> end lo read -> hi read
INDEX_POLL_BYTES = 8  # the index is polled every this many bytes
SEEN_BYTES = 1  # bytes a seen sequence counts after a poll it cut short
# Longest VIA2PB gap through edge, put with a page turn, and return to pl.
TAIL_BLIND = 61 + 168 + 17
FALL = 8  # bytes a placement may fall between syncs (the counts are exact)


def is_ram(mon, addr):
    """Whether two bytes written at addr, a page's start, read back. A 1571 without
    expansion RAM has its CIA there: they reach only its unused port registers, where
    a longer write would reprogram the serial port the monitor talks through."""
    probe = bytes([0x55, 0xAA])
    mon.write(addr, probe)
    return bytes(mon.read(addr, len(probe))) == probe


def put(mon, addr, data):
    """Write data at addr, a page's start, where that is RAM; whether it reads back."""
    if not is_ram(mon, addr):
        return False
    mon.write(addr, data)
    return bytes(mon.read(addr, len(data))) == data


def records_in_ram(mon):
    """Whether the first and last record pages are RAM."""
    return all(is_ram(mon, page << 8) for page in (REC_PAGE, REC_END_PAGE - 1))


def t2_value(lo, hi, delay):
    """T2 at the lo read, from a lo/hi pair read ``delay`` cycles apart."""
    lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
    return ((hi + (lo < delay)) & 0xFF) << 8 | lo


def _unwrapped(kind, seen, end, count):
    """Counts with a wrap the drive left uncounted restored: where a sync record
    after a sync record has a count ending in a zero byte, the elapsed stamps
    (modulo the 16-bit timer) decide between it and 256 more."""
    sync = kind <= K_LONG
    ref = np.where(kind == K_LONG, end, seen)
    after = sync & np.concatenate(([False], sync[:-1]))
    elapsed = (np.concatenate(([0], ref[:-1])) - seen) & 0xFFFF
    steady = after & (count >= 8) & (count <= 400)
    if not steady.any():
        return count
    per_byte = np.median(elapsed[steady] / count[steady])
    out = count.copy()
    for i in np.flatnonzero(after & (count % 256 == 0)):
        more = count[i] + 256
        err = [
            ((elapsed[i] - c * per_byte + 0x8000) % 0x10000) - 0x8000
            for c in (count[i], more)
        ]
        out[i] = more if abs(err[1]) < abs(err[0]) else count[i]
    return out


@dataclasses.dataclass
class Records:
    """A sensor pass: per record its kind, T2 at the read that saw the event
    (``seen``: R for a sync; for an index record the WD1770 read, up to
    INDEX_POLL_BYTES bytes after the edge), T2 at the read that saw SYNC high
    again (``end``, long syncs) and the bytes counted since the previous record."""

    kind: np.ndarray
    seen: np.ndarray
    end: np.ndarray
    count: np.ndarray

    @classmethod
    def parse(cls, raw):
        """Records from the drive's bytes; a sync seen at the byte path's first
        reads leaves a wrap of the count's low byte uncounted, so a count ending
        in a zero byte after a sync record is settled by the stamps."""
        rec = np.frombuffer(bytes(raw), np.uint8).reshape(-1, RECLEN).astype(np.int64)
        kind = rec[:, 0]
        seen = (
            t2_value(rec[:, 1], rec[:, 2], STAMP_HI[kind]) + STAMP_LO[kind]
        ) & 0xFFFF
        end = (t2_value(rec[:, 3], rec[:, 4], END_HI) + END_LO) & 0xFFFF
        count = rec[:, 5] | rec[:, 6] << 8
        return cls(kind, seen, end, _unwrapped(kind, seen, end, count))

    @property
    def cumulative(self):
        """Bytes counted before each record since the pass started."""
        return np.cumsum(self.count)

    @property
    def is_sync(self):
        """Which records are syncs."""
        return self.kind <= K_LONG

    @property
    def index(self):
        """Bytes counted before each index record."""
        return self.cumulative[self.kind == K_INDEX]

    def pulses(self, cell=None):
        """``(count, estimate, lo, hi)`` per sync: bytes before it and its SYNC
        low cycles, the bounds inclusive; with ``cell`` (cycles per cell) a sync
        that may have started inside the previous record's blind tail gets the
        tail added to its upper bound; a sync already low at the pass's first
        read is unbounded."""
        sel = self.is_sync
        kind = self.kind[sel]
        count = self.cumulative[sel]
        low = np.where(kind == K_LONG, (self.seen[sel] - self.end[sel]) & 0xFFFF, 0)
        gap = np.where(low == RELEASE_FIRST, RELEASE_FIRST - EXIT[K_SHORT], RELEASE_GAP)
        lo = np.where(kind == K_LONG, low - gap, PREV[np.minimum(kind, K_SHORT)])
        hi = np.where(kind == K_LONG, low, EXIT[np.minimum(kind, K_SHORT)]) + SEEN_GAP
        hi = hi.astype(float)
        if cell is not None:
            hi += np.maximum(TAIL_BLIND - 8 * cell * self.count[sel], 0)
        if len(hi) and self.count[sel][0] <= 1 and self.kind[0] <= K_LONG:
            hi[0] = np.inf
        lo = np.maximum(lo, 0).astype(float)
        est = np.where(np.isinf(hi), lo, (lo + hi) / 2)
        return count, est, lo, hi

    def index_late(self):
        """Most bytes each index record's count may run past its edge: a span's
        polls are INDEX_POLL_BYTES apart from its record, so the first poll after
        a sync record reaches back to the last poll the sync's span completed."""
        late = self.count % INDEX_POLL_BYTES + INDEX_POLL_BYTES
        first = self.count < 2 * INDEX_POLL_BYTES
        prev = np.concatenate(([K_INDEX], self.kind[:-1])) <= K_LONG
        rest = np.concatenate(([0], self.count[:-1])) % INDEX_POLL_BYTES
        rest = np.where(rest > SEEN_BYTES, rest, rest + INDEX_POLL_BYTES)
        late = np.where(first, self.count + np.where(prev, rest, 0), late)
        return late[self.kind == K_INDEX]

    def revolution_cycles(self):
        """Index period in cycles from the index records' stamps (the 16-bit T2
        unwrapped around a 300 rpm revolution), or None without two records."""
        seen = self.seen[self.kind == K_INDEX]
        if len(seen) < 2:
            return None
        d = (seen[:-1] - seen[1:]) & 0xFFFF
        turns = np.round((NOMINAL_REV - d) / 0x10000)
        return float(np.median(d + 0x10000 * np.maximum(turns, 0)))

    def cell(self, nominal):
        """Scale nominal cycles per cell by the index period when available."""
        rev = self.revolution_cycles()
        return nominal if rev is None else nominal * rev / NOMINAL_REV

    def cells(self, cell):
        """Sync pulse width in cells (SYNC low cycles over ``cell`` cycles) per sync."""
        _, est, _, _ = self.pulses(cell)
        return est / cell


@dataclasses.dataclass
class Sensed:
    """One sensor pass as the drive left it: the record bytes, its status and the
    density it ran at."""

    raw: np.ndarray
    status: int
    density: int

    @property
    def records(self):
        """The parsed records."""
        return Records.parse(self.raw)

    def attach(self, cap):
        """The stream capture ``cap`` with this pass attached: its syncs are placed
        on the bytes by their byte counts from the index (:func:`place`)."""
        return dataclasses.replace(cap, sensed=self.raw, sensed_status=self.status)


def place(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    data,
    base,
    count,
    pulse,
    cell,
    anchored=True,
    revolution=None,
    late=INDEX_POLL_BYTES,
    rows=(),
):
    """Syncs of a capture from a sensor pass: ``count`` bytes before each sensed
    sync from the pass start at BITS index ``base``, ``pulse`` = (estimate, lo,
    hi) SYNC low cycles, ``cell`` cycles per cell, ``late`` the anchoring index
    record's :meth:`Records.index_late`; placed like TS syncs alongside ``rows``."""
    data, latched, evidence = placement_evidence(data)
    count = np.asarray(count, np.int64)
    est, plo, phi = (np.asarray(v, float) for v in pulse)
    edge = at_edge(base + count, len(data), revolution, late) if anchored else None
    keep = slice(None) if edge is None else ~edge
    count, est, plo, phi = count[keep], est[keep], plo[keep], phi[keep]
    rise = np.floor(phi / (CELLS * cell * (1 - DRIFT))).astype(np.int64)
    offs, matched = _events_offsets(
        count, base, evidence, anchored, revolution, rise, fall_max=FALL
    )
    pos, sel = _placed(data, base, count, offs, matched, revolution)
    rows = list(rows) + _low_rows(pos, est[sel], plo[sel], phi[sel], cell, np.inf)
    lost = int((~matched).sum()) + int(np.size(keep) - np.count_nonzero(keep))
    return whole_syncs(rows, data, latched, lost)


def at_edge(nominal, n, revolution=None, late=INDEX_POLL_BYTES):
    """Which anchored events may sit on an end of ``n`` bytes, or whole turns of
    ``revolution`` beyond one, where no turn maps them inside: each lands from
    INDEX_SLACK bytes before to ``late`` after its nominal position."""
    nominal = np.asarray(nominal, np.int64)
    lo, hi = nominal - INDEX_SLACK, nominal + late
    hit = (lo <= n) & (hi >= n) | (lo <= 0) & (hi >= 0)
    if revolution:
        hit |= (hi >= n) & ((lo - n - 1) // revolution < (hi - n) // revolution)
        hit |= (lo <= 0) & ((-hi - 1) // revolution < -lo // revolution)
    return hit


def status_names(status):
    """Names of the status bits set."""
    return [name for bit, name in STATUS.items() if status & bit]
