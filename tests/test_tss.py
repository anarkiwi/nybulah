"""1571 sync sensor pass: drive/tss.s on the timed 1571 and its host side."""

import json

import numpy as np
import pytest
from vagrant_moses.drive import MECH_SYNC
from vagrant_moses.images.gcr import bits_per_revolution

from nybulah import cli, streamprobe, tss
from nybulah.monitor import drivecode
from nybulah.nibbler import CODE_BASE, PCR2, VIA2PB, Capture, TrackError
from nybulah.simdisk import g64_media, log_bytes, media, sync_track, true_syncs

# pylint: disable-next=wrong-import-order
from test_stream import FASTEST, ZONE_TRACKS, probe_rig, rig

TIMEOUT_US = 3_000_000  # the sim adapter's reply wait, over a two-revolution pass
MHZ = 2  # drive cycles per mechanism microsecond


def sense(disk, halftrack, revolutions=1, **kw):
    """(trace of the pass, nibbler, Sensed) after a sensor pass on a fresh rig."""
    _, drive, nib = rig(disk, halftrack=halftrack, timeout_us=TIMEOUT_US)
    nib.seek(halftrack)
    drive.take_trace()
    sensed = nib.sense_syncs(halftrack, revolutions, **kw)
    return drive.take_trace(), nib, sensed


def cell_cycles(disk, halftrack, rpm):
    """Drive cycles per cell of the disk's track at ``rpm``."""
    return MHZ * 60e6 / rpm / len(disk.tracks[(0, halftrack)].cells)


def logged(log):
    """Per logged sync: bytes latched before it, its start, SYNC low cycles, ones."""
    _, times = log_bytes(log)
    syncs = log[log["kind"] == MECH_SYNC]
    before = np.searchsorted(times, syncs["t0"])
    width = MHZ * (syncs["t1"] - syncs["t0"])
    return before, syncs["t0"].copy(), width, syncs["value"].astype(np.int64)


def pair(records, log):
    """Logged sync index per sensed sync, aligned by the byte counts; raises when
    the sensed syncs are no subset of the logged ones."""
    before, *_ = logged(log)
    count = records.pulses()[0]
    at = {b: j for j, b in enumerate(before.tolist())}
    for b in before:
        offset = b - count[0]
        hits = [at.get(int(c + offset)) for c in count]
        if offset >= 0 and None not in hits and len(set(hits)) == len(hits):
            return np.array(hits), offset
    raise AssertionError("sensed syncs do not align with the logged syncs")


def index_bounded(records, log, rpm):
    """Each index record follows a true index edge by at most its lateness."""
    _, offset = pair(records, log)
    _, times = log_bytes(log)
    per = 60e6 / rpm
    turns = np.arange(np.ceil(times[0] / per), times[-1] // per + 1)
    edge = np.searchsorted(times, turns * per) - offset
    for at, late in zip(records.index, records.index_late()):
        assert ((edge >= at - late) & (edge <= at)).any(), (at, late, edge)


def check_polling(trace, hits, missed, start, end):
    """Each low poll sequence must produce a record. A missed multi-cell pulse
    must fit between the preceding release and the first poll after its store."""
    access = trace["access"]
    begin, finish = access["cycle"][(access["addr"] == PCR2) & (access["write"] != 0)]
    reads = access[(access["addr"] == VIA2PB) & (access["write"] == 0)]
    polls = reads[(reads["cycle"] > begin) & (reads["cycle"] < finish)]
    low = (polls["value"] & 0x80) == 0
    release = np.flatnonzero(low[:-1] & ~low[1:]) + 1
    assert len(release) == len(hits)
    prev = np.searchsorted(hits, missed) - 1
    cycles = polls["cycle"]
    assert np.diff(cycles).max() <= tss.TAIL_BLIND
    # In the sensor pass a single clock offset maps mechanism time to CPU
    # cycles. Every release is bracketed by its last low and first high poll.
    lower = np.max(cycles[release - 1] - end[hits])
    upper = np.min(cycles[release] - end[hits])
    if len(missed):
        lower = max(lower, np.max(cycles[release[prev]] - start[missed]))
        upper = min(upper, np.min(cycles[release[prev] + 1] - end[missed]))
    assert lower < upper


def check(records, trace, cell):
    """Check the polling window, widths and stamps against the mechanism log.
    Return the sensed fraction of one-cell syncs."""
    log = trace["mech"]
    _, start, width, ones = logged(log)
    hits, _ = pair(records, log)
    _, est, lo, hi = records.pulses(cell)
    assert ((lo <= width[hits]) & (width[hits] <= hi)).all()
    assert (np.abs(est - width[hits]) <= (hi - lo) / 2).all()
    inside = np.arange(hits[0], hits[-1] + 1)
    missed = np.setdiff1d(inside, hits)
    check_polling(
        trace, hits, missed[ones[missed] > 10], MHZ * start, MHZ * start + width
    )
    assert (width[inside] >= cell * (ones[inside] - 9) - 1e-6).all()
    seen = records.seen[records.is_sync]
    dt = (seen[:-1] - seen[1:]) & 0xFFFF
    true = MHZ * np.diff(start[hits])
    prompt = np.isfinite(hi) & (hi - lo <= tss.SEEN_GAP + tss.RELEASE_GAP)
    close = (true < 0x8000) & prompt[1:] & prompt[:-1]
    assert (np.abs(dt[close] - true[close]) <= tss.SEEN_GAP).all()
    short = inside[ones[inside] == 10]
    return np.isin(short, hits).mean() if len(short) else 1.0


@pytest.mark.parametrize("zone", sorted(ZONE_TRACKS))
@pytest.mark.parametrize("rpm", [300.0, FASTEST])
def test_senses_every_dos_sync_and_the_index(g64, zone, rpm):
    track = ZONE_TRACKS[zone]
    disk = g64_media(g64, rpm=rpm)
    tr, nib, sensed = sense(disk, 2 * track)
    rec = sensed.records
    assert sensed.status == 0 and len(rec.index) == 2
    assert (rec.kind[rec.is_sync] == tss.K_LONG).all()
    check(rec, tr, cell_cycles(disk, 2 * track, rpm))
    index_bounded(rec, tr["mech"], rpm)
    before, start, _, _ = logged(tr["mech"])
    later = int(np.argmin(np.abs(start - start[0] - 60e6 / rpm)))
    turn = int(np.diff(rec.index)[0])
    assert abs(turn - (before[later] - before[0])) <= 2 * tss.INDEX_POLL_BYTES
    assert nib.mon.cbm.drive.wd.violations == 0


@pytest.mark.parametrize("written", [FASTEST, 300.0])
@pytest.mark.parametrize("seed", range(3))
def test_short_syncs_at_the_fastest_zone(seed, written):
    """Exercise mixed widths and short gaps at the fastest rotation."""
    rng = np.random.default_rng(seed)
    runs = rng.choice([10, 11, 12, 14, 20, 40], 40).tolist()
    cells = int(round(bits_per_revolution(3, written)))
    disk = media({2: sync_track(runs, cells, seed=seed, gaps=(2, 30))}, rpm=FASTEST)
    tr, _, sensed = sense(disk, 2)
    rec = sensed.records
    assert sensed.status == 0
    assert check(rec, tr, cell_cycles(disk, 2, FASTEST)) >= 0.3
    index_bounded(rec, tr["mech"], FASTEST)
    kinds = np.bincount(rec.kind, minlength=7)
    assert kinds[1] > 0 and kinds[tss.K_LONG] > 0


def test_one_cell_pulses_are_mostly_sensed_at_every_zone():
    runs = [10] * 60
    rates = []
    for zone, track in sorted(ZONE_TRACKS.items()):
        cells = int(round(bits_per_revolution(zone, 300.0)))
        disk = media({2 * track: sync_track(runs, cells, seed=zone)}, rpm=FASTEST)
        tr, _, sensed = sense(disk, 2 * track)
        rates.append(check(sensed.records, tr, cell_cycles(disk, 2 * track, FASTEST)))
    assert min(rates) >= 0.5


def test_sensed_syncs_are_placed_on_the_stream():
    """A stream and a sensor pass of the same track: the sensor's syncs land on
    the stream's byte positions, the runs within the sensed bounds."""
    rng = np.random.default_rng(5)
    runs = rng.choice([10, 11, 12, 40], 40).tolist()
    cells = int(round(bits_per_revolution(3, 300.0)))
    disk = media({2: sync_track(runs, cells, seed=5, gaps=(2, 30))}, rpm=FASTEST)
    _, drive, nib = rig(disk, halftrack=2, timeout_us=TIMEOUT_US)
    drive.take_trace()
    cap = nib.stream(2)
    stream_only = cap.positions.copy()
    cap = nib.sense_syncs(2).attach(cap)
    pos, true_runs = true_syncs(drive.take_trace()["mech"], cap.data)
    want = dict(zip(pos.tolist(), true_runs.tolist()))
    assert set(cap.positions.tolist()) <= set(want)
    assert len(cap.positions) > len(stream_only)
    lo, hi = cap.sync_bounds
    for p, run, l, h in zip(cap.positions, cap.sync_bits, lo, hi):
        assert l <= want[int(p)] <= (h if h >= 0 else np.inf)
        assert h < 0 or h - l > 4 or abs(run - want[p]) <= 2
    assert cap.lost <= 1 and cap.records is not None  # a sync at the data's end


def test_capture_record_round_trips_with_the_sensor(g64, tmp_path):
    _, _, nib = rig(g64_media(g64), timeout_us=TIMEOUT_US)
    cap = nib.stream(36)
    cap = nib.sense_syncs(36).attach(cap)
    cap.save(tmp_path / "s.npz")
    back = Capture.load(tmp_path / "s.npz")
    assert (back.sensed == cap.sensed).all() and back.sensed_status == 0
    assert (back.positions == cap.positions).all()
    assert (back.sync_bits == cap.sync_bits).all()


def test_killer_track_exhausts_the_wait_budget():
    cells = int(round(bits_per_revolution(2, 300.0)))
    _, _, sensed = sense(media({36: np.ones(cells, np.uint8)}), 36, budget=4)
    assert sensed.status == tss.ST_KILLER and len(sensed.records.kind) == 0


def test_full_records_end_the_pass(g64, monkeypatch):
    monkeypatch.setattr(tss, "REC_END_PAGE", tss.REC_PAGE + 1)
    _, _, sensed = sense(g64_media(g64), 36, revolutions=3)
    rec = sensed.records
    assert sensed.status == tss.ST_FULL
    assert len(rec.kind) == 256 // tss.RECLEN and (rec.count[1:] > 0).all()


def test_silent_drive_times_out(g64):
    """Motor off: no byte ready, so the idle bodies run the budget out."""
    _, _, nib = rig(g64_media(g64), timeout_us=TIMEOUT_US)
    nib.mon.write(CODE_BASE, drivecode("tss_1571"))
    nib.mon.write(tss.ZP, bytes([0, 2, tss.REC_END_PAGE]))
    nib.mon.set_fast(True)
    assert nib.mon.jsr(CODE_BASE)[0] == tss.ST_TIMEOUT
    nib.mon.set_fast(False)


def test_refused_at_1_mhz_and_on_a_1541(g64, make_rig):
    _, _, nib = rig(g64_media(g64))
    nib.mon.write(CODE_BASE, drivecode("tss_1571"))
    assert nib.mon.jsr(CODE_BASE)[0] == tss.ST_SLOW
    _, nib41 = make_rig("1541")
    with pytest.raises(TrackError, match="needs a 1571"):
        nib41.sense_syncs(36)


def wrapped_records(per_byte):
    """Long sync records 20, 256 (its wrap uncounted), 512 and 335 bytes apart at
    ``per_byte`` cycles, then an index record and a sync right after it."""
    out, t = [], 60000
    for count, stored in ((0, 0), (20, 20), (256, 0), (512, 512), (335, 335)):
        t = (t - count * per_byte - 200) & 0xFFFF
        end = (t - 200) & 0xFFFF
        out += [5, (t - 13) & 0xFF, ((t - 13) >> 8) & 0xFF, (end - 7) & 0xFF]
        out += [((end - 7) >> 8) & 0xFF, stored & 0xFF, stored >> 8, 0]
    out += [6, 0, 0, 0, 0, 1, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0]
    return bytes(out)


def test_records_parse_stamps_and_counts():
    rec = bytes([2, 0x05, 0x12, 0, 0, 7, 1, 0]) + bytes(
        [5, 0x50, 0x10, 0x20, 0x10, 3, 0, 0]
    )
    rec += bytes([6, 0x01, 0x00, 0, 0, 1, 0, 0])
    r = tss.Records.parse(rec)
    assert r.kind.tolist() == [2, 5, 6] and r.count.tolist() == [263, 3, 1]
    assert r.cumulative.tolist() == [263, 266, 267] and r.index.tolist() == [267]
    assert r.seen[0] == ((0x12 + 1) << 8 | 0x05) + 13
    assert r.seen[1] == 0x1050 + 13 and r.end[1] == 0x1020 + 7
    assert r.seen[2] == 0x0101
    count, est, lo, hi = r.pulses()
    assert count.tolist() == [263, 266]
    assert (lo[0], hi[0]) == (7, 17 + tss.SEEN_GAP)
    assert (lo[1], hi[1]) == (54 - 11, 54 + tss.SEEN_GAP) and est[1] == (
        lo[1] + hi[1]
    ) / 2
    _, _, _, wide = r.pulses(2.0)
    assert wide[1] == hi[1] + tss.TAIL_BLIND - 8 * 2.0 * 3 and wide[0] == hi[0]
    first = tss.Records.parse(bytes([3, 0x05, 0x12, 0, 0, 1, 0, 0]))
    assert np.isinf(first.pulses()[3][0]) and first.pulses()[1][0] == tss.PREV[3]
    assert tss.status_names(tss.ST_FULL | tss.ST_KILLER) == ["killer", "full"]
    assert r.revolution_cycles() is None and r.cell(6.5) == 6.5
    assert tss.Records.parse(wrapped_records(50)).count.tolist() == [
        0,
        20,
        256,
        512,
        335,
        1,
        0,
    ]
    turn = int(round(tss.NOMINAL_REV * 300 / 310))
    rec = bytes([6, 16, 0, 0, 0, 1, 0, 0]) + bytes(
        [6, (16 - turn) & 0xFF, ((16 - turn) >> 8) & 0xFF, 0, 0, 1, 0, 0]
    )
    r = tss.Records.parse(rec)
    assert r.revolution_cycles() == turn and abs(r.cell(6.5) - 6.5 * 300 / 310) < 1e-4


def test_index_late_reaches_back_past_a_sync_record():
    kind = np.array([5, 6, 2, 6, 2, 6, 6])
    count = np.array([5467, 10, 30, 40, 17, 8, 9])
    zero = np.zeros(len(kind), np.int64)
    late = tss.Records(kind, zero, zero, count).index_late()
    assert late.tolist() == [13, 8, 17, 9]


def test_at_edge_takes_the_index_lateness_and_whole_turns():
    nominal = [95, 50, 155, 2, -58, 40]
    hit = tss.at_edge(nominal, 100, 60, late=13)
    assert hit.tolist() == [True, False, True, True, True, False]
    assert tss.at_edge([91, 104, 105], 100, late=8).tolist() == [False, True, False]


def test_syncprobe_streams_then_senses(monkeypatch, capsys, g64, tmp_path):
    cbm, drive = probe_rig(monkeypatch, g64_media(g64), 9, timeout_us=TIMEOUT_US)
    path = tmp_path / "p.npz"
    args = ["syncprobe", "--dev", "9", "--halftrack", "4", "--save", str(path)]
    out = cli.main(args + ["--table"], cbm)
    assert json.loads(capsys.readouterr().out) == out
    assert out["adapter"] == out["drive"] == "done" and out["status"] == []
    assert out["sensed"] > 0 and out["index_records"] == 2
    assert out["syncs"] >= out["stream_syncs"] and out["unmatched"] <= 1
    assert all(row["cells"] > 0 for row in out["table"])
    back = Capture.load(path)
    assert back.records is not None and len(back.positions) == out["syncs"]
    assert drive.halftrack == 4 and drive.bumps == 0


def test_syncprobe_refuses_other_models(monkeypatch, g64):
    cbm, _ = probe_rig(monkeypatch, g64_media(g64), 36, timeout_us=TIMEOUT_US)
    monkeypatch.setattr(streamprobe, "identify_model", lambda cbm, dev: "1541")
    with pytest.raises(ValueError, match="needs a 1571"):
        cli.main(["syncprobe", "--dev", "9"], cbm)


def test_sensor_pass_needs_expansion_ram():
    disk = media({2: sync_track([12] * 8, 6250, seed=1)})
    _, _, nib = rig(disk, halftrack=2, timeout_us=TIMEOUT_US, expansion=())
    with pytest.raises(TrackError, match="expansion RAM"):
        nib.sense_syncs(2)
