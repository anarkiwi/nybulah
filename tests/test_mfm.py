import pathlib

import numpy as np
import pytest
from vagrant_moses.images import mfm
from vagrant_moses.images.crc import SYNC3, crc16
from vagrant_moses.images.mfm import Flag
from vagrant_moses.images.sector import SectorError as E

from nybulah.analysis.mfm import (
    BYTE_US,
    ST_CRC,
    ST_DELETED,
    ST_LOST,
    ST_RNF,
    compare_revolutions,
    decode_ids,
    decode_reads,
    false_syncs,
    plan_track,
    read_track_view,
    rle,
    runs,
    size_code,
    unrle,
    wd_write_sector,
    wd_write_track,
)

REFRAME = pathlib.Path(__file__).parent / "data" / "rt1581" / "reframe-1581-39.npz"

CYL, SIDE = 7, 1
PITCH = 2 * (12 + 3) + 7 + 22 + 3 + 512 + 35


def _data(seed=0, sectors=10):
    return np.random.default_rng(seed).integers(0, 256, (sectors, 512), np.uint8)


def _specs(seed=0, **errors):
    return mfm.standard_layout(CYL, SIDE, _data(seed), errors.get("errors"))


def test_rle_tokens():
    dr = np.array([1, 2, 3, 3, 3, 3, 4, 4, 5] + [9] * 300, np.uint8)
    image = rle(dr)
    assert list(image) == [129, 1, 2, 4, 3, 131, 4, 4, 5, 9, 0]
    back = unrle(image)
    assert np.array_equal(back, dr[:10])
    long = np.arange(300).astype(np.uint8) % 7
    assert np.array_equal(unrle(rle(np.append(long, 0x4E))), np.append(long, 0x4E))
    for bad in ([], [1, 0xF7]):
        with pytest.raises(ValueError):
            rle(bad)


def test_write_track_semantics():
    dr = np.array(
        [0x4E] * 4 + [0x00] * 2 + [0xF5] * 3 + [0xFE, 1, 0, 1, 2, 0xF7, 0xF6, 0x4E],
        np.uint8,
    )
    data, mark = wd_write_track(dr, 24)
    crc = crc16(np.array([0xFE, 1, 0, 1, 2], np.uint8), SYNC3)
    assert list(data[6:9]) == [0xA1] * 3 and mark[6:9].all()
    assert list(data[14:16]) == [crc >> 8, crc & 0xFF]
    assert data[16] == 0xC2 and mark[16] and mark.sum() == 4
    assert (data[17:] == 0x4E).all()


def test_plan_reproduces_layout():
    specs = _specs()
    specs[0].data = np.full(512, 0xE5, np.uint8)
    specs[1].data[:4] = [0xF5, 0xF6, 0xF7, 0xF5]
    specs[2].bad_data_crc = True
    specs[2].data &= 0x7F
    specs[3].deleted = True
    plan = plan_track(specs)
    assert [w[1] for w in plan.writes] == [2, 4, 5, 6, 7, 8, 9, 10]
    assert plan.writes[1][3] and len(plan.image) < 2 * 512
    data, mark = wd_write_track(unrle(plan.image))
    for c, r, payload, deleted in plan.writes:
        rec = mfm.decode_track(data, mark).sectors
        pos = int(rec["id_pos"][rec["r"] == r][0]) + mfm.ID_BYTES
        data, mark = wd_write_sector(data, mark, pos, payload, deleted)
        assert c == CYL
    assert np.array_equal(data, plan.data) and np.array_equal(mark, plan.mark)
    direct, _ = mfm.encode_track(specs)
    differ = np.flatnonzero(direct != plan.data)
    assert (plan.data[differ] == mfm.LOGIC_ONES).all() and len(differ) == 8
    track = mfm.decode_track(plan.data, plan.mark, True, CYL, SIDE)
    assert list(track.sectors["error"]) == [1, 1, 5] + [1] * 7
    assert track.sectors["flags"][3] == Flag.DELETED


def test_plan_rejects_unwritable():
    specs = _specs()
    specs[2].bad_data_crc = True
    specs[2].data[0] = 0xF7
    with pytest.raises(ValueError):
        plan_track(specs)
    specs = _specs()
    specs[0].r = 0xF5
    with pytest.raises(ValueError):
        plan_track(specs)
    specs = _specs()
    specs[4].bad_id_crc = True
    specs[4].data &= 0x7F
    plan = plan_track(specs)
    assert 5 not in [w[1] for w in plan.writes]
    crc_bytes = plan.data[
        mfm.decode_track(plan.data, plan.mark).sectors["id_pos"][4] + 5 :
    ][:2]
    assert not np.isin(crc_bytes, mfm.WRITE_CODES).any()


def test_decode_ids_and_reads():
    ids = np.array([[CYL, SIDE, r, 2, 0, 0] for r in (1, 2, 2, 12)], np.uint8)
    status = np.array([0, ST_CRC, 0, 0], np.uint8)
    us = 1000.0 + BYTE_US * np.array([50, 659, 1268, 1877])
    track = decode_ids(ids, status, us, [1000.0, 201000.0], CYL, SIDE)
    rec = track.sectors
    assert list(rec["id_pos"]) == [50, 659, 1268, 1877]
    assert list(rec["error"]) == [E.OK, E.HEADER_CHECKSUM, E.OK, E.OK]
    assert rec["flags"][3] == Flag.FOREIGN and rec["flags"][2] == 0
    payload = _data()[0]
    reads = [
        (CYL, 1, payload, 0),
        (CYL, 2, payload, ST_CRC),
        (CYL, 3, payload, ST_RNF),
        (CYL, 4, payload, ST_RNF | ST_CRC),
        (CYL, 5, payload, ST_DELETED),
        (CYL, 6, payload[:256], ST_LOST),
    ]
    track = decode_reads(reads, SIDE)
    assert list(track.sectors["error"]) == [1, 5, 2, 9, 1, 9]
    assert (
        track.sectors["flags"][4] == Flag.DELETED
        and track.sectors["flags"][5] == Flag.ODD_SIZE
    )
    data, errors = mfm.best_sectors([track], CYL, SIDE)
    assert np.array_equal(data[0], payload[:256]) and np.array_equal(
        data[3], payload[256:]
    )
    assert list(errors[::2]) == [1, 5, 2, 9, 1, 9, 2, 2, 2, 2]
    with pytest.raises(ValueError):
        size_code(300)


def test_compare_revolutions_weak():
    specs = _specs()
    revs = []
    for k in range(3):
        if k == 2:
            specs[4].data = specs[4].data.copy()
            specs[4].data[100:103] ^= 0xFF
        data, _ = mfm.encode_track(specs)
        if k == 1:
            data[47 + 3 * PITCH : 47 + 3 * PITCH + 2] = 0
        revs.append(mfm.decode_track(data, cylinder=CYL, side=SIDE))
    agree, weak = compare_revolutions(revs)
    stable = {int(a["r"]): bool(a["stable"]) for a in agree}
    assert stable == {r: r not in (4, 5) for r in range(1, 11)}
    five = agree[agree["r"] == 5][0]
    assert five["variants"] == 2 and five["ok"] == 3 and five["reads"] == 3
    assert agree[agree["r"] == 4][0]["reads"] == 2
    assert len(weak) == 1 and weak[0]["rev"] == 2
    assert (weak[0]["start"], weak[0]["end"]) == (100, 103)
    assert list(runs([0, 1, 1, 0, 1])[0]) == [1, 4]


def _word(c):
    return int("".join(map(str, c)), 2)


def test_false_syncs_find_off_phase_sync_patterns():
    """Valid MFM never carries a sync in phase; data whose cells hold 0x5224 or 0x4489
    off phase is where Read Track re-frames; gap and sync fill carry none."""
    assert false_syncs(np.zeros(512, np.uint8)).size == 0
    assert false_syncs(np.full(64, mfm.GAP_BYTE, np.uint8)).size == 0
    assert false_syncs([0x12]).size == 0
    hit = false_syncs([0x00, 0x29], prev=1)
    assert hit.tolist() == [15] and hit[0] % 2
    assert _word(mfm.cells([0x00, 0x29], prev=1)[15:31]) in mfm.SYNC_CELLS
    rng = np.random.default_rng(0)
    assert false_syncs(rng.integers(0, 256, 512, dtype=np.uint8), 1).size


def _field(body, after):
    """Read Track view of 12 $00, three A1*, body, its CRC and after, from the byte
    after the last A1*; (bytes, cells between deliveries)."""
    crc = crc16(np.asarray(body, np.uint8), SYNC3)
    data = np.r_[np.zeros(12), [mfm.A1] * 3, body, crc >> 8, crc & 0xFF, after]
    mark = np.zeros(len(data), bool)
    mark[12:15] = True
    view, ends = read_track_view(data.astype(np.uint8), mark)
    i = int(np.searchsorted(ends, 16 * 16))
    return view[i:], np.diff(ends[i - 1 :])


def test_read_track_view_frames_and_reframes():
    """In phase a sync run reads $14 (the C2 pattern across $00 A1*, its clock bits at
    the old phase) then two A1, the third A1* restarting 5 cells on without a byte."""
    data = np.r_[np.full(20, mfm.GAP_BYTE), np.zeros(12), [mfm.A1] * 3, mfm.IDAM]
    mark = np.isin(np.arange(len(data)), [32, 33, 34])
    view, ends = read_track_view(data.astype(np.uint8), mark)
    assert view.tobytes() == bytes([0x4E] * 20 + [0] * 12 + [0x14, 0xA1, 0xA1, 0xFE])
    assert ends[32] - ends[31] == 11 and ends[33] - ends[32] == 21
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, 600, dtype=np.uint8)
    view, ends = read_track_view(noise)
    assert ends[-1] <= 16 * len(noise) and (np.diff(ends) != 16).any()
    assert not np.array_equal(view[: len(noise)], noise[: len(view)])


@pytest.mark.xfail(
    reason="vagrant-moses: the WD1772 timing constants in Python (DRQ_WINDOW)",
    strict=True,
)
def test_read_track_view_matches_the_1581():
    """1581 cylinder 39 Read Track: side 0 sector 1's data (an off-phase C2 at byte 9.6)
    and side 1 sector 1's ID (one at byte 4.4) read as modelled, or with the byte
    before a short DRQ interval lost to a drive reading within DRQ_WINDOW."""
    from vagrant_moses.drive import DRQ_WINDOW  # pylint: disable=no-name-in-module

    hw = np.load(REFRAME)
    for body, after, got, short in (
        (np.r_[mfm.DAM, hw["ref"]], [0xFF], hw["data_exact"], hw["data_short"]),
        ([mfm.IDAM, 39, 1, 1, 2], [mfm.GAP_BYTE] * 20, hw["id_exact"], hw["id_short"]),
    ):
        view, gaps = _field(body, after)
        assert np.array_equal(view[: len(got)], got)
        i = int(np.flatnonzero(gaps < 16)[0])
        assert 4 * gaps[i] <= DRQ_WINDOW
        assert np.array_equal(np.delete(view, i - 1)[: len(short)], short)
