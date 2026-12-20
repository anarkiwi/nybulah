import pathlib

import numpy as np
import pytest
from vagrant_moses.images import regions
from vagrant_moses.images.diskmap import Cls, Kind, Stability, _passes, disk_map
from vagrant_moses.images.regions import parse

from nybulah import survey
from nybulah.nibbler import Capture

DATA = pathlib.Path(__file__).parent / "data"
DECODE_ERRORS = [
    Kind.HDR_CHECKSUM,
    Kind.HDR_GCR,
    Kind.HDR_MARK,
    Kind.DATA_GCR,
    Kind.DATA_ORPHAN,
    Kind.BLOCK_OTHER,
]


def test_hw_blank_disk_shows_only_read_errors():
    image = survey.DiskImage("capture", survey.load_captures(DATA / "hw"))
    dmap = disk_map(image, bins=128)
    r = dmap.regions
    odd = r[(r["cls"] > Cls.STANDARD) & (r["cls"] != Cls.FAULT)]
    assert not (odd["stability"] == Stability.INTRINSIC).any()
    slips = r[r["kind"] == Kind.CAPTURE_FAULT]
    assert (slips["stability"] == Stability.TRANSIENT).all() and (
        slips["detail"] != 0
    ).all()
    once = odd[odd["stability"] == Stability.UNCONFIRMED]
    assert np.isin(once["kind"], DECODE_ERRORS).all()
    twice = dmap.keys[dmap.revs > 1]
    shaky = odd[odd["stability"] == Stability.UNSTABLE]
    assert np.isin(shaky["track"], twice).all()
    assert np.isin(shaky["kind"], DECODE_ERRORS + [Kind.DISAGREE]).all()
    for reg in odd[odd["stability"] == Stability.TRANSIENT]:
        mine = slips[(slips["track"] == reg["track"]) & (slips["rev"] == reg["rev"])]
        reach = reg["start_bit"] - (
            reg["detail"] if reg["kind"] == Kind.DATA_ORPHAN else 0
        )
        assert ((mine["start_bit"] < reg["end_bit"]) & (mine["end_bit"] > reach)).any()
    assert set(np.unique(dmap.grid)) <= {Cls.STANDARD, Cls.HEADER, Cls.DATA, Cls.WEAK}


@pytest.fixture(name="dev10", scope="module")
def dev10_fixture():
    caps = {}
    for side in ("a", "b"):
        for key, found in survey.load_captures(DATA / "hw" / "dev10" / side).items():
            caps.setdefault(key, []).extend(found)
    return caps, disk_map(survey.DiskImage("capture", caps), bins=128)


def test_hw_rereads_of_a_clean_disk_agree(dev10):
    caps, dmap = dev10
    assert dmap.revs.tolist() == [len(caps[k]) for k in dmap.keys]
    r = dmap.regions
    assert not (r["kind"] == Kind.DISAGREE).any()
    splice = r[r["stability"] == Stability.UNSTABLE]
    assert set(splice["track"].tolist()) == {6}
    assert (splice["kind"] == Kind.ZERO_SPAN).all()
    cap = Capture.load(DATA / "hw" / "dev10" / "a" / "read-s0-t03-0.npz")
    rev = cap.revolution_bytes()
    assert (cap.data[rev + 1 :] != cap.data[1:-rev]).sum() == len(splice) == 1
    assert set(np.unique(r["kind"])) <= {
        Kind.SYNC,
        Kind.HEADER,
        Kind.DATA,
        Kind.GAP,
        Kind.ZERO_SPAN,
    }


def test_hw_capture_passes_are_whole_revolutions(dev10):
    caps, dmap = dev10
    keys = [k for k in dmap.keys if len(caps[k]) > 2]
    measured = survey.measure_image(survey.DiskImage("capture", caps))
    for key in keys:
        ref = measured.parsed[key]
        best = measured.best[key][0]
        for cap in caps[key]:
            if cap is best:
                continue
            (rev,) = _passes(ref, cap)
            rev = parse(rev)
            assert len(rev.sync_start) == len(ref.sync_start)
            assert sorted(rev.hdr[rev.block_kind == regions.Block.HEADER, 2]) == sorted(
                ref.hdr[ref.block_kind == regions.Block.HEADER, 2]
            )
