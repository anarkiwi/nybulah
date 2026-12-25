"""Emulated raw copy (nybulah.emucopy).

NYBULAH_VORPAL_G64 names a Vorpal-protected image (G64, NBZ or any image
``formats.load`` reads) for the whole-disk copy; with NYBULAH_VICE_IMAGE set too,
the image and its copy are cold-booted in VICE and must reach the same screen.
"""

import importlib
import json
import os
import pathlib
import sys

import numpy as np
import pytest
from vagrant_moses.images import G64, G64Track
from vagrant_moses.images.g64 import write_g64
from vagrant_moses.images.gcr import encode, to_bytes
from vagrant_moses.images.image import to_g64

from nybulah import emucopy, vice
from nybulah.formats.image import load
from nybulah.nibbler import TrackError

FIXTURE_ENV = "NYBULAH_VORPAL_G64"
LONG_BYTES = 7757
BOOT_SECONDS = 600.0  # emulated: longer than reading a whole disk at KERNAL speed


def long_track(seed):
    """Density 3 GCR data behind one sync, longer than a 300 rpm revolution and with
    nothing a write could trim."""
    data = np.random.default_rng(seed).integers(0, 256, 6204, dtype=np.uint8)
    return G64Track(np.concatenate(([0xFF, 0xFF], encode(data))).astype(np.uint8), 3)


def long_image(path):
    """Two :func:`long_track` tracks, written to ``path``."""
    path.write_bytes(write_g64(G64({2: long_track(1), 4: long_track(2)})))
    return path


def sync_track(ones):
    """Alternating bits after one run of ``ones`` ones; two bits of the alternation
    stand in for each one a shorter run lacks, so the track stays 2016 bits."""
    post = np.tile([1, 0, 0, 1], 300)[:1197]
    pre = np.tile([0, 1], 400 + (10 - ones) // 2)
    bits = np.concatenate((pre, np.ones(ones), [0], post)).astype(np.uint8)
    return G64Track(to_bytes(bits), 3)


def test_fit_rpm():
    nominal = G64({2: G64Track(np.zeros(7692, np.uint8), 3)})
    assert emucopy.fit_rpm(nominal, 0.0) == 300.0
    long = G64(
        {2: G64Track(np.zeros(7766, np.uint8), 3), 70: G64Track(np.zeros(10), 0)}
    )
    rpm = emucopy.fit_rpm(long, 0.004)
    assert rpm == pytest.approx(300 * 7692.3 / 7766 * 0.996, abs=0.1)
    assert 300 * 7692.3 / rpm * 0.996 >= 7766


def test_compare_reports_mismatch_and_missing():
    data = np.arange(400, dtype=np.uint8)
    ref = G64({2: G64Track(data, 3), 4: G64Track(data, 3)})
    got = G64({2: G64Track(np.roll(data, 7), 3), 6: G64Track(data, 3)})
    rows = {r["track"]: r for r in emucopy.compare(ref, got)}
    assert rows["1"]["match"] and rows["1"]["delta"] == 0
    assert rows["2"] == {"track": "2", "match": False, "missing": "got"}
    assert rows["3"] == {"track": "3", "match": False, "missing": "ref"}
    bad = G64({2: G64Track(data[::-1].copy(), 3)})
    assert not emucopy.compare(ref, bad)[0]["match"]
    filled = G64({2: G64Track(np.concatenate((data, np.full(20, 0x55, np.uint8))), 3)})
    row = emucopy.compare(ref, filled)[0]
    assert row["match"] and row["delta"] == 160 and row["mismatched"] == 0
    short = G64({2: G64Track(data[:-20].copy(), 3)})
    row = emucopy.compare(ref, short)[0]
    assert not row["match"] and row["mismatched"] == 0
    synced, missed = (sync_track(ones) for ones in (10, 8))
    row = emucopy.compare(G64({2: synced}), G64({2: missed}))[0]
    assert not row["match"] and row["mismatched"] and row["loose"] == 0


def test_long_tracks_copy_on_a_slow_drive(tmp_path, capsys):
    image = long_image(tmp_path / "long.g64")
    out = tmp_path / "out"
    summary = emucopy.main([str(image), str(out), "--tracks", "2"])
    assert summary == {
        "ok": True,
        "orig_mismatched": [],
        "copy_mismatched": [],
        "failed": [],
    }
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == summary
    report = json.loads((out / "report.json").read_text())
    assert [r["attempts"] for r in report["write"]] == [1, 1]
    assert report["rpm"] == emucopy.fit_rpm(to_g64(load(out / "orig.g64")))
    assert all(0 < r["delta"] < 0.02 * r["bits"] for r in report["copy_vs_orig"])
    copied = to_g64(load(out / "copy.g64"))
    assert sorted(copied.tracks) == [2, 4]
    assert all(len(t.data) > LONG_BYTES for t in copied.tracks.values())
    assert sorted(p.name for p in (out / "copy-caps").iterdir())


def test_long_tracks_do_not_fit_at_300_rpm(tmp_path):
    with pytest.raises(TrackError, match="do not fit"):
        emucopy.copy(long_image(tmp_path / "long.g64"), tmp_path, 2, 300.0, 0.02, False)


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get(FIXTURE_ENV), reason=f"{FIXTURE_ENV} names no image"
)
def test_vorpal_copy_boots(workdir):
    """Every track of the copy holds the capture, which holds the image but for missed
    short syncs; the copy boots as the image does."""
    report = emucopy.copy(os.environ[FIXTURE_ENV], workdir / "copy")
    assert report["ok"], json.dumps(report)
    assert all(r["loose"] == 0 for r in report["orig_vs_ref"]), json.dumps(report)
    image = os.environ.get(vice.IMAGE_ENV)
    if not image:
        pytest.skip(f"{vice.IMAGE_ENV} names no VICE image: boot not checked")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tools"))
    boot = importlib.import_module("vice_boot").boot

    ref = workdir / "copy" / "ref.g64"
    ref.write_bytes(write_g64(to_g64(load(os.environ[FIXTURE_ENV]))))
    screens = []
    for path in (ref, workdir / "copy" / "copy.g64", workdir / "copy" / "copy.g64"):
        rows, screen = boot(
            path,
            workdir,
            BOOT_SECONDS,
            6,
            'LOAD"*",8,1\r',
            extra=["-ntsc"],
            image=image,
        )
        assert rows[-1]["d011"] & 0x10, "display off: still loading"
        screens.append(screen)
    assert screens[0] == screens[1] == screens[2]
    assert any(line.strip(".@ ") for line in screens[0])
