import json
import sys
import types

import numpy as np
from vagrant_moses.images import Nib, NibEntry, gcr, write_nib
from vagrant_moses.images.image import loads
from vagrant_moses.images.nib import NIB_TRACK
from vagrant_moses.images.sector import (
    HEADER_GAP_BYTES,
    HEADER_GCR_BYTES,
    SECTOR_BYTES,
    SYNC_BYTES,
    SectorError,
    format_track,
)

from nybulah import cli
from nybulah.analysis.synth import byte_capture, simulate_capture

DISK_ID = b"AB"
BAM_ID = b"XY"
ERROR_TRACK, TAIL_TRACK, FAT_TRACK = 5, 7, 34
KILLER_HT, NOISE_HT, NOSYNC_HT = 72, 74, 76
BLOCK_START = 2 * SYNC_BYTES + HEADER_GCR_BYTES + HEADER_GAP_BYTES


def _sectors(track, seed):
    data = np.random.default_rng(seed).integers(
        0, 256, (gcr.sectors_per_track(track), 256), np.uint8
    )
    if track == 18:
        data[0, 0xA2:0xA4] = list(BAM_ID)
    return data


def _sector_start(track, sector):
    n = gcr.sectors_per_track(track)
    gap = (gcr.track_capacity(gcr.speed_zone(track)) - n * SECTOR_BYTES) // n
    return sector * (SECTOR_BYTES + gap)


def _gcr(track):
    errors = None
    if track == ERROR_TRACK:
        errors = np.full(gcr.sectors_per_track(track), SectorError.OK, np.uint8)
        errors[[2, 4]] = SectorError.DATA_CHECKSUM, SectorError.HEADER_NOT_FOUND
    out = format_track(track, _sectors(track, track), DISK_ID, errors)
    if track == TAIL_TRACK:
        out[_sector_start(track, 1) + BLOCK_START + 323] = 0
    return out


def _nib_disk():
    """Standard tracks 1-35 with errors, a tail-only bad GCR block, a fat 34/34.5/35,
    a half track, a killer, a noise and a no-sync track."""
    rng = np.random.default_rng(1)
    entries = []
    for half in range(2, 78):
        track = half // 2
        zone = gcr.speed_zone(min(track, 35))
        if half in (KILLER_HT, NOISE_HT, NOSYNC_HT):
            bits = {
                KILLER_HT: np.ones(8 * NIB_TRACK, np.uint8),
                NOISE_HT: rng.integers(0, 2, 8 * NIB_TRACK, np.uint8),
                NOSYNC_HT: simulate_capture(
                    gcr.encode_bits(rng.integers(0, 256, 5000, np.uint8)), 8 * NIB_TRACK
                ),
            }[half]
        elif track > 35 or (half % 2 and track not in (1, FAT_TRACK)):
            continue
        else:
            source = FAT_TRACK if FAT_TRACK <= half / 2 <= FAT_TRACK + 1 else track
            bits = simulate_capture(gcr.to_bits(_gcr(source)), 8 * NIB_TRACK)
        entries.append(NibEntry(half, zone, gcr.to_bytes(bits)))
    return Nib(entries)


def weak_nb2():
    """NB2 of track 18 read four times with a weak region."""
    track_bits = gcr.to_bits(_gcr(18))
    data = np.zeros((4, 4, NIB_TRACK), np.uint8)
    for k in range(4):
        cap = simulate_capture(track_bits, 8 * NIB_TRACK, weak=(20000, 400), rng=k)
        data[2, k] = gcr.to_bytes(cap)
    return loads(write_nib(Nib([NibEntry(36, 2, data)], 2, False, 4)))


def test_survey_reference(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "images"
    corpus.mkdir()
    (corpus / "disk.nib").write_bytes(write_nib(_nib_disk()))
    out = tmp_path / "survey"
    stream = np.tile(gcr.to_bits(_gcr(18)), 2)
    latched = byte_capture(stream, 7936, rng=0)
    record = types.SimpleNamespace(
        **vars(latched),
        halftrack=36,
        side=0,
        density=2,
    )
    module = types.SimpleNamespace(
        Capture=types.SimpleNamespace(load=lambda path: record)
    )
    monkeypatch.setitem(sys.modules, "nybulah.nibbler", module)
    caps = tmp_path / "caps"
    caps.mkdir()
    (caps / "read-s0-t18-0.npz").write_bytes(b"")
    result = cli.main(
        [
            "survey",
            str(corpus),
            "--out",
            str(out),
            "--workers",
            "1",
            "--captures",
            str(caps),
        ]
    )
    assert result["surveyed"] == 1 and json.loads(capsys.readouterr().out) == result
    summary = json.loads((out / "summary.json").read_text())
    assert summary["images"]["distinct"] == 1
    reference = summary["reference"]
    assert reference["tracks"] == 1 and reference["errors_capture"] == {"0": 19}
