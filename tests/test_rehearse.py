"""The checklist rehearsal on emulated drives (nybulah.rehearse).

The whole rehearsal runs only with NYBULAH_REHEARSAL set; it takes many minutes.
"""

import json
import os
import types

import numpy as np
import pytest
from vagrant_moses.drive import Disk, MfmDisk

from nybulah import rehearse
from nybulah.emurig import LAYOUT, Rig

EXPECTED = dict.fromkeys(rehearse.ITEMS, "passed") | {"format-9": "not emulatable"}


def test_images_and_media():
    image = rehearse.random_image(".d64", 3)
    assert image.data.shape == (683, 256) and set(image.errors) == {1}
    assert rehearse.compare(image, image) == {"sectors_differ": 0, "errors_differ": 0}
    other = rehearse.random_image(".d64", 4)
    assert rehearse.compare(other, image)["sectors_differ"] > 600
    assert isinstance(rehearse.medium(".d81"), MfmDisk)
    disk = rehearse.medium(".d64", image)
    assert isinstance(disk, Disk) and rehearse.medium(".d71") is not None
    assert list(rehearse.led(10)) == [10, 8, 9] and rehearse.led(9)[9] == "1581"


def test_require_and_unknown_items(tmp_path):
    rehearse.require(True, "fine")
    with pytest.raises(rehearse.Failed, match="why"):
        rehearse.require(False, "why")
    with pytest.raises(SystemExit):
        rehearse.main(["--workdir", str(tmp_path), "nothing"])


def test_recorder_keeps_command_channel_counts():
    rec, seen = rehearse.Recorder(), []
    target = types.SimpleNamespace(note=lambda target, data: seen.append(data))
    rec.watch(target)
    target.note((8, 15), b"M-R\x00\x03\x0c")
    target.note((8, 2), b"data")
    target.note(None, b"M-R\x00\x03\x0d")
    assert rec.memory_counts() == [12] and len(seen) == 3


@pytest.fixture(name="rehearsal", scope="module")
def rehearsal_fixture(tmp_path_factory, dos_roms):
    rig = Rig(LAYOUT, roms=dos_roms)
    return rehearse.Rehearsal(tmp_path_factory.mktemp("rehearsal"), rig)


def test_bus_monitor_and_chunked_reads(rehearsal):
    lines = []
    records = rehearsal.run(["bus", "chunk13", "monitor-8"], emit=lines.append)
    assert [json.loads(line) for line in lines] == records
    results = {r["item"]: r["result"] for r in records}
    assert results == dict.fromkeys(results, "passed"), records
    assert records[1]["detail"]["count_13"] == 0
    assert records[2]["detail"]["fast"] == [False, True, False]


def test_failures_are_recorded(rehearsal, monkeypatch):
    def broken(_rh):
        raise rehearse.Failed("broken")

    def missing(_rh):
        raise rehearse.NotEmulatable("missing")

    monkeypatch.setitem(rehearse.ITEMS, "broken", (8, broken))
    monkeypatch.setitem(rehearse.ITEMS, "missing", (8, missing))
    records = rehearsal.run(["broken", "missing"], emit=lambda line: None)
    assert [r["result"] for r in records[-2:]] == ["failed", "not emulatable"]
    assert records[-2]["error"] == "Failed: broken" and records[-1]["why"] == "missing"


def test_a_new_leader_keeps_the_disks(rehearsal):
    rig = rehearsal.rig
    marked = np.random.default_rng(0).integers(0, 256, (683, 256), dtype=np.uint8)
    rig.drives[10].insert(rehearse.medium(".d64", rehearse.IMAGES[".d64"].cls(marked)))
    rig.drives[8].poke(0x22, 31)
    rig.drives[8].poke(0x1C00, rig.drives[8].read(0x1C00, 1)[0] & ~3 | 2)
    rig.drives[8].halftrack = 62
    moved = rehearsal.lead(10)
    assert moved is not rig and next(iter(moved.drives)) == 10
    head = moved.drives[8]
    assert head.halftrack == 62 and head.read(0x22, 1)[0] == 31
    assert head.read(0x1C00, 1)[0] & 3 == 2
    assert moved.drives[10].disk().to_image("d64") == rig.drives[10].disk().to_image(
        "d64"
    )


@pytest.mark.rehearsal
@pytest.mark.skipif(
    not os.environ.get("NYBULAH_REHEARSAL"), reason="NYBULAH_REHEARSAL is not set"
)
def test_whole_checklist(tmp_path, dos_roms):
    del dos_roms
    records = rehearse.Rehearsal(tmp_path).run(emit=print)
    assert {r["item"]: r["result"] for r in records} == EXPECTED, records


def test_main_runs_the_named_items(tmp_path, capsys, dos_roms):
    del dos_roms
    records = rehearse.main(["--workdir", str(tmp_path), "bus", "--expanded"])
    assert [r["result"] for r in records] == ["passed"]
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["item"] == "bus"
