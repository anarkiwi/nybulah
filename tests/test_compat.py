import io
import json
import os
import pathlib
import zipfile

import numpy as np
import pytest
from vagrant_moses.images import Nib, NibEntry, gcr, read_g64, write_d64, write_nib
from vagrant_moses.images import image as images
from vagrant_moses.images.image import loads
from vagrant_moses.images.nbz import read_nbz, write_nbz
from vagrant_moses.images.samples import survey_nib
from vagrant_moses.images.nib import NIB_TRACK

from conftest import random_d64
from nybulah import cli
from nybulah.analysis.synth import simulate_flux


def test_flux_positional_phase_and_seed():
    pulses, marks = simulate_flux([1, 0, 1], 3, 1, 0.05, 300, 0.5, 1)
    cell = 1 / gcr.bit_rate(3)
    expected = np.random.default_rng(1).normal([0.5, 2.5], 0.05)
    np.testing.assert_allclose(pulses, expected * cell)
    np.testing.assert_allclose(marks, [0, 3 * cell])


def _rng_bytes(n, seed=11):
    return np.random.default_rng(seed).integers(0, 256, n, np.uint8)


def test_cli_convert_and_info(tmp_path, capsys):
    src = tmp_path / "in.d64"
    disk = random_d64(5)
    disk.data[357, 0xA2:0xA4] = list(b"ID")
    src.write_bytes(write_d64(disk))
    for suffix in (".g64", ".g71", ".p64", ".d64"):
        out = cli.main(["convert", str(src), str(tmp_path / f"out{suffix}")])
        assert out["source"] == "d64" and out["tracks"] == 35
        assert out["unformatted"] == []
    noisy = Nib([NibEntry(74, 0, _rng_bytes(NIB_TRACK))])
    (tmp_path / "noise.nib").write_bytes(write_nib(noisy))
    out = cli.main(["convert", str(tmp_path / "noise.nib"), str(tmp_path / "n.g64")])
    assert out["unformatted"] == ["37"]
    assert 74 in read_g64((tmp_path / "n.g64").read_bytes()).tracks
    assert loads((tmp_path / "out.p64").read_bytes()).kind == "p64"
    info = cli.main(["info", str(tmp_path / "out.g64"), "--layout", "cylinders"])
    assert len(info["tracks"]) == 35 and all(r["errors"] == 0 for r in info["tracks"])
    assert json.loads(capsys.readouterr().out.split("\n", 1)[0])["target"].endswith(
        "g64"
    )
    with pytest.raises(ValueError):
        cli.main(["convert", str(src), str(tmp_path / "out.txt")])


CORPUS_SUFFIXES = {".nib", ".nbz", ".nb2", ".g64", ".g71", ".p64", ".scp", ".d64"}


def _corpus_items(root):
    """``(file, zip member or None)`` of every corpus file, without reading data."""
    if not root:
        return []
    items = []
    for path in sorted(pathlib.Path(root).rglob("*")):
        if path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    items += [
                        (str(path), m) for m in archive.namelist() if m[-1] != "/"
                    ]
            except zipfile.BadZipFile:
                continue
        elif path.is_file():
            items.append((str(path), None))
    return items


def _images(name, data):
    """``(name, bytes)`` of disk images in a file, descending into zips."""
    if name.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.namelist():
                yield from _images(f"{name}:{member}", archive.read(member))
    elif pathlib.PurePath(name).suffix.lower() in CORPUS_SUFFIXES:
        yield name, data


@pytest.mark.parametrize(
    "path,member",
    _corpus_items(os.environ.get("NYBULAH_CORPUS")),
)
def test_corpus_loads(path, member):
    """Each disk image in the corpus (``NYBULAH_CORPUS``) loads and summarises."""
    if member is None:
        name, data = path, pathlib.Path(path).read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            name, data = f"{path}:{member}", archive.read(member)
    for image_name, image_data in _images(name, data):
        if not image_data:
            with pytest.raises(ValueError):
                loads(image_data, image_name)
            continue
        images.info(loads(image_data, image_name))


def test_cli_nbz_survey_disk(tmp_path):
    disk = survey_nib()
    packed = write_nbz(disk)
    assert len(packed) < len(write_nib(disk))
    halves = [entry.halftrack for entry in disk.entries]
    assert [entry.halftrack for entry in read_nbz(packed).entries] == halves
    path = tmp_path / "survey.nbz"
    path.write_bytes(packed)
    info = cli.main(["info", str(path)])
    assert info["kind"] == "nbz"
    assert [row["track"] for row in info["tracks"]] == [
        f"{half / 2:g}" for half in halves
    ]
