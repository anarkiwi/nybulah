import json
import sys
import types

import numpy as np
from vagrant_moses.images import gcr, write_nib
from vagrant_moses.images.samples import survey_nib, survey_track

from nybulah import cli
from nybulah.analysis.synth import byte_capture


def test_survey_reference(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "images"
    corpus.mkdir()
    (corpus / "disk.nib").write_bytes(write_nib(survey_nib()))
    out = tmp_path / "survey"
    stream = np.tile(gcr.to_bits(survey_track(18)), 2)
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
