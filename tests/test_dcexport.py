import hashlib
import json
import struct

import pytest

from nybulah import cli, dcexport, simsrq
from nybulah import drivecode as layout
from nybulah.monitor import BASE, Monitor, drivecode
from nybulah.sim import PA_2MHZ, VIA1


@pytest.fixture(name="manifest")
def fixture_manifest(tmp_path):
    return tmp_path, dcexport.export(tmp_path)


def by_file(manifest):
    return {p["file"]: p for p in manifest["programs"]}


def end(program, k=0):
    seg = program["segments"][k]
    return seg["address"] + seg["size"]


def test_files_match_manifest_and_drive_code(manifest):
    out, m = manifest
    assert json.loads((out / dcexport.MANIFEST).read_text()) == m
    for p in m["programs"]:
        code = (out / p["file"]).read_bytes()
        assert hashlib.sha256(code).hexdigest() == p["sha256"]
        assert len(code) == p["size"] == sum(s["size"] for s in p["segments"])
        offsets = [s["offset"] for s in p["segments"]]
        sizes = [s["size"] for s in p["segments"]]
        assert offsets == [sum(sizes[:i]) for i in range(len(sizes))]
        if p["purpose"] != "clock":
            assert code == drivecode(p["file"].removesuffix(".bin"))


def test_programs_fit_beside_their_monitor(manifest):
    p = by_file(manifest[1])
    for name in ("monitor_xb", "monitor_s4", "monitor_s4_1581"):
        assert p[f"{name}.bin"]["load"] == BASE and end(p[f"{name}.bin"]) <= 0x0800
    for name in ("clock1_1571", "clock2_1571"):
        assert p[f"{name}.bin"]["load"] == end(p["monitor_s4.bin"])
        assert end(p[f"{name}.bin"]) <= 0x0800
    for name in ("seek_1571", "stream_1571", "mfm_1581", "mfmstream_1581"):
        assert end(p[f"{name}.bin"]) <= BASE
    assert end(p["stream_1571.bin"], 1) <= 0x100
    assert (
        p["stream_1571.bin"]["params"]["revs"]
        == p["stream_1571.bin"]["segments"][1]["address"]
    )
    for name in ("mfm_1581", "mfmstream_1581"):
        assert p[f"{name}.bin"]["segments"][1]["address"] >= end(
            p["monitor_s4_1581.bin"]
        )


@pytest.mark.parametrize(
    "name,param,tag",
    [("mfm_1581", "arg", b"NYMF"), ("mfmstream_1581", "list", b"NYMS")],
)
def test_parameter_blocks_follow_their_tags(manifest, name, param, tag):
    out, m = manifest
    p = by_file(m)[f"{name}.bin"]
    code = (out / p["file"]).read_bytes()
    at = p["params"][param] - p["load"]
    assert code[at - len(tag) : at] == tag


def test_clock_programs_switch_a_1571(manifest):
    out, m = manifest
    p = by_file(m)
    cbm = simsrq.make(1.0, dev=9)
    mon = Monitor(cbm, 9, "s4", code=(out / "monitor_s4.bin").read_bytes())
    mon.start()
    for name, fast in (("clock2_1571", True), ("clock1_1571", False)):
        prog = p[f"{name}.bin"]
        assert prog["target_mhz"] == 1 + fast
        mon.write(prog["load"], (out / prog["file"]).read_bytes())
        mon.link.send(b"J" + struct.pack("<H", prog["entry"]))
        mon.link.use_clock(fast)
        mon.link.response(3)
        assert bool(cbm.drive.peek(VIA1 + 1) & PA_2MHZ) == fast
    mon.stop()


def test_cli_writes_without_an_adapter(tmp_path, capsys):
    out = cli.main(["drivecode", "--out", str(tmp_path / "dc")])
    assert out["programs"] == [f"{p.name}.bin" for p in dcexport.PROGRAMS]
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == out
    assert (tmp_path / "dc" / dcexport.MANIFEST).is_file()


def test_layout_errors():
    assert layout.segments(b"\0" * 3, 0x300, (512, 0x60)) == [
        {"address": 0x300, "offset": 0, "size": 3}
    ]
    with pytest.raises(ValueError, match="outside"):
        layout.address_of([{"address": 0x300, "offset": 0, "size": 3}], 3)
    tagged = layout.Program("x", "1581", "srq", (2,), "prep", params=(b"NYZZ", ()))
    with pytest.raises(ValueError, match="NYZZ"):
        layout.param_addresses(tagged, b"\0", [])
