"""nybulah's VICE bench pieces that need no emulator: trace decoding of CPU history
in VICE's documented wire format (VICE manual, "Binary Monitor"), the adapter framing
and the vicebench CLI."""

import struct

from vice_driver.history import parse_history

from nybulah import mfmstream as ms
from nybulah import r1581, vice
from nybulah import vicebench as vb


def history_body(rows):
    """CPUHISTORY response of (clock, pc, a, x, y, opcode bytes) rows: registers PC,
    A, X, Y, SP, FL, LIN, CYC as the manual lays them out."""
    out = struct.pack("<I", len(rows))
    for clock, pc, a, x, y, op in rows:
        regs = [(3, pc), (0, a), (1, x), (2, y), (4, 0xFF), (5, 0x24), (53, 0), (54, 0)]
        item = struct.pack("<H", len(regs))
        item += b"".join(struct.pack("<BBH", 3, rid, v) for rid, v in regs)
        item += struct.pack("<QB", clock, 4) + bytes(op) + bytes(4 - len(op))
        out += bytes([len(item)]) + item
    return out


NAMES = {"PC": 3, "A": 0, "X": 1, "Y": 2, "SP": 4, "FL": 5, "LIN": 53, "CYC": 54}
LDA_WD, STA_SDR, BIT_ICR, LDX_WD3, STX_SDR, NOP = (
    (0xAD, 0x00, 0x60),
    (0x8D, 0x0C, 0x40),
    (0x2C, 0x0D, 0x40),
    (0xAE, 0x03, 0x60),
    (0x8E, 0x0C, 0x40),
    (0xEA,),
)


def sample_history():
    return parse_history(
        history_body(
            [
                (100, 0x0400, 0x00, 0, 0, LDA_WD),
                (104, 0x0403, 0x83, 0, 0, BIT_ICR),
                (108, 0x0406, 0x83, 0, 0, LDX_WD3),
                (112, 0x0409, 0x83, 0x5A, 0, STX_SDR),
                (116, 0x040C, 0x83, 0x5A, 0, STA_SDR),
                (120, 0x040F, 0x83, 0x5A, 0, NOP),
            ]
        ),
        NAMES,
    )


def test_io_trace_and_summary():
    trace = vb.io_trace(sample_history())
    assert [r["reg"] for r in trace] == ["WDCMD", "ICR", "WDDAT", "SDR", "SDR"]
    lines = vb.summarise(trace, limit=1)
    assert lines[0].split() == ["0", "$0400", "WDCMD", "$83"]
    assert lines[1].split()[-2:] == ["SDR", "$83"]
    assert vb.summarise([]) == []


def test_wd_commands_gaps():
    """A command, a DRQ status, three data writes: the gap after the second write."""
    sta_cmd, sta_dat = (0x8D, 0x00, 0x60), (0x8D, 0x03, 0x60)
    h = parse_history(
        history_body(
            [
                (0, 0x0300, 0x88, 0, 0, sta_cmd),
                (10, 0x0303, 0x00, 0, 0, LDA_WD),
                (14, 0x0306, 0x83, 0, 0, sta_dat),
                (80, 0x0309, 0x83, 0, 0, sta_dat),
                (180, 0x030C, 0x83, 0, 0, sta_dat),
                (190, 0x030F, 0x83, 0, 0, LDA_WD),
                (194, 0x0312, 0x80, 0, 0, NOP),
            ]
        ),
        NAMES,
    )
    cmds = vb.wd_commands(h)
    assert len(cmds) == 1
    cmd = cmds[0]
    assert (
        cmd["command"] == "$88" and cmd["first_drq"] == 10 and cmd["first_data"] == 14
    )
    assert (cmd["data"], cmd["max_gap"], cmd["status"]) == (3, 100, "$80")
    assert cmd["max_gap_pcs"] == "0309 030C"


def test_adapter_raw_parses_as_a_stream():
    """Received bytes with CLK reads frame as the adapter's output: metadata escaped,
    data zero escaped, the done code at the end."""
    data = [ms.M_START, 0x00, 0x55, 0x40]
    lines = [0x00, 0xC7, 0xC7, 0x87]
    raw = vice.adapter_raw(data, lines)
    assert raw == bytes([0, ms.M_START, 0, 0, 0x55, 0, 0x40, 0, 0x80])
    got = ms.MfmStream.parse(raw)
    assert (got.adapter, got.drive_end) == ("done", "done")


def test_stream_code_places_list_and_tmo():
    code = bytes(3) + vb.STREAM_TAG + bytes(r1581.SPLIT + 10)
    block = ms.command_list([ms.entry(ms.OP_READ_TRACK, 39, rep=2)])
    (lo_at, lo), (hi_at, hi) = vb.stream_code(code, block, 20, 0x0782)
    assert (lo_at, hi_at, len(hi)) == (r1581.CODE_BASE, 0x0782, len(code) - r1581.SPLIT)
    assert lo[7 : 7 + len(block)] == block and lo[7 + vb.TAG_TMO] == 20


def test_loader(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"\x01\x02")
    assert vb.loader(tmp_path)("x") == b"\x01\x02"
    assert vb.loader() is vb.drivecode


def test_main_prints_report(monkeypatch, capsys):
    monkeypatch.delenv(vice.IMAGE_ENV, raising=False)
    calls = []
    monkeypatch.setattr(vb, "writes", lambda *a, **k: calls.append((a, k)) or {"w": 1})
    monkeypatch.setattr(vb, "stream", lambda *a, **k: calls.append((a, k)) or {"s": 2})
    assert vb.main(["writes", "--workdir", "w", "--cylinder", "3"]) == {"w": 1}
    argv = [
        "stream",
        "--workdir",
        "w",
        "--image",
        "vice:x",
        "--code2",
        "0x782",
        "--head",
        "4",
        "--peers",
        "--index-waits",
        "9",
    ]
    assert vb.main(argv) == {"s": 2}
    assert calls[0] == (("w", None, 3, 0), {"image": vice.DEFAULT_IMAGE})
    args, kw = calls[1]
    assert args[0] == "w"
    assert kw == {
        "code2": 0x782,
        "under": None,
        "head_writes": 4,
        "peers": True,
        "index_waits": 9,
        "image": "vice:x",
    }
    assert '"s": 2' in capsys.readouterr().out


def test_j_command_is_the_burst_the_monitor_reads_into_ptr():
    assert vb.j_command(0x0300) == bytes([0x00, 0x03, 0, 0, ord("J")])


def test_first_keep_spans_start_to_the_first_keepalive():
    rows = [
        {"clock": c, "reg": r, "value": v}
        for c, r, v in [
            (5, "ICR", 0x83),
            (10, "SDR", 0x04),
            (40, "PRB", 0x14),
            (300, "SDR", 0x14),
            (900, "SDR", 0x14),
        ]
    ]
    assert vb.first_keep(rows) == 290
    assert vb.first_keep(rows[:3]) is None
    assert vb.first_keep(rows[3:]) is None
