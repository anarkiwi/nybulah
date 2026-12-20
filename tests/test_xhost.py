"""Client operations through xumer's real host stack."""

import json

import pytest
from xumer.adapter import Adapter
from xumer.errors import DeviceNotPresent
from xumer.fake import FakeBackend, FakeBoard
from xumer.fakedrive import FakeDrive

from nybulah import cli, ramprobe, simsrq, simx, xhost
from nybulah.monitor import DriveLost, open_session
from nybulah.simmodel import adapter_for


def test_bus_session(capsys):
    board = FakeBoard.full()
    board.register(8, FakeDrive("1541"))
    adapter = Adapter.open(
        raw=True, backend=FakeBackend(board.clock, [board]), clock=board.clock
    )
    with pytest.raises(DeviceNotPresent):
        ramprobe.identify_model(adapter, 9)
    report = cli.main(
        ["bus", "reset", "identify 8", "command 8 I0", "dir 8", "status 8"], adapter
    )
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert report["ok"], rows
    assert report["summary"]["8"]["model"] == "1541"
    assert any("HELLO" in line for line in rows[3]["files"])
    assert report["bus"]["low"] == ["CLK"]


@pytest.mark.parametrize(
    "model,protocol,addr",
    [("1541", "s3", 0x8000), ("1571", "s4", 0x6000), ("1581", "s4", 0x0C00)],
)
def test_bench_default(model, protocol, addr):
    factory = simx.make if model == "1541" else simsrq.make
    cbm = factory(model=model, dev=8)
    adapter = adapter_for(cbm)
    out = cli.main(["bench", "--size", "100", "--reps", "1"], adapter)
    assert out["protocol"] == protocol and out["addr"] == addr
    assert out["errors"] == 0 and out["read"]["bytes"] == 100


def test_watchdog_restarts_and_protects_saved_state():
    sim = simsrq.make(model="1571", dev=8)
    with adapter_for(sim) as adapter:
        with pytest.raises(ValueError, match="needs s4"):
            open_session(adapter, 8, "s3")
        with xhost.Monitor(adapter, 8, "1571") as mon:
            adapter.clock.sleep(11)
            assert mon.read(0x500, 16) == mon.code[:16]
            mon.holding = "capture"
            adapter.clock.sleep(11)
            with pytest.raises(DriveLost, match="idle watchdog") as lost:
                mon.read(0x500, 16)
            assert lost.value.recovered.startswith("73,")
            assert not mon.running and mon.holding is None
