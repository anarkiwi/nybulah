import json

import pytest
from simtool import sim_tool
from vagrant_moses.drive import SENSOR_EDGES, SENSOR_STUCK_OFF

from nybulah import cli, homeprobe
from nybulah.nibbler import HOME_HALFTRACK, SENSOR_WALK, TrackError
from nybulah.sim import make
from nybulah.simhost import SimCBM, SimMonitor


def probe_cli(monkeypatch, model="1571", dev=8, **kw):
    drive = make(model, unit=dev, **kw)
    sim_tool(monkeypatch, homeprobe, lambda cbm, dev: SimMonitor(cbm.drive))
    return drive, SimCBM(drive, dev=dev)


def test_dry_run_never_steps(monkeypatch, capsys):
    drive, cbm = probe_cli(monkeypatch, halftrack=36)
    out = cli.main(["homeprobe"], cbm)
    assert json.loads(capsys.readouterr().out) == out
    assert out["pa0"] == [1] * homeprobe.RAW_READS and not out["sensed"]
    assert out["phase"] == 2 and out["dos_track"] == 18 and out["estimate"] == 36
    assert (out["outward_steps"], out["inward_steps"]) == (34, 0)
    assert drive.halftrack == 36 and "trace" not in out


@pytest.mark.parametrize("edge", SENSOR_EDGES)
@pytest.mark.parametrize("start", (1, 3, 9))
def test_step_finds_the_edge_and_returns(monkeypatch, start, edge):
    drive, cbm = probe_cli(monkeypatch, halftrack=start, sensor_edge=edge)
    out = cli.main(["homeprobe", "--step", "--max-steps", "7"], cbm)
    assert out["sensor_edge"] == edge and out["trace"][-1] == [HOME_HALFTRACK, 1, 0]
    assert drive.bumps == 0 == drive.inner_stops
    back = out["estimate"] or HOME_HALFTRACK
    assert drive.halftrack == back + (back & 1) == 2 * drive.peek(0x22)
    assert len(out["trace"]) <= out["outward_steps"] + out["inward_steps"] + 1
    assert out["inward_steps"] in (0, SENSOR_WALK)


def test_step_refusals(monkeypatch):
    _, cbm = probe_cli(monkeypatch, halftrack=36)
    with pytest.raises(ValueError, match="34 outward steps"):
        cli.main(["homeprobe", "--step", "--max-steps", "33"], cbm)
    _, cbm = probe_cli(monkeypatch, "1541")
    with pytest.raises(ValueError, match="needs a 1571"):
        cli.main(["homeprobe"], cbm)


def test_step_refuses_a_dead_sensor(monkeypatch):
    drive, cbm = probe_cli(monkeypatch, halftrack=36, sensor_edge=SENSOR_STUCK_OFF)
    with pytest.raises(TrackError, match="clear at halftrack 2"):
        cli.main(["homeprobe", "--step"], cbm)
    assert drive.bumps == 0
