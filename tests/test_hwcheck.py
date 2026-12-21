import json

from simtool import sim_tool

from nybulah import hwcheck
from nybulah.sim import make
from nybulah.link import WATCHDOG_IDLE_S
from nybulah import simsrq, simx


def two_drives():
    cbm = simsrq.make(dev=8)
    cbm.attach(10, make(unit=10))
    return cbm


def run(cbm, tmp_path, *extra):
    argv = ["--size", "512", "--reps", "1", "--out", str(tmp_path)]
    argv += ["--recover-timeout", "0.01", *extra]
    summary = hwcheck.main(argv, cbm)
    (log,) = tmp_path.glob("hwcheck-*.jsonl")
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert lines[-1]["summary"] == summary
    return summary, lines


def test_session_covers_both_models_and_absent_drive(tmp_path):
    summary, lines = run(two_drives(), tmp_path, "--devs", "8", "10", "9")
    s8, s10, s9 = summary["8"], summary["10"], summary["9"]
    assert s8["model"] == "1571" and s8["ram"] == [[0x6000, 0x8000]]
    assert s10["model"] == "1541" and s10["ram"] == [[0x8000, 0xA000]]
    assert s8["bench_s4"]["errors"] == 0 and s8["alias_s4"] == []
    assert s10["skipped"] == ["bench_s3"]
    assert s9["failed"] == ["identify", "ramprobe"]
    assert any("recover_error" in r for r in lines if r.get("dev") == 9)


def test_failed_transfer_recovers_and_continues(tmp_path):
    cbm = two_drives()
    cbm.unplug(3)
    summary, lines = run(cbm, tmp_path, "--devs", "8", "10")
    assert summary["8"]["failed"] == ["bench_s4"] and summary["8"]["alias_s4"]
    (bad,) = [r for r in lines if r.get("ok") is False]
    assert (
        bad["recovered"].startswith("73,") and "drive left the monitor" in bad["error"]
    )
    assert summary["10"]["failed"] == [] and summary["10"]["skipped"] == ["bench_s3"]


def test_s3_session(tmp_path):
    summary, _ = run(simx.adapter("s3", device=10), tmp_path, "--devs", "10")
    assert summary["10"]["bench_s3"]["errors"] == 0 and summary["10"]["alias_s3"] == []


def test_disk_survey_step(tmp_path, monkeypatch):
    import numpy as np

    from vagrant_moses.images import D64, d64_to_g64
    from nybulah.simdisk import g64_media
    from nybulah.simhost import SimMonitor

    image = D64(np.zeros((683, 256), np.uint8))
    drive = make("1541", g64_media(d64_to_g64(image, progress=False)), unit=10)
    sim_tool(monkeypatch, hwcheck, lambda cbm, dev: SimMonitor(cbm.drives[dev]))
    summary, _ = run(simx.SimX(drive, dev=10), tmp_path, "--devs", "10", "--disk")
    zones = summary["10"]["disk"]["zones"]
    assert [z["sectors_ok"] for z in zones] == [21, 19, 18, 17]
    assert summary["10"]["disk"]["rpm"] is None
    saved = sorted(p.name for p in tmp_path.glob("hwcheck-*/dev10/*.npz"))
    assert saved[0] == "locate-s0-t18-0.npz" and len(saved) == 5
    assert "survey-s0-t18-0.npz" in saved


def test_s4_session_benches_1571_at_both_clocks(tmp_path):
    from nybulah.sim import IdleDOSDrive

    cbm = simsrq.make(dev=8, rise=1.0)
    IdleDOSDrive(cbm.bus)
    summary, _ = run(cbm, tmp_path, "--devs", "8", "--fast")
    s = summary["8"]
    assert not {"bench_s4", "bench_s4_2mhz"} & set(s["failed"] + s["skipped"])
    for step in ("bench_s4", "bench_s4_2mhz"):
        assert s[step]["errors"] == 0 and s[step.replace("bench", "alias")] == []


def test_1581_session(tmp_path, monkeypatch):
    from nybulah import r1581
    from nybulah.simdisk import mfm_media, place_head

    jobs = []
    monkeypatch.setattr(
        r1581, "invalidate", lambda cbm, dev, sleep=None: jobs.append(dev) or True
    )
    monkeypatch.setattr(r1581.time, "sleep", lambda s: None)
    drive = make("1581", mfm_media(20), unit=9)
    place_head(drive, 17)
    cbm = simsrq.SimSRQ(drive, dev=9, timeout_us=WATCHDOG_IDLE_S * 1e6)
    cbm.budget = 20_000_000
    summary, _ = run(cbm, tmp_path, "--devs", "9", "--disk", "--size", "8192")
    s9 = summary["9"]
    assert s9["model"] == "1581" and s9["failed"] == []
    assert s9["bench_s4"]["errors"] == 0 and s9["bench_s4"]["addr"] == 0x0C00
    assert s9["disk"]["estimate"] == 17 and s9["disk"]["source"] == "id"
    assert jobs == [9]
    assert drive.wd.bumps == 0 and drive.wd.cylinder == 17
