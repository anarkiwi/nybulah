"""Rehearse the xumer validation checklist (docs/hardware.md) on emulated drives.

A 1571 at 8, a 1581 at 9 and a 1541 at 10, with the expansion RAM listed under the
expected results, run their DOS ROMs behind xumer's simulated adapter (emurig).
Each item runs the nybulah command line: passed, failed or not emulatable (why).
"""

import argparse
import contextlib
import dataclasses
import io
import json
import pathlib
import sys
import time

import numpy as np
from tqdm import tqdm
from vagrant_moses.drive import Disk, MfmDisk
from vagrant_moses.images import D64, D71, D81, read_d64, read_d71, write_d64, write_d71
from vagrant_moses.images.d81 import read_d81, write_d81
from xumer.constants import Lines
from xumer.dos import CR

from . import cli, ramprobe
from .emurig import LAYOUT, Rig, blank
from .nibbler import DOS_TRACK, PB_PHASE, VIA2PB
from .xhost import Monitor

FORMAT = "N0:REHEARSAL,RH"
BUS_FLAGS = ("--allow-dos-bump", "--allow-disk-write", "--command-seconds", "300")
SINGLE_SIDED = (
    "vagrant-moses' 1571 leaves VIA1 PA7 (byte ready) high, so DOS 3.0 hangs in "
    "U0>M1 polling it ($9456): the 1571 formats single-sided, in 1541 mode"
)
HELD = (
    "{held} held {seconds:g} s after N reported {status}: the emulated drive left DOS"
)
SETTLE_US = 10e6
SCRATCH = 0x0300
EXPANDED = (8, 10)
OK_ERROR = 1
CLK, DATA = int(Lines.CLK), int(Lines.DATA)


@dataclasses.dataclass(frozen=True)
class Kind:
    """An image kind: its class, codec, sector count and the drive it goes in."""

    cls: type
    read: object
    write: object
    sectors: int
    dev: int


IMAGES = {
    ".d64": Kind(D64, read_d64, write_d64, 683, 10),
    ".d71": Kind(D71, read_d71, write_d71, 1366, 8),
    ".d81": Kind(D81, read_d81, write_d81, 3200, 9),
}


class NotEmulatable(Exception):
    """The item needs something the emulated bus does not model."""


class Failed(Exception):
    """The item ran and did not pass."""


def require(ok, what):
    """Failed(what) unless ok."""
    if not ok:
        raise Failed(what)


def random_image(kind, seed):
    """A seeded random image of kind with every sector readable."""
    spec = IMAGES[kind]
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, (spec.sectors, 256), dtype=np.uint8)
    return spec.cls(data, np.full(spec.sectors, OK_ERROR, np.uint8))


def medium(kind, image=None):
    """A disk for kind's drive holding image, else unformatted."""
    if image is None:
        return blank("1581" if kind == ".d81" else "1541")
    raw = IMAGES[kind].write(image)
    return MfmDisk.from_image(raw) if kind == ".d81" else Disk.from_image(raw)


def compare(got, want):
    """Sectors and error bytes that differ between two images."""
    data = int(np.any(got.data != want.data, axis=1).sum())
    errors = int((np.asarray(got.errors) != np.asarray(want.errors)).sum())
    return {"sectors_differ": data, "errors_differ": errors}


def carry(old, new):
    """Head, stepper phase and DOS's track ($22) of a 1541 or 1571 onto a new drive."""
    if old.model == "1581":
        return
    new.halftrack = old.halftrack
    new.poke(DOS_TRACK, old.read(DOS_TRACK, 1)[0])
    phase = old.read(VIA2PB, 1)[0] & PB_PHASE
    new.poke(VIA2PB, new.read(VIA2PB, 1)[0] & ~PB_PHASE | phase)


def led(lead):
    """The checklist's layout with unit lead first."""
    return {lead: LAYOUT[lead]} | LAYOUT


class Recorder:
    """Command-channel strings sent on a rig's bus, by device."""

    def __init__(self):
        self.sent = []

    def watch(self, rig):
        """Record what rig's bus carries from now."""
        note = rig.note

        def noted(target, data):
            if target is not None and target[1] == 15:
                self.sent.append((target[0], bytes(data)))
            note(target, data)

        rig.note = noted

    def memory_counts(self, op=b"M-R"):
        """The count bytes of every op command sent."""
        return [cmd[5] for _, cmd in self.sent if cmd[:3] == op and len(cmd) > 5]


class Rehearsal:
    """The checklist with its images and logs in workdir.

    Each item runs on a rig led by the drive it times: vagrant-moses runs a host
    program against its group's leader, so a drive that does not lead loses bits.
    """

    def __init__(self, workdir, rig=None, expanded=EXPANDED):
        self.expanded = tuple(expanded)
        self.workdir = pathlib.Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.recorder = Recorder()
        self.rig = rig
        self.records = []
        if rig is not None:
            self.recorder.watch(rig)

    def lead(self, unit):
        """The rig, rebuilt with unit leading: the drives start cold with their disks
        and, on a 1541 or 1571, the head where it was (carry)."""
        if self.rig is None or next(iter(self.rig.drives)) != unit:
            old = self.rig
            disks = {} if old is None else {u: d.disk() for u, d in old.drives.items()}
            self.rig = Rig(led(unit), disks, self.expanded)
            self.recorder.watch(self.rig)
            if old is not None:
                for u, drive in self.rig.drives.items():
                    carry(old.drives[u], drive)
        return self.rig

    def cli(self, *argv):
        """One nybulah command on a newly opened adapter; its return and stdout."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = cli.main([str(a) for a in argv], self.rig.adapter())
        return result, out.getvalue()

    def run(self, items=None, emit=None):
        """Run items (all by default) in order; their records."""
        items = items or list(ITEMS)
        emit = emit or (lambda line: print(line, flush=True))
        for name in tqdm(items, desc="rehearsal", unit="item", file=sys.stderr):
            lead, step = ITEMS[name]
            rec, t0 = {"item": name}, time.perf_counter()
            emu0 = None
            try:
                emu0 = self.lead(lead).bus.t
                rec |= {"result": "passed", "detail": step(self)}
            except NotEmulatable as err:
                rec |= {"result": "not emulatable", "why": str(err)}
            except Exception as err:  # pylint: disable=broad-exception-caught
                rec |= {"result": "failed", "error": f"{type(err).__name__}: {err}"}
            rec["seconds"] = round(time.perf_counter() - t0, 1)
            if emu0 is not None:
                rec["drive_seconds"] = round((self.rig.bus.t - emu0) * 1e-6, 1)
            self.records.append(rec)
            emit(json.dumps(rec, default=str))
        return self.records

    def image_round_trip(self, kind):
        """Read a known disk, write a random image to a blank one, re-read both."""
        spec = IMAGES[kind]
        drive = self.rig.drives[spec.dev]
        known = random_image(kind, 1)
        drive.insert(medium(kind, known))
        path = self.workdir / f"read{kind}"
        self.cli("read", path, "--dev", spec.dev)
        read = compare(spec.read(path.read_bytes()), known)
        drive.insert(medium(kind))
        written = random_image(kind, 2)
        source = self.workdir / f"write{kind}"
        source.write_bytes(spec.write(written))
        self.cli("write", source, "--dev", spec.dev)
        again = self.workdir / f"reread{kind}"
        self.cli("read", again, "--dev", spec.dev)
        reread = compare(spec.read(again.read_bytes()), written)
        out = {"read": read, "reread": reread}
        require(not any(read.values()) and not any(reread.values()), out)
        return out


def format_disk(dev):
    """DOS N on dev, its status, then the bus once the drive has had time to settle."""

    def step(rh):
        result, _ = rh.cli(
            "bus", *BUS_FLAGS, "--no-end-check", f'command {dev} "{FORMAT}"'
        )
        status = result["summary"][str(dev)]["status"]
        require(result["ok"], f"device {dev}: {result['summary']}")
        rh.rig.bus.idle(SETTLE_US)
        held = rh.rig.bus.lines() & (CLK | DATA)
        if held:
            names = [n for n, b in (("CLK", CLK), ("DATA", DATA)) if held & b]
            raise NotEmulatable(
                HELD.format(
                    held="+".join(names), seconds=SETTLE_US / 1e6, status=status
                )
            )
        return {"status": status} | ({"note": SINGLE_SIDED} if dev == 8 else {})

    return step


def bus_steps(rh):
    """bus reset "wait 8 9 10" "identify 8 9 10"."""
    result, _ = rh.cli("bus", "reset", "wait 8 9 10", "identify 8 9 10")
    models = {d: s["model"] for d, s in result["summary"].items()}
    require(result["ok"] and models == {str(d): m for d, m in LAYOUT.items()}, models)
    return models


def hwcheck(dev):
    """hwcheck --devs dev --fast --disk."""

    def step(rh):
        out = rh.workdir / "hwcheck"
        result, _ = rh.cli("hwcheck", "--devs", dev, "--fast", "--disk", "--out", out)
        require(not result[str(dev)]["failed"], result)
        return result

    return step


def probe(*argv):
    """A probe command's report, its capture saved in the workdir."""

    def step(rh):
        name = "-".join(str(a) for a in argv).replace("--", "")
        result, _ = rh.cli(*argv, "--save", rh.workdir / f"{name}.npz")
        return result

    return step


def monitor(dev):
    """Monitor start, R/W/J/Q, and on a 1571 the clock switch both ways."""

    def step(rh):
        model = LAYOUT[dev]
        pattern = np.random.default_rng(dev).bytes(256)
        with contextlib.closing(rh.rig.adapter()) as adapter:
            mon = Monitor(adapter, dev, model)
            with mon:
                clocks = [mon.fast]
                for fast in (True, False) if model == "1571" else ():
                    mon.set_fast(fast)
                    clocks.append(mon.fast)
                    mon.write(SCRATCH, pattern)
                    require(mon.read(SCRATCH, 256) == pattern, f"R after W at {fast}")
                mon.write(SCRATCH, pattern)
                require(mon.read(SCRATCH, 256) == pattern, "R after W")
                mon.write(SCRATCH, b"\x60")
                mon.jsr(SCRATCH)
            status = str(adapter.dos.status(dev))
        require(status.startswith("00"), f"after Q: {status}")
        if model == "1571":
            require(clocks[1:] == [True, False], f"clocks {clocks}")
        return {"retries": mon.rejects, "status": status, "fast": clocks}

    return step


def chunk13(rh):
    """Memory reads whose page chunks would end on a count of 13: none is sent."""
    rig = rh.rig
    with contextlib.closing(rig.adapter()) as adapter:
        for dev in sorted(LAYOUT):
            for addr, size in ((0x0300, CR), (0x0300, 256 + CR), (0x02F3, 2 * CR)):
                got = adapter.dos.read_memory(dev, addr, size)
                want = bytes(rig.drives[dev].read(addr, size))
                require(got == want, f"{dev}: M-R ${addr:04X}+{size}")
            got = ramprobe.read_ram(adapter, dev, 0x0300, CR)
            require(got == bytes(rig.drives[dev].read(0x0300, CR)), f"{dev}: read_ram")
    counts = rh.recorder.memory_counts()
    out = {"memory_reads": len(counts), "count_13": counts.count(CR)}
    require(counts and CR not in counts, out)
    return out


def image_item(kind):
    """The round trip of one image kind."""
    return lambda rh: rh.image_round_trip(kind)


ITEMS = {
    "format-10": (10, format_disk(10)),
    "format-8": (8, format_disk(8)),
    "format-9": (9, format_disk(9)),
    "bus": (8, bus_steps),
    "hwcheck-8": (8, hwcheck(8)),
    "hwcheck-9": (9, hwcheck(9)),
    "hwcheck-10": (10, hwcheck(10)),
    "streamprobe-8": (8, probe("streamprobe", "--dev", 8)),
    "syncprobe-8": (8, probe("syncprobe", "--dev", 8)),
    "streamprobe-9": (9, probe("streamprobe", "--dev", 9)),
    "monitor-8": (8, monitor(8)),
    "monitor-9": (9, monitor(9)),
    "monitor-10": (10, monitor(10)),
    "chunk13": (8, chunk13),
    "d64": (10, image_item(".d64")),
    "d71": (8, image_item(".d71")),
    "d81": (9, image_item(".d81")),
}


def main(argv=None):
    """python -m nybulah.rehearse --workdir DIR [ITEM...]: the records as JSON lines."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", type=pathlib.Path, required=True)
    ap.add_argument("items", nargs="*", help=f"of {', '.join(ITEMS)} (default all)")
    ap.add_argument(
        "--expanded",
        type=int,
        nargs="*",
        default=list(EXPANDED),
        help="devices with expansion RAM (1571 $6000-$7FFF, 1541 $8000-$9FFF)",
    )
    args = ap.parse_args(argv)
    unknown = sorted(set(args.items) - set(ITEMS))
    if unknown:
        ap.error(f"unknown items {unknown}")
    return Rehearsal(args.workdir, expanded=args.expanded).run(args.items or None)


if __name__ == "__main__":
    main()
