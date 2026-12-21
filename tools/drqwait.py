"""Longest wait of a WD read byte for its data register read, per 1581 read path.

drive/mfm.s (readsec, Read Address) and drive/mfmstream.s streams (Read Track, Read
Sector, Read Address) run on the simulated 1581 without the lost-data window at each
--rpm; JSON lines of the native WD1772's drq_wait in cycles against its window.
"""

import argparse
import json

import numpy as np
from tqdm import tqdm
from vagrant_moses.drive import MfmDisk
from vagrant_moses.images import mfm
from vagrant_moses.wd1772 import DRQ_WINDOW

from nybulah import r1581, simsrq
from nybulah.link import WATCHDOG_IDLE_S
from nybulah.monitor import Monitor

DEV = 9
D81_BYTES = 80 * 2 * mfm.SECTORS * mfm.SECTOR_BYTES
UNWINDOWED = {"drq_window": 0}


def formatted(rpm):
    """A D81's worth of random sectors without $F5-$F7, spinning at rpm."""
    data = np.random.default_rng(0).integers(0, 0xF5, D81_BYTES, dtype=np.uint8)
    disk = MfmDisk.from_image(data.tobytes(), "d81")
    disk.rpm = rpm
    return disk


def ram_drive(disk):
    """(sim drive, Mfm1581) on drive/mfm.s over SRQ."""
    cbm = simsrq.make(
        model="1581",
        dev=DEV,
        timeout_us=WATCHDOG_IDLE_S * 1e6,
        disk=disk,
        wd=UNWINDOWED,
    )
    cbm.budget = 20_000_000
    mon = Monitor(cbm, DEV, "s4", clock=lambda: cbm.now * 1e-6)
    mon.start()
    return cbm.drive, r1581.Mfm1581(mon, sleep=lambda s: None, spinup_s=0).open()


def stream_drive(disk):
    """(sim drive, Mfm1581) streaming over SRQ on the timed 1581."""
    cbm = simsrq.make(
        model="1581",
        dev=DEV,
        streaming=True,
        timeout_us=WATCHDOG_IDLE_S * 1e6,
        disk=disk,
        wd=UNWINDOWED,
    )
    mon = Monitor(cbm, DEV, "s4", clock=lambda: cbm.now * 1e-6)
    mon.start()
    return cbm.drive, r1581.Mfm1581(mon, sleep=lambda s: None, spinup_s=0).open()


def placed(make, disk, cylinder, side):
    """A drive from make with its head on cylinder, side."""
    sim, drive = make(disk)
    drive.motor(True)
    drive.home(cylinder)
    drive.seek(cylinder)
    drive.side(side)
    return sim, drive


def measure(sim, op):
    """op()'s longest read byte wait."""
    sim.wd.drq_wait = 0
    op()
    return sim.wd.drq_wait


def run(rpm, cylinder=20, side=0):
    """Longest waits per read path at rpm."""
    disk = formatted(rpm)
    sim, drive = placed(ram_drive, disk, cylinder, side)
    out = {
        "readsec": max(
            measure(sim, lambda r=r: drive.read_sector(cylinder, r))
            for r in range(1, mfm.SECTORS + 1)
        ),
        "readaddr": measure(sim, drive.read_id),
    }
    sim, drive = placed(stream_drive, disk, cylinder, side)
    out["stream_track"] = measure(sim, lambda: drive.read_track(2))
    out["stream_sectors"] = measure(
        sim, lambda: drive.read_sectors(cylinder, 1, mfm.SECTORS)
    )
    out["stream_ids"] = measure(sim, lambda: drive.read_ids(mfm.SECTORS))
    return out


def main():
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rpm", type=float, nargs="+", default=[297.0, 300.0, 303.0])
    ap.add_argument("--cylinder", type=int, default=20)
    args = ap.parse_args()
    worst = 0
    for rpm in tqdm(args.rpm, desc="rpm", unit="speed"):
        row = {"rpm": rpm} | run(rpm, args.cylinder)
        worst = max([worst] + [v for k, v in row.items() if k != "rpm"])
        tqdm.write(json.dumps(row))
    print(json.dumps({"worst": worst, "window": DRQ_WINDOW}))


if __name__ == "__main__":
    main()
