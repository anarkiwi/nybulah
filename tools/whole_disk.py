"""Whole-disk D81 round trip on the simulated 1581 over s4: write every side by SRQ
(Write Track, Write Sector, streamed verify), read the disk back over the stream, and
compare the images byte for byte. Prints wall and simulated time as JSON."""

import argparse
import json
import os
import time

from vagrant_moses.drive import MfmDisk

from nybulah import disk1581
from nybulah.simmodel import stream_drive
from nybulah.vicebench import random_d81


def _phase(cbm, fn):
    wall, sim = time.perf_counter(), cbm.now
    out = fn()
    return out, time.perf_counter() - wall, (cbm.now - sim) * 1e-6


def round_trip(seed=3, progress=True):
    """Write a random D81 to a blank disk and read it back; returns the report."""
    cbm, drive = stream_drive(MfmDisk({}))
    drive.motor(True)
    drive.home(0)
    image = random_d81(seed)
    written, write_s, write_sim = _phase(
        cbm, lambda: disk1581.write_disk(drive, image, progress=progress)
    )
    got, read_s, read_sim = _phase(
        cbm, lambda: disk1581.read_disk(drive, progress=progress)
    )
    drive.close()
    drive.mon.stop()
    drive.mon.cbm.close()
    return {
        "byte_exact": got.data.tobytes() == image.data.tobytes(),
        "sector_errors": int((got.errors != 1).sum()),
        "verified": written["verified"],
        "mismatched": written["mismatched"],
        "write_s": round(write_s, 1),
        "read_s": round(read_s, 1),
        "total_s": round(write_s + read_s, 1),
        "simulated_s": round(write_sim + read_sim, 1),
        "loadavg": os.getloadavg(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3, help="random D81 seed")
    parser.add_argument("--limit", type=float, help="fail if total_s is over this")
    args = parser.parse_args(argv)
    report = round_trip(args.seed)
    print(json.dumps(report))
    over = args.limit is not None and report["total_s"] > args.limit
    clean = report["byte_exact"] and not report["sector_errors"]
    return 0 if clean and not over else 1


if __name__ == "__main__":
    raise SystemExit(main())
