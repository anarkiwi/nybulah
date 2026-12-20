"""Block ids a custom loader's block reader finds on each track of an image.

Loads a drive RAM dump (``tools/vice_boot.py --dump-drive``) into a simulated 1541
holding the image and calls the reader from random rotations on each track. Usage:
``python tools/loader_blocks.py IMAGE DUMP [--reader 0x58c] [--id-addr 0x8c]``.
"""

import argparse
import collections
import json
import pathlib

import numpy as np
from tqdm import tqdm
from vagrant_moses.images.image import to_g64, track_zone

from nybulah.formats.image import load
from nybulah.sim import PHASE_OFFSET, make
from nybulah.simdisk import g64_media

VIA2 = 0x1C00
MOTOR_LED = 0x0C
PCR_BYTE_READY = 0xEE
RAM_TOP = 0x800


def track_ids(media, ram, halftrack, density, args):
    """Counter of the ids the reader leaves at ``args.id_addr`` on one halftrack."""
    drive = make("1541", media, halftrack=halftrack)
    drive.write(0x100, ram[0x100:RAM_TOP])
    drive.write(0x00, ram[: args.zero_page])
    drive.poke(VIA2, MOTOR_LED | density << 5 | (halftrack + PHASE_OFFSET) & 3)
    drive.poke(VIA2 + 12, PCR_BYTE_READY)
    rng = np.random.default_rng(halftrack)
    seen = collections.Counter()
    for _ in range(args.calls):
        drive.run(int(rng.integers(0, args.spread)))
        drive.call(args.reader)
        if drive.run_until_halted(args.budget):
            seen[drive.peek(args.id_addr)] += 1
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("dump", help="drive RAM, $0000-$07FF")
    ap.add_argument("--reader", type=lambda v: int(v, 0), default=0x58C)
    ap.add_argument("--id-addr", type=lambda v: int(v, 0), default=0x8C)
    ap.add_argument(
        "--zero-page", type=lambda v: int(v, 0), default=0xA0, help="bytes restored"
    )
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--spread", type=int, default=8000, help="cycles between calls")
    ap.add_argument("--budget", type=int, default=400_000, help="cycles per call")
    ap.add_argument("--tracks", default="1-17,19-35")
    args = ap.parse_args()
    ram = pathlib.Path(args.dump).read_bytes()
    g64 = to_g64(load(args.image))
    media = g64_media(g64)
    tracks = [
        t
        for part in args.tracks.split(",")
        for t in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)
    ]
    for track in tqdm(tracks, desc="blocks", unit="trk"):
        key = 2 * track
        if key not in g64.tracks:
            continue
        density = track_zone(g64.tracks[key].speed)
        seen = track_ids(media, ram, key, density, args)
        common = sorted(i for i, n in seen.items() if n > 1)
        top = common[-1] if common else -1
        print(
            json.dumps(
                {
                    "track": track,
                    "ids": len(common),
                    "absent": [i for i in range(top + 1) if i not in seen],
                    "once": sorted(i for i, n in seen.items() if n == 1),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
