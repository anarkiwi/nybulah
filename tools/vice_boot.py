"""Boot a disk image in VICE with a true-drive 1541 and report where it ends up.

Types the load command at READY, runs --seconds of emulated time, sampling the C64
and drive PCs, VIC mode and text screen. Usage:
``python tools/vice_boot.py --workdir DIR IMAGE`` (DIR: an existing directory Docker
can bind, which receives a copy of IMAGE).
"""

import argparse
import collections
import json
import os
import pathlib
import shutil

from tqdm import tqdm

from vice_driver import C64_NTSC_HZ, C64_PAL_HZ, wait_for_store
from vice_driver.binmon import CHECK_STORE, MEMSPACE_MAIN, BinmonTimeout
from vice_driver.display import parse_display_response, parse_palette_response
from vice_driver.vice import Vice

from nybulah.vice import DEFAULT_IMAGE, IMAGE_ENV

KEY_WAIT = 0xE5CD
KEY_COUNT, KEY_BUFFER_SIZE = 0xC6, 0x289
HZ = {"ntsc": C64_NTSC_HZ, "pal": C64_PAL_HZ}
DRIVE8 = 1
DRIVE_RAM = 0x800


def screen_text(mon):
    """The VIC's current text screen as 25 lines of printable ASCII."""
    bank = 3 - (mon.mem_get(0xDD00, 0xDD00)[0] & 3)
    base = bank * 0x4000 + (mon.mem_get(0xD018, 0xD018)[0] >> 4) * 0x400
    codes = mon.mem_get(base, base + 999)
    chars = "".join(
        chr(c + 64) if 0 < c < 27 else chr(c) if 32 <= c < 64 else "." if c else "@"
        for c in (b & 0x7F for b in codes)
    )
    return [chars[i : i + 40] for i in range(0, 1000, 40)]


def screenshot(mon, path):
    """The VIC-II's visible frame as a PNG (binary monitor display/palette get)."""
    frame = parse_display_response(mon.display_get())
    if frame.bits_per_pixel != 8:
        raise ValueError(f"display is {frame.bits_per_pixel} bpp, expected 8")
    frame.save_png(path, parse_palette_response(mon.palette_get()), crop_inner=True)


def sample(vice):
    """PCs, VIC registers and screen of a stopped emulator."""
    vic = vice.mon.mem_get(0xD011, 0xD012) + vice.mon.mem_get(0xD020, 0xD021)
    port = vice.mon.mem_get(0x1C00, 0x1C00, memspace=DRIVE8)[0]
    return {
        "drive_density": port >> 5 & 3,
        "drive_phase": port & 3,
        "pc": vice.registers(MEMSPACE_MAIN)["PC"],
        "drive_pc": vice.registers(DRIVE8)["PC"],
        "d011": vic[0],
        "border": vic[2] & 15,
        "background": vic[3] & 15,
    }


def trace_port(vice, limit, timeout):
    """Every drive write to VIA2 port B: (drive clock, density, halftrack delta
    from the first write, drive PC), until ``limit`` writes or ``timeout``."""
    cp = vice.mon.checkpoint_set(
        0x1C00, op=CHECK_STORE, stop_when_hit=True, memspace=DRIVE8
    ).checknum
    rows, phase, half = [], None, 0
    try:
        for _ in tqdm(range(limit), desc="port", unit="wr"):
            try:
                vice.mon.wait_for_checkpoint(cp, timeout)
            except BinmonTimeout:
                break
            port = vice.mon.mem_get(0x1C00, 0x1C00, memspace=DRIVE8)[0]
            if phase is not None:
                half += {1: 1, 3: -1}.get((port - phase) & 3, 0)
            phase = port & 3
            pc = vice.registers(DRIVE8)["PC"]
            row = (vice.clock(DRIVE8), port >> 5 & 3, half, pc)
            if not rows or row[1:3] != rows[-1][1:3]:
                rows.append(row)
    finally:
        vice.mon.checkpoint_delete(cp)
    return rows


def type_command(mon, text):
    """Type ``text`` at an input prompt, a keyboard buffer at a time, and run until
    the KERNAL has read all of it."""
    size = mon.mem_get(KEY_BUFFER_SIZE, KEY_BUFFER_SIZE)[0]
    for at in range(0, len(text), size):
        mon.keyboard_feed(text[at : at + size])
        if not mon.mem_get(KEY_COUNT, KEY_COUNT)[0]:
            raise RuntimeError("the keyboard buffer did not take the text")
        wait_for_store(mon, KEY_COUNT, 0)


def boot(
    path,
    workdir,
    seconds,
    steps,
    command,
    trace=0,
    extra=(),
    dump=None,
    shot=None,
    feeds=(),
    hz=C64_NTSC_HZ,
    **container,
):  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    """Samples taken every ``seconds / steps`` of emulated time (``hz`` CPU cycles a
    second) while a copy of the disk image at ``path`` in ``workdir`` boots on unit 8.
    """
    disk = pathlib.Path(workdir) / pathlib.Path(path).name
    shutil.copy(path, disk)
    try:
        with Vice(
            {8: ("1541", str(disk))},
            timeout=120.0,
            extra=extra,
            **container,
        ) as vice:
            if not vice.run_until(MEMSPACE_MAIN, KEY_WAIT, 180.0):
                regs = vice.registers(MEMSPACE_MAIN)
                tail = vice.container.logs()[-1500:]
                raise RuntimeError(f"no READY: PC {regs['PC']:#06x}\n{tail}")
            type_command(vice.mon, command)
            for clock, density, half, pc in (
                trace_port(vice, trace, 60.0) if trace else []
            ):
                print(
                    json.dumps(
                        {
                            "clock": clock,
                            "density": density,
                            "half": half,
                            "drive_pc": hex(pc),
                        }
                    )
                )
            rows = []
            typed = dict(feeds)
            for step in tqdm(range(steps), desc="boot", unit="step"):
                if step in typed:
                    vice.mon.keyboard_feed(typed[step])
                vice.mon.run_cycles(round(seconds / steps * hz))
                rows.append(sample(vice))
                if dump:
                    ram = vice.mon.mem_get(0, DRIVE_RAM - 1, memspace=DRIVE8)
                    pathlib.Path(f"{dump}-{len(rows):03d}.bin").write_bytes(ram)
            screen = screen_text(vice.mon)
            if shot:
                screenshot(vice.mon, shot)
        return rows, screen
    finally:
        disk.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument(
        "--workdir", required=True, help="existing directory Docker can bind"
    )
    ap.add_argument(
        "--vice-image",
        default=os.environ.get(IMAGE_ENV, DEFAULT_IMAGE),
        help="the VICE image (the Dockerfile's test-vice stage)",
    )
    ap.add_argument("--seconds", type=float, default=60.0, help="emulated time")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--trace", type=int, default=0, help="drive port writes to log")
    ap.add_argument("--video", choices=("ntsc", "pal"), default="ntsc")
    ap.add_argument("--quiet", action="store_true", help="omit the screen")
    ap.add_argument(
        "--feed",
        action="append",
        default=[],
        help="STEP:TEXT typed before that sample step (repeatable)",
    )
    ap.add_argument("--screenshot", help="save the final frame as a PNG")
    ap.add_argument(
        "--dump-drive", help="save drive RAM at each step as PREFIX-NNN.bin"
    )
    ap.add_argument("--command", default='LOAD"*",8,1\r')
    args = ap.parse_args()
    rows, screen = boot(
        args.image,
        args.workdir,
        args.seconds,
        args.steps,
        args.command,
        args.trace,
        [f"-{args.video}"],
        args.dump_drive,
        args.screenshot,
        [(int(f.split(":", 1)[0]), f.split(":", 1)[1]) for f in args.feed],
        HZ[args.video],
        image=args.vice_image,
    )
    for row in rows:
        print(json.dumps({k: hex(v) if "pc" in k else v for k, v in row.items()}))
    pages = collections.Counter(r["pc"] >> 8 for r in rows)
    print(json.dumps({"c64_pc_pages": {hex(p): n for p, n in pages.items()}}))
    if not args.quiet:
        print("\n".join(line.rstrip() for line in screen).rstrip())


if __name__ == "__main__":
    main()
