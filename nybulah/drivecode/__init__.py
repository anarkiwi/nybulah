"""Drive binaries, address layout and shared manifest rows."""

import dataclasses
import hashlib
import os
import pathlib
from importlib import resources

from ..fastx import clock_code
from ..link import BASE

CODE_BASE = 0x0300


def _drivecode_dirs():
    """The package's drivecode, then $NYBULAH_DRIVECODE (bins built in an image)."""
    yield resources.files("nybulah.drivecode")
    if os.environ.get("NYBULAH_DRIVECODE"):
        yield pathlib.Path(os.environ["NYBULAH_DRIVECODE"])


def drivecode(name):
    """Return an assembled drive program."""
    for d in _drivecode_dirs():
        f = d.joinpath(f"{name}.bin")
        if f.is_file():
            return f.read_bytes()
    raise FileNotFoundError(f"{name}.bin: build drive/ or set NYBULAH_DRIVECODE")


def program_names():
    return {f.name for d in _drivecode_dirs() if d.is_dir() for f in d.iterdir()}


CLOCK_PROGRAMS = {"clock1_1571": False, "clock2_1571": True}


@dataclasses.dataclass(frozen=True)
class Program:  # pylint: disable=too-many-instance-attributes
    """One exported program: its facts, and how its bytes split into segments.

    ``params`` is (tag, ((name, offset), ...)): offsets count from the byte after
    tag in the code, or are drive addresses when tag is None.
    """

    name: str
    model: str
    transport: str
    clock: tuple
    purpose: str
    split: tuple = ()
    entries: tuple = ()
    params: tuple = (None, ())


MONITORS = (
    Program("monitor_xb", "1541", "xb", (1,), "monitor"),
    Program("monitor_s4", "1571", "srq", (1, 2), "monitor"),
    Program("monitor_s4_1581", "1581", "srq", (2,), "monitor"),
    Program("clock1_1571", "1571", "srq", (1, 2), "clock"),
    Program("clock2_1571", "1571", "srq", (1, 2), "clock"),
)


def program_code(program):
    """The program's bytes: assembled drive code, or the clock switch routine."""
    if program.name in CLOCK_PROGRAMS:
        return clock_code(CLOCK_PROGRAMS[program.name])
    return drivecode(program.name)


def load_address(program):
    """Where the program's first byte goes: a clock switch right after monitor_s4."""
    if program.purpose == "monitor":
        return BASE
    if program.purpose == "clock":
        return BASE + len(drivecode("monitor_s4"))
    return CODE_BASE


def segments(code, load, split=()):
    """``[{address, offset, size}]``: the first ``split[0]`` bytes at load and the rest
    (if any) at ``split[1]``; without split the whole program at load."""
    if not split or len(code) <= split[0]:
        return [{"address": load, "offset": 0, "size": len(code)}]
    size, rest = split
    return [
        {"address": load, "offset": 0, "size": size},
        {"address": rest, "offset": size, "size": len(code) - size},
    ]


def address_of(segs, offset):
    """Drive address of a file offset."""
    for s in segs:
        if s["offset"] <= offset < s["offset"] + s["size"]:
            return s["address"] + offset - s["offset"]
    raise ValueError(f"offset {offset} is outside the program")


def param_addresses(program, code, segs):
    """Drive address of each parameter."""
    tag, fields = program.params
    base = 0
    if tag is not None:
        at = code.find(tag)
        if at < 0:
            raise ValueError(f"{program.name} lacks the {tag.decode()} tag")
        base = address_of(segs, at + len(tag))
    return {name: base + at for name, at in fields}


def entry(program, code):
    """Manifest entry for program with code (bytes)."""
    load = load_address(program)
    segs = segments(code, load, program.split)
    entries = dict(program.entries) or {program.purpose: load}
    return {
        "file": f"{program.name}.bin",
        "sha256": hashlib.sha256(code).hexdigest(),
        "size": len(code),
        "model": program.model,
        "transport": program.transport,
        "clock": list(program.clock),
        **(
            {"target_mhz": 1 + CLOCK_PROGRAMS[program.name]}
            if program.purpose == "clock"
            else {}
        ),
        "purpose": program.purpose,
        "load": load,
        "entry": min(entries.values()),
        "entries": entries,
        "segments": segs,
        "params": param_addresses(program, code, segs),
    }
