"""Write the drive programs that run nybulah's XB and SRQ monitors and SRQ streams on
another host, with a manifest.json of where each loads and runs (drive addresses):
the monitors, the 1571 clock switch, the head and motor helpers (seek_1571,
mfm_1581) and the streams (stream_1571, mfmstream_1581)."""

import dataclasses
import hashlib
import json
import pathlib

from tqdm import tqdm

from . import nibbler, r1581
from .fastx import clock_code
from .link import BASE
from .monitor import drivecode

FORMAT = 1
MANIFEST = "manifest.json"
CLOCK_PROGRAMS = {"clock1_1571": False, "clock2_1571": True}
SEEK_PARAMS = tuple((n, nibbler.ZP + i) for i, n in enumerate(nibbler.PARAMS[:5]))
MFM_TAG = r1581.TAGS[r1581.MFM_CODE]
MFMSTREAM_TAG = r1581.TAGS[r1581.STREAM_CODE]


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


PROGRAMS = (
    Program("monitor_xb", "1541", "xb", (1,), "monitor"),
    Program("monitor_s4", "1571", "srq", (1, 2), "monitor"),
    Program("monitor_s4_1581", "1581", "srq", (2,), "monitor"),
    Program("clock1_1571", "1571", "srq", (1, 2), "clock"),
    Program("clock2_1571", "1571", "srq", (1, 2), "clock"),
    Program(
        "seek_1571",
        "1571",
        "srq",
        (1,),
        "prep",
        (nibbler.CODE_SIZE, nibbler.STREAM_ZP),
        (("prep", nibbler.PREP),),
        (None, SEEK_PARAMS),
    ),
    Program(
        "stream_1571",
        "1571",
        "stream",
        (2,),
        "stream",
        (nibbler.CODE_SIZE, nibbler.STREAM_ZP),
        (("stream", nibbler.CODE_BASE),),
        (None, (("revs", nibbler.STREAM_ZP), ("ticks", nibbler.STREAM_TICKS))),
    ),
    Program(
        "mfm_1581",
        "1581",
        "srq",
        (2,),
        "prep",
        (r1581.SPLIT, r1581.CODE2),
        tuple(r1581.ENTRY.items()),
        (MFM_TAG, tuple(r1581.FIELDS.items())),
    ),
    Program(
        "mfmstream_1581",
        "1581",
        "stream",
        (2,),
        "stream",
        (r1581.SPLIT, r1581.CODE2),
        (("stream", r1581.CODE_BASE),),
        (MFMSTREAM_TAG, (("list", 0), ("tmo", r1581.LIST_TMO))),
    ),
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
    return nibbler.CODE_BASE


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
        "purpose": program.purpose,
        **(
            {"target_mhz": 1 + CLOCK_PROGRAMS[program.name]}
            if program.purpose == "clock"
            else {}
        ),
        "load": load,
        "entry": min(entries.values()),
        "entries": entries,
        "segments": segs,
        "params": param_addresses(program, code, segs),
    }


def export(out, programs=PROGRAMS):
    """Write each program and manifest.json to directory out; return the manifest."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for program in tqdm(programs, desc="drive code", unit="program"):
        code = program_code(program)
        (out / f"{program.name}.bin").write_bytes(code)
        rows.append(entry(program, code))
    manifest = {"format": FORMAT, "programs": rows}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


NEEDS_ADAPTER = False


def add_arguments(ap):
    """Command line options."""
    ap.add_argument("--out", type=pathlib.Path, required=True, help="directory")


def execute(args, _cbm=None):
    """Export and print a summary as JSON."""
    manifest = export(args.out)
    out = {"out": str(args.out), "programs": [p["file"] for p in manifest["programs"]]}
    print(json.dumps(out))
    return out
