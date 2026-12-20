"""Write the drive programs that run nybulah's XB and SRQ monitors and SRQ streams on
another host, with a manifest.json of where each loads and runs (drive addresses):
the monitors, the 1571 clock switch, the head and motor helpers (seek_1571,
mfm_1581) and the streams (stream_1571, mfmstream_1581)."""

import json
import pathlib

from tqdm import tqdm
from xumer.drivecode import MANIFEST

from . import nibbler, r1581
from .drivecode import MONITORS, Program, entry, program_code

FORMAT = 1
SEEK_PARAMS = tuple((n, nibbler.ZP + i) for i, n in enumerate(nibbler.PARAMS[:5]))
MFM_TAG = r1581.TAGS[r1581.MFM_CODE]
MFMSTREAM_TAG = r1581.TAGS[r1581.STREAM_CODE]


PROGRAMS = MONITORS + (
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
