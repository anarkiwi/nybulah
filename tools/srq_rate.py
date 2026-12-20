"""Drive-bound s4 read rate in co-simulation, per drive clock.

Times two block reads on the timed 1571 and differences them, so per-block costs
cancel; prints drive cycles per byte (send period plus burst overhead) and bytes/s.
A failed block check prints "fails".
"""

import argparse
import json

from tqdm import tqdm

from nybulah import simsrq
from nybulah.simmodel import adapter_for
from nybulah.xhost import Monitor
from xumer.errors import XumerError

BASE = 0x6000


def per_byte(fast, small=512, large=2048):
    """Drive cycles per byte read, or None if the block check fails."""
    cbm = simsrq.make(1.0, rise=1.0, dev=9)
    try:
        with adapter_for(cbm) as adapter, Monitor(adapter, 9, "1571") as mon:
            if fast:
                mon.set_fast(True)
            cbm.drive.write(BASE, bytes(range(256)) * (large // 256))
            cycles = []
            for n in (small, large):
                start = cbm.drive.cycles
                mon.read(BASE, n)
                cycles.append(cbm.drive.cycles - start)
    except XumerError:
        return None
    return (cycles[1] - cycles[0]) / (large - small)


def main(argv=None):
    """CLI: one JSON line per clock."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    for fast in tqdm((False, True), desc="srq rate", unit="run"):
        cyc = per_byte(fast)
        hz = 2e6 if fast else 1e6
        row = {"mhz": hz / 1e6}
        row |= (
            {"cycles_per_byte": round(cyc, 2), "bytes_per_s": round(hz / cyc)}
            if cyc
            else {"fails": True}
        )
        print(json.dumps(row))


if __name__ == "__main__":
    main()
