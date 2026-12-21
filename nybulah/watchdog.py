"""Verify idle monitor exit, DOS service and monitor restart without RESET."""

import json

from tqdm import tqdm
from xumer.stage2 import VECTOR_BYTES, VECTORS

from .link import BusError, WATCHDOG_IDLE_S, WATCHDOG_S
from .tool import adapter_model
from .xhost import Monitor


def add_arguments(ap):
    """Select the drive."""
    ap.add_argument("--dev", type=int, required=True)


def check_status(cbm, dev):
    """Require a normal DOS answer, including after monitor exit."""
    status = cbm.dos.status(dev)
    if status.code:
        raise BusError(f"device {dev}: {status}")
    return str(status)


def execute(args, cbm):
    """Only Q initiates the fast close handshake. An idle exit returns to DOS."""
    dev = args.dev
    model = adapter_model(cbm, dev)
    expected = cbm.dos.read_memory(dev, VECTORS, VECTOR_BYTES)
    with tqdm(total=3, desc=f"watchdog #{dev}", unit="check") as progress:
        monitor = Monitor(cbm, dev, model).start()
        if monitor.read(VECTORS, VECTOR_BYTES) != expected:
            raise BusError("monitor and DOS vectors differ")
        progress.update()
        cbm.clock.sleep(WATCHDOG_IDLE_S + WATCHDOG_S)
        if monitor.session.transport == "srq":
            cbm.iec.unlisten()
        status = check_status(cbm, dev)
        progress.update()
        fresh = Monitor(cbm, dev, model).start()
        try:
            if fresh.read(VECTORS, VECTOR_BYTES) != expected:
                raise BusError("vectors differ after restart")
        finally:
            fresh.stop()
        final = check_status(cbm, dev)
        progress.update()
    result = {"dev": dev, "model": model, "after_idle": status, "after_quit": final}
    print(json.dumps(result))
    return result
