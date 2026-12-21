"""Shared runner for tool modules exposing add_arguments(ap) and execute(args, cbm)."""

import argparse
import contextlib

from xumer.adapter import Adapter
from xumer.errors import DeviceNotPresent

from .link import protocol_for


def adapter_model(cbm, dev):
    """DOS banner or ROM identification, cached by device for this session."""
    if dev not in cbm.dos.models:
        found = cbm.dos.drives([dev], hash_rom=False)
        if not found:
            raise DeviceNotPresent(f"device {dev} absent")
        if not found[0].model:
            cbm.dos.drives([dev])
    model = cbm.dos.models.get(dev)
    if model not in ("1541", "1571", "1581"):
        raise ValueError(f"device {dev}: unsupported drive {model!r}")
    return model


def run(module, args, cbm=None):
    """Execute a tool module against cbm, or a freshly opened adapter."""
    needs = getattr(module, "needs_adapter", None)
    if not (needs(args) if needs else getattr(module, "NEEDS_ADAPTER", True)):
        return module.execute(args, cbm)
    if cbm is None:
        cbm = Adapter.open(raw=True)
    with contextlib.closing(cbm):
        for field in ("transport", "protocol"):
            if hasattr(args, field) and getattr(args, field) is None:
                model = (
                    adapter_model(cbm, args.dev)
                    if isinstance(cbm, Adapter)
                    else cbm.drive.model
                )
                setattr(args, field, protocol_for(model))
        return module.execute(args, cbm)


def standalone(module, argv=None, cbm=None):
    """python -m entry point for a tool module."""
    ap = argparse.ArgumentParser(description=module.__doc__)
    module.add_arguments(ap)
    return run(module, ap.parse_args(argv), cbm)
