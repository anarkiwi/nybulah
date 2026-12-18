"""Tool modules run against simulated drives."""

import contextlib
import functools

from nybulah.nibbler import Nibbler


def sim_tool(monkeypatch, module, monitor):
    """Patch ``module``'s Monitor to a context over ``monitor(cbm, dev)`` and its
    Nibbler to delays shortened for simulation."""
    monkeypatch.setattr(
        module,
        "Monitor",
        lambda cbm, dev, proto: contextlib.nullcontext(monitor(cbm, dev)),
    )
    monkeypatch.setattr(
        module,
        "Nibbler",
        functools.partial(
            Nibbler, stepms=1, settle_ms=1, spinup_s=0, sleep=lambda s: None
        ),
    )


def sim_model_tool(monkeypatch, model, mon, module):
    """:func:`sim_tool` over the one monitor ``mon``, with ``module``'s
    identify_model reporting ``model``."""
    monkeypatch.setattr(module, "identify_model", lambda cbm, dev: model)
    sim_tool(monkeypatch, module, lambda cbm, dev: mon)
