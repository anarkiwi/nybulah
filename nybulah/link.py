"""Monitor constants and bus errors."""

BASE = 0x0500
CLOCK_HZ = 1_000_000
WATCHDOG_S = 1.0
WATCHDOG_IDLE_S = 10.0


class BusError(IOError):
    """The IEC bus is not in the state the protocol requires."""


class DriveLost(BusError):
    """The drive left the monitor (stuck in a routine, or idled out) while a session
    held DOS's zero page; DOS cannot answer its device number then (its listen and
    talk addresses are overwritten), so only a bus reset brings it back."""


class HandshakeTimeout(BusError):
    """A bus line did not reach the expected state in time."""


def protocol_for(model):
    """The single supported monitor transport for a drive model."""
    if model == "1541":
        return "s3"
    if model in ("1571", "1581"):
        return "s4"
    raise ValueError(f"unsupported drive model {model!r}")
