import numpy as np
import pytest
from vagrant_moses.images import G64, G64Track

from nybulah.sim import make
from nybulah.simdisk import g64_media, track_cells
from nybulah.simhost import SimMonitor


def test_g64_media_holds_each_track_as_cells():
    image = G64({4: G64Track(np.full(10, 0xFF, np.uint8), 3)})
    drive = make("1541", g64_media(image))
    assert track_cells(drive, 4).all() and len(track_cells(drive, 4)) == 80
    assert track_cells(drive, 70) is None


def test_sim_monitor_budget():
    drive = make("1541")
    mon = SimMonitor(drive, budget=100)
    mon.write(0x0300, bytes([0x4C, 0x00, 0x03]))
    assert mon.read(0x0300, 3) == bytes([0x4C, 0x00, 0x03])
    with pytest.raises(TimeoutError):
        mon.jsr(0x0300)
