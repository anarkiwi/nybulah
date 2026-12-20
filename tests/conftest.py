import os
import pathlib
import shutil
import tempfile

import numpy as np
import pytest
from vagrant_moses.images import D64, d64_to_g64
from vagrant_moses.roms import RomFetchError, drive_rom

from nybulah.nibbler import Nibbler
from nybulah.sim import make
from nybulah.simhost import SimMonitor

WORKDIR_ENV = "NYBULAH_VICE_WORKDIR"


def random_d64(seed=1, tracks=35):
    rng = np.random.default_rng(seed)
    n = {35: 683, 40: 768}[tracks]
    return D64(rng.integers(0, 256, (n, 256), dtype=np.uint8))


def rig(model="1541", media=None, **kw):
    """(drive, nibbler) over a SimMonitor, delays shortened for simulation."""
    drive = make(model, media, **kw)
    nib = Nibbler(
        SimMonitor(drive),
        model,
        stepms=1,
        settle_ms=1,
        spinup_s=0,
        sleep=lambda s: None,
    )
    return drive, nib.open()


@pytest.fixture(name="image", scope="session")
def image_fixture():
    return random_d64()


@pytest.fixture(name="g64", scope="session")
def g64_fixture(image):
    return d64_to_g64(image, progress=False)


@pytest.fixture(name="make_rig")
def make_rig_fixture():
    return rig


@pytest.fixture(name="dos_roms", scope="session")
def dos_roms_fixture():
    """The drives' DOS ROMs from vagrant-moses' cache or mirror; skips when offline."""
    roms = {}
    try:
        roms = {model: drive_rom(model) for model in ("1541", "1571", "1581")}
    except RomFetchError as err:
        pytest.skip(f"DOS ROMs unavailable: {err}")
    return roms


@pytest.fixture(name="workdir")
def workdir_fixture(tmp_path):
    """A directory Docker can bind: under NYBULAH_VICE_WORKDIR when set."""
    base = os.environ.get(WORKDIR_ENV)
    if base is None:
        yield tmp_path
        return
    path = pathlib.Path(tempfile.mkdtemp(dir=base))
    yield path
    shutil.rmtree(path, ignore_errors=True)
