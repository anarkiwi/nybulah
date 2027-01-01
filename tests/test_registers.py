"""drive/'s register files match retrochipmap."""

import os
import pathlib
import subprocess
import sys

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "drive" / "registers.sh"


def test_register_files_are_current():
    env = os.environ | {"PYTHON": sys.executable}
    subprocess.run([SCRIPT, "--check"], check=True, env=env)
