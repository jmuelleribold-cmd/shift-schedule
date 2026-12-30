"""The installation says clearly what is missing."""
from __future__ import annotations

import subprocess
import sys


def test_a_python_without_venv_is_said_so(skill, tmp_path):
    driver = "import runpy, sys, venv; venv.EnvBuilder._setup_pip = lambda *a: (_ for _ in ()).throw(__import__('subprocess').CalledProcessError(1, 'x'));" \
             f"sys.argv = ['schedule.py', 'setup']; runpy.run_path({str(skill / 'scripts' / 'schedule.py')!r}, run_name='__main__')"
    done = subprocess.run([sys.executable, "-c", driver], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 1 and "python3-venv" in done.stdout and "Traceback" not in done.stderr
