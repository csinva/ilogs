"""The docs notes (docs/content/args.toml) must match the code: every CLI option, API parameter, public name, model and
ILOGS_* variable documented, nothing stale, no internal coder id on a page. Rebuild with `python docs/build.py`."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pdoc")


def test_docs_match_code():
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "docs" / "build.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
