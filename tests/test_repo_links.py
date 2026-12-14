"""Every symlink tracked in git must resolve inside the repo: GitHub Pages (Jekyll) aborts the site build on a link that
points outside it (e.g. into /data20), which took the blog down on 2026-12-14."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tracked_links():
    try:
        out = subprocess.run(["git", "ls-files", "-s"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [line.split("\t", 1)[1] for line in out.splitlines() if line.startswith("120000 ")]


def test_tracked_symlinks_stay_inside_repo():
    bad = []
    for p in _tracked_links():
        target = os.readlink(ROOT / p) if (ROOT / p).is_symlink() else ""
        dest = (ROOT / p).parent / target
        if os.path.isabs(target) or not os.path.realpath(dest).startswith(str(ROOT) + os.sep):
            bad.append(f"{p} -> {target}")
    assert not bad, "tracked symlinks leaving the repo (untrack them and add to .gitignore):\n" + "\n".join(bad)
