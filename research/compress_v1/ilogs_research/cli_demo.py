"""A short terminal demo for social posts (2026-12-14): Alice's Adventures in Wonderland (Project Gutenberg #11) in a text
file (title and story only, see story()); show its size (ls -lh) and first lines, zip it with the ilogs command line, show the
archive's size, unzip it, show the same lines and sizes again. `record` runs the real commands on one GPU
and stores each one's output and wall time (DATA);
`render` replays them as a terminal video (ilogs_research.cli_demo_render) with the measured times.

    sbatch slurm_scripts/il00_cli_demo.sh                    # record on one GPU: writes DATA
    python -m ilogs_research.cli_demo render                 # Playwright frames + ffmpeg: writes media/alice_cli.mp4
Run from research/compress_v1.
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ilogs_research.demos import GUT

DATA = Path("data/benchmarks/results/demos/alice_cli.json")
# The session (user's choices): ls -lh for sizes (the video shows only its size and name columns), --rm so zipping replaces
# the file, then unzip; long flag names only (user: --decompress, not -d).
CMDS = ["ls -lh", "head alice.txt", "ilogs --rm alice.txt", "ls -lh", "ilogs --decompress alice.txt.ilog",
        "head alice.txt", "ls -lh"]


def story():
    """The book as filmed: its title, then the story from CHAPTER I to THE END, without Project Gutenberg's header, front
    matter (illustration marker, author line, edition note, contents) and license; Unix line endings."""
    lines = (GUT / "alice.txt").read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    title = next(l for l in lines if l.startswith("Alice\u2019s Adventures in Wonderland"))
    a = lines.index("CHAPTER I.")
    b = len(lines) - 1 - lines[::-1].index("THE END")
    return title + "\n\n" + "\n".join(lines[a:b + 1]) + "\n"


def record():
    import torch
    text = story().encode("utf-8")
    bin_dir = str(Path(sys.executable).parent)  # the venv's ilogs entry point
    env = dict(os.environ, PATH=bin_dir + os.pathsep + os.environ["PATH"], COLUMNS="100", TERM="dumb")
    steps = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        (Path(d) / "warm.txt").write_bytes(text)  # unfilmed warm-up: kernel compilation and caches, so the filmed times are steady
        for c in ("ilogs warm.txt", "rm warm.txt", "ilogs -d warm.txt.ilog", "rm warm.txt warm.txt.ilog"):
            subprocess.run(["bash", "-c", c], cwd=d, env=env, check=True, capture_output=True)
        (Path(d) / "alice.txt").write_bytes(text)
        for c in CMDS:
            t0 = time.time()
            r = subprocess.run(["bash", "-c", c + " 2>&1"], cwd=d, env=env, capture_output=True)
            out = r.stdout.decode("utf-8", "replace")  # the archive is binary: undecodable bytes show as U+FFFD, as in a terminal
            steps.append(dict(cmd=c, out=out, rc=r.returncode, s=time.time() - t0))
            print(f"$ {c}  ({steps[-1]['s']:.1f} s, rc {r.returncode})\n{out[:400]!r}", flush=True)
            names = [n for n in ("alice.txt", "alice.txt.ilog") if (Path(d) / n).exists()]
            steps[-1]["bytes"] = {n: (Path(d) / n).stat().st_size for n in names}  # exact sizes after each step (not filmed)
        exact = (Path(d) / "alice.txt").read_bytes() == text
    assert exact and all(s["rc"] == 0 for s in steps), "the demo session failed"
    d = dict(steps=steps, exact=exact, gpu=torch.cuda.get_device_name(), host=platform.node(),
             date=time.strftime("%Y-%m-%d %H:%M"), source="Project Gutenberg #11, plain text UTF-8: title + CHAPTER I to THE END (cli_demo.story)")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(d, indent=1))
    print("wrote", DATA, "exact round trip:", exact)


if __name__ == "__main__":
    if (sys.argv[1:] or ["render"])[0] == "record":
        record()
    else:
        from ilogs_research.cli_demo_render import render
        render()
