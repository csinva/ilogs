"""A short terminal demo for social posts (2026-12-14): Alice's Adventures in Wonderland (Project Gutenberg #11) in a text
file; show its size and first lines, zip it with the ilogs command line, show the archive's size, unzip it, show the same
lines and size again. `record` runs the real commands on one GPU and stores each one's output and wall time (DATA);
`render` replays them as a terminal video (ilogs_research.cli_demo_render) with the measured times.

    sbatch slurm_scripts/il00_cli_demo.sh                    # record on one GPU: writes DATA
    python -m ilogs_research.cli_demo render                 # Playwright frames + ffmpeg: writes media/alice_cli.mp4
Run from research/compress_v1.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ilogs_research.demos import GUT

DATA = Path("data/benchmarks/results/demos/alice_cli.json")
CMDS = ["wc -c alice.txt", "head -n 12 alice.txt", "ilogs -v --rm alice.txt", "wc -c alice.txt.ilog",
        "ilogs -v -d alice.txt.ilog", "head -n 12 alice.txt", "wc -c alice.txt"]


def record():
    import torch
    src = GUT / "alice.txt"
    bin_dir = str(Path(sys.executable).parent)  # the venv's ilogs entry point
    env = dict(os.environ, PATH=bin_dir + os.pathsep + os.environ["PATH"], COLUMNS="100", TERM="dumb")
    steps = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        shutil.copy(src, Path(d) / "alice.txt")
        for c in CMDS:
            t0 = time.time()
            r = subprocess.run(["bash", "-c", c + " 2>&1"], cwd=d, env=env, capture_output=True, text=True)
            steps.append(dict(cmd=c, out=r.stdout, rc=r.returncode, s=time.time() - t0))
            print(f"$ {c}  ({steps[-1]['s']:.1f} s, rc {r.returncode})\n{r.stdout}", flush=True)
        exact = (Path(d) / "alice.txt").read_bytes() == src.read_bytes()
    assert exact and all(s["rc"] == 0 for s in steps), "the demo session failed"
    d = dict(steps=steps, exact=exact, gpu=torch.cuda.get_device_name(), host=platform.node(),
             date=time.strftime("%Y-%m-%d %H:%M"), source="Project Gutenberg #11, plain text UTF-8")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(d, indent=1))
    print("wrote", DATA, "exact round trip:", exact)


if __name__ == "__main__":
    if (sys.argv[1:] or ["render"])[0] == "record":
        record()
    else:
        from ilogs_research.cli_demo_render import render
        render()
