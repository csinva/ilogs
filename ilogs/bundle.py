"""Write a coder version's model bundle, the files ilogs.api needs on machines without the original paths.

    python -m ilogs.bundle ilogs-gpu-v19.9 DEST     # then ILOGS_HOME=DEST

Copies the tokenizer and config files (not the float weights), the integer model file and the token-pair dictionary,
keeping the directory names: they are part of the archive fingerprint, so archives come out byte-identical.
"""
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open

from .versions import VERSIONS


def write(version, dest):
    v = VERSIONS[version]
    model, imodel = Path(v["model"]), Path(v["coder"]["int_model"])
    root = Path(dest) / imodel.parent.name
    (root / model.name).mkdir(parents=True, exist_ok=True)
    for f in model.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and not f.name.endswith(".sha256"):
            shutil.copy2(f, root / model.name / f.name)
    (root / imodel.parent.name).mkdir(exist_ok=True)
    shutil.copy2(imodel, root / imodel.parent.name / imodel.name)
    meta = json.loads(safe_open(str(imodel), "pt").metadata()["ilogs"])
    pd = (meta.get("pairs") or {}).get("dict_path")
    if pd:
        (root / "pairs" / Path(pd).name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(pd) / "pairs.npy", root / "pairs" / Path(pd).name / "pairs.npy")
    return root


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m ilogs.bundle VERSION DEST")
    print(write(sys.argv[1], sys.argv[2]))
