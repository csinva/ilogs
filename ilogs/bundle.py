"""Write a model bundle, the files ilogs.api needs on machines without internet access or the original paths.

    python -m ilogs.bundle default DIR       # then ILOGS_HOME=DIR ("long" for the long-window model)
    python -m ilogs.bundle --hf default DIR  # the flat layout of the model's Hugging Face Hub repo

Copies the tokenizer and config files (not the float weights), the integer model file and the token-pair dictionary,
keeping the directory names: they are part of the archive fingerprint, so archives come out byte-identical. The --hf layout
is flat (model.safetensors, config.json, tokenizer.json, tokenizer_config.json, pairs/<dict>/pairs.npy, ilogs.json); the
API links a downloaded copy back under the original names (api._link_flat).
"""
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open

from ilogs.versions import VERSIONS


def _api_id(name):
    from ilogs.api import coder_id
    return coder_id(name)


def _dict_dir(pd):
    """the token-pair dictionary dir named in the weights' metadata (relative in released files: under pairs.PAIRS_DIR)"""
    if pd and not Path(pd).is_absolute():
        from ilogs.archive.pairs import PAIRS_DIR
        pd = str(Path(PAIRS_DIR) / Path(pd).name)
    return pd


def _locate(version):
    """(model dir, int file, pairs dict dir or None) of an installed coder (api._paths: local paths, a bundle, or the Hub)"""
    from ilogs import api
    model, imodel, pairs_dir = api._paths(version)
    pd = (json.loads(safe_open(str(imodel), "pt").metadata()["ilogs"]).get("pairs") or {}).get("dict_path")
    if pd and pairs_dir is not None:
        pd = str(Path(pairs_dir) / Path(pd).name)
    return Path(model), Path(imodel), _dict_dir(pd)


def write(version, dest):
    version = _api_id(version)
    v = VERSIONS[version]
    model, imodel, pd = _locate(version)
    root = Path(dest) / Path(v["coder"]["int_model"]).parent.name  # the names in versions.py: part of the fingerprint
    mname, iname = Path(v["model"]).name, Path(v["coder"]["int_model"]).parent.name
    (root / mname).mkdir(parents=True, exist_ok=True)
    for f in model.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and not f.name.endswith(".sha256"):
            shutil.copy2(f, root / mname / f.name)
    (root / iname).mkdir(exist_ok=True)
    shutil.copy2(imodel, root / iname / Path(v["coder"]["int_model"]).name)
    if pd:
        (root / "pairs" / Path(pd).name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(pd) / "pairs.npy", root / "pairs" / Path(pd).name / "pairs.npy")
    return root


def write_hf(version, dest):
    """the flat Hub layout of a released version (api.HUB): the files the API needs, plus ilogs.json describing them"""
    version = _api_id(version)
    from ilogs import __version__, api
    model, imodel, pd = _locate(version)
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    for f in api.FLAT[1:]:
        shutil.copy2(model / f, root / f)
    shutil.copy2(imodel, root / "model.safetensors")
    meta = json.loads(safe_open(str(imodel), "pt").metadata()["ilogs"])
    if pd:
        (root / "pairs" / Path(pd).name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(pd) / "pairs.npy", root / "pairs" / Path(pd).name / "pairs.npy")
    sha = api._sha256(root / "model.safetensors")
    if version in api.HUB and api.HUB[version][2] != sha:
        raise SystemExit(f"{imodel} has sha256 {sha}, not the {api.HUB[version][2]} that api.HUB pins")
    info = dict(coder=version, ilogs=f">={__version__}", weights_sha256=sha, identity=api._identity(version),
                coder_id={n: k for k, n in api.CODER_IDS.items()}.get(version), layers=meta.get("layers"),
                format=meta.get("format"), selftest=list(api.SELFTEST.get(version, (None, []))[1]))
    (root / "ilogs.json").write_text(json.dumps(info, indent=1) + "\n")
    return root


if __name__ == "__main__":
    args = sys.argv[1:]
    hf = args[:1] == ["--hf"]
    args = args[1:] if hf else args
    if len(args) != 2:
        sys.exit("usage: python -m ilogs.bundle [--hf] {default,long} DIR")
    print((write_hf if hf else write)(*args))
