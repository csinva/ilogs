"""Attribution of the public system-log sources an ilogs-lm checkpoint was trained on (CC-BY-4.0 / MIT / Apache-2.0 ask
for it): name, URL and licence of every source in heldout_eval.SYSLOG_TRAIN, read from data/agent_logs/catalog.py.

    python -m ilogs.finetune.attribution                 # print the list
    python -m ilogs.finetune.attribution --dir <merged>  # append it to <merged>/README.md, store it in config.json
"""
import argparse
import ast
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HF = "https://huggingface.co/datasets/"
MARK = "## Training data attribution (system logs)"


def sources():
    src = (ROOT / "ilogs/finetune/heldout_eval.py").read_text()
    names = ast.literal_eval(re.search(r"^SYSLOG_TRAIN = (\[.*?\])", src, re.S | re.M).group(1))
    spec = importlib.util.spec_from_file_location("ilogs_catalog", ROOT / "data/agent_logs/catalog.py")
    cat = importlib.util.module_from_spec(spec); spec.loader.exec_module(cat)
    tables = [v for v in vars(cat).values() if isinstance(v, dict)]
    out = []
    for n in names:
        where, licence, what = next(t[n] for t in tables if n in t and isinstance(t[n], tuple) and len(t[n]) >= 3 and isinstance(t[n][0], (dict, list)))[:3]
        if isinstance(where, dict):
            urls = where.get("url") or [where["git"]]
        else:
            urls = [HF + r for r in where]
        urls = [u.replace("zenodo.org/api/records/", "zenodo.org/records/").split("/files/")[0] for u in urls]
        out.append(dict(name=n, url=urls[0] if len(urls) == 1 else urls, licence=licence.split(" (")[0], description=what))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="merged checkpoint directory to annotate")
    a = ap.parse_args()
    rows = sources()
    for r in rows:
        print(f"{r['name']}: {r['url']} ({r['licence']}) {r['description']}")
    if a.dir:
        d = Path(a.dir)
        text = [MARK, "", "The system-log part of the fine-tuning mix comes from these public sources:", ""]
        text += [f"- {r['name']}: {r['description']}. {r['url'] if isinstance(r['url'], str) else ', '.join(r['url'])} ({r['licence']})" for r in rows]
        readme = d / "README.md"
        old = readme.read_text() if readme.exists() else ""
        readme.write_text(old.split(MARK)[0].rstrip() + "\n\n" + "\n".join(text) + "\n")
        cfg = json.loads((d / "config.json").read_text())
        cfg["ilogs_training_attribution"] = rows
        (d / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"wrote {readme} and config.json ({len(rows)} sources)")


if __name__ == "__main__":
    main()
