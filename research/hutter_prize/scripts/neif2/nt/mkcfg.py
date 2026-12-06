#!/usr/bin/env python3
"""Compose a neif2 trainer config: base json (bases/*.json) + JSON overrides (top-level keys; "overrides.k" sets a
TransformerConfig field) -> <run dir>/cfg.json.  '<W>' in the base becomes the run dir.  Prints the script to run
(rx7r.py for phase qat, rx7q.py for bf16) and the env of the config (key nt_env) as shell assignments.
usage: mkcfg.py <base.json> '<json overrides>' <run dir>"""
import json
import sys

base, ov, rd = sys.argv[1], sys.argv[2], sys.argv[3]


def sub(o):
    if isinstance(o, dict):
        return {k: sub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [sub(v) for v in o]
    return o.replace("<W>", rd) if isinstance(o, str) else o


c = sub(json.load(open(base)))
for k, v in json.loads(ov or "{}").items():
    if k.startswith("overrides."):
        c["overrides"][k.split(".", 1)[1]] = v
    elif v is None:
        c.pop(k, None)
    else:
        c[k] = v
env = c.pop("nt_env", {})
json.dump(c, open(rd + "/cfg.json", "w"), indent=1)
print("SCRIPT=%s" % {"qat": "rx7r.py", "fisher": "fisher_alloc_a.py"}.get(c.get("phase"), "rx7q.py"))
print("PHASE=%s" % c.get("phase", "bf16"))
for k, v in env.items():
    print("export %s=%s" % (k, v))
