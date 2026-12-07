"""Audit: is there Wikipedia text in the FineWeb-Edu training source (report 02 Sec. 3.6)? enwik8, a report 01 test set, is Wikipedia.

Reads the kept pages (sessions/fineweb_edu, after build.py's URL filter) and counts
  - pages whose URL host contains "wiki" or "pedia" (by host), and whether build.WIKI_URL would drop them (it should have);
  - pages whose text carries Wikipedia markers: "From Wikipedia, the free encyclopedia", "This article uses material from the
    Wikipedia article", "Retrieved from https://en.wikipedia", links to wikipedia.org/wiki/, or Wikipedia's CC BY-SA licence note;
  - for every flagged page, whether it is still in the training data (not dropped by eval_overlap.py as overlapping enwik8 or
    another report 01 evaluation file), via the docs index of tokens/qwen3_min (flag eval_overlap in data.py).
Output: data/agent_logs/results/wikipedia_audit.json (counts, top hosts, up to 20 flagged URLs per kind; no page text).
Run: .venv/bin/python data/agent_logs/audit_wikipedia.py [--procs 32]
"""
import argparse, collections, glob, json, re, sys
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import WIKI_URL  # noqa: E402

SESS = Path("/data20/chandan.singh/data/agent_logs/sessions/fineweb_edu")
OUT = HERE / "results" / "wikipedia_audit.json"
HOST = re.compile(r"^https?://([^/]+)", re.I)
MARKERS = {
    "from_wikipedia": re.compile(r"From Wikipedia, the free encyclopedia", re.I),
    "uses_material": re.compile(r"(uses|contains) material from the Wikipedia article", re.I),
    "retrieved_from": re.compile(r"Retrieved from \"?https?://\w+\.wikipedia\.org", re.I),
    "wiki_link": re.compile(r"\bwikipedia\.org/wiki/", re.I),
    "other_attribution": re.compile(r"content from Wikipedia|from the Wikipedia article|Wikipedia contributors", re.I),
    "licence_note": re.compile(r"Wikipedia[^.\n]{0,80}Creative Commons Attribution-ShareAlike|licensed under CC BY-SA[^.\n]{0,60}Wikipedia", re.I),
}


def scan(f):
    hosts, flagged = collections.Counter(), []
    n, stem = 0, Path(f).stem
    for b in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=["session_id", "text", "meta"]):
        for sid, text, meta in zip(*(b.column(c).to_pylist() for c in ("session_id", "text", "meta"))):
            row = n; n += 1
            url = json.loads(meta).get("url") or ""
            m = HOST.match(url); host = m.group(1).lower() if m else ""
            kinds = [k for k, rx in MARKERS.items() if rx.search(text)]
            if "wiki" in host or "pedia" in host:
                hosts[host] += 1
                kinds.append("host")
            if WIKI_URL.search(url):
                kinds.append("url_filter_miss")
            if kinds:
                flagged.append(((stem, row), url, kinds))
    return n, hosts, flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    files = sorted(glob.glob(str(SESS / "part-*.parquet")))
    n, hosts, flagged = 0, collections.Counter(), []
    with Pool(a.procs) as p:
        for k, h, fl in p.imap_unordered(scan, files):
            n += k; hosts.update(h); flagged += fl
    # which flagged pages are still in training: docs index row of the same shard, minus eval-overlap exclusions and duplicates
    import numpy as np
    tok = Path("/data20/chandan.singh/data/agent_logs/tokens/qwen3_min/fineweb_edu")
    excl = set(json.loads((HERE / "eval_overlap.json").read_text())["exclude_sha1"])
    idx = {}
    for d_f in sorted(tok.glob("part-*.docs.npy")):
        d = np.load(d_f)
        idx[d_f.name[:-len(".docs.npy")]] = {int(r): (int(h), int(sp)) for r, h, sp in zip(d["row"], d["sha1"], d["split"])}
    def status(key):
        h, sp = idx.get(key[0], {}).get(key[1], (None, None))
        if h is None:
            return "not_tokenized"
        if h in excl:
            return "dropped_eval_overlap"
        return "train" if sp == 0 else "validation"
    by_kind = collections.defaultdict(list)
    for key, url, kinds in flagged:
        st = status(key)
        for k in kinds:
            by_kind[k].append((key, url, st))
    res = dict(pages=n, flagged_pages=len(flagged), counts={k: len(v) for k, v in by_kind.items()},
               status_by_kind={k: dict(collections.Counter(st for _, _, st in v)) for k, v in by_kind.items()},
               wiki_hosts_top=hosts.most_common(300),
               examples_in_training={k: [u for _, u, st in v if st == "train"][:20] for k, v in by_kind.items()})
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("pages", "flagged_pages", "counts", "status_by_kind")}, indent=1))
    print("top wiki-like hosts:", hosts.most_common(25))


if __name__ == "__main__":
    main()
