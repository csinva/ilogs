"""Last-round lever arms on DEV type panel files, order-balanced (final engineering agent, 2026-12-13).

    FIN_ARMS="ilogs-gpu-v21-cand-w53b-v203 ilogs-gpu-v21-fin-arm-tier8m" FIN_FILES="min_bytes=4194305" FIN_OUT=fin_tier.json fin_bench.py
    FIN_FILES: "all", "min_bytes=N[:max_bytes=M]" or a space-separated list of manifest paths (csv/pageviews_4m.txt ...)

One H100, one process. The first arm is the control. Every arm must have the control's model and coder settings (only archive
options differ), so the coder is loaded once and the bench switches arms by swapping the API's current (name, coder, options)
entry: no reload between arms, every size tier compiled before timing (warm-up as bench.py, TP_WARM3). Each arm's self-test
(round trip of every archive path) runs once at the start.
Per file the arms run in order A B .. Z then Z .. B A (two reps per arm, balanced order); zip_s / unzip_s are wall seconds of one
ilogs.api.compress_file / decompress_file call (warm). Both zips of an arm must give the same archive (determinism); every round
trip is checked by sha256. FIN_MANIFEST: another manifest of the same layout (e.g. /data20/chandan.singh/data/xz_pick_stress/
manifest.json, built by xz_pick_stress.py) instead of DEV. FIN_XZ=1: also time raw LZMA2 9e (Python lzma, the API's mode-3 frame
coder, one thread) per file, as rec["xz"]. The API's xz pick diagnostics (api.last_xz_pick) go into each arm as "xz_pick". Writes data/benchmarks/results/type_panel/<FIN_OUT> (merged into an existing file: done files skipped).
"""
import hashlib, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).absolute().parent))
from bench import sha_file, warm_text  # noqa: E402

RES = ROOT / "data/benchmarks/results/type_panel"
ARMS = os.environ["FIN_ARMS"].split()
SCR = Path(os.environ.get("TP_SCRATCH", f"/scratch/{os.environ.get('USER', 'x')}/fin_{os.environ.get('SLURM_JOB_ID', os.getpid())}"))


def pick(files):
    sel = os.environ.get("FIN_FILES", "all")
    if sel == "all":
        return files
    if "=" in sel:
        kv = dict(x.split("=") for x in sel.replace(":", ",").split(","))
        return [f for f in files if int(kv.get("min_bytes", 0)) <= f["bytes"] <= int(kv.get("max_bytes", 1 << 62))]
    want = sel.split()
    return [f for f in files if f["file"] in want]


def main():
    import torch
    from ilogs import api, gb_archive
    from ilogs.versions import VERSIONS
    man = json.loads(Path(os.environ.get("FIN_MANIFEST", RES / "dev_manifest.json")).read_text())
    root = Path(man["root"])
    outp = RES / os.environ["FIN_OUT"]
    res = json.loads(outp.read_text()) if outp.exists() else dict(arms=ARMS, runs=[], files={})
    run = dict(host=os.uname().nodename, gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"),
               cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "), start=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    SCR.mkdir(parents=True, exist_ok=True)
    base = ARMS[0]
    for a in ARMS[1:]:
        assert VERSIONS[a]["coder"] == VERSIONS[base]["coder"] and VERSIONS[a]["model"] == VERSIONS[base]["model"], a
    t = time.time()
    api.decompress(api.compress(b"warm up\n" * 4000, coder=base))
    coder = api._cur[1]
    run["load_s"] = time.time() - t

    def use(a):
        api._cur = (a, coder, dict(VERSIONS[a].get("archive", {})), os.getpid())

    t = time.time()
    for a in ARMS:
        use(a)
        api._selftest(a, coder, api._cur[2])  # round trip of every archive path of the arm
    run["selftest_s"] = time.time() - t
    t = time.time()
    use(base)
    for n in (512 << 10, 2 << 20, 6 << 20):
        api.decompress(api.compress(warm_text(n), coder=base))
        api._model_call(base, lambda c, o: gb_archive.decompress_archive(
            c, gb_archive.compress_archive(c, [warm_text(n).decode()], **dict(o, nmix=None, nmix_probe=False))))
    run["warm_s"] = time.time() - t
    print(f"loaded {run['load_s']:.1f} s, self-tests {run['selftest_s']:.1f} s, warm-up {run['warm_s']:.1f} s", flush=True)
    for f in pick(man["files"]):
        if f["file"] in res["files"]:
            print("skip", f["file"]); continue
        src = root / f["file"]
        rec = dict(type=f["type"], bytes=f["bytes"], arms={a: dict(zip_s=[], unzip_s=[], sha=[], exact=[]) for a in ARMS})
        for a in ARMS + ARMS[::-1]:
            use(a)
            arc, back = SCR / "m.ilog", SCR / "m.out"
            for p in (arc, back):
                p.unlink(missing_ok=True)
            t = time.time()
            api.last_xz_pick.clear()
            api.compress_file(src, arc, coder=a, force=True)
            zs = time.time() - t
            if api.last_xz_pick:
                rec["arms"][a]["xz_pick"] = dict(api.last_xz_pick)
            use(a)
            t = time.time()
            try:
                api.decompress_file(arc, back, force=True)
                us, ok = time.time() - t, sha_file(back) == f["sha256"]
            except Exception as e:  # noqa: BLE001
                us, ok = time.time() - t, False
                rec["arms"][a]["error"] = f"{type(e).__name__}: {e}"[:300]
            blob = arc.read_bytes()
            h = 7 + blob[6] if blob[5] == 255 else 6  # format 3 header: magic, format, coder id [, name length, name]
            r = rec["arms"][a]
            r["archive_bytes"] = len(blob)
            r["frames_sha"] = hashlib.sha256(blob[h:]).hexdigest()[:16]  # archive without the coder name
            r["sha"].append(hashlib.sha256(blob).hexdigest()[:16]); r["zip_s"].append(zs); r["unzip_s"].append(us); r["exact"].append(ok)
            if api._cur[2].get("nmix_probe") and coder.stats.get("nmix_probe") is not None:
                r["nmix_probe"] = coder.stats.get("nmix_probe")
            print(f"  {f['file']} {a}: ratio {f['bytes'] / max(1, len(blob)):.4f} zip {zs:.2f} unzip {us:.2f} exact {ok}", flush=True)
        if os.environ.get("FIN_XZ") == "1":
            import lzma
            raw = src.read_bytes()
            t = time.time()
            z = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=api._L2)
            zs = time.time() - t
            t = time.time()
            ok = lzma.decompress(z, format=lzma.FORMAT_RAW, filters=api._L2) == raw
            rec["xz"] = dict(archive_bytes=len(z), zip_s=zs, unzip_s=time.time() - t, exact=ok)
            print(f"  {f['file']} lzma2-9e: ratio {f['bytes'] / max(1, len(z)):.4f} zip {zs:.2f}", flush=True)
        for a in ARMS:
            r = rec["arms"][a]
            r["deterministic"] = len(set(r["sha"])) == 1
        rec["job"] = run["job"]
        res["files"][f["file"]] = rec
        outp.write_text(json.dumps(res, indent=1) + "\n")
    run["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    res["runs"].append(run)
    outp.write_text(json.dumps(res, indent=1) + "\n")
    shutil.rmtree(SCR, ignore_errors=True)


if __name__ == "__main__":
    main()
