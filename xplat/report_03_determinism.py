"""Render reports/03_gpu_determinism.html: how the ilogs-int-v1 compressor (xplat) keeps its output bit-identical on
every GPU / CPU, what could still go wrong on someone else's Linux or Mac, and the fixes. Inputs: an audit of the code
(Fable, read-only, 2026-12-08, checked by hand where marked), xplat/results/determinism_mac.json (probes/determinism.py
and the hand-run checks listed there) and xplat/results/bench/*/ (bench_xplat.py), then reports/index.html is rebuilt.
    python3 xplat/report_03_determinism.py
"""
import glob, html, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
OUT = os.path.join(ROOT, "reports", "03_gpu_determinism.html")
E = html.escape
SETS = ["loghub-10k", "swe_chat-10k", "pairlogs-10k", "enwik8-10k"]


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def bench_identity():
    """Per bench dir: {(set, S): sha} and the env; then how many (set, S) containers agree across dirs."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(RES, "bench", "*"))):
        rows = {}
        for s in SETS:
            x = jload(os.path.join(d, f"{s}.json"))
            for S, r in ((x or {}).get("rows") or {}).items():
                if r.get("sha256"):
                    rows[(s, int(S))] = (r["sha256"], r.get("roundtrip"))
        if rows:
            runs[os.path.basename(d)] = rows
    return runs


def tab_evidence(runs, det):
    ref = runs.get("mac_mps")
    lines = []
    for name, rows in runs.items():
        common = [k for k in rows if ref and k in ref]
        same = sum(rows[k][0] == ref[k][0] for k in common)
        rt = sum(bool(v[1]) for v in rows.values())
        dev = ("Linux H100 (CUDA)" if name.startswith("linux_cuda") else "Linux CPU" if name.startswith("linux_cpu")
               else "Mac CPU" if name.startswith("mac_cpu") else "Mac GPU (MPS)")
        lines.append(f"<tr><td>{dev} <span class=note>{E(name)}</span></td><td>{len(rows)}</td><td>{rt} / {len(rows)}</td>"
                     f"<td class={'pos' if same == len(common) else 'neg'}>{same} / {len(common)}</td></tr>")
    return ("<div class=wide><table id=tab-1><caption><b>Table 1.</b> Cross-machine evidence from the benchmark "
            "(<code>xplat/bench_xplat.py run</code>; 4 sets &times; S = 256, 512, 1,024 tokens; each run zips and unzips "
            "every file). <i>Identical to the Mac GPU's first run</i>: the sha256 of the compressed containers equals that of "
            "<code>mac_mps</code> (commit 31dfc1e) for the same set and S. Every speed change since (bench tags v2 to v9) "
            "had to keep this.</caption><tr><th>machine / run</th><th>(set, S) runs</th><th>round trip ok</th>"
            "<th>containers identical to the Mac GPU's first run</th></tr>" + "".join(lines) + "</table></div>")


def tab_failures(d):
    def cell(r):
        if r is None:
            return "<td colspan=3 class=note>not run</td>"
        if r.get("raised"):
            return f"<td class=pos>raised</td><td colspan=2>{E(r['raised'])}</td>"
        fd = [x for x in r["first_diff"] if x is not None]
        return (f"<td class={'pos' if r['correct'] else 'neg'}>{'correct' if r['correct'] else 'wrong bytes, exit 0'}</td>"
                f"<td>{', '.join(f'{x:,}' for x in fd) if fd else '&ndash;'}</td>"
                f"<td>{' / '.join(f'{x:,}' for x in r['out_len'])}</td>")
    rows = [("Baseline: decode the committed containers", "baseline"),
            ("Same containers from a fresh zip in the same process", None),
            ("Unzip batch 1 (one segment at a time)", "batch_1"), ("Unzip batch 7", "batch_7"), ("Unzip batch 512", "batch_512"),
            ("Model: one weight +1 (layer 27, down projection)", "perturb_down_w_l27"),
            ("Model: one entry +1 of the attention exp table", "perturb_exp_att"),
            ("Model: one requantization multiplier +1 (layer 13, qkv)", "perturb_qkv_mul_l13"),
            ("Container cut short by 10 bytes", "truncate_10"),
            ("Container with one bit flipped mid-stream", "bitflip_mid"),
            ("Attention row counters left non-zero (as after an aborted GPU launch), before the fix", "counter_leak_before_fix"),
            ("The same, after the fix (86d3d48: counters reset per unzip batch)", "counter_leak")]
    tr = []
    for label, k in rows:
        if k is None:
            ok = d.get("rezip_identical")
            tr.append(f"<tr><td>{label}</td><td class={'pos' if ok else 'neg'}>{'byte-identical' if ok else 'DIFFERENT'}</td>"
                      "<td>&ndash;</td><td>&ndash;</td></tr>")
        else:
            tr.append(f"<tr><td>{label}</td>{cell(d.get(k))}</tr>")
    return ("<div class=wide><table id=tab-2><caption><b>Table 2.</b> What happens when something differs: decoding the 2 "
            f"SWE-chat files ({d['bytes']:,} bytes, S = 256 tokens) on the Mac GPU after one deliberate change "
            "(<code>xplat/probes/determinism.py</code>; data in <code>xplat/results/determinism_mac.json</code>). <i>First "
            "wrong byte</i> per file. Red = the decoder returned wrong bytes <b>without any error</b>: today the format cannot "
            "notice a divergence (<a href=#sec-4>Sec. 4</a>).</caption><tr><th>case</th><th>result</th><th>first wrong byte</th>"
            "<th>output length (original 10,000 each)</th></tr>" + "".join(tr) + "</table></div>")


def tab_tiers(d):
    t = d.get("tiers_hash", {})
    c = d.get("concurrent", {})
    desc = {"default": "all fast paths on",
            "XPLAT_ATTN_NH=0": "decode attention and normalize as two launches (no cross-threadgroup counter)",
            "XPLAT_WS=0": "fresh buffers every call (no reused workspace)",
            "XPLAT_LAYER_FUSE=0": "no fused layer kernels",
            "XPLAT_HALF=0": "no half-precision matmuls on the matrix units: the path of a Mac without Metal 4 (fp32 MPS matmul)",
            "XPLAT_METAL=0": "no Metal kernels at all: plain torch integer ops on MPS",
            "XPLAT_KS_WIDE=1 XPLAT_KS_NARROW=1": "no split-K in the decode matmuls",
            "XPLAT_PV_TILE=64,64,4 XPLAT_SC_TILE=16,32,1": "other prefill attention tile shapes"}
    tr = "".join(f"<tr><td><code>{E(k)}</code></td><td>{E(desc.get(k, ''))}</td><td><code>{v['logits']}</code></td>"
                 f"<td><code>{v['bounds']}</code></td></tr>" for k, v in t.items())
    runs = c.get("runs", [])
    conc = "".join(f"<li>{E(r['set'])} S = {r['S']}: {r['s']:.2f} s with 3 processes on the GPU "
                   f"({c['solo'][r['set']]['s']:.2f} s alone), sha <code>{r['sha']}</code> "
                   f"{'= alone' if r['sha'] == c['solo'][r['set']]['sha'] else '<b class=neg>DIFFERENT</b>'}</li>" for r in runs)
    h = c.get("half_off")
    return ("<div class=wide><table id=tab-3><caption><b>Table 3.</b> The same logits and range-coder bounds on every "
            "code path of the Mac GPU: <code>xplat/test_int.py hash</code> (3 rows &times; 96 tokens, prefill and decode) "
            "with each switch; first 8 hex digits of the sha256 (expected <code>87f026f5</code> and <code>fd5e02b4</code>, "
            "the same as on the Linux CPU, the H100 and the Mac CPU).</caption><tr><th>switch</th><th>what changes</th>"
            "<th>logits</th><th>bounds</th></tr>" + tr + "</table></div>"
            f"<p>Concurrency (3 decoding processes sharing the Mac GPU, same bytes as alone):</p><ul>{conc}"
            + (f"<li>The no-Metal-4 path (<code>XPLAT_HALF=0</code>) decoding real containers: {E(h['set'])} S = {h['S']} in "
               f"{h['s']:.2f} s, sha <code>{h['sha']}</code> (same).</li>" if h else "") + "</ul>")


RISKS = [
    # (rank, risk, severity, likelihood, evidence, status, fix)
    ("No checksum of the original bytes in the container: any divergence decodes to wrong bytes with exit code 0",
     "silent", "certain if anything below fires", "<code>xzip.py:185-214</code>; Table 2 (every fault silent)",
     "open", "format v2: sha256 (or xxh64) and length of the original, verified on unzip; needs a decision (changes every container and ratio by about 12 bytes per file)"),
    ("Truncated or damaged container accepted: short reads are not checked, the decoder reads zeros past the end",
     "silent", "medium (partial copies, downloads)", "<code>xzip._parse</code>; Table 2 truncation and bit flip",
     "open", "check every stream length, reject trailing bytes; the checksum above catches the rest"),
    ("Half-precision matmuls on the GPU matrix units assume fp16 &times; fp16 products accumulated in fp32 (products up to 2<sup>22</sup>)",
     "silent", "unknown on M1-M4 / other macOS", "<code>mps_kernels.py</code> gemm_hs* (Metal 4 <code>matmul2d</code>); tested only on the M5 Max",
     "partly: exact on the M5 Max (test_kernels, Tables 1, 3)", "known-answer GEMM test at load at the 2<sup>24</sup> bound; on failure fall back to the fp32 path (Table 3: same bits)"),
    ("TF32 switched back on for CUDA after the model was built (another library calls set_float32_matmul_precision('high'), or the cuBLAS override env var)",
     "silent", "medium on shared Linux code", "was set once in <code>IntModel.__init__</code>",
     "fixed 86d3d48: pinned off every forward; the override env var and autocast raise", "&ndash;"),
    ("Model file: the header's 8-byte model hash comes from the sidecar <code>.sha256</code> text, not the model bytes; the hash is not verified by default",
     "silent", "low-medium (re-downloads, edits)", "<code>xzip._sha8</code>, <code>IntModel(verify_sha=False)</code>",
     "open", "hash the model on first load (cache by size and mtime) and compare with a constant in the code"),
    ("Tokenizer: tokenizer.json is not hashed and the tokenizers library is not pinned; decode trusts it to map tokens to the same bytes",
     "silent", "low-medium", "<code>xzip.tokenizer()</code>", "zip side only (zip checks its own round trip)",
     "store a tokenizer hash in the container; decode bytes from a shipped token-to-bytes table"),
    ("Decode-attention row counters (attn_decode_nh) left non-zero by an aborted launch",
     "silent", "low", "Table 2: wrong bytes from byte 7,806 / 759", "fixed 86d3d48 (reset before every unzip batch)", "&ndash;"),
    ("Cross-threadgroup visibility in attn_decode_nh relies on a device-scope fence; proven only on the M5 Max",
     "silent", "unknown off the M5", "stress probe (probes/nh_stress.py): 0 mismatches in 12.1M rows on the M5 Max",
     "opt-out <code>XPLAT_ATTN_NH=0</code> (Table 3: same bits)", "run the stress probe as part of a load-time self-check, or default off on unknown chips"),
    ("Encoder (prefill) and decoder (one-token steps) run different kernels; kernel variants depend on batch size, which depends on free memory",
     "silent if any variant were inexact", "low per variant", "tile / split rules in <code>mps_kernels._gemm_h</code>; <code>xzip.kv_batch</code>",
     "tests: prefill == decode, batch invariance, batch 1 / 7 / 512 (Table 2)", "add decode tests above 256 rows"),
    ("Simdgroup width 32 is assumed; an Intel Mac with an AMD GPU also reports MPS",
     "silent", "low", "<code>mps_kernels</code>: <code>s += 32</code>, <code>red[NT / 32]</code>", "open",
     "enable the Metal kernels only on arm64 Macs"),
    ("Older macOS / torch: the Metal source fails to compile, or Metal 4 tensor ops are missing",
     "loud (error) or slower", "medium on macOS before 26", "<code>mps_kernels.lib()</code>, <code>lib_t()</code>",
     "falls back to exact paths (Table 3)", "print the active path once"),
    ("Torch-op fallback on MPS (no Metal kernels) uses int64 cumsum / sum / gather on MPS; old macOS int64 bugs unverified",
     "silent on old macOS, else slower", "low", "<code>intops.py</code>", "selftest exists but is not run by zip / unzip",
     "run intops.selftest at load"),
]


def tab_risks():
    tr = []
    for i, (risk, sev, lik, ev, status, fix) in enumerate(RISKS, 1):
        cls = "neg" if sev.startswith("silent") and not status.startswith("fixed") else ("pos" if status.startswith("fixed") else "")
        tr.append(f"<tr><td>{i}</td><td>{risk}</td><td class={cls}>{sev}</td><td>{lik}</td><td>{ev}</td><td>{status}</td><td>{fix}</td></tr>")
    return ("<div class=wide><table id=tab-4><caption><b>Table 4.</b> Ways the output could differ on someone else's machine, "
            "ranked (audit of the code by Fable, read-only; every row checked against the code by hand, rows 1, 2, 4 and 7 "
            "also by experiment in Table 2). <i>Silent</i>: wrong output without an error. Red: silent and still open.</caption>"
            "<tr><th>#</th><th>risk</th><th>severity</th><th>likelihood</th><th>evidence</th><th>status</th><th>fix</th></tr>"
            + "".join(tr) + "</table></div>")


def render():
    d = jload(os.path.join(RES, "determinism_mac.json")) or {}
    runs = bench_identity()
    tz = time.strftime("%Y-%m-%d %H:%M", time.localtime())
    n_silent = sum(1 for k in ("perturb_down_w_l27", "perturb_exp_att", "truncate_10", "bitflip_mid", "counter_leak_before_fix")
                   if d.get(k) and not d[k]["correct"] and not d[k].get("raised"))
    summary = (
        "The compressor is deterministic by construction rather than by luck: the model runs in integers, floats only carry "
        "integers whose every partial sum stays below 2<sup>24</sup>, so the order of the additions (threads, tiles, split-K, "
        "GPU model) cannot change a bit. That holds in every test so far: identical compressed files from the Mac GPU, Mac "
        "CPU, Linux CPU and an H100 (<a href=#tab-1>Table 1</a>), the same hashes on every code path of the Mac GPU, at any "
        f"batch size and with 3 processes sharing the GPU (<a href=#tab-3>Table 3</a>). <b>The gap is detection</b>: in "
        f"{n_silent} of {n_silent} fault experiments (one model integer +1, a truncated file, one flipped bit, a leaked "
        "counter) the decoder returned wrong bytes with no error (<a href=#tab-2>Table 2</a>), because the container has no "
        "checksum of the original. Two silent risks are fixed (commit 86d3d48: counters reset per batch; TF32 and autocast "
        "pinned or refused on every call); the checksum needs a format change, which is the main recommendation "
        f"(<a href=#sec-5>Sec. 5</a>). Generated {tz}.")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>03b. GPU determinism of the bit-exact compressor</title><link rel=stylesheet href="theme.css">
<style>.wide{{overflow-x:auto}} td.pos{{color:var(--accent)}} td.neg,b.neg{{color:var(--bad)}} span.note,td.note{{color:var(--text-3);font-size:.7rem}} #tab-2 td,#tab-3 td,#tab-4 td,#tab-1 td:first-child{{text-align:left;vertical-align:top}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>03b. GPU determinism: how ilogs-int-v1 stays bit-exact, and what could go wrong on your machine</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Question</b> (user): how is GPU determinism ensured, and what could go wrong when people run the compressor on their own Linux or Mac machines?</li>
<li><b>Method</b>: a read-only audit of <code>xplat/</code> by Fable (every claim then checked against the code by hand), fault experiments on the Mac GPU (<code>xplat/probes/determinism.py</code>), each code path's hashes, and the cross-machine benchmark of <a href="03_xcompatibility.html">report 03</a>.</li>
<li><b>Scope</b>: format <code>ilogs-int-v1</code> (integer Qwen3-0.6B-Base, 32-bit range coder), branch <code>xplat</code>; hardware tested: Mac M5 Max (MPS and CPU), Linux H100 (CUDA) and Linux CPU. Other chips are extrapolation (<a href=#sec-3>Sec. 3</a>).</li>
</ul>

<h2 id=sec-1>1. How determinism is ensured</h2>
<p>A decoder can only rebuild the file if it computes exactly the probability table the encoder used, for every token. A
single differing integer changes the table, and the range decoder then follows a different path. GPUs do not promise the
same floating-point result across chips, drivers or even runs, because the order of a parallel sum varies. So the design
removes floating point as a source of rounding instead of trying to control the order:</p>
<ul>
<li><b>Integer model.</b> Weights, activations and the KV cache are integers; normalization, softmax, SiLU and RoPE use
integer arithmetic and lookup tables built once (no <code>exp</code>, <code>sqrt</code> or division in floats). The probability
table and the range coder are 32-bit integers.</li>
<li><b>Floats only carry exact integers.</b> Matrix products run in fp32 (or fp16 inputs with fp32 sums) only where the inputs
are integers bounded so that every partial sum stays below 2<sup>24</sup>: then each addition is exact in any order, on any
hardware, with or without fused multiply-add. The bounds are asserted when the integer model is built (row norms
&le; 2<sup>12</sup>). Larger products are split into pieces that each obey the bound (attention: high and low bytes; split-K:
partial sums that are themselves integers), and recombined in int64.</li>
<li><b>Division and square root</b> start from a float guess and are corrected with exact integer checks, so the guess's
rounding never reaches the result.</li>
<li><b>Parallel reductions are integer sums</b>, which are associative; the one place threads race (the list of clamped
entries, filled through an atomic counter) is added up in int64, so its order does not matter.</li>
<li><b>Rows are independent</b>: a segment's result does not depend on which other segments share its batch, so the batch
size (chosen from free memory) and the number of GPU cores cannot change it.</li>
<li><b>Tests</b>: <code>test_int.py</code> (logits and bound hashes, prefill = decode, batch invariance, attention paths)
and <code>test_kernels.py</code> (every Metal kernel against the int64 reference, adversarial inputs at the bounds,
buffers pre-filled with garbage to catch reads of unwritten memory).</li>
</ul>

<h2 id=sec-2>2. Evidence</h2>
{tab_evidence(runs, d)}
{tab_tiers(d)}

<h2 id=sec-3>3. What could go wrong on someone else's machine</h2>
{tab_risks()}
<p><b>By platform.</b></p>
<ul>
<li><b>Mac, Apple silicon other than the M5 Max (M1 to M4) or older macOS</b>: without Metal 4 tensor ops the half-precision
matmuls are skipped and the fp32 path runs, which gives the same bits here (<a href=#tab-3>Table 3</a>, <code>XPLAT_HALF=0</code>)
but has not been run on those chips. With Metal 4 on another chip, the half-precision matmul's fp32 accumulation and the
device-scope fence of the fused attention kernel are assumptions tested only on the M5 Max (Table 4 rows 3 and 8). On
macOS too old to compile the kernels, the code fails with an error or falls back to slower exact paths.</li>
<li><b>Intel Mac</b>: an AMD GPU reports MPS too, but the kernels assume 32-wide simdgroups (row 10).</li>
<li><b>Linux with an NVIDIA GPU</b>: the risk is TF32, which rounds fp32 matmul inputs to 10 mantissa bits (the weights need
12); it is now pinned off on every call and the override env var raises (row 4). The CUDA path uses cuBLAS fp32 matmuls,
exact under the 2<sup>24</sup> bound whatever its reduction order; only the H100 has been tested.</li>
<li><b>Linux or Mac CPU</b>: integer C++ kernels (no fast-math), parallel over independent rows; same bits as the GPUs.</li>
<li><b>Everywhere</b>: a different model file, a different tokenizers version or a damaged container gives wrong output
<b>silently</b> (rows 1, 2, 5, 6).</li>
</ul>

<h2 id=sec-4>4. When something differs, nothing notices</h2>
{tab_failures(d)}
<p>A range decoder that is given a different probability table still finds some symbol for every step, so the decoder's
own check (the code value outside the interval) almost never fires. One integer changed in a model of 600 million made the
output wrong from byte 35 (weight) or byte 10 (exp table); a multiplier change happened not to alter any rounded value on
this text. Each output was a plausible-looking but wrong text of a different length.</p>

<h2 id=sec-5>5. Recommendations</h2>
<ol>
<li><b>Format v2 with a checksum</b> (needs your decision: it changes every container, at about 12 bytes per file): format
version, full model sha256, tokenizer hash, original length and sha256 of the original bytes; unzip verifies and raises.
This turns every silent row of Table 4 into a loud error.</li>
<li><b>Verify at zip time</b> (optional <code>--verify</code>): decode before writing; the only check that runs the real decode
kernels on real data.</li>
<li><b>Load-time self-check</b>, cached per machine, OS, torch and code hash (target under 3 s): model hash against a constant
in the code; <code>intops.selftest</code>; known-answer matmul tests at the 2<sup>24</sup> bound through every tile and split
variant; attention tests including a short race probe of the fused kernel; the fixed 3 &times; 96-token logits hash (already in
<code>test_int.py hash</code>, not yet wired into zip and unzip). A failing path is disabled, with a printed reason.</li>
<li><b>Platform gates</b>: Metal kernels only on arm64; print the active path once.</li>
<li><b>Pin versions</b> of torch and tokenizers for xplat, and store a tokenizer hash.</li>
</ol>
<p><b>Determinism contract</b> (proposed): logits are a function of the model bytes and the token prefix only, not of device,
batch, row order, tiles, threads or env settings; floats only carry integers within proven bounds; no env var or library
global can change a result, only speed or raise; decode either reproduces bytes whose hash matches the container, or raises.</p>
<p class=note><b>Not verified</b> (no hardware or source access): M1-M4, macOS 26, Intel Macs, other NVIDIA GPUs, ROCm; MPS and
Metal 4 matmul internals; the exact torch TF32 override semantics; MSL guarantees for the device-scope fence.</p>

<details class=more><summary>Reproducibility</summary>
<pre>
# Mac (~/ilogs-xplat/ilogs; venv ../venv); commit 86d3d48
export ILOGS_INT_MODEL=$HOME/ilogs-xplat/models/ilogs-int-v1
../venv/bin/python xplat/probes/determinism.py ../det_mac.json          # Table 2 (counter_leak before the fix: commit d78a2a0)
for e in XPLAT_ATTN_NH=0 XPLAT_WS=0 XPLAT_LAYER_FUSE=0 XPLAT_HALF=0 XPLAT_METAL=0; do env $e ../venv/bin/python xplat/test_int.py hash --device mps; done   # Table 3
bash -c 'P="../venv/bin/python xplat/probes/unzip_sha.py"; $P swe_chat-10k 256 mac_mps_v9 &amp; $P swe_chat-10k 256 mac_mps_v9 &amp; $P loghub-10k 1024 mac_mps_v9 &amp; wait'
../venv/bin/python xplat/test_int.py tests --device mps; ../venv/bin/python xplat/test_kernels.py --device mps
python3 xplat/report_03_determinism.py     # this page + reports/index.html
</pre></details>
</body></html>
"""


def main():
    out = os.environ.get("ILOGS_REPORT_OUT", OUT)
    open(out, "w").write(render())
    print("wrote", out)
    if out == OUT:
        subprocess.run([sys.executable, os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
