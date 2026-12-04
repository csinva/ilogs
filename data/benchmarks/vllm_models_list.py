"""Render report 00 Table 1 (top of reports/00_algorithm.html, included by logpile/report_00.py): the LMs tested with logpile, whether each works on CPU (Table 1's logpile columns,
data/benchmarks/sec1_data.py) and on the GPU coder, from
data/benchmarks/results/vllm_models/<model>.json (data/benchmarks/vllm_models.py: one entry per dataset set; sizes and
times are summed over the sets present, each set coded in one batch). Candidates not yet run are listed with the
outcome the vLLM 0.31 source predicts for their layer types.
Usage: .venv/bin/python -m logpile.report_00 (this file alone only prints the start of the table)
"""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data/benchmarks/results/vllm_models"
# repo: (weights in GB, layer type, prediction from the vLLM 0.31 source)
ATTN, HYB = "attn", "hybrid"
CANDIDATES = {
    "Qwen/Qwen3-1.7B": (4.1, ATTN), "Qwen/Qwen3-4B": (8.0, ATTN), "Qwen/Qwen2.5-0.5B": (1.0, ATTN),
    "Qwen/Qwen2.5-1.5B": (3.1, ATTN), "HuggingFaceTB/SmolLM2-360M": (0.7, ATTN), "HuggingFaceTB/SmolLM2-1.7B": (3.4, ATTN),
    "HuggingFaceTB/SmolLM3-3B": (6.2, ATTN), "meta-llama/Llama-3.2-1B": (2.5, ATTN),
    "google/gemma-3-270m": (0.5, ATTN),
    "google/gemma-3-1b-pt": (2.0, ATTN),
    "microsoft/Phi-4-mini-instruct": (7.7, ATTN), "ibm-granite/granite-3.3-2b-base": (5.1, ATTN),
    "allenai/OLMo-2-0425-1B": (5.9, ATTN),
    "ibm-granite/granite-4.0-h-350m": (0.7, HYB), "LiquidAI/LFM2-350M": (0.7, HYB), "tiiuae/Falcon-H1-0.5B-Base": (1.0, HYB),
}
# models tested (CPU and/or GPU): parameters, context window in tokens
MODELS = {"openai-community/gpt2": ("124M", "1,024"), "openai-community/gpt2-xl": ("1.5B", "1,024"),
          "HuggingFaceTB/SmolLM2-135M": ("135M", "8,192"), "Qwen/Qwen3-0.6B": ("0.6B", "40,960"), "Qwen/Qwen3-0.6B-Base": ("0.6B", "32,768"),
          "Qwen/Qwen3-0.6B-Base@fp8": ("0.6B", "32,768"), "Qwen/Qwen3-0.6B-FP8": ("0.6B", "40,960"),
          "Qwen/Qwen3-0.6B-GPTQ-Int8": ("0.6B", "40,960"), "RedHatAI/Qwen3-0.6B-quantized.w4a16": ("0.6B", "40,960"),
          "ibm-granite/granite-4.0-350m": ("350M", "32,768"), "Qwen/Qwen3.5-0.8B": ("0.8B", "")}
CPU_REPO = {"GPT-2": "openai-community/gpt2", "SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M", "Qwen3-0.6B": "Qwen/Qwen3-0.6B"}
TOGGLE = ('<a href="#tab-1-notes" style="white-space:nowrap" onclick="event.preventDefault();event.stopPropagation();'
          "const d=document.getElementById('tab-1-notes');d.open=!d.open;this.lastChild.textContent=d.open?' \u25b4':' \u25be'\">"
          "NOTES<span> \u25be</span></a>")
# known without a run in vllm_models.py
KNOWN_FAIL = {"Qwen/Qwen3.5-0.8B": "engine refuses to start: no batch-invariant Gated DeltaNet kernels "
                                    "(<a href=\"01_basic_benchmarking.html#sec-3-2\">report 01, Sec. 3.2</a>)"}
EXPLAIN = {m: "; likely its integer weight-only matrix-multiply kernels are not batch-invariant"
           for m in ("Qwen/Qwen3-0.6B-GPTQ-Int8", "RedHatAI/Qwen3-0.6B-quantized.w4a16")}  # extra detail after the divergence explanation


def link(repo):
    repo, _, q = repo.partition("@")  # repo@fp8: the bf16 checkpoint quantized by vLLM when loading
    return f'<a href="https://huggingface.co/{repo}">{repo.split("/")[1]}</a>' + (f" ({q.upper()} by vLLM)" if q else "")


BITWISE = {"HuggingFaceTB/SmolLM2-135M": "smollm2-135m_bi"}  # runs in data/benchmarks/results/vllm_bitwise/summary.json


def bitwise(repo):
    p = ROOT / "data/benchmarks/results/vllm_bitwise/summary.json"
    runs = json.loads(p.read_text())["runs"] if p.exists() else {}
    run, q = runs.get(BITWISE.get(repo)), runs.get("qwen3-0.6b_bi", {}).get("decode_vs_prefill_equal", "?")
    if not run:
        return ""
    a, n = run["decode_vs_prefill_equal"].split("/")
    return f" at {int(n) - int(a)} of {n} positions (<a href=\"01_basic_benchmarking.html#tab-6\">report 01, Table 6</a>)"


def why(r):
    """Plain-words reason for a failure recorded by vllm_models.py."""
    e, stage = r.get("error", ""), r.get("stage", "")
    if e.startswith("StopIteration") or "mismatch" in e:
        return (f"engine starts, unzip diverges from zip ({'in the short warm-up' if stage.startswith('warm') else 'on the 10 KB inputs'})"
                + bitwise(r["model"]))
    if "batch_invariant mode is not supported" in e:
        return "refused at engine start: " + e.split(": ", 1)[-1]
    return e[:160]


def table_html():
    """Report 00 Table 1 (logpile/report_00.py includes it)."""
    R = {}
    for f in sorted(RES.glob("*.json")):
        r = json.loads(f.read_text())
        sets = r.get("sets", {})
        bad = [(k, v) for k, v in sets.items() if not v["works"]]
        if not r.get("error") and bad:  # failed on a dataset: report the first failing set
            r.update(error=bad[0][1].get("error", ""), stage=bad[0][1].get("stage", ""))
        if r.get("works"):
            r.update({k: sum(v[k] for v in sets.values()) for k in ("zipped", "bytes", "tokens", "zip_s", "unzip_s")}, nsets=len(sets))
        r["jobs"] = {str(r.get("slurm_job"))} | {str(v.get("slurm_job")) for v in sets.values()}
        R[r["model"]] = r
    jobs = sorted({j for r in R.values() for j in r["jobs"] if j and j != "None"})
    # CPU: Table 1's logpile columns (data/benchmarks/sec1_data.py), geometric mean over the 8 log and chat inputs
    from sec1_data import CPU, GPU, GROUPS, rows
    T1 = rows()
    files = [f for _, fs in GROUPS for f in fs]

    def gmean(m):
        v = [T1[f]["bytes"] / T1[f][m]["bytes"] for f in files if T1[f].get(m)]
        return (math.exp(sum(map(math.log, v)) / len(v)), all(T1[f][m]["roundtrip"] for f in files if T1[f].get(m)), len(v)) if v else None
    cpu = {CPU_REPO[m]: gmean(m) for m in CPU}
    gpu_t1 = gmean(GPU)
    names = list(dict.fromkeys(list(MODELS) + list(R) + list(KNOWN_FAIL)))
    body, notes = [], []
    for repo in names:
        params, ctx = MODELS.get(repo, ("", ""))
        c = cpu.get(repo)
        ccell = (f"<td style=\"white-space:nowrap\">&#x2705; {c[0]:.1f}</td>" if c[1] else "<td>&#x274C;</td>") if c else "<td class=sub style=\"white-space:nowrap\">not run</td>"
        r = R.get(repo)
        if r and r.get("works"):
            g = gpu_t1 if repo == "Qwen/Qwen3-0.6B" and gpu_t1 else None
            if not g:  # geometric mean over the same 8 inputs, from this model's per-file sizes
                v = [x["bytes"] / x["zipped"] for st in r.get("sets", {}).values() for k, x in st.get("files", {}).items() if k in files]
                g = (math.exp(sum(map(math.log, v)) / len(v)),) if len(v) == len(files) else (r["bytes"] / r["zipped"],)
            gcell = f"<td style=\"white-space:nowrap\">&#x2705; {g[0]:.1f}</td>"
        expl = ""
        if r and not r.get("works"):
            w = why(r); notes.append(repo)
            gcell = "<td>&#x274C;</td>"
            expl = (EXPLAIN.get(repo, "") + bitwise(repo)) if "diverges" in w else w
            if "diverges" in w:
                expl = "unzip diverges from zip: prefill and decode logits differ" + expl
        elif repo in KNOWN_FAIL:
            notes.append(repo)
            gcell, expl = "<td>&#x274C;</td>", KNOWN_FAIL[repo]
        elif not r:
            gcell = "<td class=sub style=\"white-space:nowrap\">not run</td>"
        body.append(f"<tr><td>{link(repo)}</td><td>{params}</td><td>{ctx}</td>{ccell}{gcell}<td style=\"color:var(--text-2);text-align:left\">{expl}</td></tr>")
    todo = [(m, gb, k) for m, (gb, k) in CANDIDATES.items() if m not in R]
    gb = sum(x[1] for x in todo)
    li = []
    if todo:
        li.append(f"<li><b>Not yet run on GPU</b> ({len(todo)}, {gb:.0f} GB of weights to download), with what the vLLM 0.31 source predicts "
                  "(only its attention backends report batch invariance). <i>Attention only</i>, so the engine should start but the round "
                  "trip needs a run (SmolLM2-135M is attention only too and fails): " +
                  ", ".join(f"{link(m)} ({g} GB)" for m, g, k in todo if k == ATTN) +
                  ". <i>Hybrid with mamba or short-convolution layers</i>, expected to be refused at engine start like Qwen3.5: " +
                  ", ".join(f"{link(m)} ({g} GB)" for m, g, k in todo if k == HYB) + ".</li>")
    cap = ("<b>Table 1.</b> Language models tested with logpile on CPU and on GPU. &#x2705; N: every input round-trips, at ratio N ("
           "original bytes / compressed bytes, geometric mean over the eight 10 KB log and chat inputs of <a href=\"01_basic_benchmarking.html#tab-3\">report 01, Table 3</a>); &#x274C;: fails (reason in the last column); context: window in tokens. "
           "CPU: fp32 with the shape-invariant kernels of <code>logpile/invariant</code>, Intel Xeon Platinum 8468V, 4 torch threads "
           "(<a href=\"01_basic_benchmarking.html#tab-3\">report 01, Tables 3</a>-<a href=\"01_basic_benchmarking.html#tab-4\">4</a>). GPU: the vLLM coder (<a href=\"#tab-2\">Table 2</a>; <a href=\"01_basic_benchmarking.html#sec-3\">report 01, Sec. 3</a>; vLLM 0.31, "
           "<code>VLLM_BATCH_INVARIANT=1</code>, bf16, one H100; <code>data/benchmarks/vllm_models.py</code>, slurm job"
           f"{'s' if len(jobs) > 1 else ''} {', '.join(jobs) or '&ndash;'}). " + TOGGLE.replace("NOTES", "Models not yet run"))
    block = (f"<div class=wide><table id=tab-1 class=cmp style=\"width:100%\"><caption>{cap}<details id=tab-1-notes style=\"font-size:.9em;"
             "color:var(--text-2);margin:.3em 0 0;text-align:left\"><summary style=\"display:none\">Table 1 notes</summary><ul>"
             + "".join(li) + "</ul></details></caption>\n<thead><tr><th>model</th><th>params</th><th>context</th>"
             "<th>CPU</th><th>GPU</th><th style=\"text-align:left\">why it fails</th></tr></thead><tbody>" + "".join(body) + "</tbody></table></div>")
    return block


def main():
    print(table_html()[:200])


if __name__ == "__main__":
    main()
