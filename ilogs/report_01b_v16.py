"""Report 01b Sec. 10.5: the v14 probe engine (int-v3 on CUDA) and the plan for v16, a header per 1 GB chunk.

Reads data/benchmarks/results/v14_int (probe_<part>_<segment>.json from data/benchmarks/v14_probe_bench.py; intv3_check.json and
intv4_k4_check.json from data/benchmarks/intv3_check.py) and data/benchmarks/results/v16_gb (<set>.json from
data/benchmarks/gb_header_probe.py, CPU only).
"""
import json, os
from pathlib import Path

from .report_01b_v11 import _dd

B = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "results"
SETS = [("agenttrove", "AgentTrove (agent traces)"), ("swe_smith", "SWE-smith (agent traces)"), ("clp_logs", "CLP system logs")]
PARTS = {"pairlogs": "PairLogsLong", "enwik8": "enwik8"}


def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def tab_probe(n):
    rows = ""
    for part in ("pairlogs", "enwik8"):
        for seg in (8192, 32768):
            r = _j(B / "v14_int" / f"probe_{part}_{seg}.json")
            if not r:
                continue
            a, b = r["v13"], r["v14probe"]
            ok = "yes" if a["roundtrip"] and b["roundtrip"] else "<b>no</b>"
            rows += (f"<tr><td>{PARTS[part]}</td><td>{seg:,}</td><td>{a['ratio']:.2f}</td><td>{b['ratio']:.2f} {_dd(b['ratio'], a['ratio'])}</td>"
                     f"<td>{a['zip_s']:.1f}</td><td>{b['zip_s']:.1f} {_dd(b['zip_s'], a['zip_s'], higher=False)}</td>"
                     f"<td>{a['unzip_s']:.1f}</td><td>{b['unzip_s']:.1f} {_dd(b['unzip_s'], a['unzip_s'], higher=False)}</td><td>{ok}</td></tr>")
    if not rows:
        return ""
    return (f'<table id=tab-{n}><caption><b>Table {n}.</b> The int-v3 engine for v14 (ilogs/engine_intv3.py) end to end against v13, '
            'with v13&rsquo;s coder settings, on one H100 in the same job (1 MB benchmark parts, minified; ratio = input / output '
            'bytes; zip and unzip in seconds, model load excluded, one run). The model is the provisional int-v3 probe: v12 remapped to '
            'the pruned vocabulary with an int8 head, static int8 inputs of the norms and attention output and int8 q, with no heal, '
            'so its ratio is not v14&rsquo;s. Parentheses: change against v13 (blue = better). Both engines also match their '
            'reference test vectors bit for bit (int-v3; the v15 K4 draft incl. a 16,384-token row on split-K attention). '
            'data/benchmarks/v14_probe_bench.py, jobs 2665743-2665744.</caption><thead><tr><th>part</th><th>segment</th>'
            '<th>ratio v13</th><th>ratio int-v3 probe</th><th>zip v13</th><th>zip int-v3</th><th>unzip v13</th><th>unzip int-v3</th>'
            f'<th>exact</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_gb(n):
    R = [(k, name, _j(B / "v16_gb" / f"{k}.json")) for k, name in SETS]
    R = [x for x in R if x[2]]
    if not R:
        return ""
    pc = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    line = lambda lab, f: f"<tr><td>{lab}</td>" + "".join(f"<td>{f(r)}</td>" for _, _, r in R) + "</tr>"  # noqa: E731
    sep = lambda lab: f"<tr class=sep><td colspan={len(R) + 1}>{lab}</td></tr>"  # noqa: E731
    body = "".join([
        line("bytes (GB)", lambda r: f"{r['bytes'] / 2**30:.2f}"),
        line("bytes per token", lambda r: f"{r['tokenize']['bytes_per_token']:.2f}"),
        line("tokenize MB/s (48 cores)", lambda r: f"{r['tokenize']['mb_s']:.0f}"),
        sep("active vocabulary (of 110,760 ids)"),
        line("distinct ids in the GB", lambda r: f"{r['vocab']['distinct']:,}"),
        line("ids covering 99.9% of tokens", lambda r: f"{r['vocab']['cover999']:,}"),
        line("distinct ids per 64 MB (median)", lambda r: f"{r['vocab']['per_64mb_median']:,}"),
        sep("per-GB token merges on freed ids: tokens saved"),
        *[line(f"{k:,} new ids", lambda r, k=k: pc(r["merges"]["rounds"][str(k)]["saved"])) for k in (1024, 4096, 16384, 32768)],
        sep("tokens whose 16 preceding tokens occurred before, followed by the same token"),
        line("earlier occurrence within 8K tokens", lambda r: pc(r["copy"]["16"]["within_8k"])),
        line("within 32K tokens", lambda r: pc(r["copy"]["16"]["within_32k"])),
        line("anywhere in the GB", lambda r: pc(r["copy"]["16"]["anywhere_gb"])),
        sep("other"),
        line("bytes in repeated lines (48+ B), same session", lambda r: pc(r["dedup"]["within_session"])),
        line("bytes in repeated lines, anywhere in the GB", lambda r: pc(r["dedup"]["anywhere_gb"])),
        line("tokens in hex / UUID / base64 / digit runs", lambda r: pc(r["spans"]["est_token_share"])),
    ])
    return (f'<table id=tab-{n}><caption><b>Table {n}.</b> What a header per 1 GB chunk could remove, measured on 1 GB samples (CPU, '
            'no model): sessions of two agent-trace sources and six system-log sources of the CLP benchmark (JSON lines), in file order '
            'and minified as the coder does, tokenized with the pruned tokenizer of v14. <i>Merges</i>: a post-pass on token ids that '
            'merges the most frequent adjacent pairs into new ids (rounds of the top 1K-16K pairs, greedy left to right, merged ids can '
            'merge again; exactly invertible, 8 bytes per new id in the header). <i>Copy</i>: an upper bound on the tokens an exact '
            'copy from earlier text could supply, by how far back the earlier occurrence is. Spans: share of tokens inside hex (16+), '
            'UUID, base64 (24+) or 6+ digit runs. data/benchmarks/gb_header_probe.py, jobs 2665884-2665886 (48 cores, 1-2 min '
            f'each).</caption><thead><tr><th></th>{"".join(f"<th>{name}</th>" for _, name, _ in R)}</tr></thead><tbody>{body}</tbody></table>')


def summary():
    r = _j(B / "v16_gb" / "clp_logs.json"), _j(B / "v16_gb" / "swe_smith.json")
    if not all(r):
        return ""
    return ("A CPU probe on 1 GB samples for the next design, a header per 1 GB chunk (<a href=\"#sec-10-5\">Sec. 10.5</a>), finds "
            f"that per-GB token merges cut the tokens to decode by {100 * r[1]['merges']['rounds']['4096']['saved']:.0f}% (agent traces) "
            f"to {100 * r[0]['merges']['rounds']['4096']['saved']:.0f}% (system logs) with 4,096 new ids, and that copies from anywhere "
            f"in the GB could supply {100 * r[1]['copy']['16']['anywhere_gb']:.0f}% of SWE-smith tokens against "
            f"{100 * r[1]['copy']['16']['within_32k']:.0f}% within a 32K segment. ")


def section(n0, plan_html=""):
    """HTML of Sec. 10.5; tables n0, n0 + 1."""
    tp, tg = n0, n0 + 1
    return f"""<h3 id=sec-10-5>10.5 The v14 engine, and a plan for v16: a header per GB</h3>
<p><b>The int-v3 engine.</b> v14&rsquo;s integer format (int-v3) runs on a new CUDA engine (ilogs/engine_intv3.py): the LM head is
one int8 dot (1.15 ms per 2,048 rows against 4.0 ms for v13&rsquo;s int16 head), norms and attention outputs use static
power-of-two scales, and q is int8 per row so attention scores are one int8 dot. With the provisional (unhealed) model it zips
14-19% faster than v13 at the same coder settings, with exact round trips (<a href="#tab-{tp}">Table {tp}</a>); its ratio is
0.7-0.9% lower until the v14 heal (running) recovers it. The same engine runs the v15 draft of 4-bit global keys, matching its
test vector on short, long and 16,384-token rows. The Mac session decodes the probe&rsquo;s H100-made files bit for bit on the
MacBook GPU.</p>
{tab_probe(tp)}
<p><b>A header per GB (v16).</b> The user asked for much larger speed-ups on inputs of 1 GB and more: cut the input into 1 GB chunks,
each with a header that tells the decoder what is in the chunk (for example which tokens occur, with a tokenizer adapted to
them) and with invertible preprocessing that takes long or hard-to-code substrings out before the model runs. Unzip time is
the number of decode steps times the cost per step, so the header can help in three ways: fewer tokens (merges, side
streams), tokens decoded without a model step (copies), and cheaper steps (a smaller head over the active ids, shorter
attention once copies cover the long range). <a href="#tab-{tg}">Table {tg}</a> measures the room for each on 1 GB samples.</p>
{tab_gb(tg)}
{plan_html}"""


PLAN = """<p><b>Plan.</b> Drafted with Fable in two rounds (design, then a revision on these numbers). Three findings set it. (1)
Copies are mostly long range on agent traces: SWE-smith goes from 27% of tokens copyable within a 32K segment to 60% across the
GB (22% of its bytes are lines repeated in other sessions: the same repositories and tool outputs). A short shared prompt cannot
hold that, but a dedup with a 1 GB window can, at no model cost. (2) Per-GB merges remove 45-76% of tokens at 4,096 new ids,
but merges and copies remove the same repeats, so the merge pass must be rerun on what is left after dedup. Also, new ids need
embeddings and head rows the model has never seen, so merges are used for speed only through a model trained once to step per
merged patch (a local decoder codes the base tokens inside a patch), not by retraining per GB. (3) The active vocabulary is
small on system logs (6.7K ids, a head 16x smaller) but about 70K ids on agent traces, so a subset head is a small gain there.
Tokenization at 12-21 MB/s on 48 cores is far faster than zip (0.3-0.5 MB/s per H100), so a per-GB pre-screen is cheap.</p>
<ul>
<li><b>v16a</b>: a 1 GB container with a header (stream directory, segment table, active-id bitmap of 14 KB); dedup of repeats
from anywhere in the GB as holes the LLM never decodes (today&rsquo;s dedup with a 1 GB window), tuning the minimum match;
LM head and CDF over the active ids. Expected 1.7x-2.6x fewer decoded tokens from dedup by the 32-token copy bound, measured end
to end before anything else.</li>
<li><b>v16b</b>: side streams for hex, UUIDs, base64, digit runs and timestamps (27% of system-log tokens, 7-9% of agent-trace
tokens), each value replaced by one placeholder token and coded by a deterministic CPU coder (deltas for timestamps and counters).</li>
<li><b>v16c</b>: near copies (inside a segment) prefilled in one multi-row pass instead of stepped, and a per-GB phrase dictionary
whose continuations are coded by a count model, if a teacher-forced pass shows the model spends little on their interior tokens.</li>
<li><b>v17</b>: a patch model on per-GB merges (trunk steps once per merged patch; trained once with random merge sets), if a short
float fine-tune keeps the ratio within 5%: 4-5x fewer trunk steps on agent traces, more on logs.</li>
</ul>"""
