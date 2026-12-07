"""cmix-neif 2.0 section of report 01: Table N1 (every neif2 experiment, est. change of S), v2 = best measured arm.

Inputs: results/neif2_runs.jsonl (GPU arms, scripts/neif2/nt/run_one.sh), results/neif2_container.jsonl (order-0 code-byte
proxy per run, scripts/neif2/nt/container_rows.py), results/neif2_cpu_tuning.json and notes/neif2_cpu_track.md (CPU track).
Change of S = loss part (bits/token vs shipped H1 x tokens / 8 x pass-through) + 2 x change of weight code bytes (the weights
sit in the compressor and count again in S). Pass-through 0.75 is the fx2 quantization-gap replay; 0.51 is what v1's
continued-QAT gain passed through in its replay (Sec. 3.10), shown as a second column.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
S0 = 93_388_956          # cmix-neif 2.0, S in bytes
TOK = 487_298_491        # scored positions of the full training package
H1 = 1.405072            # shipped strict, bits/token (documented 1.4051)
PT, PT2 = 0.75, 0.51
GOAL = -0.02 * S0
CPU = {"win2560_e4": 4.2, "win2560_e8": 4.2, "win3072_e4": 8.4, "w2304_e8": 2.0, "w2560_t2_e8": 4.2, "w2560_t2d_e8": 4.2,
       "w2560_t2_e16": 4.2, "loop_e8": 3.1, "w2560_t2e_e8": 4.2, "w2560_t2d_lo_e16": 4.2, "w2560_t2f_e8": 4.2}

G = "the int4 model codes 0.060 bits/token worse than the best cooled bf16 state"
R = "the size term trades loss for smaller weight codes, which count twice in S"
W = "longer context, at a decode CPU cost"
ARMS = [  # name, idea, why, note
    ("t1a_e8", "Continued QAT from shipped, 8 epochs, lr x0.2&rarr;0.025", G, ""),
    ("t1a_hi_e8", "Continued QAT, 8 epochs, lr x0.5&rarr;0.025", G, "higher lr is worse"),
    ("t1a_e16", "Continued QAT, 16 epochs, lr x0.2&rarr;0.025", G, "worse than 8 epochs: lr too high for long runs"),
    ("t1a_lo_e16", "Continued QAT, 16 epochs, lr x0.05&rarr;0.0125", G, "best pure-QAT arm: the low lr keeps improving"),
    ("t2_e8", "Size term &lambda; x1.33, 8 epochs", R, ""),
    ("t2c_e8", "Size term &lambda; x1.66, 8 epochs", R, ""),
    ("t2d_e8", "Size term &lambda; x2.0, 8 epochs", R, "the trend has not peaked at x2"),
    ("t2_e16", "Size term &lambda; x1.33, 16 epochs", R, "lr x0.2 overtrains at 16 epochs"),
    ("t3_e16", "Top 5% of rows (Fisher) on a 5-bit grid, 16 epochs", "sensitive rows get more levels", "almost nothing"),
    ("win2560_e4", "Window 2048 &rarr; 2560, 4 epochs", W, ""),
    ("win2560_e8", "Window 2560, 8 epochs", W, "worse than 4 epochs (lr x0.2)"),
    ("win3072_e4", "Window 3072, 4 epochs", W, "no better than 2560 at twice the CPU"),
    ("w2304_e8", "Window 2304, 8 epochs", W, ""),
    ("w2560_t2_e8", "Window 2560 + &lambda; x1.33, 8 epochs", W + "; plus " + R, ""),
    ("w2560_t2d_e8", "Window 2560 + &lambda; x2.0, 8 epochs", W + "; plus " + R, "window and size term add"),
    ("w2560_t2_e16", "Window 2560 + &lambda; x1.33, 16 epochs", W + "; plus " + R, ""),
    ("w2560_t2e_e8", "Window 2560 + &lambda; x3.0, 8 epochs", W + "; plus " + R, "best &lambda;"),
    ("w2560_t2f_e8", "Window 2560 + &lambda; x4.0, 8 epochs", W + "; plus " + R, "past the peak: loss grows faster than the weights shrink"),
    ("w2560_t2d_lo_e16", "Window 2560 + &lambda; x2.0, 16 epochs, lr x0.05&rarr;0.0125", W + "; plus " + R, "lower lr gives a better loss but smaller code cuts; &minus;15 KB vs v2&apos;s 8-epoch recipe"),
    ("dict_e8", "Regrouped word dictionary (corpus-tuned classes), new stream, 8 epochs", "the first code byte acts as a word class (&minus;0.2 MB on fx2)", "warm start from the shipped weights fails: 54,407 words change code, loss starts at 1.30 nats and plateaus near 1.03; would need training from scratch"),
    ("kd_e8", "Distillation from the cooled bf16 model, 8 epochs", "a teacher 0.059 bits/token better than the student",
     "codes stop shrinking; +30% training time"),
    ("loop_e8", "One KDA layer repeated with shared weights, 8 epochs", "more compute without more weights",
     "no gain over t1a_e8; C++ engine has 16 layers fixed"),
    ("t1c_e16", "QAT 16 epochs from the cooled bf16 state", G, "the recipe re-ran the per-row level allocation; codes grew by 632 KB"),
]


def _jl(p):
    p = os.path.join(RES, p)
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def _bits(r):
    return r["bits_per_tok"] if "bits_per_tok" in r else r["nats_per_tok"] / 0.6931471805599453


def _f(x):
    return "&ndash;" if x is None else f"{x / 1e3:+,.0f}"


def _c(x):
    if x is None:
        return "&ndash;"
    cls = "posb" if x < 0 else ("negb" if x > 0 else "")
    return f'<b class="{cls}">{x / 1e3:+,.0f}</b>'


def section():
    runs = {r["run"]: r for r in _jl("neif2_runs.jsonl")}
    cont = {r["run"]: r for r in _jl("neif2_container.jsonl")}
    rows = []  # name, idea, why, data, loss, weights, total, total@PT2, verdict
    for name, idea, why, note in ARMS:
        r = runs.get(name)
        if not r or r.get("subset", "all") != "all" or r.get("score_phase") == "bf16":
            continue
        b = _bits(r)
        loss = (b * r.get("n_scored", TOK) - H1 * TOK) / 8  # total bits; the dictionary arm has its own token count
        w = cont.get(name, {}).get("dS_container_x2")
        tot, tot2 = loss * PT + (w or 0), loss * PT2 + (w or 0)
        cpu = CPU.get(name)
        v = ("works" if tot < 0 else "loses") + (f"; decode CPU +{cpu}%" if cpu else "") + (f"; {note}" if note else "")
        rows.append([name, idea, why, f"{b:.5f} ({b - H1:+.5f})", loss * PT, w, tot, tot2, v])
    ok = [r for r in rows if (CPU.get(r[0]) or 0) <= 4.2]
    best = min(ok, key=lambda r: r[6]) if ok else None
    if best:
        best[8] = "<b>v2 (best)</b>: " + best[8]
    rows.sort(key=lambda r: r[6])
    other = [  # idea, why, data, verdict
        ("Turn off activation fake-quant", "is activation rounding part of the gap?", "1.40862 (+0.00355)", "loses: +162 KB; the model was trained with it"),
        ("Window 2560 without retraining", "free longer context", "rand5 subset, +0.00745", "loses: about +340 KB; needs training (rows above)"),
        ("Greedy &plusmn;1 int4 code flips on the exact objective", "QAT leaves codes near rounding thresholds", "fit / eval page sets",
         "dead: no flip count improves even the fit pages; K=20000 costs about +2.5 MB"),
        ("Cooled bf16 start (b3_e0400, 8 epochs cosine)", "QAT started from an uncooled state (1.3774)", "bf16 1.34640",
         "0.031 bits/token better than b3_e0400; QAT from it (t1c_e16) lost on code size"),
        ("Mixer tuning (layer gains, end-stage lr, decay step, transformer-column lr)", "cheap exact knobs",
         "exact coder cost, two body slices + head", "no gain: every arm +1 to +105 KB or no effect"),
        ("Remove fxcm's per-context mixer inputs (and direct, indirect, SSE)", "free decode time for a longer window",
         "exact coder cost + CPU time", "drop: +226 to +250 KB for 2 to 4% CPU (within timing noise)"),
        ("Metadata and census transforms", "2.5 MB of head bytes", "exact per-byte coder cost", "dropped: near the information content; at most tens of KB"),
        ("Timestamp side column (from fx2)", "155,612 modern timestamps", "exact per-byte coder cost", "already in neif2 (88.8 KB, same as our coder)"),
        ("Mixer changes from v1 (comboE)", "transformer-aware mixing", "fx2 replay", "mostly already in neif2"),
        ("Header, binary and weight-rewrite savings from fx2/v1", "exact savings that worked on fx2", "neif2 source and container",
         "already in neif2 (own packer, flags, permutation coding of the container)"),
    ]
    body = "".join(f"<tr{' class=v1' if r is best else ''}><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td class=r>{_f(r[4])}</td>"
                   f"<td class=r>{_f(r[5])}</td><td class=r>{_c(r[6])}</td><td class=r>{_f(r[7])}</td><td>{r[8]}</td></tr>" for r in rows)
    body += "".join(f"<tr><td>{o[0]}</td><td>{o[1]}</td><td>{o[2]}</td><td class=r>&ndash;</td><td class=r>&ndash;</td>"
                    f"<td class=r>&ndash;</td><td class=r>&ndash;</td><td>{o[3]}</td></tr>" for o in other)
    bt = best[6] if best else 0.0
    bt2 = best[7] if best else 0.0
    bullet = (f"<li><b>Current goal (2026-12-06): cut cmix-neif 2.0 (S = {S0:,} B) by 2% (&minus;{-GOAL / 1e6:.2f} MB).</b> "
              f"<b>Status: not reached.</b> Best measured: v2 = {best[1] if best else '&ndash;'}, estimated <b>{bt / 1e6:+.3f} MB</b> "
              f"({100 * bt / S0:+.2f}% of S, {100 * bt / GOAL:.0f}% of the goal; {bt2 / 1e6:+.3f} MB at the lower pass-through {PT2}). "
              f"Most of it is smaller weight codes from a stronger size term, measured by an entropy proxy, not yet by a built container "
              f"(Table <a href='#tab-n1'>N1</a>, Sec. <a href='#sec-n'>N</a>).</li>")
    html = f"""<h2 id=sec-n>N. cmix-neif 2.0: the current base (goal &minus;2%)</h2>
<p>Since 2026-12-06 the work builds on cmix-neif 2.0 (S = {S0:,} B; 16-layer int4 transformer, 9.29M parameters, 49 h single core).
All arms continue training from the shipped weights with the author's trainer on the full training package (487.3M positions) and are scored
strictly on the full stream; the shipped weights score {H1} bits/token there (documented 1.4051) and our GPU scorer agrees with the C++ engine to 2.3e-4.
Change of S = (bits/token &minus; {H1}) &times; {TOK:,} / 8 &times; pass-through + 2 &times; change of the weight codes' order-0 bytes.</p>
<ul>
<li><b>The size term is the lever</b>: raising the author's rate penalty &lambda; from x1 to x1.33 / x1.66 / x2.0 shrinks the weight codes by 116 / 183 / 242 KB per copy for little loss, and the total peaks near x3 (x4 shrinks the codes by 55 KB more per copy but costs 120 KB more loss).</li>
<li><b>Window 2560 helps, 3072 does not add</b>: about &minus;0.0048 bits/token after 4 epochs, for +4.2% decode CPU; it stacks with the size term (best row).</li>
<li><b>The continued-QAT learning rate was too high</b>: at lr x0.2, 16 epochs is worse than 8; at x0.05, 16 epochs is the best pure-QAT arm. With the size term, x0.05 for 16 epochs is 15 KB worse than x0.2 for 8 epochs, so the best rows use x0.2.</li>
<li><b>Did not work</b>: distillation from a cooled bf16 teacher, a repeated shared-weight layer, 5-bit sensitive rows, int4 code flips, QAT from the cooled state with re-allocated levels, all mixer tuning, removing fxcm's inputs to free time, and the regrouped word dictionary (round trip exact, but the warm start loses about +3.8 MB: the shipped weights no longer fit the new codes).</li>
<li><b>Caveats</b>: (1) the weight-code column is an order-0 entropy proxy (it matches the shipped container, 3.180 vs 3.18 bits/weight) and assumes the real container tracks it; the stronger size terms also prune rows, so the container must be built and the archive replayed to confirm. (2) The loss part uses pass-through {PT}; v1's QAT gain passed through at only {PT2} (Sec. <a href="#sec-3-10">3.10</a>), shown as a second column. (3) No arm was run through the full 49 h compressor.</li>
<li><b>Open leads, not run</b> (the user stopped after the final round, 2026-12-07): building the real container and C++ replay for v2 (&lambda; x3) to confirm the proxy; &lambda; between x3 and x4; the regrouped dictionary trained from scratch (a full 49 h-class training run, not a warm start).</li>
</ul>
<table id=tab-n1><caption><b>Table N1.</b> cmix-neif 2.0 experiments, sorted best to worst by estimated change of S (KB, negative = better, blue); rows without a number last. Loss part at pass-through {PT}; the last number column repeats the total at {PT2}. <b>v2</b> (bold) = the best arm whose decode CPU cost fits the time margin (9.6%).</caption>
<tr><th>idea</th><th>why</th><th>strict bits/token (vs {H1})</th><th>loss part (KB)</th><th>weights x2 (KB)</th><th>change of S (KB)</th><th>at {PT2} (KB)</th><th>verdict</th></tr>{body}</table>
<p>CPU track (notes/neif2_cpu_track.md): the transformer is 67.8% of decode CPU and fxcm 14.8%; every mixer knob tried costs bytes, and removing fxcm's inputs
frees only 2 to 4% CPU for about +230 KB, so a longer window has to be paid from the existing 9.6% margin.</p>"""
    return bullet, html
