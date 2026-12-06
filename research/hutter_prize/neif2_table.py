"""cmix-neif 2.0 section of report 01: Table N1 (every neif2 hypothesis, est. change of S) and the v2 estimate.

Inputs: results/neif2_runs.jsonl (GPU arms, run_one.sh), results/neif2_container.jsonl (order-0 code-byte proxy per run),
results/neif2_knockout.json (CPU track). Change of S = loss part (bits/token vs shipped H1 x tokens / 8 x pass-through)
+ 2 x change of weight code bytes (weights sit in the compressor and count again in S).
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
S0 = 93_388_956          # cmix-neif 2.0, S in bytes
TOK = 487_298_491        # scored positions of the full training package
H1 = 1.405072            # shipped strict, bits/token (target 1.4051)
PT = 0.75                # pass-through (whole-stream replay on fx2, Sec. 3.10)
GOAL = -0.02 * S0


def _jl(p):
    p = os.path.join(RES, p)
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def _bits(r):
    if "bits_per_tok" in r:
        return r["bits_per_tok"]
    return r["nats_per_tok"] / 0.6931471805599453 if "nats_per_tok" in r else None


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
    rows = []  # (idea, why, data, loss_B, weights_B, total_B, verdict)

    def arm(name, idea, why, verdict_ok, verdict_bad):
        r = runs.get(name)
        if not r or r.get("subset", "all") != "all" or r.get("score_phase") == "bf16":
            return
        b = _bits(r)
        loss = (b - H1) * TOK / 8 * PT
        w = cont.get(name, {}).get("dS_container_x2")
        tot = loss + (w or 0)
        rows.append((idea, why, f"full stream, {b:.5f} bits/token ({b - H1:+.5f})", loss, w, tot,
                     verdict_ok if tot < 0 else verdict_bad))

    arm("win2560_e4", "Attention window 2048 &rarr; 2560, 4 epochs of continued QAT",
        "longer context; the shipped model never trained at 2560",
        "<b>candidate (v2)</b>: decode CPU +4.2% (half the 9.6% time margin); mixes window and extra QAT epochs, t1a_e8 separates them", "loses")
    G = "the int4 model codes 0.060 bits/token worse than the best cooled bf16 state"
    R = "the size term trades loss for smaller weight codes, which count twice in S"
    W = "longer context; costs decode CPU (2304: +2%, 2560: +4.2%, 3072: +8.4%)"
    for n, idea, why in [("t1a_e8", "Continued QAT from shipped, 8 epochs, lr x0.2&rarr;0.025", G),
                         ("t1a_hi_e8", "Continued QAT, 8 epochs, lr x0.5&rarr;0.025", G),
                         ("t1a_e16", "Continued QAT, 16 epochs, lr x0.2&rarr;0.025", G),
                         ("t1a_lo_e16", "Continued QAT, 16 epochs, lr x0.05&rarr;0.0125", G),
                         ("t2_e8", "Size-term &lambda; x1.33, 8 epochs of QAT", R),
                         ("t2c_e8", "Size-term &lambda; x1.66, 8 epochs", R),
                         ("t2d_e8", "Size-term &lambda; x2.0, 8 epochs", R),
                         ("t2_e16", "Size-term &lambda; x1.33, 16 epochs", R),
                         ("t3_e16", "Top 5% of rows by Fisher on a 5-bit grid, 16 epochs of QAT", "sensitive rows get more levels"),
                         ("win2560_e8", "Window 2560, 8 epochs", W),
                         ("win3072_e4", "Window 3072, 4 epochs", W),
                         ("w2304_e8", "Window 2304, 8 epochs", W),
                         ("w2560_t2_e8", "Window 2560 + &lambda; x1.33, 8 epochs", W + "; plus " + R),
                         ("w2560_t2d_e8", "Window 2560 + &lambda; x2.0, 8 epochs", W + "; plus " + R),
                         ("w2560_t2_e16", "Window 2560 + &lambda; x1.33, 16 epochs", W + "; plus " + R),
                         ("kd_e8", "Distillation from the cooled bf16 model during 8 epochs of QAT", "a teacher 0.059 bits/token better than the student"),
                         ("loop_e8", "One KDA layer repeated with shared weights, 8 epochs", "more compute without more weights"),
                         ("t1c", "QAT 16 epochs from the cooled bf16 state (L4)", G)]:
        arm(n, idea, why, "works", "loses")

    nq = (1.408620 - H1) * TOK / 8 * PT
    rows.append(("Turn off activation fake-quant (int8 activations)", "is part of the gap activation rounding?",
                 "full stream, 1.40862 bits/token", nq, None, nq, "loses: the model was trained with it"))
    rows.append(("Window 2560 without retraining", "free longer context", "rand5 subset, +0.00745 bits/token",
                 0.00745 * TOK / 8 * PT, None, 0.00745 * TOK / 8 * PT, "loses (scaled from a 5% subset); needs training, see above"))
    rows.append(("Greedy &plusmn;1 int4 code flips on the exact objective (L3)", "QAT leaves codes near rounding thresholds",
                 "pages d%16=0 fit / d%16=8 eval", None, None, None, "dead: no flip count improves even the fit pages; K=20000 costs about +2.5 MB"))
    rows.append(("Metadata and census transforms (T5/T6)", "2.5 MB of head bytes", "exact per-byte coder cost",
                 None, None, None, "dropped: neif2 is near the information content; at most tens of KB"))
    rows.append(("Timestamp side column (from fx2)", "155,612 modern timestamps", "exact per-byte coder cost",
                 None, None, None, "already in neif2 (88.8 KB, same as our coder)"))
    rows.append(("Mixer changes from v1 (comboE, &minus;0.10% on v1)", "transformer-aware mixing", "fx2 replay",
                 None, None, None, "mostly already in neif2; one learning-rate arm queued on the CPU track"))
    rows.append(("Cooled bf16 start (L4: b3_e0400, 8 epochs cosine)", "QAT started from an uncooled state (1.3774)",
                 "full stream, bf16 1.34640 bits/token", None, None, None,
                 "start for T1c: 0.031 better than b3_e0400, 0.0014 above b2 (1.3450)"))

    rows.sort(key=lambda r: (r[5] is None, r[5] if r[5] is not None else 0))
    body = "".join(f"<tr{' class=v1' if 'v2' in r[6] else ''}><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td>"
                   f"<td class=r>{_f(r[3])}</td><td class=r>{_f(r[4])}</td><td class=r>{_c(r[5])}</td><td>{r[6]}</td></tr>" for r in rows)
    v2 = [r for r in rows if "v2" in r[6]]
    v2b = sum(r[5] for r in v2) if v2 else 0.0
    pending = [n for n in ["t1a_e16", "t1a_lo_e16", "t3_e16", "win2560_e8", "win3072_e4", "t2c_e8", "t2d_e8", "t2_e16", "w2304_e8", "w2560_t2_e8", "w2560_t2d_e8", "w2560_t2_e16", "kd_e8", "loop_e8", "t1c"]
               if n not in runs]
    bullet = (f"<li><b>Current goal (2026-12-06): cut cmix-neif 2.0 (S = {S0:,} B) by 2% (&le; {(S0 + GOAL) / 1e6:.2f} MB, "
              f"&minus;{-GOAL / 1e6:.2f} MB).</b> Status: v2 = neif2 + window 2560 with 4 epochs of QAT, estimated at "
              f"<b>{v2b / 1e6:+.3f} MB</b> ({100 * v2b / S0:+.2f}% of S, {100 * v2b / GOAL:.0f}% of the goal), not yet built or replayed; "
              f"{len(pending)} GPU arms still running (Table <a href='#tab-n1'>N1</a>, Sec. <a href='#sec-n'>N</a>).</li>")
    html = f"""<h2 id=sec-n>N. cmix-neif 2.0: the current base (goal &minus;2%)</h2>
<p>Since 2026-12-06 the work builds on cmix-neif 2.0 (S = {S0:,} B; 16-layer int4 transformer, 9.29M parameters). The shipped weights score
{H1} bits/token on the full training package with our GPU scorer (documented 1.4051), and the scorer agrees with the C++ engine to 2.3e-4.
Each row's change of S = (bits/token &minus; {H1}) &times; {TOK:,} / 8 &times; pass-through {PT} + 2 &times; change of the weight codes' order-0 bytes
(a proxy that matches the shipped container: 3.180 vs 3.18 bits/weight). <b>v2</b> (bold) is the best combination so far. Still running: {', '.join(pending) or 'none'}.</p>
<table id=tab-n1><caption><b>Table N1.</b> cmix-neif 2.0 hypotheses, sorted best to worst by estimated change of S (KB, negative = better, blue); rows without a number last.</caption>
<tr><th>idea</th><th>why</th><th>data / score</th><th>loss part (KB)</th><th>weights x2 (KB)</th><th>change of S (KB)</th><th>verdict</th></tr>{body}</table>
<p>CPU track (notes/neif2_cpu_track.md): the transformer is 67.8% of decode CPU, fxcm 14.8%; knocking out direct, indirect, match and SSE models costs under 0.015%,
so removing them frees about 0.9% of CPU; the fxcm removal test (to free time for a longer window) and mixer tuning are queued.</p>"""
    return bullet, html
