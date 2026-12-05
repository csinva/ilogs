"""Architecture diagram (inline SVG) and size table of the shipped fx2-cmix-T transformer for report 01.

All sizes come from results/arch_6m_q4.json (scripts/arch_sizes.py reads the shipped checkpoint). Stored-byte estimates use
upstream's measured coding rates (cpp_infer/COMPRESSION.md): int4 weights 3.786 bits each; the rest of the 2,930,652-byte
FX2TFWC2 file (scales, fp32 tensors, names, metadata) is reported as one remainder.
"""
import html, json, os

INT4_BITS = 3.786
S_RECORD = 100_424_672


def load(res_dir):
    return json.load(open(os.path.join(res_dir, "arch_6m_q4.json")))


def _groups(a):
    """per-part tensors: embeddings, KDA attention (per block), softmax attention (per block), MLP (per block), scalars"""
    kda_blocks = [i for i, k in enumerate(a["config"]["kimi_linear"]) if k]
    swa_blocks = [i for i, k in enumerate(a["config"]["kimi_linear"]) if not k]
    T = a["tensors"]
    one = lambda b, pred: [t for t in T if t["block"] == b and pred(t["local"])]
    g = dict(
        emb=[t for t in T if t["block"] is None and t["name"].endswith("embedding.weight") and not t["name"].startswith("un")],
        unemb=[t for t in T if t["name"] == "unembedding.weight"],
        kda=one(kda_blocks[0], lambda n: n.startswith("attention.")),
        swa=one(swa_blocks[0], lambda n: n.startswith("attention.")),
        mlp=one(0, lambda n: n.startswith("mlp.")),
        coef=[t for t in T if t["local"].endswith("_coefficient.value")],
        skip=[t for t in T if t["name"].startswith("skip_connection")],
    )
    return g, kda_blocks, swa_blocks


def _shape(t):
    s = t["shape"]
    return " x ".join(str(x) for x in s)


def _fmt(t):
    return "int4" if t["int4"] else "fp32"


LABEL = {
    "attention.query_projection.weight": "query projection", "attention.key_projection.weight": "key projection",
    "attention.value_projection.weight": "value projection", "attention.output_projection.weight": "output projection",
    "attention.query_convolution.weight": "query short conv (4 taps)", "attention.key_convolution.weight": "key short conv (4 taps)",
    "attention.value_convolution.weight": "value short conv (4 taps)",
    "attention.forget_gate_projection.up.weight": "forget gate, low rank: 192 -> 64",
    "attention.forget_gate_projection.down.weight": "forget gate, low rank: 64 -> 192",
    "attention.output_gate_projection.up.weight": "output gate, low rank: 192 -> 64",
    "attention.output_gate_projection.down.weight": "output gate, low rank: 64 -> 192",
    "attention.beta_projection.weight": "beta (write strength) projection", "attention.dt_bias": "decay bias",
    "attention.log_baseline_decay_rate": "baseline decay per head", "attention.output_fused_norm_gate.weight": "output norm gain",
    "mlp.up.weight": "up: 192 -> 768", "mlp.down.weight": "down: 768 -> 192",
}


def render(a):
    g, kda_b, swa_b = _groups(a)
    c = a["config"]
    n = lambda ts: sum(t["numel"] for t in ts)
    total = n(a["tensors"])
    int4 = n([t for t in a["tensors"] if t["int4"]])
    fp32 = total - int4
    p_kda, p_swa, p_mlp = n(g["kda"]), n(g["swa"]), n(g["mlp"])
    p_emb = n(g["emb"]) + n(g["unemb"])
    p_misc = n(g["coef"]) + n(g["skip"])
    blk = {i: (p_kda if i in kda_b else p_swa) + p_mlp for i in range(c["n_layers"])}

    W, X2 = 1120, 620  # canvas width, right column x
    out = []
    E = lambda s: html.escape(str(s))

    def box(x, y, w, h, title, sub="", fill="var(--surface-1)", stroke="var(--border)", bold=True):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"/>')
        out.append(f'<text x="{x + w / 2}" y="{y + (17 if sub else h / 2 + 4)}" text-anchor="middle" font-size="12.5" '
                   f'font-weight="{600 if bold else 400}" fill="var(--text-1)">{E(title)}</text>')
        if sub:
            out.append(f'<text x="{x + w / 2}" y="{y + 33}" text-anchor="middle" font-size="11" fill="var(--text-2)">{E(sub)}</text>')

    def arrow(x1, y1, x2, y2):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="var(--text-3)" stroke-width="1.3" marker-end="url(#ah)"/>')

    # ---- left column: data flow
    L, LW = 130, 440
    y = 10
    box(L, y, 210, 42, "previous byte", "input token, 1 of 205")
    box(L + 230, y, 210, 42, "PPMd prior", "205 probabilities for the next byte")
    y += 42; arrow(L + 105, y, L + 105, y + 16); arrow(L + 335, y, L + 335, y + 16); y += 16
    e0 = g["emb"][0] if g["emb"][0]["name"] == "embedding.weight" else g["emb"][1]
    e1 = [t for t in g["emb"] if t is not e0][0]
    box(L, y, 210, 42, "token embedding, RMSNorm", f"{_shape(e0)}, int4, {e0['numel']:,}", fill="var(--callout)")
    box(L + 230, y, 210, 42, "prior embedding, RMSNorm", f"205 -> 192, int4, {e1['numel']:,}", fill="var(--callout)")
    y += 42; arrow(L + 105, y, L + 205, y + 18); arrow(L + 335, y, L + 235, y + 18); y += 18
    box(L + 120, y, 200, 30, "x0 = sum (d_model 192)", bold=True)
    y += 30; arrow(L + 220, y, L + 220, y + 14); y += 14
    top = y
    RH, GAP = 38, 12
    ys = {}
    for i in range(c["n_layers"]):
        kda = i in kda_b
        fill = "var(--surface-2)" if kda else "#fdf1dc"
        lab = (f"block {i}: KDA linear attention + MLP" if kda else f"block {i}: softmax attention, window {c['window_size']} + MLP")
        box(L + 40, y, LW - 40, RH, lab, f"{blk[i]:,} params", fill=fill, bold=False)
        ys[i] = y
        if i < c["n_layers"] - 1:
            arrow(L + 40 + (LW - 40) / 2, y + RH + 1, L + 40 + (LW - 40) / 2, y + RH + GAP - 1)
        y += RH + GAP
    # U-Net skips: output of block j (j < 6) is added before block 11 - j, with one fp32 weight each
    half = c["n_layers"] // 2
    for j in range(half):
        src, dst = ys[j] + RH - 4, ys[c["n_layers"] - 1 - j] + 6
        xo = L + 32 - 5.0 * j
        out.append(f'<path d="M {L + 40} {src} C {xo - 30} {src}, {xo - 30} {dst}, {L + 40} {dst}" fill="none" '
                   f'stroke="var(--bar)" stroke-width="1.1" stroke-dasharray="3 2" marker-end="url(#ah2)"/>')
    out.append(f'<text x="{L - 128}" y="{ys[half] + 2}" font-size="11" fill="var(--bar)">U-Net skips:</text>')
    out.append(f'<text x="{L - 128}" y="{ys[half] + 16}" font-size="11" fill="var(--bar)">block j out</text>')
    out.append(f'<text x="{L - 128}" y="{ys[half] + 30}" font-size="11" fill="var(--bar)">-> before</text>')
    out.append(f'<text x="{L - 128}" y="{ys[half] + 44}" font-size="11" fill="var(--bar)">block {c["n_layers"] - 1}-j,</text>')
    out.append(f'<text x="{L - 128}" y="{ys[half] + 58}" font-size="11" fill="var(--bar)">x weight (6)</text>')
    y -= GAP
    arrow(L + 220, y, L + 220, y + 14); y += 14
    u = g["unemb"][0]
    box(L + 40, y, LW - 40, 42, "RMSNorm, unembedding, softcap 15 tanh(z / 15)", f"{_shape(u)}, int4, {u['numel']:,}", fill="var(--callout)")
    y += 42; arrow(L + 220, y, L + 220, y + 14); y += 14
    box(L + 40, y, LW - 40, 42, "softmax: 205 probabilities for the next byte", "to cmix's byte mixer (with about 460 other models)")
    y_left_end = y + 42

    # ---- right column: one panel per block part
    def panel(y, title, sub, ts, times, extra=""):
        rows = [(LABEL.get(t["local"], t["local"]), _shape(t), t["numel"], _fmt(t)) for t in ts]
        h = 44 + 16 * len(rows) + 24 + (16 if extra else 0)
        out.append(f'<rect x="{X2}" y="{y}" width="{W - X2 - 10}" height="{h}" rx="6" fill="var(--surface-0)" stroke="var(--border)"/>')
        out.append(f'<text x="{X2 + 10}" y="{y + 18}" font-size="12.5" font-weight="600" fill="var(--text-1)">{E(title)}</text>')
        out.append(f'<text x="{X2 + 10}" y="{y + 34}" font-size="11" fill="var(--text-2)">{E(sub)}</text>')
        yy = y + 52
        for lab, shp, num, f in rows:
            col = "var(--accent)" if f == "int4" else "var(--bad)"
            out.append(f'<text x="{X2 + 10}" y="{yy}" font-size="11" fill="var(--text-1)">{E(lab)}</text>')
            out.append(f'<text x="{X2 + 290}" y="{yy}" font-size="11" text-anchor="end" fill="var(--text-2)">{E(shp)}</text>')
            out.append(f'<text x="{X2 + 375}" y="{yy}" font-size="11" text-anchor="end" fill="var(--text-1)">{num:,}</text>')
            out.append(f'<text x="{X2 + 385}" y="{yy}" font-size="11" fill="{col}">{f}</text>')
            yy += 16
        tot = sum(r[2] for r in rows)
        out.append(f'<line x1="{X2 + 10}" y1="{yy - 10}" x2="{W - 20}" y2="{yy - 10}" stroke="var(--border)"/>')
        out.append(f'<text x="{X2 + 10}" y="{yy + 4}" font-size="11.5" font-weight="600" fill="var(--text-1)">per block {tot:,}; x {times} blocks = {tot * times:,} ({100 * tot * times / total:.1f}%)</text>')
        if extra:
            out.append(f'<text x="{X2 + 10}" y="{yy + 20}" font-size="11" fill="var(--text-2)">{E(extra)}</text>')
        return y + h + 12

    y2 = 10
    y2 = panel(y2, f"KDA linear attention (blocks {', '.join(map(str, kda_b))})",
               f"{c['kimi_linear_n_heads']} heads x {c['kimi_linear_d_head']}, gated delta rule, per-channel decay, no position encoding",
               g["kda"], len(kda_b))
    y2 = panel(y2, f"Softmax attention (blocks {', '.join(map(str, swa_b))})",
               f"{c['n_query_heads']} heads x {c['d_head']}, window {c['window_size']}, RoPE, RMSNorm on q, k; 8-bit q, k, v",
               g["swa"], len(swa_b))
    y2 = panel(y2, "MLP (every block)", f"relu squared, width {c['d_mlp']}; input RMSNorm (no gain), residual add", g["mlp"], c["n_layers"])
    # storage panel
    rows = [("int4 weights (15 levels, bf16 scale per row)", f"{int4:,}", f"{int4 * INT4_BITS / 8 / 1e6:.2f} MB coded"),
            ("fp32 tensors (convs, beta, decay, norms, scalars)", f"{fp32:,}", "full precision"),
            ("bf16 quantization scales", f"{a['scale_params']:,}", "not params"),
            ("per block: x <- a x + b x0 (2 fp32 scalars)", f"{n(g['coef']):,}", "24 scalars"),
            ("U-Net skip weights", f"{n(g['skip']):,}", "fp32")]
    h = 44 + 16 * len(rows) + 40
    out.append(f'<rect x="{X2}" y="{y2}" width="{W - X2 - 10}" height="{h}" rx="6" fill="var(--warn)" stroke="var(--warn-border)"/>')
    out.append(f'<text x="{X2 + 10}" y="{y2 + 18}" font-size="12.5" font-weight="600" fill="var(--text-1)">Total: {total:,} parameters</text>')
    out.append(f'<text x="{X2 + 10}" y="{y2 + 34}" font-size="11" fill="var(--text-2)">file (lossless FX2TFWC2) {a["tfwc2_bytes"]:,} B; 2 copies in S = {2 * a["tfwc2_bytes"] / 1e6:.2f} MB ({200 * a["tfwc2_bytes"] / S_RECORD:.1f}%)</text>')
    yy = y2 + 54
    for lab, num, note in rows:
        out.append(f'<text x="{X2 + 10}" y="{yy}" font-size="11" fill="var(--text-1)">{E(lab)}</text>')
        out.append(f'<text x="{X2 + 375}" y="{yy}" font-size="11" text-anchor="end" fill="var(--text-1)">{num}</text>')
        out.append(f'<text x="{X2 + 385}" y="{yy}" font-size="11" fill="var(--text-2)">{E(note)}</text>')
        yy += 16
    y2 += h
    H = max(y_left_end, y2) + 10
    svg = (f'<svg id=fig-1-svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px;font-family:inherit" role="img" '
           f'aria-label="fx2-cmix-T transformer architecture with parameter counts">'
           '<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--text-3)"/></marker>'
           '<marker id="ah2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--bar)"/></marker></defs>'
           + "".join(out) + "</svg>")

    # ---- size table
    parts = [("Token embedding, prior embedding, unembedding", p_emb, 3, "int4"),
             (f"KDA linear attention, {len(kda_b)} blocks", p_kda * len(kda_b), len(kda_b), "int4 + fp32"),
             (f"Softmax attention, {len(swa_b)} blocks", p_swa * len(swa_b), len(swa_b), "int4"),
             (f"MLP, {c['n_layers']} blocks", p_mlp * c["n_layers"], c["n_layers"], "int4"),
             ("Scalars (residual / token-embedding coefficients, U-Net skips)", p_misc, 1, "fp32")]
    i4 = {"Token": p_emb, "KDA": n([t for t in g["kda"] if t["int4"]]) * len(kda_b), "Softmax": p_swa * len(swa_b),
          "MLP": p_mlp * c["n_layers"], "Scalars": 0}
    rows = ""
    for lab, p, _, f in parts:
        k = lab.split()[0].rstrip(",")
        q = i4.get(k, 0)
        b = q * INT4_BITS / 8 + (p - q) * 4
        rows += (f"<tr><td>{lab}</td><td class=r>{p:,}</td><td class=r>{100 * p / total:.1f}</td><td>{f}</td>"
                 f"<td class=r>{b / 1e3:,.0f}</td><td class=r>{2 * b / S_RECORD * 100:.2f}</td></tr>")
    est = int4 * INT4_BITS / 8 + fp32 * 4
    rows += (f"<tr><td>bf16 scales, tensor names, metadata, coding overhead</td><td class=r>({a['scale_params']:,} scales)</td><td></td><td>bf16</td>"
             f"<td class=r>{(a['tfwc2_bytes'] - est) / 1e3:,.0f}</td><td class=r>{2 * (a['tfwc2_bytes'] - est) / S_RECORD * 100:.2f}</td></tr>")
    rows += (f"<tr class=ref><td><b>Total</b> (actual FX2TFWC2 file)</td><td class=r><b>{total:,}</b></td><td class=r>100</td><td></td>"
             f"<td class=r><b>{a['tfwc2_bytes'] / 1e3:,.0f}</b></td><td class=r><b>{2 * a['tfwc2_bytes'] / S_RECORD * 100:.2f}</b></td></tr>")
    return svg, rows, dict(total=total, int4=int4, fp32=fp32, file=a["tfwc2_bytes"])
