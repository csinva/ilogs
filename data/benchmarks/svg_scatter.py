"""Inline SVG scatter panel for the report generators: log-scale x, linear y, one coloured dot per point with a hover title,
labels placed next to their dots without overlapping each other or other dots (leader lines when a label has to move away).
Used by data/benchmarks/long_bench_table.py (report 01 Fig. 2); same look as Fig. 1 (data/benchmarks/fig_tradeoff.py).
"""
import html
import math

E = html.escape


def scatter(pts, title, xlabel, ylabel, xtick, ystep, W=470, H=380):
    """pts: [dict(label, x, y, color, tip)]; xtick(e) -> label of the 10^e gridline; ystep: spacing of the y gridlines."""
    L, R, Tp, B = 46, 18, 26, 40
    lo = math.floor(math.log10(min(p["x"] for p in pts)))
    hi = math.ceil(math.log10(max(p["x"] for p in pts)))
    ylo = math.floor(min(p["y"] for p in pts) / ystep) * ystep
    yhi = math.ceil(max(p["y"] for p in pts) / ystep) * ystep
    X = lambda s: L + (math.log10(s) - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    Y = lambda v: Tp + (1 - (v - ylo) / (yhi - ylo)) * (H - Tp - B)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(title)}" style="max-width:{W}px;font:11px system-ui,sans-serif">',
         f'<text x="{L}" y="14" font-weight="600" fill="var(--text-1)" font-size="12">{E(title)}</text>']
    for e in range(lo, hi + 1):
        x = X(10 ** e)
        o.append(f'<line x1="{x:.1f}" y1="{Tp}" x2="{x:.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{x:.1f}" y="{H - B + 14}" text-anchor="middle" fill="var(--text-3)">{xtick(e)}</text>')
    v = ylo
    while v <= yhi + 1e-9:
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v:g}x</text>')
        v += ystep
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle" fill="var(--text-2)">{E(xlabel)}</text>'
             f'<text x="12" y="{(Tp + H - B) / 2}" text-anchor="middle" fill="var(--text-2)" transform="rotate(-90 12 {(Tp + H - B) / 2})">'
             f'{E(ylabel)}</text>')
    xy = [(X(p["x"]), Y(p["y"])) for p in pts]
    dots = [(x - 7, y - 7, x + 7, y + 7) for x, y in xy]
    labels, leaders, place = [], [], {}
    inside = lambda q, b: b[0] < q[0] < b[2] and b[1] < q[1] < b[3]  # noqa: E731
    overlap = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]  # noqa: E731

    def leader(x, y, box):
        ax, ay = min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3])
        return (ax, ay) if math.hypot(ax - x, ay - y) > 14 else None

    def free(i, box):
        x, y = xy[i]
        if any(overlap(box, b) for b in labels) or any(overlap(box, d) for d in dots):
            return False
        if any(inside(q, box) for seg in leaders for q in seg):
            return False
        end = leader(x, y, box)
        if end:
            seg = [(x + (end[0] - x) * t / 12, y + (end[1] - y) * t / 12) for t in range(2, 12)]
            if any(inside(q, b) for q in seg for b in labels + [d for k, d in enumerate(dots) if k != i]):
                return False
        return True

    for i in sorted(range(len(pts)), key=lambda i: -pts[i]["y"]):
        x, y = xy[i]
        w = 6.6 * len(pts[i]["label"]) + 6
        cands = [(x + 9, y + 4), (x - 9 - w, y + 4), (x + 9, y - 9), (x - 9 - w, y - 9), (x + 9, y + 16), (x - 9 - w, y + 16),
                 (x - w / 2, y - 11), (x - w / 2, y + 19)]
        far = [(x + dx, y + dy) for dy in range(-130, 131, 6) for dx in (9, -9 - w, -w / 2, 40, -40 - w, 80, -80 - w)]
        cands += sorted(far, key=lambda c: math.hypot(c[0] + w / 2 - x, c[1] - 4 - y))  # nearest first
        ok = [(lx, ly) for lx, ly in cands if lx >= L + 2 and lx + w <= W - 2 and ly - 10 >= Tp and ly <= H - B - 2]
        lx, ly = next(((lx, ly) for lx, ly in ok if free(i, (lx - 1, ly - 11, lx + w + 1, ly + 3))), ok[0] if ok else cands[0])
        box = (lx - 1, ly - 11, lx + w + 1, ly + 3)
        labels.append(box)
        end = leader(x, y, box)
        if end:
            leaders.append([(x + (end[0] - x) * t / 12, y + (end[1] - y) * t / 12) for t in range(13)])
        place[i] = (lx, ly, w)
    for i, p in enumerate(pts):
        x, y = xy[i]
        lx, ly, w = place[i]
        ax, ay = min(max(x, lx), lx + w), min(max(y, ly - 10), ly + 2)
        crowded = any(math.hypot(x - u, y - v) < 14 for k, (u, v) in enumerate(xy) if k != i)  # say which dot a label belongs to
        if math.hypot(ax - x, ay - y) > 14 or (crowded and math.hypot(ax - x, ay - y) > 6):
            o.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="var(--text-3)" stroke-width="1"/>')
        o.append(f'<g><title>{E(p["tip"])}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent"/>'
                 f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{p["color"]}" stroke="var(--surface-1, #fff)" stroke-width="2"/></g>'
                 f'<text x="{lx:.1f}" y="{ly:.1f}" fill="var(--text-2)">{E(p["label"])}</text>')
    o.append("</svg>")
    return "".join(o)
