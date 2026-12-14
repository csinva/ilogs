"""Renders ilogs_research.demo_video's clip: an HTML stage (1280 x 720, captured at 1.5x = 1080p) whose render(t) draws the
state at time t, captured frame by frame with Playwright and encoded with ffmpeg (imageio-ffmpeg's binary) to H.264 MP4.
Fonts: Lato and Lora (Google Fonts, OFL) from /data20/chandan.singh/cache/fonts."""
import json
import shutil
import subprocess
from pathlib import Path

from ilogs_research.demo_video import DATA, OUT, OUTDIR
from ilogs_research.demos import RES

FONTS = Path("/data20/chandan.singh/cache/fonts")
MEDIA = Path("media")
LOGO = Path("../../.github/logo.svg")
FPS = 30
BINS = [[1, "#cce3fd"], [2, "#9dc8f7"], [3.5, "#84b9f3"], [5, "#519ced"], [7, "#257de0"], [9.5, "#1b64be"], [12, "#0f4a96"]]

HTML = r"""<!doctype html><html><head><meta charset=utf-8><style>
@font-face{font-family:Lato;src:url("FONTS/Lato-Regular.ttf");font-weight:400}
@font-face{font-family:Lato;src:url("FONTS/Lato-Bold.ttf");font-weight:700}
@font-face{font-family:Lato;src:url("FONTS/Lato-Black.ttf");font-weight:900}
@font-face{font-family:Lora;src:url("FONTS/Lora[wght].ttf");font-weight:400 700}
@font-face{font-family:Lora;src:url("FONTS/Lora-Italic[wght].ttf");font-style:italic;font-weight:400 700}
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1280px;height:720px;overflow:hidden;background:#fbfaf7;color:#1f2328;font-family:Lato,sans-serif}
.scene{position:absolute;inset:0;opacity:0}
.kicker{font:700 14px Lato;letter-spacing:.18em;text-transform:uppercase;color:#8b949e}
/* A: title */
/* A: headline */
#A{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;gap:22px}
#A h1{font:500 46px/1.2 Lora;letter-spacing:-.01em}
#A .stats{display:flex;gap:70px;margin-top:6px}
#A .stat b{display:block;font:900 92px/1 Lato;color:#1c7ed6;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
#A .stat span{font:400 21px Lato;color:#57606a}
#A p{font:400 21px Lato;color:#3d444d}
/* R: time race */
#R .kicker{position:absolute;left:90px;top:84px}
#R h2{position:absolute;left:90px;top:108px;font:500 42px Lora}
#R .clock{position:absolute;right:90px;top:104px;font:900 50px Lato;color:#1f2328;font-variant-numeric:tabular-nums;text-align:right}
#R .clock small{display:block;font:400 15px Lato;color:#8b949e;letter-spacing:.14em;text-transform:uppercase}
#R .rows{position:absolute;left:90px;top:236px;width:1100px}
#R .r{display:grid;grid-template-columns:260px 1fr;align-items:center;height:92px}
#R .r .n{font:700 22px Lato;color:#3d444d;line-height:1.25}
#R .r .n small{display:block;font:400 16px Lato;color:#8b949e}
#R .r .tr{position:relative;height:40px}
#R .r .tr i{position:absolute;left:0;top:0;bottom:0;border-radius:0 8px 8px 0;background:#d9d4ca}
#R .r .tr span{position:absolute;top:7px;font:400 21px Lato;white-space:nowrap;font-variant-numeric:tabular-nums;color:#1f2328}
#R .r.il .n{color:#1c7ed6} #R .r.il .tr i{background:#1c7ed6} #R .r.il .tr span{font-weight:900;color:#1c7ed6}
#R .axis{position:absolute;left:350px;top:516px;width:840px;height:30px;border-top:1px solid #d9d4ca;font:400 15px Lato;color:#8b949e}
#R .axis span{position:absolute;top:8px;transform:translateX(-50%);white-space:nowrap}
#R .foot{position:absolute;left:90px;top:600px;width:1100px;font:400 16px/1.5 Lato;color:#6e7781}
/* B: reading */
#B .kicker{position:absolute;left:70px;top:52px}
#B .step{position:absolute;left:70px;top:76px;font:700 30px Lato;letter-spacing:-.01em;width:1140px}
#B .text{position:absolute;left:70px;top:150px;width:690px;font:400 25px/1.72 Lora;white-space:pre-wrap;color:#1f2328}
#B .text span{border-radius:3px;transition:none;padding:1px 0}
#B .text span.hide{color:transparent;background:transparent!important}
#B .text span.cur{outline:2.5px solid #1f2328;outline-offset:1px}
#B .card{position:absolute;left:810px;top:150px;width:400px;background:#fff;border:1px solid #e4e1da;border-radius:14px;padding:20px 22px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
#B .card h3{font:700 13px Lato;letter-spacing:.14em;text-transform:uppercase;color:#8b949e;margin-bottom:12px}
#B .row{display:grid;grid-template-columns:120px 1fr 56px;align-items:center;gap:10px;height:34px;font:400 18px Lato}
#B .row .w{font:600 19px Lora;white-space:pre;overflow:hidden;text-overflow:ellipsis}
#B .row .bar{height:10px;border-radius:5px;background:#e9e6df;position:relative;overflow:hidden}
#B .row .bar i{position:absolute;left:0;top:0;bottom:0;background:#b9b4aa;border-radius:5px}
#B .row.hit .bar i{background:#1c7ed6}
#B .row.hit .w{color:#1c7ed6}
#B .row .pc{text-align:right;color:#57606a;font-variant-numeric:tabular-nums}
#B .cost{margin-top:16px;padding-top:14px;border-top:1px solid #eee9e0;font:400 17px Lato;color:#57606a;display:flex;justify-content:space-between;align-items:baseline}
#B .cost b{font:900 34px Lato;color:#1f2328;font-variant-numeric:tabular-nums}
#B .meter{position:absolute;left:70px;right:70px;bottom:46px}
#B .mrow{display:grid;grid-template-columns:150px 1fr 190px;align-items:center;gap:16px;height:34px;font:400 17px Lato;color:#57606a}
#B .mrow .track{height:14px;position:relative}
#B .mrow .track i{position:absolute;left:0;top:0;bottom:0;border-radius:7px}
#B .mrow .v{text-align:right;font-variant-numeric:tabular-nums;color:#1f2328}
#B .mrow.raw .track i{background:#cfcac0} #B .mrow.il .track i{background:#1c7ed6}
#B .mrow.il{font-weight:700;color:#1c7ed6}
/* C: race */
#C .kicker{position:absolute;left:110px;top:120px}
#C h2{position:absolute;left:110px;top:146px;font:500 44px Lora}
#C h2 i{font-style:italic}
#C .bars{position:absolute;left:110px;top:250px;width:1060px}
#C .b{display:grid;grid-template-columns:150px 1fr;align-items:center;gap:18px;height:74px}
#C .b .n{font:700 20px Lato;color:#57606a}
#C .b .tr{position:relative;height:40px}
#C .b .tr i{position:absolute;left:0;top:0;bottom:0;border-radius:8px;background:#d9d4ca}
#C .b .tr span{position:absolute;top:8px;font:400 20px Lato;color:#1f2328;white-space:nowrap;font-variant-numeric:tabular-nums}
#C .b.il .n{color:#1c7ed6} #C .b.il .tr i{background:#1c7ed6} #C .b.il .tr span{font-weight:900;color:#1c7ed6}
#C .foot{position:absolute;left:110px;top:590px;font:400 18px Lato;color:#6e7781}
/* D: end card */
#D{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:26px;text-align:center}
#D .logo svg{width:300px;height:auto}
#D p{font:400 24px Lato;color:#3d444d}
#D p.big{font:500 34px Lora}
#D p.url{font:700 22px Lato;color:#1c7ed6;letter-spacing:.01em}
</style></head><body>
<div class=scene id=A><div class=kicker>ilogs &middot; lossless compression with a small language model</div><h1>1 GB of agent logs & Wikipedia, on one GPU</h1>
<div class=stats><div class=stat><b>@RATIO@×</b><span>smaller, byte-exact</span></div><div class=stat><b>@ILMIN@ min</b><span>to zip & unzip</span></div></div>
<p>@SPEED@× faster than paq8px -8, the strongest classical compressor, at a @PAQGAIN@× higher compression ratio</p></div>
<div class=scene id=R><div class=kicker>Speed</div><h2>Time to zip & unzip 1 GB</h2><div class=clock id=clock></div><div class=rows id=rrows></div>
<div class=axis id=axis></div><div class=foot>1/4 Wikipedia & 3/4 agent logs. Times estimated from measured runs on 8 CPU cores, plus one H100 GPU for the LLM methods.
ts_zip is Fabrice Bellard's LLM compressor (an RWKV model on a GPU); paq8px -8 runs on the CPU. Log time axis.</div></div>
<div class=scene id=B><div class=kicker>One example: the first page of <i>Alice's Adventures in Wonderland</i></div><div class=step id=step></div><div class=text id=text></div>
<div class=card><h3>The model's next-token guesses</h3><div id=rows></div><div class=cost><span>This token costs</span><span><b id=cost>0</b> bits</span></div></div>
<div class=meter><div class="mrow raw"><span>Plain text</span><div class=track><i id=mraw></i></div><span class=v id=vraw></span></div>
<div class="mrow il"><span>ilogs</span><div class=track><i id=mil></i></div><span class=v id=vil></span></div></div></div>
<div class=scene id=C><div class=kicker>The example, whole: one small book</div><h2><i>Alice's Adventures in Wonderland</i>, BOOKKB KB</h2><div class=bars id=bars></div>
<div class=foot>Every byte comes back exactly. One 174 KB book as an example; the headline result is on 1 GB.</div></div>
<div class=scene id=D><div class=logo>LOGO</div><p class=big>1 GB: @RATIO@× smaller in @ILMIN@ min on one GPU</p><p>Lossless text compression with a small language model.</p><p class=url>github.com/voyage-ai/ilogs</p></div>
<script>
const D = DATA, S = SIZES, BINS = BINSJS, H = @HEAD@;
const T = D.tokens, N = T.length;
const color = b => { let c = null; for (const [lo, col] of BINS) if (b >= lo) c = col; return c; };
const dark = c => ["#257de0", "#1b64be", "#0f4a96"].includes(c);
const text = document.getElementById("text");
// Gutenberg hard-wraps lines at about 70 characters: a single newline shows as a space, paragraph breaks stay
const spans = T.map((r, j) => { const s = document.createElement("span"); s.textContent = r.t.replace(/(^|[^\n])\n(?!\n)/g, "$1 "); text.appendChild(s); return s; });
// reading schedule: tokens 1..SLOW slowly (each guess readable), then faster and faster
const SLOW = 5, dwell = j => j <= SLOW ? 1.15 : Math.max(0.05, 0.5 * Math.pow(0.8, j - SLOW));
const start = []; let acc = 0; for (let j = 0; j < N; j++) { start.push(acc); acc += j === 0 ? 0.6 : dwell(j); }
const READ = acc + 1.4;
const A0 = 0, A1 = 4.6, R0 = A1, R1 = R0 + 8.0, B0 = R1, B1 = B0 + READ, C0 = B1, C1 = C0 + 5.6, D0 = C1, D1 = D0 + 3.6;
window.TOTAL = D1;
const fade = (t, a, b, f = 0.45) => Math.max(0, Math.min(1, (t - a) / f, (b - t) / f));
const ease = x => x < 0 ? 0 : x > 1 ? 1 : 1 - Math.pow(1 - x, 3);
const fmt = (x, d = 0) => x.toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d});
const rowsEl = document.getElementById("rows");
let lastJ = -1;
function showGuesses(j) {
  const r = T[j]; rowsEl.innerHTML = "";
  const g = r.guess.slice(0, 5); let hit = false;
  for (const [w, p] of g) {
    const isHit = w === r.t; hit = hit || isHit;
    rowsEl.insertAdjacentHTML("beforeend", `<div class="row${isHit ? " hit" : ""}"><span class=w>${esc(w)}</span><span class=bar><i style="width:${Math.max(1.5, 100 * p)}%"></i></span><span class=pc>${pct(p)}</span></div>`);
  }
  if (!hit) rowsEl.insertAdjacentHTML("beforeend", `<div class="row hit"><span class=w>${esc(r.t)}</span><span class=bar><i style="width:${Math.max(1.5, 100 * r.p)}%"></i></span><span class=pc>${pct(r.p)}</span></div>`);
  else rowsEl.insertAdjacentHTML("beforeend", `<div class=row></div>`);
}
const esc = s => s.trim() === "" && !s.includes("\n") ? "\u2423" : s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/\n/g, "↵").replace(/^ /, "").replace(/ /g, " ");
const pct = p => p >= 0.1 ? `${Math.round(100 * p)}%` : p >= 0.01 ? `${(100 * p).toFixed(1)}%` : "<1%";
// race bars: original, gzip, paq8px, ilogs
const bars = document.getElementById("bars");
const RB = [["Original", S.orig, ""], ["gzip -9", S.gzip, ""], ["paq8px -8", S.paq, ""], ["ilogs", S.ilogs, "il"]];
RB.forEach(([n, v, c]) => bars.insertAdjacentHTML("beforeend", `<div class="b ${c}"><span class=n>${n}</span><div class=tr><i></i><span></span></div></div>`));
// the caption follows the current token's measured cost while the reading is slow
const caption = j => j <= 1 ? "The model guesses each next word" : j > SLOW ? "ilogs codes the whole book this way" :
  T[j].bits < 2 ? "A word the model expects costs almost nothing" : T[j].bits > 6 ? "A surprise costs more bits" : "The better the guess, the fewer the bits";
// time race: a clock runs on a log scale from 1 minute; each bar grows until its method finishes
const RR = [["ts_zip", "LLM baseline", H.ts, ""], ["paq8px -8", "classical baseline", H.paq, ""], ["ilogs", "this work", H.il, "il"]];
const rrows = document.getElementById("rrows");
RR.forEach(([n, sub, , c]) => rrows.insertAdjacentHTML("beforeend", `<div class="r ${c}"><span class=n>${n}<small>${sub}</small></span><div class=tr><i></i><span></span></div></div>`));
const LMIN = 5, LMAX = 60 * 60, lx = m => Math.log(m / LMIN) / Math.log(LMAX / LMIN);  // minutes -> 0..1 of the track
[[10, "10 min"], [60, "1 h"], [600, "10 h"], [3600, "60 h"]].forEach(([m, l]) => document.getElementById("axis").insertAdjacentHTML("beforeend", `<span style="left:${100 * lx(m)}%">${l}</span>`));
const dur = m => m < 60 ? `${Math.round(m)} min` : m < 600 ? `${(m / 60).toFixed(1)} h` : `${Math.round(m / 60)} h`;
window.render = t => {
  document.getElementById("A").style.opacity = fade(t, A0 - 1, A1);
  const rr = document.getElementById("R"); rr.style.opacity = fade(t, R0, R1);
  if (t >= R0 - 0.5 && t <= R1 + 0.5) {
    const q = Math.max(0, Math.min(1, (t - R0 - 0.8) / 5.2)), clock = LMIN * Math.pow(LMAX / LMIN, q * lx(H.ts[1] * 1.02) );
    document.getElementById("clock").innerHTML = `<small>Elapsed</small>${q <= 0 ? "0 min" : dur(clock)}`;
    [...rrows.children].forEach((el, k) => {
      const [, , [ratio, m]] = RR[k], e = Math.min(clock, m), w = q <= 0 ? 0 : 100 * Math.max(0, lx(e)) * 840 / 840;
      el.querySelector("i").style.width = `${w}%`;
      const sp = el.querySelector(".tr span"), inside = w > 55;  // a long bar carries its label inside
      sp.style.left = inside ? "auto" : `calc(${w}% + 14px)`; sp.style.right = inside ? `calc(${100 - w}% + 14px)` : "auto";
      sp.style.color = inside ? "#3d444d" : "";
      sp.textContent = q <= 0 ? "" : clock >= m ? `\u2713 ${dur(m)}  \u00b7  ${ratio.toFixed(1)}\u00d7 smaller` : "running\u2026";
    });
  }
  const b = document.getElementById("B"); b.style.opacity = fade(t, B0, B1);
  if (t >= B0 - 0.5 && t <= B1 + 0.5) {
    const u = t - B0; let j = 0; while (j + 1 < N && start[j + 1] <= u) j++;
    spans.forEach((s, k) => {
      if (k > j) { s.className = "hide"; s.style.background = ""; s.style.color = ""; return; }
      const r = T[k], c = r.bits == null ? null : color(r.bits);
      s.className = k === j && u < READ - 1.4 ? "cur" : "";
      const a = Math.min(1, (u - start[k]) / 0.35);  // color fades in
      s.style.background = c ? c + Math.round(a * 255).toString(16).padStart(2, "0") : "transparent";
      s.style.color = c && dark(c) && a > 0.6 ? "#fff" : "#1f2328";
    });
    const jj = Math.max(1, j);
    if (jj !== lastJ) { showGuesses(jj); lastJ = jj; }
    document.getElementById("cost").textContent = T[jj].bits < 0.1 ? T[jj].bits.toFixed(2) : T[jj].bits.toFixed(1);
    let chars = 0, bits = 0; for (let k = 0; k <= j; k++) { chars += [...T[k].t].length; if (T[k].bits != null) bits += T[k].bits; }
    const rawMax = 8 * D.chars, raw = 8 * chars;
    document.getElementById("mraw").style.width = `${100 * raw / rawMax}%`;
    document.getElementById("mil").style.width = `${100 * bits / rawMax}%`;
    document.getElementById("vraw").textContent = `${fmt(raw)} bits`;
    document.getElementById("vil").textContent = `${fmt(bits)} bits` + (j > SLOW ? `  ·  ${(raw / bits).toFixed(1)}× smaller` : "");
    document.getElementById("step").textContent = caption(j);
  }
  const c = document.getElementById("C"); c.style.opacity = fade(t, C0, C1);
  [...bars.children].forEach((el, k) => {
    const [n, v] = RB[k], x = k === 0 ? 1 : ease((t - C0 - 0.6 - 0.55 * k) / 0.9), w = 1 - (1 - v / S.orig) * x;
    el.querySelector("i").style.width = `${100 * w}%`;
    const sp = el.querySelector(".tr span"); sp.style.left = `calc(${100 * w}% + 14px)`;
    const kb = S.orig * w / 1000;
    sp.textContent = k === 0 ? `${fmt(kb)} KB` : `${fmt(kb)} KB` + (x >= 1 ? `   ${(S.orig / v).toFixed(1)}× smaller` : "");
  });
  document.getElementById("D").style.opacity = fade(t, D0, D1 + 5);
};
</script></body></html>"""


def headline():
    """The blog post's 1 GB numbers (ilogs_research.report_00.values, Fig. 1): (ratio, zip + unzip minutes per GB) for the
    default ilogs model, paq8px -8 & ts_zip on the 1/4 Wikipedia, 3/4 agent log mix."""
    import sys
    sys.path.insert(0, "data/benchmarks")
    from ilogs_research import report_00
    n = report_00.values()[0]
    ts = n["base"]["ts_zip"]
    return dict(il=(n["ratio"], n["round_trip_min"]), paq=(n["paq_ratio"], 60 * n["paq_h"]), ts=(ts[0], 60 * (ts[1] + ts[2])))


def render(fps=FPS):
    from playwright.sync_api import sync_playwright
    d = json.loads(DATA.read_text())
    r = json.loads(RES.read_text())
    a, ab = r["results"]["alice"], next(t["bytes"] for t in r["texts"] if t["key"] == "alice")
    sizes = dict(orig=ab, gzip=a["gzip -9"]["bytes"], paq=a["paq8px -8"]["bytes"], ilogs=a["ilogs"]["bytes"])
    assert all(a[n]["exact"] for n in ("gzip -9", "paq8px -8", "ilogs"))
    logo = LOGO.read_text()
    head = headline()
    page = (HTML.replace("FONTS", FONTS.as_uri()).replace("DATA", json.dumps(d)).replace("SIZES", json.dumps(sizes))
            .replace("BINSJS", json.dumps(BINS)).replace("LOGO", logo)
            .replace("BOOKKB", f"{ab / 1000:,.0f}").replace("@HEAD@", json.dumps(head))
            .replace("@RATIO@", f"{head['il'][0]:.1f}").replace("@ILMIN@", f"{head['il'][1]:.0f}")
            .replace("@SPEED@", f"{head['paq'][1] / head['il'][1]:.0f}").replace("@PAQGAIN@", f"{head['il'][0] / head['paq'][0]:.1f}"))
    print("headline:", head)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    stage = OUTDIR / "alice_stage.html"
    stage.write_text(page)
    frames = OUTDIR / "frames"
    shutil.rmtree(frames, ignore_errors=True)
    frames.mkdir()
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
        pg.goto(stage.as_uri())
        pg.wait_for_timeout(800)  # fonts
        total = pg.evaluate("window.TOTAL")
        n = int(total * fps)
        for i in range(n):
            pg.evaluate(f"window.render({i / fps})")
            pg.screenshot(path=str(frames / f"{i:05d}.png"))
        for name, t in (("poster", 0.9 * 0 + total * 0.38), ("poster_race", total * 0.80)):
            pg.evaluate(f"window.render({t})")
            pg.screenshot(path=str(OUTDIR / f"alice_{name}.png"))
        b.close()
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames / "%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", str(OUT)], check=True)
    shutil.rmtree(frames)
    MEDIA.mkdir(exist_ok=True)  # small copies next to demos.html, which embeds them (Video 1)
    shutil.copy(OUT, MEDIA / OUT.name)
    shutil.copy(OUTDIR / "alice_poster.png", MEDIA / "alice_poster.png")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {total:.1f} s, {n} frames)")
