"""Renders ilogs_research.cli_demo's recorded session as a terminal video: each command is typed, and its recorded output
appears after its measured wall time (zip and unzip waits are real time, not sped up). An HTML stage (1280 x 720, captured
at 1.5x = 1080p) frame by frame with Playwright, encoded with imageio-ffmpeg's ffmpeg to H.264.
Fonts: JetBrains Mono and Lato (Google Fonts, OFL) from /data20/chandan.singh/cache/fonts."""
import json
import shutil
import subprocess
from pathlib import Path

from ilogs_research.cli_demo import DATA

FONTS = Path("/data20/chandan.singh/cache/fonts")
OUT = Path("media/alice_cli.mp4")
WORK = Path("/data20/chandan.singh/demos")
FPS = 30
CPS = 28          # typing speed, characters per second
READ = {"head": 2.2}  # pause after a command's output, by program (seconds); others PAUSE
PAUSE = 1.1

HTML = r"""<!doctype html><html><head><meta charset=utf-8><style>
@font-face{font-family:JBM;src:url("FONTS/JetBrainsMono[wght].ttf");font-weight:100 800}
@font-face{font-family:Lato;src:url("FONTS/Lato-Regular.ttf");font-weight:400}
@font-face{font-family:Lato;src:url("FONTS/Lato-Bold.ttf");font-weight:700}
@font-face{font-family:Lato;src:url("FONTS/Lato-Black.ttf");font-weight:900}
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1280px;height:720px;overflow:hidden;background:#fbfaf7}
.win{position:absolute;left:70px;top:44px;width:1140px;height:632px;background:#16191d;border-radius:12px;overflow:hidden;
     box-shadow:0 0 0 1px #d9d4ca}
.bar{height:38px;background:#23272d;display:flex;align-items:center;padding:0 16px;gap:8px}
.bar i{width:12px;height:12px;border-radius:50%;background:#4a5058}
.bar span{flex:1;text-align:center;font:400 14px Lato;color:#9198a1;margin-right:52px}
.term{padding:16px 22px;font:400 19px/27px JBM;color:#e6edf3;white-space:pre}
.term .p{color:#6aabf1;font-weight:700}
.term .c{color:#ffffff;font-weight:600}
.term .o{color:#c9d1d9}
.cur{display:inline-block;width:11px;height:22px;background:#e6edf3;vertical-align:-4px}
.end{position:absolute;inset:0;background:#fbfaf7;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:20px;opacity:0;text-align:center}
.end .big{font:900 64px Lato;color:#1f2328;letter-spacing:-.01em}
.end .big b{color:#1c7ed6}
.end p{font:400 24px Lato;color:#3d444d}
.end .url{font:700 24px JBM;color:#1c7ed6}
</style></head><body>
<div class=win><div class=bar><i></i><i></i><i></i><span>alice &mdash; bash</span></div><div class=term id=term></div></div>
<div class=end id=end><div class=big>BEFORE bytes &rarr; <b>AFTER bytes</b></div><p>Alice's Adventures in Wonderland, RATIO&times; smaller, restored byte for byte, on one GPU</p>
<div class=url>pip install --pre ilogs</div></div>
<script>
const S = STEPS, COLS = 92, ROWS = 21, CPS = CPSV, READ = READV, PAUSE = PAUSEV;
const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
// schedule: type, wait the measured time, show output, pause
let t = 0.8; const sched = S.map(s => {
  const typeEnd = t + s.cmd.length / CPS, outAt = typeEnd + 0.25 + s.s, next = outAt + (READ[s.cmd.split(" ")[0]] || PAUSE);
  const r = {start: t, typeEnd, outAt, lines: s.out.replace(/\r/g, "").replace(/\n$/, "").split("\n").filter((l, i, a) => a.length > 1 || l !== "")};
  t = next; return r; });
const END0 = t + 0.4; window.TOTAL = END0 + 3.6;
const wrap = l => { const out = []; if (!l.length) return [""]; for (let i = 0; i < l.length; i += COLS) out.push(l.slice(i, i + COLS)); return out; };
window.render = now => {
  const rows = []; let cursorRow = -1;
  sched.forEach((r, k) => {
    if (now < r.start) return;
    const n = Math.min(S[k].cmd.length, Math.floor((now - r.start) * CPS));
    rows.push(`<span class=p>$</span> <span class=c>${esc(S[k].cmd.slice(0, n))}</span>`);
    if (now < r.outAt) { cursorRow = rows.length - 1; return; }
    r.lines.forEach(l => wrap(l).forEach(w => rows.push(`<span class=o>${esc(w)}</span>`)));
  });
  const last = sched[sched.length - 1];
  if (now >= last.outAt) { rows.push(`<span class=p>$</span> `); cursorRow = rows.length - 1; }
  const blink = (now % 1) < 0.55 || (cursorRow >= 0 && now < (sched.find(r => now < r.outAt) || {}).typeEnd);
  if (cursorRow >= 0 && blink) rows[cursorRow] += `<span class=cur></span>`;
  document.getElementById("term").innerHTML = rows.slice(-ROWS).join("\n");
  document.getElementById("end").style.opacity = Math.max(0, Math.min(1, (now - END0) / 0.5));
};
</script></body></html>"""


def render(fps=FPS):
    from playwright.sync_api import sync_playwright
    d = json.loads(DATA.read_text())
    assert d["exact"]
    size = lambda c: int(next(s["out"] for s in d["steps"] if s["cmd"] == c).split()[0])  # noqa: E731 wc -c output
    before, after = size("wc -c alice.txt"), size("wc -c alice.txt.ilog")
    page = (HTML.replace("FONTS", FONTS.as_uri()).replace("STEPS", json.dumps(d["steps"])).replace("CPSV", str(CPS))
            .replace("READV", json.dumps(READ)).replace("PAUSEV", str(PAUSE))
            .replace("BEFORE", f"{before:,}").replace("AFTER", f"{after:,}").replace("RATIO", f"{before / after:.1f}"))
    WORK.mkdir(parents=True, exist_ok=True)
    stage = WORK / "alice_cli_stage.html"
    stage.write_text(page)
    frames = WORK / "cli_frames"
    shutil.rmtree(frames, ignore_errors=True)
    frames.mkdir()
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
        pg.goto(stage.as_uri())
        pg.wait_for_timeout(800)
        total = pg.evaluate("window.TOTAL")
        n = int(total * fps)
        for i in range(n):
            pg.evaluate(f"window.render({i / fps})")
            pg.screenshot(path=str(frames / f"{i:05d}.png"))
        b.close()
    import imageio_ffmpeg
    OUT.parent.mkdir(exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", str(OUT)], check=True)
    shutil.rmtree(frames)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {total:.1f} s, {n} frames); {before:,} -> {after:,} bytes")
