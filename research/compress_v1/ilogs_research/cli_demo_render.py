"""Renders ilogs_research.cli_demo's recorded session as a terminal video: each command is typed, its recorded output appears
after its measured wall time, and a short green note on the row it describes (the command, or a line of its output) says
what is happening at that moment (notes()). Zip and unzip waits play FAST times faster with a badge saying so. Display trimming (stated on the demos
page): `ls -lh` lines show only the size and the name (shown()). An HTML stage (1280 x 720, captured at 1.5x =
1080p) frame by frame with Playwright, encoded with imageio-ffmpeg's ffmpeg to H.264.
Fonts: JetBrains Mono and Lato (Google Fonts, OFL) from /data20/chandan.singh/cache/fonts."""
import json
import re
import shutil
import subprocess
from pathlib import Path

from ilogs_research.cli_demo import DATA

FONTS = Path("/data20/chandan.singh/cache/fonts")
OUT = Path("media/alice_cli.mp4")
WORK = Path("/data20/chandan.singh/demos")
FPS = 30
CPS = 32          # typing speed, characters per second
READ = {"head": 2.4}  # pause after a command's output, by program (seconds); others PAUSE
PAUSE = 2.0       # long enough to read the note
FAST = 2          # zip and unzip waits play this many times faster, with a badge saying so
FILMED = 6  # steps shown: the recording's final `ls -lh` is left out (user); its exact round-trip check still holds
COLS, BIN_ROWS, BIN_COLS = 92, 3, 60  # U+FFFD comes from a fallback font, wider than the mono cell: binary rows are narrower


def shown(cmd, out):
    """The output as filmed: `ls -lh` reduced to size and name; the archive's head cut to BIN_ROWS rows of COLS (control
    characters dropped, rows of BIN_COLS, undecodable bytes kept as U+FFFD, as a terminal shows them)."""
    if cmd.startswith("ls -l"):
        rows = [l.split() for l in out.splitlines() if l and not l.startswith("total")]
        return "\n".join(f"{f[4]:>5}  {f[-1]}" for f in rows)
    if cmd.endswith(".ilog") and cmd.startswith("head"):
        flat = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", out).replace("\n", " ")
        rows = [flat[i:i + BIN_COLS] for i in range(0, len(flat), BIN_COLS)]
        return "\n".join(rows[:BIN_ROWS]) + ("\n…" if len(rows) > BIN_ROWS else "")
    return out


def notes(d):
    """Per step: (note while the command runs, note once its output is shown, the row the second sits on: "cmd", or the
    output's "first" or "last" line). Every note stays on its row once shown. Numbers from the recording."""
    b = [x["bytes"] for x in d["steps"]]
    raw, arc = b[0]["alice.txt"], b[2]["alice.txt.ilog"]
    kb = lambda n: f"{-(-n // 1024)}K"  # noqa: E731 rounded up, as ls -lh does
    return [(None, f"Alice in Wonderland: {kb(raw)} of text", "last"),
            (None, "The book's first lines", "first"),
            ("Compressing on the GPU\u2026", "Done: alice.txt.ilog replaces alice.txt", "cmd"),
            (None, f"{raw / arc:.1f}\u00d7 smaller", "last"),
            ("Decompressing\u2026", "Done: alice.txt is back", "cmd"),
            (None, "The same text, byte-for-byte identical!", "first")]


HTML = r"""<!doctype html><html><head><meta charset=utf-8><style>
@font-face{font-family:JBM;src:url("FONTS/JetBrainsMono[wght].ttf");font-weight:100 800}
@font-face{font-family:Lato;src:url("FONTS/Lato-Regular.ttf");font-weight:400}
@font-face{font-family:Lato;src:url("FONTS/Lato-Bold.ttf");font-weight:700}
@font-face{font-family:Lato;src:url("FONTS/Lato-Black.ttf");font-weight:900}
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1280px;height:720px;overflow:hidden;background:#fbfaf7}
.win{position:absolute;left:70px;top:44px;width:1140px;height:632px;background:#16191d;border-radius:12px;overflow:hidden;
     box-shadow:0 0 0 1px #d9d4ca}
.bar{height:36px;background:#23272d;display:flex;align-items:center;padding:0 14px;gap:8px}
.bar i{width:12px;height:12px;border-radius:50%;background:#4a5058}
.bar span{flex:1;text-align:center;font:400 14px Lato;color:#9198a1;margin-right:52px}
.fast{position:absolute;right:14px;top:8px;font:700 13px Lato;color:#16191d;background:#9dc8f7;border-radius:4px;padding:1px 7px;opacity:0}
.term{padding:16px 22px;font:400 18px/26px JBM;color:#e6edf3;white-space:pre}
.term .p{color:#6aabf1;font-weight:700}
.term .c{color:#ffffff;font-weight:600}
.term .o{color:#c9d1d9}
.term .bin{color:#8b949e}
.cur{display:inline-block;width:10px;height:21px;background:#e6edf3;vertical-align:-4px}
.note{display:inline-block;margin-left:30px;font:600 17px/22px JBM;color:#3fb950;background:#1f2d24;border:1px solid #2f4a36;
      border-radius:5px;padding:0 10px;vertical-align:1px}
</style></head><body>
<div class=win><div class=bar><i></i><i></i><i></i><span>alice &mdash; bash</span><b class=fast id=fast>FASTVx speed</b></div><div class=term id=term></div></div>
<script>
const S = STEPS, NOTES = NOTESV, COLS = COLSV, ROWS = 22, CPS = CPSV, READ = READV, PAUSE = PAUSEV, FAST = FASTV;
const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
// schedule: type, wait the measured time, show output, pause
let t = 0.5; const sched = S.map(s => {
  const typeEnd = t + s.cmd.length / CPS, outAt = typeEnd + 0.15 + (s.s > 1 ? s.s / FAST : s.s), next = outAt + (READ[s.cmd.split(" ")[0]] || PAUSE);
  const r = {start: t, typeEnd, outAt, fast: s.s > 1, bin: s.cmd.endsWith(".ilog") && s.cmd.startsWith("head"),
             lines: s.shown.replace(/\r/g, "").replace(/\n$/, "").split("\n").filter((l, i, a) => a.length > 1 || l !== "")};
  t = next; return r; });
window.TOTAL = t + 0.6;
const wrap = l => { const out = []; if (!l.length) return [""]; for (let i = 0; i < l.length; i += COLS) out.push(l.slice(i, i + COLS)); return out; };
window.render = now => {
  const rows = [], at = []; let cursorRow = -1;  // at[k]: rows of step k's command, first & last output line
  sched.forEach((r, k) => {
    if (now < r.start && k > 0) return;  // the first prompt is on screen from the first frame
    const n = Math.max(0, Math.min(S[k].cmd.length, Math.floor((now - r.start) * CPS)));
    rows.push(`<span class=p>$</span> <span class=c>${esc(S[k].cmd.slice(0, n))}</span>`);
    at[k] = {cmd: rows.length - 1, first: rows.length - 1, last: rows.length - 1};
    if (now < r.outAt) { cursorRow = rows.length - 1; return; }
    r.lines.forEach(l => wrap(l).forEach(w => rows.push(`<span class=${r.bin ? "bin" : "o"}>${esc(w)}</span>`)));
    if (rows.length - 1 > at[k].cmd) Object.assign(at[k], {first: at[k].cmd + 1, last: rows.length - 1});
  });
  const last = sched[sched.length - 1];
  if (now >= last.outAt) { rows.push(`<span class=p>$</span> `); cursorRow = rows.length - 1; }
  const blink = (now % 1) < 0.55 || (cursorRow >= 0 && now < (sched.find(r => now < r.outAt) || {}).typeEnd);
  if (cursorRow >= 0 && blink) rows[cursorRow] += `<span class=cur></span>`;
  else if (cursorRow >= 0) rows[cursorRow] += `<span class=cur style="visibility:hidden"></span>`;  // the note does not jump
  // each step's note sits on the row it is about and stays there (user): the "during" note on the command while it runs
  // then the "after" note once the output is shown
  sched.forEach((r, k) => {
    if (!at[k]) return;
    let note = null, row = null;
    if (now >= r.outAt && NOTES[k][1]) { note = NOTES[k][1]; row = at[k][NOTES[k][2]]; }
    else if (now >= r.typeEnd && NOTES[k][0]) { note = NOTES[k][0]; row = at[k].cmd; }
    if (note) rows[row] += `<span class=note>${esc(note)}</span>`;
  });
  document.getElementById("term").innerHTML = rows.slice(-ROWS).join("\n");
  document.getElementById("fast").style.opacity = sched.some(r => r.fast && now >= r.typeEnd && now < r.outAt) ? 1 : 0;
};
</script></body></html>"""


def render(fps=FPS):
    from playwright.sync_api import sync_playwright
    d = json.loads(DATA.read_text())
    assert d["exact"]
    steps = [dict(s, shown=shown(s["cmd"], s["out"])) for s in d["steps"][:FILMED]]
    page = (HTML.replace("FONTS", FONTS.as_uri()).replace("STEPS", json.dumps(steps)).replace("NOTESV", json.dumps(notes(d)))
            .replace("COLSV", str(COLS)).replace("CPSV", str(CPS)).replace("READV", json.dumps(READ)).replace("PAUSEV", str(PAUSE))
            .replace("FASTV", str(FAST)))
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
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{0.5 * total:.2f}", "-i", str(OUT), "-frames:v", "1",
                    str(OUT.with_name("alice_cli_poster.png"))], check=True)  # the page's still: mid-session
    raw, arc = d["steps"][0]["bytes"]["alice.txt"], d["steps"][2]["bytes"]["alice.txt.ilog"]
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {total:.1f} s, {n} frames); {raw:,} -> {arc:,} bytes")
