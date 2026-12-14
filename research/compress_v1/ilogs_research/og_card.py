"""The blog post's link-preview image (X, LinkedIn, Slack): its header box (title, byline, summary, bullets, Fig. 1) laid out
in two columns on a 1200 x 630 card, the size of X's large card (1.91:1). Renders the built index.html with Playwright and
restyles only the box, so the card always shows the current text and figure. report_00 links it with og: and twitter: tags.

    PLAYWRIGHT_BROWSERS_PATH=/data20/chandan.singh/cache/ms-playwright python -m ilogs_research.og_card   # writes CARD
Run from research/compress_v1 after building index.html.
"""
from pathlib import Path

POST = Path("index.html")
CARD = Path("media/og_card.png")
W, H = 1200, 630

CSS = f"""
body {{ margin: 0 !important; }}
header.abstract {{ position: fixed !important; left: 0; top: 0; z-index: 99; box-sizing: border-box; width: {W}px !important;
  height: {H}px !important; max-width: none !important; margin: 0 !important; border-radius: 0 !important;
  display: grid !important; grid-template-columns: 430px 1fr; grid-template-rows: repeat(4, auto); align-content: center; column-gap: 34px;
  padding: 30px 40px 72px !important; overflow: hidden; }}  /* bottom 72 px clear: X overlays the title there */
header.abstract > * {{ grid-column: 1; margin-left: 0 !important; margin-right: 0 !important; }}
header.abstract > h1 {{ font-size: 34px !important; line-height: 1.15 !important; margin: 0 0 14px !important; }}
header.abstract > p.byline {{ flex-wrap: wrap; row-gap: 10px; margin-bottom: 14px !important; }}
header.abstract > p.box {{ font-size: 17px !important; line-height: 1.5 !important; }}
header.abstract > ul {{ font-size: 17px !important; line-height: 1.45 !important; }}
header.abstract > figure {{ grid-column: 2; grid-row: 1 / span 4; align-self: center; margin: 0 !important; }}
header.abstract > figure figcaption, header.abstract > .cta-row {{ display: none !important; }}
"""


def render(out=CARD):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        pg.goto(POST.resolve().as_uri())
        pg.add_style_tag(content=CSS)
        pg.wait_for_timeout(800)  # fonts and the chart's layout
        out.parent.mkdir(exist_ok=True)
        pg.screenshot(path=str(out), clip=dict(x=0, y=0, width=W, height=H))
        b.close()
    print("wrote", out)


if __name__ == "__main__":
    render()
