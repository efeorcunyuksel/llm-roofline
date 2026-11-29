#!/usr/bin/env python3
"""Build paper/paper.pdf from paper/paper.md (Windows, no pandoc/LaTeX).

Pipeline: Markdown -> HTML (markdown-it-py) with math rendered at build time by
KaTeX (Node) and embedded fonts -> Microsoft Edge headless -> PDF.

Requirements (nothing system-wide):
  Python package : markdown-it-py   (pip install markdown-it-py)
  Node package   : katex 0.16.11    (cd scripts/pdf_deps && npm install)
  Browser        : Microsoft Edge (path below, or set EDGE_PATH)

Usage: python scripts/build_pdf.py
The Markdown text is never modified; the HTML is only a build artefact in a temp dir.
"""
import base64
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
SRC = PAPER / "paper.md"
OUT = PAPER / "paper.pdf"
KATEX_DIR = ROOT / "scripts" / "pdf_deps" / "node_modules" / "katex" / "dist"
EDGE = os.environ.get(
    "EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
)

CSS = r"""
@page { size: A4; margin: 2.2cm; @bottom-center { content: counter(page); font: 9.5pt "Times New Roman", serif; } }
html { font-size: 11pt; }
a { white-space: nowrap; color: #003399; text-decoration: none; }
p:has(a) { text-align: left; }
body { font-family: "Times New Roman", "Liberation Serif", serif; font-size: 11pt; line-height: 1.38;
       color: #000; text-align: justify; hyphens: auto; margin: 0; orphans: 3; widows: 3; }
h1 { font-size: 17pt; line-height: 1.22; text-align: center; margin: 0 0 .5em; }
h1 + p { text-align: center; margin: 0 0 1.2em; line-height: 1.45; }
h2 { font-size: 13pt; margin: 1.3em 0 .45em; }
h3 { font-size: 11.5pt; margin: 1.05em 0 .35em; }
h1, h2, h3 { break-after: avoid; page-break-after: avoid; break-inside: avoid; }
p { margin: 0 0 .6em; }
ul { margin: 0 0 .6em; padding-left: 1.5em; } li { margin-bottom: .2em; }
code { font-family: Consolas, "Cascadia Mono", "Courier New", monospace; font-size: 9.2pt; hyphens: none; }
.tblwrap { break-inside: avoid; margin: .8em 0; }
.tblwrap > p { margin: 0 0 .35em; text-align: left; break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; line-height: 1.25; border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000; }
th { border-bottom: .6pt solid #000; text-align: left; font-weight: bold; }
th, td { padding: 2.5pt 4pt; vertical-align: top; text-align: left; hyphens: none; overflow-wrap: anywhere; }
figure { break-inside: avoid; margin: .9em 0; text-align: center; }
figure img { max-width: 100%; height: auto; display: block; margin: 0 auto .4em; }
figure figcaption { font-size: 9.5pt; line-height: 1.3; text-align: justify; }
figure figcaption p { margin: 0; }
.eq { margin: .7em 0; text-align: center; break-inside: avoid; }
.eq .katex-display { margin: 0; overflow: visible; }
.katex { font-size: 1.05em; }
.eq.wide .katex { font-size: .88em; }
.eq .katex-display > .katex { max-width: 100%; }
.refs p { font-size: 9.5pt; line-height: 1.3; text-align: left; padding-left: 2em; text-indent: -2em;
          overflow-wrap: anywhere; margin-bottom: .35em; hyphens: none; }
"""


def katex_css():
    css = (KATEX_DIR / "katex.min.css").read_text(encoding="utf8")

    def embed(m):
        data = (KATEX_DIR / "fonts" / m.group(1)).read_bytes()
        return "url(data:font/woff2;base64,%s) format(\"woff2\")" % base64.b64encode(data).decode()

    css = re.sub(r",url\(fonts/[^)]+\) format\(\"(?:woff|truetype)\"\)", "", css)
    return re.sub(r"url\(fonts/([^)]+\.woff2)\) format\(\"woff2\"\)", embed, css)


def render_math(items):
    if not items:
        return []
    r = subprocess.run(
        ["node", str(ROOT / "scripts" / "katex_render.js")],
        input=json.dumps(items), capture_output=True, text=True, encoding="utf8",
    )
    if r.returncode != 0:
        sys.exit("KaTeX failed:\n" + r.stderr)
    return json.loads(r.stdout)


def main():
    text = SRC.read_text(encoding="utf8")
    maths = []

    def stash(display):
        def f(m):
            maths.append({"tex": m.group(1).strip(), "display": display})
            return "MATHPH%dX" % (len(maths) - 1)
        return f

    text = re.sub(r"\$\$(.+?)\$\$", stash(True), text, flags=re.S)
    text = re.sub(r"(?<![\\w])\$([^$\n]+?)\$", stash(False), text)
    if "$" in re.sub(r"`[^`]*`", "", text):
        print("WARNING: stray $ left in text", file=sys.stderr)

    md = MarkdownIt("commonmark", {"html": False, "typographer": False}).enable("table")
    body = md.render(text)

    rendered = render_math(maths)
    for i, h in enumerate(rendered):
        if maths[i]["display"]:
            body = re.sub(r"<p>MATHPH%dX</p>" % i, lambda m: '<div class="eq%s">%s</div>' % (" wide" if len(maths[i]["tex"]) > 100 else "", h), body)
        body = body.replace("MATHPH%dX" % i, h)
    assert "MATHPH" not in body

    # title block: line breaks after the h1
    body = re.sub(r"(</h1>\s*<p>)(.*?)(</p>)",
                  lambda m: m.group(1) + m.group(2).replace("\n", "<br>\n") + m.group(3),
                  body, count=1, flags=re.S)

    # figures: image paragraph + following caption paragraph -> <figure>
    def figure(m):
        src, alt, caption = m.group(1), m.group(2), m.group(3)
        uri = "data:image/png;base64," + base64.b64encode((PAPER / src).read_bytes()).decode()
        return ('<figure><img src="%s" alt="%s"><figcaption><p>%s</p></figcaption></figure>'
                % (uri, alt, caption))
    body = re.sub(r'<p><img src="([^"]*)" alt="([^"]*)"[^>]*></p>\s*<p>(.*?)</p>', figure, body, flags=re.S)
    assert "<p><img" not in body, "unhandled image"

    # table captions: wrap caption paragraph + table
    body = re.sub(r"(<p><em>Table \d+\..*?</p>)\s*(<table>.*?</table>)",
                  r'<div class="tblwrap">\1\2</div>', body, flags=re.S)

    # reference list
    body = re.sub(r"(<h2>References</h2>)(.*)$", r'\1<div class="refs">\2</div>', body, flags=re.S)

    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>%s</title>'
            "<style>%s</style><style>%s</style></head><body>%s</body></html>"
            % (html.escape(re.search(r"^# (.+)$", text, re.M).group(1)), katex_css(), CSS, body))

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "paper.html"
        hp.write_text(page, encoding="utf8")
        tmp_pdf = Path(td) / "paper.pdf"
        r = subprocess.run([
            EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
            "--user-data-dir=" + str(Path(td) / "profile"),
            "--print-to-pdf=" + str(tmp_pdf), hp.as_uri(),
        ], capture_output=True, text=True)
        # Newer Edge builds return before the file is written; wait for it.
        import time
        last, t0 = -1, time.time()
        while time.time() - t0 < 60:
            size = tmp_pdf.stat().st_size if tmp_pdf.exists() else -1
            if size > 0 and size == last:
                break
            last = size
            time.sleep(1.0)
        if not tmp_pdf.exists() or tmp_pdf.stat().st_size == 0:
            sys.exit("Edge produced no PDF:\n" + r.stdout + r.stderr)
        OUT.write_bytes(tmp_pdf.read_bytes())
        if os.environ.get("KEEP_HTML"):
            (ROOT / "paper_build.html").write_text(page, encoding="utf8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
