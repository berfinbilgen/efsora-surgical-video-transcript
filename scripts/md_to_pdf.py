#!/usr/bin/env python3
"""
Render a Markdown file to PDF using headless Chrome/Edge.

No extra packages beyond `markdown` are needed: the file is converted to styled
HTML and printed by the browser already installed on this machine.

Usage:
    python scripts/md_to_pdf.py outputs/pipeline_cost_report.md
    python scripts/md_to_pdf.py in.md --out out.pdf
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import markdown

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.5; color: #1a1a1a; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 6px;
     margin-bottom: 4px; }
h2 { font-size: 14pt; margin-top: 22px; border-bottom: 1px solid #bbb;
     padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin-top: 16px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 16px;
        page-break-inside: avoid; font-size: 9.5pt; }
th, td { border: 1px solid #ccc; padding: 5px 8px; text-align: left;
         vertical-align: top; }
th { background: #f0f0f0; font-weight: 600; }
tr:nth-child(even) td { background: #fafafa; }
code { background: #f4f4f4; padding: 1px 4px; border-radius: 3px;
       font-family: Consolas, monospace; font-size: 9.5pt; }
pre { background: #f6f6f6; border: 1px solid #ddd; border-radius: 4px;
      padding: 9px 11px; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
hr { border: none; border-top: 1px solid #ddd; margin: 18px 0; }
blockquote { border-left: 3px solid #ccc; margin-left: 0; padding-left: 12px;
             color: #555; }
ul, ol { padding-left: 22px; }
li { margin: 3px 0; }
"""

TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style></head><body>{body}</body></html>"""


def find_browser():
    for path in BROWSERS:
        if os.path.isfile(path):
            return path
    for name in ("chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    sys.exit("No Chrome or Edge found to render the PDF.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or os.path.splitext(args.source)[0] + ".pdf"
    with open(args.source, encoding="utf-8") as fh:
        text = fh.read()

    html = markdown.markdown(
        text, extensions=["tables", "fenced_code", "sane_lists", "attr_list"])
    page = TEMPLATE.format(title=os.path.basename(args.source), css=CSS, body=html)

    # Chrome will not read the HTML from stdin, so stage it next to nothing else.
    tmpdir = tempfile.mkdtemp(prefix="md2pdf_")
    tmp_html = os.path.join(tmpdir, "page.html")
    with open(tmp_html, "w", encoding="utf-8") as fh:
        fh.write(page)

    browser = find_browser()
    out_abs = os.path.abspath(out)
    cmd = [
        browser, "--headless", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_abs}",
        "--virtual-time-budget=6000",
        tmp_html if tmp_html.startswith("file:") else "file:///" + tmp_html.replace("\\", "/"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    shutil.rmtree(tmpdir, ignore_errors=True)

    if not os.path.isfile(out_abs) or os.path.getsize(out_abs) == 0:
        sys.exit(f"PDF was not produced.\nstdout: {proc.stdout}\nstderr: {proc.stderr}")
    print(f"Wrote {out} ({os.path.getsize(out_abs):,} bytes) using {os.path.basename(browser)}")


if __name__ == "__main__":
    main()
