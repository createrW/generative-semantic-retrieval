#!/usr/bin/env python
"""Build docs/DESIGN.pdf from docs/DESIGN.md (Markdown -> HTML -> headless Chrome/Edge PDF).

Usage:
    .venv/bin/python scripts/docs/build_pdf.py [--src docs/DESIGN.md] [--out docs/DESIGN.pdf]

Pipeline
  1. Markdown -> HTML body with python-markdown (tables, fenced_code, toc, sane_lists,
     attr_list, md_in_html, codehilite via pygments when installed).
  2. Wrap in a full HTML document: embedded CSS (docs/assets/print.css, or the built-in
     fallback), title block (first H1) and an automatic table of contents (H2-H4).
  3. Write <out stem>.html next to the PDF (so relative image links such as figures/x.svg
     keep resolving), then print it with a Windows-side Chrome (Edge as fallback) that
     is launched from WSL. Any failure exits non-zero with a clear message.
Exit codes: 0 ok, 1 build/browser failure, 2 source not found, 3 built but incomplete (missing
images, unresolved {{placeholders}}, dangling #anchors; bypass with --allow-incomplete).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CSS_PATH = REPO / "docs" / "assets" / "print.css"

CHROME = "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
EDGE = "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"

TOC_MIN_LEVEL = 2  # H1 is the title block; TOC lists H2..TOC_MAX_LEVEL
TOC_MAX_LEVEL = 4


class BuildError(RuntimeError):
    pass


# --------------------------------------------------------------------------- markdown
def _slugify(value: str, separator: str) -> str:
    """Unicode-preserving slug (the default toc slugify drops all CJK -> '_1', '_2')."""
    value = re.sub(r"[^\w\s\-]", "", value, flags=re.UNICODE).strip().lower()
    return re.sub(r"[\s\-]+", separator, value) or "section"


def _flatten(tokens, out=None):
    out = [] if out is None else out
    for t in tokens:
        out.append(t)
        _flatten(t.get("children", []), out)
    return out


def render_markdown(text: str):
    import markdown

    extensions = ["tables", "fenced_code", "toc", "sane_lists", "attr_list", "md_in_html"]
    ext_cfg = {"toc": {"slugify": _slugify, "permalink": False, "toc_depth": "1-6"}}
    try:
        import pygments  # noqa: F401

        extensions.append("codehilite")
        ext_cfg["codehilite"] = {"guess_lang": False, "noclasses": True,
                                 "pygments_style": "default", "css_class": "codehilite"}
    except ImportError:
        pass
    md = markdown.Markdown(extensions=extensions, extension_configs=ext_cfg)
    body = md.convert(text)
    return body, _flatten(md.toc_tokens)


def split_title(body: str, tokens, fallback: str):
    """Pull the first <h1> out of the body to use it as the title block."""
    m = re.search(r"<h1[^>]*>(.*?)</h1>\s*", body, flags=re.S)
    if not m:
        return fallback, body, tokens
    title_html = m.group(1)
    body = body[: m.start()] + body[m.end():]
    first_h1 = next((t for t in tokens if t["level"] == 1), None)
    if first_h1 is not None:
        tokens = [t for t in tokens if t is not first_h1]
    return title_html, body, tokens


def figurize(body: str) -> str:
    """<p><img alt="X"></p> -> <figure><img><figcaption>X</figcaption></figure> (keeps alt as caption)."""
    def repl(m):
        img, alt = m.group(1), re.search(r'alt="([^"]*)"', m.group(1))
        cap = alt.group(1) if alt else ""
        return f"<figure>{img}" + (f"<figcaption>{cap}</figcaption>" if cap else "") + "</figure>"
    return re.sub(r"<p>\s*(<img\b[^>]*>)\s*</p>", repl, body)


def missing_local_images(page: str, base: Path):
    miss = []
    for src in re.findall(r'<img\b[^>]*?src="([^"]+)"', page):
        if re.match(r"^(https?:|data:|file:)", src):
            continue
        if not (base / src.split("#")[0].split("?")[0]).is_file():
            miss.append(src)
    return miss


def prose_placeholders(page: str):
    """Unresolved '{{name}}' template placeholders in prose (code/pre blocks are ignored)."""
    main = page.split("<main", 1)[-1]
    main = re.sub(r"<(pre|code)\b.*?</\1>", "", main, flags=re.S)
    return sorted(set(re.findall(r"\{\{[^{}]{1,60}\}\}", re.sub(r"<[^>]+>", "", main))))


def broken_anchors(page: str):
    ids = set(re.findall(r'\bid="([^"]+)"', page))
    return sorted({h for h in re.findall(r'<a\b[^>]*?href="#([^"]+)"', page) if h not in ids})


def build_toc(tokens) -> str:
    items = [t for t in tokens if TOC_MIN_LEVEL <= t["level"] <= TOC_MAX_LEVEL]
    if not items:
        return ""
    rows = []
    for t in items:
        rows.append(
            f'<li class="toc-l{t["level"]}"><a href="#{html.escape(t["id"])}">'
            f'{html.escape(t["name"])}</a></li>'
        )
    return ('<nav class="toc"><h2 class="toc-title">目录</h2><ul>' + "".join(rows) + "</ul></nav>")


# --------------------------------------------------------------------------- html
FALLBACK_CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
body { font-family: "Noto Sans SC","Microsoft YaHei","PingFang SC",sans-serif; font-size: 10.5pt; line-height: 1.7; color: #1f2933; }
img { max-width: 100%; }
table { border-collapse: collapse; width: 100%; table-layout: fixed; }
td, th { border: 1px solid #ccc; padding: 4px 6px; overflow-wrap: anywhere; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
"""


def load_css() -> str:
    return CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else FALLBACK_CSS


def assemble_html(title_html: str, body: str, toc: str, subtitle: str) -> str:
    plain_title = html.escape(html.unescape(re.sub(r"<[^>]+>", "", title_html)))
    today = _dt.date.today().isoformat()
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{plain_title}</title>
<style>
{load_css()}
</style>
</head>
<body>
<header class="title-block">
  <h1 class="doc-title">{title_html}</h1>
  <p class="doc-meta">{html.escape(subtitle)} · 生成日期 {today}</p>
</header>
{toc}
<main class="doc-body">
{body}
</main>
</body>
</html>
"""


# --------------------------------------------------------------------------- chrome
def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def wslpath_w(p: Path) -> str:
    r = _run(["wslpath", "-w", str(p)])
    if r.returncode != 0 or not r.stdout.strip():
        raise BuildError(f"wslpath -w failed for {p}: {r.stderr.strip()}")
    return r.stdout.strip()


def file_url_from_windows_path(win: str) -> str:
    if win.startswith("\\\\"):  # UNC: \\wsl.localhost\Ubuntu\home\x -> file://wsl.localhost/Ubuntu/home/x
        return "file:" + win.replace("\\", "/")
    return "file:///" + win.replace("\\", "/")  # C:\x -> file:///C:/x


def find_browsers():
    return [Path(p) for p in (CHROME, EDGE) if Path(p).exists()]


def windows_temp_dir() -> Path:
    r = _run(["cmd.exe", "/c", "echo %TEMP%"], cwd="/mnt/c")
    win = r.stdout.strip().splitlines()[-1].strip() if r.stdout.strip() else ""
    if r.returncode == 0 and win and "%" not in win:
        w = _run(["wslpath", "-u", win])
        if w.returncode == 0 and Path(w.stdout.strip()).is_dir():
            return Path(w.stdout.strip())
    fallback = Path("/mnt/c/Windows/Temp")
    if fallback.is_dir():
        return fallback
    raise BuildError("cannot locate a Windows-side temp directory (cmd.exe/%TEMP% failed)")


def _looks_like_pdf(p: Path) -> bool:
    try:
        return p.is_file() and p.stat().st_size > 1000 and p.read_bytes()[:5] == b"%PDF-"
    except OSError:
        return False


def _print(browser: Path, html_win_url: str, pdf_win: str, profile_win: str, timeout=240):
    cmd = [
        str(browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        "--no-first-run", "--disable-extensions", "--allow-file-access-from-files",
        "--virtual-time-budget=20000",
        f"--user-data-dir={profile_win}", f"--print-to-pdf={pdf_win}", html_win_url,
    ]
    return _run(cmd, timeout=timeout, cwd="/mnt/c")


def html_to_pdf(html_path: Path, pdf_path: Path) -> str:
    """Return the browser used. Strategy A: UNC paths straight from WSL; B: copy to Windows temp."""
    browsers = find_browsers()
    if not browsers:
        raise BuildError(f"neither Chrome ({CHROME}) nor Edge ({EDGE}) found; cannot make a PDF. "
                         "The HTML was written; open it in a browser and print to PDF manually.")
    wtemp = windows_temp_dir()
    errors = []
    for browser in browsers:
        work = Path(tempfile.mkdtemp(prefix="genrec_pdf_", dir=wtemp))
        try:
            profile = work / "profile"
            profile.mkdir()
            out_tmp = work / "out.pdf"
            # A) direct UNC (\\wsl.localhost\...) so relative assets resolve in place.
            attempts = [("unc", html_path, html_path.parent)]
            # B) copy HTML + sibling tree to the Windows temp dir.
            attempts.append(("copy", None, None))
            for mode, hp, _ in attempts:
                if out_tmp.exists():
                    out_tmp.unlink()
                if mode == "unc":
                    html_url = file_url_from_windows_path(wslpath_w(hp))
                else:
                    site = work / "site"
                    shutil.copytree(html_path.parent, site, ignore=shutil.ignore_patterns(
                        "_drafts", "*.pdf", "__pycache__"), dirs_exist_ok=True)
                    html_url = file_url_from_windows_path(wslpath_w(site / html_path.name))
                try:
                    r = _print(browser, html_url, wslpath_w(out_tmp), wslpath_w(profile))
                except subprocess.TimeoutExpired:
                    errors.append(f"{browser.name}/{mode}: timeout")
                    continue
                if _looks_like_pdf(out_tmp):
                    # Missing-image guard: UNC mode can silently drop images if Chrome blocks UNC.
                    shutil.copyfile(out_tmp, pdf_path)
                    return f"{browser.name} ({mode})"
                errors.append(f"{browser.name}/{mode}: rc={r.returncode} {r.stderr.strip()[-300:]}")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    raise BuildError("PDF generation failed with every browser/path strategy:\n  " + "\n  ".join(errors))


# --------------------------------------------------------------------------- report
def pdf_stats(pdf_path: Path):
    data = pdf_path.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page(?![s\w])", data))
    m = re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data)
    if m:
        pages = max(pages, max(int(x) for x in m))
    return pages, len(data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the design-doc PDF from Markdown.")
    ap.add_argument("--src", default="docs/DESIGN.md")
    ap.add_argument("--out", default="docs/DESIGN.pdf")
    ap.add_argument("--subtitle", default="gen_se 设计文档")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="still exit 0 when images are missing, '{{placeholders}}' remain or #anchors dangle")
    a = ap.parse_args(argv)

    src = Path(a.src)
    src = src if src.is_absolute() else REPO / src
    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    if not src.is_file():
        print(f"ERROR: source Markdown not found: {src}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    html_path = out.with_suffix(".html")  # beside the PDF; relative image links resolve against src dir
    # Relative links are written as in the Markdown, so the HTML must live in the src directory
    # tree. If out dir differs from src dir, put the HTML next to the source and copy it over.
    html_src_dir_path = src.with_suffix(".html")

    try:
        body, tokens = render_markdown(src.read_text(encoding="utf-8"))
        title_html, body, tokens = split_title(body, tokens, src.stem)
        body = figurize(body)
        page = assemble_html(title_html, body, build_toc(tokens), a.subtitle)
        html_src_dir_path.write_text(page, encoding="utf-8")
        if html_path != html_src_dir_path:
            shutil.copyfile(html_src_dir_path, html_path)
        n_img = len(re.findall(r"<img\b", page))
        problems = []
        miss = missing_local_images(page, src.parent)
        if miss:
            problems.append("images not found (broken in the PDF): " + ", ".join(miss))
        ph = prose_placeholders(page)
        if ph:
            problems.append("unresolved placeholders in prose: " + ", ".join(ph))
        dang = broken_anchors(page)
        if dang:
            problems.append("links to missing #anchors: " + ", ".join(dang))
        for pr in problems:
            print("WARNING: " + pr, file=sys.stderr)
        browser = html_to_pdf(html_src_dir_path, out)
        pages, size = pdf_stats(out)
    except BuildError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print(f"HTML left at {html_src_dir_path}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: unexpected failure: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    print(f"html : {html_src_dir_path} ({n_img} <img>)")
    print(f"pdf  : {out}  pages={pages}  size={size / 1024:.1f} KiB  via {browser}")
    if problems and not a.allow_incomplete:
        print("ERROR: document is incomplete (see WARNING lines); PDF written anyway, exit 3.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
