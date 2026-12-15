"""Tiny SVG drawing kit for the architecture diagrams (pure Python, no dependencies).

Boxes wrap their Chinese / English labels to the box width using a conservative glyph-width
estimate (CJK glyph = 1 em, Latin about 0.55 em) and refuse to render when text would overflow.
At save time a layout check reports text/text overlaps, free labels over boxes and arrows that
cross boxes or labels, so a figure is only "clean" when `Canvas.save` prints no warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

FONT = "Noto Sans SC, Microsoft YaHei, PingFang SC, Helvetica, Arial, sans-serif"
MONO = "Consolas, Menlo, DejaVu Sans Mono, Noto Sans Mono, monospace"

INK = "#1F2328"
DIM = "#59636E"
LINE = "#8C959F"

# role -> (stroke, fill, dark text accent)
ROLES = {
    "data": ("#2F6DB5", "#EAF1FB", "#1F4E8C"),
    "model": ("#B8741A", "#FDF1DE", "#8A560F"),
    "artifact": ("#2E7D5B", "#E7F4EC", "#1F5C42"),
    "online": ("#B03A5B", "#FBE8EE", "#8E2A46"),
    "neutral": ("#8C959F", "#F4F5F6", "#3D444D"),
    "bad": ("#B03A3A", "#FBEAEA", "#8A2A2A"),
}
ROLE_NAMES = {
    "data": "数据 / 输入",
    "model": "模型 / 计算",
    "artifact": "产物 (落盘)",
    "online": "在线路径",
    "neutral": "辅助 / 存储",
}

_TOKEN = re.compile(r"[^\x00-\x7f]|[\x21-\x7e]+|\s+")
_NARROW = set("iljt.,:;|!'`()[]{} ")
_WIDE = set("MWmw@%")
_NO_LINE_START = set("，。、）：；！？》」”")


def char_w(ch: str, mono: bool = False) -> float:
    if ch == "\n":
        return 0.0
    if mono and ord(ch) < 0x80:
        return 0.62
    o = ord(ch)
    if o >= 0x2E80 or ch in "，。、（）：；！？":
        return 1.0
    if o >= 0x80:
        return 0.85
    if ch == " ":
        return 0.32
    if ch in _NARROW:
        return 0.36
    if ch in _WIDE:
        return 0.9
    if ch.isupper():
        return 0.66
    return 0.58


def tw(text: str, size: float, mono: bool = False) -> float:
    return sum(char_w(c, mono) for c in text) * size


def wrap(text: str, size: float, max_w: float, mono: bool = False) -> list[str]:
    """Greedy wrap; CJK breaks anywhere, Latin words break at spaces (and after _ / -)."""
    lines: list[str] = []
    for para in text.split("\n"):
        units: list[str] = []
        for tok in _TOKEN.findall(para):
            if tok.isspace():
                units.append(" ")
            elif ord(tok[0]) < 0x80 and tw(tok, size, mono) > max_w:
                units.extend(p for p in re.findall(r".*?[_/\-]|.+$", tok) if p)
            else:
                units.append(tok)
        cur = ""
        for u in units:
            if u == " " and not cur:
                continue
            trial = cur + u
            fits = tw(trial.rstrip(), size, mono) <= max_w
            if fits or (u in _NO_LINE_START and cur):
                cur = trial
            else:
                lines.append(cur.rstrip())
                cur = u.lstrip()
        lines.append(cur.rstrip())
    return [ln for ln in lines if ln != ""] or [""]


def D(text: str):
    """dim secondary line"""
    return ("dim", text)


def S(text: str):
    """monospace shape / code line"""
    return ("shape", text)


def B(text: str):
    """bold body line"""
    return ("bold", text)


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def l(self) -> float:  # noqa: E743
        return self.x

    @property
    def r(self) -> float:
        return self.x + self.w

    @property
    def t(self) -> float:
        return self.y

    @property
    def b(self) -> float:
        return self.y + self.h

    def top(self, dx: float = 0.0):
        return (self.cx + dx, self.y)

    def bottom(self, dx: float = 0.0):
        return (self.cx + dx, self.b)

    def left(self, dy: float = 0.0):
        return (self.x, self.cy + dy)

    def right(self, dy: float = 0.0):
        return (self.r, self.cy + dy)


def _overlap(a, b, pad=0.0) -> bool:
    return a[0] < b[2] - pad and b[0] < a[2] - pad and a[1] < b[3] - pad and b[1] < a[3] - pad


def _seg_hits_rect(p, q, rect, shrink=2.5) -> bool:
    """Liang-Barsky clip of segment pq against rect shrunk by `shrink`."""
    x0, y0, x1, y1 = rect[0] + shrink, rect[1] + shrink, rect[2] - shrink, rect[3] - shrink
    if x0 >= x1 or y0 >= y1:
        return False
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pp == 0:
            if qq < 0:
                return False
        else:
            r = qq / pp
            if pp < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 < t1


class Canvas:
    def __init__(self, width: int, height: int, title: str, subtitle: str = "", label: str = ""):
        self.w, self.h = width, height
        self.title = title
        self.aria = label or title
        self.out: list[str] = []
        self.defs: set[str] = set()
        self.boxes: list[tuple[float, float, float, float, str]] = []
        self.texts: list[tuple[tuple[float, float, float, float], str]] = []  # bbox, owner
        self.segs: list[tuple[tuple[float, float], tuple[float, float], str]] = []
        self.warnings: list[str] = []
        self._n = 0
        self.text(20, 30, title, size=19, bold=True, anchor="start", owner="__title")
        if subtitle:
            self.text(20, 50, subtitle, size=12, fill=DIM, anchor="start", owner="__title")

    # ------------------------------------------------------------------ primitives
    def _id(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}{self._n}"

    def raw(self, s: str) -> None:
        self.out.append(s)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 12,
        fill: str = INK,
        bold: bool = False,
        anchor: str = "middle",
        mono: bool = False,
        halo: bool = False,
        owner: str = "",
        italic: bool = False,
    ) -> None:
        """One line of text with its baseline at y."""
        w = tw(s, size, mono)
        x0 = x - w / 2 if anchor == "middle" else x if anchor == "start" else x - w
        self.texts.append(((x0, y - size * 0.95, x0 + w, y + size * 0.3), owner or self._id("t")))
        if x0 < -1 or x0 + w > self.w + 1:
            self.warnings.append(f"text out of canvas: {s!r}")
        attrs = f'x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"'
        if bold:
            attrs += ' font-weight="700"'
        if italic:
            attrs += ' font-style="italic"'
        if mono:
            attrs += f' font-family="{MONO}"'
        if halo:
            attrs += ' stroke="#FFFFFF" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
        self.out.append(f"<text {attrs}>{escape(s)}</text>")

    def label(self, x, y, s, size=11, fill=DIM, anchor="middle", bold=False, mono=False):
        """A free-floating annotation (collision-checked against boxes, arrows and other text)."""
        self.text(x, y, s, size=size, fill=fill, anchor=anchor, bold=bold, mono=mono, halo=True)

    def multi_label(self, x, y, s, size=11, fill=DIM, anchor="middle", lh=1.35, max_w=None, bold=False):
        lines = wrap(s, size, max_w) if max_w else s.split("\n")
        for i, ln in enumerate(lines):
            self.label(x, y + i * size * lh, ln, size=size, fill=fill, anchor=anchor, bold=bold)
        return len(lines)

    # ------------------------------------------------------------------ boxes
    def box(
        self,
        x: float,
        y: float,
        w: float,
        title: str | None = None,
        body: list | str | None = None,
        h: float | None = None,
        role: str = "neutral",
        size: float = 11.5,
        title_size: float = 13,
        align: str = "center",
        dashed: bool = False,
        pad: float = 8,
        valign: str = "middle",
        fill: str | None = None,
        stroke: str | None = None,
        radius: float = 7,
        stroke_w: float = 1.3,
    ) -> Rect:
        st, fl, dk = ROLES[role]
        st = stroke or st
        fl = fill or fl
        if isinstance(body, str):
            body = [body]
        body = body or []
        inner = w - 2 * pad
        items: list[tuple[str, str, float, str]] = []  # text, style, size, color
        if title:
            for ln in wrap(title, title_size, inner):
                items.append((ln, "title", title_size, dk))
        for it in body:
            style, txt = ("n", it) if isinstance(it, str) else it
            mono = style == "shape"
            sz = size - 0.5 if mono else size
            col = {"n": INK, "dim": DIM, "shape": dk, "bold": INK}[style]
            for ln in wrap(txt, sz, inner, mono):
                items.append((ln, style, sz, col))
        lh = lambda sz, style: sz * (1.42 if style != "title" else 1.5)  # noqa: E731
        content_h = sum(lh(sz, style) for _, style, sz, _ in items)
        need = content_h + 2 * pad - 2
        if h is None:
            h = max(need, 28)
        elif need > h + 6:
            self.warnings.append(f"BOX OVERFLOW need h={need:.0f} > {h:.0f}: {title!r}")
            h = need
        rect = Rect(x, y, w, h)
        owner = self._id("box")
        dash = ' stroke-dasharray="5 3"' if dashed else ""
        self.out.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius}" '
            f'fill="{fl}" stroke="{st}" stroke-width="{stroke_w}"{dash}/>'
        )
        self.boxes.append((x, y, x + w, y + h, owner))
        if valign == "top":
            cy = y + pad - 1
        else:
            cy = y + (h - content_h) / 2
        for txt, style, sz, col in items:
            step = lh(sz, style)
            base = cy + step * 0.5 + sz * 0.33
            tx = x + w / 2 if align == "center" else x + pad
            self.text(
                tx,
                base,
                txt,
                size=sz,
                fill=col,
                bold=style in ("title", "bold"),
                anchor="middle" if align == "center" else "start",
                mono=style == "shape",
                owner=owner,
            )
            cy += step
        return rect

    def frame(self, x, y, w, h, title="", role="neutral", size=13, dashed=True, fill="#FFFFFF"):
        st, _, dk = ROLES[role]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.out.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" '
            f'fill="{fill}" stroke="{st}" stroke-width="1.2"{dash}/>'
        )
        if title:
            self.text(x + 12, y + 19, title, size=size, fill=dk, bold=True, anchor="start")
        return Rect(x, y, w, h)

    def band(self, x, y, w, h, role="neutral", opacity=0.55):
        """Plain tinted rectangle (no collision registration)."""
        _, fl, _ = ROLES[role]
        self.out.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" fill="{fl}" '
            f'fill-opacity="{opacity}"/>'
        )

    def circle(self, cx, cy, r, role="neutral", text="", size=11, fill=None, stroke=None, dashed=False, bold=False, txt_fill=None):
        st, fl, dk = ROLES[role]
        dash = ' stroke-dasharray="3 2"' if dashed else ""
        self.out.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill or fl}" stroke="{stroke or st}" '
            f'stroke-width="1.4"{dash}/>'
        )
        self.boxes.append((cx - r, cy - r, cx + r, cy + r, self._id("circ")))
        if text:
            owner = self.boxes[-1][4]
            self.text(cx, cy + size * 0.35, text, size=size, fill=txt_fill or dk, bold=bold, owner=owner)

    # ------------------------------------------------------------------ arrows
    def _marker(self, color: str) -> str:
        mid = "ah" + color.strip("#")
        if mid not in self.defs:
            self.defs.add(mid)
        return mid

    def arrow(self, pts, role="neutral", dashed=False, width=1.5, color=None, head=True, both=False):
        col = color or (LINE if role == "neutral" else ROLES[role][0])
        if role == "neutral" and color is None:
            col = "#6E7781"
        mid = self._marker(col)
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="5 3"' if dashed else ""
        ms = f' marker-end="url(#{mid})"' if head else ""
        if both:
            ms += f' marker-start="url(#{mid}s)"'
            self.defs.add(mid + "s")
        self.out.append(
            f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}" stroke-linejoin="round"{dash}{ms}/>'
        )
        aid = self._id("arr")
        for p, q in zip(pts, pts[1:]):
            self.segs.append((p, q, aid))

    # ------------------------------------------------------------------ misc
    def legend(self, x, y, roles=("data", "model", "artifact", "online", "neutral"), extra=(), names=None):
        cx = x
        names = {**ROLE_NAMES, **(names or {})}
        for r in roles:
            st, fl, dk = ROLES[r]
            self.out.append(f'<rect x="{cx}" y="{y - 10}" width="14" height="12" rx="3" fill="{fl}" stroke="{st}" stroke-width="1.2"/>')
            self.text(cx + 19, y, names[r], size=11, fill=DIM, anchor="start", owner="__legend")
            cx += 19 + tw(names[r], 11) + 18
        for kind, s in extra:
            if kind == "dash":
                self.out.append(f'<path d="M{cx},{y - 4} L{cx + 22},{y - 4}" stroke="#6E7781" stroke-width="1.5" stroke-dasharray="5 3"/>')
            else:
                self.out.append(f'<path d="M{cx},{y - 4} L{cx + 22},{y - 4}" stroke="#6E7781" stroke-width="1.5"/>')
            self.text(cx + 27, y, s, size=11, fill=DIM, anchor="start", owner="__legend")
            cx += 27 + tw(s, 11) + 18

    # ------------------------------------------------------------------ output
    def check(self) -> list[str]:
        warns = list(self.warnings)
        owners_free = lambda o: not o.startswith(("box", "circ", "__"))  # noqa: E731
        # text vs text
        for i, (b1, o1) in enumerate(self.texts):
            for b2, o2 in self.texts[i + 1 :]:
                if o1 == o2:
                    continue
                if _overlap(b1, b2, pad=1.5):
                    warns.append(f"text overlap: {o1}@{tuple(round(v) for v in b1)} vs {o2}@{tuple(round(v) for v in b2)}")
        # free labels over boxes
        for bb, o in self.texts:
            if not owners_free(o):
                continue
            for x0, y0, x1, y1, bo in self.boxes:
                if _overlap(bb, (x0, y0, x1, y1), pad=1.0):
                    warns.append(f"free label {tuple(round(v) for v in bb)} overlaps box {bo}")
        # arrows vs boxes / labels
        for p, q, aid in self.segs:
            for x0, y0, x1, y1, bo in self.boxes:
                if _seg_hits_rect(p, q, (x0, y0, x1, y1)):
                    warns.append(f"arrow {aid} {tuple(round(v) for v in p)}->{tuple(round(v) for v in q)} crosses {bo} {round(x0)},{round(y0)},{round(x1)},{round(y1)}")
            for bb, o in self.texts:
                if _seg_hits_rect(p, q, bb, shrink=1.0):
                    warns.append(f"arrow {aid} {tuple(round(v) for v in p)}->{tuple(round(v) for v in q)} crosses text {o}@{tuple(round(v) for v in bb)}")
        return warns

    def svg(self) -> str:
        defs = []
        for mid in sorted(self.defs):
            start = mid.endswith("s") and mid != "ah" and mid[:-1] in self.defs
            base = mid[:-1] if start else mid
            color = "#" + base[2:]
            if start:
                defs.append(
                    f'<marker id="{mid}" viewBox="0 0 10 8" refX="1" refY="4" markerWidth="10" markerHeight="8" '
                    f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M10,0 L0,4 L10,8 z" fill="{color}"/></marker>'
                )
            else:
                defs.append(
                    f'<marker id="{mid}" viewBox="0 0 10 8" refX="9.5" refY="4" markerWidth="10" markerHeight="8" '
                    f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="{color}"/></marker>'
                )
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(self.aria, {chr(34): "&quot;"})}">'
            f"<title>{escape(self.title)}</title>"
            f"<defs>{''.join(defs)}</defs>"
            f'<rect width="{self.w}" height="{self.h}" fill="#FFFFFF"/>'
        )
        return head + "\n".join(self.out) + "</svg>\n"

    def save(self, path: str | Path) -> list[str]:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg(), encoding="utf-8")
        warns = self.check()
        for w in warns:
            print(f"  WARN {path.name}: {w}")
        return warns
