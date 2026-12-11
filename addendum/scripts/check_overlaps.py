"""Detect text/text overlaps and visible stroked lines crossing text in a PDF figure.

Usage: python check_overlaps.py <pdf> [page_index]

Glyph boxes come from each span's baseline (top = base - 0.70*size,
bottom = base + 0.18*size). Stroked segments are clipped to their clip
rectangles and lose any part covered by an opaque fill drawn after them.
"""
from __future__ import annotations

import sys

import fitz

pdf = sys.argv[1]
pno = int(sys.argv[2]) if len(sys.argv) > 2 else 0
page = fitz.open(pdf)[pno]

spans = []
for b in page.get_text("dict")["blocks"]:
    for l in b.get("lines", []):
        for s in l["spans"]:
            t = s["text"].strip()
            if not t:
                continue
            x0, _, x1, _ = s["bbox"]
            bx, by = s["origin"]
            size = s["size"]
            spans.append((fitz.Rect(x0 + 0.3, by - 0.70 * size, x1 - 0.3, by + 0.18 * size), t, size))

issues = []
# text that runs past the page edge is clipped when the figure is included in the paper
pr = page.rect
for r, t, _ in spans:
    if r.x0 < pr.x0 - 0.5 or r.x1 > pr.x1 + 0.5 or r.y0 < pr.y0 - 0.5 or r.y1 > pr.y1 + 0.5:
        issues.append(("CLIPPED", t, f"page {pr.x1:.0f}x{pr.y1:.0f}", r))
for i in range(len(spans)):
    for j in range(i + 1, len(spans)):
        a, ta, _ = spans[i]
        b, tb, _ = spans[j]
        inter = a & b
        if not inter.is_empty and inter.width > 0.4 and inter.height > 0.4:
            issues.append(("TEXT/TEXT", ta, tb, a))


def clip_t(p, q, r):
    """Parameter interval of segment p->q inside rect r (Liang-Barsky), or None."""
    x0, y0 = p.x, p.y
    dx, dy = q.x - p.x, q.y - p.y
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - r.x0), (dx, r.x1 - x0), (-dy, y0 - r.y0), (dy, r.y1 - y0)):
        if abs(pp) < 1e-12:
            if qq < 0:
                return None
        else:
            t = qq / pp
            if pp < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return None
    return (t0, t1)


def lerp(p, q, t):
    return fitz.Point(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t)


items = page.get_drawings(extended=True)
clip_at_level = {}
paths = []
for order, d in enumerate(items):
    typ = d.get("type")
    if typ == "clip":
        lvl = d["level"]
        for k in list(clip_at_level):
            if k >= lvl:
                del clip_at_level[k]
        clip_at_level[lvl] = d.get("scissor")
        continue
    if typ == "group":
        continue
    lvl = d.get("level", 0)
    for k in list(clip_at_level):
        if k >= lvl:
            del clip_at_level[k]
    sc = None
    for k in sorted(clip_at_level):
        r = clip_at_level[k]
        if r is not None:
            sc = fitz.Rect(r) if sc is None else (sc & r)
    paths.append((order, d, sc))

covers = []
for order, d, sc in paths:
    fill = d.get("fill")
    op = d.get("fill_opacity")
    if fill is not None and (op is None or op >= 0.999) and d["rect"].width > 2 and d["rect"].height > 2:
        r = fitz.Rect(d["rect"]) if sc is None else (fitz.Rect(d["rect"]) & sc)
        if not r.is_empty:
            covers.append((order, fitz.Rect(r.x0 + 0.5, r.y0 + 0.5, r.x1 - 0.5, r.y1 - 0.5)))


def visible(order, p, q, sc):
    parts = [(0.0, 1.0)]
    if sc is not None:
        iv = clip_t(p, q, sc)
        if iv is None:
            return []
        parts = [iv]
    for m, r in covers:
        if m <= order:
            continue
        out = []
        for a, b in parts:
            pa, pb = lerp(p, q, a), lerp(p, q, b)
            iv = clip_t(pa, pb, r)
            if iv is None:
                out.append((a, b))
                continue
            u0, u1 = a + (b - a) * iv[0], a + (b - a) * iv[1]
            if u0 - a > 1e-6:
                out.append((a, u0))
            if b - u1 > 1e-6:
                out.append((u1, b))
        parts = out
        if not parts:
            break
    return [(lerp(p, q, a), lerp(p, q, b)) for a, b in parts if b - a > 1e-6]


segs = []
for order, d, sc in paths:
    col = d.get("color")
    if col is None:
        continue
    for it in d["items"]:
        k = it[0]
        raw = []
        if k == "l":
            raw.append((it[1], it[2]))
        elif k == "re":
            r = it[1]
            pts = [r.tl, r.tr, r.br, r.bl, r.tl]
            raw += [(pts[m], pts[m + 1]) for m in range(4)]
        elif k == "qu":
            qd = it[1]
            pts = [qd.ul, qd.ur, qd.lr, qd.ll, qd.ul]
            raw += [(pts[m], pts[m + 1]) for m in range(4)]
        elif k == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            prev = p0
            for nn in range(1, 9):
                t = nn / 8
                x = (1 - t) ** 3 * p0.x + 3 * (1 - t) ** 2 * t * p1.x + 3 * (1 - t) * t ** 2 * p2.x + t ** 3 * p3.x
                y = (1 - t) ** 3 * p0.y + 3 * (1 - t) ** 2 * t * p1.y + 3 * (1 - t) * t ** 2 * p2.y + t ** 3 * p3.y
                cur = fitz.Point(x, y)
                raw.append((prev, cur))
                prev = cur
        for p, q in raw:
            for a, b in visible(order, p, q, sc):
                segs.append((a, b, col))

STRUCK = {"task", "requiring", "with", "reusable", "core", "procedure"}
for r, t, size in spans:
    inner = fitz.Rect(r.x0 + 0.2, r.y0 + 0.2, r.x1 - 0.2, r.y1 - 0.2)
    hits = [(p, q, c) for p, q, c in segs if clip_t(p, q, inner) is not None]
    if t in STRUCK:
        hits = [h for h in hits if not (abs(h[2][0] - 0.878) < 0.02)]
    if hits:
        p, q, c = hits[0]
        issues.append(("LINE/TEXT", t, f"{len(hits)} seg(s), e.g. ({p.x:.0f},{p.y:.0f})-({q.x:.0f},{q.y:.0f}) rgb={tuple(round(v,2) for v in c)}", r))

for kind, a, b, r in issues:
    print(f"{kind:9s} [{a}] vs [{b}]  at x={r.x0:.0f}-{r.x1:.0f}, y={r.y0:.0f}-{r.y1:.0f}")
print(f"TOTAL {len(issues)} issue(s); {len(spans)} spans, {len(segs)} visible segments")
