"""Spec 14-9 sec. 8: after a figure is drawn, find text that overlaps other text, the points, lines and error bars
visible inside a frame, or a line that separates panels; text that leaves the figure; text smaller than 8 pt (the
headings, gid "heading", aside).

find_overlaps(fig) draws the figure on its canvas and returns a list of dicts (kind, the two artists, where in pt).
Text is: the figure's texts and legends, and per axes its titles, axis labels, the tick labels inside the view
interval, its texts and its legend. A text is compared with what is drawn inside the frame only where the text is
inside the frame (the drawn things are clipped there). Bands (patches, filled polygons) are not points or lines and
are not compared; the arrows of unbounded interval ends are.
"""
import math

from matplotlib.collections import LineCollection, PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import Bbox

MIN_PT = 8.0
EPS_PT = 0.25  # bboxes that share less than this are not counted (touching edges)
HEADING = "heading"


def _name(t):
    return t.get_text().replace("\n", " ")[:40]


def _ticks(ax, axis, which):
    lo, hi = sorted(axis.get_view_interval())
    span = abs(hi - lo) or 1.0
    ticks = axis.get_major_ticks() if which == "major" else axis.get_minor_ticks()
    out = []
    for tick in ticks:
        loc = tick.get_loc()
        if loc is None or not (lo - 1e-9 * span <= loc <= hi + 1e-9 * span):
            continue
        for lab in (tick.label1, tick.label2):
            if lab.get_visible() and lab.get_text():
                out.append(lab)
    return out


def _axes_all(fig):
    out = []

    def walk(ax):
        out.append(ax)
        for c in getattr(ax, "child_axes", []):
            walk(c)
    for ax in fig.axes:
        walk(ax)
    seen, uniq = set(), []
    for ax in out:
        if id(ax) not in seen:
            seen.add(id(ax))
            uniq.append(ax)
    return uniq


def texts_of(fig):
    """[(text, axes or None)] of the visible, non-empty text of the figure."""
    out = []

    def add(t, ax):
        if t is not None and t.get_visible() and t.get_text().strip():
            out.append((t, ax))
    for t in fig.texts:
        add(t, None)
    for leg in fig.legends:
        if leg.get_visible():
            for t in leg.get_texts():
                add(t, None)
            add(leg.get_title(), None)
    for ax in _axes_all(fig):
        if not ax.get_visible():
            continue
        for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            add(t, ax)
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            add(axis.label, ax)
            add(axis.get_offset_text(), ax)
            for which in ("major", "minor"):
                for lab in _ticks(ax, axis, which):
                    add(lab, ax)
        for t in ax.texts:
            add(t, ax)
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                add(t, None)
            add(leg.get_title(), None)
    return out


def _overlap(a, b, eps):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w > eps and h > eps


def _intersection(a, b):
    x0, y0, x1, y1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
    return Bbox([[x0, y0], [x1, y1]]) if x1 > x0 and y1 > y0 else None


def drawn_shapes(ax, px):
    """[(label, kind, geometry)] of what is drawn inside the frame: ("path", display path) for lines and error bars,
    ("box", Bbox) for each marker."""
    out = []
    for line in ax.lines:
        if not line.get_visible():
            continue
        path = line.get_transform().transform_path(line.get_path())
        ls, lw = line.get_linestyle(), line.get_linewidth()
        if ls not in ("None", "none", "", " ") and lw > 0:
            out.append((f"line {line.get_label()}", "path", path))
        marker = line.get_marker()
        if marker not in (None, "None", "none", "", " ") and line.get_markersize() > 0:
            half = (line.get_markersize() / 2 + line.get_markeredgewidth() / 2) * px
            thin = line.get_markeredgewidth() / 2 * px  # "_" and "|" are a bar of the edge's width, not a square
            hx, hy = (half, thin) if marker == "_" else (thin, half) if marker == "|" else (half, half)
            for x, y in path.vertices:
                if math.isfinite(x) and math.isfinite(y):
                    out.append((f"marker {line.get_label()}", "box", Bbox([[x - hx, y - hy], [x + hx, y + hy]])))
    for coll in ax.collections:
        if not coll.get_visible():
            continue
        if isinstance(coll, LineCollection):
            tr = coll.get_transform()
            for p in coll.get_paths():
                out.append((f"bar {coll.get_label()}", "path", tr.transform_path(p)))
        elif isinstance(coll, PathCollection):
            offs = coll.get_offset_transform().transform(coll.get_offsets())
            sizes = coll.get_sizes()
            for i, (x, y) in enumerate(offs):
                s = sizes[i % len(sizes)] if len(sizes) else 0
                half = math.sqrt(s) / 2 * px
                out.append((f"point {coll.get_label()}", "box", Bbox([[x - half, y - half], [x + half, y + half]])))
    for patch in ax.patches:
        if patch.get_visible() and isinstance(patch, FancyArrowPatch):  # the arrow of an unbounded interval end
            out.append((f"arrow {patch.get_label()}", "path", patch.get_transform().transform_path(patch.get_path())))
    return out


def _hits(shape_kind, geom, box):
    if shape_kind == "box":
        return _overlap(geom, box, 0)
    return geom.intersects_bbox(box, filled=False)


def _pt(b, px):
    return [round(v / px, 2) for v in (b.x0, b.y0, b.x1, b.y1)]


def find_overlaps(fig, min_pt=MIN_PT):
    """The overlaps of sec. 8 (an empty list if there is none)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    eps = EPS_PT * px
    found = []
    texts = [(t, ax, t.get_window_extent(renderer=r)) for t, ax in texts_of(fig)]
    figbox = fig.bbox
    for t, ax, b in texts:
        if t.get_gid() != HEADING and t.get_fontsize() < min_pt - 1e-9:
            found.append(dict(kind="small text", a=_name(t), b=f"{t.get_fontsize():g} pt", at=_pt(b, px)))
        if b.x0 < figbox.x0 - eps or b.y0 < figbox.y0 - eps or b.x1 > figbox.x1 + eps or b.y1 > figbox.y1 + eps:
            found.append(dict(kind="outside the figure", a=_name(t), b="figure", at=_pt(b, px)))
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i][2], texts[j][2]
            if _overlap(a, b, eps):
                found.append(dict(kind="text and text", a=_name(texts[i][0]), b=_name(texts[j][0]),
                                  at=_pt(_intersection(a, b), px)))
    shapes = {id(ax): (ax, drawn_shapes(ax, px)) for ax in _axes_all(fig) if ax.get_visible()}
    for t, _, b in texts:
        for ax, items in shapes.values():
            inside = _intersection(b, ax.bbox)
            if inside is None or inside.width <= eps or inside.height <= eps:
                continue
            for label, kind, geom in items:
                if _hits(kind, geom, inside):
                    found.append(dict(kind="text and drawn", a=_name(t), b=label, at=_pt(inside, px)))
    for line in fig.lines:
        if not line.get_visible() or not isinstance(line, Line2D):
            continue
        path = line.get_transform().transform_path(line.get_path())
        for t, _, b in texts:
            if path.intersects_bbox(b, filled=False):
                found.append(dict(kind="text and separator", a=_name(t), b=line.get_label(), at=_pt(b, px)))
    return found
