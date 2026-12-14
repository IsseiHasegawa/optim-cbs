"""exp04 TODO4 revision 2 item 8: the one figure (todo/todo4.md "改定2で加えた決まり" 8), in the form of the mock-up
the user approved on 2026-12-13, with revision 3's layout (2026-12-14): the two texts of the predictions are in the
first row of the legend below the figure (in three lines when two do not fit the figure's width), and the data use the
top of the axes. Steps to the target against batch size (log2), the main fit's K* with its 95% interval (Fieller,
sigma 0.0013), the K* before the seed 2 runs (open), perfect scaling from the smallest batch with a K*, b* (black line,
grey band: its interval), the predicted critical batch sizes with (blue, solid) and without (orange, dashed) the
momentum correction with their ranges within the window (bands), the estimates themselves (triangles) and the x0
arrows. b*'s label is placed from a few candidate positions so that it
overlaps no other text, line, arrow or marker and stays inside the axes; every text stays inside the figure; what still
overlaps is returned (the check writes it into its outputs). matplotlib is imported here only.
"""
import itertools
import math

INK, SCALING = "#222222", "#666666"
BLUE, BLUE_BAND = "#0072B2", "#DEEBF5"
ORANGE, ORANGE_TEXT, ORANGE_BAND = "#D17A00", "#8F5300", "#F6ECDE"
BSTAR_BAND, BSTAR_ALPHA = "#8C8C8C", 0.3  # translucent: a band of a prediction under it stays visible
NOTE_PREDICTED = ("Predicted critical batch size = 4.03 × estimate, assuming per-step progress ∝ "
                  "(1 − √(estimate / batch))²")
NOTE_COORDINATE = ("The measured critical batch size b* is placed at the smaller batch of its pair, "
                   "so it can lie left of the visible bend of the points.")
TITLE = "MuonH (momentum 0.95): measured and predicted critical batch size"
BSTAR_TOP = 1.0  # revision 3: no label above the data, so the b* line runs to just below the data's top
DATA_TOPS = (0.9, 0.8, 0.7)  # the top of the data (axes fraction), lowered when b*'s label finds no free place
MAX_TRIES = 3000  # label placements tried before the best one found is taken (its overlaps are then reported)


def tokens(x):
    """Three significant digits with k or M: 42,040 -> 42k, 1,382,032 -> 1.38M."""
    x = float(x)
    for div, unit in ((1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            v = x / div
            text = f"{v:.3g}"
            return (text if "e" not in text else f"{v:.0f}") + unit
    return f"{x:.3g}"


def tick_text(x):
    return f"{x / 1048576:.0f}M" if x >= 1048576 else f"{round(x / 1000)}k"


def times(v):
    return f"{v:.3g}" if v >= 10 else f"{v:.2g}"


def side(g):
    return "above" if g > 0 else "below"


def gap_words(m, g):
    """The text after "predicted ...": the multiple of the measured value and the doublings, over b*'s values."""
    if m is None:
        return None
    k = m["kind"]
    if k == "value":
        return f"= {times(m['value'])}× measured ({abs(g['value']):.1f} doublings {side(g['value'])})"
    if k == "range":
        lo, hi = g["low"], g["high"]
        if lo > 0:
            dbl = f"{lo:.1f} to {hi:.1f} doublings above"
        elif hi < 0:
            dbl = f"{abs(hi):.1f} to {abs(lo):.1f} doublings below"
        else:
            dbl = f"from {abs(lo):.1f} doublings below to {hi:.1f} above"
        return f"= {times(m['low'])} to {times(m['high'])}× measured ({dbl})"
    v = g["value"]
    if k == "more_than":  # b* is below a coordinate: the multiple and the gap have lower bounds
        dbl = f"over {v:.1f} doublings above" if v >= 0 else f"at most {abs(v):.1f} doublings below, or above"
        return f"= over {times(m['value'])}× measured ({dbl})"
    dbl = f"over {abs(v):.1f} doublings below" if v <= 0 else f"at most {v:.1f} doublings above, or below"
    return f"= under {times(m['value'])}× measured ({dbl})"


def variants(text):
    """A label as written, then broken into more lines (narrower) at its natural breaks."""
    out = [text]
    first, _, rest = text.partition("\n")
    if rest and " (" in rest:
        out.append(first + "\n" + rest.replace(" (", "\n(", 1))
        if ": " in first:
            out.append(first.replace(": ", ":\n", 1) + "\n" + rest.replace(" (", "\n(", 1))
    if not rest:
        if " b* " in text:
            a, b = text.split(" b* ", 1)
            out.append(a + "\nb* " + b)
            words = a.split(" ")
            out.append(" ".join(words[:2]) + "\n" + " ".join(words[2:]) + "\nb* " + b)
        elif ": " in text:
            out.append(text.replace(": ", ":\n", 1))
    return out


def three_lines(text):
    """A two-line text of a prediction with its second line broken before "(" (revision 3); other texts as they are."""
    v = variants(text)
    return v[1] if "\n" in text and len(v) > 1 else text


def figure_data(res):
    """What the figure draws, from the check's result."""
    batches = sorted(int(b) for b in res["bstar"]["main"]["point"]["batches"])
    pts, bounds, opened, kvals = [], [], [], []
    for b in batches:
        x = res["batches"].get(str(b))
        if not x:
            continue
        w, f = x["with_seed2"], x["before_seed2"]
        if w["state"] == "identified" and w["kstar"]:
            iv = w["interval_0013"] or [w["kstar"], w["kstar"]]
            pts.append((b, w["kstar"], iv[0], iv[1]))
        elif w["state"] == "censored_above":
            bounds.append((b, x["kmax"], "up"))
        elif w["state"] == "censored_below":
            bounds.append((b, min(p["K"] for p in w["points"]), "down"))
        if w["n"] > f["n"] and f["state"] == "identified" and f["kstar"]:
            opened.append((b, f["kstar"]))
    kvals = [v for p in pts for v in p[1:]] + [k for _, k, _ in bounds] + [k for _, k in opened]
    kvals += [k * (1.6 if way == "up" else 1 / 1.6) for _, k, way in bounds]
    if pts:  # the ends of the perfect scaling line, so that the labels below it stay clear of it
        b0, k0 = pts[0][0], pts[0][1]
        kvals += [k0 * math.sqrt(2), k0 * b0 / max(p[0] for p in pts)]
    cmp_ = res["comparison"]
    return dict(points=pts, bounds=bounds, open=opened, kvalues=kvals, batches=batches,
                main=res["bstar"]["main"]["point"], interval=res["bstar"]["main"]["interval_0013"],
                x0=cmp_["x0"], estimates=cmp_["estimates"], predicted=cmp_["predicted"], within=cmp_["within"],
                gaps=cmp_["gaps"])


def x_limits(d):
    xs = list(d["batches"]) + [d["estimates"]["with_up"], d["estimates"]["without_up"],
                               d["predicted"]["with_up"], d["predicted"]["without_up"]]
    xs += [v for k in ("with_up", "without_up") for v in d["within"][k]]
    s = d["main"]["set"]
    xs += [s[k] for k in ("value", "low", "high") if isinstance(s.get(k), (int, float))]
    iv = d["interval"]
    if iv.get("status") == "ok":
        xs += [v for v in (iv["low"], iv["high"]) if isinstance(v, (int, float)) and 0 < v]
    return min(xs) / 1.5, max(xs) * 1.5


def y_limits(d, top=DATA_TOPS[0]):
    """The data between the axes fraction 0.25 and top, the rest for the labels, as in the mock-up."""
    ks = [k for k in d["kvalues"] if k and k > 0] or [1000.0]
    lo, hi = math.log10(min(ks)), math.log10(max(ks))
    span = max(hi - lo, 0.3)
    total = span / (top - 0.25)
    bottom = lo - 0.25 * total
    return 10 ** bottom, 10 ** (bottom + total)


def draw(res, path, dpi=300):
    """Draws the figure to path (PNG) and returns dict(problems=[...], placements={...}, texts, xlim, ylim): with the
    data up to the axes fraction 0.9 (revision 3), or lower when b*'s label finds no free place there."""
    import matplotlib.pyplot as plt
    best = None
    for top in DATA_TOPS:
        fig, out = attempt(res, dpi, top)
        if best is None or len(out["problems"]) < len(best[1]["problems"]):
            if best is not None:
                plt.close(best[0])
            best = (fig, out)
        else:
            plt.close(fig)
        if not out["problems"]:
            break
    fig, out = best
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return out


def attempt(res, dpi, top):
    """The figure with the data up to the axes fraction top: (the figure, its record)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    d = figure_data(res)
    fig = plt.figure(figsize=(9.2, 7.0), dpi=dpi)
    ax = fig.add_axes([0.11, 0.40, 0.80, 0.545])
    x0, x1 = x_limits(d)
    y0, y1 = y_limits(d, top)
    bstar_top = min(BSTAR_TOP, top - 0.04)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ticks = [2 ** e for e in range(int(math.ceil(math.log2(x0))), int(math.floor(math.log2(x1))) + 1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([tick_text(t) for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    yt = [m * 10 ** e for e in range(int(math.floor(math.log10(y0))), int(math.ceil(math.log10(y1))) + 1)
          for m in (1, 2, 5) if y0 <= m * 10 ** e <= y1]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Batch size (tokens per step)", fontsize=12)
    ax.set_ylabel("Steps to the target validation loss", fontsize=12)
    ax.set_title(TITLE, fontsize=12.5, loc="left")
    yfrac = lambda f: 10 ** (math.log10(y0) + f * (math.log10(y1) - math.log10(y0)))  # noqa: E731
    obstacles = []  # (x array, y array) in data coordinates: lines, arrows and markers the labels must avoid
    scaling = None

    def vline(x, top=1.0, **kw):
        ax.plot([x, x], [y0, yfrac(top)], **kw, zorder=3)
        obstacles.append(([x] * 60, [yfrac(top * i / 59) for i in range(60)]))

    # bands first (fills may lie under text)
    w = d["within"]
    ax.axvspan(w["with_up"][0], w["with_up"][1], color=BLUE_BAND, zorder=0, lw=0)
    ax.axvspan(w["without_up"][0], w["without_up"][1], color=ORANGE_BAND, zorder=0, lw=0)
    main, iv = d["main"], d["interval"]
    if iv.get("status") == "ok":
        lo = iv["low"] if isinstance(iv["low"], (int, float)) else x1  # "inf": above the range
        hi = iv["high"] if isinstance(iv["high"], (int, float)) else x1
        lo, hi = max(lo, x0), min(hi, x1)
        if hi > lo:  # an interval of 0 (every draw below the range) or of +inf has no band inside the axes
            ax.axvspan(lo, hi, color=BSTAR_BAND, alpha=BSTAR_ALPHA, zorder=1, lw=0)
    s = main["set"]
    if s["kind"] == "between":
        ax.axvspan(s["low"], s["high"], facecolor="none", edgecolor=INK, hatch="///", lw=0, zorder=1)

    # predicted lines, estimates and the x0 arrows
    p_w, p_n = d["predicted"]["with_up"], d["predicted"]["without_up"]
    vline(p_w, color=BLUE, lw=2.2)
    vline(p_n, color=ORANGE, lw=2.2, ls=(0, (5, 3)))
    ya, yl = yfrac(0.04), yfrac(0.075)
    texts_fixed = []
    for e, p, c, tc in ((d["estimates"]["with_up"], p_w, BLUE, BLUE),
                        (d["estimates"]["without_up"], p_n, ORANGE, ORANGE_TEXT)):
        ax.plot([e], [ya], marker="v", ms=11, color=c, ls="none", zorder=4)
        obstacles.append(([e], [ya]))
        a, b = e * 1.12, p / 1.05
        ax.annotate("", xy=(b, ya), xytext=(a, ya), arrowprops=dict(arrowstyle="->", color=c, lw=1.6), zorder=4)
        obstacles.append(([a * (b / a) ** (i / 39) for i in range(40)], [ya] * 40))
        texts_fixed.append(ax.text(math.sqrt(a * b), yl, f"×{d['x0']:.2f}", color=tc, fontsize=10.5,
                                   ha="center", va="bottom"))

    # K*: points, intervals, the line through them, bounds, the points before seed 2, perfect scaling
    if d["points"]:
        bs = [p[0] for p in d["points"]]
        ks = [p[1] for p in d["points"]]
        err = [[p[1] - p[2] for p in d["points"]], [p[3] - p[1] for p in d["points"]]]
        ax.errorbar(bs, ks, yerr=err, fmt="o-", color=INK, ms=8, lw=1.6, capsize=4, zorder=5)
        for b, k, lo_, hi_ in d["points"]:
            obstacles.append(([b] * 20, [lo_ * (hi_ / lo_) ** (i / 19) for i in range(20)]))
        for (ba, ka), (bb, kb) in zip(zip(bs, ks), zip(bs[1:], ks[1:])):
            obstacles.append(([ba * (bb / ba) ** (i / 39) for i in range(40)],
                              [ka * (kb / ka) ** (i / 39) for i in range(40)]))
        b0, k0 = d["points"][0][0], d["points"][0][1]
        scaling = [b0, k0]
        xs = [b0 / math.sqrt(2) * 2 ** (i / 20) for i in range(int(round(20 * (math.log2(max(bs) / b0) + 0.5))) + 1)]
        ax.plot(xs, [k0 * b0 / x for x in xs], ls=(0, (3, 2)), color=SCALING, lw=1.5, zorder=2)
        obstacles.append((xs, [k0 * b0 / x for x in xs]))
    for b, k, way in d["bounds"]:
        ax.plot([b], [k], marker="o", ms=8, color=INK, zorder=5)
        k2 = k * (1.6 if way == "up" else 1 / 1.6)
        ax.annotate("", xy=(b, k2), xytext=(b, k), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6), zorder=5)
        obstacles.append(([b] * 20, [k * (k2 / k) ** (i / 19) for i in range(20)]))
    for b, k in d["open"]:
        ax.plot([b], [k], marker="o", ms=14, mfc="none", mec=INK, mew=1.6, ls="none", zorder=6)
    for b, k, *_ in d["points"]:
        obstacles.append(([b], [k]))
    for b, k in d["open"]:
        obstacles.append(([b], [k]))

    # b*
    bx = None
    if s["kind"] == "value":
        bx = s["value"]
        vline(bx, top=bstar_top, color=INK, lw=2.2)
        btext = f"Measured critical batch size b* ≈ {tokens(bx)}"
    elif s["kind"] == "between":
        bx = s["high"]
        btext = f"Measured critical batch size b* between {tokens(s['low'])} and {tokens(s['high'])}"
    elif s["kind"] in ("upper", "lower"):
        bx = s["value"]
        vline(bx, top=bstar_top, color=INK, lw=2.2)
        far = bx / 1.5 if s["kind"] == "upper" else bx * 1.5
        yb = yfrac(0.30)
        ax.annotate("", xy=(far, yb), xytext=(bx, yb), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6), zorder=4)
        obstacles.append(([bx * (far / bx) ** (i / 19) for i in range(20)], [yb] * 20))
        btext = f"Measured critical batch size b* {'<' if s['kind'] == 'upper' else '>'} {tokens(bx)}"
    else:
        btext = "Measured critical batch size: not determined"
    if s["kind"] == "between":
        anchors = [(math.sqrt(s["low"] * s["high"]), "center"), (s["high"], "left"), (s["low"], "right")]
    elif bx:
        anchors = [(bx, "left"), (bx, "right")]
    else:
        anchors = [(math.sqrt(x0 * x1), "center")]
    gw, gn = d["gaps"]["with_up"], d["gaps"]["without_up"]
    wtext = f"With momentum correction: predicted {tokens(p_w)}"
    ntext = f"Without momentum correction: predicted {tokens(p_n)}"
    if gw["multiple"] is not None:
        wtext += "\n" + gap_words(gw["multiple"], gw["gap"])
        ntext += "\n" + gap_words(gn["multiple"], gn["gap"])

    # revision 3: the texts of the predictions are in the legend (below), so only b*'s label is placed in the axes
    labels = dict(bstar=ax.text(0, 0, btext, color=INK, fontsize=11.5, linespacing=1.25))
    keys = ("bstar",)
    cand = dict(
        bstar=[(x, f, h, t) for t in variants(btext) for f in (0.13, 0.20, 0.27, 0.34, 0.41, 0.48, 0.55, 0.725)
               for x, h in anchors])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def place(t, c):
        x, f, h, text = c
        off = {"left": 1.06, "right": 1 / 1.06, "center": 1.0}[h]
        t.set_position((x * off, yfrac(f)))
        t.set_ha(h)
        t.set_va("top" if f > 0.6 else "bottom")
        t.set_text(text)

    # depth first over the candidates in order of preference (the mock-up's places first): the first assignment with
    # nothing overlapping wins; a label is only tried where it is clear of the labels already placed
    state = dict(found=None, best=None, best_n=None, tries=0)

    def search(i, chosen):
        for c in cand[keys[i]]:
            if state["tries"] >= MAX_TRIES:
                return False
            state["tries"] += 1
            place(labels[keys[i]], c)
            n = len(problems_of(fig, ax, renderer, [labels[k] for k in keys[:i + 1]] + texts_fixed, obstacles))
            full = chosen + [c]
            if n == 0 and i == len(keys) - 1:
                state["found"] = full
                return True
            if n == 0 and search(i + 1, full):
                return True
            if n and (state["best_n"] is None or n < state["best_n"]):
                state["best"], state["best_n"] = full + [cand[k][0] for k in keys[i + 1:]], n
        return False

    best = state["found"] if search(0, []) else state["best"]
    for k, c in zip(keys, best):
        place(labels[k], c)

    handles = [Line2D([], [], color=INK, marker="o", ms=8, lw=1.6, label="Steps to target, 95% interval"),
               Line2D([], [], color=INK, marker="o", ms=11, mfc="none", mew=1.6, ls="none",
                      label="Without the seed-2 runs (reference)"),
               Line2D([], [], color=SCALING, ls=(0, (3, 2)), lw=1.5, label="Perfect scaling (same tokens)"),
               Line2D([], [], color="#777777", marker="v", ms=11, ls="none",
                      label=f"Estimate itself (before ×{d['x0']:.2f})"),
               Patch(color=BSTAR_BAND, alpha=BSTAR_ALPHA, label="95% interval of b*")]
    if s["kind"] == "between":
        handles.append(Patch(facecolor="none", edgecolor=INK, hatch="///", lw=0, label="b* between two coordinates"))
    if d["bounds"]:
        handles.append(Line2D([], [], color=INK, marker=r"$\uparrow$", ms=10, ls="none",
                              label="Steps to target is a bound"))
    # revision 3: the first row of the legend is the two predictions, each a band with its line over it
    def predicted_row(texts):
        leg = fig.legend(
            handles=[(Patch(color=BLUE_BAND), Line2D([], [], color=BLUE, lw=2.2)),
                     (Patch(color=ORANGE_BAND), Line2D([], [], color=ORANGE, lw=2.2, ls=(0, (5, 3))))],
            labels=texts, loc="upper center", bbox_to_anchor=(0.5, 0.300), ncol=2, frameon=False,
            fontsize=10.5, handlelength=2.6, columnspacing=2.4)
        for t, c in zip(leg.get_texts(), (BLUE, ORANGE_TEXT)):
            t.set_color(c)
        return leg

    predicted = predicted_row([wtext, ntext])
    fig.canvas.draw()
    fb, rd = fig.bbox, fig.canvas.get_renderer()
    if any(bb.x0 < fb.x0 or bb.x1 > fb.x1 for bb in (t.get_window_extent(rd) for t in predicted.get_texts())):
        # revision 3 (the user's decision): a row wider than the figure has both texts in three lines, broken before
        # "(" as the labels in the axes were before
        predicted.remove()
        predicted = predicted_row([three_lines(wtext), three_lines(ntext)])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.180), ncol=3, frameon=False,
               fontsize=10.5, handlelength=2.2, columnspacing=1.6)
    fig.text(0.5, 0.050, NOTE_PREDICTED, ha="center", va="bottom", fontsize=9.5, color="#666666")
    fig.text(0.5, 0.020, NOTE_COORDINATE, ha="center", va="bottom", fontsize=9.5, color="#666666")
    fig.canvas.draw()
    problems = problems_of(fig, ax, fig.canvas.get_renderer(), list(labels.values()) + texts_fixed, obstacles,
                           everything=True)
    texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text()]
    return fig, dict(problems=problems, data_top=top, texts=texts, xlim=[x0, x1], ylim=[y0, y1], scaling_from=scaling,
                     placements={k: dict(x=c[0], height=c[1], side=c[2], lines=c[3].count("\n") + 1)
                                 for k, c in zip(keys, best)})


def problems_of(fig, ax, renderer, axes_texts, obstacles, everything=False):
    """Overlaps among the texts, of the axes' texts with the lines, arrows and markers, the axes' texts outside the
    axes, and (everything) any text outside the figure or over another text (tick labels, legend, notes)."""
    import matplotlib
    pad = 2.0
    out = []
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in axes_texts]
    ab = ax.get_window_extent(renderer)
    for name, bb in boxes:
        if bb.x0 < ab.x0 - 0.5 or bb.x1 > ab.x1 + 0.5 or bb.y0 < ab.y0 - 0.5 or bb.y1 > ab.y1 + 0.5:
            out.append(f"outside the axes: {name!r}")
    for (n1, b1), (n2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            out.append(f"text over text: {n1!r} and {n2!r}")
    for name, bb in boxes:
        for xs, ys in obstacles:
            pts = ax.transData.transform(list(zip(xs, ys)))
            if any(bb.x0 - pad <= px <= bb.x1 + pad and bb.y0 - pad <= py <= bb.y1 + pad for px, py in pts):
                out.append(f"text over a line or marker: {name!r}")
                break
    if everything:
        fb = fig.bbox
        allt = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_visible()]
        ext = [(t.get_text(), t.get_window_extent(renderer)) for t in allt]
        for name, bb in ext:
            if bb.x0 < fb.x0 or bb.x1 > fb.x1 or bb.y0 < fb.y0 or bb.y1 > fb.y1:
                out.append(f"outside the figure: {name!r}")
        for (n1, b1), (n2, b2) in itertools.combinations(ext, 2):
            if b1.overlaps(b2):
                out.append(f"text over text: {n1!r} and {n2!r}")
    return sorted(set(out))
