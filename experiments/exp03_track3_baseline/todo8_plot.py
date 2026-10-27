"""exp03 TODO8: the figure of the results, steps K* to val loss 3.28 by batch with the per-batch tuned settings, next
to TODO3's curve before the tuning (spec 10-5 revision 3).

    python experiments/exp03_track3_baseline/todo8_plot.py [--kstar results/todo8_kstar.csv]
            [--border results/todo8_border.json] [--kstar3 results/todo3_kstar.csv] [--out figures/todo8_kstar.png]
        Mac, numpy and matplotlib (no torch). Writes the PNG and a PDF of the same name next to it.

Every number on the figure is read from the three result files: K* and its 95% interval from the rows of
todo8_kstar.csv (tuned) and todo3_kstar.csv (before the tuning) whose state is identified, the ratios r, their
intervals and above_0_6 from todo8_border.json's primary.r, the runs per batch from todo8_kstar.csv's n_points and the
date for the footnote from todo8_border.json. TODO3's ratios are not drawn. The only fixed values are the reference
batch (1x = 524,288 tokens), the ratio of perfect scaling (0.5) and the line of todo8.md (0.6), taken from
todo3_plot.py together with its colours and label style. The figure of the paper (figure A, with MuonH and
KL-SOAP-H) is TODO6's, not this one.
"""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from todo3_plot import (  # noqa: E402
    B_REF, BG, BLUE, GRID, INK, LABEL, LINE_SPAN, MUTED, ORANGE, R_IDEAL, R_WATCH, PlotError, batch_label,
    ratio_label,
)

KSTAR = HERE / "results" / "todo8_kstar.csv"
BORDER = HERE / "results" / "todo8_border.json"
KSTAR3 = HERE / "results" / "todo3_kstar.csv"
OUT = HERE / "figures" / "todo8_kstar.png"

GREY = "#a3a29d"  # the curve before the tuning (TODO3)
FOOT_PT = 6.5  # the footnote's size; spec 10-5 revision 3: two lines rather than smaller than this
# The text on the figure names no TODO and no record number (spec 10-5 revision 3, addendum 6); the source files are
# named in this module's docstring.
TITLE = ("MuonW: steps to val loss 3.28 by batch size, per-batch tuned settings (Dang et al.) vs. one setting for all "
         "batches")
TUNED = dict(color=BLUE, marker="o", ms=5, lw=1.6, capsize=3, zorder=3)
BEFORE = dict(color=GREY, marker="o", ms=5, mfc=BG, ls=":", lw=1.0, capsize=2, zorder=2.5)
# Spec 10-5 revision 3, addendum: the labels moved off the curve before the tuning, by batch b; the other labels keep
# todo3_plot.py's places ((8, 6) and (4, 10) in (a), (0, 20) in (b)).
BELOW = dict(LABEL, va="top")
A_VALUE_AT = {"1/4": dict(xytext=(-8, -6), ha="right", **BELOW)}
A_RATIO_AT = {"1/4": dict(xytext=(-4, -10), ha="right", **BELOW)}  # by the smaller batch of the pair
B_VALUE_AT = {"1/4": dict(xytext=(0, -12), ha="center", **BELOW), "1/2": dict(xytext=(0, -12), ha="center", **BELOW),
              "4": dict(xytext=(0, 24), ha="center", **LABEL)}


def load_kstar(path):
    """The identified points of a K* table, sorted by batch."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["state"] == "identified"]
    points = []
    for r in rows:
        b, tokens = Fraction(r["b"]), int(r["batch_tokens"])
        # the tick labels name the batch by b, so b and the token count must say the same batch
        if b * B_REF != tokens:
            raise PlotError(f"{path}: b {r['b']} and batch_tokens {tokens} disagree with 1x = {B_REF}")
        points.append(dict(b=r["b"], tokens=tokens, k=float(r["kstar_steps"]), lo=float(r["kstar_low_steps"]),
                           hi=float(r["kstar_high_steps"]), n=int(r["n_points"])))
    points.sort(key=lambda p: p["tokens"])
    if not any(p["tokens"] == B_REF for p in points):
        raise PlotError(f"{path}: no identified 1x row; the perfect-scaling line goes through 1x")
    return points


def load(kstar_path, border_path, kstar3_path):
    """(tuned points, ratios, border, points before the tuning), all from the three result files."""
    tuned = load_kstar(kstar_path)
    before = load_kstar(kstar3_path)
    border = json.loads(Path(border_path).read_text())
    primary = border.get("primary") or {}
    if primary.get("status") != "done":
        raise PlotError(f"{border_path}: primary.status {primary.get('status')!r}, not done")
    return tuned, ratios(primary, tuned), border, before


def ratios(primary, points):
    """(b, 2b, r, its interval spans 0.6) for each r of primary.r; both batches of a pair must be tuned points."""
    by_b = {p["b"]: p for p in points}
    out = []
    for e in primary["r"]:
        b = e["pair"].removeprefix("r(").removesuffix(")")
        two_b = str(Fraction(b) * 2)
        if b not in by_b or two_b not in by_b:
            raise PlotError(f"{e['pair']}: {b}x or {two_b}x is not an identified tuned point")
        if (e["r"] > R_WATCH) != e["above_0_6"]:
            raise PlotError(f"{e['pair']}: r {e['r']} and above_0_6 {e['above_0_6']} disagree")
        lo, hi = e["interval"]
        out.append((by_b[b], by_b[two_b], e["r"], lo <= R_WATCH <= hi))
    return out


def ratio_text(r, spans):
    """The label of a ratio, whether it is orange (above 0.6), and a dagger if its interval spans 0.6."""
    text, above = ratio_label(r)
    return text + ("†" if spans else ""), above


def runs_per_batch(points):
    n = sorted({p["n"] for p in points})
    return f"{n[0]} runs per batch" if len(n) == 1 else f"{n[0]} to {n[-1]} runs per batch"


def footnote(border, points):
    """The two sentences of the footnote (the first is the method, the second the reading)."""
    date = datetime.fromisoformat(border["generated_at"]).date().isoformat()
    first = ("K* from least squares of final val loss on ln K over runs of different length K "
             f"(tuned: {runs_per_batch(points)}; {date}).")
    second = "The settings changed as a set between the two curves, so the difference is not attributed to one setting."
    return first, second


def arrays(points):
    """batch tokens, K*, its interval's low and high ends, as arrays."""
    return tuple(np.array([p[key] for p in points], dtype=float) for key in ("tokens", "k", "lo", "hi"))


def draw(tuned, pairs, border, before):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    x, k, lo, hi = arrays(tuned)
    x3, k3, lo3, hi3 = arrays(before)
    k1 = next(p["k"] for p in tuned if p["tokens"] == B_REF)
    rc = {"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
          "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
          "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.6), dpi=150, layout="constrained")
        fig.suptitle(TITLE, x=0.01, ha="left", fontsize=12)

        line_x = np.array([x[0] / LINE_SPAN, x[-1] * LINE_SPAN])
        perfect, = ax.plot(line_x, k1 * B_REF / line_x, ls="--", lw=1.2, color=MUTED,
                           label="Perfect scaling (2× batch → ½ steps), through tuned 1×")
        before_a = ax.errorbar(x3, k3, yerr=[k3 - lo3, hi3 - k3],
                               label="Before: Track 3 public settings at every batch", **BEFORE)
        tuned_a = ax.errorbar(x, k, yerr=[k - lo, hi - k], label="After: per-batch tuned settings (Dang et al.)",
                              **TUNED)
        for p, xi, ki in zip(tuned, x, k):
            ax.annotate(f"{round(ki):,}", (xi, ki), textcoords="offset points", fontsize=9,
                        **A_VALUE_AT.get(p["b"], dict(xytext=(8, 6), **LABEL)))
        for p, q, r, spans in pairs:
            text, above = ratio_text(r, spans)
            ax.annotate(text, (math.sqrt(p["tokens"] * q["tokens"]), math.sqrt(p["k"] * q["k"])),
                        textcoords="offset points", fontsize=9, color=ORANGE if above else INK,
                        fontweight="bold" if above else "normal",
                        **A_RATIO_AT.get(p["b"], dict(xytext=(4, 10), ha="left", **LABEL)))
        ax.set_yscale("log")
        ax.set_yticks([1000, 2000, 4000, 8000, 16000])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel("Steps to reach val loss 3.28, K* (log scale)")
        ax.set_title("(a) Steps to val loss 3.28 and the ratio per batch doubling (tuned)", fontsize=11)
        ax.legend(handles=[tuned_a, before_a, perfect], loc="upper right", fontsize=9, frameon=False)
        ax.text(0.02, 0.03, f"×: ratio of tuned K* when the batch doubles; perfect scaling = ×{R_IDEAL:.2f}.\n"
                f"Orange: above ×{R_WATCH:.2f} (more than {R_WATCH / R_IDEAL - 1:.0%} above perfect scaling).\n"
                f"†: its 95% interval spans ×{R_WATCH:.2f} (not determined within error).\n"
                "Error bars: 95% CI.",
                transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom", ha="left", linespacing=1.5)

        gtok, gtok3 = x * k / 1e9, x3 * k3 / 1e9
        same = bx.axhline(B_REF * k1 / 1e9, ls="--", lw=1.2, color=MUTED, label="Same tokens as tuned 1×")
        before_b = bx.errorbar(x3, gtok3, yerr=[gtok3 - x3 * lo3 / 1e9, x3 * hi3 / 1e9 - gtok3],
                               label="Before (one setting for all), 95% CI", **BEFORE)
        tuned_b = bx.errorbar(x, gtok, yerr=[gtok - x * lo / 1e9, x * hi / 1e9 - gtok],
                              label="After (per-batch tuned), 95% CI", **TUNED)
        for p, xi, gi in zip(tuned, x, gtok):
            bx.annotate(f"{gi:.2f}B", (xi, gi), textcoords="offset points", fontsize=9,
                        **B_VALUE_AT.get(p["b"], dict(xytext=(0, 20), ha="center", **LABEL)))
        bx.set_ylim(0, 1.15 * float(max(np.max(x * hi), np.max(x3 * hi3)) / 1e9))
        bx.set_ylabel("Tokens to reach val loss 3.28 (billions)")
        bx.set_title("(b) Tokens to val loss 3.28 (fewer is more data-efficient)", fontsize=11)
        bx.legend(handles=[tuned_b, before_b, same], loc="lower right", fontsize=9, frameon=False)

        for a in (ax, bx):
            a.set_xscale("log", base=2)
            a.set_xticks(x, [batch_label(p) for p in tuned])
            a.xaxis.set_minor_locator(NullLocator())
            a.set_xlabel(f"Batch size (tokens per update; 1× = {B_REF:,})")
            a.grid(True, color=GRID, lw=0.8)
            a.set_axisbelow(True)
        bx.set_xlim(ax.get_xlim())
        # supxlabel, not fig.text, so that the layout keeps room for the line(s) below the axis labels. One line if
        # it fits the figure's width at FOOT_PT, else two, broken before the second sentence.
        first, second = footnote(border, tuned)
        foot = fig.supxlabel(f"{first} {second}", x=0.01, ha="left", fontsize=FOOT_PT, color=MUTED)
        if not fits(fig, foot):
            foot.set_text(f"{first}\n{second}")
    return fig


def fits(fig, text):
    """The text ends inside the figure (its left edge as placed, its right edge at most the figure's width)."""
    fig.canvas.draw()
    return text.get_window_extent().x1 <= fig.bbox.x1


def plot(kstar_path, border_path, kstar3_path, png):
    tuned, pairs, border, before = load(kstar_path, border_path, kstar3_path)
    fig = draw(tuned, pairs, border, before)
    png = Path(png)
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf = png.with_suffix(".pdf")
    import matplotlib.pyplot as plt
    fig.savefig(png)
    # no creation date, so the same inputs give the same PDF
    fig.savefig(pdf, metadata={"CreationDate": None})
    plt.close(fig)
    return png, pdf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kstar", default=KSTAR)
    ap.add_argument("--border", default=BORDER)
    ap.add_argument("--kstar3", default=KSTAR3)
    ap.add_argument("--out", default=OUT, help="the PNG; the PDF gets the same name")
    args = ap.parse_args(argv)
    try:
        for path in plot(args.kstar, args.border, args.kstar3, args.out):
            print(path)
    except PlotError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
