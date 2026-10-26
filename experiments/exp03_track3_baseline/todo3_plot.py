"""exp03 TODO3: the figure of the results, steps K* to val loss 3.28 by batch (spec 10-3 revision 3).

    python experiments/exp03_track3_baseline/todo3_plot.py [--kstar results/todo3_kstar.csv]
            [--border results/todo3_border.json] [--out figures/todo3_kstar.png]
        Mac, numpy and matplotlib (no torch). Writes the PNG and a PDF of the same name next to it.

Every number on the figure is read from the two result files: K* and its 95% interval from the rows of
todo3_kstar.csv whose state is identified, the ratios r from todo3_border.json's r, and the chi^2, its dof and the
date for the footnote from todo3_border.json. The only fixed values are the reference batch (1x = 524,288 tokens),
the ratio of perfect scaling (0.5) and the line of todo3.md (0.6). The figure of the paper (figure A, with MuonH and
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
KSTAR = HERE / "results" / "todo3_kstar.csv"
BORDER = HERE / "results" / "todo3_border.json"
OUT = HERE / "figures" / "todo3_kstar.png"

B_REF = 524288  # 1x: the #36 public batch, tokens per update
R_IDEAL = 0.5  # perfect scaling: twice the batch, half the steps
R_WATCH = 0.6  # todo3.md: the ratio per doubling to look at
LINE_SPAN = 1.4  # the perfect-scaling line runs from the smallest batch / 1.4 to the largest x 1.4

BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
# The offsets count from the bottom of the text. The background box hides the grid lines behind a label; the label
# sits between the grid (zorder 0.5) and the data lines (2 and up), so the box never hides a data line.
LABEL = dict(va="bottom", zorder=1.5, bbox=dict(boxstyle="square,pad=0.15", fc=BG, ec="none"))
TITLE = ("MuonW (Track 3 record #36, public settings; only batch size and run length changed): "
         "steps to val loss 3.28 by batch size")


class PlotError(Exception):
    pass


def load(kstar_path, border_path):
    """The identified points (sorted by batch), the ratios and the border, all from the two result files."""
    with open(kstar_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["state"] == "identified"]
    points = []
    for r in rows:
        b, tokens = Fraction(r["b"]), int(r["batch_tokens"])
        # the tick labels name the batch by b, so b and the token count must say the same batch
        if b * B_REF != tokens:
            raise PlotError(f"{kstar_path}: b {r['b']} and batch_tokens {tokens} disagree with 1x = {B_REF}")
        points.append(dict(b=r["b"], tokens=tokens, k=float(r["kstar_steps"]), lo=float(r["kstar_low_steps"]),
                           hi=float(r["kstar_high_steps"])))
    points.sort(key=lambda p: p["tokens"])
    if not any(p["tokens"] == B_REF for p in points):
        raise PlotError(f"{kstar_path}: no identified 1x row; the perfect-scaling line goes through 1x")
    border = json.loads(Path(border_path).read_text())
    # the footnote says the form did not summarize the curve, which holds only for this status
    if border.get("status") != "not_summarized":
        raise PlotError(f"{border_path}: status {border.get('status')!r}, the footnote is written for not_summarized")
    return points, ratios(border, points), border


def ratios(border, points):
    """(b, 2b, r) for each r of todo3_border.json; both batches of a pair must be points of the figure."""
    by_b = {p["b"]: p for p in points}
    out = []
    for e in border["r"]:
        b = e["pair"].removeprefix("r(").removesuffix(")")
        two_b = str(Fraction(b) * 2)
        if b not in by_b or two_b not in by_b:
            raise PlotError(f"{e['pair']}: {b}x or {two_b}x is not an identified point")
        if (e["r"] > R_WATCH) != e["above_0_6"]:
            raise PlotError(f"{e['pair']}: r {e['r']} and above_0_6 {e['above_0_6']} disagree")
        out.append((by_b[b], by_b[two_b], e["r"]))
    return out


def ratio_label(r):
    return f"×{r:.2f}", r > R_WATCH


def batch_label(p):
    return f"{p['b']}×\n{p['tokens'] / 1e6:.2f}M"


def footnote(border):
    date = datetime.fromisoformat(border["generated_at"]).date().isoformat()
    return (f"Data: results/todo3_kstar.csv, todo3_border.json (exp03 TODO3, {date}). K* from least squares of final "
            "val loss on ln K over runs of different length K. The form S(B) = S∞(1 + Bcrit/B) did not summarize "
            f"the curve (χ² = {border['chi2']:.1f}, {border['dof']} dof, p < 0.05).")


def draw(points, pairs, border):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    x = np.array([p["tokens"] for p in points], dtype=float)
    k = np.array([p["k"] for p in points])
    lo, hi = np.array([p["lo"] for p in points]), np.array([p["hi"] for p in points])
    k1 = next(p["k"] for p in points if p["tokens"] == B_REF)
    rc = {"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
          "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
          "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.6), dpi=150, layout="constrained")
        fig.suptitle(TITLE, x=0.01, ha="left", fontsize=12)

        line_x = np.array([x[0] / LINE_SPAN, x[-1] * LINE_SPAN])
        ax.plot(line_x, k1 * B_REF / line_x, ls="--", lw=1.2, color=MUTED,
                label="Perfect scaling (2× batch → ½ steps), through 1×")
        ax.errorbar(x, k, yerr=[k - lo, hi - k], color=BLUE, marker="o", ms=5, lw=1.6, capsize=3,
                    label="Measured K* (95% CI)", zorder=3)
        for xi, ki in zip(x, k):
            ax.annotate(f"{round(ki):,}", (xi, ki), xytext=(8, 6), textcoords="offset points", fontsize=9, **LABEL)
        for p, q, r in pairs:
            text, above = ratio_label(r)
            ax.annotate(text, (math.sqrt(p["tokens"] * q["tokens"]), math.sqrt(p["k"] * q["k"])), xytext=(4, 10),
                        textcoords="offset points", ha="left", fontsize=9, color=ORANGE if above else INK,
                        fontweight="bold" if above else "normal", **LABEL)
        ax.set_yscale("log")
        ax.set_yticks([1000, 2000, 4000, 8000, 16000])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel("Steps to reach val loss 3.28, K* (log scale)")
        ax.set_title("(a) Steps to val loss 3.28 and the ratio per batch doubling", fontsize=11)
        ax.legend(loc="upper right", fontsize=9, frameon=False)
        ax.text(0.02, 0.03, f"×: ratio of K* when the batch doubles; perfect scaling = ×{R_IDEAL:.2f}.\n"
                f"Orange: above ×{R_WATCH:.2f} (more than {R_WATCH / R_IDEAL - 1:.0%} above perfect scaling).",
                transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom", ha="left", linespacing=1.5)

        gtok = x * k / 1e9
        bx.axhline(B_REF * k1 / 1e9, ls="--", lw=1.2, color=MUTED, label="Same tokens as 1×")
        bx.errorbar(x, gtok, yerr=[gtok - x * lo / 1e9, x * hi / 1e9 - gtok], color=BLUE, marker="o", ms=5,
                    lw=1.6, capsize=3, label="Measured (K* × batch, 95% CI)", zorder=3)
        for xi, gi in zip(x, gtok):
            bx.annotate(f"{gi:.2f}B", (xi, gi), xytext=(0, 20), textcoords="offset points", ha="center", fontsize=9,
                        **LABEL)
        bx.set_ylim(0, 1.15 * float(np.max(x * hi / 1e9)))
        bx.set_ylabel("Tokens to reach val loss 3.28 (billions)")
        bx.set_title("(b) Tokens to val loss 3.28 (fewer is more data-efficient)", fontsize=11)
        bx.legend(loc="lower right", fontsize=9, frameon=False)

        for a in (ax, bx):
            a.set_xscale("log", base=2)
            a.set_xticks(x, [batch_label(p) for p in points])
            a.xaxis.set_minor_locator(NullLocator())
            a.set_xlabel(f"Batch size (tokens per update; 1× = {B_REF:,})")
            a.grid(True, color=GRID, lw=0.8)
            a.set_axisbelow(True)
        bx.set_xlim(ax.get_xlim())
        # supxlabel, not fig.text, so that the layout keeps room for the line below the axis labels; 6.5 pt is the
        # largest size at which the one line fits the 12.5 inch width
        fig.supxlabel(footnote(border), x=0.01, ha="left", fontsize=6.5, color=MUTED)
    return fig


def plot(kstar_path, border_path, png):
    points, pairs, border = load(kstar_path, border_path)
    fig = draw(points, pairs, border)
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
    ap.add_argument("--out", default=OUT, help="the PNG; the PDF gets the same name")
    args = ap.parse_args(argv)
    try:
        for path in plot(args.kstar, args.border, args.out):
            print(path)
    except PlotError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
