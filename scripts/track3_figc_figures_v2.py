"""exp03 TODO14 (Figure C), spec 16-6: Figure C drawn again after the results, in the form of the mentor's sample
figure ("C. Training Curves with Adaptive Batch Size"): one figure per level, the step axis only, both axes
logarithmic, constant batches dashed, the adaptive run solid red, the legend in a box inside the axes. It reads the
same bundle in use (spec 16-5 4-6) through the functions of track3_figc_figures.py, which it does not change, and it
runs on the Mac.

    track3_figc_figures_v2.py [--results DIR] [--out DIR]

--results defaults to experiments/exp03_track3_baseline/results/todo14_open, --out to
experiments/exp03_track3_baseline/figures. It writes todo14_figC_v2_b0929.{pdf,png}, todo14_figC_v2_b0975.{pdf,png}
and todo14_captions_v2.md (a bundle in use under fix<m>/ adds _fix<m> before _v2). Nothing is overwritten: if any of
the five files is there, nothing is written. The figures of spec 16-5 (the pre-registered form) are not touched.

Exit codes: 0 written; 2 refused (as track3_figc_figures.py, and a drawn value outside the fixed vertical range).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_figc_figures as base  # noqa: E402  (the data side of spec 16-5 sec. 9, used unchanged)

Refuse = base.Refuse
ONE_X = 524288
ORDER = ("q", "x1", "big", "bbar", "ramp", "adapt")  # drawing order; the adaptive run on top
STYLE = {
    "q": dict(color="#1f77b4", ls=(0, (6, 3)), lw=1.4),
    "x1": dict(color="#ff7f0e", ls=(0, (6, 3)), lw=1.4),
    "big": dict(color="#2ca02c", ls=(0, (6, 3)), lw=1.4),
    "bbar": dict(color="#9467bd", ls=(0, (6, 3)), lw=1.4),
    "ramp": dict(color="#7f7f7f", ls=(0, (5, 2, 1, 2)), lw=1.4),
    "adapt": dict(color="#d62728", ls="-", lw=1.8),
}
TITLE = "C. Training Curves with Adaptive Batch Size"
QUESTION = "Can adaptive batch size reduce total steps without hurting validation loss?"
X_LEFT = 100.0  # steps; a curve starts at its first evaluation after step 0, and not before X_LEFT
X_RIGHT_FACTOR = 1.06  # the right end is the level's mean S_A times this
Y_TOP = 5.7  # fixed after the results (presentation); every drawn value must lie below it
Y_TICKS = (3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0, 5.5)
X_TICKS = (100, 200, 500, 1000, 2000, 5000)
SIZE_IN = (6.5, 4.4)


def big_text(bundle, lv):
    b = bundle["figure_inputs"]["levels"][lv]["big_batch"]
    if b not in (2 * ONE_X, 4 * ONE_X):
        raise Refuse(f"level {lv}: the big batch {b} is neither 2x nor 4x")
    return f"{b // ONE_X}×"


def label(bundle, c, lv):
    return {"q": "Constant batch ($B$ = 1/4×)", "x1": "Constant batch ($B$ = 1×)",
            "big": f"Constant batch ($B$ = {big_text(bundle, lv)})",
            "bbar": "Constant batch ($B$ = A's mean batch)", "ramp": "Fixed doubling schedule",
            "adapt": "Adaptive batch (from noise estimates)"}[c]


def drawn(bundle, rg, lv):
    """Per condition: the tool's grid, mean and band (spec 16-5 J3), kept from the first evaluation after step 0
    (the latest over the condition's runs) and from X_LEFT."""
    out = {}
    for c in ORDER:
        ln = rg["lines"].get((c, lv))
        if ln is None:
            raise Refuse(f"level {lv}: no counted run of {c} to draw")
        runs = base.level_runs(bundle, lv, c)
        first = max(float(r["xs"][r["xs"] > 0][0]) for r in runs)
        m = ln["grid_s"] >= max(first, X_LEFT)
        d = dict(x=ln["grid_s"][m], mean=ln["mean_s"][m], lo=ln["lo_s"][m], hi=ln["hi_s"][m], n=ln["n"])
        if d["hi"].max() >= Y_TOP or d["lo"].min() <= rg["y_bottom"]:
            raise Refuse(f"level {lv}, {c}: a drawn value is outside ({rg['y_bottom']}, {Y_TOP})")
        out[c] = d
    return out


def setup_matplotlib():
    try:
        import matplotlib
    except ImportError:
        raise Refuse("matplotlib is not installed (this tool does not install it)") from None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",  # STIXGeneral ships with matplotlib
        "axes.linewidth": 0.6, "xtick.major.size": 3.0, "xtick.major.width": 0.6,
        "ytick.major.size": 3.0, "ytick.major.width": 0.6, "pdf.fonttype": 42,
    })
    return plt


def level_figure(plt, bundle, rg, lv):
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    x = bundle["figure_inputs"]["levels"][lv]
    S_bar, L_A = x["S_bar"], x["L_A"]
    fig = plt.figure(figsize=SIZE_IN)
    fig.add_artist(Rectangle((0, 0.835), 1, 0.165, transform=fig.transFigure, facecolor="#eef3ec", edgecolor="none",
                             zorder=-5))
    fig.text(0.02, 0.94, TITLE, fontsize=15, fontweight="bold", va="center")
    fig.text(0.02, 0.87, QUESTION, fontsize=10.5, ha="left", va="center")
    ax = fig.add_axes((0.105, 0.115, 0.875, 0.64))
    hs, labels = [], []
    for c, d in drawn(bundle, rg, lv).items():
        ax.fill_between(d["x"], d["lo"], d["hi"], color=STYLE[c]["color"], alpha=0.15, lw=0)
        h, = ax.plot(d["x"], d["mean"], **STYLE[c], zorder=3 if c == "adapt" else 2)
        hs.append(h)
        labels.append(label(bundle, c, lv))
    hs.append(ax.axhline(base.TARGET, color="black", lw=0.8, zorder=1))
    labels.append(f"Target {base.TARGET:.2f} (A's mean final loss: {L_A:.3f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(X_LEFT, S_bar * X_RIGHT_FACTOR)
    ax.set_ylim(rg["y_bottom"], Y_TOP)
    ax.yaxis.set_major_locator(FixedLocator(Y_TICKS))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:.1f}" for v in Y_TICKS]))
    ax.yaxis.set_minor_locator(NullLocator())
    xt = [v for v in X_TICKS if v <= S_bar * X_RIGHT_FACTOR]
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v:,}" for v in xt]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=9)
    ax.set_xlabel("Training step $t$", fontsize=11)
    ax.set_ylabel("Validation loss", fontsize=11)
    ax.set_title(f"MuonH, momentum $\\beta$ = {base.LEVEL_TEXT[lv].split('= ')[1]}", loc="left", fontsize=10)
    leg = ax.legend(hs, labels, loc="upper right", fontsize=8, frameon=True, fancybox=True, framealpha=1,
                    edgecolor="#bbbbbb", handlelength=2.8, borderpad=0.6, labelspacing=0.4,
                    title=f"1× = {ONE_X:,} tokens per step", title_fontsize=8)
    leg._legend_box.align = "left"
    return fig


def captions(bundle, path, rg, names):
    lines = [f"# Figure C, drawn again after the results (spec 16-6; bundle {path.parent.name}/{path.name})", ""]
    for lv, n in zip(base.LEVELS, names):
        x = bundle["figure_inputs"]["levels"][lv]
        d = drawn(bundle, rg, lv)
        counts = "; ".join(f"{label(bundle, c, lv).replace('$', '')} {d[c]['n']}" for c in ORDER)
        lines += [
            f"## {n}", "",
            f"Validation loss against training step for MuonH at momentum $\\beta$ = "
            f"{base.LEVEL_TEXT[lv].split('= ')[1]}. Lines: mean over the seeds run for each condition; shaded bands: "
            "lowest to highest seed. Seeds change only the initial weights (the data order is fixed), so the bands may "
            "understate run-to-run variation. Every run is "
            "planned to end, with its learning rate reaching zero, at the total steps $S_A$ of the adaptive run with "
            "the same seed; each run's step axis is rescaled so that it ends at the mean $S_A$ of the level, so every "
            "curve ends at the right edge. Adaptive batch (A): the batch starts at 1/4× and grows as the gradient-noise "
            "estimates indicate (up to 4×). Constant batch at A's mean batch: reads the same tokens as A in the same "
            "steps. Fixed doubling schedule: starts at 1/4× and doubles at preset points without estimates, reading "
            f"the same tokens as A. The constant batches 1/4×, 1× and {big_text(bundle, lv)} read fewer or more tokens "
            "than A in the same steps, so their final losses partly reflect the amount of text read. Only final "
            "losses are compared (the runs lower their learning rate on different clocks); the verdicts are in "
            "Table X. Curves start at the first evaluation after step 0. Drawn after the results; the pre-registered "
            "form (with the token axis) is in the appendix.", "",
            f"- Runs per condition: {counts}.",
            f"- Mean $S_A$: {x['S_bar']:.0f} steps; A's mean final loss $L_A$ = {x['L_A']:.5f}.",
            f"- Vertical axis: {rg['y_bottom']:.5f} (the lowest eval loss drawn in spec 16-5's Figure C minus 0.02) "
            f"to {Y_TOP} (fixed after the results). Horizontal axis: {X_LEFT:.0f} to {X_RIGHT_FACTOR} × mean $S_A$.",
            "",
        ]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    p.add_argument("--results", default=str(base.EXP / "results" / "todo14_open"))
    p.add_argument("--out", default=str(base.EXP / "figures"))
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        bundle, path, fix = base.bundle_in_use(a.results)
        tag = (f"_fix{fix}" if fix else "") + "_v2"
        names = [f"todo14_figC{tag}_b{lv}" for lv in base.LEVELS]
        out = Path(a.out)
        files = [out / f"{n}.{ext}" for n in names for ext in ("pdf", "png")] + [out / f"todo14_captions{tag}.md"]
        there = [str(f) for f in files if f.exists()]
        if there:
            raise Refuse(f"already there, nothing is overwritten: {', '.join(there)}")
        if base.drawn_levels(bundle) != list(base.LEVELS):
            raise Refuse("a level has no counted adaptive run; this form needs both levels")
        rg = base.ranges(bundle, base.MAIN_CONDS)
        text = captions(bundle, path, rg, names)
        plt = setup_matplotlib()
        figs = [level_figure(plt, bundle, rg, lv) for lv in base.LEVELS]
        out.mkdir(parents=True, exist_ok=True)
        for fig, n in zip(figs, names):
            for ext, kw in (("pdf", {}), ("png", dict(dpi=300))):
                with open(out / f"{n}.{ext}", "xb") as f:
                    fig.savefig(f, format=ext, bbox_inches="tight", **kw)
            plt.close(fig)
        with open(out / f"todo14_captions{tag}.md", "x") as f:
            f.write(text)
        base.say(f"figures v2: from {path}: " + ", ".join(f.name for f in files))
        return 0
    except Refuse as e:
        print(f"figc_figures_v2: refused: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
