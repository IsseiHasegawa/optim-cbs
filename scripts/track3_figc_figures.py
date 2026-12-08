"""exp03 TODO14 (Figure C), spec 16-5 sec. 9: Figure C, the replay figure (F-7), the data-order figure (F-8) and
their captions from the bundle in use (4-6) of results/todo14_open/. It runs on the Mac and reads the bundle only,
never a record of Anvil.

    track3_figc_figures.py [--results DIR] [--out DIR] [--suffix _v2]

--results defaults to experiments/exp03_track3_baseline/results/todo14_open, --out to
experiments/exp03_track3_baseline/figures. The bundle in use is fix<m>/figc_bundle.json of the highest m when a
folder fix<m>/ is there, else figc_bundle.json; the names then get _fix<m> (C2-9), and --suffix after it. Nothing is
overwritten: if any of the seven files is there, nothing is written.

Exit codes: 0 written; 2 refused (no bundle in use, a file already there, a run that does not end where it must,
matplotlib missing; nothing is written).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
LEVELS = ("0929", "0975")
LEVEL_TEXT = {"0929": "β = 0.929", "0975": "β = 0.975"}
MAIN_CONDS = ("adapt", "q", "x1", "big", "bbar", "ramp")  # F-1
REPLAY_CONDS = ("adapt", "replay", "bbar")  # F-7
STAGE2 = ("q", "x1", "big")  # their token axis is rescaled; the others read T (J1)
LABEL = {"adapt": "Adaptive (A)", "q": "Constant 1/4×", "x1": "Constant 1×", "big": "Constant big",
         "bbar": "Constant b̄", "ramp": "Simple ramp", "replay": "Replay (adaptive batches, b̄'s LR)"}
COLOR = {"adapt": "#1f4e9c", "q": "#c0392b", "x1": "#e67e22", "big": "#8e44ad", "bbar": "#16a085",
         "ramp": "#7f8c8d", "replay": "#b8860b"}
F8 = ((4, 9, "A vs b̄"), (7, 10, "Replay vs b̄"), (8, 11, "A vs Replay"))
NAMES = ("todo14_figC", "todo14_figS_replay", "todo14_figS_dataorder")
WIDTH_IN = 6.5  # J8
TARGET = 3.28
N_GRID = 2001


class Refuse(Exception):
    pass


def say(text=""):
    print(text, flush=True)


# ----------------------------------------------------------------------------- the bundle in use (4-6)

def bundle_in_use(results):
    results = Path(results)
    fixes = sorted(int(m[1]) for p in results.glob("fix*") if p.is_dir() and
                   (m := re.fullmatch(r"fix([1-9][0-9]*)", p.name)))
    if fixes:
        n = fixes[-1]
        path = results / f"fix{n}" / "figc_bundle.json"
    else:
        n, path = None, results / "figc_bundle.json"
    if not path.exists():
        raise Refuse(f"the bundle in use {path} is not there (a fix<m>/ that was not finished is not passed over)")
    try:
        return json.loads(path.read_text()), path, n
    except (OSError, ValueError):
        raise Refuse(f"{path} cannot be read") from None


# ----------------------------------------------------------------------------- the curves (J1 .. J6)

def level_runs(bundle, lv, cond):
    """The counted runs of the main data order of a condition at a level (J6), each rescaled: x_step = (k / steps) *
    S_bar (J2, in this order); x_token = ((k / steps) * S_bar) * B for q, x1 and big, the tokens read otherwise (J1)."""
    S_bar = bundle["figure_inputs"]["levels"][lv]["S_bar"]
    out = []
    for unit in bundle["figure_inputs"]["conditions"][f"{lv}|{cond}"]["units"]:
        r = bundle["runs"][unit]
        steps, ev = r["steps"], r["evals"]
        if not isinstance(steps, int) or not ev or ev[-1][0] != steps:
            raise Refuse(f"{unit}: its last eval is not at its steps")
        xs = [(k / steps) * S_bar for k, _, _ in ev]
        if cond in STAGE2:
            B = r["batch_tokens"]
            if any(t != k * B for k, t, _ in ev):
                raise Refuse(f"{unit}: an eval row's tokens are not step x B")
            xt = [((k / steps) * S_bar) * B for k, _, _ in ev]
        else:
            xt = [float(t) for _, t, _ in ev]
        out.append(dict(unit=unit, xs=np.array(xs), xt=np.array(xt), y=np.array([v for _, _, v in ev]),
                        final=r["final_val_loss"]))
    return out


def drawn_levels(bundle):
    """E7: a level whose S_bar is null (no counted A of the main order) is not drawn."""
    return [lv for lv in LEVELS if bundle["figure_inputs"]["levels"][lv]["S_bar"] is not None]


def token_end(bundle, lv, cond):
    x = bundle["figure_inputs"]["levels"][lv]
    if cond in STAGE2:
        B = {"q": 131072, "x1": 524288, "big": x["big_batch"]}[cond]
        return x["S_bar"] * B
    return float(x["T"])


def ranges(bundle, conds):
    """J3 .. J5 and E11: the grids' lines, the vertical range of the four panels and each level's token range."""
    levels = drawn_levels(bundle)
    curves = {(c, lv): level_runs(bundle, lv, c) for c in conds for lv in levels}
    tenth = {}
    for (c, lv), runs in curves.items():
        if runs:
            S_bar = bundle["figure_inputs"]["levels"][lv]["S_bar"]
            vals = [float(np.interp(0.1 * S_bar, r["xs"], r["y"])) for r in runs]
            tenth[f"{c}|{lv}"] = math.fsum(vals) / len(vals)
    if not tenth:
        raise Refuse("no counted run to draw")
    y_top = max(tenth.values())
    y_bottom = min(float(v) for runs in curves.values() for r in runs for v in r["y"]) - 0.02
    per, token_range, lines = {}, {}, {}
    for lv in levels:
        S_bar = bundle["figure_inputs"]["levels"][lv]["S_bar"]
        firsts, ends, starts = [], [], []
        for c in conds:
            runs = curves[(c, lv)]
            if not runs:
                continue
            end = token_end(bundle, lv, c)
            if any(r["xt"][-1] != end for r in runs) or any(r["xs"][-1] != S_bar for r in runs):
                raise Refuse(f"a run of {c} at level {lv} does not end at S_bar (or its token end)")
            start = max(float(r["xt"][r["xt"] > 0][0]) for r in runs)
            grid_t = np.geomspace(start, end, N_GRID)
            ys_t = [np.interp(grid_t, r["xt"], r["y"]) for r in runs]
            mean_t = np.mean(ys_t, axis=0)
            below = np.nonzero(mean_t < y_top)[0]
            fb = float(grid_t[below[0]]) if below.size else None
            grid_s = np.linspace(0, S_bar, N_GRID)
            ys_s = [np.interp(grid_s, r["xs"], r["y"]) for r in runs]
            lines[(c, lv)] = dict(grid_s=grid_s, mean_s=np.mean(ys_s, axis=0), lo_s=np.min(ys_s, axis=0),
                                  hi_s=np.max(ys_s, axis=0), grid_t=grid_t, mean_t=mean_t,
                                  lo_t=np.min(ys_t, axis=0), hi_t=np.max(ys_t, axis=0), end=end,
                                  end_mean=math.fsum(r["final"] for r in runs) / len(runs), n=len(runs))
            per[f"{lv}|{c}"] = dict(start=start, end=end, first_below=fb, mean_at_end=float(mean_t[-1]))
            starts.append(start)
            ends.append(end)
            if fb is not None:
                firsts.append(fb)
        if ends:
            token_range[lv] = [(min(firsts) if firsts else min(starts)) * 0.8, max(ends) * 1.25]
    return dict(y_top=y_top, y_bottom=y_bottom, mean_at_tenth=tenth, per_condition=per, token_range=token_range,
                lines=lines, levels=levels)


# ----------------------------------------------------------------------------- drawing

def setup_matplotlib():
    try:
        import matplotlib
    except ImportError:
        raise Refuse("matplotlib is not installed (this tool does not install it)") from None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = ["DejaVu Sans"] + [n for n in ("Hiragino Sans", "Hiragino Kaku Gothic ProN",
                                                               "Arial Unicode MS", "Noto Sans CJK JP") if n in have]
    plt.rcParams["pdf.fonttype"] = 42
    return plt


def not_run_note(bundle, lv, c):
    out = bundle["figure_inputs"]["conditions"][f"{lv}|{c}"]["left_out"]
    reasons = sorted({o["reason"] or o["class"] for o in out})
    return "、".join(reasons) if reasons else "理由の記録なし"


def curves_figure(plt, bundle, conds, rg, letters=True):
    rows = LEVELS
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 6.2), squeeze=False)
    handles = {}
    for i, lv in enumerate(rows):
        ax_s, ax_t = axes[i][0], axes[i][1]
        if lv not in rg["levels"]:
            for ax in (ax_s, ax_t):
                ax.text(0.5, 0.5, "not drawn: no counted adaptive run", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
                ax.set_axis_off()
            continue
        x = bundle["figure_inputs"]["levels"][lv]
        for c in conds:
            ln = rg["lines"].get((c, lv))
            if ln is None:
                continue
            h, = ax_s.plot(ln["grid_s"], ln["mean_s"], color=COLOR[c], lw=1.1)
            ax_s.fill_between(ln["grid_s"], ln["lo_s"], ln["hi_s"], color=COLOR[c], alpha=0.2, lw=0)
            ax_t.plot(ln["grid_t"], ln["mean_t"], color=COLOR[c], lw=1.1)
            ax_t.fill_between(ln["grid_t"], ln["lo_t"], ln["hi_t"], color=COLOR[c], alpha=0.2, lw=0)
            ax_t.plot([ln["end"]], [ln["end_mean"]], marker="o", ms=3.5, color=COLOR[c])
            handles.setdefault(c, h)
        for ax in (ax_s, ax_t):
            ax.axhline(TARGET, color="black", lw=0.8, ls="-")
            if x["L_A"] is not None:
                ax.axhline(x["L_A"], color="black", lw=0.8, ls=":")
            ax.set_ylim(rg["y_bottom"], rg["y_top"])
            ax.tick_params(labelsize=7)
        ax_s.set_xlim(0, x["S_bar"])
        ax_t.set_xscale("log")
        ax_t.set_xlim(*rg["token_range"][lv])
        ax_s.set_ylabel(f"val loss ({LEVEL_TEXT[lv]})", fontsize=8)
        if letters:
            ax_s.set_title(f"({'ac'[i]})", fontsize=8, loc="left")
            ax_t.set_title(f"({'bd'[i]})", fontsize=8, loc="left")
    axes[1][0].set_xlabel("step (rescaled to the mean $S_A$)", fontsize=8)
    axes[1][1].set_xlabel("tokens read", fontsize=8)
    labels, hs = [], []
    for c in conds:
        if c in handles:
            hs.append(handles[c])
            labels.append(LABEL[c])
        else:
            hs.append(plt.Line2D([], [], color=COLOR[c], lw=1.1))
            notes = "；".join(f"{lv} {not_run_note(bundle, lv, c)}" for lv in LEVELS)
            labels.append(f"{LABEL[c]}（走らせなかった：{notes}）")
    hs += [plt.Line2D([], [], color="black", lw=0.8), plt.Line2D([], [], color="black", lw=0.8, ls=":")]
    labels += ["target 3.28", "$L_A$"]
    fig.legend(hs, labels, loc="upper center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def dataorder_figure(plt, bundle):
    """F-8 (J7, C6): the pairs' d(s) of 4, 7, 8 (filled circles) and 9, 10, 11 (open squares), the mean and the
    thresholds where n' >= 2; diverged and missing pairs are written below, not drawn."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.0), squeeze=False)
    f8 = bundle["figure_inputs"]["appendix_f8"]
    for j, lv in enumerate(LEVELS):
        ax = axes[0][j]
        ax.axhline(0.0, color="0.75", lw=0.6)
        for pos, (m, s, _) in enumerate(F8):
            for no, off, marker, face in ((m, -0.13, "o", "black"), (s, 0.13, "s", "white")):
                r = f8[f"{no}|{lv}"]
                xc = pos + off
                if r["d"]:
                    ax.scatter([xc] * len(r["d"]), r["d"], marker=marker, s=14, facecolors=face,
                               edgecolors="black", linewidths=0.7, zorder=3)
                if r["n"] >= 2:
                    ax.hlines(r["dbar"], xc - 0.09, xc + 0.09, color="black", lw=2.0)
                    ax.hlines([r["thr"], -r["thr"]], xc - 0.07, xc + 0.07, color="black", lw=0.8, ls=":")
                note = [t for t, k in ((f"発散{r['n_diverged']}組", r["n_diverged"]), (f"欠け{r['n_missing']}",
                                                                                   r["n_missing"])) if k]
                if note:
                    ax.text(xc, -0.08, "\n".join(note), transform=ax.get_xaxis_transform(), ha="center", va="top",
                            fontsize=6)
        ax.set_xticks(range(len(F8)))
        ax.set_xticklabels([t for _, _, t in F8], fontsize=7)
        ax.set_xlim(-0.6, len(F8) - 0.4)
        ax.set_title(LEVEL_TEXT[lv], fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("$d = L_Y - L_X$ (final loss)", fontsize=8)
    fig.legend([plt.Line2D([], [], marker="o", ls="", color="black", ms=4),
                plt.Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor="black", ms=4)],
               ["Main data order", "Shifted data order"], loc="upper center", ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    return fig


# ----------------------------------------------------------------------------- the captions (J9)

def counts_text(bundle, conds, rg):
    parts = []
    for c in conds:
        ns = [str(rg["lines"][(c, lv)]["n"]) if (c, lv) in rg["lines"] else "0" for lv in LEVELS]
        parts.append(f"{LABEL[c]} {'/'.join(ns)}")
    return "; ".join(parts)


def left_out_text(bundle, conds):
    out = []
    for lv in LEVELS:
        for c in conds:
            for o in bundle["figure_inputs"]["conditions"][f"{lv}|{c}"]["left_out"]:
                out.append(f"{o['unit']} ({o['class']}{', ' + o['reason'] if o['reason'] else ''})")
    return "; ".join(out) if out else "none"


def captions(bundle, path, rg_c, rg_r, names):
    not_drawn = [lv for lv in LEVELS if lv not in rg_c["levels"]]
    nd = (" Level(s) " + ", ".join(not_drawn) + " are not drawn: no adaptive run of the main data order was counted."
          if not_drawn else "")
    figc = (
        "Lines: mean over the seeds run for each condition (n in Table X); shaded bands: lowest to highest seed. "
        "The step (and token) axis of each run is rescaled so that every run ends at the mean $S_A$ of its level; "
        "$S_A$ per seed is in Table X. Seeds change only the initial weights (the data order is fixed), so the bands "
        "may understate run-to-run variation. Every run is planned to end, with its learning rate reaching zero, at "
        "the total steps $S_A$ of the adaptive run with the same seed. The adaptive run and the simple ramp decay "
        "their learning rate with the fraction of tokens read and the constant-batch runs with the fraction of steps, "
        "so only final losses are compared. Solid line: target 3.28; dotted line: mean final loss of the adaptive "
        "run, $L_A$. Losses above the highest mean loss at 10% of $S_A$ are cut. Markers in (b) and (d): mean end "
        "point of each run. Final losses, seed spreads and the comparison verdicts are in Table X. The replay control "
        "(the adaptive run's batches with $\\bar b$'s learning rate and betas) is in Table X and Fig. S?; the "
        "comparisons of the shifted data order are in Fig. S?.")
    out = [f"# Figure C captions ({path.name}, bundle {path.parent.name}/{path.name})", "",
           f"## {names[0]}", "", figc, "",
           f"- Runs per condition (levels 0.929/0.975): {counts_text(bundle, MAIN_CONDS, rg_c)}.",
           f"- Left out of the lines (diverged or missing): {left_out_text(bundle, MAIN_CONDS)}.",
           f"- Top of the vertical axis: the highest mean loss at 10% of $S_A$ over the six conditions and both levels "
           f"({rg_c['y_top']:.5f}); bottom: the lowest eval loss drawn minus 0.02 ({rg_c['y_bottom']:.5f}).{nd}", "",
           f"## {names[1]}", "",
           "Same layout and rules as Figure C (lines, bands, rescaling, horizontal lines and axes), with the adaptive "
           "run (A), the replay control (the adaptive run's batches with $\\bar b$'s learning rate and betas) and "
           "Constant $\\bar b$ only; the axis rules are applied to these three conditions' data.", "",
           f"- Runs per condition (levels 0.929/0.975): {counts_text(bundle, REPLAY_CONDS, rg_r)}.",
           f"- Left out of the lines (diverged or missing): {left_out_text(bundle, REPLAY_CONDS)}.",
           f"- Top of the vertical axis: {rg_r['y_top']:.5f}; bottom: {rg_r['y_bottom']:.5f}.", "",
           f"## {names[2]}", "",
           "Per pair of seeds, the difference of final losses $d = L_Y - L_X$ of A vs $\\bar b$, replay vs $\\bar b$ "
           "and A vs replay (positive: X's loss is lower). Filled circles: main data order; open squares: shifted data "
           "order (seeds 809, 907, 1009). Thick lines: means; dotted short lines: $\\pm 3.08\\sqrt{(\\sigma_X^2 + "
           "\\sigma_Y^2)/n}$, drawn where at least two pairs were counted. Diverged and missing pairs are not drawn; "
           "their numbers are written below each position. The verdicts are in Table X.", ""]
    return "\n".join(out)


# ----------------------------------------------------------------------------- the command

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    p.add_argument("--results", default=str(EXP / "results" / "todo14_open"))
    p.add_argument("--out", default=str(EXP / "figures"))
    p.add_argument("--suffix", default="")
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        if a.suffix and not re.fullmatch(r"_[A-Za-z0-9]+", a.suffix):
            raise Refuse("--suffix must be _ and letters or digits, e.g. _v2")
        bundle, path, fix = bundle_in_use(a.results)
        tag = (f"_fix{fix}" if fix else "") + a.suffix
        names = [n + tag for n in NAMES]
        out = Path(a.out)
        files = [out / f"{n}.{ext}" for n in names for ext in ("pdf", "png")] + [out / f"todo14_captions{tag}.md"]
        there = [str(f) for f in files if f.exists()]
        if there:
            raise Refuse(f"already there, nothing is overwritten: {', '.join(there)}")
        rg_c = ranges(bundle, MAIN_CONDS)
        rg_r = ranges(bundle, REPLAY_CONDS)
        plt = setup_matplotlib()
        out.mkdir(parents=True, exist_ok=True)
        figs = (curves_figure(plt, bundle, MAIN_CONDS, rg_c), curves_figure(plt, bundle, REPLAY_CONDS, rg_r),
                dataorder_figure(plt, bundle))
        for fig, n in zip(figs, names):
            for ext, kw in (("pdf", {}), ("png", dict(dpi=300))):
                with open(out / f"{n}.{ext}", "xb") as f:
                    fig.savefig(f, format=ext, **kw)
            plt.close(fig)
        with open(out / f"todo14_captions{tag}.md", "x") as f:
            f.write(captions(bundle, path, rg_c, rg_r, names))
        say(f"figures: from {path}: " + ", ".join(f.name for f in files))
        return 0
    except Refuse as e:
        print(f"figc_figures: refused: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
