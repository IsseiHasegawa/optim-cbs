"""The figures of exp05 TODO1 (todo/todo1.md "図"), drawn from what exp05_todo1_analysis.collect() computes from the raw
progress: A the measured one-step CBS and the three estimates against the training step, one panel per seed (averaging
the seeds would hide the difference between the MuonH and Muon formulas, todo1.md "判定"); B x = measured / estimate
against the training step, the seeds as light points and their geometric mean as a line; C the same x with a line per
seed, one panel per formula (side result 5); the supplement measurement 1, against beta, with x as a line per seed
too. The estimates include kappa and no other factor. Each is written as PNG and PDF, and checked for overlapping text
with scripts/track3_fig_overlap.py.
"""
import sys
from pathlib import Path

import numpy as np

import onestep_cbs as O

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

INK, SECONDARY, GRID = "#191919", "#666666", "#e2e2e2"
STYLE = {"muonh": ("#257de0", "s", "MuonH formula"), "muon": ("#f47230", "^", "Muon formula"),
         "euclidean": ("#00b894", "D", "Euclidean formula (the usual one)")}
# Hues of their own, so that the line of a seed is not taken for a formula.
SEED_STYLE = {0: ("#4b2fc4", "o", "-"), 10: ("#d9488f", "v", (0, (5, 2))), 20: ("#b88600", "P", (0, (1.2, 1.4)))}
NOTE = "One step at frozen weights, small MLP, MuonH. Not the critical batch size of a whole training run."
RC = {"font.size": 10, "axes.edgecolor": SECONDARY, "axes.linewidth": 0.8, "text.color": INK, "axes.labelcolor": INK,
      "xtick.color": SECONDARY, "ytick.color": SECONDARY, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
      "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42}


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    return p


def finish_axes(ax, labels, xlabel):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.4, len(labels) - 0.6)
    ax.set_xlabel(xlabel)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 10 else f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def seed_panels(axes, points, key, values, formulas, xlabel):
    """One panel per seed: the estimates as coloured lines, the measured values in ink with their 95% intervals."""
    for ax, seed in zip(axes, O.SEEDS):
        ps = sorted((p for p in points if p["seed"] == seed), key=lambda p: values.index(p[key]))
        at = [values.index(p[key]) for p in ps]
        for f in formulas:
            color, marker, label = STYLE[f]
            ax.plot(at, [p["estimate"][f] for p in ps], color=color, marker=marker, markersize=6.5, linewidth=1.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=f"Estimate, {label}")
        m = np.array([p["result"]["measured"] for p in ps])
        ci = np.array([p["result"]["ci"] for p in ps]).T
        ax.errorbar(at, m, yerr=[m - ci[0], ci[1] - m], color=INK, marker="o", markersize=4.5, linewidth=1.5, capsize=3,
                    label="Measured, with its 95% interval", zorder=5)
        ax.set_title(f"Seed {seed}", fontsize=10)
        finish_axes(ax, [f"{v:g}" for v in values], xlabel)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)


def x_panel(ax, points, key, values, formulas, xlabel):
    """x = measured / estimate: light points for the seeds, a line through their geometric means."""
    from matplotlib.ticker import LogLocator
    equal_line(ax)
    for i, f in enumerate(formulas):
        color, marker, label = STYLE[f]
        shift = (i - (len(formulas) - 1) / 2) * 0.14
        by = [[p["x"][f] for p in points if p[key] == v] for v in values]
        for j, xs in enumerate(by):
            ax.plot([j + shift] * len(xs), xs, linestyle="none", marker=marker, markersize=6.5, color=color, alpha=0.5,
                    markeredgewidth=0, zorder=3)
        ax.plot([j + shift for j in range(len(values))], [np.exp(np.mean(np.log(xs))) for xs in by], color=color,
                linewidth=2, zorder=4)
        ax.plot([], [], color=color, marker=marker, markersize=6.5, linewidth=2, markeredgewidth=0, label=label)
    finish_axes(ax, [f"{v:g}" for v in values], xlabel)
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))


def seed_lines(ax, points, key, values, formula):
    """x = measured / estimate of one formula, one line per seed."""
    for seed in O.SEEDS:
        color, marker, line = SEED_STYLE[seed]
        x = {q[key]: q["x"][formula] for q in points if q["seed"] == seed}
        ax.plot(range(len(values)), [x[v] for v in values], color=color, marker=marker, linestyle=line, linewidth=2,
                markersize=9, markeredgecolor="white", markeredgewidth=0.8, label=f"Seed {seed}", zorder=3)


def equal_line(ax):
    ax.axhline(1, color=SECONDARY, linewidth=1.2, linestyle=(0, (6, 4)), label="Measured = estimate", zorder=1)


def legend_below(fig, handles, labels, ncol, y, x=0.5, columnspacing=1.8):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(x, y), ncol=ncol, fontsize=9, handlelength=2.6,
               columnspacing=columnspacing)


def figure_a(p, data):
    points = [q for q in data["main"] if q["method"] == "muonh"]
    fig, axes = p.subplots(1, 3, figsize=(10, 4.9), sharey=True)
    seed_panels(axes, points, "step", list(O.STEPS), O.FORMULAS, "Training step")
    axes[0].set_ylabel("Batch size (data points)")
    h, names = axes[0].get_legend_handles_labels()
    legend_below(fig, h[-1:] + h[:-1], names[-1:] + names[:-1], 2, 0.065)
    fig.suptitle("One-step critical batch size: measured and estimated", fontsize=12, y=0.985)
    fig.text(0.5, 0.022, NOTE + " Momentum 0.95.", ha="center", fontsize=9, color=SECONDARY)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.295, wspace=0.06)
    return fig


def figure_b(p, data):
    points = [q for q in data["main"] if q["method"] == "muonh"]
    fig, ax = p.subplots(figsize=(7.4, 5.2))
    x_panel(ax, points, "step", list(O.STEPS), O.FORMULAS, "Training step")
    ax.set_ylabel("x = measured / estimate")
    ax.set_title("One-step critical batch size: measured over estimated", fontsize=12, pad=10)
    h, names = ax.get_legend_handles_labels()
    legend_below(fig, h[1:] + h[:1], names[1:] + names[:1], 2, 0.1)
    fig.text(0.5, 0.06, "Light points: the three seeds. Line: their geometric mean. Momentum 0.95.", ha="center",
             fontsize=9, color=SECONDARY)
    fig.text(0.5, 0.022, NOTE, ha="center", fontsize=9, color=SECONDARY)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.91, bottom=0.31)
    return fig


def equal_ratio_limits(groups, room=1.12):
    """One (bottom, top) per group of positive values: the same top / bottom for all, each around its own middle."""
    ends = [(min(g), max(g)) for g in groups]
    half = np.sqrt(max(hi / lo for lo, hi in ends)) * room
    return [(np.sqrt(lo * hi) / half, np.sqrt(lo * hi) * half) for lo, hi in ends]


def figure_c(p, data):
    """x against the training step, one panel per formula and one line per seed."""
    from matplotlib.ticker import LogLocator
    points = [q for q in data["main"] if q["method"] == "muonh"]
    steps = list(O.STEPS)
    fig, axes = p.subplots(1, 3, figsize=(10, 4.9))
    limits = equal_ratio_limits([[q["x"][f] for q in points] for f in O.FORMULAS])
    for ax, f, (bottom, top) in zip(axes, O.FORMULAS, limits):
        if bottom < 1 < top:
            equal_line(ax)
        seed_lines(ax, points, "step", steps, f)
        ax.set_title(STYLE[f][2], fontsize=10)
        finish_axes(ax, [str(s) for s in steps], "Training step")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 1.5, 2, 3, 5, 7)))
        ax.set_ylim(bottom, top)
    axes[0].set_ylabel("x = measured / estimate")
    found = {}
    for ax in axes:
        found.update({n: h for h, n in zip(*ax.get_legend_handles_labels())})
    names = [f"Seed {s}" for s in O.SEEDS] + [n for n in found if not n.startswith("Seed")]
    legend_below(fig, [found[n] for n in names], names, len(names), 0.115)
    fig.suptitle("One-step critical batch size: measured over estimated, seed by seed", fontsize=12, y=0.985)
    fig.text(0.5, 0.07, "The three vertical axes start at different values but span the same ratio. Momentum 0.95.",
             ha="center", fontsize=9, color=SECONDARY)
    fig.text(0.5, 0.022, NOTE, ha="center", fontsize=9, color=SECONDARY)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.87, bottom=0.295, wspace=0.17)
    return fig


def figure_s(p, data):
    points, betas = data["check"], list(O.BETAS)
    fig = p.figure(figsize=(12, 4.9))
    left = fig.add_gridspec(1, 3, left=0.07, right=0.695, top=0.85, bottom=0.295, wspace=0.06)
    axes = [fig.add_subplot(left[0, 0])]
    axes += [fig.add_subplot(left[0, i], sharey=axes[0]) for i in (1, 2)]
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.77, right=0.985, top=0.85, bottom=0.295)[0, 0])
    seed_panels(axes, points, "beta", betas, ("muonh",), "Momentum β")
    axes[0].set_ylabel("Batch size (data points)")
    seed_lines(ax, points, "beta", betas, "muonh")
    equal_line(ax)
    finish_axes(ax, [f"{v:g}" for v in betas], "Momentum β")
    ax.set_ylabel("x = measured / estimate")
    ax.set_title("All seeds", fontsize=10)
    xs = [q["x"]["muonh"] for q in points]
    ax.set_yticks([0.5, 0.7, 1, 1.4, 2, 3])
    ax.set_ylim(min(0.5, min(xs) / 1.2), max(2, max(xs) * 1.2))
    ax.minorticks_off()
    h, names = axes[0].get_legend_handles_labels()
    legend_below(fig, h[-1:] + h[:-1], names[-1:] + names[:-1], 2, 0.115, x=0.3825)
    h, names = ax.get_legend_handles_labels()
    legend_below(fig, h[:3], names[:3], 3, 0.115, x=0.863, columnspacing=1)
    legend_below(fig, h[3:], names[3:], 1, 0.065, x=0.863)
    fig.suptitle("One-step critical batch size at training step 5: only the momentum β changes", fontsize=12, y=0.985)
    fig.text(0.5, 0.022, NOTE, ha="center", fontsize=9, color=SECONDARY)
    return fig


FIGURES = {"todo1_fig_a_cbs": figure_a, "todo1_fig_b_x": figure_b, "todo1_fig_c_x_by_seed": figure_c,
           "todo1_fig_s_beta": figure_s}


def draw_all(data, folder, dpi=200):
    """0 if no text overlaps anything, 1 otherwise; the files are written either way."""
    import track3_fig_overlap as OV
    p, bad = plt(), 0
    folder.mkdir(parents=True, exist_ok=True)
    with p.rc_context(RC):
        for name, make in FIGURES.items():
            fig = make(p, data)
            found = OV.find_overlaps(fig)
            fig.savefig(folder / f"{name}.png", dpi=dpi)
            fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
            p.close(fig)
            bad += len(found)
            print(f"{folder / name}.png and .pdf: {len(found)} overlaps")
            for f in found:
                print(f"  {f}")
    return 1 if bad else 0
