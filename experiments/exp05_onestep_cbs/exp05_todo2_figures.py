"""The figures of exp05 TODO2 (todo/todo2.md "図"), drawn from its records: A the one-step CBS of TODO1 and of the new way
against the training step, one panel per seed; B new / TODO1 with the limits of criterion 3 and the geometric mean of the
15 conditions. Each is written as PNG and PDF and checked for overlapping text, as TODO1's figures are.
"""
import numpy as np

import exp05_todo1_figures as F
import exp05_todo2_judge as J
import exp05_todo2_run as RUN

NEW = "#0b7a75"                                 # not the hue of a formula or of a seed in TODO1's figures
NOTE = "One step at frozen weights, small MLP, MuonH, momentum 0.95. Not the critical batch size of a whole training run."


def bars(values, intervals):
    """Lengths of the error bars below and above."""
    v, i = np.array(values), np.array(intervals).T
    return [v - i[0], i[1] - v]


def steps_of(points, seed):
    ps = [p for p in points if p["seed"] == seed]
    return np.array([RUN.STEPS.index(p["step"]) for p in ps]), ps


def figure_a(p, points, judgement):
    fig, axes = p.subplots(1, 3, figsize=(10, 4.7), sharey=True)
    for ax, seed in zip(axes, RUN.SEEDS):
        at, ps = steps_of(points, seed)
        # no lines between the points: the two of a step stand side by side, so lines would make the right one look lower
        ax.errorbar(at - 0.09, [q["answer"] for q in ps], color=F.INK, marker="o", markersize=6, linestyle="none",
                    elinewidth=1.2, capsize=3, yerr=bars([q["answer"] for q in ps], [q["answer_ci"] for q in ps]),
                    label="TODO1 (true gradient, loss on all data)")
        done = [(x, q) for x, q in zip(at, ps) if q["status"] == "done"]
        if done:
            values = [q["result"]["cbs"] for _, q in done]
            ax.errorbar([x + 0.09 for x, _ in done], values, yerr=bars(values, [q["result"]["ci"] for _, q in done]),
                        color=NEW, marker="s", markersize=6, linestyle="none", elinewidth=1.2, capsize=3,
                        label="New way (samples only)")
        ax.set_title(f"Seed {seed}", fontsize=10)
        F.finish_axes(ax, [str(s) for s in RUN.STEPS], "Training step")
        ax.set_yticks([50, 100, 200, 500, 1000, 2000])
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("One-step critical batch size (data points)")
    found = {}
    for ax in axes:
        found.update({n: h for h, n in zip(*ax.get_legend_handles_labels())})
    F.legend_below(fig, list(found.values()), list(found), 2, 0.075)
    fig.suptitle("One-step critical batch size: the new way of measuring and TODO1", fontsize=12, y=0.985)
    fig.text(0.5, 0.022, "Bars: 95% intervals. " + NOTE, ha="center", fontsize=8.5, color=F.SECONDARY)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.265, wspace=0.06)
    return fig


def figure_b(p, points, judgement):
    from matplotlib.ticker import NullLocator
    fig, ax = p.subplots(figsize=(7.4, 5.0))
    ax.axhline(1, color=F.SECONDARY, linewidth=1.2, zorder=1)
    for i, limit in enumerate((1 / J.POINT_LIMIT, J.POINT_LIMIT)):
        ax.axhline(limit, color=F.INK, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1,
                   label="Limits for every point (criterion 3)" if i else None)
    low, high = [1 / 1.3], [1.3]
    for j, seed in enumerate(RUN.SEEDS):
        at, ps = steps_of(points, seed)
        done = [(x, q["result"]) for x, q in zip(at, ps) if q["status"] == "done"]
        if not done:
            continue
        color, marker, _ = F.SEED_STYLE[seed]
        values, intervals = [r["ratio"] for _, r in done], [r["ratio_ci"] for _, r in done]
        ax.errorbar([x + (j - 1) * 0.2 for x, _ in done], values, yerr=bars(values, intervals), color=color, marker=marker,
                    linestyle="none", markersize=8, markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.5,
                    capsize=3, label=f"Seed {seed}", zorder=3)
        low += [i[0] for i in intervals]
        high += [i[1] for i in intervals]
    labels = [str(s) for s in RUN.STEPS]
    F.finish_axes(ax, labels, "Training step")
    if judgement["criteria"] is not None:       # the mean belongs to all 15 conditions, so it needs all of them
        mean = judgement["criteria"]["2"]
        at = len(labels) + 0.1
        ax.errorbar([at], [mean["mean"]], yerr=bars([mean["mean"]], [mean["ci"]]), color=F.INK, marker="D", markersize=7,
                    linestyle="none", elinewidth=2, capsize=4, label="Geometric mean of the 15", zorder=3)
        ax.axvline(len(labels) - 0.45, color=F.GRID, linewidth=1)
        ax.set_xticks([*range(len(labels)), at], [*labels, "Mean"])
        ax.set_xlim(-0.5, at + 0.5)
    ax.yaxis.set_minor_locator(NullLocator())
    ticks = {0.5: "0.5", 2 / 3: "1/1.5", 0.8: "1/1.25", 0.9: "0.9", 1: "1", 1.1: "1.1", 1.25: "1.25", 1.5: "1.5", 2: "2"}
    ax.set_ylim(min(low) / 1.03, max(high) * 1.03)
    bottom, top = ax.get_ylim()
    shown = [v for v in ticks if bottom < v < top]
    ax.set_yticks(shown, [ticks[v] for v in shown])
    ax.set_ylabel("New way / TODO1")
    ax.set_title("One-step critical batch size: the new way of measuring over TODO1", fontsize=12, pad=10)
    h, names = ax.get_legend_handles_labels()
    seeds = [i for i, n in enumerate(names) if n.startswith("Seed")]
    others = [i for i in range(len(names)) if i not in seeds][::-1]
    for which, y in ((seeds, 0.14), (others, 0.095)):
        if which:
            F.legend_below(fig, [h[i] for i in which], [names[i] for i in which], len(which), y)
    missing = sum(q["status"] != "done" for q in points)
    fig.text(0.5, 0.055, f"Bars join the 95% intervals of both measurements. {missing} of 15 conditions have no value "
             "(stopped by a rule)." if missing else "Bars of the points join the 95% intervals of both measurements; bar "
             "of the mean: its 95% interval.", ha="center", fontsize=8.5, color=F.SECONDARY)
    fig.text(0.5, 0.02, NOTE, ha="center", fontsize=8.5, color=F.SECONDARY)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.91, bottom=0.31)
    return fig


FIGURES = {"todo2_fig_a_cbs": figure_a, "todo2_fig_b_ratio": figure_b}


def draw_all(data, folder, dpi=200):
    """0 if no text overlaps anything, 1 otherwise; the files are written either way."""
    import track3_fig_overlap as OV             # scripts/, put on the path by exp05_todo1_figures
    points, bad, p = data["points"], 0, F.plt()
    judgement = J.judge([q["result"] for q in points], [q["answer"] for q in points], [q["name"] for q in points])
    folder.mkdir(parents=True, exist_ok=True)
    with p.rc_context(F.RC):
        for name, make in FIGURES.items():
            fig = make(p, points, judgement)
            found = OV.find_overlaps(fig)
            fig.savefig(folder / f"{name}.png", dpi=dpi)
            fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
            p.close(fig)
            bad += len(found)
            print(f"{folder / name}.png and .pdf: {len(found)} overlaps")
            for f in found:
                print(f"  {f}")
    return 1 if bad else 0
