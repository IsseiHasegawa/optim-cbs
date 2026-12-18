"""Figure of the rehearsal of exp05 TODO2: new way / right value at 15 conditions of a stand-in problem.

  python todo2_rehearsal_figure.py [table.csv [figure.png]]

Without arguments: todo2_rehearsal_conditions.csv beside this file, and ../figures/todo2_rehearsal.png.

Each point's bar joins both 95% intervals (root of the sum of squares in log); the mean is the geometric mean of the 15
ratios with its 95% t interval (14 degrees of freedom).
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
table = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "todo2_rehearsal_conditions.csv"
figure = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "figures" / "todo2_rehearsal.png"
rows = list(csv.DictReader(open(table)))
val = lambda k: np.array([float(r[k]) for r in rows])
d = np.log(val("ratio"))
e = np.hypot(np.log(1 + val("half_width")), np.log(val("right_high") / val("right_low")) / 2)
m, h = d.mean(), 2.1447866879169 * d.std(ddof=1) / math.sqrt(len(d))
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, ax = plt.subplots(figsize=(5.4, 3.1), layout="constrained")
steps, at = [5, 15, 40, 100, 300], 5.55
ax.axhspan(1 / 1.1, 1.1, color="#dfe8ef", lw=0, zorder=0)
ax.axhline(1, color="#444444", lw=.8, zorder=1)
for y in (1 / 1.25, 1.25):
    ax.axhline(y, color="#a33333", lw=1, ls=(0, (4, 3)), zorder=1)
for i, (seed, mark, colour) in enumerate((("11", "o", "#1b6ca8"), ("12", "s", "#c8642a"), ("13", "^", "#5b5b5b"))):
    q = [j for j, r in enumerate(rows) if r["seed"] == seed]
    x, y = np.array([steps.index(int(rows[j]["step"])) for j in q]) + (i - 1) * .2, np.exp(d[q])
    ax.errorbar(x, y, yerr=[y - np.exp(d[q] - e[q]), np.exp(d[q] + e[q]) - y], fmt=mark, ms=4.5, color=colour,
                elinewidth=1, label=f"seed {seed}", zorder=3)
mean = math.exp(m)
ax.errorbar([at], [mean], yerr=[[mean - math.exp(m - h)], [math.exp(m + h) - mean]], fmt="D", ms=5.5, color="black",
            elinewidth=1.6, zorder=3)
ax.axvline(4.65, ymax=.80, color="#bbbbbb", lw=.7)
ax.set(yscale="log", ylim=(.755, 1.40), xlim=(-.5, 6.45), ylabel="One-step CBS,\nnew way / right value",
       xlabel="Training step (stand-in MLP, not the one of TODO1)")
ax.set_yticks([.8, .9, 1, 1.1, 1.25], ["1/1.25", "0.9", "1", "1.1", "1.25"])
ax.set_xticks([0, 1, 2, 3, 4, at], ["5", "15", "40", "100", "300", "mean"])
ax.minorticks_off()
ax.set_title("Rehearsal of the new way of measuring, one step at frozen weights", loc="left")
ax.text(-.42, 1.262, "limits for each point (criterion 3)", fontsize=7.5, color="#8a2b2b", va="bottom")
ax.text(at, 1.108, "band for the mean\n(criterion 2)", fontsize=7.5, color="#3b5566", va="bottom", ha="center")
ax.legend(ncol=3, loc="upper right", handletextpad=.3, columnspacing=1., borderaxespad=.1)
fig.savefig(figure, dpi=300)
print("mean %.3f [%.3f, %.3f], points %.3f to %.3f" % (mean, math.exp(m - h), math.exp(m + h), np.exp(d.min()), np.exp(d.max())))
