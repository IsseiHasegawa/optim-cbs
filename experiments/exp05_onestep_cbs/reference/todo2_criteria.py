"""exp05 TODO2: what the pass criteria of todo2.md can tell apart (a simulation, no measurement).

  python todo2_criteria.py [results/todo1_analysis.json]

The 15 conditions get the spreads of one set drawn from the rehearsal (todo2_rehearsal_conditions.csv) and the errors of
TODO1's values from their 95% intervals. Every line is one assumed truth; 40,000 repetitions each.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIRST, MOST, TARGET, T11, T13, T14 = 12, 80, math.log(1.1), 2.2009851600916, 2.1603686564611, 2.1447866879169
GROWTH = math.log(6.2)
TODO1 = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results" / "todo1_analysis.json"
points = [p for p in json.load(open(TODO1))["main"] if p["method"] == "muonh" and p["step"] > 0]
X = np.log([p["result"]["measured"] for p in points])
ERROR = np.array([math.log(p["result"]["ci"][1] / p["result"]["ci"][0]) / 2 / 1.96 for p in points])
SPREAD = np.array([float(r["spread"]) for r in csv.DictReader(open(HERE / "todo2_rehearsal_conditions.csv"))])
Z = X - X.mean()


def passes(bias=0., growth=1., scatter=0., one=1., wider=1., most=MOST, trials=40000, seed=20261217):
    """Share of the repetitions that meet criteria 1, 2, 3, 4 and all. bias: factor on every value; growth: factor by which
    the error changes while the CBS grows 6.2 times; scatter: standard deviation of a normal error per condition; one:
    factor on one condition; wider: factor on every spread."""
    rng, n = np.random.default_rng(seed), len(X)
    s = wider * rng.choice(SPREAD, (trials, n))
    seen = s * np.sqrt(rng.chisquare(FIRST - 1, (trials, n)) / (FIRST - 1))
    need = np.maximum(np.ceil((T11 * seen / TARGET) ** 2), FIRST)
    d = bias + math.log(growth) / GROWTH * Z + rng.normal(0, 1, (trials, n)) * scatter
    d[np.arange(trials), rng.integers(0, n, trials)] += math.log(one)
    d += rng.normal(size=(trials, n)) * s / np.sqrt(np.minimum(need, most)) - rng.normal(size=(trials, n)) * ERROR
    mean, e = d.mean(1), T14 * d.std(1, ddof=1) / math.sqrt(n)
    slope = d @ Z / (Z @ Z)
    rest = d - mean[:, None] - slope[:, None] * Z
    g, f = slope * GROWTH, T13 * np.sqrt((rest ** 2).sum(1) / (n - 2) / (Z @ Z)) * GROWTH
    c = [(need <= most).all(1), (mean + e < TARGET) & (mean - e > -TARGET), (np.abs(d) <= math.log(1.25)).all(1),
         (g + f < math.log(1.15)) & (g - f > -math.log(1.15))]
    return [100 * v.mean() for v in (*c, np.all(c, 0))] + [need.mean(), np.minimum(need, most).max(1).mean()]


def show(name, **kw):
    r = passes(**kw)
    print(f"{name:58s} | 1 {r[0]:5.1f} | 2 {r[1]:5.1f} | 3 {r[2]:5.1f} | 4 {r[3]:5.1f} | all {r[4]:5.1f} %")


if __name__ == "__main__":
    print("errors of TODO1's values (standard error of ln): median %.3f, largest %.3f" % (np.median(ERROR), ERROR.max()))
    print("spread of one set in the rehearsal: median %.3f, largest %.3f" % (np.median(SPREAD), SPREAD.max()))
    show("right")
    for v in (.98, .95, .93, .9):
        show(f"every value {v} times the right one", bias=math.log(v))
    for v in (1.05, 1.1, 1.15, 1.2, 1.28):
        show(f"the error changes by {v} while the CBS grows 6.2 times", growth=v)
    for v in (.05, .1):
        show(f"a normal error of {v:.0%} per condition", scatter=v)
    for v in (1.2, 1.3, 1.4):
        show(f"one condition {v} times the right value", one=v)
    for wider in (1., 1.5, 2.):
        for most in (40, 60, 80, 100):
            show(f"right, spreads {wider} times the rehearsal's, at most {most} sets", wider=wider, most=most)
