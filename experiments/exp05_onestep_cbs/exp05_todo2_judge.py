"""The four pass criteria of exp05 TODO2 (todo/todo2.md "測った後"), on numbers alone: no files, no torch.

`new` holds one dict(cbs, needed) per condition, None where a stop rule left no value; `old` the CBS of TODO1 in the
same order. The criteria are defined on the 15 conditions together, so with a missing value none of them is computed
and the whole is not passed.
"""
import math

import numpy as np

MOST_SETS = 80
MEAN_LIMIT, POINT_LIMIT, GROWTH_LIMIT = 1.1, 1.25, 1.15
GROWTH = 6.2                                    # growth of the MuonH estimate on the Track 3 model, steps 407 to 2438
T14, T13 = 2.1447866879169, 2.1603686564611     # 97.5% points of Student's t ("2.145" and "2.160" in the text)


def inside(low, high, limit):
    return bool(-math.log(limit) < low and high < math.log(limit))


def line(x, d):
    """Least-squares slope of d on x and its standard error (n - 2 degrees of freedom)."""
    u = x - x.mean()
    slope = float(u @ d / (u @ u))
    rest = d - d.mean() - slope * u
    return slope, math.sqrt(float(rest @ rest) / (len(d) - 2) / float(u @ u))


def judge(new, old, names):
    missing = [n for n, r in zip(names, new) if r is None]
    if missing:
        return dict(passed=False, without_value=missing, criteria=None)
    if len(new) != 15 or len(old) != 15:
        raise ValueError(f"the criteria are for 15 conditions, not {len(new)}")
    x = np.log(old)
    d = np.log([r["cbs"] for r in new]) - x
    over = [n for n, r in zip(names, new) if r["needed"] > MOST_SETS]
    mean, half = float(d.mean()), T14 * float(d.std(ddof=1)) / math.sqrt(len(d))
    outside = [n for n, v in zip(names, d) if abs(v) > math.log(POINT_LIMIT)]
    slope, error = line(x, d)
    change, wide = slope * math.log(GROWTH), T13 * error * math.log(GROWTH)
    criteria = {
        "1": dict(ok=not over, limit=MOST_SETS, most_needed=max(r["needed"] for r in new), not_met=over),
        "2": dict(ok=inside(mean - half, mean + half, MEAN_LIMIT), limit=MEAN_LIMIT, mean=math.exp(mean),
                  ci=[math.exp(mean - half), math.exp(mean + half)]),
        "3": dict(ok=not outside, limit=POINT_LIMIT, smallest=math.exp(d.min()), largest=math.exp(d.max()),
                  not_met=outside),
        "4": dict(ok=inside(change - wide, change + wide, GROWTH_LIMIT), limit=GROWTH_LIMIT, growth=GROWTH,
                  change=math.exp(change), ci=[math.exp(change - wide), math.exp(change + wide)])}
    return dict(passed=all(c["ok"] for c in criteria.values()), without_value=[], criteria=criteria)


def ratio_interval(new, half_new, old, ci_old):
    """new / old with the errors of both measurements joined (detail 11): half_new is the half-width of the new value in
    log, ci_old TODO1's 95% interval."""
    half = math.hypot(half_new, math.log(ci_old[1] / ci_old[0]) / 2)
    return [new / old * math.exp(-half), new / old * math.exp(half)]
