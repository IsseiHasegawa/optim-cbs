"""The judgements of exp05 TODO1 (todo/todo1.md "判定", "練習の合格基準" 6 to 8, and the details 5, 7 and 8).

Pure functions on numbers: no files, no torch. `measured` holds one value per point, `boot` one row per resample and
one column per point (0: the resample is above 90% at the smallest batch, infinity: it never reaches 90%), `est` the
kappa-corrected estimates of one formula, `low` and `high` the smallest and largest batch measured at each point.
"""
import math

import numpy as np

from onestep_cbs import HALF_WIDTH_MAX, interval

CONSTANT, NOT_CONSTANT, UNDECIDED = "一定", "一定でない", "決まらない"
SPREAD_MAX = 1.4                                # max / min of x over the points
CHECK_SPREAD_MAX = 1.25                         # criterion 6: max / min of x over the betas of one seed
APART_MIN = 1.96                                # below this the MuonH and Muon formulas cannot be told apart here
REPLACED_FLAG = 0.025                           # detail 7: marked when more resamples than this were replaced


def spread(x):
    """max / min along the last axis; infinite when the smallest is 0 or the largest infinite."""
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(-1), x.max(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((lo <= 0) | np.isinf(hi), np.inf, hi / lo)


def judge_spread(measured, boot, est):
    """The main judgement: max / min of x = measured / estimate, its 95% interval and the verdict."""
    point = float(spread(measured / est))
    lo, hi = interval(spread(boot / est))
    verdict = CONSTANT if point <= SPREAD_MAX else NOT_CONSTANT if lo > SPREAD_MAX else UNDECIDED
    return dict(max_over_min=point, ci=[lo, hi], verdict=verdict)


def replaced(boot, low, high):
    """Detail 7: infinity becomes the largest batch measured at the point, 0 the smallest; and the number of resamples
    with such a point."""
    out = np.where(np.isinf(boot), high, np.where(boot == 0, low, boot))
    return out, int((np.isinf(boot) | (boot == 0)).any(1).sum())


def sd_ln(x):
    """Standard deviation of ln x over the points (n - 1 in the denominator)."""
    return np.log(x).std(-1, ddof=1)


def slope(measured, est):
    """Least-squares slope of ln(measured) on ln(estimate)."""
    u = np.log(est) - np.log(est).mean()
    return (np.log(measured) * u).sum(-1) / (u ** 2).sum()


def judge(measured, boot, ests, low, high, steps, names):
    """The main judgement and the four side ones for the measured values of one method; ests: {formula: estimates}."""
    measured, boot, steps = np.asarray(measured, float), np.asarray(boot, float), np.asarray(steps)
    ests = {f: np.asarray(e, float) for f, e in ests.items()}
    n = len(measured)
    finite, count = replaced(boot, np.asarray(low, float), np.asarray(high, float))
    out = dict(points=n, resamples=len(boot), replaced=count, replaced_share=count / len(boot),
               replaced_flag=count / len(boot) > REPLACED_FLAG, formulas={})
    sds = {}
    for f, e in ests.items():
        main = judge_spread(measured, boot, e)
        without = []
        for i in range(n):
            keep = np.arange(n) != i
            j = judge_spread(measured[keep], boot[:, keep], e[keep])
            without.append(dict(point=names[i], **j, changes=j["verdict"] != main["verdict"]))
        later = steps != 0
        sds[f] = sd_ln(finite / e)
        x = measured / e
        out["formulas"][f] = dict(
            main=main, sd_ln_x=float(sd_ln(x)), geometric_mean_x=float(np.exp(np.log(x).mean())),
            without_one=without, changed_by=[w["point"] for w in without if w["changes"]],
            without_step0=judge_spread(measured[later], boot[:, later], e[later]) if later.sum() > 1 else None,
            slope=float(slope(measured, e)), slope_ci=list(interval(slope(finite, e))))
    order = sorted(ests, key=lambda f: out["formulas"][f]["sd_ln_x"])
    if len(order) > 1:
        best, second = order[0], order[1]
        ci = interval(sds[second] - sds[best])
        out["best_fit"] = dict(formula=best, second=second, about_the_same=ci[0] <= 0 <= ci[1], difference_ci=list(ci),
                               difference=out["formulas"][second]["sd_ln_x"] - out["formulas"][best]["sd_ln_x"])
    return out


def apart(est_muonh, est_muon, names, without):
    """How much the ratio of the MuonH and Muon formulas changes over the points (todo1.md "結果の読み方")."""
    r = np.asarray(est_muonh, float) / np.asarray(est_muon, float)
    keep = np.array([m != without for m in names])
    change = float(spread(r))
    return dict(change=change, cannot_tell_apart=change < APART_MIN, limit=APART_MIN,
                largest_ratio_at=names[int(r.argmax())], without=without, change_without=float(spread(r[keep])))


def criterion6(x_by_seed):
    """{seed: [x of the betas]} -> max / min of every seed, all at most 1.25."""
    s = {str(k): float(spread(v)) for k, v in x_by_seed.items()}
    return dict(max_over_min=s, limit=CHECK_SPREAD_MAX, ok=all(v <= CHECK_SPREAD_MAX for v in s.values()))


def criterion7(results):
    """{condition: result}: the 90% batch exists and the chosen step sizes lie inside their range."""
    bad = [c for c, r in results.items() if not (math.isfinite(r["measured"]) and r["measured"] > 0 and r["inside"])]
    return dict(conditions=len(results), not_met=bad, ok=not bad)


def criterion8(results):
    """Half-width of the 95% interval at most 10%, with the 384-draw value where the condition was measured again; a
    condition that is still wider does not meet it (detail 8)."""
    wide = {c: r["half_width"] for c, r in results.items() if not r["half_width"] <= HALF_WIDTH_MAX}
    return dict(conditions=len(results), limit=HALF_WIDTH_MAX, redone=[c for c, r in results.items() if r["redone"]],
                widest=max(r["half_width"] for r in results.values()), not_met=wide, ok=not wide)
