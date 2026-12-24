"""exp07 TODO2 (todo/todo2.md "決め方", approved 2026-12-24): rules A to H as pure functions of records read from
Drive (the part 11 request of 2026-12-24, sec. 2.2). Standard library only. A run is given as a dict with its
status (end.json's), its val.jsonl rows and its max_steps; nothing here reads a file.

Version sets: V15 is every version of a stage-2 run (raw, then each tau with keep and restore); V8(radius) is raw and
the 7 taus with that radius.

Taken from exp04 and not changed in what they compute (copied, not imported, as todo1_common.py does with exp04):
  experiments/exp04_small_scale_colab/todo5_lr.py sha256
    01698c19017c7d875c9809bece7255c29291c4fbfc4ccda4ac616e9350f69cae: parabola (the bottom of the parabola through
    three points, x = log2 LR, in 50-digit decimals; None when it is flat or opens downward). Its inputs here are
    floats read by their repr, not exp04's texts, and a denominator within 1e-40 of its terms counts as 0 (exp04 never
    met three points on a line: its middle point is always the best, and so is the one here when a rule calls it).
  experiments/exp04_small_scale_colab/todo5_common.py sha256
    9b6bc83d10aa767fc3cfc8893248f301f0a6e8d69dc04450bb7bcea58a954402: lr4 (4 significant digits, rounded half up,
    the carry fixed). Its error is ValueError here.
"""
import importlib.util
import math
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


I = _load("todo2_items", "exp07_todo2_items")

LR_SIG = 4
STEP_SKIP = 11  # rule H: steps 12 to 60 (stage 1's summary leaves out the first 11, exp07_todo1_check.STEP_SKIP)
H_RATIO = Decimal("1.03")
ADD_ORDER = ("B下", "B上", "C下", "C上")  # the request: the first that holds is added
AUX_ORDER = (1.0, 0.5, 2.0)  # rule F's ties: x1, then x0.5, then x2
EDGE, DIVERGED_NEIGHBOUR, ALL_DIVERGED = "端", "隣の発散", "全部発散"


def version_names(taus, radius):
    """train_exp07.version_names: raw, then ewa<repr(tau)>:<radius> for each tau and each radius."""
    return ["raw"] + [f"ewa{float(t)!r}:{r}" for t in taus for r in radius]


V15 = version_names(I.EWA_TAUS, I.EWA_RADIUS)


def V8(radius):
    if radius not in I.EWA_RADIUS:
        raise ValueError(f"radius {radius!r} is not one of {I.EWA_RADIUS}")
    return version_names(I.EWA_TAUS, [radius])


def ewa7(radius):
    return V8(radius)[1:]


def D(x):
    """A float by its shortest decimal spelling (as the summaries of stage 1 read losses and times)."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        raise ValueError(f"{x!r} is not a finite number")
    return Decimal(repr(float(x)))


# ----------------------------------------------------------------------------- rule A

def final_row(rows, max_steps):
    """The val.jsonl row of the last step: "final" in its kinds and its step max_steps (one only)."""
    found = [r for r in rows if "final" in (r.get("kinds") or []) and r.get("step") == max_steps]
    if len(found) != 1:
        raise ValueError(f"{len(found)} val rows with kind final at step {max_steps}, one expected")
    return found[0]


def version_losses(row, versions):
    out = {}
    for v in versions:
        x = (row.get("versions") or {}).get(v)
        if x is None or not (isinstance(x.get("loss"), (int, float)) and math.isfinite(x["loss"])):
            raise ValueError(f"the val row of step {row.get('step')} has no finite loss for {v}")
        out[v] = x["loss"]
    return out


def score(run, versions):
    """Rule A: the least loss over versions in the last step's row; None for a run that is not complete (nonfinite
    included). run: dict(status, rows, max_steps)."""
    if run["status"] != "complete":
        return None
    return min(version_losses(final_row(run["rows"], run["max_steps"]), versions).values())


def best_version(run, versions):
    """(version, loss) of the least loss in the last step's row, the first in versions' order on a tie."""
    losses = version_losses(final_row(run["rows"], run["max_steps"]), versions)
    v = min(versions, key=lambda name: (losses[name], versions.index(name)))
    return v, losses[v]


# ----------------------------------------------------------------------------- rule D

def lr4(x):
    """todo5_common.lr4: 4 significant digits, rounded half up; a float by its repr."""
    if isinstance(x, float):
        x = Decimal(repr(x))
    d = Decimal(x)
    if not d.is_finite() or d <= 0:
        raise ValueError(f"an LR must be a positive number, not {x!r}")
    exp = d.adjusted() - (LR_SIG - 1)
    r = d.quantize(Decimal(1).scaleb(exp), rounding=ROUND_HALF_UP)
    if r.adjusted() != d.adjusted():  # 0.099995 -> 0.10000: one digit too many after the carry
        r = r.quantize(Decimal(1).scaleb(exp + 1), rounding=ROUND_HALF_UP)
    return r


def parabola(p1, p2, p3):
    """todo5_lr.parabola: the bottom of the parabola through (log2 lr, score) of three points, the middle one the
    best, in 50-digit decimals; None when the denominator is 0 or positive (flat, or opening downward)."""
    with localcontext() as ctx:
        ctx.prec = 50
        ln2 = Decimal(2).ln()
        x1, x2, x3 = (D(p["lr"]).ln() / ln2 for p in (p1, p2, p3))
        y1, y2, y3 = (D(p["score"]) for p in (p1, p2, p3))
        den = (x2 - x1) * (y2 - y3) - (x2 - x3) * (y2 - y1)
        num = (x2 - x1) ** 2 * (y2 - y3) - (x2 - x3) ** 2 * (y2 - y1)
        # The x are 50-digit logarithms, so three points on a line leave a residue of about 1e-49 of the terms in
        # den, not an exact 0; a den that small is the 0 it stands for.
        scale = abs((x2 - x1) * (y2 - y3)) + abs((x2 - x3) * (y2 - y1))
        if den >= 0 or -den <= scale * Decimal("1e-40"):
            return None
        xs = x2 - num / den / 2
        raw = (xs * ln2).exp()
        a = ((y3 - y2) / (x3 - x2) - (y2 - y1) / (x2 - x1)) / (x3 - x1)
        return dict(points=[p["lr"] for p in (p1, p2, p3)], x=[str(+x) for x in (x1, x2, x3)],
                    y=[repr(float(p["score"])) for p in (p1, p2, p3)], x_bottom=str(+xs), lr_bottom_raw=str(+raw),
                    curvature_a=str(+a), lr_bottom=str(lr4(raw)))


def center(best, lower, upper):
    """Rule D: the parabola's bottom through the lower neighbour, the best and the upper neighbour, to 4 significant
    digits; the best point's LR when there is no bottom. The points need not be evenly spaced."""
    par = parabola(lower, best, upper)
    if par is None:
        return dict(center=best["lr"], parabola=None,
                    note="the parabola is flat or opens downward: the best point's LR")
    return dict(center=float(par["lr_bottom"]), parabola=par, note=None)


# ----------------------------------------------------------------------------- rules B and C

def _check_points(points):
    lrs = [p["lr"] for p in points]
    if len(set(lrs)) != len(lrs):
        raise ValueError(f"two points have the same LR: {sorted(lrs)}")
    for p in points:
        if p["score"] is not None:
            D(p["score"])


def best_point(points):
    """The finite point of least score, the smaller LR on a tie; None when every point diverged."""
    finite = [p for p in points if p["score"] is not None]
    return min(finite, key=lambda p: (p["score"], p["lr"])) if finite else None


def neighbours(points, lr):
    """The run points right below and right above lr (finite or diverged), or None."""
    lower = [p for p in points if p["lr"] < lr]
    upper = [p for p in points if p["lr"] > lr]
    return (max(lower, key=lambda p: p["lr"]) if lower else None,
            min(upper, key=lambda p: p["lr"]) if upper else None)


def decide_center(points):
    """The end of a line: rule D on the best point and both neighbours when both are finite; else the best point's LR
    with the mark 端 (a side has no neighbour) or 隣の発散; 全部発散 when no point is finite."""
    best = best_point(points)
    if best is None:
        return dict(center=None, mark=ALL_DIVERGED, best=None, lower=None, upper=None, parabola=None, note=None)
    lower, upper = neighbours(points, best["lr"])
    out = dict(best=best, lower=lower, upper=upper)
    if lower is not None and upper is not None and lower["score"] is not None and upper["score"] is not None:
        c = center(best, lower, upper)
        return dict(out, center=c["center"], mark=None, parabola=c["parabola"], note=c["note"])
    mark = EDGE if lower is None or upper is None else DIVERGED_NEIGHBOUR
    return dict(out, center=best["lr"], mark=mark, parabola=None, note=None)


def sweep_next(points, n_added, extra_max=None):
    """Rules B and C for one line. points: [dict(lr, score)], score None for a run that diverged (nonfinite); n_added:
    the runs rules B and C added so far. Returns dict(kind="add", lr, reason, best, lower, upper) with the LR rounded
    as the request says, or dict(kind="done", ...decide_center) (center None and mark 全部発散 when nothing is finite).
    While fewer than extra_max runs were added, the first that holds is added: B下 (no lower neighbour: best x 1/2),
    B上 (no upper: x 2), C下 (the lower diverged: sqrt(best x lower)), C上 (the upper diverged)."""
    extra_max = I.EXTRA_MAX if extra_max is None else extra_max
    _check_points(points)
    best = best_point(points)
    if best is not None and n_added < extra_max:
        lower, upper = neighbours(points, best["lr"])
        add = None
        if lower is None:
            add = (best["lr"] / 2, "B下")
        elif upper is None:
            add = (best["lr"] * 2, "B上")
        elif lower["score"] is None:
            add = (math.sqrt(best["lr"] * lower["lr"]), "C下")
        elif upper["score"] is None:
            add = (math.sqrt(best["lr"] * upper["lr"]), "C上")
        if add is not None:
            lr = I.lr_round(add[0])
            if lr in [p["lr"] for p in points]:
                raise ValueError(f"rule {add[1]} gives LR {lr}, which has run already")
            return dict(kind="add", lr=lr, raw_lr=add[0], reason=add[1], best=best, lower=lower, upper=upper)
    return dict(kind="done", **decide_center(points))


# ----------------------------------------------------------------------------- rules E, F, G, H

def radius(runs):
    """Rule E: for each run (each line's best point by V15, and ewa65k) delta = (the least of the 7 restore versions)
    - (the least of the 7 keep versions) in the last step's row; restore when the mean is negative, keep when it is 0
    or more. runs: [dict(name, status, rows, max_steps)]."""
    rows = []
    with localcontext() as ctx:
        ctx.prec = 50
        for r in runs:
            if r["status"] != "complete":
                raise ValueError(f"{r.get('name')}: rule E needs a complete run, not {r['status']}")
            row = final_row(r["rows"], r["max_steps"])
            rmin = min(version_losses(row, ewa7("restore")).values())
            kmin = min(version_losses(row, ewa7("keep")).values())
            rows.append(dict(name=r.get("name"), restore_min=rmin, keep_min=kmin, delta=D(rmin) - D(kmin)))
        if not rows:
            raise ValueError("rule E needs its runs")
        mean = sum((x["delta"] for x in rows), Decimal(0)) / len(rows)
    chosen = "restore" if mean < 0 else "keep"
    return dict(deltas=[dict(x, delta=str(x["delta"])) for x in rows], mean=str(mean), radius=chosen)


def recenter(points):
    """After rule E: rule D again on the points scored by V8(the chosen radius); no run is added. A best point at an
    edge, or a neighbour that is not finite, gives that point with its mark (decide_center)."""
    _check_points(points)
    return decide_center(points)


def aux(scores):
    """Rule F: the multiplier of least score among x1 (line 3's best sweep run), x0.5 and x2, by V15; ties to x1,
    then x0.5, then x2; a run with no score (None) is never chosen. scores: {1.0: A, 0.5: A or None, 2.0: A or None}."""
    cands = [(scores[m], AUX_ORDER.index(m), m) for m in AUX_ORDER if scores.get(m) is not None]
    if not cands:
        raise ValueError("rule F needs at least one multiplier with a score")
    return dict(mult=min(cands)[2], scores={repr(m): scores.get(m) for m in AUX_ORDER})


def tau_top(runs, chosen_radius):
    """Rule G: in each run (each line's best point by V8, and ewa65k), the version of least loss in V8(radius); 0.9995
    is added when any of them is ewa0.999:<radius>. runs: [dict(name, status, rows, max_steps)]."""
    top = f"ewa{0.999!r}:{chosen_radius}"
    out = []
    for r in runs:
        v, loss = best_version(r, V8(chosen_radius))
        out.append(dict(name=r.get("name"), version=v, loss=loss))
    return dict(radius=chosen_radius, runs=out, top_version=top, add_09995=any(x["version"] == top for x in out))


def median_step_s(rows):
    xs = [r["step_s"] for r in rows if r["step"] > STEP_SKIP]
    if not xs:
        raise ValueError(f"no timing row after step {STEP_SKIP}")
    return statistics.median(xs)


def mode(norm_rows, det_rows, detcall, method_name):
    """Rule H: the medians of step_s from step 12 on of det's two runs; deterministic when t_det / t_norm <= 1.03 and
    the method line 1 uses (method_name: polar's chosen method, else "current") raised no exception in detcall; normal
    otherwise. The ratio is compared in decimals (t_det <= 1.03 x t_norm, both by their repr)."""
    t_norm, t_det = median_step_s(norm_rows), median_step_s(det_rows)
    rows = [m for m in detcall.get("methods", []) if m.get("name") == method_name]
    if len(rows) != 1:
        raise ValueError(f"detcall has {len(rows)} rows of {method_name!r}, one expected")
    ratio_ok = D(t_det) <= H_RATIO * D(t_norm)
    raised = bool(rows[0]["raised"])
    return dict(t_norm=t_norm, t_det=t_det, ratio=t_det / t_norm, ratio_ok=ratio_ok, method=method_name,
                method_raised=raised, mode="deterministic" if ratio_ok and not raised else "normal")


# ----------------------------------------------------------------------------- report only

def mid_row(rows, step, subset_m=I.VAL_SUBSET_M):
    found = [r for r in rows if "extra" in (r.get("kinds") or []) and r.get("step") == step
             and r.get("subset_m") == subset_m]
    if len(found) != 1:
        raise ValueError(f"{len(found)} extra val rows at step {step} on subset {subset_m}, one expected")
    return found[0]


def report_100m(runs, mid_step):
    """Report only (not a rule): of a line's complete runs, the best by V15 at the extra val of mid_step and at the
    last step (ties to the smaller LR). runs: [dict(name, lr, status, rows, max_steps)]."""
    done = [r for r in runs if r["status"] == "complete"]
    if not done:
        return dict(mid=None, final=None, same=None)
    at_mid = [(min(version_losses(mid_row(r["rows"], mid_step), V15).values()), r["lr"], r) for r in done]
    at_end = [(score(r, V15), r["lr"], r) for r in done]
    m, e = min(at_mid, key=lambda t: (t[0], t[1])), min(at_end, key=lambda t: (t[0], t[1]))
    return dict(mid=dict(lr=m[1], name=m[2].get("name")), final=dict(lr=e[1], name=e[2].get("name")),
                same=m[1] == e[1])
