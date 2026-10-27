"""exp03 TODO7: the comparison of the GNS estimates with TODO8's measured knee (spec 10-6 sec. 6, todo/todo7.md
"実測との比べ方" 1-11). No GPU: numpy and matplotlib.

    python scripts/track3_gns_analysis.py --ledger-dir $PROJECT/ledger/runs --kstar <todo8_kstar.csv>
        --border <todo8_border.json> [--results <dir>] [--figures <dir>]

Input: for each parent (TODO8 first run), the points of its latest valid complete TODO7 run ledger (mode run; the
pilot is kept for the record only), todo8_kstar.csv and todo8_border.json. Output: results/todo7_points.csv,
results/todo7_summary.json, figures/todo7_gns_vs_loss.png and figures/todo7_ratio.png.
1  the main estimate: parent 1x; the plain mean over j = 1 .. j* of the points, j* the first j whose probe val loss is
   at most 3.28; 1/2x, then 1/4x if 1x (1/2x) never reaches it; null if none does. B_S1 and B_simple, tokens.
2  its standard error from the 16 leave-one-block-out values of the same mean, sqrt(15/16 sum (theta_k - mean)^2);
   95% interval = estimate +- 1.96 SE.
3  the knee is determined only if todo8_border.json primary.first_above_0_6_status is "determined" and no pair from
   r(1/4) to that pair has an interval spanning 0.6; B_knee = the smaller batch of the pair. With "none_above", an
   interval of any of the 4 pairs that spans 0.6 makes it undetermined too.
4  c = B_knee / estimate and its interval; the range of each estimator's paper formula: (k, 2k] with k = 0.25 (SGD
   form) or the root of (1 - y)^2 / (1 - y / sqrt 2)^2 = 0.6, B / N = 1 / y^2 (specSGD form), solved here by
   bisection; "一致" inside, "2倍以内" in [k/2, k] or (2k, 4k], "外れ" outside with its direction and factor.
5  one-sided: the first pair already above 0.6 gives c > k at 131,072; no pair above gives c <= k at 1,048,576.
6  undetermined: the number of pairs whose measured r interval holds the r each formula predicts from the estimate.
7  which estimator is nearer: only when one is "一致" and the other "外れ".
8  sensitivity, 9 and 10 record only, as todo7.md lists them.
"""
import argparse
import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(HERE))
import track3_gns_ledger as GL  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402

TARGET = 3.28
BASE = 524288
SEQ = 1024
R_LINE = 0.6
Z = 1.96
N_BLOCKS = 16
ESTIMATORS = ("b_s1", "b_simple")
PARENT_ORDER = (BASE, BASE // 2, BASE // 4)  # 1x, then 1/2x, then 1/4x (todo7.md, 1)
ONE_SIDED = {"first": BASE // 4, "none": 2 * BASE}  # todo7.md, 6
KAPPA_CBS, THETA = 379.7, 0.6  # todo7.md, 10: Naganuma et al.'s B_CBS(kappa = 0.9) and theta = 0.6
CUMULATIVE = 1.2  # todo7.md, 11: Zhang et al.'s 20%


# ----------------------------------------------------------------------------- the formulas (todo7.md, 4 and 7)

def r_sgd(B, N):
    """r(b) = K*(2b) / K*(b) of the SGD form, steps proportional to 1 + N / B."""
    return (2 * B + N) / (2 * (B + N))


def r_spec(B, N):
    """r(b) of the specSGD form, steps proportional to 1 / (1 - sqrt(N / B))^2; None for B <= N."""
    if B <= N:
        return None
    return (1 - math.sqrt(N / B)) ** 2 / (1 - math.sqrt(N / (2 * B))) ** 2


def solve_k(r, lo, hi, line=R_LINE, tol=1e-15):
    """The ratio B / N at which r(B, N = 1) = line, by bisection (r increases with B / N on [lo, hi])."""
    f = lambda x: r(x, 1.0) - line  # noqa: E731
    if not f(lo) < 0 < f(hi):
        raise ValueError(f"no root of r = {line} in [{lo}, {hi}]")
    while hi - lo > tol * hi:
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


K_SIMPLE = solve_k(r_sgd, 1e-6, 100.0)
K_S1 = solve_k(lambda b, n: r_spec(b, n) if b > n else 0.0, 1.0 + 1e-9, 100.0)
K_OF = {"b_simple": K_SIMPLE, "b_s1": K_S1}
R_OF = {"b_simple": r_sgd, "b_s1": r_spec}


def judge(c, k):
    """todo7.md, 5: (verdict, direction, factor) of c against (k, 2k]."""
    if c is None:
        return None, None, None
    if k < c <= 2 * k:
        return "一致", None, None
    if k / 2 <= c <= k:
        return "2倍以内", "below", k / c
    if 2 * k < c <= 4 * k:
        return "2倍以内", "above", c / (2 * k)
    if c < k / 2:
        return "外れ", "below", k / c
    return "外れ", "above", c / (2 * k)


def edges_spanned(lo, hi, k):
    """The edges of (k, 2k] that the interval [lo, hi] spans."""
    if lo is None or hi is None:
        return []
    return [e for e in (k, 2 * k) if lo <= e <= hi]


# ----------------------------------------------------------------------------- the points

def value(point, est, field="main", index=None):
    """An estimator's value in tokens from a point (main, a jackknife entry, an R check, the lower or opposite one)."""
    if field == "main":
        return point["main"].get(f"{est}_tokens")
    if field == "jackknife":
        return point["jackknife"][index].get(f"{est}_tokens")
    if field == "r_check":
        return next(x for x in point["r_check"] if x["R"] == index).get(f"{est}_tokens")
    if field == "corr":
        return point["main"].get("b_simple_corr_tokens")
    if field == "lower":
        return point["lower"].get("b_s1_low_tokens")
    if field == "opposite":
        return (point.get("opposite") or {}).get("b_s1_col_tokens")
    raise ValueError(field)


def jstar(points):
    """The first j whose val loss is at most 3.28, or None."""
    return next((p["j"] for p in sorted(points, key=lambda p: p["j"]) if p["val_loss"] <= TARGET), None)


def mean_of(xs):
    return None if not xs or any(x is None for x in xs) else sum(xs) / len(xs)


def jackknife_se(thetas):
    """sqrt((n - 1) / n sum (theta_k - mean)^2), None if a value is missing."""
    if not thetas or any(t is None for t in thetas):
        return None
    n = len(thetas)
    m = sum(thetas) / n
    return math.sqrt((n - 1) / n * sum((t - m) ** 2 for t in thetas))


def window(points, j_last, keep=lambda p: True):
    return [p for p in sorted(points, key=lambda p: p["j"]) if p["j"] <= j_last and keep(p)]


def averaged(points, est, field="main", index=None):
    """The mean over the points and its jackknife SE and 95% interval (main field only)."""
    m = mean_of([value(p, est, field, index) for p in points])
    out = dict(value=m, n_points=len(points), steps=[p["step"] for p in points])
    if field == "main":
        thetas = [mean_of([value(p, est, "jackknife", k) for p in points]) for k in range(N_BLOCKS)]
        se = jackknife_se(thetas)
        out.update(jackknife=thetas, se=se, low=None if m is None or se is None else m - Z * se,
                   high=None if m is None or se is None else m + Z * se)
    return out


def main_parent(by_batch):
    """(parent batch, j*, reason) of todo7.md, 1."""
    tried = []
    for b in PARENT_ORDER:
        pts = by_batch.get(b)
        if not pts:
            tried.append(f"{Fraction(b, BASE)}x has no points")
            continue
        j = jstar(pts)
        if j is not None:
            return b, j, "; ".join(tried) or None
        tried.append(f"{Fraction(b, BASE)}x never reaches {TARGET}")
    return None, None, "; ".join(tried)


# ----------------------------------------------------------------------------- the knee (todo7.md, 2, 6, 7)

def spans(iv):
    return iv is not None and iv[0] is not None and iv[1] is not None and iv[0] <= R_LINE <= iv[1]


def knee(border):
    """dict(case, pair, b_knee_tokens, reason): case determined, one_sided_first, one_sided_none or undetermined."""
    pr = border["primary"]
    status, first = pr.get("first_above_0_6_status"), pr.get("first_above_0_6")
    pairs = [e["pair"] for e in pr.get("expected_pairs", [])]
    r_by = {x["pair"]: x for x in pr.get("r", [])}
    if status == "none_above":
        # todo7.md, 7: with no pair above 0.6, every one of the 4 pairs is "up to the main pair"
        spanned = [p for p in pairs if spans(r_by.get(p, {}).get("interval"))]
        if spanned:
            return dict(case="undetermined", pair=None, b_tokens=None,
                        reason=f"no pair is above {R_LINE}, but the intervals of {spanned} span {R_LINE}")
        return dict(case="one_sided_none", pair=None, b_tokens=ONE_SIDED["none"],
                    reason="no pair is above 0.6: c <= k at 1,048,576 tokens")
    if status != "determined" or first not in pairs:
        return dict(case="undetermined", pair=None, b_tokens=None, reason=f"first_above_0_6_status {status!r}")
    upto = pairs[:pairs.index(first) + 1]
    spanned = [p for p in upto if spans(r_by.get(p, {}).get("interval"))]
    if spanned:
        return dict(case="undetermined", pair=first, b_tokens=None,
                    reason=f"the intervals of {spanned} span {R_LINE} (up to the first pair {first})")
    b = next(e for e in pr["expected_pairs"] if e["pair"] == first)
    b_tokens = int(Fraction(b["batches"][0]) * BASE)
    if first == pairs[0]:
        return dict(case="one_sided_first", pair=first, b_tokens=ONE_SIDED["first"],
                    reason="the first pair is already above 0.6: c > k at 131,072 tokens")
    return dict(case="determined", pair=first, b_tokens=b_tokens, reason=None)


def compare(est, estimate, kn):
    """c, its interval, the verdict (or the one-sided check) of one estimator."""
    k = K_OF[est]
    N, lo, hi = estimate.get("value"), estimate.get("low"), estimate.get("high")
    out = dict(k=k, range=[k, 2 * k], case=kn["case"])
    if N is None or kn["b_tokens"] is None or N <= 0:
        return dict(out, c=None, note="no estimate" if N is None else kn["reason"])
    c = kn["b_tokens"] / N
    c_lo = kn["b_tokens"] / hi if hi and hi > 0 else None
    c_hi = kn["b_tokens"] / lo if lo and lo > 0 else None  # None: the interval reaches 0 or below
    out.update(c=c, c_low=c_lo, c_high=c_hi, b_tokens=kn["b_tokens"])
    if kn["case"] == "determined":
        verdict, direction, factor = judge(c, k)
        out.update(verdict=verdict, direction=direction, factor=factor,
                   interval_spans_edges=edges_spanned(c_lo, c_hi if c_hi is not None else math.inf, k))
    elif kn["case"] == "one_sided_first":
        out.update(inequality=f"c > {k}", consistent=c > k)
    elif kn["case"] == "one_sided_none":
        out.update(inequality=f"c <= {k}", consistent=c <= k)
    return out


def predicted_matches(est, N, border):
    """todo7.md, 7: for each measured pair, the r the formula predicts from N and whether the interval holds it."""
    rows = []
    for x in border["primary"].get("r", []):
        b = next(e for e in border["primary"]["expected_pairs"] if e["pair"] == x["pair"])
        B = float(Fraction(b["batches"][0]) * BASE)
        pred = None if N is None else R_OF[est](B, N)
        iv = x.get("interval") or [None, None]
        inside = pred is not None and iv[0] is not None and iv[0] <= pred <= iv[1]
        rows.append(dict(pair=x["pair"], batch_tokens=B, measured_r=x["r"], interval=iv, predicted_r=pred,
                         inside=inside))
    return dict(n_inside=sum(r["inside"] for r in rows), n_pairs=len(rows), pairs=rows)


def nearer(results):
    v = {est: results[est].get("verdict") for est in ESTIMATORS}
    if sorted(v.values(), key=str) == sorted(["一致", "外れ"]):
        return next(est for est, x in v.items() if x == "一致")
    return None


# ----------------------------------------------------------------------------- sensitivity and record only

def at_target(points, est):
    """The value at val loss 3.28 by linear interpolation between the two points that straddle it, or None."""
    pts = sorted(points, key=lambda p: p["j"])
    for a, b in zip(pts, pts[1:]):
        if a["val_loss"] > TARGET >= b["val_loss"]:
            va, vb = value(a, est), value(b, est)
            if va is None or vb is None:
                return None
            return va + (TARGET - a["val_loss"]) * (vb - va) / (b["val_loss"] - a["val_loss"])
    return None


def weighted(points, est, b_parent):
    """sum w_j N_j / sum w_j, w_j = 1 / (1 + N_j / B_parent) (McCandlish et al. app. D)."""
    vals = [value(p, est) for p in points]
    if not vals or any(v is None for v in vals):
        return None
    w = [1 / (1 + v / b_parent) for v in vals]
    return sum(wi * v for wi, v in zip(w, vals)) / sum(w)


def sensitivity(by_batch, parent, j, table):
    out = {}
    for b, pts in sorted(by_batch.items()):
        out[f"{Fraction(b, BASE)}x_at_3.28"] = {est: at_target(pts, est) for est in ESTIMATORS}
    if parent is None:
        return out
    pts = by_batch[parent]
    win = window(pts, j)
    K = pts[0]["train_steps"]
    cd = table[parent].cooldown_frac
    for est in ESTIMATORS:
        s = out.setdefault(est, {})
        s["each_j"] = [dict(j=p["j"], step=p["step"], val_loss=p["val_loss"], value=value(p, est)) for p in pts]
        s["without_j8"] = averaged(window(pts, min(j, 7)), est)["value"]
        s["before_cooldown"] = averaged(window(pts, j, lambda p: p["step"] <= (1 - cd) * K), est)
        s["before_cooldown"] = dict(value=s["before_cooldown"]["value"], steps=s["before_cooldown"]["steps"],
                                    cooldown_frac=cd)
        s["weighted"] = weighted(win, est, parent)
        for other in (BASE // 4, BASE // 2):
            o = by_batch.get(other)
            jo = jstar(o) if o else None
            s[f"parent_{Fraction(other, BASE)}x"] = None if jo is None else averaged(window(o, jo), est)["value"]
        s["R"] = {R: averaged(win, est, "r_check", R)["value"] for R in (256, 512, 1024)}
    out["b_s1"]["lower_denominator"] = averaged(win, "b_s1", "lower")["value"]
    out["b_s1"]["opposite"] = averaged(win, "b_s1", "opposite")["value"]
    out["b_simple"]["corrected"] = averaged(win, "b_simple", "corr")["value"]
    return out


def cumulative_knee(kstars):
    """todo7.md, 11: the first b with K*(b) / (K*(1/4) (1/4) / b) > 1.2 (base 1/4x); stops at a batch without K*."""
    q = BASE // 4
    if kstars.get(q) is None:
        return dict(b=None, reason="1/4x has no K*", ratios={})
    ratios = {}
    for b in sorted(x for x in kstars if x > q):
        if kstars[b] is None:
            return dict(b=None, reason=f"{Fraction(b, BASE)}x has no K* before a ratio above {CUMULATIVE}",
                        ratios=ratios)
        ratio = kstars[b] / (kstars[q] * q / b)
        ratios[str(Fraction(b, BASE))] = ratio
        if ratio > CUMULATIVE:
            return dict(b=str(Fraction(b, BASE)), batch_tokens=b, ratios=ratios, reason=None)
    return dict(b=None, reason=f"no batch above {CUMULATIVE}", ratios=ratios)


def record_only(estimates, kn, border, kstars):
    out = {}
    for est, other in (("b_simple", "b_s1"), ("b_s1", "b_simple")):
        N = estimates[est].get("value")
        c = kn["b_tokens"] / N if N and kn["b_tokens"] else None
        verdict = judge(c, K_OF[other]) if kn["case"] == "determined" else (None, None, None)
        out[f"{est}_with_{other}_formula"] = dict(c=c, k=K_OF[other], verdict=verdict[0], direction=verdict[1],
                                                  factor=verdict[2])
    bcrit = (border.get("recorded_only") or {}).get("bcrit_tokens")
    for est in ESTIMATORS:
        N = estimates[est].get("value")
        out[f"bcrit_over_{est}"] = bcrit / N if bcrit and N else None
    n1 = estimates["b_s1"].get("value")
    out["b_cbs_kappa_0_9_tokens"] = None if n1 is None else KAPPA_CBS * n1
    out["b_s1_over_theta_sq_tokens"] = None if n1 is None else n1 / THETA ** 2
    rq = next((x for x in border["primary"].get("r", []) if x["pair"] == "r(1/4)"), None)
    out["cumulative_knee"] = dict(cumulative_knee(kstars), r_quarter=rq and rq["r"],
                                  r_quarter_interval=rq and rq.get("interval"),
                                  note="the base is 1/4x; if 1/4x is not in the linear range (r(1/4) well below "
                                       "0.5), the base is lower and the conclusion of this definition can change")
    return out


# ----------------------------------------------------------------------------- the whole

def analyse(by_batch, border, kstars, table):
    parent, j, why = main_parent(by_batch)
    estimates = {}
    for est in ESTIMATORS:
        estimates[est] = averaged(window(by_batch[parent], j), est) if parent else dict(value=None)
    kn = knee(border)
    results = {est: compare(est, estimates[est], kn) for est in ESTIMATORS}
    if kn["case"] == "undetermined":
        for est in ESTIMATORS:
            results[est]["matches"] = predicted_matches(est, estimates[est].get("value"), border)
    return dict(parent_batch_tokens=parent, jstar=j, parent_note=why, estimates=estimates, knee=kn,
                results=results, nearer=nearer(results) if kn["case"] == "determined" else None,
                k_simple=K_SIMPLE, k_s1=K_S1, sensitivity=sensitivity(by_batch, parent, j, table),
                record_only=record_only(estimates, kn, border, kstars))


def point_rows(by_batch):
    rows = []
    for b, pts in sorted(by_batch.items()):
        for p in sorted(pts, key=lambda p: p["j"]):
            row = dict(parent_run_id=p["parent_run_id"], b=str(Fraction(b, BASE)), batch_tokens=b, step=p["step"],
                       j=p["j"], val_loss=p["val_loss"])
            for est in ESTIMATORS:
                v = value(p, est)
                se = jackknife_se([value(p, est, "jackknife", k) for k in range(N_BLOCKS)])
                row.update({f"{est}_tokens": v, f"{est}_se_tokens": se,
                            f"{est}_low_tokens": None if v is None or se is None else v - Z * se,
                            f"{est}_high_tokens": None if v is None or se is None else v + Z * se})
            check = p.get("val_loss_check") or {}
            row.update(b_simple_corr_tokens=value(p, "b_simple", "corr"), b_s1_low_tokens=value(p, "b_s1", "lower"),
                       b_s1_col_tokens=value(p, "b_s1", "opposite"),
                       denominator_undetermined=p.get("denominator_undetermined"),
                       eval_step=check.get("eval_step"), parent_val_loss=check.get("parent_val_loss"),
                       val_loss_diff=check.get("diff"),
                       min_eig_ratio=min(p.get("min_eig_ratios", {}).values(), default=None),
                       tr_col_rel_diff=(p.get("opposite") or {}).get("tr_col_vs_tr_max_rel_diff"))
            rows.append(row)
    return rows


def load_points(ledger_dir):
    """{parent batch tokens: points} of the latest valid complete run-mode TODO7 ledger of each parent."""
    best = {}
    for r in GL.valid7(ledger_dir):
        if r.get("mode") == "run" and r.get("status") == "complete":
            b = r["parent_batch_tokens"]
            if b not in best or int(r["job_id"]) > int(best[b]["job_id"]):
                best[b] = r
    out = {}
    for b, r in best.items():
        out[b] = [json.loads(Path(p).read_text()) for p in r["artifact_paths"] if Path(p).name.startswith("point_")]
    return out, {b: r["run_id"] for b, r in best.items()}


def read_kstars(path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ok = row["state"] == "identified" and row.get("kstar_steps")
            out[int(row["batch_tokens"])] = float(row["kstar_steps"]) if ok else None
    return out


# ----------------------------------------------------------------------------- the figures

COLORS = {131072: "#2a78d6", 262144: "#1aa37a", 524288: "#eb6834", 1048576: "#8b5cf6", 2097152: "#52514e"}


def plot(by_batch, border, summary, gns_png, ratio_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    for b, pts in sorted(by_batch.items()):
        pts = sorted(pts, key=lambda p: p["j"])
        for est, marker, ls in (("b_s1", "o", "-"), ("b_simple", "s", "--")):
            xs = [p["val_loss"] for p in pts if value(p, est)]
            ys = [value(p, est) for p in pts if value(p, est)]
            ax.plot(xs, ys, marker=marker, ls=ls, color=COLORS.get(b, "k"), ms=4, lw=1.2,
                    label=f"{Fraction(b, BASE)}x, {'B_S1 (nuclear)' if est == 'b_s1' else 'B_simple'}")
    ax.axvline(TARGET, color="#52514e", lw=0.8, ls=":", label=f"Val loss {TARGET:g} (target)")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Val loss at the saved step (probe), training proceeds to the right")
    ax.set_ylabel("Gradient noise scale (tokens, log scale)")
    ax.set_title("Gradient noise scale of the Muon matrices along the per-batch tuned MuonW runs")
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="best")
    fig.savefig(gns_png, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    rows = []
    for x in border["primary"].get("r", []):
        e = next(e for e in border["primary"]["expected_pairs"] if e["pair"] == x["pair"])
        rows.append((float(Fraction(e["batches"][0]) * BASE), x["r"], x.get("interval") or [None, None]))
    if rows:
        xs = [r[0] for r in rows]
        ys = [r[1] for r in rows]
        err = [[y - (iv[0] if iv[0] is not None else y) for _, y, iv in rows],
               [(iv[1] if iv[1] is not None else y) - y for _, y, iv in rows]]
        ax.errorbar(xs, ys, yerr=err, fmt="o", color="#0b0b0b", capsize=3, label="Measured r(b) = K*(2b)/K*(b), 95% CI")
    grid = [BASE / 4 * 2 ** (i / 20) for i in range(0, 61)]
    for est, ls, short, form in (("b_simple", "--", "B_simple", "SGD form"), ("b_s1", "-", "B_S1", "specSGD form")):
        N = summary["estimates"][est].get("value")
        if N:
            pred = [(B, R_OF[est](B, N)) for B in grid]
            pred = [(B, r) for B, r in pred if r is not None]
            if pred:
                ax.plot([B for B, _ in pred], [r for _, r in pred], ls=ls, lw=1.4,
                        label=f"Predicted from {short}, {form}")
            else:  # no batch of the grid above N (specSGD form): a legend entry without a line (spec 10-6 rev. 2)
                ax.plot([], [], ls="none", label=f"Predicted from {short}, {form}: none ({short} = {N / 1e6:.2f}M "
                        "tokens > every batch)")
    ax.axhline(R_LINE, color="#52514e", lw=0.8, ls=":", label="0.6 (knee rule)")
    ax.axhline(0.5, color="#a3a29d", lw=0.8, ls=":", label="0.5 (perfect scaling)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Smaller batch b of the pair (tokens per update)")
    ax.set_ylabel("Ratio of steps when the batch doubles, r(b)")
    ax.set_title("Measured r(b) (per-batch tuned MuonW) and r(b) predicted from the gradient noise scale")
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.savefig(ratio_png, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--kstar", required=True)
    ap.add_argument("--border", required=True)
    ap.add_argument("--results", default=str(EXP / "results"))
    ap.add_argument("--figures", default=str(EXP / "figures"))
    args = ap.parse_args(argv)
    by_batch, run_ids = load_points(args.ledger_dir)
    border = json.loads(Path(args.border).read_text())
    summary = analyse(by_batch, border, read_kstars(args.kstar), SL.tuned().TABLE)
    summary.update(todo7_run_ids={str(b): r for b, r in run_ids.items()}, generated_at=SL.now_text(),
                   inputs=dict(kstar=str(args.kstar), border=str(args.border), ledger_dir=str(args.ledger_dir)))
    res, figs = Path(args.results), Path(args.figures)
    res.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    rows = point_rows(by_batch)
    with open(res / "todo7_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["parent_run_id"])
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else v for k, v in r.items()})
    (res / "todo7_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    plot(by_batch, border, summary, figs / "todo7_gns_vs_loss.png", figs / "todo7_ratio.png")
    for est in ESTIMATORS:
        e, r = summary["estimates"][est], summary["results"][est]
        print(f"{est}: estimate {e.get('value')} tokens [{e.get('low')}, {e.get('high')}]; "
              f"knee {summary['knee']['case']}; c {r.get('c')} [{r.get('c_low')}, {r.get('c_high')}]; "
              f"{r.get('verdict') or r.get('inequality') or ''}")
    print(f"wrote {res}/todo7_points.csv, todo7_summary.json, {figs}/todo7_gns_vs_loss.png, todo7_ratio.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
