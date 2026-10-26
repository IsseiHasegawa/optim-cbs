"""exp03 TODO3: K* of each batch and the border Bcrit (spec 10-3 sec. 6, todo/todo3.md).

    python scripts/track3_sweep_fit.py --ledger-dir $PROJECT/ledger/runs --data-dir $PROJECT/data/track3/fineweb10B \
        --out-dir <dir>

The input and its premises are those of scripts/track3_sweep_plan.py (sec. 5.1), and each batch's state (identified,
censored, unidentified, unfittable, or still in progress: next or wait) is the plan's (sec. 5.4), which needs K_max
and so --data-dir (decided 2026-10-25: a batch still in progress must not be read as censored).
6.1  each batch with two or more K: L = alpha + beta ln K by least squares over all its points (1x: the 4 existing
     ones included), K* = exp((3.28 - alpha) / beta), the Fieller interval with sigma 0.0013 known, se(ln K*); recorded
     only: the residuals, their sigma sqrt(RSS / (n - 2)) (n >= 3), the points whose |residual| > 3 x 0.0013, K* of
     the fit of the points with |ln K - ln K*| <= 0.3, and K* at 3.29 and 3.27 where the points straddle them.
6.2  ln K*_b = ln(a + c / B) over the identified batches, weights 1 / se(ln K*_b)^2, by Gauss-Newton from the weighted
     linear least squares of K* on 1 / B; Bcrit = c / a tokens, B* = c / (5 a) + 1.2 x 131,072 tokens; the chi^2 of
     the residuals with n - 2 degrees of freedom; r(b) = K*(2b) / K*(b); diagnostics.
6.3  parametric bootstrap: 10,000 draws of numpy default_rng(20261025); in each, every run's loss is its batch's fitted
     value + N(0, sigma^2) (one row of a draws x runs array, runs in the order of todo3_runs.csv), 6.1 and 6.2 again.
     Intervals are the 2.5% and 97.5% quantiles of the draws in which every identified batch has a K* and a, c > 0
     (for r: the draws in which both K* exist). A draw fails if a batch's beta >= 0, its K* is beyond floats (beta
     near 0), the fit of a + c / B does not converge, a <= 0 or c <= 0; each is counted.
Status of the main result: in_progress (a batch whose plan state is next, wait or cannot_plan; Bcrit, B* and the
rest are then given for reference only) before unidentified (two or more censored batches, or fewer than 3
identified) before not_summarized (a <= 0, c <= 0 or p < 0.05: このモデルではCBSを要約できない) before unidentified (more than 2.5% of the
draws failed) before identified.
Writes todo3_runs.csv, todo3_kstar.csv and todo3_border.json to --out-dir. numpy only (no scipy, no torch).

--todo todo8 (exp03 TODO8, spec 10-5 sec. 9): the input of track3_sweep_plan.py --todo todo8 (no existing point) and the
same 6.1 and 6.3 (the same draws). todo8_border.json has
    primary        K* and its interval per batch; r(b) = K*(2b) / K*(b) and its bootstrap interval; expected_pairs (the
                   4 pairs of neighbouring batches of the table, smallest first) and missing_pairs (those without r(b),
                   with the state of each batch that is not identified); first_above_0_6 and its status (revision 1,
                   todo8.md revision 2): the pairs are read smallest first, and the first whose point estimate is
                   above 0.6 is "determined" only if no pair before it is missing; a missing pair met first gives null,
                   "undetermined: missing pairs"; all 4 present and none above gives null, "none_above";
                   first_above_0_6_among_available, the first above 0.6 among the pairs there are (for reference,
                   not the main result); not_determined_within_error and its flags, every pair whose interval spans
                   0.6 (the r flags of TODO3); status in_progress while a batch is next, wait or cannot_plan (the
                   values are then for reference)
    secondary      the pairs whose whole interval is above 0.5
    e4             for each pair whose whole interval is below 0.5 (decision E4): K* / dang_steps, hparams_match and the
                   discarded tokens of each run of both batches, and the widths of the intervals
    recorded_only  Bcrit, B* and the rest of 6.2, with TODO3's status and reasons (the same functions); not the main
                   reading
and writes todo8_runs.csv, todo8_kstar.csv (with kstar_over_dang_steps), todo8_border.json and todo8_repro.csv (the
reproduction check of track3_sweep_plan.py).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_sweep_ledger as SL  # noqa: E402
import track3_sweep_plan as P  # noqa: E402

N_BOOT, SEED = 10_000, 20261025
B_REF = 131_072  # 1/4x, Zhang et al.'s 256 sequences x 512 tokens; not changed when 1/8x is added
WINDOW = 0.3
SIDE_TARGETS = (3.29, 3.27)
P_MIN, FAIL_MAX = 0.05, 0.025
R_LINE, R_LINEAR = 0.6, 0.5
OUTLIER = 3  # x sigma
IN_PROGRESS = ("next", "wait", "cannot_plan")  # spec 10-3 sec. 6: the plan's states of a batch not finished


# ----------------------------------------------------------------------------- chi^2 (no scipy)

def chi2_sf(x, dof):
    """P(chi^2_dof > x): the regularized upper incomplete gamma Q(dof / 2, x / 2), by its series below a + 1 and its
    continued fraction above (Numerical Recipes 6.2)."""
    if dof <= 0:
        raise ValueError(f"dof {dof}")
    if x <= 0:
        return 1.0
    a, y = dof / 2, x / 2
    log_front = -y + a * math.log(y) - math.lgamma(a)
    if y < a + 1:
        term = total = 1 / a
        n = 1
        while abs(term) > abs(total) * 1e-16:
            term *= y / (a + n)
            total += term
            n += 1
        return max(0.0, 1 - total * math.exp(log_front))
    tiny = 1e-300
    b = y + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            break
    return math.exp(log_front) * h


# ----------------------------------------------------------------------------- 6.2: ln K* = ln(a + c / B)

def border_fit(batches, kstars, ses):
    """(a in steps, c in tokens x steps, chi^2) of the weighted fit, or None if it does not converge (or a K* of a
    bootstrap draw is too large for floats). In units of u = B / 524,288 so that the two parameters are of similar
    size."""
    try:
        return _border_fit(batches, kstars, ses)
    except (OverflowError, ZeroDivisionError):
        return None


def _border_fit(batches, kstars, ses):
    u = [b / P.BASE for b in batches]
    y = [math.log(k) for k in kstars]
    w = [1 / s ** 2 for s in ses]

    def chi2(a, c):
        s = 0.0
        for ui, yi, wi in zip(u, y, w):
            m = a + c / ui
            if m <= 0:
                return math.inf
            s += wi * (yi - math.log(m)) ** 2
        return s

    # the start: weighted linear least squares of K* on 1 / u, weights 1 / (K* se)^2 (var K* ~ (K* se(ln K*))^2)
    wl = [1 / (k * s) ** 2 for k, s in zip(kstars, ses)]
    sw = sum(wl)
    sx = sum(wi / ui for wi, ui in zip(wl, u))
    sy = sum(wi * k for wi, k in zip(wl, kstars))
    sxx = sum(wi / ui ** 2 for wi, ui in zip(wl, u))
    sxy = sum(wi * k / ui for wi, k, ui in zip(wl, kstars, u))
    det = sw * sxx - sx * sx
    starts = []
    if det > 0:
        c0 = (sw * sxy - sx * sy) / det
        starts.append(((sy - c0 * sx) / sw, c0))
    starts.append((sum(kstars) / len(kstars), 0.0))  # always inside the domain
    a, c = next(((a0, c0) for a0, c0 in starts if math.isfinite(chi2(a0, c0))), (None, None))
    if a is None:
        return None
    f = chi2(a, c)
    for _ in range(200):
        # normal equations of the linearized residuals sqrt(w) (y - ln m), d ln m / da = 1 / m, d ln m / dc = 1 / (u m)
        jaa = jac = jcc = ga = gc = 0.0
        for ui, yi, wi in zip(u, y, w):
            m = a + c / ui
            r, da, dc = yi - math.log(m), 1 / m, 1 / (ui * m)
            jaa += wi * da * da
            jac += wi * da * dc
            jcc += wi * dc * dc
            ga += wi * da * r
            gc += wi * dc * r
        det = jaa * jcc - jac * jac
        if not det > 0:
            return None
        sa, sc = (jcc * ga - jac * gc) / det, (jaa * gc - jac * ga) / det
        t = 1.0
        while t > 1e-12:
            fn = chi2(a + t * sa, c + t * sc)
            if fn <= f:
                break
            t /= 2
        else:
            break  # no step lowers chi^2: at the minimum
        a, c, done = a + t * sa, c + t * sc, f - fn <= 1e-15 * max(f, 1e-300)
        f = fn
        if done:
            break
    return a, c * P.BASE, f


def border_values(a, c):
    """Bcrit = c / a and B* = c / (5 a) + 1.2 b_ref, in tokens."""
    return c / a, c / (5 * a) + 1.2 * B_REF


def grid_points(lo, hi):
    """How many batches 524,288 x 2^k (k an integer) lie in [lo, hi]."""
    if not (lo > 0 and hi >= lo):
        return 0
    return max(0, math.floor(math.log2(hi / P.BASE)) - math.ceil(math.log2(lo / P.BASE)) + 1)


def r_name(b):
    """r(b) = K*(2b) / K*(b), named by the smaller batch."""
    return f"r({P.b_text(b)})"


def quantiles(values):
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    if len(v) == 0:
        return None, None
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- 6.1

def fit_batch(points):
    """The record of 6.1 for one batch's points (two or more K)."""
    fit = P.ols(points)
    kstar = fit.kstar()
    interval = fit.fieller() if kstar is not None else None
    res = [p["L"] - fit.at(p["K"]) for p in points]
    out = dict(n=fit.n, alpha=fit.alpha, beta=fit.beta, kstar=kstar, kstar_low=interval[0] if interval else None,
               kstar_high=interval[1] if interval else None, se_ln_kstar=fit.se_ln_kstar(),
               residuals=[dict(K=p["K"], run_id=p["run_id"], residual=r) for p, r in zip(points, res)],
               resid_sigma=math.sqrt(sum(r * r for r in res) / (fit.n - 2)) if fit.n >= 3 else None,
               outliers=[p["run_id"] for p, r in zip(points, res) if abs(r) > OUTLIER * P.SIGMA],
               kstar_window=None, side={})
    if kstar is not None:
        near = [p for p in points if abs(math.log(p["K"]) - math.log(kstar)) <= WINDOW]
        if len({p["K"] for p in near}) >= 2:
            out["kstar_window"] = P.ols(near).kstar()
    for t in SIDE_TARGETS:
        if any(p["L"] > t for p in points) and any(p["L"] <= t for p in points):
            out["side"][str(t)] = dict(kstar=fit.kstar(t), se_ln_kstar=fit.se_ln_kstar(t))
    return fit, out


# ----------------------------------------------------------------------------- 6.3

def bootstrap(runs, fits, ident, n_boot=N_BOOT, seed=SEED):
    """runs: [(batch, K)] of every point, in the order of todo3_runs.csv (the columns of the draws); fits: {batch: Fit};
    ident: the identified batches."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, P.SIGMA, size=(n_boot, len(runs)))
    kst, ses, nonneg = {}, {}, {}
    for b in ident:
        cols = [i for i, (rb, _) in enumerate(runs) if rb == b]
        x = np.log(np.asarray([runs[i][1] for i in cols], dtype=float))
        y = np.asarray([fits[b].at(runs[i][1]) for i in cols]) + noise[:, cols]
        xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
        beta = ((y - y.mean(axis=1, keepdims=True)) * (x - xbar)).sum(axis=1) / sxx
        alpha = y.mean(axis=1) - beta * xbar
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            xs = np.where(beta < 0, (P.TARGET - alpha) / beta, np.nan)
            kst[b] = np.exp(xs)  # inf where beta is so near 0 that K* is beyond floats
            ses[b] = P.SIGMA / np.abs(beta) * np.sqrt(1 / len(cols) + (xs - xbar) ** 2 / sxx)
        nonneg[b] = beta >= 0
    fails = dict(beta_nonneg=0, kstar_not_finite=0, fit_failed=0, a_nonpos=0, c_nonpos=0)
    bcrit, bstar = [], []
    pairs = [(b, 2 * b) for b in ident if 2 * b in ident]
    r = {r_name(b): [] for b, _ in pairs}
    for i in range(n_boot):
        for b, b2 in pairs:
            if math.isfinite(kst[b][i]) and math.isfinite(kst[b2][i]):
                r[r_name(b)].append(float(kst[b2][i] / kst[b][i]))
        if any(nonneg[b][i] for b in ident):
            fails["beta_nonneg"] += 1
            continue
        if any(not math.isfinite(kst[b][i]) for b in ident):
            fails["kstar_not_finite"] += 1
            continue
        got = border_fit(ident, [float(kst[b][i]) for b in ident], [float(ses[b][i]) for b in ident])
        if got is None:
            fails["fit_failed"] += 1
            continue
        a, c, _ = got
        if a <= 0 or c <= 0:
            fails["a_nonpos" if a <= 0 else "c_nonpos"] += 1
            continue
        bc, bs = border_values(a, c)
        bcrit.append(bc)
        bstar.append(bs)
    failed = sum(fails.values())
    return dict(n=n_boot, seed=seed, n_ok=n_boot - failed, failures=fails, failed_fraction=failed / n_boot,
                bcrit=quantiles(bcrit), bstar=quantiles(bstar), r={k: quantiles(v) for k, v in r.items()},
                r_n={k: len(v) for k, v in r.items()})


# ----------------------------------------------------------------------------- the whole fit

def analyse(ledger_dir, data_dir, n_boot=N_BOOT, seed=SEED, todo="todo3"):
    """(runs rows, kstar rows, border dict); todo8 reads the TODO8 ledgers (spec 10-5 sec. 9)."""
    evaluate, load = (P.evaluate8, P.load8) if todo == "todo8" else (P.evaluate, P.load)
    plan = evaluate(ledger_dir, data_dir)
    points, _, recs = load(ledger_dir)
    states = {r["batch_tokens"]: r for r in plan["batches"]}
    batches = sorted(set(points) | set(states))
    fits, records, kstar_rows, runs_rows, runs = {}, {}, [], [], []
    for b in batches:
        ps = points.get(b, [])
        for p in ps:
            runs.append((b, p["K"]))
            runs_rows.append(dict(run_id=p["run_id"], name=p["name"], b=P.b_text(b), batch_tokens=b,
                                  train_steps=p["K"], final_val_loss=repr(p["L"]),
                                  side="above" if p["L"] > P.TARGET else "at_or_below", job_id=p["job"],
                                  commit=p["commit"] or ""))
        state = states.get(b, {}).get("state", "not_planned")
        row = dict(b=P.b_text(b), batch_tokens=b, n_points=len(ps), state=state)
        if len({p["K"] for p in ps}) >= 2:
            fit, rec = fit_batch(ps)
            fits[b], records[b] = fit, rec
            row.update(alpha=rec["alpha"], beta_per_ln_step=rec["beta"], kstar_steps=rec["kstar"],
                       kstar_low_steps=rec["kstar_low"], kstar_high_steps=rec["kstar_high"],
                       se_ln_kstar=rec["se_ln_kstar"], resid_sigma=rec["resid_sigma"],
                       kstar_window_steps=rec["kstar_window"],
                       kstar_3p29_steps=rec["side"].get("3.29", {}).get("kstar"),
                       kstar_3p27_steps=rec["side"].get("3.27", {}).get("kstar"))
        kstar_rows.append(row)

    ident = [b for b in batches if states.get(b, {}).get("state") == "identified"]
    censored = [dict(b=P.b_text(b), batch_tokens=b, state=states[b]["state"],
                     range=(f"K* > K_max {states[b]['k_max']} steps" if states[b]["state"] == "censored_above"
                            else f"K* < {min(p['K'] for p in points[b])} steps"))
                for b in batches if states.get(b, {}).get("state", "").startswith("censored")]
    border = dict(identified=[P.b_text(b) for b in ident], censored=censored,
                  states={P.b_text(b): states.get(b, {}).get("state", "not_planned") for b in batches})
    reasons = []
    if len(censored) >= 2:
        reasons.append(f"{len(censored)} censored batches (2 or more)")
    if len(ident) < 3:
        reasons.append(f"{len(ident)} identified batches (fewer than 3)")
    status = "unidentified" if reasons else None
    main_fit = border_fit(ident, [records[b]["kstar"] for b in ident],
                          [records[b]["se_ln_kstar"] for b in ident]) if len(ident) >= 2 else None
    if main_fit is not None:
        a, c, chi2 = main_fit
        dof = len(ident) - 2
        p = chi2_sf(chi2, dof) if dof >= 1 else None
        bc, bs = border_values(a, c) if a != 0 else (None, None)
        border.update(a_steps=a, c_tokens_steps=c, bcrit_tokens=bc, bstar_tokens=bs, b_ref_tokens=B_REF,
                      chi2=chi2, dof=dof, p=p,
                      border_residuals={P.b_text(b): math.log(records[b]["kstar"]) - math.log(a + c / b)
                                        for b in ident})
        bad = [x for x, cond in (("a <= 0", a <= 0), ("c <= 0", c <= 0),
                                 (f"p {p} < {P_MIN}", p is not None and p < P_MIN)) if cond]
        if bad and status is None:
            status = "not_summarized"
            reasons.append("the curve is not supported: " + ", ".join(bad) + " (このモデルではCBSを要約できない)")
    elif len(ident) >= 2:
        reasons.append("the fit of a + c / B did not converge")
        status = status or "not_summarized"
    if len(censored) == 1:
        reasons.append(f"one censored batch ({censored[0]['b']}x, {censored[0]['range']}) is left out of the fit")

    # r(b), the diagnostics
    ks = {b: records[b]["kstar"] for b in ident}
    r_rows = [dict(pair=r_name(b), r=ks[2 * b] / ks[b], above_0_6=ks[2 * b] / ks[b] > R_LINE)
              for b in ident if 2 * b in ks]
    quarter = next((x for x in r_rows if x["pair"] == r_name(P.BASE // 4)), None)
    pooled_chi2 = sum(sum((x["residual"] / P.SIGMA) ** 2 for x in rec["residuals"]) for rec in records.values())
    pooled_dof = sum(rec["n"] - 2 for rec in records.values())
    side_329 = [b for b in batches if b in records and "3.29" in records[b]["side"]
                and records[b]["side"]["3.29"]["kstar"] is not None]
    at_329 = None
    if len(side_329) >= 3:
        got = border_fit(side_329, [records[b]["side"]["3.29"]["kstar"] for b in side_329],
                         [records[b]["side"]["3.29"]["se_ln_kstar"] for b in side_329])
        at_329 = dict(batches=[P.b_text(b) for b in side_329],
                      bcrit_tokens=got[1] / got[0] if got and got[0] != 0 else None,
                      a_steps=got[0] if got else None, c_tokens_steps=got[1] if got else None)
    border["r"] = r_rows
    border["diagnostics"] = dict(
        r_quarter=dict(r=quarter["r"], vs_0_5=quarter["r"] - R_LINEAR) if quarter else None,
        kstar_rises=[x["pair"] for x in r_rows if x["r"] > 1],
        pooled_run_chi2=pooled_chi2, pooled_run_dof=pooled_dof,
        pooled_run_p=chi2_sf(pooled_chi2, pooled_dof) if pooled_dof >= 1 else None,
        pooled_resid_sigma=P.SIGMA * math.sqrt(pooled_chi2 / pooled_dof) if pooled_dof >= 1 else None,
        pooled_resid_sigma_over_2sigma=(P.SIGMA * math.sqrt(pooled_chi2 / pooled_dof) > 2 * P.SIGMA
                                        if pooled_dof >= 1 else None),
        bcrit_at_3_29=at_329)

    if len(ident) >= 2:
        boot = bootstrap(runs, fits, ident, n_boot, seed)
        border["bootstrap"] = boot
        if boot["failed_fraction"] > FAIL_MAX:
            reasons.append(f"{boot['failed_fraction']:.4f} of the bootstrap draws failed (more than {FAIL_MAX})")
            status = status or "unidentified"
        flags = []
        for name, iv in (("Bcrit", boot["bcrit"]), ("B*", boot["bstar"])):
            if iv[0] is not None and grid_points(*iv) >= 2:
                flags.append(f"the {name} interval {iv} spans {grid_points(*iv)} batches of the grid")
        for pair, iv in boot["r"].items():
            if iv[0] is not None and iv[0] <= R_LINE <= iv[1]:
                flags.append(f"the r({pair}) interval {iv} spans {R_LINE}")
        border["not_determined_within_error"] = bool(flags)
        border["not_determined_flags"] = flags
    else:
        border["bootstrap"] = dict(n=0, seed=seed, note="fewer than 2 identified batches")
        border["not_determined_within_error"] = None
    open_ = [(b, states[b]["state"]) for b in batches if states.get(b, {}).get("state") in IN_PROGRESS]
    if open_:
        reasons.insert(0, "batches still in progress: " + ", ".join(f"{P.b_text(b)}x {s}" for b, s in open_)
                       + "; the values are for reference only")
        status = "in_progress"
    border["status"] = status or "identified"
    border["reasons"] = reasons
    border["inputs_sha256"] = {r["run_id"]: SL.sha256_file(Path(ledger_dir) / f"{r['run_id']}.json") for r in recs}
    if todo == "todo3":
        border["existing_1x"] = [dict(name=n, run_id=rid, final_val_loss=L) for n, rid, _, L, _ in P.EXISTING_1X]
    border["generated_at"] = SL.now_text()
    return runs_rows, kstar_rows, border


# ----------------------------------------------------------------------------- TODO8 (spec 10-5 sec. 9)

RECORDED_ONLY = ("identified", "censored", "a_steps", "c_tokens_steps", "bcrit_tokens", "bstar_tokens", "b_ref_tokens",
                 "chi2", "dof", "p", "border_residuals", "diagnostics", "not_determined_within_error",
                 "not_determined_flags", "status", "reasons")


def width(iv):
    return None if iv is None or iv[0] is None else iv[1] - iv[0]


def first_above(expected, r_rows):
    """(first_above_0_6, its status) of spec 10-5 revision 1: the expected pairs smallest first; a pair above 0.6
    counts only if every pair before it has r(b)."""
    by_pair = {x["pair"]: x for x in r_rows}
    for e in expected:
        x = by_pair.get(e["pair"])
        if x is None:
            return None, "undetermined: missing pairs"
        if x["r"] > R_LINE:
            return e["pair"], "determined"
    return None, "none_above"


def analyse8(ledger_dir, data_dir, n_boot=N_BOOT, seed=SEED):
    """(runs rows, kstar rows, border dict, repro rows) of TODO8."""
    runs_rows, kstar_rows, border = analyse(ledger_dir, data_dir, n_boot, seed, todo="todo8")
    _, _, recs = P.load8(ledger_dir)
    table = P.tuned_table()
    for row in kstar_rows:
        dang = table[row["batch_tokens"]].dang_steps if row["batch_tokens"] in table else None
        row["dang_steps"] = dang
        k = row.get("kstar_steps")
        row["kstar_over_dang_steps"] = k / dang if k is not None and dang else None
    kst = {r["batch_tokens"]: r for r in kstar_rows}
    boot = border.get("bootstrap", {})
    r_rows = [dict(x, interval=list((boot.get("r") or {}).get(x["pair"], (None, None)))) for x in border["r"]]
    states = {r["batch_tokens"]: r["state"] for r in kstar_rows}
    expected = [dict(pair=r_name(b), batches=[P.b_text(b), P.b_text(2 * b)], batch_tokens=[b, 2 * b])
                for b in sorted(table) if 2 * b in table]
    have = {x["pair"] for x in r_rows}
    missing = []
    for e in expected:
        if e["pair"] in have:
            continue
        open_ = {P.b_text(b): states.get(b, "not_planned") for b in e["batch_tokens"]
                 if states.get(b) != "identified"}
        missing.append(dict(pair=e["pair"], batches=e["batches"], not_identified=open_,
                            reason=", ".join(f"{b}x {st}" for b, st in open_.items())))
    first, first_status = first_above(expected, r_rows)
    among = next((x["pair"] for x in r_rows if x["r"] > R_LINE), None)
    flags = [f"the {x['pair']} interval {x['interval']} spans {R_LINE}" for x in r_rows
             if x["interval"][0] is not None and x["interval"][0] <= R_LINE <= x["interval"][1]]
    still = border["status"] == "in_progress"
    primary = dict(
        status="in_progress" if still else "done",
        reasons=[border["reasons"][0]] if still else [],
        kstar=[{k: r.get(k) for k in ("b", "batch_tokens", "state", "n_points", "kstar_steps", "kstar_low_steps",
                                      "kstar_high_steps", "dang_steps", "kstar_over_dang_steps")} for r in kstar_rows],
        r=r_rows, expected_pairs=[{k: e[k] for k in ("pair", "batches")} for e in expected], missing_pairs=missing,
        first_above_0_6=first, first_above_0_6_status=first_status, first_above_0_6_among_available=among,
        not_determined_within_error=bool(flags), not_determined_flags=flags,
        bootstrap={k: boot.get(k) for k in ("n", "seed", "n_ok", "r_n")})
    secondary = dict(above_0_5=[x["pair"] for x in r_rows
                                if x["interval"][0] is not None and x["interval"][0] > R_LINEAR])

    by_batch = {}
    for r in recs:
        by_batch.setdefault(r["batch_tokens"], []).append(r)
    pair_batch = {r_name(b): b for b in kst}
    e4 = []
    for x in r_rows:
        if x["interval"][1] is None or not x["interval"][1] < R_LINEAR:
            continue
        lo_b = pair_batch[x["pair"]]
        sides = []
        for b in (lo_b, 2 * lo_b):
            row = kst[b]
            sides.append(dict(
                b=P.b_text(b), batch_tokens=b, kstar_over_dang_steps=row.get("kstar_over_dang_steps"),
                hparams_match={r["run_id"]: r.get("hparams_match") for r in by_batch.get(b, [])},
                discarded_fraction_of_consumed={
                    r["run_id"]: (r["discarded_tokens"] / (r["train_steps"] * r["batch_tokens"])
                                  if isinstance(r.get("discarded_tokens"), int) else None)
                    for r in by_batch.get(b, [])},
                kstar_interval_steps=[row.get("kstar_low_steps"), row.get("kstar_high_steps")],
                kstar_interval_width_steps=(row["kstar_high_steps"] - row["kstar_low_steps"]
                                            if row.get("kstar_low_steps") is not None else None)))
        e4.append(dict(pair=x["pair"], r=x["r"], interval=x["interval"], r_interval_width=width(x["interval"]),
                       batches=sides))
    recorded = {k: border[k] for k in RECORDED_ONLY if k in border}
    recorded["bootstrap"] = {k: boot.get(k) for k in ("n", "seed", "n_ok", "failures", "failed_fraction", "bcrit",
                                                      "bstar")}
    out = dict(todo="todo8", states=border["states"], primary=primary, secondary=secondary, e4=e4,
               recorded_only=recorded, inputs_sha256=border["inputs_sha256"], generated_at=border["generated_at"])
    repro = P.repro_rows(recs)
    return runs_rows, kstar_rows, out, repro


RUN_COLS = ("run_id", "name", "b", "batch_tokens", "train_steps", "final_val_loss", "side", "job_id", "commit")
KSTAR_COLS = ("b", "batch_tokens", "n_points", "alpha", "beta_per_ln_step", "kstar_steps", "kstar_low_steps",
              "kstar_high_steps", "state", "se_ln_kstar", "resid_sigma", "kstar_window_steps", "kstar_3p29_steps",
              "kstar_3p27_steps")


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in cols})


REPRO_COLS = ("b", "batch_tokens", "train_steps", "run_id", "final_val_loss", "dang_val_loss", "diff",
              "abs_diff_over_sqrt2", "verdict")
KSTAR_COLS8 = KSTAR_COLS + ("dang_steps", "kstar_over_dang_steps")


def main8(args):
    try:
        runs_rows, kstar_rows, border, repro = analyse8(args.ledger_dir, args.data_dir)
    except (P.PlanError, SL.LedgerError, OSError, ValueError) as e:
        print(f"ERROR: {e}; nothing is written", file=sys.stderr)
        return 1
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "todo8_runs.csv", RUN_COLS, runs_rows)
    write_csv(out / "todo8_kstar.csv", KSTAR_COLS8, kstar_rows)
    write_csv(out / "todo8_repro.csv", REPRO_COLS, repro)
    with open(out / "todo8_border.json", "w") as f:
        f.write(json.dumps(border, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    for r in kstar_rows:
        print(f"{r['b']}x: {r['state']}, n {r['n_points']}, K* {r.get('kstar_steps')} "
              f"[{r.get('kstar_low_steps')}, {r.get('kstar_high_steps')}], K* / dang_steps "
              f"{r.get('kstar_over_dang_steps')}")
    pr = border["primary"]
    missing = "; ".join(f"{m['pair']} ({m['reason']})" for m in pr["missing_pairs"]) or "none"
    print(f"primary: {pr['status']}; first r above {R_LINE}: {pr['first_above_0_6']} "
          f"({pr['first_above_0_6_status']}; among the pairs there are: {pr['first_above_0_6_among_available']}); "
          f"missing pairs: {missing}; "
          f"not determined within error: {pr['not_determined_within_error']}; secondary (interval above "
          f"{R_LINEAR}): {border['secondary']['above_0_5']}; E4 pairs: {[x['pair'] for x in border['e4']]}")
    for x in repro:
        print(f"reproduction {x['b']}x: {x['final_val_loss']!r} vs {x['dang_val_loss']}: {x['verdict']}")
    print(f"wrote {out}/todo8_runs.csv, todo8_kstar.csv, todo8_border.json, todo8_repro.csv")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--todo", choices=("todo3", "todo8"), default="todo3")
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    if args.todo == "todo8":
        return main8(args)
    try:
        runs_rows, kstar_rows, border = analyse(args.ledger_dir, args.data_dir)
    except (P.PlanError, SL.LedgerError, OSError, ValueError) as e:
        print(f"ERROR: {e}; nothing is written", file=sys.stderr)
        return 1
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "todo3_runs.csv", RUN_COLS, runs_rows)
    write_csv(out / "todo3_kstar.csv", KSTAR_COLS, kstar_rows)
    with open(out / "todo3_border.json", "w") as f:
        f.write(json.dumps(border, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    for r in kstar_rows:
        print(f"{r['b']}x: {r['state']}, n {r['n_points']}, K* {r.get('kstar_steps')} "
              f"[{r.get('kstar_low_steps')}, {r.get('kstar_high_steps')}]")
    print(f"border: {border['status']}, Bcrit {border.get('bcrit_tokens')} tokens, B* {border.get('bstar_tokens')} "
          f"tokens; {'; '.join(border['reasons']) or 'no reason against'}")
    print(f"wrote {out}/todo3_runs.csv, todo3_kstar.csv, todo3_border.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
