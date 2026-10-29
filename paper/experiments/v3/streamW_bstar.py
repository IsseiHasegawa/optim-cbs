"""Stream W stage 1: the interpolated knee b* of MuonW (exp03 TODO8) and its 95% interval.

    python3 paper/experiments/v3/streamW_bstar.py        (run from the repository root; numpy only)

Inputs, read only (TODO8's committed results):
    experiments/exp03_track3_baseline/results/todo8_runs.csv   the 10 runs (batch, K, final val loss), in this order
    experiments/exp03_track3_baseline/results/todo8_kstar.csv  K* and se(ln K*) of TODO8's fit (scripts/track3_sweep_fit.py 6.1)
    experiments/exp03_track3_baseline/results/todo8_border.json  r(b) and its bootstrap interval (used only to check)
Output: paper/experiments/v3/results/streamW_bstar.json

Definitions (plan sec. 3.1 and TODO8 decision E3; marked [proposal] where neither says it):
  K*(b)   from TODO8 as it is (L = alpha + beta ln K over the batch's runs, K* = exp((3.28 - alpha) / beta)).
  r(b)    = K*(2b) / K*(b) for the 4 neighbouring pairs, smallest first; the pair's coordinate is ln b, b the smaller
          batch (plan sec. 3.1 / V2). b* in the geometric-mean and the larger coordinate is b* x sqrt(2) and b* x 2,
          recorded only.
  b*      the first pair, smallest first, whose r is above 0.6 (TODO8: "above_0_6" is r > 0.6); b* is the linear
          interpolation in ln b between that pair and the one before it. If the first pair is already above 0.6 the
          draw is "below_range"; if no pair is above, "above_range" (b* > the last pair's coordinate). A draw in which
          r goes back to <= 0.6 after the first crossing is counted as "recrossing" (b* is still the first crossing).
Intervals (README_JA.md 5.4-1, decided 2026-10-28, O4; implementation detail [proposal, 2026-10-29]): a draw's value
  is b* if it is inside the range, 0 if it falls below the range ("below_range") and +inf if above ("above_range");
  a draw without a K* for some batch ("no_kstar") is undetermined. If undetermined draws exceed 2.5% the interval is
  undetermined; otherwise it is the 2.5% and 97.5% quantiles of the other draws, 0 and +inf included, by numpy's
  default (linear) interpolation, an interpolation that involves +inf being +inf. With no 0, +inf or undetermined
  draw this equals the quantiles of the draws inside the range (the 2026-10-28 version of this script; both kept).
  (a) plan V2: ln K*(b) ~ N(ln K*hat, se(ln K*)^2), independent across b.  [proposal: draws and seeds below]
  (b) TODO8's parametric bootstrap exactly (track3_sweep_fit.py 6.3): numpy default_rng(20261025), 10,000 draws, each
      run's loss = its batch's fitted value + N(0, 0.0013^2), runs in the order of todo8_runs.csv, refit per batch.
      Check: its r(b) quantiles must equal todo8_border.json's.
Counterfactual, recorded only (2026-10-29, audit A S1): MuonW's lengths followed TODO8's rule (doubling up to K_max);
  the plan (sec. 3.1) capped the unreached side of stage 2 at 1.3x the first run, a cap that decision W12 (2026-10-29)
  removed, in part because of this calculation (README_JA.md 5.2-2). Under that cap the 4x batch (first run
  K = 813) would end as "not reached" with K* > floor(1.3 x 813) = 1,056, so r(2) would be a lower bound
  1,056 / K*(2x) and, per README_JA.md 5.3-1, "undecided" unless that bound exceeds 0.6. The same draws of (b) are
  reclassified with this rule to count how many would leave b* undetermined.
"""
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments/exp03_track3_baseline/results"
OUT = ROOT / "paper/experiments/v3/results/streamW_bstar.json"
TARGET, SIGMA, THRESH = 3.28, 0.0013, 0.6
BATCHES = [131072, 262144, 524288, 1048576, 2097152]
NAMES = {131072: "1/4", 262144: "1/2", 524288: "1", 1048576: "2", 2097152: "4"}
A_RUNS = [dict(n=10_000, seed=20261025), dict(n=100_000, seed=20261029)]  # [proposal]
B_RUN = dict(n=10_000, seed=20261025)  # TODO8 6.3


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_runs():
    with open(RES / "todo8_runs.csv") as f:
        return [(int(r["batch_tokens"]), int(r["train_steps"]), float(r["final_val_loss"])) for r in csv.DictReader(f)]


def read_kstar():
    with open(RES / "todo8_kstar.csv") as f:
        return {int(r["batch_tokens"]): (float(r["kstar_steps"]), float(r["se_ln_kstar"])) for r in csv.DictReader(f)}


def knee(lnk):
    """lnk: (n, 5) array of ln K* by batch. Returns status array, b* array (tokens, nan unless 'ok'), recrossing mask."""
    lnb = np.log(np.asarray(BATCHES[:-1], dtype=float))
    r = np.exp(lnk[:, 1:] - lnk[:, :-1])  # (n, 4)
    above = r > THRESH
    n = r.shape[0]
    status = np.full(n, "above_range", dtype=object)
    bstar = np.full(n, np.nan)
    recross = np.zeros(n, dtype=bool)
    finite = np.all(np.isfinite(r), axis=1)
    status[~finite] = "no_kstar"
    first = np.where(above.any(axis=1), above.argmax(axis=1), -1)
    for i in range(n):
        if not finite[i] or first[i] < 0:
            continue
        k = first[i]
        if k == 0:
            status[i] = "below_range"
            continue
        t = (THRESH - r[i, k - 1]) / (r[i, k] - r[i, k - 1])
        bstar[i] = math.exp(lnb[k - 1] + t * (lnb[k] - lnb[k - 1]))
        status[i] = "ok"
        recross[i] = bool((~above[i, k + 1:]).any())
    return status, bstar, recross, r


def quantile_ext(v, q):
    """numpy's default (linear) quantile on the extended reals; an interpolation that involves +inf is +inf."""
    v = np.sort(np.asarray(v, dtype=float))
    if np.all(np.isfinite(v)):
        return float(np.percentile(v, q))
    h = (len(v) - 1) * q / 100.0
    i = int(math.floor(h))
    f = h - i
    lo, hi = v[i], v[min(i + 1, len(v) - 1)]
    if math.isinf(lo) or (f > 0 and math.isinf(hi)):
        return math.inf
    return float(lo + f * (hi - lo))


def summarize(status, bstar, recross):
    ok = status == "ok"
    counts = {s: int((status == s).sum()) for s in ("ok", "below_range", "above_range", "no_kstar", "undetermined",
                                                     "between_coordinates")}
    n = int(len(status))
    undet = ~np.isin(status, ["ok", "below_range", "above_range"])  # no value: counted as undetermined
    vals = np.where(status == "below_range", 0.0, np.where(status == "above_range", math.inf, bstar))[~undet]
    if undet.sum() > 0.025 * n:
        rule = dict(status="undetermined", quantiles_2p5_97p5_tokens=None)
    else:
        rule = dict(status="ok", quantiles_2p5_97p5_tokens=[quantile_ext(vals, 2.5), quantile_ext(vals, 97.5)])
    rule["undetermined_fraction"] = float(undet.sum() / n)
    inside = [float(x) for x in np.percentile(bstar[ok], [2.5, 97.5])] if ok.any() else None
    return dict(quantiles_2p5_97p5_tokens=rule["quantiles_2p5_97p5_tokens"], interval_rule_5_4_1=rule,
                quantiles_inside_range_only_tokens=inside,
                median_tokens=float(np.median(bstar[ok])) if ok.any() else None,
                counts=counts, recrossing=int(recross.sum()), n=n)


def knee_cap13(lnk, kcap4):
    """Counterfactual: K*(4x) is a lower bound kcap4 in every draw; r(2) is then the lower bound kcap4 / K*(2x).
    Pairs r(1/4), r(1/2), r(1) as in knee(); r(2) exceeds only if its lower bound is above 0.6, else undecided."""
    lnb = np.log(np.asarray(BATCHES[:-1], dtype=float))
    r = np.exp(lnk[:, 1:4] - lnk[:, 0:3])  # r(1/4), r(1/2), r(1)
    r2_lb = kcap4 / np.exp(lnk[:, 3])
    n = r.shape[0]
    status = np.full(n, "undetermined", dtype=object)
    bstar = np.full(n, np.nan)
    for i in range(n):
        if not (np.all(np.isfinite(r[i])) and np.isfinite(r2_lb[i])):
            status[i] = "no_kstar"
            continue
        above = list(r[i] > THRESH) + [bool(r2_lb[i] > THRESH)]
        decided = [True, True, True, bool(r2_lb[i] > THRESH)]
        for k in range(4):
            if not decided[k]:
                break  # an undecided pair before the knee leaves b* undetermined
            if above[k]:
                if k == 0:
                    status[i] = "below_range"
                elif k < 3:
                    t = (THRESH - r[i, k - 1]) / (r[i, k] - r[i, k - 1])
                    bstar[i] = math.exp(lnb[k - 1] + t * (lnb[k] - lnb[k - 1]))
                    status[i] = "ok"
                else:
                    status[i] = "between_coordinates"  # knee pair is a bound: no interpolation (5.3-3)
                break
        else:
            status[i] = "above_range"
    return status, bstar, r2_lb


def bootstrap_lnk(runs, n, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, SIGMA, size=(n, len(runs)))
    lnk = np.full((n, len(BATCHES)), np.nan)
    for j, b in enumerate(BATCHES):
        cols = [i for i, (rb, _, _) in enumerate(runs) if rb == b]
        x = np.log(np.asarray([runs[i][1] for i in cols], dtype=float))
        y0 = np.asarray([runs[i][2] for i in cols])
        xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
        beta0 = ((y0 - y0.mean()) * (x - xbar)).sum() / sxx
        alpha0 = y0.mean() - beta0 * xbar
        y = (alpha0 + beta0 * x) + noise[:, cols]
        beta = ((y - y.mean(axis=1, keepdims=True)) * (x - xbar)).sum(axis=1) / sxx
        alpha = y.mean(axis=1) - beta * xbar
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            lnk[:, j] = np.where(beta < 0, (TARGET - alpha) / beta, np.nan)
    return lnk


def main():
    runs, kst = read_runs(), read_kstar()
    border = json.loads((RES / "todo8_border.json").read_text())
    out = dict(script="paper/experiments/v3/streamW_bstar.py", definitions=__doc__.split("Definitions")[1].strip(),
               inputs={p: sha256(RES / p) for p in ("todo8_runs.csv", "todo8_kstar.csv", "todo8_border.json")},
               versions=dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine()))
    try:
        out["git_head"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                         text=True).stdout.strip()
    except OSError:
        out["git_head"] = None
    # point estimate
    lnk_hat = np.log(np.asarray([[kst[b][0] for b in BATCHES]]))
    status, bstar, recross, r = knee(lnk_hat)
    b0 = float(bstar[0])
    out["point"] = dict(kstar_steps={NAMES[b]: kst[b][0] for b in BATCHES},
                        se_ln_kstar={NAMES[b]: kst[b][1] for b in BATCHES},
                        r={f"r({NAMES[b]})": float(x) for b, x in zip(BATCHES[:-1], r[0])},
                        status=str(status[0]), bstar_tokens_smaller_coordinate=b0,
                        bstar_over_1x=b0 / 524288,
                        recorded_only=dict(bstar_tokens_geometric_coordinate=b0 * math.sqrt(2),
                                           bstar_tokens_larger_coordinate=b0 * 2))
    # (a) plan V2
    se = np.asarray([kst[b][1] for b in BATCHES])
    out["method_a_plan_v2"] = []
    for cfg in A_RUNS:
        rng = np.random.default_rng(cfg["seed"])
        lnk = lnk_hat + rng.normal(0.0, 1.0, size=(cfg["n"], len(BATCHES))) * se
        s, bs, rc, _ = knee(lnk)
        out["method_a_plan_v2"].append(dict(seed=cfg["seed"], **summarize(s, bs, rc)))
    # (b) TODO8's parametric bootstrap
    lnk = bootstrap_lnk(runs, B_RUN["n"], B_RUN["seed"])
    s, bs, rc, rr = knee(lnk)
    res_b = dict(seed=B_RUN["seed"], **summarize(s, bs, rc))
    mine = {}
    for j, b in enumerate(BATCHES[:-1]):
        v = rr[:, j][np.isfinite(rr[:, j])]
        mine[f"r({NAMES[b]})"] = [float(x) for x in np.percentile(v, [2.5, 97.5])]
    ref = {row["pair"]: row["interval"] for row in border["primary"]["r"]}
    res_b["check_r_intervals_vs_todo8_border"] = dict(
        mine=mine, todo8=ref, max_abs_diff=max(abs(mine[k][i] - ref[k][i]) for k in ref for i in (0, 1)))
    out["method_b_todo8_bootstrap"] = res_b
    # counterfactual (recorded only): stage 2's 1.3x cap applied to the 4x batch
    k1_4x = min(k for b, k, _ in runs if b == 2097152)
    kcap4 = math.floor(1.3 * k1_4x)
    x4 = np.log(np.asarray([k for b, k, _ in runs if b == 2097152], dtype=float))
    y4 = np.asarray([v for b, _, v in runs if b == 2097152])
    beta4 = ((y4 - y4.mean()) * (x4 - x4.mean())).sum() / ((x4 - x4.mean()) ** 2).sum()
    alpha4 = y4.mean() - beta4 * x4.mean()
    s_c, b_c, r2_lb = knee_cap13(lnk, kcap4)
    pt_c, _, r2_lb_pt = knee_cap13(lnk_hat, kcap4)
    out["counterfactual_stage2_cap_1p3"] = dict(
        note="recorded only; MuonW's runs followed TODO8's rule. 4x first run K=%d, cap K=%d" % (k1_4x, kcap4),
        fitted_loss_4x_at_cap=float(alpha4 + beta4 * math.log(kcap4)),
        point=dict(status=str(pt_c[0]), r2_lower_bound=float(r2_lb_pt[0])),
        r2_lower_bound_quantiles_2p5_97p5=[float(x) for x in np.percentile(r2_lb, [2.5, 97.5])],
        **summarize(s_c, b_c, np.zeros(len(s_c), dtype=bool)))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: out[k] for k in ("point", "method_a_plan_v2", "method_b_todo8_bootstrap",
                                          "counterfactual_stage2_cap_1p3")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
