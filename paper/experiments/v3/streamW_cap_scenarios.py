#!/usr/bin/env python3
"""Stream W, 2026-10-29: what a cap on the extension of K does to the knee b* and its interval, in scenario levels built
from MuonW's measured curve (TODO8). Recorded only: it supports the decision on the stage-2 cap (README_JA.md 8) and
is not a prediction for MuonH or KL-SOAP-H. It reads only TODO8's results; nothing of streams M and K.

Options compared
- cap_all:      no K beyond floor25(1.3 x the first length) on the unreached side, at every batch (plan 3-1).
- cap_but_top:  the same, except the largest measured batch, which may go to K_max (the earlier recommendation (ii)).
- no_cap:       TODO3 rule 3 (x2 per step) up to K_max at every batch, as in TODO3 2-d and TODO8 (the option (iv)).

Assumptions [assumption]
- A scenario level shifts MuonW's step-ratio curve along ln b: r_lvl(b) = r_MuonW(b / c), so the knee of the
  continuous curve is c times MuonW's (the b* interpolated on the measured grid is not exactly c times: at c = 0.66 it
  is 333,739 tokens, 0.697 times). r_MuonW is linear in log2 b through the four measured pairs (0.503, 0.536, 0.610,
  0.655 at 1/4x..2x), extended with the end slopes and kept in [0.5, 1].
- The level is anchored at 1x by e(1) = K*_lvl(1x) / 3250: 0.983 (stream M's run 1, 3.277372 at K = 3250, converted
  with the 1x slope 0.15134 of stream M's decision 15), 1.027 and 1.046 (that value times exp(0.009 / s) with s = 0.2165,
  MuonW's fitted 1x slope, or s = 0.15134; 0.009 is the larger excess loss of MuonH's levels in Dang et al.'s
  one-coordinate sweep at 512K). The other batches follow from r_lvl.
- Final loss of a run: L(K) = 3.28 + beta_b (ln K - ln K*_lvl(b)), beta_b = MuonW's fitted slope at that batch.
- Every level is computed with all five batches (the base-level design; plan 2 uses three or four at the other levels,
  and which neighbour is added is not fixed, so the largest measured batch can differ).
- Placement uses the batch's own slope and noiseless losses, not TODO3's beta_1 for the second run; an independent
  reviewer (agentId acc806f3da42bc3a7) recomputed with noise and TODO3's rule and found the same ordering of the options.
  Undetermined fractions near 2.5% depend on the seed (at c = 0.5, e(1) = 1.046: 2.28-2.76% over 20 seeds, reviewer).
- First lengths: Dang et al.'s reference steps 13000/6500/3250/1625/813 (token matched; TODO8 and the MuonH table).
- Placement: TODO3 rule 3 with the batch's own slope and noiseless losses (aim 3.275 from above, 3.285 from below),
  cut to K_ref/2..2 K_ref and to K_max (stream M decision 8, 95 shards, floored to 25), rounded to 25, at least 25 away
  from existing K; at most 4 new runs and a 5th at the largest allowed K. Under a cap, a batch whose run at the cap is
  above 3.28 is "not reached": its K* is the cap, a lower bound in every draw (README 5.4-1).
- Interval: README 5.3 and 5.4-1 (parametric bootstrap of the losses, 10,000 draws, sigma 0.0013, undetermined if more
  than 2.5% of the draws leave b* undetermined; "between coordinates" counts as undetermined).
- Cost: GPU hours = sum of K x t(b), t(b) = MuonW's seconds per step on one H100 (plan V5: 0.33/0.61/1.25/2.4/5.0).
"""
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments/exp03_track3_baseline/results"
OUT = ROOT / "paper/experiments/v3/results/streamW_cap_scenarios.json"

BATCHES = [131072, 262144, 524288, 1048576, 2097152]
NAMES = {131072: "1/4", 262144: "1/2", 524288: "1", 1048576: "2", 2097152: "4"}
K_FIRST = {131072: 13000, 262144: 6500, 524288: 3250, 1048576: 1625, 2097152: 813}
K_MAX = {131072: 72375, 262144: 36175, 524288: 18050, 1048576: 9025, 2097152: 4450}
STEP_SECONDS = {131072: 0.33, 262144: 0.61, 524288: 1.25, 1048576: 2.4, 2097152: 5.0}
TARGET, SIGMA, THRESH, LIMIT = 3.28, 0.0013, 0.6, 0.025
N_DRAWS, SEED = 10_000, 20261029
OPTIONS = ("cap_all", "cap_but_top", "no_cap")
C_GRID = [0.4, 0.5, 0.66, 0.8, 1.0, 1.25, 1.52, 2.0, 2.5]
E1_GRID = [0.983, 1.027, 1.046]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def floor25(x):
    return 25 * math.floor(x / 25 + 1e-9)


def round25(x):
    q = x / 25
    lo = math.floor(q)
    return 25 * (lo if q - lo <= 0.5 else lo + 1)


def muonw():
    with open(RES / "todo8_kstar.csv") as f:
        rows = {int(r["batch_tokens"]): r for r in csv.DictReader(f)}
    kstar = {b: float(rows[b]["kstar_steps"]) for b in BATCHES}
    slope = {b: float(rows[b]["beta_per_ln_step"]) for b in BATCHES}
    r = [kstar[BATCHES[i + 1]] / kstar[BATCHES[i]] for i in range(4)]
    return kstar, slope, r


def r_shifted(r_base, x):
    """r_MuonW at log2(b / 1x) = x, linear through the pair coordinates -2, -1, 0, 1 and extended, kept in [0.5, 1]."""
    xs = [-2.0, -1.0, 0.0, 1.0]
    if x <= xs[0]:
        v = r_base[0] + (x - xs[0]) * (r_base[1] - r_base[0])
    elif x >= xs[-1]:
        v = r_base[3] + (x - xs[-1]) * (r_base[3] - r_base[2])
    else:
        i = int(math.floor(x - xs[0]))
        t = x - xs[i]
        v = r_base[i] + t * (r_base[i + 1] - r_base[i])
    return min(max(v, 0.5), 1.0)


def level_kstar(kstar_base, r_base, c, e1):
    """K*_lvl(b) for the five batches, anchored at 1x by e(1) = K*_lvl(1x) / K_first(1x)."""
    r_lvl = [r_shifted(r_base, (i - 2) - math.log2(c)) for i in range(4)]  # pairs at 1/4x..2x
    k = {524288: e1 * K_FIRST[524288]}
    k[1048576] = k[524288] * r_lvl[2]
    k[2097152] = k[1048576] * r_lvl[3]
    k[262144] = k[524288] / r_lvl[1]
    k[131072] = k[262144] / r_lvl[0]
    return k, r_lvl


def place(b, kstar, slope, capped):
    """K of the runs at batch b and the batch's state ('bracketed' or 'not_reached')."""
    loss = lambda kk: TARGET + slope * (math.log(kk) - math.log(kstar))
    kmax = K_MAX[b]
    kcap = floor25(1.3 * K_FIRST[b]) if capped else kmax
    ks = [K_FIRST[b]]
    while True:
        ls = [loss(kk) for kk in ks]
        above = [v > TARGET for v in ls]
        if any(above) and not all(above):
            return ks, "bracketed"
        if all(above) and max(ks) >= kcap:
            return ks, "not_reached"
        if len(ks) >= 5:
            return ks, "gave_up"
        i = int(np.argmin([abs(v - TARGET) for v in ls]))
        k_ref, l_ref = ks[i], ls[i]
        l_aim = TARGET - 0.005 if all(above) else TARGET + 0.005
        raw = k_ref * math.exp((l_ref - l_aim) / abs(slope))
        kk = round25(min(min(max(raw, k_ref / 2), 2 * k_ref), kmax))
        if all(above):
            kk = min(kk, kcap)
            if len(ks) == 4:
                kk = kcap  # TODO3 1-e: the 5th run at the largest allowed K
        step = 25 if all(above) else -25
        while any(abs(kk - e) < 25 for e in ks):
            kk += step
        ks.append(kk)


def bootstrap(runs, model_loss, rng):
    """runs: {b: [K...]} for bracketed batches. Returns {b: ln K* draws (nan if beta >= 0)}."""
    out = {}
    for b, ks in runs.items():
        x = np.log(np.asarray(ks, dtype=float))
        y0 = np.asarray([model_loss[b](k) for k in ks])
        y = y0 + rng.normal(0.0, SIGMA, size=(N_DRAWS, len(ks)))
        xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
        beta = ((y - y.mean(axis=1, keepdims=True)) * (x - xbar)).sum(axis=1) / sxx
        alpha = y.mean(axis=1) - beta * xbar
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out[b] = np.where(beta < 0, (TARGET - alpha) / beta, np.nan)
    return out


def knee(lnk, bound):
    """lnk: (n, 5) ln K* (for a bounded batch, ln of its bound); bound: 5 bools (K* is a lower bound).
    README 5.3: classify pairs from the smallest, b* in the smaller coordinate."""
    lnb = np.log(np.asarray(BATCHES[:-1], dtype=float))
    n = lnk.shape[0]
    status = np.empty(n, dtype=object)
    bstar = np.full(n, np.nan)
    for i in range(n):
        st, prev = "above_range", None
        for j in range(4):
            a, c = lnk[i, j], lnk[i, j + 1]
            if not (np.isfinite(a) and np.isfinite(c)) or (bound[j] and bound[j + 1]):
                st = "undetermined"
                break
            r = math.exp(c - a)
            if bound[j + 1]:  # lower bound on r
                if r > THRESH:
                    st = "between_coordinates" if j > 0 else "below_range"
                else:
                    st = "undetermined"
                break
            if bound[j]:  # upper bound on r
                if r <= THRESH:
                    prev = None
                    continue
                st = "undetermined"
                break
            if r > THRESH:
                if j == 0:
                    st = "below_range"
                elif prev is None:
                    st = "between_coordinates"
                else:
                    t = (THRESH - prev) / (r - prev)
                    bstar[i] = math.exp(lnb[j - 1] + t * (lnb[j] - lnb[j - 1]))
                    st = "ok"
                break
            prev = r
        status[i] = st
    return status, bstar


def interval(status, bstar):
    n = len(status)
    undet = ~np.isin(status, ["ok", "below_range", "above_range"])
    frac = float(undet.sum() / n)
    if undet.sum() > LIMIT * n:
        return dict(status="undetermined", undetermined_fraction=frac, quantiles_2p5_97p5_tokens=None)
    vals = np.where(status == "below_range", 0.0, np.where(status == "above_range", math.inf, bstar))[~undet]
    vals = np.sort(vals)
    q = []
    for p in (2.5, 97.5):
        h = (len(vals) - 1) * p / 100.0
        lo, hi = vals[int(math.floor(h))], vals[min(int(math.floor(h)) + 1, len(vals) - 1)]
        f = h - math.floor(h)
        q.append(math.inf if (math.isinf(lo) or (f > 0 and math.isinf(hi))) else float(lo + f * (hi - lo)))
    return dict(status="ok", undetermined_fraction=frac, quantiles_2p5_97p5_tokens=q)


def scenario(kstar_base, slope, r_base, c, e1, option, seed):
    k_lvl, r_lvl = level_kstar(kstar_base, r_base, c, e1)
    model_loss = {b: (lambda kk, b=b: TARGET + slope[b] * (math.log(kk) - math.log(k_lvl[b]))) for b in BATCHES}
    runs, state = {}, {}
    for b in BATCHES:
        capped = option == "cap_all" or (option == "cap_but_top" and b != BATCHES[-1])
        runs[b], state[b] = place(b, k_lvl[b], slope[b], capped)
    bound = [state[b] == "not_reached" for b in BATCHES]
    rng = np.random.default_rng(seed)
    draws = bootstrap({b: runs[b] for b in BATCHES if not bound[BATCHES.index(b)]}, model_loss, rng)
    lnk = np.full((N_DRAWS, 5), np.nan)
    lnk_pt = np.full((1, 5), np.nan)
    for j, b in enumerate(BATCHES):
        if bound[j]:
            lnk[:, j] = math.log(max(runs[b]))
            lnk_pt[0, j] = math.log(max(runs[b]))
        else:
            lnk[:, j] = draws[b]
            lnk_pt[0, j] = math.log(k_lvl[b])
    st_pt, b_pt = knee(lnk_pt, bound)
    st, bs = knee(lnk, bound)
    gpu_h = sum(k * STEP_SECONDS[b] for b in BATCHES for k in runs[b]) / 3600.0
    return dict(c=c, e1=e1, option=option,
                r_level=[round(v, 4) for v in r_lvl],
                kstar_level={NAMES[b]: round(k_lvl[b], 1) for b in BATCHES},
                extension_needed={NAMES[b]: round(k_lvl[b] / K_FIRST[b], 3) for b in BATCHES},
                runs={NAMES[b]: runs[b] for b in BATCHES}, state={NAMES[b]: state[b] for b in BATCHES},
                point=dict(status=str(st_pt[0]), bstar_tokens=None if np.isnan(b_pt[0]) else float(b_pt[0])),
                interval=interval(st, bs),
                draw_status_counts={s: int((st == s).sum()) for s in sorted(set(st))},
                gpu_hours_muonw_step_times=round(gpu_h, 2), n_runs=sum(len(v) for v in runs.values()))


def main():
    kstar_base, slope, r_base = muonw()
    out = dict(script="paper/experiments/v3/streamW_cap_scenarios.py", assumptions=__doc__.split("Assumptions")[1]
               .split("\"\"\"")[0].strip(), inputs={"todo8_kstar.csv": sha256(RES / "todo8_kstar.csv")},
               versions=dict(python=platform.python_version(), numpy=np.__version__), seed=SEED, n_draws=N_DRAWS,
               muonw=dict(kstar={NAMES[b]: kstar_base[b] for b in BATCHES}, r=r_base,
                          extension_needed={NAMES[b]: kstar_base[b] / K_FIRST[b] for b in BATCHES}),
               scenarios=[])
    for e1 in E1_GRID:
        for c in C_GRID:
            for option in OPTIONS:
                out["scenarios"].append(scenario(kstar_base, slope, r_base, c, e1, option, SEED))
    by = {}
    for s in out["scenarios"]:
        by.setdefault((s["c"], s["e1"]), {})[s["option"]] = s
    ok = lambda s: s["point"]["status"] in ("ok", "below_range", "above_range") and s["interval"]["status"] == "ok"
    out["summary"] = dict(
        failures={o: [[k[0], k[1]] for k, v in by.items() if not ok(v[o])] for o in OPTIONS},
        gpu_hours_no_cap_minus_cap_all=[min(v["no_cap"]["gpu_hours_muonw_step_times"]
                                            - v["cap_all"]["gpu_hours_muonw_step_times"] for v in by.values()),
                                        max(v["no_cap"]["gpu_hours_muonw_step_times"]
                                            - v["cap_all"]["gpu_hours_muonw_step_times"] for v in by.values())],
        gpu_hours_no_cap_minus_cap_but_top=[min(v["no_cap"]["gpu_hours_muonw_step_times"]
                                                - v["cap_but_top"]["gpu_hours_muonw_step_times"] for v in by.values()),
                                            max(v["no_cap"]["gpu_hours_muonw_step_times"]
                                                - v["cap_but_top"]["gpu_hours_muonw_step_times"] for v in by.values())])
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("c     e(1)   option       point                 interval(undet%)       not reached              GPUh")
    for s in out["scenarios"]:
        nr = [k for k, v in s["state"].items() if v != "bracketed"]
        iv = s["interval"]
        print(f"{s['c']:<5} {s['e1']:<6} {s['option']:<12} {s['point']['status']:<12}"
              f"{'' if s['point']['bstar_tokens'] is None else round(s['point']['bstar_tokens']/1e3):<9} "
              f"{iv['status']:<12}({100*iv['undetermined_fraction']:.2f}) {','.join(nr) or '-':<20} "
              f"{s['gpu_hours_muonw_step_times']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
