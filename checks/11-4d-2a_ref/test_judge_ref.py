#!/usr/bin/env python3
"""The review AI's own tests of track3_muonh_s3_judge_ref.py (spec 11-4d-2a sec. 15, appendices A and B):
function tests (constants, calibration runs against the plan tool's Runs.is_calibration, the grid, D, G4, the words,
the main conclusion, the environment check, t quantiles, a draw rebuilt from its seed) and the made-up cases of
make_judge_cases.py against the expectations decided by hand in their design (index.json).

    python -B test_judge_ref.py --cases <cases folder> --scripts <repo>/scripts [--ref <folder of the ref>]

Nothing is written into the cases (run() is tried on a copy in a temporary folder).
"""
import argparse
import datetime
import json
import math
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def check(cond, what):
    if not cond:
        raise AssertionError(what)


# ----------------------------------------------------------------------------- constants


@test
def t_constants():
    check(R.MAIN_BATCHES == tuple(L.FIXED_BATCHES), "FIXED_BATCHES")
    check(R.T_FIRST == L.T_FIRST and R.BASE_LEVEL == L.BASE_LEVEL and R.MAIN_LEVELS == L.MAIN_LEVELS, "levels")
    check(R.K_EQ_MAX == P.K_EQ_MAX == 10375 and R.B1 == P.B1 == TP.BASE, "K_EQ_MAX, 1x")
    check(R.BETA1 == TP.BETA1_TODO8 and R.TARGET == TP.TARGET and R.SIGMA == TP.SIGMA, "beta_1, target, sigma")
    check(R.ESTIMATOR == {k: L.ESTIMATOR_OF[k] for k in R.ESTIMATOR}, "estimators")
    check(R.T_STAR == P.VERDICT_AT, "t*")
    check(abs(R.M_BOUND - 0.0168) < 1e-4, "m")
    check([R.seed_fixed(lv) for lv in ("0950", "0929", "0975")] == [20261125, 20261126, 20261127], "fixed seeds")
    check(R.seed_adaptive("adapt_up", "0929") == 20262036 and R.seed_adaptive("simple", "0975") == 20262057,
          "adaptive seeds")
    try:
        import track3_muonh_s2_bstar as BS
    except ImportError:
        print("    (track3_muonh_s2_bstar not importable here: seed_for and ELL not compared)")
    else:
        check(all(R.seed_fixed(lv) == BS.seed_for(1, BS.ELL[lv]) for lv in R.LEVELS) and R.ELL == BS.ELL, "bstar")
    check(math.isclose(R.H * R.PER_OCT, math.log(2), rel_tol=1e-15), "grid step")


@test
def t_t975_table():
    try:
        from scipy import stats
    except ImportError:
        print("    (scipy not importable: the table is not compared)")
        return
    for df, v in R.T975.items():  # B.8: within 1 ulp of the table's value (the judgment uses the table only)
        got = float(stats.t.ppf(0.975, df))
        check(abs(got - v) <= math.ulp(v), f"T975[{df}]: scipy {got!r}, the table {v!r}: more than 1 ulp apart")


# ----------------------------------------------------------------------------- calibration runs (sec. 5)


@test
def t_calibration_against_plan_tool():
    runs = P.Runs([], [], {}, {}, {})
    for nv in ({}, {"muonh_up": 2}, {"s1_d0": 2}, {"muonh_up": 2, "s1_d0": 3}, {"muonh_up": 3}):
        runs.new_versions = {e: (v, "made-up") for e, v in nv.items()}
        for role in ("adapt_up", "adapt_s1", "rep_up", "simple", "nocal_up", "nocal_s1", "fixed"):
            for pv in (None, 1, 2, 3, 4, True, "1", 1.0):
                a = dict(role=role, plan_version=pv)
                check(runs.is_calibration(a) == R.is_calibration(role, pv, nv), f"{role} {pv!r} {nv}")


# ----------------------------------------------------------------------------- the grid and D (secs. 3, 8)


@test
def t_node_index():
    for k, b in enumerate(R.MAIN_BATCHES):
        check(R.node_index(b) == 100_000 * k, f"node {b}")
        check(abs(R.LN_B0 + R.node_index(b) * R.H - math.log(b)) < 1e-12, f"ln b at node {b}")
    for bad in (393216, 65536, 0):
        try:
            R.node_index(bad)
        except R.RefError:
            continue
        raise AssertionError(f"node_index({bad}) did not stop")


def random_curve(rng, batches=None, spread=0.15):
    base = {131072: 12400, 262144: 6300, 524288: 3350, 1048576: 1850, 2097152: 1150}
    return [(b, math.log(base[b]) + rng.normal(0, spread)) for b in batches or R.MAIN_BATCHES]


@test
def t_fast_equals_full_grid():
    rng = np.random.default_rng(112201)
    n = same = 0
    for c in range(60):
        pts = R.exclude(sorted(random_curve(rng, spread=0.25 if c % 3 else 0.05)))
        if len(pts) < 2:
            continue
        lo_b, hi_b = math.log(pts[0][0]), math.log(pts[-1][0])
        lbb = rng.uniform(lo_b - 0.6, hi_b + 0.6) if c % 4 else rng.uniform(lo_b, hi_b)
        lbb = min(max(lbb, lo_b + 1e-9), hi_b - 1e-9) if c % 5 == 0 else lbb
        bc = min(max(math.exp(lbb), pts[0][0]), pts[-1][0])
        seg = next(s for s in R.segments(pts) if s[2] <= bc <= s[3])
        ls_curve = math.log(seg[6] + seg[7] / bc)
        lS = ls_curve + rng.normal(0, 0.03 if c % 2 else 1e-9)
        lT = lbb + lS
        fast, full = R.d_fast(pts, lT, lS), R.d_full(pts, lT, lS)
        n += 1
        check(fast[2] == full[2] and fast[1] == full[1], f"curve {c}: fast {fast} full {full}")
        check(fast[0] == full[0], f"curve {c}: D {fast[0]} vs {full[0]}")
        same += 1
    check(n >= 40, f"only {n} curves")
    print(f"    {same} of {n} curves: (D, Q, side) of the fast grid identical to the full grid")


@test
def t_two_octave_piece_and_nodes():
    pts = [(131072, math.log(12400)), (524288, math.log(3350)), (2097152, math.log(1150))]
    segs = R.segments(pts)
    check([s[:2] for s in segs] == [(0, 200_000), (200_000, 400_000)], "pieces over two octaves")
    for s in segs:
        for i in (s[0], s[1]):
            t, ls = R.curve_at(s, i)
            b = s[2] if i == s[0] else s[3]
            lk = s[4] if i == s[0] else s[5]
            check(ls == lk and t == math.log(b) + lk, "measured K at a node")
        t, ls = R.curve_at(s, s[0] + 1)
        check(abs(t - ls - (R.LN_B0 + (s[0] + 1) * R.H)) < 1e-12, "ln tokens = ln b + ln K on the grid")


@test
def t_closed_form():
    """Sec. 15: on the curve after the exclusion with b-bar inside, |D - ln(steps*/K(b-bar))| <= h/4 + 1e-9."""
    rng = np.random.default_rng(112202)
    worst = 0.0
    for c in range(300):
        pts = R.exclude(sorted(random_curve(rng)))
        if len(pts) < 2:
            continue
        lbb = rng.uniform(math.log(pts[0][0]), math.log(pts[-1][0]))
        bb = math.exp(lbb)
        seg = next(s for s in R.segments(pts) if s[2] <= bb <= s[3])
        lk = math.log(seg[6] + seg[7] / bb)
        lS = lk + rng.normal(0, 0.05)
        d, q, side = R.d_fast(pts, lbb + lS, lS)
        if d is None:
            continue
        worst = max(worst, abs(d - (lS - lk)))
    check(worst <= R.H / 4 + 1e-9, f"worst {worst / R.H:.4f} h")
    print(f"    worst |D - closed form| = {worst / R.H:.4f} h")


@test
def t_a_nonpositive_branch():
    """A <= 0 (a pair that the exclusion would drop): the straight line in (ln tokens, ln steps)."""
    pts = [(524288, math.log(3300)), (1048576, math.log(1600))]  # b2 K2 = 3,200 < b1 K1 = 3,300 (1x units): A < 0
    s = R.segments(pts)[0]
    check(s[6] <= 0, f"A = {s[6]}")
    t1, t2 = math.log(524288) + math.log(3300), math.log(1048576) + math.log(1600)
    for i in (s[0] + 1, (s[0] + s[1]) // 2, s[1] - 1):
        t, ls = R.curve_at(s, i)
        u = (i - s[0]) / (s[1] - s[0])
        check(abs(t - (t1 + u * (t2 - t1))) < 1e-12 and abs(ls - (math.log(3300) + u * math.log(1600 / 3300))) < 1e-12,
              "straight line")
    check(len(R.exclude(pts)) == 1, "the exclusion drops the beaten point")


@test
def t_d_sides_and_ties():
    pts = [(262144, math.log(6300)), (524288, math.log(3350)), (1048576, math.log(1850))]
    lk = math.log(3350)
    d, q, side = R.d_fast(pts, math.log(524288) + lk - 0.05, lk - 0.05)  # inside at the 1x node
    check(side == "in" and abs(d + 0.05) < 1e-12 and q == 200_000, f"inside {d} {q} {side}")
    d, q, side = R.d_fast(pts, math.log(524288) + lk + 0.05, lk + 0.05)
    check(side == "out" and abs(d - 0.05) < 1e-12 and q == 200_000, f"outside {d} {q} {side}")
    d, q, side = R.d_fast(pts, math.log(524288) + lk, lk)  # on the node: neither
    check(side == "neither" and d is None, "on the node")
    vals = [(0.0, 1.0), (0.0, 1.0)]
    check(R.best([5, 6], vals, 1.0, 2.0)[1] == 5, "ties: the smaller ln b")


def classes(**kw):
    return {b: kw.get(f"b{b}", "curve") for b in R.MAIN_BATCHES}


@test
def t_rules_3_2_3_f1_f2_ii():
    lk = {131072: math.log(12400), 262144: math.log(6300), 524288: math.log(3350), 1048576: math.log(1850),
          2097152: math.log(1150)}
    k = classes(b524288="missing")
    curve = [(b, lk[b]) for b in R.MAIN_BATCHES if k[b] == "curve"]
    seg = R.segments([(262144, lk[262144]), (1048576, lk[1048576])])[0]
    bb = 0.8 * 524288
    ls = math.log(seg[6] + seg[7] / bb) - 0.05
    d, causes = R.d_rules(curve, k, R.MAIN_BATCHES, math.log(bb) + ls, ls)
    check(d is None and causes == {("m", 524288)}, f"3.2-3 missing: {causes}")
    k2 = classes(b524288="missing", b1048576="data")
    curve2 = [(b, lk[b]) for b in R.MAIN_BATCHES if k2[b] == "curve"]
    d, causes = R.d_rules(curve2, k2, R.MAIN_BATCHES, math.log(bb) + ls, ls)
    check(d is None and causes == {("m", 524288), ("d", 1048576)}, f"one gap, missing + data: {causes}")
    d, causes = R.d_rules(curve[:1], k, R.MAIN_BATCHES, 21.0, 8.0)
    check(causes == {("d", "F2")}, "F2")
    # (ii): beyond the small end, 1/4x missing; the curve 1/2x-4x
    k3 = classes(b131072="missing")
    curve3 = [(b, lk[b]) for b in R.MAIN_BATCHES if k3[b] == "curve"]
    lS = math.log(9800.0)
    lT = math.log(0.32 * 524288) + lS
    d, causes = R.d_rules(curve3, k3, R.MAIN_BATCHES, lT, lS)
    check(d is None and causes == {("m", 131072)}, f"(ii) small end: {causes}")
    k4 = classes()
    d, causes = R.d_rules([(b, lk[b]) for b in R.MAIN_BATCHES[1:]], {**k4, 131072: "excluded"},
                          R.MAIN_BATCHES, lT, lS)
    check(causes == {("d", "ii no missing point beyond the end")}, f"(ii) nothing missing: {causes}")
    # F1: P on the curve between two grid points
    pts = R.exclude(sorted(curve))
    i = 167_807
    seg = next(s for s in R.segments(pts) if s[0] <= i < s[1])
    lbb = R.LN_B0 + (i + 0.37) * R.H
    lsq = math.log(seg[6] + seg[7] / math.exp(lbb))
    d, causes = R.d_rules(curve, classes(), R.MAIN_BATCHES, lbb + lsq, lsq)
    check(d is None and causes == {("d", "F1")}, f"F1: {causes}")


# ----------------------------------------------------------------------------- G4, words, main conclusion, env


@test
def t_g4_sequences():
    G = 1e9

    def runs(*x):
        return [dict(T=t, steps=s, L=loss) for t, s, loss in x]
    cases = {
        "two above, loss falling": (runs((1.7 * G, 2500, 3.31), (2.4 * G, 3300, 3.29)), 2.4 * G),
        "below at small T, above at larger T": (runs((1.7 * G, 2500, 3.27), (2.4 * G, 3300, 3.29),
                                                     (3.0 * G, 4000, 3.30)), None),
        "above, below, above": (runs((1.7 * G, 2500, 3.29), (2.4 * G, 3300, 3.278), (3.0 * G, 4000, 3.281)), 1.7 * G),
        "steps not increasing": (runs((1.7 * G, 3500, 3.31), (2.4 * G, 3300, 3.29)), None),
        "one run above": (runs((2.4 * G, 3300, 3.29)), 2.4 * G),
        "at or below only": (runs((1.7 * G, 2500, 3.27), (0.9 * G, 1400, 3.275)), None),
        "censored_above": (runs((1.7 * G, 2500, 3.33), (3.4 * G, 4800, 3.31), (5.44 * G, 7400, 3.29)), 5.44 * G),
        "all above, loss rising": (runs((1.7 * G, 2500, 3.29), (2.4 * G, 3300, 3.30)), None),
        "exactly 3.28 counts as reached": (runs((1.7 * G, 2500, 3.29), (2.4 * G, 3300, 3.28)), 1.7 * G),
    }
    for name, (rs, want) in cases.items():
        b = R.bound_of(rs)
        check((b and b["T_u"]) == want, f"{name}: {b}")
    b = dict(T_u=1.7 * G, steps_u=10000)
    m = R.M_BOUND
    inside = [(262144, math.log(1.7 * G * math.exp(-m - 1e-6) / 262144))]
    outside = [(262144, math.log(1.7 * G * math.exp(-m + 1e-6) / 262144))]
    check(R.bound_rejects(b, inside) and not R.bound_rejects(b, outside), "e^-m inside and outside")
    check(not R.bound_rejects(None, inside), "no bound")


@test
def t_verdict_thresholds():
    rng = np.random.default_rng(3)
    d = rng.normal(-0.05, 0.01, R.N_DRAWS)
    for und, mo, want in ((250, 0, R.OUT), (251, 0, R.OUT), (251, 1, R.NOT_DONE), (500, 250, R.NOT_DONE),
                          (500, 249, R.OUT), (10000, 0, R.OUT), (10000, 9750, R.NOT_DONE)):
        x = d.copy()
        x[:und] = np.nan
        out, word, lo, hi = R.verdict("主", x, und, mo)
        check(out == want, f"und {und} mo {mo}: {out}")
        check((lo is None) == (und * 40 > R.N_DRAWS), "interval iff U <= 2.5%")
        if out == R.OUT and lo is None:
            check(word == "決まらない（未定が2.5%を超えた）", word)
    x = np.full(R.N_DRAWS, -0.01)
    x[-251:] = 0.0  # the 97.5% point exactly 0
    out, word, lo, hi = R.verdict("主", x, 0, 0)
    check(hi == 0.0 and word == "決まらない", f"hi exactly 0: {hi} {word}")
    out, word, lo, hi = R.verdict("探索", x, 0, 0)
    check(word == "区間が0をまたぐ", word)
    out, word, lo, hi = R.verdict("記述", -x + 0.02, 0, 0)
    check(word == "外側", word)
    for kind in ("探索", "記述"):
        for x in (d, -d):
            check(R.verdict(kind, x, 0, 0)[1] in ("内側", "外側"), "no 支持/否定 for 探索・記述")
    check(R.verdict("副", d, 0, 0)[1] == "支持" and R.verdict("副", -d, 0, 0)[1] == "否定", "副")


@test
def t_main_conclusion():
    res = dict(S=dict(outcome=R.OUT, word="支持"), N=dict(outcome=R.OUT, word="否定"),
               U=dict(outcome=R.OUT, word="決まらない（データの理由）"), A=dict(outcome=R.OUT, word="決まらない"),
               X=dict(outcome=R.NOT_DONE, word=None))
    want = {"SS": R.SUPPORTED, "SN": R.NOT_SUPPORTED, "NU": R.NOT_SUPPORTED, "SA": R.NOT_SUPPORTED,
            "UX": R.NOT_SUPPORTED, "XN": R.NOT_SUPPORTED, "AX": R.NOT_SUPPORTED, "SX": R.NOT_IN_TIME,
            "XS": R.NOT_IN_TIME, "XX": R.NOT_IN_TIME}
    for ab, w in want.items():
        check(R.main_conclusion(res[ab[0]], res[ab[1]]) == w, ab)


@test
def t_env_check():
    def counted(ds):
        out, n = {}, 0
        for lv in R.MAIN_LEVELS:
            for b, k in L.FIRST_TEN[lv]:
                if (b, k) == (R.B1, 3250):
                    continue
                if n < len(ds):
                    out[f"fixed_mu{lv}_B{b}_K{k}"] = dict(L=3.28 + ds[n])
                n += 1
        return out
    pts = {lv: [dict(batch_tokens=b, K=k, L=3.28) for b, k in L.FIRST_TEN[lv]] for lv in R.MAIN_LEVELS}
    e, _ = R.env_check(counted([]), pts)
    check(e == dict(n_pairs=0, mean_d=None, lo=None, hi=None, verdict="判定できない"), str(e))
    e, _ = R.env_check(counted([0.001]), pts)
    check(e["n_pairs"] == 1 and abs(e["mean_d"] - 0.001) < 1e-15 and e["lo"] is None and e["verdict"] == "判定できない",
          str(e))
    ds = [0.001 * ((i * 7) % 5 - 2) for i in range(18)]
    e, _ = R.env_check(counted(ds), pts)
    m = sum(ds) / 18
    s = math.sqrt(sum((x - m) ** 2 for x in ds) / 17)
    check(e["n_pairs"] == 18 and abs(e["mean_d"] - m) < 1e-15 and abs(e["hi"] - m - R.T975[17] * s / math.sqrt(18))
          < 1e-15 and e["verdict"] == "合", str(e))
    e, _ = R.env_check(counted([x + 0.0045 for x in ds]), pts)
    check(e["verdict"] == "クラスタの不一致", str(e))
    for bad in (dict(pts, **{"0929": pts["0929"] + [dict(batch_tokens=262144, K=6000, L=3.28)]}),
                dict(pts, **{"0975": [p for p in pts["0975"] if p["K"] != 1625]})):
        try:
            R.env_check(counted(ds), bad)
        except R.RefError:
            continue
        raise AssertionError("two or zero stage-2 points did not stop")


# ----------------------------------------------------------------------------- the made-up cases


def compute(case):
    return R.compute(CASES / case["name"], CASES / case["name"] / "fake_repo", case["s2_plan_sha256"])


@test
def t_cases():
    bad = []
    for case in INDEX["cases"]:
        if case["kind"] != "compare":
            continue
        try:
            summary, _ = compute(case)
            problems = case_problems(case, summary)
        except Exception as e:  # noqa: BLE001
            problems = [f"{type(e).__name__}: {e}"]
        if problems:
            bad.append((case["name"], problems))
    for name, p in bad:
        print(f"    {name}:")
        for x in p:
            print(f"      {x}")
    n = sum(c["kind"] == "compare" for c in INDEX["cases"])
    check(not bad, f"{len(bad)} of {n} cases differ from their expectations")
    print(f"    {n} compare cases: every expectation met")


def case_problems(case, s):
    out = []
    ex = case["expect"]
    for k, w in ex["configs"].items():
        got = s["configs"][k]
        if (got["outcome"], got["word"]) != (w["outcome"], w["word"]):
            out.append(f"{k}: {got['outcome']} {got['word']}, expected {w['outcome']} {w['word']}")
    for k, side in ex["u_prime"].items():
        got = s["configs"][k]
        und, mo = got["n_undetermined"], got["n_missing_only"]
        if und is None or und * 40 <= R.N_DRAWS:
            out.append(f"{k}: U not above 2.5% ({und})")
        elif (side == "<=2.5%") != ((und - mo) * 40 <= R.N_DRAWS):
            out.append(f"{k}: U' {(und - mo) / R.N_DRAWS}, expected {side}")
    for k in ex["D_null"]:
        if s["configs"][k]["D"] is not None:
            out.append(f"{k}: D {s['configs'][k]['D']}, expected null")
    if s["main_conclusion"] != ex["main_conclusion"]:
        out.append(f"main conclusion {s['main_conclusion']}, expected {ex['main_conclusion']}")
    env = s["env_check"]
    if (env["verdict"], env["n_pairs"]) != (ex["env"]["verdict"], ex["env"]["n_pairs"]):
        out.append(f"env {env['verdict']} {env['n_pairs']}, expected {ex['env']}")
    if (s["sigma_hat"] is None) != (ex["sigma"] == "none"):
        out.append(f"sigma-hat {s['sigma_hat']}, expected {ex['sigma']}")
    for u, w in ex["fixed"].items():
        got = s["fixed"][u]
        if (got["state"], got["class"]) != (w["state"], w["class"]):
            out.append(f"{u}: {got['state']} {got['class']}, expected {w['state']} {w['class']}")
    for k, st in (ex.get("states") or {}).items():
        if s["configs"][k]["state"] != st:
            out.append(f"{k}: state {s['configs'][k]['state']}, expected {st}")
    out += invariant_problems(s)
    return out


def invariant_problems(s):
    """A.2 and B.2-B.3 for every summary."""
    out = []
    if set(s) != {"schema", "manifest_sha256", "sigma_hat", "sigma_hat_steps", "sigma_a", "fixed", "configs", "diff",
                  "main_conclusion", "env_check"}:
        out.append(f"keys {sorted(s)}")
    if len(s["fixed"]) != 14 or len(s["configs"]) != 9:
        out.append("14 fixed units and 9 configurations expected")
    sig = s["sigma_hat"] is not None
    if not ((s["sigma_hat"] is None) == (s["sigma_hat_steps"] is None) == (s["sigma_a"] is None)):
        out.append("sigma fields: all null or none")
    for k, v in s["configs"].items():
        role, level = k.split("_mu")
        if v["role_kind"] != R.role_kind(role, level):
            out.append(f"{k}: role_kind")
        if (v["word"] is None) != (v["outcome"] == R.NOT_DONE):
            out.append(f"{k}: word null iff not done")
        if (v["ln_T_star"] is None) == (v["state"] == "identified") or \
                (v["ln_steps_star"] is None) == (v["state"] == "identified"):
            out.append(f"{k}: ln_T_star / ln_steps_star iff identified")
        if (v["case"] == "a") != (v["state"] == "identified"):
            out.append(f"{k}: case a iff identified")
        draws = v["case"] == "a" and sig and v["n_undetermined"] is not None
        if (v["n_undetermined"] is None) != (v["n_missing_only"] is None):
            out.append(f"{k}: n fields together")
        if v["n_undetermined"] is not None and not (v["case"] == "a" and sig):
            out.append(f"{k}: n fields only for (a) with sigma-hat")
        if (v["lo"] is not None) != (draws and v["n_undetermined"] * 40 <= R.N_DRAWS):
            out.append(f"{k}: lo/hi iff U <= 2.5% in (a) with sigma-hat")
        if v["case"] != "a" and v["D"] is not None:
            out.append(f"{k}: D only in (a)")
        if v["reason"] is not None:
            out.append(f"{k}: reason (P2) is null in the reference")
    for u, v in s["fixed"].items():
        if (v["ln_kstar"] is None) == (v["state"] == "identified"):
            out.append(f"{u}: ln_kstar iff identified")
    json.loads(json.dumps(s, allow_nan=False))
    return out


@test
def t_stop_cases():
    n = 0
    for case in INDEX["cases"]:
        if case["kind"] != "stop":
            continue
        n += 1
        try:
            compute(case)
        except R.RefError as e:
            print(f"    {case['name']}: STOP {str(e)[:110]}")
            continue
        raise AssertionError(f"{case['name']} did not stop")
    check(n >= 8, f"only {n} stop cases")


@test
def t_same_twice():
    case = next(c for c in INDEX["cases"] if c["name"] == "w0_supported")
    a, b = compute(case)[0], compute(case)[0]
    check(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), "two computations differ")


@test
def t_draw_rebuilt_from_seed():
    """Sec. 15 (P1): draws k rebuilt here from the seeds (np.polyfit, the full grid) equal the reference's."""
    case = next(c for c in INDEX["cases"] if c["name"] == "w0_jobs_999_1000")
    summary, detail = compute(case)
    key, level, role = "adapt_up_mu0929", "0929", "adapt_up"
    counted = detail["counted"]
    fixed = sorted((e for e in counted.values() if e["role"] == "fixed" and e["level"] == level),
                   key=lambda e: (e["job"], e["run_id"]))
    check([e["run_id"] for e in fixed] == detail["configs"][key]["fixed_columns"], "the fixed columns (G3)")
    check(fixed[0]["job"] == 999 and fixed[-1]["job"] == 1000, "job 999 before 1000")
    noise = np.random.default_rng(20261126).normal(0.0, 0.0013, size=(10000, len(fixed)))
    runs = sorted((e for e in counted.values() if e["role"] == role and e["level"] == level),
                  key=lambda e: (e["job"], e["run_id"]))
    g = np.random.default_rng(20262036)
    sig_a = summary["sigma_a"]
    lnoise = g.normal(0.0, sig_a, size=(10000, len(runs)))
    snoise = g.normal(0.0, summary["sigma_hat_steps"], size=10000)
    draws = detail["configs"][key]["draws"]
    xs = np.log([e["T"] / R.B1 for e in runs])
    ys = np.array([e["L"] for e in runs])
    b0, a0 = np.polyfit(xs, ys, 1)
    by_t = sorted((math.log(e["T"]), math.log(e["steps"])) for e in runs)
    for k in (0, 1, 777, 5000, 9999):
        b, a = np.polyfit(xs, a0 + b0 * xs + lnoise[k], 1)
        lT = (3.28 - a) / b + math.log(R.B1)
        (x0, y0), (x1, y1) = by_t[0], by_t[1]
        lS = y0 + (y1 - y0) * (lT - x0) / (x1 - x0) + snoise[k]
        check(abs(lT - draws["lT"][k]) < 1e-9 and abs(lS - draws["lS"][k]) < 1e-9, f"draw {k}: T*, steps*")
        curve = []
        for bt in R.MAIN_BATCHES:
            cols = [i for i, e in enumerate(fixed) if e["b"] == bt]
            kx = np.log([fixed[i]["K"] for i in cols])
            ky = np.array([fixed[i]["L"] for i in cols])
            fb, fa = np.polyfit(kx, ky, 1)
            nb, na = np.polyfit(kx, fa + fb * kx + noise[k, cols], 1)
            curve.append((bt, (3.28 - na) / nb))
        d, q, side = R.d_full(R.exclude(curve), lT, lS)
        check(d is not None and abs(d - draws["D"][k]) < 1e-9, f"draw {k}: D {d} vs {draws['D'][k]}")


@test
def t_run_writes_once_and_guard():
    case = next(c for c in INDEX["cases"] if c["name"] == "w0_supported")
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / case["name"]
        shutil.copytree(CASES / case["name"], dst, ignore=shutil.ignore_patterns("out", "out_ref"))
        summary, _ = R.run(dst, dst / "fake_repo", case["s2_plan_sha256"])
        got = json.loads((dst / "out_ref" / "summary.json").read_text())
        check(got == json.loads(json.dumps(summary)), "summary.json")
        meta = json.loads((dst / "out_ref" / "ref_meta.json").read_text())
        check(meta["numpy"] == np.__version__ and meta["manifest_sha256"] == summary["manifest_sha256"], "meta")
        try:
            R.run(dst, dst / "fake_repo", case["s2_plan_sha256"])
        except R.RefError:
            pass
        else:
            raise AssertionError("out_ref/ overwritten")
        try:
            R.compute(dst, dst / "fake_repo", "0" * 64)
        except R.RefError:
            pass
        else:
            raise AssertionError("a wrong stage-2 SHA-256 did not stop")
        check(P.S2_PLAN_SHA256 != case["s2_plan_sha256"], "the plan tool's constant restored")
        before = datetime.datetime(2026, 11, 30, 23, 59, 59, tzinfo=datetime.timezone(datetime.timedelta(hours=-5)))
        for now in (before, before - datetime.timedelta(days=3)):
            try:
                R.guard(dst, dst, now=now)
            except R.RefError as e:
                check("t*" in str(e), str(e))
            else:
                raise AssertionError("guard ran at t*")
        m = json.loads((dst / "manifest.json").read_text())
        m["snapshot_time_utc"] = "2026-12-01 04:59:59 UTC"  # t* itself
        (dst / "manifest.json").write_text(json.dumps(m))
        try:
            R.guard(dst, dst, now=before + datetime.timedelta(days=1))
        except R.RefError as e:
            check("snapshot" in str(e) or "numpy" in str(e), str(e))
        else:
            raise AssertionError("guard took a snapshot of t*")
    import argparse as ap_mod
    seen = []
    orig = ap_mod.ArgumentParser.add_argument

    def spy(self, *a, **k):
        seen.append(a)
        return orig(self, *a, **k)
    ap_mod.ArgumentParser.add_argument = spy
    try:
        try:
            R.main(["--help"])
        except SystemExit:
            pass
    finally:
        ap_mod.ArgumentParser.add_argument = orig
    check([a for a in seen if a != ("-h", "--help")] == [("snapshot",)], f"command line arguments {seen}")


def main(argv=None):
    global R, L, P, TP, CASES, INDEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--ref", default=str(Path(__file__).resolve().parent))
    ap.add_argument("-k", help="only tests whose name contains this")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(args.scripts).resolve()))
    sys.path.insert(0, str(Path(args.ref).resolve()))
    import track3_muonh_s3_judge_ref as R_
    import track3_muonh_s3_ledger as L_
    import track3_muonh_s3_plan as P_
    import track3_sweep_plan as TP_
    R, L, P, TP = R_, L_, P_, TP_
    CASES = Path(args.cases)
    INDEX = json.loads((CASES / "index.json").read_text())

    failed = 0
    for fn in TESTS:
        if args.k and args.k not in fn.__name__:
            continue
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc(limit=3)
    print(f"{failed} failed" if failed else "all passed")
    return 1 if failed else 0


R = L = P = TP = CASES = INDEX = None

if __name__ == "__main__":
    sys.exit(main())
