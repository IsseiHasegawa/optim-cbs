"""Spec 11-3d sec. 6 (exp03 stream M stage 2): the measured b*, its interval, r(b) and its 0.5 mark, rho_obs, A7's
record and decision 61's target, on made-up plans of the plan tool's shape and on TODO8's published runs (MuonW, test
1). CPU only, numpy, no network; no stage-2 loss, plan or ledger is read."""
import builtins
import csv
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_muonh_s2_bstar as B  # noqa: E402
import track3_muonh_s2_plan as PL  # noqa: E402
import track3_sweep_plan as TP  # noqa: E402

T, SIGMA, BETA = 3.28, 0.0013, -0.15
EIGHTH, QUARTER, HALF, ONE, TWO, FOUR, EIGHT, SIXTEEN = (65536, 131072, 262144, 524288, 1048576, 2097152, 4194304,
                                                          8388608)
INSIDE = (QUARTER, HALF, ONE, TWO, FOUR)
KMAX = {EIGHTH: 144775, QUARTER: 72375, HALF: 36175, ONE: 18050, TWO: 9025, FOUR: 4450, EIGHT: 2200, SIXTEEN: 1075}
BETAS = {"0929": 0.929, "0950": 0.95, "0975": 0.975}
TODO8_RUNS = REPO / "experiments/exp03_track3_baseline/results/todo8_runs.csv"
STREAMW = REPO / "paper/experiments/v3/results/streamW_bstar.json"
STREAMW_SHA = "bc594e83f4c324a971553f2ec760a53fab2d6c83ef3388bc6a5059ead51a5a3b"
AFTER = "2026-11-08T00:30:00-05:00"


# ----------------------------------------------------------------------------- made-up plans

def two(kstar, d=0.1):
    """Two runs on L = 3.28 + beta (ln K - ln K*), one above 3.28 and one below."""
    ks = (int(round(kstar * math.exp(-d))), int(round(kstar * math.exp(d))))
    return [(k, T + BETA * (math.log(k) - math.log(kstar))) for k in ks]


def ident(kstar, d=0.1):
    return dict(state="identified", pts=two(kstar, d))


def weak(kstar):
    """Identified, with beta >= 0 in about 1.8% of the draws (|beta| sqrt(Sxx) / sigma about 2.1)."""
    pts = two(kstar, 0.01287)
    z = abs(BETA) * abs(math.log(pts[1][0] / pts[0][0])) / math.sqrt(2) / SIGMA
    assert 2.0 < z < 2.2
    return dict(state="identified", pts=pts)


def censored(b, k_max=None, k_first=None):
    k_max = k_max or KMAX[b]
    return dict(state="censored_above", k_max=k_max, pts=[(k_first or k_max // 2, 3.31), (k_max, 3.29)])


def chain(rs, start=12000.0, first=QUARTER, maker=ident):
    """Identified batches from `first` up with K*(2b) / K*(b) = rs."""
    out, k, b = {first: maker(start)}, start, first
    for r in rs:
        k, b = k * r, b * 2
        out[b] = maker(k)
    return out


def extras_of(rows):
    """The plan tool's decisions outside 1/4x-4x (track3_muonh_s2_plan.evaluate)."""
    decided = PL.extras(rows)
    if decided[EIGHT][0] == "add":
        p = PL.pair(rows, FOUR, EIGHT)
        decided[SIXTEEN] = (("add", "(4x, 8x) does not exceed") if p["state"] == "not_exceeds" else
                            ("not_decided", "(4x, 8x) is not final yet") if p["state"] == "open" else
                            ("not_added", f"(4x, 8x) is {p['state']}"))
    elif decided[EIGHT][0] == "not_added":
        decided[SIXTEEN] = ("not_added", "8x is not added")
    else:
        decided[SIXTEEN] = ("not_decided", "8x is not decided yet")
    return decided


def make_level(spec, level="0950", lr="selected", extras=None):
    jobs = itertools.count(50_000_001 + 1000 * list(BETAS).index(level))
    rows, points = {}, []
    for b in sorted(spec):
        s = spec[b]
        ps = []
        for K, L in s.get("pts", ()):
            job = str(next(jobs))
            ps.append(dict(K=K, L=L, run_id=f"exp03-step5-muonh-s2_sweep_mu{level}_B{b}_K{K}_j{job}", job=job))
        row = dict(b=PL.b_text(b), batch_tokens=b, setting="dang", mult="1000", k_max=s.get("k_max", KMAX[b]),
                   state=s["state"], points=ps or None, fit=None, rule=s.get("rule", "made up"), next_k=None)
        if "reason" in s:
            row["reason"] = s["reason"]
        if any(L > T for _, L in s.get("pts", ())) and any(L <= T for _, L in s.get("pts", ())):
            f = TP.ols(ps)
            lim = f.fieller()
            row["fit"] = dict(n=f.n, alpha=f.alpha, beta=f.beta, kstar=f.kstar(), kstar_low=lim[0] if lim else None,
                              kstar_high=lim[1] if lim else None)
        rows[b] = row
        points += [dict(p, b=row["b"], batch_tokens=b) for p in ps]
    if extras is None:
        extras = extras_of(rows)
    return dict(level=level, beta=BETAS[level],
                lr=dict(state=lr, selected="1000" if lr in ("selected", "edge_flag") else None),
                batches=[rows[b] for b in sorted(rows)] if lr in ("selected", "edge_flag") else None, pairs=None,
                extras=[dict(b=PL.b_text(b), batch_tokens=b, decision=d, reason=w) for b, (d, w) in
                        sorted(extras.items())],
                extras_decided={b: d for b, (d, _) in extras.items()}, a7=None,
                points=sorted(points, key=lambda p: int(p["job"])), repro_points=[])


def make_plan(*levels, commit3=True, sigma=SIGMA, target=T, generated_at="2026-10-30T09:00:00-04:00", submit=(),
              queue="/made/up/squeue.txt"):
    return dict(origin_main="0" * 40, commit2=True, commit3=commit3, inputs={"made": "up"}, queue=queue,
                constants=dict(target=target, sigma=sigma), levels=list(levels), submit=list(submit), notes=[],
                generated_at=generated_at)


def run(tmp_path, plan, *extra, name="p"):
    pj = tmp_path / f"{name}.json"
    pj.write_text(json.dumps(plan))
    out, dr = tmp_path / f"{name}_out.json", tmp_path / f"{name}.npz"
    code = B.main(["--plan", str(pj), "--out", str(out), "--draws", str(dr), *extra])
    return code, json.loads(out.read_text()) if out.exists() else None, dr


def lvl(res, level="0950"):
    return next(x for x in res["levels"] if x["level"] == level)


def pair_of(lv, b):
    return next(p for p in lv["pairs"] if p["lo"] == b)


def interp(c_prev, r_prev, r_knee):
    t = (0.6 - r_prev) / (r_knee - r_prev)
    return math.exp(math.log(c_prev) + t * math.log(2))


def todo8_level(order="csv"):
    with open(TODO8_RUNS) as f:
        runs = list(csv.DictReader(f))
    if order == "job":
        runs.sort(key=lambda r: int(r["job_id"]))
    pts = [dict(K=int(r["train_steps"]), L=float(r["final_val_loss"]), run_id=r["run_id"], job=r["job_id"], b=r["b"],
                batch_tokens=int(r["batch_tokens"])) for r in runs]
    rows = {}
    for b in INSIDE:
        ps = [p for p in pts if p["batch_tokens"] == b]
        f = TP.ols(ps)
        lim = f.fieller()
        rows[b] = dict(b=PL.b_text(b), batch_tokens=b, state="identified", k_max=KMAX[b],
                       fit=dict(n=f.n, alpha=f.alpha, beta=f.beta, kstar=f.kstar(), kstar_low=lim[0],
                                kstar_high=lim[1]), points=ps)
    return dict(level="0950", points=pts), rows, {b: d for b, (d, _) in extras_of(rows).items()}


def rel(a, b):
    return abs(a - b) / abs(b)


# ----------------------------------------------------------------------------- 1. MuonW (TODO8)

def test_1_muonw_reproduces_streamW_bstar_json():
    assert hashlib.sha256(STREAMW.read_bytes()).hexdigest() == STREAMW_SHA
    ref = json.loads(STREAMW.read_text())
    lv, rows, decided = todo8_level("csv")
    res, arr, _, _ = B.level_result(lv, rows, decided, B.seed_for(0, 0))
    mb = ref["method_b_todo8_bootstrap"]
    d = res["draws"]
    diffs = [rel(res["point"]["bstar_tokens_smaller_coordinate"], ref["point"]["bstar_tokens_smaller_coordinate"]),
             rel(d["interval"]["lo"], mb["quantiles_2p5_97p5_tokens"][0]),
             rel(d["interval"]["hi"], mb["quantiles_2p5_97p5_tokens"][1]),
             rel(d["median_tokens"], mb["median_tokens"])]
    diffs += [rel(a, b) for a, b in zip(d["quantiles_inside_range_only_tokens"],
                                        mb["quantiles_inside_range_only_tokens"])]
    mine = mb["check_r_intervals_vs_todo8_border"]["mine"]
    for p in res["pairs"]:
        ref_iv = mine[f"r({p['b']})"]
        diffs += [rel(p["r_interval"]["lo"], ref_iv[0]), rel(p["r_interval"]["hi"], ref_iv[1])]
        assert p["mark_0_5"] == "not_marked"
    assert max(diffs) <= 1e-12
    assert res["point"]["status"] == ref["point"]["status"] == "ok"
    assert d["counts"]["ok"] == mb["counts"]["ok"] == 10000
    assert all(d["counts"][k] == mb["counts"][k] == 0 for k in ("below_range", "above_range", "undetermined",
                                                                 "between_coordinates"))
    assert d["counts"]["ok_undecided_after_knee"] == mb["counts"]["no_kstar"] == 0
    assert d["recrossing"] == mb["recrossing"] == 0
    assert d["interval"]["status"] == mb["interval_rule_5_4_1"]["status"] == "ok"


# ----------------------------------------------------------------------------- 2. made-up levels

def test_2a_the_first_pair_exceeds_below_the_range(tmp_path):
    code, res, _ = run(tmp_path, make_plan(make_level(chain([0.7, 0.7, 0.7, 0.7]))))
    lv = lvl(res)
    assert code == 0 and lv["state"] == "final"
    assert lv["point"]["status"] == "below_range" and lv["point"]["knee_pair"] == "1/4"
    assert lv["draws"]["counts"]["below_range"] == 10000
    assert (lv["draws"]["interval"]["lo"], lv["draws"]["interval"]["hi"]) == (0.0, 0.0)
    assert lv["draws"]["interval"]["text"] == "[< 131072 (a bound), < 131072 (a bound)]"
    assert lv["calibration_target_decision_61"]["kind"] == "below"
    assert lv["calibration_target_decision_61"]["tokens"] == QUARTER


def test_2b_no_pair_exceeds_above_the_range(tmp_path):
    spec = chain([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])  # up to 16x: 8x and 16x are added
    code, res, _ = run(tmp_path, make_plan(make_level(spec)))
    lv = lvl(res)
    assert code == 0 and lv["point"]["status"] == "above_range"
    assert [p["b"] for p in lv["pairs"]] == ["1/4", "1/2", "1", "2", "4", "8"]
    assert lv["draws"]["counts"]["above_range"] == 10000
    assert (lv["draws"]["interval"]["lo"], lv["draws"]["interval"]["hi"]) == ("inf", "inf")
    t = lv["calibration_target_decision_61"]
    assert t["kind"] == "above" and t["tokens"] == FOUR  # the largest coordinate 8x is cut to 4x


def test_2c_an_undecided_pair_before_the_knee(tmp_path):
    spec = chain([0.5, 0.55, 0.7, 0.7])
    spec[HALF] = dict(state="unidentified", pts=[(6000, 3.30), (6500, 3.29)])
    code, res, _ = run(tmp_path, make_plan(make_level(spec)))
    lv = lvl(res)
    assert lv["point"]["status"] == "undetermined" and pair_of(lv, QUARTER)["state"] == "undecided"
    assert lv["draws"]["counts"]["undetermined"] == 10000 and lv["draws"]["interval"]["status"] == "undetermined"
    t = lv["calibration_target_decision_61"]
    assert t["kind"] == "undecided" and t["tokens"] == QUARTER


def test_2d_an_undecided_pair_after_the_knee_leaves_a_value(tmp_path):
    spec = chain([0.5, 0.55, 0.7, 0.7])
    spec[FOUR] = dict(state="unidentified", pts=[(1500, 3.30), (1700, 3.29)])
    code, res, _ = run(tmp_path, make_plan(make_level(spec)))
    lv = lvl(res)
    want = interp(HALF, 0.55, 0.7)
    assert lv["point"]["status"] == "ok_undecided_after_knee"
    assert rel(lv["point"]["bstar_tokens_smaller_coordinate"], want) < 1e-9
    assert pair_of(lv, TWO)["state"] == "undecided"
    assert lv["draws"]["counts"]["ok_undecided_after_knee"] == 10000 and lv["draws"]["interval"]["status"] == "ok"
    assert lv["calibration_target_decision_61"] == dict(kind="point", tokens=lv["point"][
        "bstar_tokens_smaller_coordinate"])


@pytest.mark.parametrize("where,k_max,state,bound", [
    (FOUR, 4450, "exceeds", "lower"),        # K*(2b) > K_max: lower bound 4450 / 2310 > 0.6
    (FOUR, 1300, "undecided", "lower"),      # 1300 / 2310 <= 0.6
    (QUARTER, 72375, "not_exceeds", "upper"),  # K*(b) > K_max: upper bound 6000 / 72375 <= 0.6
    (QUARTER, 9000, "undecided", "upper"),     # 6000 / 9000 > 0.6
])
def test_2e_censored_above_is_a_bound_in_every_draw(tmp_path, where, k_max, state, bound):
    spec = chain([0.5, 0.55, 0.7, 0.7])
    spec[where] = censored(where, k_max, k_first=k_max // 2)
    code, res, dr = run(tmp_path, make_plan(make_level(spec)))
    lv = lvl(res)
    lo = where if where == QUARTER else TWO
    p = pair_of(lv, lo)
    assert code == 0 and (p["state"], p["bound"]) == (state, bound)
    kstar = {QUARTER: 12000.0, TWO: 12000.0 * 0.5 * 0.55 * 0.7}
    other = 12000.0 * 0.5 if where == QUARTER else kstar[TWO]
    assert rel(p["r"], (other / k_max) if where == QUARTER else (k_max / other)) < 1e-9
    assert p["mark_0_5"] == "not_determinable" and p["mark_why"] == "r is a bound in the measured data"
    with np.load(dr) as z:
        j = list(z["mu0950_batches"]).index(where)
        assert np.all(z["mu0950_lnk"][:, j] == math.log(k_max))
        assert z["mu0950_batch_bounds"][j] == "lower"
        i = [tuple(x) for x in z["mu0950_pairs"]].index((lo, lo * 2))
        assert set(np.unique(z["mu0950_pair_states"][:, i])) == {B.PAIR_STATES.index(state)}


def test_2f_a_bound_on_the_knee_pair_or_the_pair_before_it_is_between_coordinates(tmp_path):
    spec = chain([0.5, 0.55, 0.55])
    spec[FOUR] = censored(FOUR)  # (2x, 4x): lower bound 4450 / 1996.5 > 0.6, the knee (5.3-3)
    code, res, _ = run(tmp_path, make_plan(make_level(spec)))
    lv = lvl(res)
    assert lv["point"]["status"] == "between_coordinates" and lv["point"]["between_coordinates"] == [ONE, TWO]
    assert lv["draws"]["counts"]["between_coordinates"] == 10000 and lv["draws"]["interval"]["status"] == "undetermined"
    assert lv["calibration_target_decision_61"]["kind"] == "not_covered_by_decision_61"
    assert lv["calibration_target_decision_61"]["tokens"] is None
    spec = chain([0.7, 0.7, 0.7], start=6000.0, first=HALF)
    spec[QUARTER] = censored(QUARTER)  # (1/4x, 1/2x): upper bound 6000 / 72375, not_exceeds (decision 85)
    code, res, _ = run(tmp_path, make_plan(make_level(spec)), name="q")
    lv = lvl(res)
    assert pair_of(lv, QUARTER)["state"] == "not_exceeds" and pair_of(lv, HALF)["state"] == "exceeds"
    assert lv["point"]["status"] == "between_coordinates" and lv["point"]["between_coordinates"] == [QUARTER, HALF]
    assert lv["draws"]["interval"]["status"] == "undetermined"


def test_2g_two_crossings_use_the_first(tmp_path):
    code, res, _ = run(tmp_path, make_plan(make_level(chain([0.5, 0.7, 0.5, 0.7]))))
    lv = lvl(res)
    assert lv["point"]["status"] == "ok" and lv["point"]["recrossing"] is True and lv["point"]["knee_pair"] == "1/2"
    assert rel(lv["point"]["bstar_tokens_smaller_coordinate"], QUARTER * math.sqrt(2)) < 1e-9
    assert lv["draws"]["recrossing"] == 10000
    pt = lv["point"]
    assert rel(pt["recorded_only"]["bstar_tokens_geometric_coordinate"], QUARTER * 2) < 1e-9
    assert rel(pt["recorded_only"]["bstar_tokens_larger_coordinate"], QUARTER * 2 * math.sqrt(2)) < 1e-9


def test_2h_a_level_with_1_8x_8x_and_16x(tmp_path):
    spec = chain([0.5, 0.5, 0.5, 0.5, 0.5, 0.7])  # 8x and 16x added; (8x, 16x) exceeds
    code, res, _ = run(tmp_path, make_plan(make_level(spec)))
    lv = lvl(res)
    assert [b["batch_tokens"] for b in lv["batches"]] == list(INSIDE) + [EIGHT, SIXTEEN]
    assert lv["point"]["status"] == "ok" and lv["point"]["knee_pair"] == "8"
    assert rel(lv["point"]["bstar_tokens_smaller_coordinate"], FOUR * math.sqrt(2)) < 1e-9
    spec = chain([0.5, 0.7, 0.7, 0.7, 0.7], start=24000.0, first=EIGHTH)  # 1/8x added; (1/4x, 1/2x) exceeds
    code, res, _ = run(tmp_path, make_plan(make_level(spec)), name="q")
    lv = lvl(res)
    assert [b["batch_tokens"] for b in lv["batches"]] == [EIGHTH] + list(INSIDE)
    assert lv["point"]["status"] == "ok" and lv["point"]["knee_pair"] == "1/4"
    assert rel(lv["point"]["bstar_tokens_smaller_coordinate"], EIGHTH * math.sqrt(2)) < 1e-9


def beta_ge0(plan_level, seed, batch):
    """Independent of the script: the draws in which the batch's refit has beta >= 0."""
    pts = plan_level["points"]
    noise = np.random.default_rng(seed).normal(0.0, SIGMA, size=(10000, len(pts)))
    cols = [i for i, p in enumerate(pts) if p["batch_tokens"] == batch]
    x = np.log([pts[i]["K"] for i in cols])
    y0 = np.asarray([pts[i]["L"] for i in cols])
    b0 = np.polyfit(x, y0, 1)
    y = np.polyval(b0, x) + noise[:, cols]
    beta = ((y - y.mean(axis=1, keepdims=True)) * (x - x.mean())).sum(axis=1) / ((x - x.mean()) ** 2).sum()
    return beta >= 0


def test_2i_beta_ge_0_over_2_5_percent_at_or_before_the_knee(tmp_path):
    spec = chain([0.5, 0.55, 0.7, 0.7])
    spec[HALF], spec[ONE] = weak(6000.0), weak(3300.0)
    level = make_level(spec)
    code, res, dr = run(tmp_path, make_plan(level))
    lv = lvl(res)
    a, b = beta_ge0(level, 20261125, HALF), beta_ge0(level, 20261125, ONE)
    assert a.sum() < 250 and b.sum() < 250 and (a | b).sum() > 250
    assert lv["point"]["status"] == "ok"
    assert lv["draws"]["interval"]["status"] == "undetermined" and lv["draws"]["interval"]["lo"] is None
    with np.load(dr) as z:
        st = z["mu0950_status"]
        assert np.all(st[a] == B.UNDET)  # (1/4x, 1/2x), the first pair, is undecided
        assert np.all(np.isin(st[b], (B.UNDET, B.BELOW)))
    assert lv["draws"]["interval"]["n_undetermined"] * 40 > 10000


def test_2j_quantiles_with_0_and_inf():
    v = np.r_[np.zeros(300), np.linspace(1.0, 2.0, 9400), np.full(300, np.inf)]
    assert B.quantile_ext(v, 2.5) == 0.0 and B.quantile_ext(v, 97.5) == math.inf
    v = np.r_[np.zeros(100), np.linspace(1.0, 2.0, 9800), np.full(100, np.inf)]
    s = np.sort(v)
    h = 9999 * 2.5 / 100
    assert B.quantile_ext(v, 2.5) == s[int(h)] + (h - int(h)) * (s[int(h) + 1] - s[int(h)])
    iv = B.interval(np.r_[v[:9750], np.full(250, np.nan)])
    assert iv["status"] == "ok" and iv["n_undetermined"] == 250
    iv = B.interval(np.r_[v[:9749], np.full(251, np.nan)])
    assert iv["status"] == "undetermined"


def test_2k_the_rho_table():
    a = np.array([0.0, np.inf, 5.0, 5.0, 0.0, np.inf, 0.0, np.inf, np.nan, 5.0])
    b = np.array([5.0, 5.0, 0.0, np.inf, np.inf, 0.0, 0.0, np.inf, 5.0, np.nan])
    got = B.ratio(a, b)
    want = [0.0, np.inf, np.inf, 0.0, 0.0, np.inf, np.nan, np.nan, np.nan, np.nan]
    assert all((math.isnan(g) and math.isnan(w)) or g == w for g, w in zip(got, want))
    assert B.ratio(np.array([3.0]), np.array([2.0]))[0] == 1.5


def test_2l_a_level_that_is_not_final(tmp_path):
    spec = chain([0.5, 0.55, 0.7, 0.7])
    spec[FOUR] = dict(state="next", pts=[(1600, 3.29)])
    done = make_level(chain([0.5, 0.55, 0.7, 0.7]), level="0929")
    wait = make_level({}, level="0975", lr="wait")
    submit = [dict(role="sweep", level="0950", batch_tokens=FOUR, train_steps=2000)]
    code, res, dr = run(tmp_path, make_plan(make_level(spec), done, wait, submit=submit))
    assert code == 0
    lv = lvl(res)
    assert lv["state"] == "not_final" and "4x B 2097152 is next" in lv["reasons"]
    assert "the plan submits a sweep run at B 2097152 K 2000" in lv["reasons"]
    assert lvl(res, "0975")["state"] == "not_final" and lvl(res, "0975")["reasons"] == ["the LR is wait"]
    assert lvl(res, "0929")["state"] == "final"
    assert {r["level"]: r["state"] for r in res["rho_obs"]} == {"0929": "not_final", "0975": "not_final"}
    spec = chain([0.5, 0.5, 0.5, 0.5])
    lv = make_level(spec)
    assert {e["batch_tokens"]: e["decision"] for e in lv["extras"]}[EIGHT] == "add"
    lv["batches"].append(dict(b="8", batch_tokens=EIGHT, state="wait", reason="a run is running", points=None,
                              fit=None, k_max=KMAX[EIGHT]))
    lv["extras"] = [dict(e, decision="not_decided") if e["batch_tokens"] == SIXTEEN else e for e in lv["extras"]]
    code, res, _ = run(tmp_path, make_plan(lv), name="q")
    assert lvl(res)["state"] == "not_final" and any("16x outside 1/4x-4x is not_decided" in r
                                                    for r in lvl(res)["reasons"])


@pytest.mark.parametrize("change", [dict(commit3=False), dict(sigma=0.0014), dict(target=3.29)])
def test_2m_premises_exit_1_and_write_nothing(tmp_path, change):
    code, res, dr = run(tmp_path, make_plan(make_level(chain([0.5, 0.55, 0.7, 0.7])), **change))
    assert code == 1 and res is None and not dr.exists()


def test_2m_a_fit_that_is_not_the_refit_exits_1(tmp_path):
    lv = make_level(chain([0.5, 0.55, 0.7, 0.7]))
    lv["batches"][2]["fit"]["kstar"] *= 1 + 1e-11
    code, res, dr = run(tmp_path, make_plan(lv))
    assert code == 1 and res is None and not dr.exists()


# ----------------------------------------------------------------------------- 3. the draws

def test_3_the_noise_its_columns_and_the_seeds(tmp_path):
    levels = [make_level(chain([0.5, 0.55, 0.7, 0.7]), level=x) for x in ("0950", "0929", "0975")]
    levels[0]["points"] = levels[0]["points"][::-1]  # not job order: the columns must follow the plan's order
    code, res, dr = run(tmp_path, make_plan(*levels))
    assert code == 0
    with np.load(dr, allow_pickle=False) as z:
        assert str(z["schema"]) == B.SCHEMA and list(z["status_codes"]) == list(B.STATUS)
        for lv, seed in zip(levels, (20261125, 20261126, 20261127)):
            m = f"mu{lv['level']}_"
            assert int(z[m + "seed"]) == seed == lvl(res, lv["level"])["seed"]
            n_pts = len(lv["points"])
            noise = np.random.default_rng(seed).normal(0.0, SIGMA, size=(10000, n_pts))
            sha = hashlib.sha256(noise.astype("<f8").tobytes()).hexdigest()
            assert str(z[m + "noise_sha256"]) == sha == lvl(res, lv["level"])["draws"]["noise_sha256"]
            other = np.random.default_rng(seed).normal(0.0, SIGMA, size=(n_pts, 10000)).T
            assert hashlib.sha256(np.ascontiguousarray(other).tobytes()).hexdigest() != sha
            assert list(z[m + "points_run_id"]) == [p["run_id"] for p in lv["points"]]
            assert str(z[m + "points_digest"]) == lvl(res, lv["level"])["points_digest"]
            for j, b in enumerate(z[m + "batches"]):
                cols = [i for i, p in enumerate(lv["points"]) if p["batch_tokens"] == b]
                x = np.log([lv["points"][i]["K"] for i in cols])
                y = np.polyval(np.polyfit(x, [lv["points"][i]["L"] for i in cols], 1), x) + noise[:, cols]
                beta = ((y - y.mean(axis=1, keepdims=True)) * (x - x.mean())).sum(axis=1) / ((x - x.mean()) ** 2).sum()
                lnk = (T - (y.mean(axis=1) - beta * x.mean())) / beta
                assert np.allclose(z[m + "lnk"][:, j], lnk, rtol=1e-12, atol=0)
    assert len({lvl(res, x)["draws"]["noise_sha256"] for x in ("0950", "0929", "0975")}) == 3
    code, _, dr2 = run(tmp_path, make_plan(*levels), name="again")
    assert code == 0 and dr.read_bytes() == dr2.read_bytes()


# ----------------------------------------------------------------------------- 4. the files read

def test_4_only_the_plan_is_read(tmp_path, monkeypatch):
    work = tmp_path / "only"
    work.mkdir()
    (work / "plan.json").write_text(json.dumps(make_plan(make_level(chain([0.5, 0.55, 0.7, 0.7])))))
    p = subprocess.run([sys.executable, str(REPO / "scripts/track3_muonh_s2_bstar.py"), "--plan", "plan.json",
                        "--out", "out.json", "--draws", "d.npz"], cwd=work, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert sorted(os.listdir(work)) == ["d.npz", "out.json", "plan.json"]
    opened, real = [], builtins.open

    def spy(f, *a, **k):
        opened.append(str(f))
        return real(f, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    plan, out, dr = work / "plan.json", tmp_path / "o.json", tmp_path / "o.npz"
    assert B.main(["--plan", str(plan), "--out", str(out), "--draws", str(dr)]) == 0
    assert sorted(set(opened)) == sorted({str(plan), str(out), str(dr)})
    code = ("import sys; sys.path.insert(0, 'scripts'); import track3_muonh_s2_bstar; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    q = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert q.stdout.strip() == "[]"
    assert B.main(["--plan", str(plan), "--out", str(out)]) == 1  # never overwritten


# ----------------------------------------------------------------------------- 5. A7 and decision 61

def hand_kstar(pts):
    """Least squares by hand on two K values, each run once or twice."""
    xs = sorted({math.log(k) for k, _ in pts})
    ys = {x: [L for k, L in pts if math.log(k) == x] for x in xs}
    xbar = sum(math.log(k) for k, _ in pts) / len(pts)
    ybar = sum(L for _, L in pts) / len(pts)
    sxy = sum((math.log(k) - xbar) * (L - ybar) for k, L in pts)
    sxx = sum((math.log(k) - xbar) ** 2 for k, _ in pts)
    beta = sxy / sxx
    assert len(xs) == 2 and all(ys.values())
    return math.exp((T - (ybar - beta * xbar)) / beta)


def a7_level(states=("complete",) * 4):
    spec = chain([0.5, 0.55, 0.7, 0.7])
    lv = make_level(spec)
    shift = {(HALF, "above"): 0.0010, (HALF, "at_or_below"): -0.0005, (ONE, "above"): 0.0008,
             (ONE, "at_or_below"): 0.0012}
    picks, reps, job = [], [], 60_000_001
    for (b, side), dl in shift.items():
        p = next(p for p in lv["points"] if p["batch_tokens"] == b and (p["L"] > T) == (side == "above"))
        state = states[len(picks)]
        rid = f"exp03-step5-muonh-s2_repro_mu0950_B{b}_K{p['K']}_j{job}"
        picks.append(dict(batch_tokens=b, side=side, run_id=p["run_id"], K=p["K"], setting="dang", mult="1000",
                          state=state, repro_run_id=rid))
        reps.append(dict(run_id=rid, job=str(job), K=p["K"], batch_tokens=b, repro_of=p["run_id"], status=state,
                         L=p["L"] + dl if state == "complete" else None, main_point=False))
        job += 1
    lv["a7"] = dict(state="planned", kind="crossing", pair="1", batches=[HALF, ONE], picks=picks)
    lv["repro_points"] = reps
    return lv, spec, shift


def test_5_a7_and_the_calibration_target_by_hand(tmp_path):
    lv, spec, shift = a7_level()
    code, res, _ = run(tmp_path, make_plan(lv))
    out = lvl(res)
    first = interp(HALF, 0.55, 0.7)
    assert rel(out["point"]["bstar_tokens_smaller_coordinate"], first) < 1e-9
    assert out["calibration_target_decision_61"] == dict(kind="point",
                                                         tokens=out["point"]["bstar_tokens_smaller_coordinate"])
    ks = {b: hand_kstar(spec[b]["pts"]) for b in spec}
    for b in (HALF, ONE):
        pts = list(spec[b]["pts"])
        pts += [(k, L + shift[(b, "above" if L > T else "at_or_below")]) for k, L in spec[b]["pts"]]
        ks[b] = hand_kstar(pts)
    r = [ks[b * 2] / ks[b] for b in INSIDE[:-1]]
    k = next(i for i, x in enumerate(r) if x > 0.6)
    assert k == 2
    want = math.exp(math.log(INSIDE[k - 1]) + (0.6 - r[k - 1]) / (r[k] - r[k - 1]) * math.log(2))
    a = out["a7"]
    assert a["state"] == "recorded" and a["status_all_runs"] == "ok"
    assert rel(a["bstar_all_runs"], want) < 1e-9
    assert rel(a["difference"], want - out["point"]["bstar_tokens_smaller_coordinate"]) < 1e-6
    assert rel(a["ratio"], want / out["point"]["bstar_tokens_smaller_coordinate"]) < 1e-12
    assert sorted(round(x["delta_L"], 12) for x in a["same_k"]) == sorted(round(v, 12) for v in shift.values())
    assert a["sigma"] == SIGMA and a["sqrt2_sigma"] == math.sqrt(2) * SIGMA
    assert not any("interval" in k for k in a)  # decision 84: a point only
    lv, _, _ = a7_level(("complete", "complete", "running", "complete"))
    code, res, _ = run(tmp_path, make_plan(lv), name="q")
    assert lvl(res)["a7"]["state"] == "not_yet" and "3 of 4" in lvl(res)["a7"]["reason"]


# ----------------------------------------------------------------------------- 6. the order of the points

def test_6_the_points_are_never_re_sorted(tmp_path):
    ref = json.loads(STREAMW.read_text())["method_b_todo8_bootstrap"]["quantiles_2p5_97p5_tokens"]
    by_csv = B.level_result(*todo8_level("csv"), B.seed_for(0, 0))[0]["draws"]["interval"]
    by_job = B.level_result(*todo8_level("job"), B.seed_for(0, 0))[0]["draws"]["interval"]
    assert max(rel(by_csv["lo"], ref[0]), rel(by_csv["hi"], ref[1])) <= 1e-12
    assert max(rel(by_job["lo"], ref[0]), rel(by_job["hi"], ref[1])) > 1e-4
    lv, rows, decided = todo8_level("csv")
    level = dict(level="0950", beta=0.95, lr=dict(state="selected", selected="1000"),
                 batches=[rows[b] for b in INSIDE], extras=[dict(b=PL.b_text(b), batch_tokens=b, decision=d, reason="")
                                                            for b, d in sorted(decided.items())],
                 a7=None, points=lv["points"], repro_points=[])
    code, res, dr = run(tmp_path, make_plan(level))
    with np.load(dr) as z:
        assert list(z["mu0950_points_run_id"]) == [p["run_id"] for p in lv["points"]]
    assert [p["run_id"] for p in lv["points"]] != sorted((p["run_id"] for p in lv["points"]),
                                                         key=lambda r: int(r.rsplit("_j", 1)[1]))


# ----------------------------------------------------------------------------- 7. decision 86 against knee

def test_7_decision_86_and_streamW_knee_part_after_the_knee(tmp_path):
    spec = chain([0.5, 0.7, 0.7, 0.7])  # the knee is (1/2x, 1x)
    spec[TWO], spec[FOUR] = weak(12000 * 0.5 * 0.7 * 0.7), weak(12000 * 0.5 * 0.7 ** 3)
    level = make_level(spec)
    code, res, _ = run(tmp_path, make_plan(level))
    lv = lvl(res)
    a, b = beta_ge0(level, 20261125, TWO), beta_ge0(level, 20261125, FOUR)
    assert a.sum() < 250 and b.sum() < 250 and (a | b).sum() > 250
    d = lv["draws"]
    assert d["interval"]["status"] == "ok" and d["counts"]["undetermined"] == 0
    assert d["counts"]["ok_undecided_after_knee"] == int((a | b).sum())
    assert d["decision86_sensitivity"]["n_undetermined"] == int((a | b).sum())
    assert d["decision86_sensitivity"]["status"] == "undetermined"


# ----------------------------------------------------------------------------- 8. decision 88

def test_8_zero_in_the_quantiles():
    rng = np.random.default_rng(7)
    pos = np.sort(rng.uniform(1.0, 2.0, 9750))
    v = np.r_[np.zeros(250), pos]
    assert B.quantile_ext(v, 2.5) == 0.0
    v = np.r_[np.zeros(249), np.sort(rng.uniform(1.0, 2.0, 9751))]
    s = np.sort(v)
    assert B.quantile_ext(v, 2.5) == s[249] + 0.975 * (s[250] - s[249])
    assert s[249] > 0 and s[249] < B.quantile_ext(v, 2.5) < s[250]
    v = np.r_[np.zeros(9750), np.full(250, np.inf)]
    assert B.quantile_ext(v, 2.5) == 0.0 and B.quantile_ext(v, 97.5) == 0.0
    spec = importlib.util.spec_from_file_location("streamW_bstar", REPO / "paper/experiments/v3/streamW_bstar.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    for v in (rng.uniform(1e5, 1e6, 10000), rng.uniform(1e5, 1e6, 9800),
              np.r_[rng.uniform(1e5, 1e6, 9700), np.full(300, np.inf)]):
        for q in (2.5, 50.0, 97.5):
            assert B.quantile_ext(v, q) == W.quantile_ext(v, q)
    a = np.r_[np.zeros(250), rng.uniform(1.0, 2.0, 9750)]
    b = rng.uniform(1.0, 2.0, 10000)
    assert B.interval(B.ratio(a, b))["lo"] == 0.0
    a = np.r_[np.zeros(249), rng.uniform(1.0, 2.0, 9751)]
    assert B.interval(B.ratio(a, b))["lo"] > 0.0


# ----------------------------------------------------------------------------- 9. decision 87

def test_9_the_deadline(tmp_path):
    spec = chain([0.5, 0.55, 0.7, 0.7])
    spec[FOUR] = dict(state="next", pts=[(1600, 3.29)], rule="3: above 3.28 only")
    spec[TWO] = dict(state="wait", pts=[(2000, 3.285), (2600, 3.27)],
                     reason="exp03-...: is failed; retry it with todo9_s2_submit.sh retry 1")
    plan = make_plan(make_level(spec), generated_at=AFTER)
    code, res, _ = run(tmp_path, plan)
    assert code == 0 and lvl(res)["state"] == "not_final"  # (a)
    code, res, _ = run(tmp_path, plan, "--final", name="f")  # (b)
    lv = lvl(res)
    assert code == 0 and lv["state"] == "final" and lv["final_by"] == "deadline"
    changed = {c["batch_tokens"]: c for c in lv["deadline_changes"]}
    assert changed[FOUR]["was"] == "next" and changed[FOUR]["reason"] == "deadline: next: 3: above 3.28 only"
    assert changed[TWO]["reason"].startswith("deadline: wait: exp03-...: is failed")
    assert {b["batch_tokens"]: b["state"] for b in lv["batches"]}[TWO] == "unidentified"
    assert pair_of(lv, ONE)["state"] == "undecided" and lv["point"]["status"] == "undetermined"
    spec = chain([0.5, 0.5, 0.5, 0.5])  # (c) 8x added and never run: undecided, not above the range
    level = make_level(spec)
    level["extras"] = [dict(e, decision="not_decided") if e["batch_tokens"] == SIXTEEN else e
                       for e in level["extras"]]
    assert {e["batch_tokens"]: e["decision"] for e in level["extras"]}[EIGHT] == "add"
    code, res, _ = run(tmp_path, make_plan(level, generated_at=AFTER), "--final", name="c")
    lv = lvl(res)
    assert lv["final_by"] == "deadline" and lv["extras_decided"][str(SIXTEEN)] == "not_added"
    assert {b["batch_tokens"]: b["state"] for b in lv["batches"]}[EIGHT] == "unidentified"
    assert pair_of(lv, FOUR)["state"] == "undecided" and lv["point"]["status"] == "undetermined"
    assert lv["calibration_target_decision_61"] == dict(kind="undecided", tokens=FOUR,
                                                        note=lv["calibration_target_decision_61"]["note"])
    spec = chain([0.5, 0.5, 0.5])  # a not_decided 8x is decided again from the pairs at the deadline
    spec[FOUR] = dict(state="next", pts=[(1500, 3.30)])
    code, res, _ = run(tmp_path, make_plan(make_level(spec), generated_at=AFTER), "--final", name="e")
    lv = lvl(res)
    assert lv["extras_decided"][str(EIGHT)] == "not_added" and lv["point"]["status"] == "undetermined"
    for when in ("2026-11-07T23:58:59-05:00", "2026-10-30T09:00:00-04:00"):  # (d)
        code, res, dr = run(tmp_path, make_plan(make_level(chain([0.5, 0.55, 0.7, 0.7])), generated_at=when),
                            "--final", name="d")
        assert code == 1 and res is None and not dr.exists()
    for i, when in enumerate(("2026-11-07T23:59:00-05:00", "2026-11-08T04:59:00+00:00")):
        code, res, _ = run(tmp_path, make_plan(make_level(chain([0.5, 0.55, 0.7, 0.7])), generated_at=when),
                           "--final", name=f"ok{i}")
        assert code == 0
    for reason in ("a run is running", "a sweep job of level 0950 B 2097152 is in the queue"):  # (e)
        spec = chain([0.5, 0.55, 0.7, 0.7])
        spec[FOUR] = dict(state="wait", pts=[(1600, 3.29)], reason=reason)
        code, res, dr = run(tmp_path, make_plan(make_level(spec), generated_at=AFTER), "--final", name="r")
        assert code == 1 and res is None and not dr.exists()
    code, res, _ = run(tmp_path, make_plan(make_level({}, lr="wait"), generated_at=AFTER), "--final", name="w")
    assert lvl(res)["state"] == "not_final"  # the LR is not one of conditions 2-4
    for name, final in (("noq", True), ("noq0", False)):  # (f) revision 1: a plan made without --queue
        spec = chain([0.5, 0.55, 0.7, 0.7])
        spec[FOUR] = dict(state="next", pts=[(1600, 3.29)])
        plan = make_plan(make_level(spec), generated_at=AFTER, queue=None)
        code, res, dr = run(tmp_path, plan, *(["--final"] if final else []), name=name)
        if final:
            assert code == 1 and res is None and not dr.exists()
        else:
            assert code == 0 and lvl(res)["state"] == "not_final"  # without --final nothing changes


# ----------------------------------------------------------------------------- 10. the digest

def test_10_the_level_digest(tmp_path):
    lv = make_level(chain([0.5, 0.55, 0.7, 0.7]))
    text = json.dumps([[p["run_id"], p["K"], repr(p["L"])] for p in lv["points"]], separators=(",", ":"))
    want = hashlib.sha256(text.encode("utf-8")).hexdigest()
    code, res, _ = run(tmp_path, make_plan(lv), "--expect-level-digest", f"0950={want}")
    assert code == 0 and lvl(res)["points_digest"] == want
    wrong = hashlib.sha256(b"x").hexdigest()
    for arg in (f"0950={wrong}", f"0929={want}", "0950=abc"):
        code, res, dr = run(tmp_path, make_plan(lv), "--expect-level-digest", f"0950={want}",
                            "--expect-level-digest", arg, name="w")
        assert code == 1 and res is None and not dr.exists()


# ----------------------------------------------------------------------------- 11. the 0.5 mark

def test_11_the_three_values_of_the_mark(tmp_path):
    spec = chain([0.4, 0.55, 0.7])  # r(1/4) = 0.4: marked
    spec[FOUR] = censored(FOUR)  # (2x, 4x): a bound
    spec[HALF] = weak(12000 * 0.4)
    spec[ONE] = weak(12000 * 0.4 * 0.55)  # (1/2x, 1x): both weak, its r interval undetermined
    level = make_level(spec)
    code, res, _ = run(tmp_path, make_plan(level))
    lv = lvl(res)
    a, b = beta_ge0(level, 20261125, HALF), beta_ge0(level, 20261125, ONE)
    marks = {p["b"]: p["mark_0_5"] for p in lv["pairs"]}
    assert marks["1/2"] == "not_determinable" and (a | b).sum() > 250
    assert pair_of(lv, HALF)["r_interval"]["status"] == "undetermined"
    assert marks["2"] == "not_determinable" and pair_of(lv, TWO)["mark_why"] == "r is a bound in the measured data"
    assert marks["1/4"] == "marked" and pair_of(lv, QUARTER)["n_no_kstar"] == int(a.sum())  # decision 83: counted
    assert marks["1"] == "not_marked" and pair_of(lv, ONE)["n_no_kstar"] == int(b.sum())
    spec = chain([0.4, 0.55, 0.7, 0.7])
    code, res, _ = run(tmp_path, make_plan(make_level(spec)), name="m")
    lv = lvl(res)
    assert {p["b"]: p["mark_0_5"] for p in lv["pairs"]} == {"1/4": "marked", "1/2": "not_marked", "1": "not_marked",
                                                            "2": "not_marked"}
    assert pair_of(lv, QUARTER)["note"] == B.CHECK_5_3_5 and pair_of(lv, QUARTER)["r_interval"]["hi"] < 0.5
    spec[FOUR] = dict(state="unidentified", pts=[(1500, 3.30), (1700, 3.29)])
    code, res, _ = run(tmp_path, make_plan(make_level(spec)), name="u")
    p = pair_of(lvl(res), TWO)
    assert (p["mark_0_5"], p["mark_why"], p["note"]) == ("not_determinable", "no r in the measured data",
                                                         B.CANNOT_5_3_5)
