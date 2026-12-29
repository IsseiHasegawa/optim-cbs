"""exp07 part 20b (the request of 2026-12-29, sec. 5.1 items 5 and 6): todo7_estimates on made-up materials and
made-up resamples. Every number here is made up."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_exp07_part20b_world as W  # noqa: E402

FE, CP, R = W.FE, W.CP, W.R
ES = W._load("todo7_estimates", "exp07_todo7_estimates")
StopAndAsk = W.StopAndAsk
INF = math.inf
TOL = 1e-12


def rel(a, b):
    return abs(a / b - 1)


# ----------------------------------------------------------------------------- tool check 10

@pytest.mark.parametrize("arm,polar", [("beta0", "ns5"), ("beta0.95", "ns5"), ("beta0.99", "ns5"),
                                       ("control", "ns5"), ("beta0", "svd")])
def test_05_a_rebuilt_estimate_is_the_hand_formula(arm, polar):
    mats = W.made_up_materials(seed=11)
    before = copy.deepcopy(mats)
    bc = W.made_up_block_constants(21)
    mu, K, wk = ES.arm_settings(arm)
    assert (mu, K) == ((0.0, 1) if arm in ("beta0", "control") else (CP.BETA[arm], CP.K_OF[arm]))
    got = ES.rebuilt_estimate(mats, mu=mu, K=K, polar=polar, blocks=bc, weight_kappa=wk)
    rebuilt = ES.rebuilt_materials(mats, mu=mu, K=K, polar=polar, blocks=bc)
    want = W.hand_estimate(rebuilt, mu, K, polar, weight=wk)
    assert rel(got["token"], want) <= TOL and got["determined"] and got["reason"] is None
    assert rel(got["seq"] * 1024, got["token"]) <= TOL
    assert rel(got["bnd_tau0p9"], got["token"] / (1 - math.sqrt(0.9)) ** 2) <= TOL
    assert mats == before  # the original materials are not changed
    assert rebuilt["run"]["mu"] == mu and rebuilt["run"]["K"] == K and rebuilt["run"]["polar"] == polar
    if arm == "control":
        assert wk == pytest.approx(1 / 31, rel=1e-15)


def test_05_b_rebuilt_materials_need_every_matrix():
    mats = W.made_up_materials(seed=12)
    bc = W.made_up_block_constants(22)
    del bc[W.NAMES[7]]
    with pytest.raises(StopAndAsk, match="are not there"):
        ES.rebuilt_materials(mats, mu=0.0, K=1, polar="ns5", blocks=bc)


def test_05_c_rebuilt_estimate_not_determined():
    mats = W.made_up_materials(seed=13)
    for n in W.NAMES:
        mats["matrices"][n].update(X=0.5, Y=0.5)
    bc = W.made_up_block_constants(23, scale=1000.0)
    got = ES.rebuilt_estimate(mats, mu=0.0, K=1, polar="ns5", blocks=bc)
    assert got["token"] == INF and not got["determined"] and got["reason"] == "the denominator is not positive"


def formula_ratio(mats, bc_beta, bc_main, k_beta, k_main):
    """Figure D v3.1 sec. 2.4 (c) written out (rad^U as r_l, D0 as ||G||_S1 - ...)."""
    def parts(bc):
        num = den = 0.0
        for n in W.NAMES:
            m = mats["matrices"][n]
            a, b = min(x["a"] for x in bc[n]), max(x["b"] for x in bc[n])
            lmin, lmax = min(x["ell"] for x in bc[n]), max(x["ell"] for x in bc[n])
            sgn = lambda x: 0.0 if x == 0 else math.copysign(1.0, x)  # noqa: E731
            r = 0.5 * (m["X"] * sgn(m["Y"]) + m["Y"] * sgn(m["X"])) * m["w_s1"]
            t = (b / a) * (lmax / lmin)
            num += m["W_fro"] * (b / lmin) * m["numerator"]["8192"]["nu"]
            den += m["W_fro"] * (a / lmax) * (m["D0"] - t * r)
        return num, max(den, 0.0)
    nb, db = parts(bc_beta)
    nm, dm = parts(bc_main)
    return (k_beta / k_main) * (nb / nm) ** 2 * (dm / db) ** 2


def test_05_d_composite_ratios_are_the_formula():
    mats = W.made_up_materials(seed=14)
    cba = {a: W.made_up_block_constants(30 + i) for i, a in enumerate(CP.ARMS)}
    got = ES.composite_ratios(mats, cba)
    for a in CP.ARMS:
        want = formula_ratio(mats, cba[a], cba["beta0.95"], CP.KAPPA[a], CP.KAPPA["beta0.95"])
        assert rel(got[a]["value"], want) <= TOL, a
    assert got["beta0.95"]["value"] == 1.0
    # two materials that share the frozen quantities: composites' ratio is the formula's
    m2 = copy.deepcopy(mats)
    m2["run"].update(mu=0.98, K=183)
    m1 = copy.deepcopy(mats)
    m1["run"].update(mu=0.95, K=72)
    for n in W.NAMES:
        m1["matrices"][n]["blocks"] = cba["beta0.95"][n]
        m2["matrices"][n]["blocks"] = cba["beta0.98"][n]
    t1 = FE.composites(m1)["versions"]["main"]["A"]["U"]["token"]
    t2 = FE.composites(m2)["versions"]["main"]["A"]["U"]["token"]
    assert rel(t2 / t1, formula_ratio(mats, cba["beta0.98"], cba["beta0.95"], CP.KAPPA["beta0.98"],
                                      CP.KAPPA["beta0.95"])) <= TOL


def test_05_e_composite_ratios_without_constants_or_with_a_bad_denominator():
    mats = W.made_up_materials(seed=15)
    for n in W.NAMES:
        mats["matrices"][n].update(X=0.5, Y=0.5)
    cba = {a: W.made_up_block_constants(40 + i) for i, a in enumerate(CP.ARMS)}
    cba["beta0.8"] = None
    got = ES.composite_ratios(mats, cba)
    assert got["beta0.8"]["value"] is None and got["beta0.8"]["reason"] == "定数がない"
    got = ES.composite_ratios(mats, dict(cba, **{"beta0.95": None}))
    assert all(v["value"] is None and v["reason"] == "主の比べの腕の定数がない" for v in got.values())
    bad = W.made_up_block_constants(50, scale=1000.0)
    got = ES.composite_ratios(mats, dict(cba, beta0=bad))
    assert got["beta0"]["value"] == INF and got["beta0.5"]["value"] > 0
    got = ES.composite_ratios(mats, dict(cba, **{"beta0.95": bad}))
    assert got["beta0.5"]["value"] == 0.0 and got["beta0.95"]["value"] is None
    assert got["beta0.95"]["reason"] == "the ratio is undecided (inf/inf)"


def test_05_f_kappa_only_estimate():
    mau = dict(token=2.0e4, bnd_tau0p9=2.0e4 / (1 - math.sqrt(0.9)) ** 2, nonfinite=False)
    K_ck = 601
    e = ES.kappa_only_estimate(mau, K_ck, CP.KAPPA["beta0.95"], 0.9)
    assert rel(e["value"], mau["bnd_tau0p9"] * CP.KAPPA["beta0.95"] / FE.kappa_nes(0.95, K_ck)) <= TOL
    assert ES.tau_factor(0.9) == 1.0
    assert rel(ES.tau_factor(0.5), (1 - math.sqrt(0.9)) ** 2 / (1 - math.sqrt(0.5)) ** 2) <= TOL
    e5 = ES.kappa_only_estimate(mau, K_ck, CP.KAPPA["beta0.95"], 0.5)
    assert rel(e5["value"], e["value"] * ES.tau_factor(0.5)) <= TOL
    e0 = ES.kappa_only_estimate(mau, K_ck, 1.0, 0.9)
    assert rel(e0["value"], mau["bnd_tau0p9"] / FE.kappa_nes(0.95, K_ck)) <= TOL
    ec = ES.kappa_only_estimate(mau, K_ck, 1 / 31, 0.9)
    assert rel(ec["value"], e0["value"] / 31) <= TOL
    jsonable = dict(token={"infinite": True}, bnd_tau0p9={"infinite": True}, nonfinite=True)
    bad = ES.kappa_only_estimate(jsonable, K_ck, 1.0, 0.9)
    assert bad["value"] is None and bad["reason"]
    assert ES.kappa_only_estimate(None, K_ck, 1.0, 0.9)["reason"] == "図Bの推定がない"
    # the ratio to the local value: the ends swap; a crossing of 0 gives +inf and +inf gives 0
    r = ES.estimate_over_local(100.0, 50.0, 25.0, 200.0)
    assert r == dict(point=2.0, lower=0.5, upper=4.0)
    r = ES.estimate_over_local(100.0, 0.0, 0.0, INF)
    assert r == dict(point=INF, lower=0.0, upper=INF)
    r = ES.estimate_over_local(100.0, INF, 10.0, INF)
    assert r == dict(point=0.0, lower=0.0, upper=10.0)


def test_05_g_check_block_constants_refuses():
    good = W.made_up_block_constants(60)
    assert ES.check_block_constants(good)[W.NAMES[0]][0]["a"] == good[W.NAMES[0]][0]["a"]
    cases = []
    c = copy.deepcopy(good)
    del c[W.NAMES[3]]
    cases.append((c, "is not there"))
    c = copy.deepcopy(good)
    c[W.NAMES[3]] = c[W.NAMES[3]][:7]
    cases.append((c, "does not have 8 blocks"))
    c = copy.deepcopy(good)
    del c[W.NAMES[3]][2]["ell"]
    cases.append((c, "has no ell"))
    c = copy.deepcopy(good)
    c[W.NAMES[3]][2]["s_min"] = math.nan
    cases.append((c, "s_min is not a finite number"))
    c = copy.deepcopy(good)
    c[W.NAMES[3]][2]["b"] = INF
    cases.append((c, "b is not a finite number"))
    c = copy.deepcopy(good)
    c[W.NAMES[3]][2]["rank"] = 3.0
    cases.append((c, "rank is not an integer"))
    c = copy.deepcopy(good)
    c[W.NAMES[3]][2]["rank"] = True
    cases.append((c, "rank is not an integer"))
    c = copy.deepcopy(good)
    del c[W.NAMES[3]][2]["rank"]
    cases.append((c, "has no rank"))
    cases.append((dict(made_up=1), "is not there"))
    for bc, text in cases:
        with pytest.raises(StopAndAsk, match=text) as e:
            ES.check_block_constants(bc)
        row = good[W.NAMES[3]][2]
        assert not any(repr(row[k]) in str(e.value) for k in ("a", "b", "ell", "s_min"))


@pytest.mark.parametrize("beta", [0.5, 0.8, 0.9, 0.95, 0.98, 0.99])
def test_05_h_stationary_kappa(beta):
    assert abs(ES.kappa_nes_stationary(beta) - FE.kappa_nes(beta, 10 ** 6)) <= TOL
    assert ES.kappa_nes_stationary(0.0) == 1.0


# ----------------------------------------------------------------------------- item 6: the subtopic

def cr(value, lower, upper):
    return dict(value_token=value, lower_token=lower, upper_token=upper)


def test_06_a_looseness_words_and_ends():
    assert ES.looseness(1000.0, cr(100.0, 50.0, 200.0))["word"] == "推定値が上"   # lower 5 > 1
    assert ES.looseness(10.0, cr(100.0, 50.0, 200.0))["word"] == "推定値が下"     # upper 0.2 < 1
    assert ES.looseness(100.0, cr(100.0, 50.0, 200.0))["word"] == "区別できない"
    lo = ES.looseness(200.0, cr(100.0, 50.0, 200.0))  # lower end exactly 1
    assert lo["lower"] == 1.0 and lo["word"] == "区別できない"
    up = ES.looseness(50.0, cr(100.0, 50.0, 200.0))  # upper end exactly 1
    assert up["upper"] == 1.0 and up["word"] == "区別できない"
    assert ES.looseness(INF, cr(100.0, 50.0, 200.0))["word"] is None
    assert ES.looseness(100.0, cr(0.0, 0.0, 10.0))["upper"] == INF


def test_06_b_decomposition():
    d = ES.decomposition(400.0, 200.0, 100.0)
    assert d["estimate_over_B1"] == 2.0 and d["B1_over_Bloc"] == 2.0
    d = ES.decomposition(400.0, None, 100.0)
    assert d["estimate_over_B1"] is None and d["B1_over_Bloc"] is None and d["estimate_over_B1_reason"]
    d = ES.decomposition(400.0, 200.0, INF)
    assert d["estimate_over_B1"] == 2.0 and d["B1_over_Bloc"] is None


def test_06_c_map_ratio():
    rng = np.random.default_rng(3)
    ca = list(rng.uniform(50, 150, 2000))
    cb = list(rng.uniform(100, 300, 2000))
    ca[0], cb[1] = 0.0, INF
    ra, rb = dict(value=100.0, crossings=ca), dict(value=200.0, crossings=cb)
    lo, up = R.ratio_interval(ca, cb)
    m = ES.map_ratio(ra, rb, 3.0, 6.0)
    assert m["point"] == 0.5 and (m["lower"], m["upper"]) == (lo, up)
    assert m["estimate_ratio"] == 0.5 and m["estimate_in_interval"] is True and "verdict_from_figD" not in m
    m = ES.map_ratio(ra, rb, up, 1.0)  # the estimates' ratio at the interval's end is inside
    assert m["estimate_in_interval"] is True
    m = ES.map_ratio(ra, rb, up * 1.001, 1.0)
    assert m["estimate_in_interval"] is False
    m = ES.map_ratio(ra, rb, INF, 1.0, figD_verdict="予測と合う")
    assert m["estimate_ratio"] is None and m["estimate_in_interval"] is None
    assert m["verdict_from_figD"] == "予測と合う"
    with pytest.raises(StopAndAsk):
        ES.map_ratio(ra, dict(value=1.0, crossings=cb[:10]), 1.0, 1.0)


STEPS = [100, 141, 200, 283, 400, 566, 800, 1131, 1600]


def lines_of(p1_step=400, null_p1=(), null_p2=()):
    out = {}
    for line in (1, 2, 3):
        out[line] = dict(P1=None if line in null_p1 else f"l{line}_P1", P1_step=None if line in null_p1 else p1_step,
                         points=[dict(name=f"l{line}_s{s}", step=s) for s in STEPS],
                         P2=None if line in null_p2 else f"l{line}_P2")
    return out


def summ(arms=None, constants=None, um=None, done=None):
    st = dict({"v1:beta0": "measured", "v1:beta0.95": "measured", "v2:beta0": "measured",
               "v2:beta0.95": "stopped_extending"}, **(arms or {}))
    return dict(unmeasurable=um, done=done, arms={t: dict(status=s) for t, s in st.items()},
                constants=dict(dict(beta0="s4_0001", **{"beta0.95": "c256_0002"}), **(constants or {})))


def items(out, n):
    return [(e["point"], e["map"], e["version"], e["how"]) for e in out if e["item"] == n]


def test_06_d_priority_with_every_arm_of_figure_d():
    out = ES.subtopic_priority(summ(), summ(arms={"v2:beta0": "measured"}), lines_of())
    assert [e["item"] for e in out] == sorted(e["item"] for e in out)
    assert items(out, 0) == []
    assert items(out, 1) == [("l3_P1", 1, "i", "measure")]
    assert items(out, 2) == [("l2_P1", 2, "i", "measure"), ("l1_P1", 1, "i", "measure")]
    assert items(out, 3) == [("l3_P1", 2, "ii", "share"), ("l3_P1", 3, "ii", "share"),
                             ("l2_P1", 2, "ii", "measure"), ("l1_P1", 1, "ii", "measure")]
    # every other plotted point from P1 (index 4), before then after, then the rest; one point of each line in turn
    order = [STEPS[j] for j in (2, 6, 0, 8, 1, 3, 5, 7)]
    want4 = [(f"l{line}_s{s}", line, "ii", "measure") for s in order for line in (3, 2, 1)]
    assert items(out, 4) == want4
    assert items(out, 5) == [("l3_P2", 2, "i", "share"), ("l3_P2", 3, "i", "share"),
                             ("l2_P2", 2, "i", "measure"), ("l1_P2", 1, "i", "measure")]


def test_06_e_priority_when_figure_d_lacks_arms():
    # version (ii) of beta0.95 cut by the cap and beta0's constants missing: item 0 only, not again in item 3
    p1 = summ(arms={"v2:beta0.95": "cap_unmeasured"}, constants=dict(beta0=None))
    out = ES.subtopic_priority(p1, None, lines_of())
    assert items(out, 0) == [("l3_P1", 3, "ii", "measure"), ("l3_P1", 2, "constants", "measure")]
    assert items(out, 3)[:1] == [("l3_P1", 2, "ii", "share")]
    assert ("l3_P1", 3, "ii", "measure") not in items(out, 3) and ("l3_P1", 3, "ii", "share") not in items(out, 3)
    # no P2 of Figure D: line 3's P2 is measured (both maps)
    assert items(out, 5)[:2] == [("l3_P2", 2, "i", "measure"), ("l3_P2", 3, "i", "measure")]
    # Figure D did not run: all six in item 0, in Figure D's order
    out = ES.subtopic_priority(None, None, lines_of())
    assert items(out, 0) == [("l3_P1", 2, "i", "measure"), ("l3_P1", 3, "i", "measure"),
                             ("l3_P1", 2, "ii", "measure"), ("l3_P1", 3, "ii", "measure"),
                             ("l3_P1", 2, "constants", "measure"), ("l3_P1", 3, "constants", "measure")]
    assert not any(p == "l3_P1" for p, *_ in items(out, 3))


def test_06_f_priority_when_p1_is_not_measurable():
    um = summ(um=dict(reason="no_crossing"))
    um["arms"] = {}
    out = ES.subtopic_priority(um, None, lines_of())
    assert items(out, 0) == [] and items(out, 1) == []
    assert items(out, 3)[:2] == [("l3_P1", 2, "ii", "measure"), ("l3_P1", 3, "ii", "measure")]
    inp = dict(um, unmeasurable=dict(reason="input"))
    out = ES.subtopic_priority(inp, None, lines_of())
    assert not any(e["point"] == "l3_P1" for e in out)


def test_06_g_priority_line_3_p2_and_null_points():
    # P2's input does not measure, or P2 is not measurable: line 3's P2 is not listed
    for p2 in (summ(done=dict(measured=False, reason="input")), summ(um=dict(reason="le16"))):
        out = ES.subtopic_priority(summ(), p2, lines_of())
        assert [p for p, *_ in items(out, 5)] == ["l2_P2", "l1_P2"]
    # a P2 measured in part: share only for the arm Figure D measured
    out = ES.subtopic_priority(summ(), summ(arms={"v1:beta0.95": "cap_unmeasured"}), lines_of())
    assert items(out, 5)[:2] == [("l3_P2", 2, "i", "share"), ("l3_P2", 3, "i", "measure")]
    # a line with no P1: not in items 2 and 3, its points from the front in item 4
    out = ES.subtopic_priority(summ(), None, lines_of(null_p1=(2,), null_p2=(1,)))
    assert all(p != "l2_P1" for p, *_ in items(out, 2) + items(out, 3))
    l2 = [p for p, m, *_ in items(out, 4) if m == 2]
    assert l2 == [f"l2_s{s}" for s in STEPS]
    assert [p for p, *_ in items(out, 5)] == ["l3_P2", "l3_P2", "l2_P2"]
