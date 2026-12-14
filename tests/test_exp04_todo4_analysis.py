"""exp04 TODO4 revision 2 (todo/todo4.md "改定2で加えた決まり"): b* and its interval (item 1), the check of the base
run's window against revision 2's values (item 2), x0 and the predicted critical batch sizes (item 4), the gaps (item
5), which estimate is closer (item 6), the records (item 7), the figure (item 8) and the report material (item 9).
CPU only, no network. The window values are TODO3's base run as its check printed them (denominator up at steps 95
... 667), which revision 2 item 2 fixed.
"""
import copy
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp04_small_scale_colab"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp04_todo2_check as CHK2  # noqa: E402
import exp04_todo4_check as CHK  # noqa: E402
import test_exp04_todo3 as T3T  # noqa: E402  (its estimate rows; none of its tests or fixtures)
import test_exp04_todo4 as T4T  # noqa: E402  (its base run, sweep and records; none of its tests or fixtures)
import todo4_bstar as BS  # noqa: E402
import todo4_figure as FIG  # noqa: E402
import todo4_plan as PL  # noqa: E402
import track3_muonh_s2_plan as MP  # noqa: E402  (stream M's pair rule, stream W 5.3-1; not changed)

TARGET = 3.89389
CORE_UP = [157979.58300505782, 225699.2558186001, 279729.91816957126, 349407.08940592885, 378556.820822552,
           465246.90494326234, 546231.6956195299]
MUONH_UP = [4867.966923417136, 6859.95674459828, 8501.285645647331, 10618.839875700829, 11504.730048720694,
            14139.33061754314, 16600.541467514104]
CORE_LO = [386009.3489166831, 808647.2699819324, 1348852.936936329, 2633295.230523116, 3461030.288159645,
           8328150.722867751, 52570154.32972415]
MUONH_LO = [11894.4531116786, 24578.217033077104, 40993.05567992485, 80028.54334156275, 105184.26023655626,
            253101.04216108302, 1597660.9081873272]
S1_D0 = [176695.66876144224, 247247.39318105826, 305082.3270062198, 388951.3756196434, 418916.07815722295,
         525978.776072279, 626852.1857471077]
MEANS = dict(core_up=sum(CORE_UP) / 7, muonh_up=sum(MUONH_UP) / 7, core_lo=sum(CORE_LO) / 7,
             muonh_lo=sum(MUONH_LO) / 7, s1_d0=sum(S1_D0) / 7)
WITHIN = dict(core_up=[min(CORE_UP), max(CORE_UP)], muonh_up=[min(MUONH_UP), max(MUONH_UP)])
JA = {"補正あり": BS.WITH, "補正なし": BS.WITHOUT, "同じくらい": BS.SAME, "決まらない": BS.UNDECIDED}


def real_rows(change=None):
    """TODO3's base run's estimate rows with the values above at the 7 points; the point at 762 lies after s_hit."""
    out = []
    for i, step in enumerate(T3T.POINTS):
        r = T3T.cbs_row(step)
        j, f = min(i, 6), (1.1 if i == 7 else 1.0)
        m = r["estimates"]["muonh"]
        m["up"].update(b_core_tokens=CORE_UP[j] * f, b_muonh_tokens=MUONH_UP[j] * f)
        m["lo"].update(b_core_tokens=CORE_LO[j] * f, b_muonh_tokens=MUONH_LO[j] * f)
        r["estimates"]["s1"]["d0"].update(b_s1_tokens=S1_D0[j] * f)
        if change and step in change:
            m["up"]["b_core_tokens"] += change[step]
        out.append(r)
    return out


def make_real(tmp, bc=200000.0, rows=None, vals=None):
    drive, todo3 = tmp / "todo4", tmp / "todo3"
    drive.mkdir(parents=True)
    T4T.put_base(todo3, vals=T4T.TODO3_BASE_VALS if vals is None else vals, rows=real_rows() if rows is None else rows)
    T4T.put_sweep(drive, bc=bc)
    return SimpleNamespace(drive=drive, todo3=todo3, tmp=tmp)


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """A plan run to its end on the known curve (bc 200,000: the knee pair (65,536, 131,072) after 32,768 was added)
    with the base run's real window, and the check's result."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("EXP04_TEST", "1")
        r = make_real(tmp_path_factory.mktemp("real"))
        r.res = CHK.check(r.drive, r.todo3)
    return r


def chain(batches, rs, k0=10000.0):
    """K* ranges of identified batches with K*(2b) / K*(b) = rs."""
    ks = [k0]
    for r in rs:
        ks.append(ks[-1] * r)
    return {b: BS.k_range("identified", k) for b, k in zip(batches, ks)}


MAIN4 = [65536, 131072, 262144, 524288]


# ----------------------------------------------------------------------------- item 4: x0

def test_x0_from_the_formula_is_4_0261_to_four_decimals():
    x0 = BS.x0_exact()
    assert f"{x0:.4f}" == BS.X0_TEXT == "4.0261"
    assert x0 == pytest.approx(4.026143007, abs=1e-9)
    assert BS.response_ratio(x0) == pytest.approx(0.6, rel=1e-12)
    lo, hi = 1.5, 50.0  # bisection on r(x) = 0.6, r increasing in x
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if BS.response_ratio(mid) < 0.6 else (lo, mid)
    assert x0 == pytest.approx(lo, rel=1e-12)


def test_the_fixed_window_means_are_the_requests_values():
    assert [round(MEANS[k], 2) for k in ("core_up", "muonh_up", "muonh_lo", "s1_d0")] == [
        343264.47, 10441.81, 301920.07, 384246.26]
    assert round(MEANS["core_lo"], 1) == 9933734.3
    assert round(MEANS["muonh_up"] / MEANS["core_up"], 4) == 0.0304


# ----------------------------------------------------------------------------- item 6's tables

TABLE1 = {"4.0261": (42040, 1382032, 241041, 202691, 286648), "1": (10442, 343264, 59869, 50344, 71197),
          "0.25": (2610, 85816, 14967, 12586, 17799)}
TABLE1_LINES = ["     | 4.0261（主） | 42,040 | 1,382,032 | 241,041 | 202,691〜286,648 |",
                "     | 1 | 10,442 | 343,264 | 59,869 | 50,344〜71,197 |",
                "     | 0.25 | 2,610 | 85,816 | 14,967 | 12,586〜17,799 |"]
TABLE2 = [
    ("(32,768, 65,536)が最初の組で「超える」", "b*＜32,768（上界）", ("補正あり", "補正あり", "決まらない")),
    ("(65,536, 131,072)が最初の組で「超える」（32,768を足さなかった場合）", "b*＜65,536（上界）",
     ("補正あり", "決まらない", "決まらない")),
    ("(65,536, 131,072)（32,768を足した後）", "32,768〜65,536", ("補正あり", "補正あり〜同じくらい", "補正なし")),
    ("(131,072, 262,144)", "65,536〜131,072", ("補正あり", "同じくらい〜補正なし", "補正なし")),
    ("(262,144, 524,288)", "131,072〜262,144", ("補正あり〜同じくらい", "補正なし", "補正なし")),
    ("(524,288, 1,048,576)（1,048,576を足した後）", "262,144〜524,288", ("同じくらい〜補正なし", "補正なし", "補正なし")),
    ("すべて「超えない」（1,048,576を足さなかった場合）", "b*＞262,144（下界）", ("決まらない", "補正なし", "補正なし")),
    ("1,048,576を足してもすべて「超えない」", "b*＞524,288（下界）", ("補正なし", "補正なし", "補正なし")),
]


def todo4_text():
    return (EXP / "todo" / "todo4.md").read_text()


def test_the_tables_here_are_todo4_md_s():
    text = todo4_text()
    for line in TABLE1_LINES:
        assert line in text.splitlines()
    for pair, rng, cells in TABLE2:
        assert f"     | {pair} | {rng} | {' | '.join(cells)} |" in text.splitlines()


def set_of(rng):
    num = lambda t: float(t.replace(",", ""))  # noqa: E731
    if rng.startswith("b*＜"):
        return dict(kind="upper", value=num(rng[3:].split("（")[0]))
    if rng.startswith("b*＞"):
        return dict(kind="lower", value=num(rng[3:].split("（")[0]))
    lo, hi = rng.split("〜")
    return dict(kind="between", low=num(lo), high=num(hi))


def comparison_for(s):
    pt = dict(set=s)
    return BS.comparison(MEANS, WITHIN, BS.x0_exact(), pt, pt, dict(status="undetermined"))


def test_item_4_values_and_item_6_s_first_table():
    c = comparison_for(dict(kind="value", value=100000.0))
    assert round(c["predicted"]["with_up"]) == 42040 and round(c["predicted"]["without_up"]) == 1382032
    assert [round(v) for v in c["within"]["with_up"]] == [19599, 66836]
    assert [round(v) for v in c["within"]["without_up"]] == [636048, 2199207]
    assert BS.x0_names() == list(TABLE1) == list(c["closer"])
    for name, (pw, pn, g, lo, hi) in TABLE1.items():
        j = c["closer"][name]
        assert [round(j["p_with"]), round(j["p_without"]), round(j["band"]["g"]), round(j["band"]["low"]),
                round(j["band"]["high"])] == [pw, pn, g, lo, hi]


def verdicts_over(lo, hi, p_with, p_without, n=4001):
    """The judgements of values of b* from lo up to hi (the knee pair's range: hi is never reached), in order."""
    seq = []
    for i in range(n):
        v = lo * (hi / lo) ** (i / n)
        j = BS.judge(dict(kind="value", value=v), p_with, p_without)[0]
        if not seq or seq[-1] != j:
            seq.append(j)
    return seq


@pytest.mark.parametrize("pair,rng,cells", TABLE2, ids=[str(i) for i in range(len(TABLE2))])
def test_item_6_s_second_table(pair, rng, cells):
    s = set_of(rng)
    c = comparison_for(s)
    for name, cell in zip(BS.x0_names(), cells):
        j = c["closer"][name]
        want = [JA[x] for x in cell.split("〜")]
        if s["kind"] == "between":
            assert verdicts_over(s["low"], s["high"], j["p_with"], j["p_without"]) == want, (name, cell)
            assert j["closer"] == (want[0] if len(want) == 1 else BS.UNDECIDED)
        else:
            assert [j["closer"]] == want, (name, cell)
    got = [c["closer"][n]["closer"] for n in BS.x0_names()]
    assert c["disagree"] == (len({v for v in got if v != BS.UNDECIDED}) > 1)
    assert c["undetermined_x0"] == [n for n, v in zip(BS.x0_names(), got) if v == BS.UNDECIDED]
    if s["kind"] != "between":
        assert c["disagree"] is False and c["undetermined_x0"] == [n for n, x in zip(BS.x0_names(), cells)
                                                                   if x == "決まらない"]


def test_the_band_rule_is_the_half_doubling_rule_for_a_value():
    """Item 6's second sentence: for a value, |gap| within 0.5 of each other is about the same, else the smaller."""
    for name in BS.x0_names():
        x = BS.x0_exact() if name == BS.X0_TEXT else float(name)
        pw, pn = x * MEANS["muonh_up"], x * MEANS["core_up"]
        band = BS.band(pw, pn)
        for i in range(3001):
            v = 2000 * (5e6 / 2000) ** (i / 3000)
            if min(abs(math.log(v / band["low"])), abs(math.log(v / band["high"]))) < 1e-9:
                continue
            assert BS.judge(dict(kind="value", value=v), pw, pn)[0] == BS.judge_by_gaps(v, pw, pn)


# ----------------------------------------------------------------------------- item 1: b*

ROW_CASES = [  # (batches, r of each pair, status, set) for the rows of item 6's second table
    ([32768] + MAIN4, [0.7, 0.8, 0.85, 0.9], BS.BELOW, dict(kind="upper", value=32768.0)),
    (MAIN4, [0.7, 0.8, 0.9], BS.BELOW, dict(kind="upper", value=65536.0)),
    ([32768] + MAIN4, [0.5, 0.7, 0.8, 0.9], BS.OK, (32768, 65536)),
    (MAIN4, [0.5, 0.7, 0.8], BS.OK, (65536, 131072)),
    (MAIN4, [0.4, 0.5, 0.7], BS.OK, (131072, 262144)),
    (MAIN4 + [1048576], [0.4, 0.5, 0.55, 0.7], BS.OK, (262144, 524288)),
    (MAIN4, [0.4, 0.5, 0.55], BS.ABOVE, dict(kind="lower", value=262144.0)),
    (MAIN4 + [1048576], [0.4, 0.5, 0.55, 0.58], BS.ABOVE, dict(kind="lower", value=524288.0)),
]


@pytest.mark.parametrize("i", range(len(ROW_CASES)))
def test_b_star_of_each_row_and_its_judgements(i):
    batches, rs, status, want = ROW_CASES[i]
    pt = BS.point(chain(batches, rs), batches, True)
    assert pt["code"] == status
    cells = TABLE2[i][2]
    c = comparison_for(pt["set"])
    if status == BS.OK:
        lo, hi = want
        k = next(j for j, r in enumerate(rs) if r > 0.6)
        expect = math.exp(math.log(lo) + (0.6 - rs[k - 1]) / (rs[k] - rs[k - 1]) * math.log(2))
        assert pt["bstar"] == pytest.approx(expect, rel=1e-12) and lo <= pt["bstar"] < hi
        assert pt["knee_pair"] == [hi, 2 * hi]
        assert pt["bstar_geometric"] == pytest.approx(pt["bstar"] * math.sqrt(2))
        assert pt["bstar_larger"] == pytest.approx(pt["bstar"] * 2)
        assert set_of(TABLE2[i][1]) == dict(kind="between", low=float(lo), high=float(hi))
        for name, cell in zip(BS.x0_names(), cells):
            assert c["closer"][name]["closer"] in [JA[x] for x in cell.split("〜")]
    else:
        assert pt["set"] == want == set_of(TABLE2[i][1]) and pt["bstar"] is None
        for name, cell in zip(BS.x0_names(), cells):
            assert c["closer"][name]["closer"] == JA[cell]


def one_pair(a, b):
    lo = np.array([[a["lo"], b["lo"]]])
    hi = np.array([[a["hi"], b["hi"]]])
    st, r_lo, r_hi, valued = BS.pair_states(lo, hi)
    return int(st[0, 0]), float(r_lo[0, 0]), float(r_hi[0, 0])


V = lambda k: BS.k_range("identified", k)  # noqa: E731
LOWER = lambda kmax: BS.k_range("censored_above", k_max=kmax)  # noqa: E731
UPPER = lambda kmin: BS.k_range("censored_below", k_min=kmin)  # noqa: E731
NONE = BS.k_range("unidentified")


@pytest.mark.parametrize("a,b,state,r_low,r_high", [
    (V(1000), LOWER(500), BS.UND, 0.5, math.inf),
    (V(1000), LOWER(700), BS.EXC, 0.7, math.inf),
    (LOWER(2000), V(1500), BS.UND, 0.0, 0.75),
    (LOWER(2000), V(1000), BS.NOT, 0.0, 0.5),
    (UPPER(300), V(250), BS.EXC, 250 / 300, math.inf),       # K* upper bound: not in production
    (UPPER(300), V(150), BS.UND, 0.5, math.inf),
    (V(1000), UPPER(500), BS.NOT, 0.0, 0.5),
    (V(1000), UPPER(700), BS.UND, 0.0, 0.7),
    (UPPER(300), UPPER(200), BS.UND, 0.0, math.inf),         # both bounds
    (LOWER(1000), LOWER(800), BS.UND, 0.0, math.inf),
    (UPPER(300), LOWER(800), BS.EXC, 800 / 300, math.inf),
    (UPPER(300), LOWER(100), BS.UND, 100 / 300, math.inf),
    (LOWER(1000), UPPER(500), BS.NOT, 0.0, 0.5),
    (LOWER(1000), UPPER(700), BS.UND, 0.0, 0.7),
])
def test_pairs_with_bounds(a, b, state, r_low, r_high):
    assert one_pair(a, b) == (state, pytest.approx(r_low), r_high if math.isinf(r_high) else pytest.approx(r_high))


@pytest.mark.parametrize("state", ["unidentified", "unfittable", "failed", "stopped", None, "consult"])
def test_a_batch_without_a_range_undecides_its_pairs(state):
    rg = BS.k_range(state, 1000.0, 2000, 500)
    assert rg["kind"] == "none"
    assert one_pair(V(1000), rg)[0] == one_pair(rg, V(1000))[0] == BS.UND


def test_the_r_range_rule_gives_production_s_answer_where_production_has_one():
    """Stream W 5.3-1 as stream M implements it (scripts/track3_muonh_s2_plan.py pair): a value, K* above K_max
    (a lower bound) or unidentified on each side; the r-range rule gives the same state (and r for two values)."""
    ks = [500.0, 600.0, 700.0, 833.3333333, 1000.0, 1200.0, 1666.6666667, 2000.0, 3000.0]
    code = {"exceeds": BS.EXC, "not_exceeds": BS.NOT, "undecided": BS.UND}
    n = 0
    for ka in ("value", "lower", "none"):
        for kb in ("value", "lower", "none"):
            for x in ks:
                for y in ks:
                    rows, mine = {}, []
                    for batch, kind, k in ((65536, ka, x), (131072, kb, y)):
                        if kind == "value":
                            rows[batch] = dict(state="identified", fit=dict(kstar=k))
                            mine.append(BS.k_range("identified", k))
                        elif kind == "lower":
                            rows[batch] = dict(state="censored_above", k_max=k)
                            mine.append(BS.k_range("censored_above", k_max=k))
                        else:
                            rows[batch] = dict(state="unidentified")
                            mine.append(BS.k_range("unidentified"))
                    prod = MP.pair(rows, 65536, 131072)
                    st, r_lo, _ = one_pair(*mine)
                    assert st == code[prod["state"]], (ka, kb, x, y, prod)
                    if (ka, kb) == ("value", "value"):
                        assert r_lo == prod["r"]
                    n += 1
    assert n == 9 * 81 and MP.R_LIMIT == BS.R_LIMIT == 0.6


def knee_of(states, rs=None):
    st = np.array([states], dtype=np.int8)
    r = np.array([rs if rs else [0.5] * len(states)], dtype=float)
    valued = np.ones_like(st, dtype=bool)
    coords = [2 ** (15 + i) for i in range(len(states))]
    out = BS.knee(st, r, valued, coords)
    return [x[0] for x in out]


def test_not_exceed_undecided_not_exceed_leaves_b_star_undetermined():
    assert knee_of([BS.NOT, BS.UND, BS.NOT])[0] == BS.UNDET
    # the same from K* ranges: a batch above K_max between two values
    batches = [32768] + MAIN4[:3]
    rg = {32768: V(10000), 65536: V(5000), 131072: LOWER(2000), 262144: V(1000)}
    pt = BS.point(rg, batches, True)
    assert [p["state"] for p in pt["pairs"]] == ["does not exceed", "undecided", "does not exceed"]
    assert pt["code"] == BS.UNDET and pt["set"] == dict(kind="none") and pt["bstar"] is None


def test_an_undecided_pair_before_the_knee_leaves_b_star_undetermined_and_after_it_is_recorded():
    assert knee_of([BS.UND, BS.EXC])[0] == BS.UNDET
    st, bs, k, rec, ua = knee_of([BS.NOT, BS.EXC, BS.UND], [0.5, 0.7, 0.5])
    assert st == BS.OK and k == 1 and ua and not rec
    assert bs == pytest.approx(2 ** 15 * math.sqrt(2))


def test_crossing_twice_takes_the_first_crossing_and_records_it():
    batches = [32768] + MAIN4
    pt = BS.point(chain(batches, [0.5, 0.7, 0.5, 0.7]), batches, True)
    assert pt["code"] == BS.OK and pt["knee_pair"] == [65536, 131072] and pt["recrossing"]
    assert pt["bstar"] == pytest.approx(32768 * math.sqrt(2), rel=1e-12)
    assert not BS.point(chain(batches, [0.5, 0.7, 0.8, 0.9]), batches, True)["recrossing"]


def test_a_bound_in_the_knee_pair_or_the_pair_before_it_gives_two_coordinates():
    batches = MAIN4[:3]
    before = {65536: LOWER(10000), 131072: V(5000), 262144: V(4000)}   # (0, 0.5]: does not exceed; then 0.8
    knee = {65536: V(10000), 131072: V(5000), 262144: LOWER(4000)}     # 0.5; then (0.8, inf): exceeds
    for rg in (before, knee):
        pt = BS.point(rg, batches, True)
        assert pt["code"] == BS.BETWEEN and pt["set"] == dict(kind="between", low=65536.0, high=131072.0)
        assert pt["bstar"] is None and pt["knee_pair"] == [131072, 262144]


def test_out_of_range_is_a_bound_after_the_batch_rule_and_undetermined_without_it():
    """Revision 1 item 4 (b): with the batch rule not used, out of range is undetermined; a knee inside is
    interpolated (revision 2 reading 5)."""
    first = chain(MAIN4, [0.7, 0.8, 0.9])
    none_ = chain(MAIN4, [0.4, 0.5, 0.55])
    inside = chain(MAIN4, [0.5, 0.7, 0.8])
    assert BS.point(first, MAIN4, True)["code"] == BS.BELOW
    assert BS.point(none_, MAIN4, True)["code"] == BS.ABOVE
    for rg in (first, none_):
        pt = BS.point(rg, MAIN4, False)
        assert pt["code"] == BS.NO_RULE and pt["set"] == dict(kind="none") and pt["bstar"] is None
    a, b = BS.point(inside, MAIN4, True), BS.point(inside, MAIN4, False)
    assert a["code"] == b["code"] == BS.OK and a["bstar"] == b["bstar"]


@pytest.mark.parametrize("extra,used", [(dict(state="add", batch=32768), True), (dict(state="none"), True),
                                        (dict(state="not_used"), False), (dict(state="not_decided"), False),
                                        (dict(state="consult"), False), (None, False)])
def test_the_batch_rule_was_used_only_when_a_batch_was_added_or_none_was_needed(extra, used):
    assert CHK.batch_rule_used(extra) is used


def test_the_check_reads_each_batch_s_range_from_its_fit():
    """K_max(b) for a batch above it, the smallest K of the fit for one below it, nothing for a batch whose rule has
    not ended or that has no K*."""
    pts = {65536: [(1925, "3.89895"), (2750, "3.86328")], 131072: [(1600, "3.90000"), (2750, "3.89500")],
           262144: [(400, "3.89000"), (500, "3.88000")], 524288: [(675, "3.89614"), (763, "3.88389")]}
    pts = {b: [dict(batch=b, K=k, seed=1, run_id=f"b{b}_k{k}", L=float(L), L_text=L) for k, L in ps]
           for b, ps in pts.items()}
    fit = PL.fit_of(pts[65536])
    batches = {"65536": dict(rule_state="identified", with_seed2=dict(state="identified", kstar=fit.kstar(TARGET))),
               "131072": dict(rule_state="censored_above", with_seed2=dict(state="censored_above", kstar=None)),
               "262144": dict(rule_state="censored_below", with_seed2=dict(state="censored_below", kstar=None)),
               "524288": dict(rule_state="next", with_seed2=dict(state="identified", kstar=700.0))}
    out, ranges = CHK.bstar_of("with_seed2", MAIN4, batches, pts, None, True)
    assert ranges[65536] == V(fit.kstar(TARGET)) and ranges[131072] == LOWER(T4T.C.k_max(131072))
    assert ranges[262144] == UPPER(400) and ranges[524288]["kind"] == "none"
    assert out["interval_sigma_hat"] is None and len(out["columns"]) == 8
    assert out["ranges"]["131072"] == dict(kind="lower", low=float(T4T.C.k_max(131072)), high="inf")


def test_k_star_ranges():
    assert BS.k_range("identified", 1234.5) == dict(kind="value", lo=1234.5, hi=1234.5)
    assert BS.k_range("censored_above", k_max=2750) == dict(kind="lower", lo=2750.0, hi=math.inf)
    assert BS.k_range("censored_below", k_min=400) == dict(kind="upper", lo=0.0, hi=400.0)


# ----------------------------------------------------------------------------- item 1: the interval

def test_the_columns_follow_batch_k_seed_and_run_id():
    runs = [dict(batch=b, K=k, seed=s, run_id=rid) for b, k, s, rid in [
        (524288, 763, None, "exp04-todo3-base_a1"), (524288, 763, 2, "exp04-todo4-b524288_k763_s2_a1"),
        (524288, 675, 1, "exp04-todo4-b524288_k675_s1_a1"), (65536, 2750, 2, "x2"), (65536, 2750, 1, "x1"),
        (65536, 1925, 1, "w"), (131072, 1200, 1, "a"), (65536, 2750, 1, "x0")]]
    want = ["w", "x0", "x1", "x2", "a", "exp04-todo4-b524288_k675_s1_a1", "exp04-todo3-base_a1",
            "exp04-todo4-b524288_k763_s2_a1"]
    for seed in range(5):
        shuffled = runs[:]
        random.Random(seed).shuffle(shuffled)
        assert [p["run_id"] for p in BS.columns(shuffled)] == want


def test_z_is_the_seeded_matrix_and_each_column_moves_only_its_run():
    assert np.array_equal(BS.z_matrix(7), np.random.default_rng(20261213).standard_normal((10000, 7)))
    pts = {65536: [(1925, 3.89895), (2750, 3.86328)], 131072: [(1200, 3.89895), (1375, 3.88534)]}
    runs = [dict(batch=b, K=k, seed=1, run_id=f"b{b}_k{k}", L=L) for b, ps in pts.items() for k, L in ps]
    cols = BS.columns(runs)
    fits = {b: PL.fit_of([p for p in runs if p["batch"] == b]) for b in pts}
    ranges = {b: BS.k_range("identified", fits[b].kstar(TARGET)) for b in pts}
    for j in range(4):
        z = np.zeros((2, 4))
        z[1, j] = 3.0
        lo, _ = BS.draw_ranges(cols, z, 0.0013, ranges, [65536, 131072], fits)
        moved = [b for i, b in enumerate([65536, 131072]) if not math.isclose(lo[1, i], lo[0, i], rel_tol=1e-12)]
        assert moved == [cols[j]["batch"]]
        assert lo[0, 0] == pytest.approx(ranges[65536]["lo"]) and lo[0, 1] == pytest.approx(ranges[131072]["lo"])


def test_a_draw_with_beta_at_least_0_has_no_range():
    runs = [dict(batch=65536, K=k, seed=1, run_id=f"k{k}", L=L) for k, L in ((1925, 3.894), (2750, 3.8935))]
    fits = {65536: PL.fit_of(runs)}
    ranges = {65536: BS.k_range("identified", fits[65536].kstar(TARGET))}
    cols = BS.columns(runs)
    z = BS.z_matrix(2)[:200]
    lo, hi = BS.draw_ranges(cols, z, 0.0013, ranges, [65536], fits)
    x = np.log([1925.0, 2750.0])
    y = fits[65536].alpha + fits[65536].beta * x + 0.0013 * z
    beta = (y[:, 1] - y[:, 0]) / (x[1] - x[0])
    assert (beta >= 0).any() and (beta < 0).any()
    assert np.array_equal(np.isnan(lo[:, 0]), beta >= 0)


def test_the_interval_rules():
    v = np.linspace(1, 100, 10000)
    v[:250] = np.nan
    assert BS.interval(v)["status"] == "ok"
    v[250] = np.nan
    iv = BS.interval(v)
    assert iv["status"] == "undetermined" and iv["low"] is None and iv["n_undetermined"] == 251
    finite = np.random.default_rng(1).lognormal(11, 1, 999)
    for q in (2.5, 50, 97.5):
        assert BS.quantile_ext(finite, q) == float(np.percentile(finite, q))
    assert BS.quantile_ext([1.0, 2.0, 3.0, math.inf], 97.5) == math.inf
    assert BS.quantile_ext([1.0, 2.0, 3.0, math.inf], 2.5) == pytest.approx(1.075)
    assert BS.quantile_ext([0.0, 0.0, 0.0, 10.0], 2.5) == 0.0
    assert BS.quantile_ext([0.0, 10.0], 50) == 5.0  # linear with 0 (reading 1), not stream M's decision 88
    assert BS.quantile_ext([math.inf] * 5, 2.5) == math.inf
    assert BS.quantile_ext([1.0, 2.0, math.inf], 50) == 2.0  # weight 0 on +inf: the order statistic, not nan


def points_of(res, which, b):
    f = res["batches"][str(b)][which]
    return [dict(batch=b, K=p["K"], seed=p["seed"], run_id=p["run_id"], L=float(p["L"])) for p in f["points"]]


def test_the_check_s_intervals_and_one_draw_by_hand(real):
    res = real.res
    batches = res["batches_in_knee"] and sorted(res["batches_in_knee"])
    for which, key in (("with_seed2", "main"), ("before_seed2", "before_seed2")):
        out = res["bstar"][key]
        runs = [p for b in batches for p in points_of(res, which, b)]
        cols = BS.columns(runs)
        assert out["columns"] == [p["run_id"] for p in cols]
        assert (which == "with_seed2") == any("_s2_" in c for c in out["columns"])
        z = BS.z_matrix(len(cols))
        fits = {b: PL.fit_of(points_of(res, which, b)) for b in batches}
        ranges = {b: BS.k_range("identified", res["batches"][str(b)][which]["kstar"]) for b in batches}
        for sigma, name in ((0.0013, "interval_0013"), (res["sigma_hat"], "interval_sigma_hat")):
            again = BS.bstar_interval(cols, z, sigma, ranges, batches, fits, True)
            assert again == out[name]
        # draw 0 to 2 by hand: refit on the fitted values + 0.0013 z of each run's own column
        _, values, _ = BS.bstar_draws(cols, z, 0.0013, ranges, batches, fits, True)
        for d in range(3):
            ks = {}
            for b in batches:
                pts = points_of(res, which, b)
                f = res["batches"][str(b)][which]
                y = [f["alpha"] + f["beta"] * math.log(p["K"]) + 0.0013 * z[d, out["columns"].index(p["run_id"])]
                     for p in pts]
                beta, alpha = np.polyfit(np.log([p["K"] for p in pts]), y, 1)
                ks[b] = math.exp((TARGET - alpha) / beta)
            r = [ks[2 * b] / ks[b] for b in batches[:-1]]
            i = next(j for j, x in enumerate(r) if x > 0.6)
            assert i > 0 and all(x <= 0.6 for x in r[:i])
            want = math.exp(math.log(batches[i - 1]) + (0.6 - r[i - 1]) / (r[i] - r[i - 1]) * math.log(2))
            assert values[d] == pytest.approx(want, rel=1e-9)
        assert out["seed"] == 20261213 and out["draws"] == 10000


def test_the_same_input_gives_the_same_interval_in_any_order_of_the_runs(real):
    res = real.res
    batches = sorted(res["batches_in_knee"])
    runs = [p for b in batches for p in points_of(res, "with_seed2", b)]
    fits = {b: PL.fit_of(points_of(res, "with_seed2", b)) for b in batches}
    ranges = {b: BS.k_range("identified", res["batches"][str(b)]["with_seed2"]["kstar"]) for b in batches}
    first = None
    for seed in range(3):
        shuffled = runs[:]
        random.Random(seed).shuffle(shuffled)
        cols = BS.columns(shuffled)
        iv = BS.bstar_interval(cols, BS.z_matrix(len(cols)), 0.0013, ranges, batches, fits, True)
        first = first or iv
        assert iv == first == res["bstar"]["main"]["interval_0013"]


# ----------------------------------------------------------------------------- the check: items 2, 4 to 7, 9

def test_the_window_matches_revision_2_and_the_comparison_follows(real):
    res = real.res
    wc = res["window_check"]
    assert wc["ok"] and len(wc["rows"]) == 2 + 5 + 4
    assert res["estimates"]["means"]["s1_d0"]["mean"] == pytest.approx(MEANS["s1_d0"])
    c = res["comparison"]
    assert c["x0"] == BS.x0_exact()
    for k, v in MEANS.items():
        key = {"core_up": "without_up", "muonh_up": "with_up", "core_lo": "without_lo", "muonh_lo": "with_lo",
               "s1_d0": "s1_d0"}[k]
        assert c["estimates"][key] == pytest.approx(v, rel=1e-12)
        assert c["predicted"][key] == pytest.approx(BS.x0_exact() * v, rel=1e-12)
    pt = res["bstar"]["main"]["point"]
    assert pt["code"] == BS.OK and pt["knee_pair"] == [65536, 131072] and 32768 < pt["bstar"] < 65536
    b = pt["bstar"]
    assert c["gaps"]["with_up"]["gap"]["value"] == pytest.approx(math.log2(c["predicted"]["with_up"] / b))
    assert c["gaps"]["without_lo"]["multiple"]["value"] == pytest.approx(c["predicted"]["without_lo"] / b)
    assert c["bstar_over_estimate"]["with_up"]["value"] == pytest.approx(b / MEANS["muonh_up"])
    # b* of about 47k: with correction closer at x0 4.0261 and 1, without at 0.25 (item 6's table, row 3)
    assert [c["closer"][n]["closer"] for n in BS.x0_names()] == [BS.WITH, BS.WITH, BS.WITHOUT]
    assert c["disagree"] and c["undetermined_x0"] == []
    iv = res["bstar"]["main"]["interval_0013"]
    assert iv["status"] == "ok" and set(c["closer_at_interval_ends"]) == {"low", "high"}
    assert c["gaps_at_interval_ends"]["low"]["with_up"] == pytest.approx(math.log2(c["predicted"]["with_up"]
                                                                                  / iv["low"]))
    assert res["records"]["finite_kstar"] == {"65536": "yes", "131072": "yes"}
    assert res["records"]["low_ratios"] == dict(below=[], possibly_below=[], any=False)


def test_finite_k_star_and_low_ratios():
    rg = {65536: V(2000), 131072: LOWER(2750), 262144: UPPER(400), 524288: NONE}
    assert [BS.finite_kstar(rg, b) for b in (65536, 131072, 262144, 524288, 32768)] == [
        "yes", "no (not reached up to K_max)", "yes (K* below the smallest K)", "not known", "not known"]
    # r(32,768) = 0.4; r(65,536) in [0.5, inf); r(131,072) in [0, 0.7]
    pt = BS.point({32768: V(10000), 65536: V(4000), 131072: LOWER(2000), 262144: V(1400)},
                  [32768, 65536, 131072, 262144], True)
    assert BS.low_ratios(pt) == dict(below=[32768], possibly_below=[131072], any=True)


def first_of(c):
    return CHK.first_sentence(c)


def closer_dict(a, b, c_):
    names = BS.x0_names()
    out = dict(closer={n: dict(closer=v) for n, v in zip(names, (a, b, c_))})
    decided = {v for v in (a, b, c_) if v != BS.UNDECIDED}
    out.update(disagree=len(decided) > 1, undetermined_x0=[n for n, v in zip(names, (a, b, c_))
                                                            if v == BS.UNDECIDED])
    return out


def test_the_first_sentence():
    s = first_of(closer_dict(BS.WITH, BS.WITH, BS.WITHOUT))
    assert s.startswith("どちらが近いかは、推定値を予測されるCBSに直す係数x0の仮定によって変わった")
    s = first_of(closer_dict(BS.WITH, BS.UNDECIDED, BS.WITHOUT))
    assert s.startswith("どちらが近いかは、推定値を予測されるCBSに直す係数x0の仮定によって変わった") and \
        "x0＝1では判定が決まらなかった" in s
    s = first_of(closer_dict(BS.WITHOUT, BS.WITHOUT, BS.WITHOUT))
    assert s.startswith("どちらが近いかは、3つのx0で同じく「補正なしが近い」だった")
    s = first_of(closer_dict(BS.UNDECIDED, BS.WITHOUT, BS.WITHOUT))
    assert s.startswith("x0＝4.0261では判定が決まらなかった。") and "「補正なしが近い」でそろった" in s
    assert first_of(closer_dict(*[BS.UNDECIDED] * 3)).startswith("どちらが近いかは、3つのx0のどれでも決まらなかった")


def test_the_check_writes_the_report_first_the_figure_and_never_replaces_them(real, monkeypatch, capsys):
    monkeypatch.setenv("EXP04_TEST", "1")
    out = real.tmp / "check_out"
    monkeypatch.setattr(CHK2, "stamp", lambda: "20261213T130000Z")
    args = ["--drive", str(real.drive), "--todo3-drive", str(real.todo3), "--out", str(out)]
    assert CHK.main(args) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == [f"todo4_sweep_20261213T130000Z{x}" for x in (".json", ".md", ".png")]
    res = json.loads((out / names[0]).read_text())
    assert res["figure"]["file"] == names[2] and res["figure"]["problems"] == []
    md = (out / names[1]).read_text().splitlines()
    assert md[2] == "## 報告の材料（todo4.mdの改定2の9）"
    assert md[4].startswith("1. どちらが近いかは、推定値を予測されるCBSに直す係数x0の仮定によって変わった")
    text = "\n".join(md)
    for words in ("引き金に使った折れ目の区間[b, 2b]（点推定、seed 2を含む）：[65,536, 131,072]",
                  "x0によらずに言える結論は「補正なしが近い」側にしか出ない", "メンターに未確認【未確認】",
                  "有限のK*：batch 65,536で出た、batch 131,072で出た",
                  "| 4.0261 | 42,040 | 1,382,032 | 241,041 | 202,691-286,648 | with |",
                  "| 1 | 10,442 | 343,264 | 59,869 | 50,344-71,197 | with |",
                  "| 0.25 | 2,610 | 85,816 | 14,967 | 12,586-17,799 | without |",
                  "revision 2 item 2 (rounded, within 1): **all match**", "no text over text or lines"):
        assert words in text, words
    assert text.index("## 報告の材料") < text.index("- commit") < text.index("## b* (revision 2 item 1")
    assert (out / names[2]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    assert CHK.main(args) == 1
    assert "not replaced" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


@pytest.mark.parametrize("change,ok", [({381: 6.0}, True), ({381: 14.0}, False), ({381: -14.0}, False)])
def test_a_window_mean_more_than_1_off_stops_and_asks(tmp_path, monkeypatch, capsys, change, ok):
    """Revision 2 item 2 and the user's answer (a): a mean off by more than 1 (rounded) stops: the outputs carry
    K*, b*, the means and the values that differ with revision 2's, and "stop and ask"; no comparison, no figure."""
    monkeypatch.setenv("EXP04_TEST", "1")
    r = make_real(tmp_path, rows=real_rows(change))
    monkeypatch.setattr(CHK2, "stamp", lambda: "20261213T140000Z")
    out = tmp_path / "out"
    assert CHK.main(["--drive", str(r.drive), "--todo3-drive", str(r.todo3), "--out", str(out)]) == 0
    names = sorted(p.name for p in out.iterdir())
    res = json.loads((out / names[0]).read_text())
    md = (out / names[1]).read_text()
    assert res["window_check"]["ok"] is ok
    if ok:
        assert len(names) == 3 and res["comparison"] is not None
        return
    assert [Path(n).suffix for n in names] == [".json", ".md"] and res["comparison"] is None and res["figure"] is None
    bad = [x for x in res["window_check"]["rows"] if not x["ok"]]
    assert [x["name"] for x in bad] == ["mean core_up"] and bad[0]["want"] == 343264
    assert "**止めて相談**：基準runの区間の値が、todo4.mdの改定2の2に書いた値と一致しない" in md
    assert f"| mean core_up | {bad[0]['got']} | 343264 |" in md
    assert res["bstar"]["main"]["point"]["code"] == BS.OK and res["batches"]["65536"]["with_seed2"]["kstar"]
    assert "## predicted critical batch sizes" not in md and "x0によらず" not in md


def test_s_hit_other_than_750_stops_and_asks(tmp_path, monkeypatch):
    monkeypatch.setenv("EXP04_TEST", "1")
    r = make_real(tmp_path, vals={**T4T.TODO3_BASE_VALS, 625: "3.89300"})
    res = CHK.check(r.drive, r.todo3)
    bad = [x["name"] for x in res["window_check"]["rows"] if not x["ok"]]
    assert bad[:2] == ["s_hit", "points used"] and res["comparison"] is None


def test_the_check_of_the_finished_sweep_from_the_synthetic_rows_stops_and_asks(tmp_path, monkeypatch):
    """test_exp04_todo4's base rows (B_core = (100 + step) x 1024) do not match revision 2's window."""
    monkeypatch.setenv("EXP04_TEST", "1")
    r = make_real(tmp_path, rows=[T3T.cbs_row(s) for s in T3T.POINTS], vals=T4T.BASE_VALS)
    res = CHK.check(r.drive, r.todo3)
    assert res["window_check"]["ok"] is False and res["comparison"] is None
    assert [x["name"] for x in res["window_check"]["rows"] if x["ok"]] == ["s_hit", "points used"]


# ----------------------------------------------------------------------------- item 8: the figure

BANNED = [r"\bval\b", r"\bvs\b", r"\bCBS\b", r"\bLR\b", r"\be\.g\.", r"\bi\.e\.", r"\bapprox", r"\bcorr\b",
          r"\best\b", r"\bw/", r"\bFig\b", r"\bdummy\b", r"MOCK-UP", r"\bref\b", r"\bmin\b", r"\bmax\b"]


def variant(res, s, status, interval):
    """The check's result with b* replaced (and the comparison computed again for it)."""
    out = copy.deepcopy(res)
    pt = out["bstar"]["main"]["point"]
    pt.update(set=s, code=status, bstar=s.get("value") if s["kind"] == "value" else None)
    out["bstar"]["main"]["interval_0013"] = interval
    out["comparison"] = BS.comparison(MEANS, WITHIN, BS.x0_exact(), pt, out["bstar"]["before_seed2"]["point"],
                                      interval)
    return out


UNDET_IV = dict(status="undetermined", low=None, high=None)
CASES = {
    "value": None,
    "between": (dict(kind="between", low=65536.0, high=131072.0), BS.BETWEEN, UNDET_IV,
                "Measured critical batch size b* between 65.5k and 131k"),
    "upper": (dict(kind="upper", value=32768.0), BS.BELOW, dict(status="ok", low=0.0, high=0.0),
              "Measured critical batch size b* < 32.8k"),
    "lower": (dict(kind="lower", value=524288.0), BS.ABOVE, dict(status="ok", low="inf", high="inf"),
              "Measured critical batch size b* > 524k"),
    "none": (dict(kind="none"), BS.UNDET, UNDET_IV, "Measured critical batch size: not determined"),
    "wide": (dict(kind="value", value=215844.0), BS.OK, dict(status="ok", low=191424.0, high="inf"),
             "Measured critical batch size b* ≈ 216k"),
}


# revision 3: the lines of each text of the predictions in the legend (three when two lines do not fit the figure)
LEGEND_LINES = {"value": 2, "between": 3, "upper": 2, "lower": 3, "none": 1, "wide": 2}


def drawn(res, out):
    """The figure draw() kept, drawn again: its size, the axes, the axes' texts, and each legend's texts with their
    colours and boxes in pixels."""
    import matplotlib.pyplot as plt
    fig, rec = FIG.attempt(res, 100, out["data_top"])
    assert rec["texts"] == out["texts"]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    got = SimpleNamespace(size=tuple(fig.get_size_inches()), position=tuple(ax.get_position().bounds),
                          axes_box=ax.get_window_extent(r), figure_box=fig.bbox,
                          axes_texts=[t.get_text() for t in ax.texts],
                          legends=[[(t.get_text(), t.get_color(), t.get_window_extent(r)) for t in leg.get_texts()]
                                   for leg in fig.legends])
    plt.close(fig)
    return got


@pytest.mark.parametrize("case", list(CASES))
def test_the_figure_has_no_text_over_text_or_lines_and_no_abbreviation(real, tmp_path, case):
    """Item 8 with revision 3: the texts of the predictions are the first row of the legend below the axes, not in
    the axes; only b*'s label is placed in the axes; no text over another or over a line, none outside the figure."""
    res = real.res if CASES[case] is None else variant(real.res, *CASES[case][:3])
    out = FIG.draw(res, tmp_path / "f.png", dpi=100)
    assert out["problems"] == [], out["problems"]
    assert list(out["placements"]) == ["bstar"]
    g = drawn(res, out)
    assert g.size == (9.2, 7.0) and g.position == pytest.approx((0.11, 0.40, 0.80, 0.545))
    assert not [t for t in g.axes_texts if "momentum correction" in t]
    assert len(g.legends) == 2
    first, second = g.legends
    assert [t.split("\n")[0] for t, _, _ in first] == ["With momentum correction: predicted 42k",
                                                       "Without momentum correction: predicted 1.38M"]
    assert [c for _, c, _ in first] == [FIG.BLUE, FIG.ORANGE_TEXT]
    assert [t.count("\n") + 1 for t, _, _ in first] == [LEGEND_LINES[case]] * 2
    if LEGEND_LINES[case] == 3:
        assert all(t.split("\n")[2].startswith("(") and t.endswith(")") for t, _, _ in first)
    assert [t for t, _, _ in second][:2] == ["Steps to target, 95% interval", "Without the seed-2 runs (reference)"]
    fb = g.figure_box
    for _, _, bb in first + second:
        assert bb.y1 < g.axes_box.y0 and fb.x0 <= bb.x0 and bb.x1 <= fb.x1  # below the axes, inside the figure
    assert min(bb.y0 for _, _, bb in first) > max(bb.y1 for _, _, bb in second)  # the predictions' row on top
    texts = out["texts"]
    joined = "\n".join(t.replace("\n", " ") for t in texts)
    want = CASES[case][3] if CASES[case] else "Measured critical batch size b* ≈ 47.2k"
    assert want in joined
    for words in ("With momentum correction: predicted 42k", "Without momentum correction: predicted 1.38M",
                  FIG.NOTE_PREDICTED, FIG.NOTE_COORDINATE, "Steps to the target validation loss",
                  "Batch size (tokens per step)", "Without the seed-2 runs (reference)",
                  "Perfect scaling (same tokens)", "Estimate itself (before ×4.03)", "95% interval of b*"):
        assert words in joined, words
    for pat in BANNED:
        assert not re.search(pat, joined), pat
    assert FIG.NOTE_PREDICTED == ("Predicted critical batch size = 4.03 × estimate, assuming per-step progress ∝ "
                                  "(1 − √(estimate / batch))²")
    d = FIG.figure_data(res)
    xs = d["batches"] + [d["estimates"]["with_up"], d["estimates"]["without_up"], d["predicted"]["with_up"],
                         d["predicted"]["without_up"]] + d["within"]["with_up"] + d["within"]["without_up"]
    assert out["xlim"][0] < min(xs) and out["xlim"][1] > max(xs)


def test_the_figure_draws_censored_batches_as_arrows_without_overlaps(real, tmp_path):
    """Item 8: a batch that did not reach the target by K_max is a point with an arrow up, one that reached it
    before its smallest K a point with an arrow down."""
    res = copy.deepcopy(real.res)
    res["batches"]["32768"]["with_seed2"].update(state="censored_above", kstar=None, interval_0013=None)
    res["batches"]["524288"]["with_seed2"].update(state="censored_below", kstar=None, interval_0013=None)
    d = FIG.figure_data(res)
    assert sorted(d["bounds"]) == [(32768, res["batches"]["32768"]["kmax"], "up"), (524288, 675, "down")]
    assert [p[0] for p in d["points"]] == [65536, 131072, 262144]
    out = FIG.draw(res, tmp_path / "f.png", dpi=100)
    assert out["problems"] == [] and "Steps to target is a bound" in out["texts"]
    assert out["scaling_from"] == [65536, res["batches"]["65536"]["with_seed2"]["kstar"]]  # reading 8


def test_the_figure_texts_of_the_main_case(real, tmp_path):
    out = FIG.draw(real.res, tmp_path / "f.png", dpi=100)
    joined = "\n".join(out["texts"])
    c = real.res["comparison"]
    m = c["gaps"]["with_up"]["multiple"]["value"]
    g = c["gaps"]["with_up"]["gap"]["value"]
    assert f"= {m:.2g}× measured ({abs(g):.1f} doublings below)" in joined
    m = c["gaps"]["without_up"]["multiple"]["value"]
    g = c["gaps"]["without_up"]["gap"]["value"]
    assert f"= {m:.3g}× measured ({g:.1f} doublings above)" in joined
    assert joined.count("×4.03") == 3  # the two arrows and the legend
    # open points only where seed 2 runs were added; perfect scaling from the smallest batch with a K*
    assert [b for b, _ in FIG.figure_data(real.res)["open"]] == [65536, 131072, 524288]
    assert out["scaling_from"] == [32768, real.res["batches"]["32768"]["with_seed2"]["kstar"]]
    assert "MuonH (momentum 0.95): measured and predicted critical batch size" in joined
    # revision 3: the data reach the axes fraction 0.9, and only b*'s label is placed (the rows of the legend fit)
    assert out["data_top"] == FIG.DATA_TOPS[0] == 0.9 and FIG.BSTAR_TOP == 1.0
    assert list(out["placements"]) == ["bstar"]
    assert FIG.three_lines("A: b\n= c (d)") == "A: b\n= c\n(d)" and FIG.three_lines("A: b") == "A: b"


def test_the_overlap_check_finds_planted_overlaps(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(6, 4), dpi=100)
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    ax.set_xlim(1, 10)
    ax.set_ylim(1, 10)
    ax.plot([5, 5], [1, 10])
    r = fig.canvas.get_renderer()
    clear = ax.text(1.5, 8, "clear")
    assert FIG.problems_of(fig, ax, r, [clear], [([5] * 10, list(range(1, 11)))]) == []
    over_line = ax.text(4.8, 5, "over the line")
    over_text = ax.text(1.6, 8, "clear too")
    outside = ax.text(9.5, 5, "far outside the axes")
    p = FIG.problems_of(fig, ax, r, [clear, over_line, over_text, outside], [([5] * 10, list(range(1, 11)))])
    assert "text over a line or marker: 'over the line'" in p
    assert "text over text: 'clear' and 'clear too'" in p
    assert "outside the axes: 'far outside the axes'" in p
    fig.text(0.98, 0.5, "beyond the figure's edge")
    assert "outside the figure: \"beyond the figure's edge\"" in FIG.problems_of(fig, ax, r, [], [], everything=True)
    plt.close(fig)


# ----------------------------------------------------------------------------- files

def test_the_notebook_says_revision_2():
    nb = json.loads((EXP / "notebooks" / "todo4_colab.ipynb").read_text())
    intro, sec9 = "".join(nb["cells"][0]["source"]), "".join(nb["cells"][22]["source"])
    assert "todo4.md`（改定2まで）" in intro
    assert sec9.startswith("## 9. 結果の計算（K*、実測のCBS b*、推定値との比べ方、図）")
    for words in (".png", "止めて相談", "改定2の2", "報告の材料", "正常なら", "WARNING: the figure"):
        assert words in sec9
    assert "改定2の承認後に実装する" not in sec9
    assert "exp04_todo4_check.py" in "".join(nb["cells"][23]["source"])


def test_production_s_pair_rule_is_unchanged_and_no_new_text_holds_an_em_dash_or_a_secret():
    assert hashlib.sha256((REPO / "scripts" / "track3_muonh_s2_plan.py").read_bytes()).hexdigest() == \
        "03143a66e832422ab264d6e8af278177aa0f0d568d6af84a9d01e63bc6b05f75"
    for path in (EXP / "todo4_bstar.py", EXP / "todo4_figure.py", Path(__file__)):
        text = path.read_text()
        assert chr(0x2014) not in text and T4T.no_secret_values(text)


def test_the_outputs_hold_no_secret(real, tmp_path, monkeypatch):
    monkeypatch.setenv("EXP04_TEST", "1")
    for k, v in T4T.T1.SECRETS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(CHK2, "stamp", lambda: "20261213T150000Z")
    assert CHK.main(["--drive", str(real.drive), "--todo3-drive", str(real.todo3), "--out", str(tmp_path)]) == 0
    for p in tmp_path.iterdir():
        if p.suffix in (".json", ".md"):
            text = p.read_text()
            assert not any(v in text for v in T4T.T1.SECRETS.values()) and chr(0x2014) not in text
