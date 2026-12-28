"""exp07 part 18 (the request of 2026-12-27, sec. 5.1 items 3 to 9): todo6_rules' branch table, scales, LR fit,
decision functions, dry run, model of McCandlish et al., lower convex hull and interval gate. Made-up values only;
the regression of item 7 compares with the design excerpt's tables (v3.1 sec. 2.6.3 and 5.1), which hold model
values, not run values. The world builder is part 18's own (test_exp07_part18_world.py).
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part18_world as W  # noqa: E402

T, FA, FB, IN, RU, I5 = W.T, W.FA, W.FB, W.IN, W.RU, W.I5
INF, NAN = math.inf, math.nan


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    w = W.world(tmp_path_factory.mktemp("p18rules"))
    return IN.read_inputs(w.root)


def fresh(base):
    return copy.deepcopy(base)


# ----------------------------------------------------------------------------- item 3: the branch table

def test_03_a_rows_of_the_table(base):
    inp = fresh(base)
    b = RU.branch(inp)
    assert (b["row"], b["outcome"]) == (6, "run") and b["excluded_share"]["share"] == 0.0
    cases = [(None, False, None, 1), ({"kind": "undetermined"}, False, None, 1), ({"kind": "at_most"}, False, None, 2),
             ({"kind": "at_least"}, True, None, 3), ({"kind": "interval"}, True, None, 4),
             ({"kind": "interval"}, False, FA.HOW[1], 5), ({"kind": "interval"}, False, FA.HOW[2], 5),
             ({"kind": "interval"}, False, FA.HOW[0], 6)]
    for st, mismatch, how, row in cases:
        inp = fresh(base)
        inp["fit"]["statement"] = st
        inp["fit"]["marks"] = {"hyperbola_mismatch": True} if mismatch else {}
        if how is not None:
            inp["refit"]["solved_by"] = how
        b = RU.branch(inp)
        assert b["row"] == row and b["name"] == RU.ROW_NAMES[row]
        assert b["outcome"] == ("d" if row == 1 else "run")
    inp = fresh(base)
    inp["refit"]["E_min_2"] = 0.0
    assert RU.branch(inp)["row"] == 5
    inp["fit"]["statement"] = {"kind": "something"}
    with pytest.raises(IN.StopAndAsk, match="kind"):
        RU.branch(inp)


def test_03_b_the_262144_S2_and_the_window(base):
    inp = fresh(base)
    next(g for g in inp["groups"] if g["batch"] == 262144)["S2"] = INF
    b = RU.branch(inp)
    assert b["outcome"] == "d" and b["row"] is None and "262,144" in b["reasons"][0]
    for where in ("status", "main_A_U"):
        inp = fresh(base)
        if where == "status":
            inp["window"]["status"] = "undetermined"
        else:
            inp["window"]["main_A_U"]["status"] = "undetermined"
        assert RU.branch(inp)["outcome"] == "d"


def test_03_c_the_twenty_percent_rule(base):
    inp = fresh(base)
    inp["window"]["main_A_U"].update(n_used=8, n_excluded_nonfinite=2)  # exactly 0.2: (d)
    b = RU.branch(inp)
    assert b["excluded_share"]["share"] == 0.2 and b["outcome"] == "d" and "2割" in b["reasons"][0]
    inp["window"]["main_A_U"].update(n_used=9, n_excluded_nonfinite=2)  # a little below: goes on
    assert RU.branch(inp)["outcome"] == "run"
    inp["window"]["main_A_U"].update(n_used=0, n_excluded_nonfinite=0)
    with pytest.raises(IN.StopAndAsk):
        RU.branch(inp)


def test_03_d_the_65536_S2_missing(base):
    inp = fresh(base)
    g = next(g for g in inp["groups"] if g["batch"] == 65536)
    g["S2"], g["E2"] = INF, None
    end = RU.dry_end(inp["groups"])
    assert end == dict(token=g["E1"], source="E1", s2_missing=True, marks=[RU.MARK_E1_END])
    rec = RU.stage_common(inp)
    assert rec["s2_missing"]["small_S2_missing"] is True and rec["s2_missing"]["missing_batches"] == [65536]
    assert rec["range"]["batch_lo"] == 131072  # the range starts at the smallest batch with a finite S_2
    g["E1"] = None
    rec = RU.stage_common(inp)
    assert rec["stopped_at"] == "s2_missing" and rec["range"] is None


def test_03_e_the_range_does_not_use_a_group_below_B0(base):
    inp = fresh(base)
    small = dict(copy.deepcopy(inp["groups"][0]), batch=32768, S2=3500.0, E2=3500.0 * 32768, lr_ref=0.01)
    inp["groups"].insert(0, small)
    rng = RU.measured_range(inp["groups"], inp["B_cap"])
    assert (rng["batch_lo"], rng["batch_hi"]) == (65536, max(W.BATCHES))
    assert rng["lo"] == inp["groups"][1]["E2"] and rng["hi"] == inp["groups"][-1]["E2"]
    assert RU.in_range(rng["lo"], rng) and RU.in_range(rng["hi"], rng) and not RU.in_range(rng["lo"] * 0.999, rng)
    for g in inp["groups"][2:]:
        g["S2"] = INF
    assert RU.measured_range(inp["groups"], inp["B_cap"])["status"] == "undetermined"


def test_03_f_fewer_than_two_lr_points(base):
    inp = fresh(base)
    for g in inp["groups"][1:]:
        g["lr_ref"] = None
    rec = RU.stage_common(inp)
    assert rec["stopped_at"] == "lr_fit" and rec["lr_fit"] is None
    comp = RU.compute_gate(inp, n_sim=4, n_front=40, n_boot=5, rank_hi=39)
    assert comp["action"] == "do_not_run" and comp["n"] is None


def test_03_g_the_lr_fit(base):
    fit = RU.lr_fit(base["groups"])
    assert abs(fit["gamma"] - W.LR_POW) < 1e-12 and abs(math.exp(fit["alpha"]) * 262144 ** W.LR_POW - W.LR0) < 1e-12
    assert max(abs(r) for r in fit["residuals"]) < 1e-12
    B = 393216
    assert RU.matrix_lr(B, fit) == RU.lr_ref_of(B, fit) * math.sqrt(B / 524288)


def test_03_h_the_matrix_lr_is_train_exp07s(base):
    # part 18's check S2: the decision rules' matrix LR is train_exp07.batch_hparams' muon_lr, bit for bit, at every
    # multiple of 65,536 from 65,536 to 1,048,576 (the world's fit and a made-up one with gamma < -1/2)
    for fit in (RU.lr_fit(base["groups"]), dict(alpha=-3.1, gamma=-0.62)):
        for B in range(65536, 1048576 + 1, 65536):
            assert RU.matrix_lr(B, fit) == T.batch_hparams(B, RU.lr_ref_of(B, fit), 1.0)["muon_lr"]


# ----------------------------------------------------------------------------- item 4: scales

def test_04_scales(base):
    cap = base["B_cap"]
    assert RU.clip_bcrit(0.0, cap) == 65536 and RU.clip_bcrit(INF, cap) == cap and RU.clip_bcrit(250000.0, cap) == 250000
    assert RU.clip_bcrit(None, cap) is None
    inp = fresh(base)
    inp["window"]["main_A_U"]["marks"] = [RU.MARK_WINDOW_START, "窓を早く終えた"]
    inp["window"]["main_A_U"]["T_start"] = W.T_A + 1000
    sc = RU.scales(inp, 250000.0)
    w = inp["window"]
    assert sc["c3"] == 250000.0 / W.BBAR3 and sc["c3_inv_sqrt"] == sc["c3"] ** -0.5
    assert sc["c_r"] == 250000.0 / ((W.T_A + w["main_A_U"]["T_end"]) / 2)
    assert sc["theta_S1_eff"] == (W.BBAR3 * 0.8 / 250000.0) ** 0.5 and sc["Bbar3_S1"] == W.BBAR3 * 0.8
    assert sc["window_marks"]["main_A_U"] == [RU.MARK_WINDOW_START, "窓を早く終えた"]
    assert sc["window_start_shift"] == {"main_A_U": dict(T_start=W.T_A + 1000, T_a=W.T_A)}
    inp["window"]["naganuma_U"]["status"] = "undetermined"
    assert RU.scales(inp, 250000.0)["theta_S1_eff"] is None
    inp = fresh(base)
    inp["fit"]["B_crit"] = None
    assert RU.stage_common(inp)["stopped_at"] == "scales"


# ----------------------------------------------------------------------------- item 5: decision functions

def test_05_a_the_adaptive_rule():
    c3, cap = 1.0, 524288
    assert RU.next_batch_adaptive(65536, 65536 * 1.2, c3, cap)["batch"] == 131072  # ceil
    assert RU.next_batch_adaptive(65536, 65536 * 2.0, c3, cap)["batch"] == 131072  # exactly 2: 2
    assert RU.next_batch_adaptive(65536, 65536 * 20, c3, cap)["batch"] == cap  # the cap
    assert RU.next_batch_adaptive(262144, 65536 * 1.5, c3, cap)["batch"] == 262144  # only up
    for bad in (None, 0.0, -5.0, NAN, INF):
        d = RU.next_batch_adaptive(131072, bad, c3, cap)
        assert d["batch"] == 131072 and d["kept_nonfinite"] and d["marks"] == [RU.MARK_KEPT] and d["x"] is None
    # the border: m = 3, x the largest float with |x - m| <= 1e-3 m (exactly at the border) marks, the next float
    # above does not; m = 0 never (x * 65,536 / 65,536 is exact, so x reaches the rule unchanged)
    bound = RU.BORDER_REL * 3
    x = 3.0 + bound
    while x - 3.0 > bound:
        x = math.nextafter(x, -INF)
    while math.nextafter(x, INF) - 3.0 <= bound:
        x = math.nextafter(x, INF)
    d = RU.next_batch_adaptive(65536, x * 65536, c3, cap)
    assert d["x"] == x and d["m"] == 3 and d["near_border"]
    assert d["marks"] == [RU.MARK_BORDER] and d["batch"] == 4 * 65536
    assert not RU.next_batch_adaptive(65536, math.nextafter(x, INF) * 65536, c3, cap)["near_border"]
    y = 3.0 - bound
    while 3.0 - y > bound:
        y = math.nextafter(y, INF)
    assert RU.next_batch_adaptive(65536, y * 65536, c3, cap)["near_border"]
    assert not RU.next_batch_adaptive(65536, math.nextafter(y, -INF) * 65536, c3, cap)["near_border"]
    d = RU.next_batch_adaptive(65536, (3.0 - 0.0031) * 65536, c3, cap)
    assert not d["near_border"] and d["marks"] == []
    d = RU.next_batch_adaptive(65536, 0.0004 * 65536, c3, cap)
    assert d["m"] == 0 and not d["near_border"] and d["batch"] == 65536


def test_05_b_the_ramp_follows_its_formula():
    """design v3.1 sec. 5.3's t5: B_{k+1} = max{B_k, min{B_cap, 65,536 ceil(c_r T_k / 65,536)}} over a run."""
    c_r, cap = 0.0021, 524288
    B, tok, seq = 65536, 0, []
    for j in range(1, 15):
        Tj = T.grid_tokens(4 * j)
        tok += -(-(Tj - tok) // B) * B
        nb = RU.next_batch_ramp(B, tok, c_r, cap)["batch"]
        assert nb == max(B, min(cap, 65536 * math.ceil(c_r * tok / 65536)))
        seq.append(nb)
        B = nb
    assert seq == sorted(seq) and seq[0] == 65536 and seq[-1] == cap and len(set(seq)) >= 4


def test_05_c_decision_crossed():
    T4, T8 = T.grid_tokens(4), T.grid_tokens(8)
    assert RU.decision_crossed(T4 - 1, T4) == 1 and RU.decision_crossed(T4, T4 + 10) is None
    assert RU.decision_crossed(T4 - 10, T4 - 1) is None and RU.decision_crossed(T8 - 5, T8) == 2
    with pytest.raises(ValueError):
        RU.decision_crossed(T4 - 1, T8)


def test_05_d_diagnostics():
    v = {"main_A_U": {"token": 6.0}, "ceiling": {"token": 10.0}, "main_A_L": {"token": 3.0}, "B_U": {"token": INF}}
    d = RU.decision_diagnostics(v)
    assert d == dict(ceiling_ratio=0.6, U_over_L=2.0, U_over_B=None, ceiling_mark=True)
    v["ceiling"]["token"] = 12.0
    assert RU.decision_diagnostics(v)["ceiling_mark"] is False  # exactly 0.5: no mark
    assert RU.decision_diagnostics(None)["ceiling_ratio"] is None


# ----------------------------------------------------------------------------- item 6: the dry run

def pts(values, B=65536, status=None):
    out = []
    for j, v in enumerate(values, start=1):
        step = -(-T.grid_tokens(4 * j) // B)
        st = (status or {}).get(j, "estimated")
        vals = None if st != "estimated" else {k: {"token": (v if v is not None else INF) * f}
                                               for k, f in (("main_A_U", 1.0), ("ceiling", 3.0), ("main_A_L", 0.7),
                                                            ("B_U", 1.2), ("naganuma_U", 0.9))}
        out.append(dict(step=step, tokens=step * B, kinds=["grid4"], status=st, values=vals,
                        value=v if st == "estimated" else None))
    return out


def test_06_a_never_changes_first_at_cap_few_points():
    end = T.grid_tokens(4 * 10)
    dr = RU.dry_run(pts([1000.0] * 9), [], end, 1.0, 524288)
    assert dr["batches_after"] == [65536] * 9 and dr["d_reasons"][0] == "乾いた試行で一度もB0から変わらない"
    dr = RU.dry_run(pts([1e7] * 9), [], end, 1.0, 524288)
    assert dr["batches_after"][0] == 524288 and dr["d_reasons"] == ["乾いた試行で最初の点でB_capになる"]
    dr = RU.dry_run(pts([7e4, None, None, None, None, None, 9e4, 1e5, None]), [], end, 1.0, 524288)
    assert dr["n_nonfinite"] == 6 and dr["g_hat"]["status"] == "undetermined"
    assert "乾いた試行の有限の点が4点未満（ĝが決まらない）" in dr["d_reasons"]


def test_06_b_g_hat_clip_kept_points_and_pairs():
    vals = [7e4, 8e4, None, 9e4, 1e5, 1.2e5, 1.5e5, 2e5]
    end = pts(vals)[-1]["tokens"] + 1  # points j = 1..8
    dr = RU.dry_run(pts(vals), pts([5e4] * 3, B=262144), end, 1.0, 524288)
    assert dr["n_points"] == 8 and dr["n_nonfinite"] == 1
    fin = [v for v in vals if v is not None]
    assert dr["g_hat"]["raw"] == math.sqrt(fin[-2] * fin[-1]) / math.sqrt(fin[0] * fin[1])
    row = dr["points"][2]
    assert row["marks"] == [RU.MARK_KEPT] and row["batch_after"] == row["batch_before"]
    assert dr["batches_after"] == sorted(dr["batches_after"])
    # the 65,536 / 262,144 pairs at the same j: j = 1..3 have a 262,144 point
    assert [p["j"] for p in dr["ratio_small_main"]] == [1, 2, 3]
    for p in dr["ratio_small_main"]:  # j = 3's small point is estimated but non-finite: its ratio is null
        assert p["step_main"] == -(-T.grid_tokens(4 * p["j"]) // 262144)
        assert p["ratio"] == (None if p["value_small"] is None else p["value_small"] / 5e4)
    assert dr["ratio_small_main"][2]["ratio"] is None
    # the clip of g-hat to [1, 30]
    down = RU.dry_run(pts([2e5, 1.8e5, 1.5e5, 1.2e5, 1e5, 9e4, 8e4, 7e5]), [], end, 1.0, 1048576)
    assert down["g_hat"]["value"] == max(down["g_hat"]["raw"], 1.0)
    up = RU.dry_run(pts([7e4, 7e4, 8e4, 9e4, 1e5, 1e5, 4e6, 4e6]), [], end, 1.0, 1048576 * 64)
    assert up["g_hat"]["raw"] > 30 and up["g_hat"]["value"] == 30.0
    low = RU.dry_run(pts([7e4, 8e4, 8e4, 8e4, 8e4, 8e4, 2e4, 2e4]), [], end, 1.0, 1048576)
    assert low["g_hat"]["raw"] < 1 and low["g_hat"]["value"] == 1.0


def test_06_c_a_status_other_than_estimated_and_the_end():
    end = T.grid_tokens(4 * 5)  # the point at T_20 is not taken (tokens < end): j = 1..4 only
    p = pts([7e4, 8e4, 9e4, 1e5, 2e5], status={2: "nonfinite_weights"})
    dr = RU.dry_run(p, [], end, 1.0, 524288)
    assert dr["n_points"] == 4 and dr["points"][1]["value"] is None and dr["points"][1]["status"] == "nonfinite_weights"


# ----------------------------------------------------------------------------- item 7: the model

def test_07_a_constant_batch_and_b0():
    m = RU.NoiseModel(445.0, 445.0 * 262144, 3.0)
    for B in (65536, 262144, 1048576):
        res = RU.model_run(m, lambda j, s, tok, Bk: Bk, B_start=B)
        S_exp, E_exp = m.S * (1 + m.B / B), B * m.S + m.E
        assert abs(res["S"] / S_exp - 1) < 1e-9 and abs(res["E"] / E_exp - 1) < 1e-9 and res["Bx"] == B
    m1 = RU.NoiseModel(445.0, 445.0 * 262144, 1.0)
    assert m1.b0 == m1.B == 262144.0 and m1.noise(100.0) == m1.b0
    assert abs(m.b0 - m.B * math.log(3.0) / 2.0) < 1e-6
    # the mean of B_noise over [0, S] is B
    assert abs(m.integral(0.0, m.S) / m.S / m.B - 1) < 1e-12


def test_07_b_the_integral_and_the_step_solution():
    m = RU.NoiseModel(500.0, 500.0 * 200000, 10.0)
    a, b = 37.0, 412.5
    n = 20000
    xs = np.linspace(a, b, n + 1)
    ys = np.array([m.noise(x) for x in xs])
    num = float(np.sum((ys[1:] + ys[:-1]) / 2 * np.diff(xs)))
    assert abs(m.integral(a, b) / num - 1) < 1e-7
    s, B = 12.0, 131072
    once = m.advance(s, B, 50)
    step = s
    for _ in range(50):
        step = m.advance(step, B, 1)
    assert abs(once / step - 1) < 1e-9
    assert abs(B * (once - s) + m.integral(s, once) - 50 * B) / (50 * B) < 1e-9


def test_07_c_the_model_window_is_todo5s():
    m = RU.NoiseModel(445.0, 445.0 * 262144, 3.0)
    sc = RU.model_scale(m, 262144.0)
    E_t = 262144 * m.S + m.E
    # the same window from points built here (s by a fine bisection of B (y - 0) + I(0, y) = step B)
    points, j = [], 0
    while True:
        step = -(-T.grid_tokens(4 * j) // 262144)
        lo, hi = 0.0, float(step)
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if 262144 * mid + m.integral(0.0, mid) < step * 262144 else (lo, mid)
        points.append(dict(step=step, tokens=step * 262144, kinds=["grid4"], status="estimated",
                           values={"main_A_U": {"token": m.noise((lo + hi) / 2)}}))
        if step * 262144 > E_t and step >= I5.STEP_MIN_DRAW:
            break
        j += 1
    run = dict(points=points)
    T_a = FB.first_drawn_tokens(run)
    w = FB.window(run, E_t, "main_A_U", None, T_a)
    assert sc["status"] == "computed" and sc["T_a"] == T_a and abs(sc["mean"] / w["mean"] - 1) < 1e-9
    assert sc["c3"] == 262144.0 / sc["mean"] and sc["c_r"] == 262144.0 / ((T_a + E_t) / 2)


def test_07_d_target_at_a_decision_step_end_and_unreached():
    # g = 1, B-hat = 65,536 and S-hat = 54 (all exact in binary): at batch 65,536 the target needs 108 steps, the
    # last of them T_4's decision step (ceil(T_4 / 65,536) = 108), so the run ends there without deciding
    B = 65536
    end = -(-T.grid_tokens(4) // B) * B
    mm = RU.NoiseModel(54.0, 54.0 * 65536, 1.0)
    calls = []
    res = RU.model_run(mm, lambda j, s, tok, Bk: calls.append(j) or Bk)
    assert end == 108 * B and res["status"] == "reached" and res["E"] == end and res["S"] == 108.0
    assert calls == []
    mm = RU.NoiseModel(54.0 + 1e-9, (54.0 + 1e-9) * 65536, 1.0)  # a hair later: decides once at T_4
    calls = []
    RU.model_run(mm, lambda j, s, tok, Bk: calls.append(j) or Bk)
    assert calls == [1]
    big = RU.NoiseModel(5000.0, 5000.0 * 262144, 1.0)
    assert RU.model_run(big, lambda j, s, tok, Bk: Bk)["status"] == "unreached"


CENTER = {1: (1.053, 1.238, 1.053, 0.850, 1.000, 0.850), 3: (1.023, 1.111, 1.018, 0.921, 0.898, 0.916),
          10: (0.985, 0.988, 1.000, 0.996, 0.751, 1.012), 30: (0.939, 0.901, 1.000, 1.042, 0.628, 1.110)}
LOW = {1: (0.880, 1.000, 0.880), 3: (0.952, 0.889, 0.938), 10: (0.998, 0.739, 1.004), 30: (1.021, 0.617, 1.112)}
POSITIONS = {1: (229.1, 262144), 3: (220.2, 327680), 10: (207.5, 458752), 30: (191.1, 524288)}


@pytest.mark.parametrize("g", [1, 3, 10, 30])
def test_07_e_the_excerpt_tables(g):
    res = RU.model_rules(RU.NoiseModel(445.0, 445.0 * 262144, g), 262144.0, 524288)
    r = res["rules"]
    got = (r["adapt"]["r"], r["ramp"]["r"], r["fixed_first"]["r"], res["q"], res["scale"]["c3"],
           res["fixed_over_ramp"])
    assert all(abs(a - b) <= 0.0005 for a, b in zip(got, CENTER[g])), got
    E, Bx = POSITIONS[g]
    assert abs(r["adapt"]["E"] / 1e6 - E) <= 0.05 and r["adapt"]["Bx"] == Bx
    low = RU.model_rules(RU.NoiseModel(381.5, 381.5 * 262144, g), 262144.0, 524288)
    got = (low["q"], low["scale"]["c3"], low["fixed_over_ramp"])
    assert all(abs(a - b) <= 0.0005 for a, b in zip(got, LOW[g])), got


def test_07_f_the_knee():
    m = RU.NoiseModel(445.0, 445.0 * 262144, 3.0)
    res = RU.model_rules(m, 262144.0, 524288)
    front = RU.Frontier("hyperbola", lambda E: RU.hyper_front(m.S, m.E, E), None, {})
    tp = RU.true_points(front, res, m, 262144.0, 524288)
    assert abs(tp["knee"]["E"] / 1e6 - 233.3) <= 0.05 and tp["knee"]["Bx"] == 262144
    assert abs(tp["knee"]["S"] - 2 * 445.0) < 1e-9


def test_07_g_model_inputs():
    inp = dict(refit=dict(S_min_2=1.0, E_min_2=2.0, solved_by=FA.HOW[0]), fit=dict(S_min=3.0, E_min=4.0))
    assert RU.model_inputs(inp, 6)[:2] == (1.0, 2.0) and RU.model_inputs(inp, 4)[:2] == (1.0, 2.0)
    assert RU.model_inputs(inp, 5)[:2] == (3.0, 4.0)
    inp["refit"]["solved_by"] = FA.HOW[1]
    assert RU.model_inputs(inp, 4)[:2] == (3.0, 4.0)


# ----------------------------------------------------------------------------- item 8: the hull

def test_08_a_the_lower_hull():
    # (ln E, ln S); the last point (a large batch) has S going up again; (2, 3.9) lies above the chord (3.75), and
    # of the two points at x = 3 the lower is kept
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 3.0]
    y = [5.0, 3.9, 2.5, 2.2, 2.6, 2.9]
    assert RU.lower_hull(x, y) == [(1.0, 5.0), (3.0, 2.5), (4.0, 2.2), (5.0, 2.6)]
    HX, HY, NV = RU.hull_arrays(np.array([x]), np.array([y]))
    assert NV.tolist() == [4]
    v = RU.hull_eval(HX, HY, NV, np.array([1.0, 2.0, 3.5, 5.0, 0.99, 5.01, NAN]))
    assert v[0] == 5.0 and v[1] == 3.75 and abs(v[2] - 2.35) < 1e-12 and v[3] == 2.6
    assert np.isnan(v[4]) and np.isnan(v[5]) and np.isnan(v[6])
    one = RU.hull_arrays(np.array([[1.0, 1.0]]), np.array([[2.0, 3.0]]))
    assert one[2].tolist() == [1] and np.isnan(RU.hull_eval(*one, np.array([1.0]))).all()


def test_08_b_the_hull_frontier_and_its_sets(base):
    inp = fresh(base)
    noise = RU.frontier_noise(inp["sigma"], len(inp["groups"]), 50)
    f = RU.hull_frontier(inp["groups"], noise)
    g = inp["groups"]
    assert f.kind == "hull" and f.record["batches"] == list(W.BATCHES)
    # the vertex set: in the world every point is a vertex of the lower hull, where the frontier is the point itself
    x = [math.log(v["E2"]) for v in g]
    y = [math.log(v["S2"]) for v in g]
    assert [(v["lnE"], v["lnS"]) for v in f.record["vertices"]] == RU.lower_hull(x, y) == list(zip(x, y))
    for v in g:
        assert abs(f.point(v["E2"]) / v["S2"] - 1) < 1e-12
    # a point moved above the chord of its neighbours leaves the vertex set, and the frontier there is the chord
    g2 = copy.deepcopy(g)
    g2[2]["S2"] *= 1.5
    f2 = RU.hull_frontier(g2, noise)
    assert [v["lnE"] for v in f2.record["vertices"]] == [x[0], x[1], x[3], x[4]]
    chord = math.exp(y[1] + (x[2] - x[1]) * (y[3] - y[1]) / (x[3] - x[1]))
    assert abs(f2.point(g2[2]["E2"]) / chord - 1) < 1e-12 and f2.point(g2[2]["E2"]) < g2[2]["S2"]
    assert math.isnan(f.point(g[0]["E2"] * 0.9)) and math.isnan(f.point(g[-1]["E2"] * 1.1))
    # set b: the hull of the points moved by that set's noise in both coordinates
    b = 7
    xb = [math.log(x["E2"]) + noise[b, i] for i, x in enumerate(g)]
    yb = [math.log(x["S2"]) + noise[b, i] for i, x in enumerate(g)]
    h = RU.lower_hull(xb, yb)
    E = math.exp((h[0][0] + h[1][0]) / 2)
    expect = math.exp(h[0][1] + (math.log(E) - h[0][0]) * (h[1][1] - h[0][1]) / (h[1][0] - h[0][0]))
    assert abs(f.sets(np.full(50, E))[b] / expect - 1) < 1e-12
    for x in g[1:]:
        x["S2"] = INF
    assert RU.hull_frontier(g, noise) is None


def test_08_c_the_hyperbola_front():
    v = RU.hyper_front(np.array([2.0, 0.0, 2.0, 2.0]), np.array([1.0, 1.0, 0.0, 5.0]), np.array([3.0, 3.0, 3.0, 5.0]))
    assert v[0] == 3.0 and v[1] == 0.0 and v[2] == 2.0 and np.isnan(v[3])


# ----------------------------------------------------------------------------- item 9: the gate

class LineFront:
    """A made-up frontier F(E) = 1000 with sets 1000 e^(z_b) (z_b of a fixed rng), undefined below E = lo_def."""

    def __init__(self, n_front, sd=0.02, lo_def=0.0, undefined_sets=0):
        self.z = np.random.default_rng(1).normal(0.0, sd, n_front)
        self.lo_def = lo_def
        self.u = np.zeros(n_front, dtype=bool)
        self.u[:undefined_sets] = True
        self.kind = "test"

    def point(self, E):
        return NAN if E < self.lo_def else 1000.0

    def sets(self, E):
        v = 1000.0 * np.exp(self.z) * np.ones_like(E)
        return np.where(self.u | (E < self.lo_def), NAN, v)


RNG = dict(status="determined", lo=1e6, hi=1e9)


def test_09_a_the_random_streams_and_the_cases():
    n_sim, n_front, n_boot = 6, 40, 7
    front = LineFront(n_front)
    pts = dict(knee=dict(S=1000.0, E=1e8, Bx=262144), adapt=dict(S=1000.0, E=1e8, Bx=262144),
               ramp=dict(S=1050.0, E=1.2e8, Bx=131072))
    g = RU.run_gate(front, pts, RNG, 0.02, n_sim=n_sim, n_front=n_front, n_boot=n_boot, rank_hi=39)
    assert [c["i"] for c in g["cases"]] == list(range(8))
    assert [(c["p"], c["n"]) for c in g["cases"]] == [(i // 4, i % 4 + 1) for i in range(8)]
    for c in g["cases"]:
        i, n = c["i"], c["n"]
        sd = 0.02 / math.sqrt(n)
        rng = np.random.default_rng([8100, i])
        obs = rng.standard_normal((n_sim, 2))
        iv = rng.standard_normal((n_sim, n_front, 2))
        tp = pts["knee"] if c["p"] == 0 else pts["adapt"]
        a = RU.sim_arm(front, tp, obs[:, 0] * sd, iv[:, :, 0] * sd, RNG, 39)
        assert c["U_median"] == float(np.median(a["U"]))
        if c["p"] == 1:
            r = RU.sim_arm(front, pts["ramp"], obs[:, 1] * sd, iv[:, :, 1] * sd, RNG, 39)
            assert c["Uq_median"] == float(np.median(RU.q_upper(a, r, 39)))
    # the standard errors: 8101 drawn eight times in the order of i, the same indices for U and U_q
    se = np.random.default_rng(8101)
    for c in g["cases"]:
        idx = se.integers(0, n_sim, size=(n_boot, n_sim))
        i, n = c["i"], c["n"]
        sd = 0.02 / math.sqrt(n)
        rng = np.random.default_rng([8100, i])
        obs = rng.standard_normal((n_sim, 2))
        iv = rng.standard_normal((n_sim, n_front, 2))
        tp = pts["knee"] if c["p"] == 0 else pts["adapt"]
        a = RU.sim_arm(front, tp, obs[:, 0] * sd, iv[:, :, 0] * sd, RNG, 39)
        assert c["U_se"] == float(np.std(np.median(a["U"][idx], axis=1), ddof=1))
        if c["p"] == 1:  # part 18's check S4: U_q's standard error takes the same indices
            r = RU.sim_arm(front, pts["ramp"], obs[:, 1] * sd, iv[:, :, 1] * sd, RNG, 39)
            q = RU.q_upper(a, r, 39)
            assert c["Uq_se"] == float(np.std(np.median(q[idx], axis=1), ddof=1))
        else:
            assert c["Uq_se"] is None


def test_09_b_the_knee_out_of_range_still_draws_8101_eight_times():
    n_sim, n_front, n_boot = 6, 40, 7
    front = LineFront(n_front)
    pts = dict(knee=dict(S=1000.0, E=1e10, Bx=262144), adapt=dict(S=1000.0, E=1e8, Bx=262144),
               ramp=dict(S=1050.0, E=1.2e8, Bx=131072))
    g = RU.run_gate(front, pts, RNG, 0.02, n_sim=n_sim, n_front=n_front, n_boot=n_boot, rank_hi=39)
    assert not g["knee_used"] and all(not c["simulated"] for c in g["cases"][:4])
    se = np.random.default_rng(8101)
    for _ in range(4):
        se.integers(0, n_sim, size=(n_boot, n_sim))
    full = RU.run_gate(front, dict(pts, knee=dict(pts["knee"], E=1e8)), RNG, 0.02, n_sim=n_sim, n_front=n_front,
                       n_boot=n_boot, rank_hi=39)
    for i in range(4, 8):
        assert g["cases"][i]["U_se"] == full["cases"][i]["U_se"]  # the same 8101 stream for i = 4..7
    assert [c["U_M2"] for c in g["choice"]] == [g["cases"][4 + n - 1]["U_median"] for n in RU.N_CHOICES]


def test_09_c_not_judged_counts_as_inf_and_the_model_out_of_range():
    n_sim, n_front = 9, 40
    front = LineFront(n_front, sd=0.5)
    rng = dict(status="determined", lo=0.99e8, hi=1.01e8)  # many observations fall out of the range
    pts = dict(knee=dict(S=1000.0, E=1e8, Bx=262144), adapt=dict(S=1000.0, E=1e8, Bx=262144), ramp=None)
    g = RU.run_gate(front, pts, rng, 0.05, n_sim=n_sim, n_front=n_front, n_boot=3, rank_hi=39)
    c = g["cases"][4]
    rng5 = np.random.default_rng([8100, 4])
    obs = rng5.standard_normal((n_sim, 2))
    iv = rng5.standard_normal((n_sim, n_front, 2))
    a = RU.sim_arm(front, pts["adapt"], obs[:, 0] * 0.05, iv[:, :, 0] * 0.05, rng, 39)
    assert 0 < (~a["judged"]).sum() < n_sim and (a["U"][~a["judged"]] == INF).all()
    assert c["M2_not_judged_share"] == float(1.0 - a["judged"].mean()) and c["U_median"] == float(np.median(a["U"]))
    assert c["Uq_median"] is None and g["choice"][0]["U_M4"] == INF and not g["ramp_in_range"]
    out = RU.run_gate(front, dict(pts, adapt=dict(pts["adapt"], E=5e9)), RNG, 0.02, n_sim=n_sim, n_front=n_front,
                      n_boot=3, rank_hi=39)
    assert not out["adapt_in_range"] and all(ch["U_M2"] == INF and not ch["M2_pass"] for ch in out["choice"])
    assert out["action"] == "do_not_run" and out["n"] is None


def test_09_d_the_three_ways_of_the_choice():
    n_sim, n_front = 20, 40
    pts = dict(knee=dict(S=900.0, E=1e8, Bx=262144), adapt=dict(S=900.0, E=1e8, Bx=262144),
               ramp=dict(S=1000.0, E=1.2e8, Bx=131072))
    both = RU.run_gate(LineFront(n_front, sd=0.005), pts, RNG, 0.005, n_sim=n_sim, n_front=n_front, n_boot=3,
                       rank_hi=39)
    assert both["action"] == "run_both" and both["n"] == 1
    only = RU.run_gate(LineFront(n_front, sd=0.005), dict(pts, ramp=dict(pts["ramp"], S=800.0)), RNG, 0.005,
                       n_sim=n_sim, n_front=n_front, n_boot=3, rank_hi=39)
    assert only["action"] == "run_adaptive_only" and only["n"] == 1
    no = RU.run_gate(LineFront(n_front, sd=0.005), dict(pts, adapt=dict(pts["adapt"], S=1500.0),
                                                       knee=dict(pts["knee"], S=1500.0)), RNG, 0.005, n_sim=n_sim,
                     n_front=n_front, n_boot=3, rank_hi=39)
    assert no["action"] == "do_not_run" and no["n"] is None


def test_09_e_good_probability_and_se_null():
    n_sim, n_front = 10, 40
    front = LineFront(n_front, sd=0.001)
    pts = dict(knee=None, adapt=dict(S=1000.0, E=1e8, Bx=262144), ramp=dict(S=1000.0, E=1.2e8, Bx=131072))
    g = RU.run_gate(front, pts, RNG, 0.001, n_sim=n_sim, n_front=n_front, n_boot=4, rank_hi=39)
    assert g["cases"][4]["good_probability"] == 1.0  # S = 0.9 F(E) for the adaptive arm, q about 0.9
    # every simulation not judged: the median is +inf and its SE null
    out = RU.run_gate(front, pts, dict(status="determined", lo=1e10, hi=2e10), 0.001, n_sim=n_sim, n_front=n_front,
                      n_boot=4, rank_hi=39)
    assert out["cases"][4]["simulated"] is False
    a = np.array([INF] * 6 + [1.0] * 4)
    idx = np.random.default_rng(0).integers(0, 10, size=(5, 10))
    assert RU.median_se(a, idx) == (None, "中央値が+∞を含む")
    fin = np.arange(10.0)
    assert RU.median_se(fin, idx)[0] == float(np.std(np.median(fin[idx], axis=1), ddof=1))


def test_09_f_the_ends_with_undefined_sets():
    n = 10000
    vals = np.linspace(0.5, 1.5, n)
    und = np.zeros(n, dtype=bool)
    und[:250] = True  # exactly 250 undefined: the upper end is +inf
    assert RU.upper_end(vals, und) == INF
    assert RU.lower_end(vals, und) == 0.0  # undefined sets count as 0 at the lower end
    und[:] = False
    und[:249] = True
    assert RU.upper_end(vals, und) == np.sort(vals)[9750 + 249] and RU.lower_end(vals, und) == vals[249]
    und[:] = False
    assert RU.lower_end(vals, und) == np.sort(vals)[249] and RU.upper_end(vals, und) == np.sort(vals)[9750]
    # an arm with exactly 250 of 10,000 sets undefined (2.5%: still judged), its U = +inf
    front = LineFront(n, undefined_sets=250)
    a = RU.sim_arm(front, dict(S=1000.0, E=1e8, Bx=262144), np.zeros(2), np.zeros((2, n)), RNG)
    assert a["judged"].all() and (a["U"] == INF).all()
    front = LineFront(n, undefined_sets=251)
    a = RU.sim_arm(front, dict(S=1000.0, E=1e8, Bx=262144), np.zeros(2), np.zeros((2, n)), RNG)
    assert not a["judged"].any() and (a["U"] == INF).all()


def test_09_g_q_undefined_one_side_or_both_inf():
    ad = dict(r_b=np.array([[1.0, INF, NAN, 2.0]]), undef=np.array([[False, False, True, False]]),
              judged=np.array([True]))
    rp = dict(r_b=np.array([[2.0, INF, 1.0, NAN]]), undef=np.array([[False, False, False, True]]),
              judged=np.array([True]))
    with np.errstate(invalid="ignore"):
        q = ad["r_b"] / rp["r_b"]
    assert np.isnan(q[0, 1])  # inf / inf
    assert RU.q_upper(ad, rp, rank_hi=1)[0] == 0.5 and RU.q_upper(ad, rp, rank_hi=2)[0] == INF


def test_09_h_rows_2_and_3_and_the_d_cases(base):
    for kind, row in (("at_most", 2), ("at_least", 3)):
        inp = fresh(base)
        inp["fit"]["statement"] = {"kind": kind}
        comp = RU.compute_gate(inp, n_sim=4, n_front=10000, n_boot=3)  # the refit check needs todo5's 10,000
        assert (comp["action"], comp["n"]) == ("run_adaptive_only", 1) and comp["gate"] is None
        assert comp["frontier"]["refit_checked"] is True and f"行{row}" in comp["reasons"][0]
    inp = fresh(base)
    inp["fit"]["statement"] = None
    comp = RU.compute_gate(inp, n_sim=4, n_front=40, n_boot=3, rank_hi=39)
    assert (comp["action"], comp["n"], comp["stopped_at"]) == ("do_not_run", None, "branch")
    # a frontier that cannot be built (row 4, the hull with fewer than 2 points): (d)
    inp = fresh(base)
    inp["fit"]["marks"] = {"hyperbola_mismatch": True}
    for g in inp["groups"][1:]:
        g["S2"] = INF if g["batch"] != 262144 else g["S2"]
    inp["groups"][0]["S2"] = INF
    inp["groups"][0]["E1"] = inp["groups"][0]["S1"] * 65536
    inp["refit"].update(status="undetermined", arrays=dict(S_min=None, E_min=None))  # as todo5 has it: < 3 points
    comp = RU.compute_gate(inp, n_sim=4, n_front=10000, n_boot=3)
    assert comp["action"] == "do_not_run" and comp["stopped_at"] == "frontier"
    # a model that cannot be built (part 18's check S3): row 5 (the refit's S_min,2 is 0, so the model takes the main
    # fit's S-hat) with the main fit's S_min 0: (d) at "model", S-hat not positive
    inp = fresh(base)
    inp["refit"]["S_min_2"] = 0.0
    inp["refit"]["solved_by"] = FA.HOW[0]
    inp["fit"]["statement"] = {"kind": "interval"}
    inp["fit"]["S_min"] = 0.0
    comp = RU.compute_gate(inp, n_sim=4, n_front=10000, n_boot=3, rank_hi=RU.RANK_HI)
    assert comp["branch"]["row"] == 5 and comp["frontier"]["kind"] == "hull"
    assert (comp["action"], comp["n"], comp["stopped_at"]) == ("do_not_run", None, "model")
    assert comp["reasons"] == ["模型が作れない（S-hatかE-hatが正の有限の数でない）：門はM2を通さない"]
    assert comp["model"]["status"] == "undetermined" and comp["model"]["source"] == "Figure A main fit"
    # the model's window cannot be set (E_t = 262,144 S-hat + E-hat at or before T_a): (d) at "model"
    inp = fresh(base)
    inp["refit"]["S_min_2"] = 0.0
    inp["refit"]["solved_by"] = FA.HOW[0]
    inp["fit"]["statement"] = {"kind": "interval"}
    inp["fit"]["S_min"], inp["fit"]["E_min"] = 50.0, 1e6  # E_t = 262,144 x 50 + 1e6, before step 100
    comp = RU.compute_gate(inp, n_sim=4, n_front=10000, n_boot=3, rank_hi=RU.RANK_HI)
    assert comp["branch"]["row"] == 5
    assert (comp["action"], comp["n"], comp["stopped_at"]) == ("do_not_run", None, "model")
    assert comp["reasons"] == ["模型が作れない（模型の窓が決まらない）：門はM2を通さない"]
    assert comp["model"]["status"] == "undetermined" and comp["model"]["scale"]["status"] == "undetermined"
    sc = comp["model"]["scale"]
    assert sc["why"] == "E_t <= T_a" and sc["E_t"] <= sc["T_a"]


def test_09_i_the_whole_gate_on_the_world(base):
    comp = RU.compute_gate(fresh(base))
    assert comp["branch"]["row"] == 6 and comp["frontier"]["kind"] == "hyperbola"
    # part 18's check N10: the made-up world's own action and n (M2 passes from n = 2 on, M4 at no n)
    assert (comp["action"], comp["n"], comp["stopped_at"]) == ("run_adaptive_only", 2, None)
    assert comp["reasons"] == ["門のM2だけが1.10以下になる最小の本数（(c)）"]
    assert [c["M2_pass"] for c in comp["gate"]["choice"]] == [False, True, True, True]
    assert not any(c["M4_pass"] for c in comp["gate"]["choice"])
    g = comp["gate"]
    assert len(g["cases"]) == 8 and [c["n"] for c in g["choice"]] == [1, 2, 3, 4]
    if comp["action"] != "do_not_run":
        ch = g["choice"][comp["n"] - 1]
        assert ch["M2_pass"] and all(not c["M2_pass"] for c in g["choice"][:comp["n"] - 1])
    rec = RU.gate_record(fresh(base), comp)
    assert list(rec)[:4] == ["format", "action", "n", "reasons"]
