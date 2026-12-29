"""exp07 part 20a (the request of 2026-12-29, sec. 5.1 items 2 to 12): Figure D's constants, random numbers,
microbatches and decision rules (todo7_compute, todo7_rules). Every number here is made up (no value of production,
of stages 2 and 3 or of todo5); no other part's test file is imported.
"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
INF = math.inf


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


FE = _load("figb_estimate", "exp07_figb_estimate")
CP = _load("todo7_compute", "exp07_todo7_compute")
R = _load("todo7_rules", "exp07_todo7_rules")
StopAndAsk = R.StopAndAsk

TABLE_KAPPA = {"beta0.5": 0.60191, "beta0.8": 0.18321, "beta0.9": 0.07390, "beta0.95": 0.03187, "beta0.98": 0.01143,
               "beta0.99": 0.00548}
NESTEROV = ("beta0.5", "beta0.8", "beta0.9", "beta0.95", "beta0.98", "beta0.99")


# ----------------------------------------------------------------------------- item 2: K, kappa and the weights

def test_02_a_K_is_the_least_with_kappa_within_5_percent():
    assert CP.ARMS == ("beta0", "beta0.5", "beta0.8", "beta0.9", "beta0.95", "beta0.98", "beta0.99", "control")
    assert [CP.K_OF[a] for a in CP.ARMS] == [1, 5, 16, 35, 72, 183, 369, 31]
    for a in NESTEROV:
        beta, K = CP.BETA[a], CP.K_OF[a]
        k_inf = FE.kappa_nes(beta, 10 ** 6)
        assert FE.kappa_nes(beta, K) / k_inf <= 1.05
        assert FE.kappa_nes(beta, K - 1) / k_inf > 1.05


def test_02_b_kappa_table_to_5_digits():
    assert CP.KAPPA["beta0"] == 1.0 and CP.KAPPA["control"] == 1.0 / 31
    for a, want in TABLE_KAPPA.items():
        assert round(CP.KAPPA[a], 5) == want
        assert CP.KAPPA[a] == FE.kappa_nes(CP.BETA[a], CP.K_OF[a])
    assert [r["arm"] for r in CP.arm_table()] == list(CP.ARMS)


def test_02_c_weights_sum_kappa_and_the_recursion():
    assert CP.state_weights("beta0").tolist() == [1.0]
    w = CP.state_weights("control")
    assert len(w) == 31 and np.all(w == 1.0 / 31)
    assert math.isclose(float((w * w).sum() / w.sum() ** 2), 1.0 / 31, rel_tol=1e-12)
    rng = np.random.default_rng(123)
    for a in NESTEROV:
        beta, K = CP.BETA[a], CP.K_OF[a]
        w = CP.state_weights(a)
        assert w.dtype == np.float64 and len(w) == K
        assert math.isclose(float(w.sum()), 1.0 - beta ** (K + 1), rel_tol=1e-12)
        assert math.isclose(float((w * w).sum() / w.sum() ** 2), FE.kappa_nes(beta, K), rel_tol=1e-12)
        G = rng.standard_normal((K, 3, 4))  # G[k]: the lag-k batch gradient (made up)
        M = np.zeros((3, 4))
        for k in range(K - 1, -1, -1):  # the oldest batch first
            M = beta * M + (1 - beta) * G[k]
            Cst = (1 - beta) * G[k] + beta * M
        direct = np.tensordot(w, G, axes=1)
        assert np.max(np.abs(Cst - direct)) <= 1e-12 * np.max(np.abs(direct))


# ----------------------------------------------------------------------------- item 3: the random numbers

def test_03_a_batch_indices_call_and_order():
    got = CP.batch_indices(1, 3, 40, 7, 5)
    rng = np.random.default_rng([9100, 1, 3, 40, 7])
    want = np.stack([rng.integers(0, 8192, size=40) for _ in range(5)])
    assert got.shape == (5, 40) and got.dtype == np.int64 and np.array_equal(got, want)
    assert got.min() >= 0 and got.max() < 8192


def test_03_b_first_K_rows_do_not_depend_on_n_lags_and_stage_changes_them():
    a, b = CP.batch_indices(2, 4, 64, 3, 72), CP.batch_indices(2, 4, 64, 3, 369)
    assert np.array_equal(a, b[:72])
    assert np.array_equal(CP.batch_indices(2, 4, 64, 3, 1), a[:1])
    # the trial and the grid version are not arguments: the same call gives the same rows
    assert np.array_equal(CP.batch_indices(2, 4, 64, 3, 72), a)
    assert not np.array_equal(CP.batch_indices(2, 3, 64, 3, 72), a)
    assert not np.array_equal(CP.batch_indices(1, 4, 64, 3, 72), a)
    with pytest.raises(ValueError):
        CP.batch_indices(3, 4, 64, 3, 1)
    with pytest.raises(ValueError):
        CP.batch_indices(1, 5, 64, 3, 1)


def test_03_c_resample_indices_five_draws_in_order():
    got = CP.resample_indices(1, 256, 17)
    rng = np.random.default_rng([9200, 1, 256, 17])
    want = [("choose96", rng.integers(1, 49, size=48)), ("read96", rng.integers(49, 97, size=48)),
            ("choose48", rng.integers(1, 25, size=24)), ("read48", rng.integers(49, 73, size=24)),
            ("v2_16", rng.integers(1, 17, size=16))]
    assert list(got) == [n for n, _ in want]
    for n, x in want:
        assert np.array_equal(got[n], x)
    for _ in range(50):
        r = CP.resample_indices(2, 64, 1 + _)
        assert r["choose96"].min() >= 1 and r["choose96"].max() <= 48
        assert r["read96"].min() >= 49 and r["read96"].max() <= 96
        assert r["choose48"].min() >= 1 and r["choose48"].max() <= 24
        assert r["read48"].min() >= 49 and r["read48"].max() <= 72
        assert r["v2_16"].min() >= 1 and r["v2_16"].max() <= 16


def test_03_d_kurtosis_directions_joint_norm_is_one():
    d = CP.kurtosis_directions()
    names = [n for n, _ in FE.expected_muonh()]
    assert list(d) == names
    total = math.sqrt(sum(float(np.square(x).sum()) for x in d.values()))
    assert math.isclose(total, 1.0, rel_tol=1e-12)
    small = CP.kurtosis_directions([("a", (2, 3)), ("b", (4,))])
    rng = np.random.default_rng(9300)
    a, b = rng.standard_normal((2, 3)), rng.standard_normal((4,))
    n = math.sqrt(float((a * a).sum() + (b * b).sum()))
    assert np.allclose(small["a"], a / n, rtol=0, atol=1e-15) and np.allclose(small["b"], b / n, rtol=0, atol=1e-15)


# ----------------------------------------------------------------------------- item 4: check 7

def test_04_duplicate_pairs_within_three_standard_errors():
    b, n = 256, 10000
    pairs = np.empty(n)
    for h in range(1, n + 1):
        _, counts = np.unique(CP.batch_indices(1, 4, b, h, 1)[0], return_counts=True)
        pairs[h - 1] = float((counts * (counts - 1) // 2).sum())
    expect = b * (b - 1) / (2 * 8192)
    se = pairs.std(ddof=1) / math.sqrt(n)
    assert abs(pairs.mean() - expect) <= 3 * se


# ----------------------------------------------------------------------------- item 5: microbatches

def test_05_microbatches():
    for b in range(0, 301):
        mb = CP.microbatches(b)
        assert sum(mb) == b
        assert set(mb) <= {1, 2, 4, 8, 16, 32, 64}
        assert mb == sorted(mb, reverse=True)
    assert CP.microbatches(37) == [32, 4, 1]
    assert CP.microbatches(0) == []
    assert CP.microbatches(130) == [64, 64, 2]


# ----------------------------------------------------------------------------- item 6: progress and the choice

def test_06_a_delta():
    assert R.delta(3.0, 2.5) == 0.5
    assert R.delta(3.0, INF) == -INF and R.delta(3.0, math.nan) == -INF
    with pytest.raises(StopAndAsk):
        R.delta(math.nan, 2.0)


def test_06_b_select_ties_go_to_the_smaller_step_and_minus_inf_is_not_chosen():
    D = {1: [0.2, 0.2, 0.1], 2: [0.2, 0.2, 0.1], 3: [0.1, 0.3, 0.0], 4: [0.1, 0.5, 0.0]}
    d, idx = R.select_and_read(D, [1, 2], [3, 4])
    assert idx == 0 and d == pytest.approx(0.1)
    D = {1: [-INF, 0.1], 2: [0.9, 0.1], 3: [0.4, 0.2], 4: [0.4, 0.2]}
    d, idx = R.select_and_read(D, [1, 2], [3, 4])
    assert idx == 1 and d == pytest.approx(0.2)


def test_06_c_all_minus_inf_and_the_multiset_mean():
    D = {1: [-INF, -INF], 2: [0.5, -INF], 3: [0.3, 0.1]}
    assert R.select_and_read(D, [1], [3]) == (-INF, 0)
    D = {1: [0.0, 1.0], 2: [1.0, 0.0], 3: [0.3, 0.6], 4: [0.9, 0.0]}
    # 1 drawn twice: the mean over the multiset chooses the second candidate
    d, idx = R.select_and_read(D, [1, 1, 2], [3, 3, 4])
    assert idx == 1 and d == pytest.approx(0.4)
    assert R.R_of(-INF, 0.5) == -INF and R.R_of(0.25, 0.5) == 0.5


def test_06_d_delta_star_inf_and_alpha():
    assert R.delta_star_inf([0.1, 0.3, 0.3]) == (0.3, 1)
    assert not R.finite_pos(R.delta_star_inf([-0.1, -0.2])[0])
    assert R.alpha_mean({1: 0.5, 2: 0.7}, [1, 2]) == pytest.approx(0.6)
    alpha = {1: 0.5, 2: math.nan, 3: 0.7}
    assert R.alpha_mean(alpha, [1, 3, 3]) == pytest.approx(0.6333333333333333)
    assert R.alpha_mean(alpha, [1, 2]) == -INF  # only when the non-finite history is drawn
    assert R.R1_of(-INF, 1.0) == -INF and R.R1_of(-0.2, 1.0) == 0.0 and R.R1_of(0.5, 1.0) == 0.25


def test_06_e_rounding_check_with_non_finite_progress():
    assert R.round_exceeds(0.1, 0.1) == (False, 0.0)
    assert R.round_exceeds(0.1, 0.2)[0] is True
    assert R.round_exceeds(0.1, 0.104)[0] is False
    assert R.round_exceeds(-INF, -INF) == (True, None)  # rel_diff gives 0 for two -inf
    assert R.round_exceeds(0.1, math.nan) == (True, None)


# ----------------------------------------------------------------------------- item 7: crossings

def test_07_a_monotone_and_interpolated_in_log_b():
    pts = [(16, 0.3), (64, 0.6), (256, 0.95), (1024, 0.99)]
    cr = R.read_crossing(pts, 0.9)
    assert cr["kind"] == "inside" and cr["pair"] == 2
    t = (0.9 - 0.6) / (0.95 - 0.6)
    assert cr["value"] == pytest.approx(math.exp(math.log(64) + t * (math.log(256) - math.log(64))))
    assert cr["after_below"] == [] and cr["drops"] == []


def test_07_b_not_monotone_does_not_take_the_first_point():
    pts = [(16, 0.95), (64, 0.5), (256, 0.92), (1024, 0.97)]
    cr = R.read_crossing(pts, 0.9)
    assert cr["kind"] == "inside" and cr["pair"] == 2 and cr["drops"] == [64]


def test_07_c_below_above_and_marks():
    assert R.read_crossing([(16, 0.95), (64, 0.97)], 0.9)["kind"] == "below"
    cr = R.read_crossing([(16, 0.95), (64, 0.97), (256, 0.85)], 0.9)
    assert cr["kind"] == "below" and cr["after_below"] == [256] and cr["drops"] == [256]
    assert R.crossing_value(cr) == 0.0
    cr = R.read_crossing([(16, 0.2), (64, 0.95), (256, 0.5)], 0.9)
    assert cr["kind"] == "above" and R.crossing_value(cr) == INF and cr["drops"] == [256]
    cr = R.read_crossing([(16, 0.2), (64, 0.91), (256, 0.95), (1024, 0.8), (4096, 0.95)], 0.9)
    assert cr["kind"] == "inside" and cr["after_below"] == [1024] and cr["drops"] == [1024]


def test_07_d_rounded_grid_adjacent_points_exact_tau_and_minus_inf():
    pts = [(5, 0.2), (11, 0.5), (22, 0.9), (45, 0.9)]  # steps of 2 to 3 times
    cr = R.read_crossing(pts, 0.9)
    assert cr["kind"] == "inside" and cr["pair"] == 2 and cr["value"] == pytest.approx(22.0)
    cr = R.read_crossing([(16, -INF), (64, 0.93), (256, 0.95)], 0.9)
    assert cr["kind"] == "inside" and cr["value"] == 64.0
    with pytest.raises(StopAndAsk):
        R.read_crossing([(64, 0.5), (16, 0.9)], 0.9)


# ----------------------------------------------------------------------------- item 8: the step grid

def coarse(vals):
    return dict(zip(range(-4, 4), vals))


def test_08_a_coarse_grid_extension():
    d = coarse([0.1, 0.2, 0.3, 0.5, 0.4, 0.3, 0.2, 0.1])
    assert R.coarse_next(d) == ("decide", -1, [])
    d = coarse([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    assert R.coarse_next(d) == ("extend", -5)
    d[-5] = 0.7
    assert R.coarse_next(d) == ("decide", -4, [])
    d = coarse([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    for k in (4, 5, 6, 7):
        assert R.coarse_next(d) == ("extend", k)
        d[k] = 0.8 + 0.1 * (k - 3)
    assert R.coarse_next(d) == ("decide", 7, ["coarse_edge"])
    d = coarse([0.3] * 8)
    for k in (-5, -6, -7, -8):
        assert R.coarse_next(d) == ("extend", k)
        d[k] = 0.3  # a tie goes to the smaller k, the low end
    assert R.coarse_next(d) == ("decide", -8, ["coarse_edge"])


def test_08_b_rounding_grid():
    assert R.rounding_grid(0, False) == ([-1, 0, 1], [])
    assert R.rounding_grid(0, True, False) == ([0, 1, 2], ["raised"])
    assert R.rounding_grid(0, True, True) == ([0, 1, 2], ["raised", "raised_still_over"])


def test_08_c_edge_sides():
    assert R.edge_sides(1, 1, 3) == (False, False)
    assert R.edge_sides(2, 1, 3) == (True, False)
    assert R.edge_sides(0, 1, 3) == (False, True)
    assert R.edge_sides(0, 2, 3) == (True, True)
    assert R.edge_sides(3, 4, 5) == (True, False)


# ----------------------------------------------------------------------------- item 9: b grids and tau

def run_stage2(R1):
    pts = []
    while True:
        st = R.stage2_next(pts)
        if st[0] != "measure":
            return st, pts
        pts.append((st[1], R1(st[1])))


def test_09_a_stage2_four_ways():
    st, pts = run_stage2(lambda b: 0.95)
    assert st == ("decide", 16.0, "le16", ["le16"]) and [b for b, _ in pts] == [16, 64]
    st, pts = run_stage2(lambda b: b / (b + 100.0))
    assert st[2] == "value" and 256 < st[1] < 1024 and [b for b, _ in pts][-1] == 4096
    st, pts = run_stage2(lambda b: 0.95 if b == 32768 else 0.5)
    t = (0.9 - 0.5) / 0.45
    assert st[:3] == ("decide", pytest.approx(math.exp(math.log(16384) + t * math.log(2))), "only_32768")
    st, pts = run_stage2(lambda b: 0.5)
    assert st == ("decide", 32768.0, "ge32768", ["ge32768"]) and len(pts) == 7


def test_09_b_stage3_start_rounding():
    assert R.round_four(32.0) == 16 and R.round_four(128.0) == 64 and R.round_four(40.0) == 64
    assert R.stage3_start(16384.0, "value") == [1024, 4096, 16384]
    assert R.stage3_start(32768.0, "ge32768") == [1024, 4096, 16384]  # part 20c: 32,768 is not on the 4-times grid
    assert R.stage3_start(200.0, "value") == [16, 64, 256]  # 12.5 and 50 both go to 16 and 64
    assert R.stage3_start(100.0, "value") == [16, 64]  # 6.25 and 25 both round to 16
    assert R.stage3_start(16.0, "le16") == [16, 64]
    assert R.stage3_start(None, "v2_unmeasurable") == [16, 64]


def adjacent_on_the_four_grid(pts):
    return len(pts) == 3 and all(y == 4 * x for x, y in zip(pts, pts[1:])) and pts[-1] <= 16384


def test_09_g_stage3_start_is_three_adjacent_points_of_the_four_grid():
    """Part 20c sec. 1 (M1): the start is rounded to 16, 64, ..., 16,384, never 32,768."""
    assert R.GRID_FOUR == (16, 64, 256, 1024, 4096, 16384) and 32768 not in R.GRID_FOUR
    edge = 2 ** 14.5  # where the old rounding to GRID_ONE moved the top point from 16,384 to 32,768
    for x in (math.nextafter(edge, 0), math.nextafter(edge, INF), edge * 0.999, edge * 1.001):
        assert R.stage3_start(x, "value") == [1024, 4096, 16384], x
    # only_32768: B1hat interpolated between 16,384 and 32,768 (stage2_next's own value)
    pts = [(b, 0.5) for b in R.GRID_ONE[:-2]] + [(16384, 0.85), (32768, 0.92)]
    st = R.stage2_next(pts)
    assert st[2] == "only_32768" and 16384 < st[1] < 32768
    assert R.stage3_start(st[1], st[2]) == [1024, 4096, 16384]
    st = R.stage2_next(pts[:-1] + [(32768, 0.5)])
    assert st[:3] == ("decide", 32768.0, "ge32768") and R.stage3_start(st[1], st[2]) == [1024, 4096, 16384]
    # 2^13 exactly: B1hat, B1hat/4 and B1hat/16 are each equally near two grid points and go to the smaller
    assert R.stage3_start(2.0 ** 13, "value") == [256, 1024, 4096]
    assert R.stage3_start(2.0 ** 13 * 1.0001, "value") == [1024, 4096, 16384]
    for x in np.geomspace(256.0, 32768.0, 101):
        assert adjacent_on_the_four_grid(R.stage3_start(float(x), "value")), x


def test_09_h_the_crossing_between_16384_and_32768_is_found():
    """Part 20c sec. 1 (M1): from the ge32768 start, 16,384 is measured and the 0.9 crossing is inside; the old start
    [1024, 4096, 32768] read tau 0.8 on the same curve."""
    curve = {1024: 0.5, 4096: 0.85, 16384: 0.92, 32768: 0.95}
    stop, pts = run_stage3(R.stage3_start(32768.0, "ge32768"), curve.__getitem__)
    assert [b for b, _ in pts] == [1024, 4096, 16384, 32768] and stop == "inside"
    tau, cr = R.decide_tau(pts, stop)
    assert tau == 0.9 and cr["kind"] == "inside" and cr["pair"] == 2
    t = (0.9 - 0.85) / (0.92 - 0.85)
    assert cr["value"] == pytest.approx(math.exp(math.log(4096) + t * (math.log(16384) - math.log(4096))))
    stop_old, pts_old = run_stage3([1024, 4096, 32768], curve.__getitem__)
    assert 16384 not in [b for b, _ in pts_old] and R.decide_tau(pts_old, stop_old)[0] == 0.8


def run_stage3(start, Rf):
    planned, meas = list(start), {}
    while True:
        st = R.stage3_next(planned, meas)
        if st[0] == "measure":
            meas[st[1]] = Rf(st[1])
        elif st[0] == "add":
            planned.append(st[1])
        else:
            return st[1], sorted(meas.items())


def test_09_c_stage3_down_up_and_stops():
    stop, pts = run_stage3([1024, 4096, 16384], lambda b: b / (b + 30.0))
    assert stop == "inside" and pts[0][0] == 256
    stop, pts = run_stage3([16, 64], lambda b: b / (b + 1000.0))
    assert stop == "inside" and pts[-1][0] == 32768 and [b for b, _ in pts] == list(R.GRID_ONE)
    stop, pts = run_stage3([64, 256], lambda b: 0.95)
    assert stop == "le16" and pts[0][0] == 16
    stop, pts = run_stage3([4096, 16384], lambda b: 0.5)
    assert stop == "top" and pts[-1][0] == 32768


def test_09_d_tau():
    pts = [(16, 0.3), (64, 0.95), (256, 0.97)]
    assert R.decide_tau(pts, "inside")[0] == 0.9
    pts = [(16, 0.3), (64, 0.85), (256, 0.86)]
    assert R.decide_tau(pts, "top")[0] == 0.8
    pts = [(16, 0.3), (64, 0.75), (256, 0.76)]
    assert R.decide_tau(pts, "top")[0] == 0.7
    pts = [(16, 0.3), (64, 0.55), (256, 0.56)]
    assert R.decide_tau(pts, "top")[0] == 0.5
    assert R.decide_tau([(16, 0.3), (64, 0.4)], "top") == (None, "no_crossing")
    assert R.decide_tau([(16, 0.95), (64, 0.97)], "le16") == (None, "le16")


def test_09_e_p_base_points_and_arm_points():
    assert R.p_of(2700.0) == 2048 and R.p_of(16.0) == 16
    assert R.base_b0(2048) == [1024, 2048, 4096, 8192]
    assert R.base_b0(16384) == [8192, 16384, 32768]
    assert R.round_half_up(2.5) == 3 and R.round_half_up(2.4999) == 2
    pts, pairs = R.arm_points(0.03187, [1024, 2048, 4096, 8192])
    assert pts == [33, 65, 131, 261]
    pts, pairs = R.arm_points(0.00548, [8, 16, 32, 64])
    assert pts == [] and all(b is None for _, b in pairs)
    pts, _ = R.arm_points(0.01143, [8, 16, 32, 64])
    assert pts == [1]  # one point: the arm's grid cannot be made
    pts, _ = R.arm_points(0.1, [10, 12, 30])
    assert pts == [1, 3]  # the duplicate of 1 once


def test_09_f_version_ii_window():
    pts, pairs = R.window_points(0.03187 * 4000.0)
    assert pts == [R.round_half_up(0.03187 * 4000.0 * 2.0 ** j) for j in range(-3, 3)]
    pts, pairs = R.window_points(20000.0)
    assert max(pts) <= 32768 and (2, None) in pairs
    pts, _ = R.window_points(0.6)
    assert 0 not in pts and pts == [1, 2]


# ----------------------------------------------------------------------------- item 10: resampling and intervals

def test_10_a_interval_ranks_and_infinite_ends():
    vals = list(range(2000, 0, -1))
    assert R.interval(vals) == (50.0, 1951.0)
    vals = [0.0] * 60 + [5.0] * 1880 + [INF] * 60
    assert R.interval(vals) == (0.0, INF)
    assert R.interval([0.0] * 10 + [1.0] * 10, lo=5, hi=15) == (0.0, 1.0)


def test_10_b_ratio_rules():
    assert R.ratio_point(0.0, 0.0) == (None, "the ratio is undecided (0/0 or inf/inf)")
    assert R.ratio_point(INF, INF)[0] is None
    assert R.ratio_point(3.0, 0.0) == (INF, None) and R.ratio_point(0.0, 3.0) == (0.0, None)
    assert R.ratio_point(INF, 3.0) == (INF, None) and R.ratio_point(3.0, INF) == (0.0, None)
    assert R.ratio_point(6.0, 3.0) == (2.0, None)
    a = [0.0] * 10 + [INF] * 10
    b = [0.0] * 10 + [INF] * 10
    assert R.ratio_interval(a, b, lo=1, hi=20) == (0.0, INF)
    assert R.ratio_interval([2.0] * 20, [1.0] * 20, lo=1, hi=20) == (2.0, 2.0)


def made_up_points(bs, kappa, Bs, n_hist, seed):
    rng = np.random.default_rng(seed)
    D = 0.05
    out = []
    hs = list(R.HISTORIES[n_hist][0]) + list(R.HISTORIES[n_hist][1])
    for b in bs:
        Rb = (b / kappa) / (b / kappa + Bs)
        out.append((b, {h: [Rb * D * 0.5 * (1 + 0.2 * rng.standard_normal()),
                            Rb * D * (1 + 0.2 * rng.standard_normal()),
                            Rb * D * 0.6 * (1 + 0.2 * rng.standard_normal())] for h in hs}))
    return out


def test_10_c_resample_v1_numbers_shared_across_arms():
    pts = made_up_points([16, 64, 256, 1024], 1.0, 30.0, 96, 1)
    a = R.resample_v1(1, pts, 96, 0.05, 0.9, n=200, lo=5, hi=196)
    b = R.resample_v1(1, pts, 96, 0.05, 0.9, n=200, lo=5, hi=196)
    assert a == b and len(a["crossings"]) == 200
    assert a["frac_below"] == np.mean(np.array(a["crossings"]) == 0.0)
    # the same numbers per (q, b, r): an arm with the same progress at the same b gives the same crossings
    tab = R.resample_table(1, 64, 200)
    assert np.array_equal(tab["choose96"][9], CP.resample_indices(1, 64, 10)["choose96"])
    c48 = R.resample_v1(1, pts, 48, 0.05, 0.9, n=200, lo=5, hi=196)
    assert c48["n_hist"] == 48 and c48["crossings"] != a["crossings"]
    # one resample checked by hand: the choice made again on the resample's choose half
    r1 = CP.resample_indices(1, 16, 1)
    D16 = pts[0][1]
    d, _ = R.select_and_read(D16, list(r1["choose96"]), list(r1["read96"]))
    first = [crossing for crossing in [R.crossing_value(R.read_crossing(
        [(b, R.select_and_read(D, list(CP.resample_indices(1, b, 1)["choose96"]),
                               list(CP.resample_indices(1, b, 1)["read96"]))[0] / 0.05) for b, D in pts], 0.9))]]
    assert a["crossings"][0] == pytest.approx(first[0], rel=1e-12)
    assert d / 0.05 < 1.0


def test_10_d_resample_v2_and_point_estimate():
    rng = np.random.default_rng(5)
    pts = [(b, {h: math.sqrt(b / (b + 200.0)) * (1 + 0.05 * rng.standard_normal()) for h in range(1, 17)})
           for b in (64, 256, 1024, 4096, 16384)]
    out = R.resample_v2(1, pts, 1.0, n=100, lo=3, hi=98)
    assert out["tau"] == 0.9 and out["crossing"] == "inside" and len(out["crossings"]) == 100
    assert out["lower"] <= out["value"] <= out["upper"]
    pts[0][1][3] = math.nan
    out2 = R.resample_v2(1, pts, 1.0, n=100, lo=3, hi=98)
    assert out2["points"][0][1] == -INF


# ----------------------------------------------------------------------------- item 11: extension

def st1(b0s, points):
    return dict(b0s=list(b0s), points=list(points), count=dict(low=0, high=0), blocked=dict(low=False, high=False))


def test_11_a_version_i_one_side_both_sides_and_outward():
    kappa = 0.18321
    s = st1([1024, 2048, 4096, 8192], [188, 375, 750, 1501])
    added, s, fin, marks = R.extend_v1(s, True, False, kappa)
    assert added == [("low", 512, 94)] and not fin
    added, s, fin, marks = R.extend_v1(s, True, True, kappa)
    assert added == [("low", 256, 47), ("high", 16384, 3002)]
    added, s, fin, marks = R.extend_v1(s, True, False, kappa)
    assert added == [("low", 128, 23)]  # outward from the current list
    assert s["count"] == dict(low=3, high=1)
    added, s, fin, marks = R.extend_v1(s, False, False, kappa)
    assert added == [] and fin


def test_11_b_version_i_limit_cannot_extend_and_one_side_short():
    s = st1([1024, 2048, 4096, 8192], [1024, 2048, 4096, 8192])
    for i in range(4):
        added, s, fin, _ = R.extend_v1(s, True, False, 1.0)
        assert len(added) == 1
    added, s, fin, marks = R.extend_v1(s, True, False, 1.0)
    assert added == [] and fin and "extension_limit_low" in marks
    s = st1([8192, 16384, 32768], [8192, 16384, 32768])
    added, s, fin, marks = R.extend_v1(s, False, True, 1.0)
    assert added == [] and fin and "cannot_extend_high" in marks and s["blocked"]["high"]
    s = st1([8, 16, 32, 64], [1, 2])
    added, s, fin, marks = R.extend_v1(s, True, False, 0.05)
    assert added == [] and "cannot_extend_low" in marks  # round(0.05 x 4) = 0
    # the low side cannot extend and the high side is enough: the arm ends
    added, s, fin, marks = R.extend_v1(s, True, False, 0.05)
    assert fin and marks == []
    # duplicates block too
    s = st1([16, 32], [1, 2])
    added, s, fin, marks = R.extend_v1(s, True, False, 0.05)
    assert added == [] and "cannot_extend_low" in marks


def st2(points, jlo=-3, jhi=2):
    return dict(jlo=jlo, jhi=jhi, points=list(points), count=dict(low=0, high=0), blocked=dict(low=False, high=False))


def test_11_d_version_ii_two_points_twice_and_partial():
    c = 100.0
    pts, _ = R.window_points(c)
    s = st2(pts)
    added, s, fin, marks = R.extend_v2(s, "above", c)
    assert added == [("high", 3, 800), ("high", 4, 1600)] and not fin
    added, s, fin, marks = R.extend_v2(s, "above", c)
    assert [b for _, _, b in added] == [3200, 6400]
    added, s, fin, marks = R.extend_v2(s, "above", c)
    assert added == [] and fin and "extension_limit_high" in marks
    s = st2(R.window_points(4.0)[0])
    added, s, fin, marks = R.extend_v2(s, "below", 4.0)
    assert added == [] and fin and "cannot_extend_low" in marks  # round(0.25) and round(0.125) are 0
    s = st2(R.window_points(8.0)[0])
    added, s, fin, marks = R.extend_v2(s, "below", 8.0)
    # round(8 / 16) = 1 is already there (j = -3 gives 1), round(8 / 32) = 0: nothing added
    assert added == [] and fin and s["blocked"]["low"]
    s = st2(R.window_points(16.0)[0])
    added, s, fin, marks = R.extend_v2(s, "below", 16.0)
    assert added == [("low", -4, 1)] and "cannot_extend_low" in marks and not fin  # one of the two
    assert R.extend_v2(s, "inside", 16.0)[2] is True


# ----------------------------------------------------------------------------- item 12: estimates and inclusion

TC = dict(g1=0.01, g16=0.02, g64=0.05, g256=0.14, first_shape=2.0, ns5=0.3, record=0.1, fwd_bf16=4.0, fwd_fp32=9.0,
          pop_grad=30.0)


def test_12_a_g_of_b():
    assert R.g_of_b(TC, 1) == pytest.approx(0.01)
    assert R.g_of_b(TC, 16) == pytest.approx(0.02)
    assert R.g_of_b(TC, 8.5) == pytest.approx(0.015)
    assert R.g_of_b(TC, 40) == pytest.approx(0.035)
    t64 = (0.14 - 0.05) / 3
    assert R.g_of_b(TC, 65) == pytest.approx(2 * t64 + 0.05 - t64)
    assert R.g_of_b(TC, 256) == pytest.approx(0.14)
    with pytest.raises(StopAndAsk):
        R.check_tc(dict(TC, g1=-1.0))


def test_12_b_point_estimates_count_gradients_states_forwards_and_shapes():
    est = R.v1_point_s(TC, 72, 100, 96, 3, new_shapes=2)
    assert est == pytest.approx(96 * 72 * R.g_of_b(TC, 100) + 96 * 0.4 + 96 * 3 * 4.0 + 2 * 2.0)
    assert R.v2_point_s(TC, 72, 100) == pytest.approx(16 * 72 * R.g_of_b(TC, 100) + 16 * 0.4)
    assert R.c256_point_s(TC, 16) == pytest.approx(8 * 16 * 0.14 + 8 * 0.4)
    assert R.up_two_v1(1.0, 2048, [1024, 2048]) == [16384, 32768]
    assert R.up_two_v1(1.0, 4096, []) == [32768]  # 65,536 is over the limit
    assert R.up_two_v2(100.0, 2, []) == [800, 1600]


def test_12_c_item_estimates():
    arm_pts = {"beta0": [1024, 2048], "beta0.95": [33, 65], "control": [33, 66], "beta0.8": [188, 375]}
    est = R.item_estimates(TC, {64, 1}, p=2048, n_cand=3, arm_pts=arm_pts, window={
        "beta0": (1000.0, 2, [125, 250, 500, 1000, 2000, 4000]), "beta0.95": (31.87, 2, [4, 8, 16, 32, 64, 127])},
        b1_mode="value", p2=False, p2_s3_points=[256, 1024, 4096], beta0_b0s=[1024, 2048, 4096, 8192])
    by = {e["item"]: e for e in est}
    assert [e["item"] for e in est] == list(R.ITEM_IDS)
    assert by["i"]["arms"] == ["beta0", "beta0.95"] and by["iv"]["empty"] and by["x"]["empty"]
    want = 0.0
    sizes = set()
    for a in ("beta0", "beta0.95"):
        for b in arm_pts[a] + R.up_two_v1(CP.KAPPA[a], 2048, arm_pts[a]):
            want += R.v1_point_s(TC, CP.K_OF[a], b, 96, 3)
            sizes |= R.sizes_of(b)
    want += len(sizes - {64, 1}) * TC["first_shape"]
    assert by["i"]["estimate_s"] == pytest.approx(want)
    assert by["ix"]["arms"] == ["beta0", "beta0.95", "control", "beta0.8"]


def test_12_d_include_items():
    ests = [("i", 100.0), ("ii", 50.0), ("iii", 30.0), ("v", 10.0)]
    res = R.include_items(0.0, 180.0, ests)
    assert res["included"] == ["i", "ii", "iii"] and not res["consult"]
    res = R.include_items(0.0, 190.0, ests)
    assert res["included"] == ["i", "ii", "iii", "v"]  # exactly the cap goes in
    res = R.include_items(0.0, 175.0, [("i", 100.0), ("ii", 50.0), ("iii", 30.0), ("v", 1.0)])
    assert res["included"] == ["i", "ii"]  # one does not fit: the rest stay out
    res = R.include_items(0.0, 140.0, ests)
    assert res["included"] == ["i"] and res["consult"]


def test_12_e_before_point():
    pend = [("iii", 30.0), ("v", 10.0), ("x", 20.0)]
    v = R.before_point(100.0, 200.0, 41.0, pend, current="i")
    assert v["result"] == "ok" and v["dropped"] == ["x"] and v["total_s"] == 81.0
    v = R.before_point(100.0, 200.0, 40.0, pend, current="i")
    assert v["result"] == "ok" and v["dropped"] == [] and v["total_s"] == 100.0  # exactly the remainder
    v = R.before_point(100.0, 200.0, 100.0, pend, current="i")
    assert v["result"] == "ok" and v["dropped"] == ["x", "v", "iii"]
    v = R.before_point(100.0, 200.0, 101.0, pend, current="ii")
    assert v["result"] == "consult"
    v = R.before_point(100.0, 200.0, 101.0, [], current="iii", base_done=True)
    assert v["result"] == "stop_extending"
    v = R.before_point(100.0, 200.0, 101.0, [], current="viii")
    assert v["result"] == "cap_unmeasured"
    v = R.before_point(100.0, 200.0, 101.0, [("ii", 1.0)], current="i")
    assert v["dropped"] == [] and v["result"] == "consult"  # (i) and (ii) are never dropped


def test_12_f_p2_stage3_points():
    assert R.p2_stage3_points([256, 1024, 4096]) == [256, 1024, 4096, 16384, 32768]
    assert R.p2_stage3_points([4096, 16384, 32768]) == [256, 1024, 4096, 16384, 32768]
    assert R.p2_stage3_points([16, 64, 256, 1024, 4096, 16384]) == [64, 256, 1024, 4096, 16384]


def test_12_g_s_hat_and_kurtosis():
    s, per = R.s_hat([[1.0, 2.0, 3.0], [1.0, -INF, 2.0], [-1.0, -2.0, 0.0]])
    assert per[1] is None and per[2] is None and s == pytest.approx(per[0]) and per[0] == pytest.approx(0.5)
    assert R.s_hat([[1.0, math.nan]])[0] is None
    x = np.random.default_rng(1).standard_normal(100000)
    assert abs(R.excess_kurtosis(x)) < 0.1
    assert R.excess_kurtosis([1.0, -1.0, 1.0, -1.0]) == pytest.approx(-2.0)
    assert math.isnan(R.excess_kurtosis([2.0, 2.0]))


def test_08_h_main_measurement_marks_a_chosen_step_at_the_edge():
    pts = made_up_points([16, 64, 256, 1024, 4096], 1.0, 30.0, 48, 2)
    out = R.resample_v1(1, pts, 48, 0.05, 0.9, n=50, lo=2, hi=49)
    assert out["crossing"] == "inside" and out["chosen"] == [1] * 5 and R.main_step_marks(out) == []
    i = out["pair"]
    out["chosen"] = [1] * 5
    out["chosen"][i] = 2
    assert R.main_step_marks(out) == ["main_step_at_max"]
    out["chosen"][i - 1] = 0
    assert R.main_step_marks(out) == ["main_step_at_max", "main_step_at_min"]
    assert R.main_step_marks(dict(out, crossing="above")) == []
