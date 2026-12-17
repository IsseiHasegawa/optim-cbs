"""exp05 TODO1 (experiments/exp05_onestep_cbs/todo/todo1.md): the measuring parts, the judgements, the gates and the
records. CPU only, no network.

Nothing here measures the progress of a noisy step on the real model: the search, check and main run on made-up
progress curves (Fake), and where the real checkpoint is used its loss is replaced.
"""
import json
import math
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp05_onestep_cbs"
sys.path.insert(0, str(EXP))
import exp05_todo1_analysis as A  # noqa: E402
import exp05_todo1_figures as F  # noqa: E402
import exp05_todo1_judge as J  # noqa: E402
import exp05_todo1_run as R  # noqa: E402
import exp05_todo1_upload_wandb as W  # noqa: E402
import onestep_cbs as O  # noqa: E402

ref = O.ref


# ------------------------------------------------------------------------------ the model of seed 0
@pytest.fixture(scope="module")
def seed0():
    x, y = O.make_data(0)
    return x, y, O.train(0, x, y)


@pytest.fixture(scope="module")
def step5(seed0):
    x, y, w = seed0
    return ref.Checkpoint(w[5], x, y)


def test_seed_0_is_the_reference(seed0):
    x, y, w = seed0
    rx, ry = ref.make_data()
    assert torch.equal(x, rx) and torch.equal(y, ry)
    rw = ref.train(rx, ry, tuple(s for s in O.STEPS if s))
    assert sorted(w) == list(O.STEPS)
    assert all(torch.equal(w[s][b], rw[s][b]) for s in O.STEPS for b in O.BLOCKS)


def test_the_seeds_differ(seed0):
    x, y = O.make_data(10)
    assert not torch.equal(x, seed0[0])
    assert torch.equal(x[:1], torch.randn(O.N, 64, generator=torch.Generator().manual_seed(11))[:1])


def test_estimates_of_seed_0(seed0):
    x, y, w = seed0
    want = json.loads((EXP / "reference/estimates_2026-12-16.json").read_text())
    kappa = ref.kappa(0.95, O.HISTORY)
    assert kappa == pytest.approx(want["kappa"], rel=1e-12)
    for i, step in enumerate(O.STEPS):
        got = O.estimates(ref.Checkpoint(w[step], x, y))
        for f in O.FORMULAS:
            assert kappa * got[f] == pytest.approx(want["estimate_with_kappa"][f]["0"][i], rel=0.02), (f, step)


def test_the_muonh_weight_is_the_radius_not_c(step5):
    """Scaling one matrix's weight changes MuonH's estimate through |W|_F / sqrt(r) and leaves the other two alone."""
    got = O.estimates(step5)
    assert got["muon"] == pytest.approx(step5.estimates()["muon"], rel=1e-12)
    assert got["euclidean"] == pytest.approx(step5.estimates()["euclidean"], rel=1e-12)
    assert got["muonh"] != pytest.approx(step5.estimates()["muonh"], rel=1e-4)
    old = dict(step5.w)
    try:
        step5.w["W2"] = old["W2"] * 3
        scaled = O.estimates(step5)
    finally:
        step5.w = old
    assert scaled["muon"] == got["muon"] and scaled["muonh"] != pytest.approx(got["muonh"], rel=1e-3)


def test_one_muonh_step_keeps_the_norms(step5):
    u = ref.newton_schulz({b: step5.grad64[b].float() for b in O.BLOCKS})
    for eta in (0.01, 0.3, 1.0):
        after = O.weights_after_step(step5, u, eta, "muonh")
        for b in O.BLOCKS:
            assert float(after[b].double().norm()) == pytest.approx(float(step5.w[b].double().norm()), rel=1e-5)
            assert not torch.equal(after[b], step5.w[b])
    plain = O.weights_after_step(step5, u, 0.3, "muon")
    assert abs(float(plain["W2"].norm() / step5.w["W2"].norm()) - 1) > 1e-3
    assert "loss" not in vars(step5)            # the real loss is back


def test_grouped_sum_is_the_optimizers(step5):
    for beta in (0.0, 0.8, 0.95, 0.975):
        q = ref.momentum_weights(beta, 60)
        idx = torch.randint(O.N, (len(q), 64), generator=torch.Generator().manual_seed(3))
        got, want = O.grouped_sum(step5, idx, q, torch.float64), O.optimizer_gradient(step5, beta, idx)
        assert max(float((got[b] - want[b]).abs().max() / want[b].abs().max()) for b in O.BLOCKS) < 1e-6
        back = O.optimizer_gradient(step5, beta, idx.flip(0))
        if beta:                                # the order of the batches matters, so the test can fail
            assert max(float((got[b] - back[b]).abs().max() / want[b].abs().max()) for b in O.BLOCKS) > 1e-3


def test_averaged_gradient_is_the_references(step5):
    a = O.averaged_gradient(step5, 0.95, 20, 64, torch.Generator().manual_seed(1))
    b = step5.averaged_gradient(0.95, 20, 64, torch.Generator().manual_seed(1))
    assert all(torch.equal(a[k], b[k]) for k in O.BLOCKS)


class NoLoss(ref.Checkpoint):
    """The real gradients with a made-up progress, so that nothing is measured; keeps what progress() was given."""

    def __init__(self, ck):
        self.__dict__.update(ck.__dict__)
        self.seen = []

    def noise_free(self, method):
        return 0.05, 1.0

    def progress(self, u, eta, method):
        self.seen.append((float(u["W2"].sum()), eta, method))
        return 1.0


def test_meter_draws_the_same_for_both_methods(step5):
    got = {}
    for method in O.METHODS:
        ck = NoLoss(step5)
        raw, spectra = O.Meter(ck, 0, 5, 0.95, method, history=20)(32, O.REL_STEPS[method], 10, 0)
        assert raw.shape == (10, 5) and spectra["W2"].shape == (O.SPECTRUM_DRAWS, 256)
        assert np.allclose((spectra["W3"] ** 2).sum(1), 1, atol=1e-4)
        calls = ck.seen[1:]                     # the first is the check of the 100%
        assert [e for _, e, _ in calls[:5]] == [0.05 * k for k in O.REL_STEPS[method]]
        assert {m for _, _, m in calls} == {method}
        got[method] = [s for s, _, _ in calls[::5]]
    assert got["muon"] == got["muonh"] and len(set(got["muon"])) == 10


def test_meter_stops_when_the_100_percent_is_not_what_the_step_gives(step5):
    ck = NoLoss(step5)
    ck.noise_free = lambda method: (0.05, 1.2)
    with pytest.raises(O.Stopped, match="not what its step size"):
        O.Meter(ck, 0, 5, 0.95, "muon")


# ------------------------------------------------------------------------------ random numbers
def test_draw_seeds():
    base = (10, 15, 0.95, 128, 0)
    assert O.draw_seed(*base) == O.draw_seed(*base)
    want = np.random.SeedSequence([20261216, 10, 15, 950, 128, 0]).generate_state(1, np.uint64)[0]
    assert O.draw_seed(*base) == int(want)
    others = [(0, 15, 0.95, 128, 0), (10, 5, 0.95, 128, 0), (10, 15, 0.975, 128, 0), (10, 15, 0.95, 181, 0),
              (10, 15, 0.95, 128, 1)]
    assert len({O.draw_seed(*k) for k in [base] + others}) == 6
    torch.Generator().manual_seed(2 ** 64 - 1)  # torch takes the whole range


def test_resampling_numbers_differ_between_conditions():
    def first(*c, at=(128, 0)):
        return tuple(O.boot_rng(*c)(*at).integers(0, 10 ** 9, 3))
    base = (0, 5, 0.95, "muonh")
    assert first(*base) == first(*base)
    others = [first(10, 5, 0.95, "muonh"), first(0, 15, 0.95, "muonh"), first(0, 5, 0.9, "muonh"),
              first(0, 5, 0.95, "muon"), first(*base, at=(181, 0)), first(*base, at=(128, 1))]
    assert len({first(*base), *others}) == 7


# ------------------------------------------------------------------------------ shares, crossing, percentiles
def test_point_share_is_the_references():
    rng = np.random.default_rng(0)
    for method in O.METHODS:
        rel = O.REL_STEPS[method]
        raw = np.array([2 * k - k ** 2 for k in rel]) * 0.9 + rng.normal(0, 0.05, (192, 5))
        share, picks, ends = O.point_share(raw, rel, 1.1)
        half = np.arange(96)
        assert share == pytest.approx(ref.share_of_best(raw, rel, 1.1, half * 2, half * 2 + 1), rel=1e-9)
        assert not ends and all(rel[0] < p < rel[-1] for p in picks)


def test_boot_share_chooses_the_step_again():
    rng = np.random.default_rng(1)
    rel = O.REL_STEPS["muon"]
    raw = np.array([2 * k - k ** 2 for k in rel]) + rng.normal(0, 0.3, (192, 5))
    got = O.boot_share(raw, rel, 1.0, np.random.default_rng(7), boot=20)
    again, half = np.random.default_rng(7), 96
    even, odd = again.integers(0, half, (20, half)) * 2, again.integers(0, half, (20, half)) * 2 + 1
    assert got == pytest.approx([ref.share_of_best(raw, rel, 1.0, e, o) for e, o in zip(even, odd)], rel=1e-9)


def test_ends_of_the_step_size_range():
    rel = O.REL_STEPS["muonh"]
    for top, want in ((0.3, {"low"}), (3.0, {"high"}), (1.0, set())):
        raw = np.tile([2 * k * top - k ** 2 for k in rel], (4, 1))
        assert O.point_share(raw, rel, 1.0)[2] == want


def test_crossing():
    b = [64, 91, 128, 256]
    assert O.crossing(b, [0.8, 0.85, 0.95, 0.97]) == pytest.approx(math.exp((math.log(91) + math.log(128)) / 2))
    assert O.crossing(b, [0.8, 0.85, 0.95, 0.97]) == pytest.approx(ref.crossing(b, [0.8, 0.85, 0.95, 0.97]))
    assert O.crossing(b, [0.9, 0.85, 0.95, 0.97]) == 0.0
    assert O.crossing(b, [0.8, 0.85, 0.86, 0.89]) == math.inf
    assert O.crossing(b, [0.8, 0.9, 0.85, 0.95]) == pytest.approx(91)  # two crossings: the smaller batch
    assert list(O.crossing(b, np.array([[0.95] * 4, [0.1] * 4]))) == [0.0, math.inf]


def test_percentile_with_infinities():
    rng = np.random.default_rng(0)
    v = rng.normal(5, 1, 500)
    for q in (2.5, 50, 97.5):
        assert O.percentile(v, q) == pytest.approx(np.percentile(v, q), rel=1e-12)
    for count in (12, 13):                      # 2.4% of 500, which a condition may keep, and 2.6%
        w = v.copy()
        w[:count] = math.inf
        assert math.isinf(O.percentile(w, 97.5)) == (count == 13)
    w = v.copy()
    w[:12] = 0
    assert O.percentile(w, 2.5) == pytest.approx(np.percentile(w, 2.5)) and O.percentile(w, 2.5) > 1
    assert O.percentile([math.inf] * 500, 97.5) == math.inf
    assert O.percentile([0.0] * 250 + [math.inf] * 250, 2.5) == 0
    assert O.half_width((100, 121)) == pytest.approx(0.1) and O.half_width((0.0, 5)) == math.inf
    assert O.half_width((5, math.inf)) == math.inf


# ------------------------------------------------------------------------------ the search on made-up curves
class Fake:
    """Progress of a made-up one-step problem whose share of the best is 90% at the batch `answer`: the best step size
    is top * s and the share s^2, with s = 1 / (1 + c answer / batch). noise: the spread of one draw's progress."""

    def __init__(self, answer, noise=0.05, top=1.0, key=0, best=0.35):
        self.answer, self.noise, self.top, self.key, self.best, self.calls = answer, noise, top, key, best, []
        self.eta_inf = 0.05

    def share(self, batch):
        return (1 / (1 + (1 / math.sqrt(0.9) - 1) * self.answer / batch)) ** 2

    def __call__(self, batch, rel, draws, retry):
        self.calls.append((batch, draws, retry))
        rng = np.random.default_rng([self.key, batch, retry, draws])
        s, k = math.sqrt(self.share(batch)), np.array(rel) / self.top
        curve = 2 * k * s - k ** 2
        return self.best * (curve + rng.normal(0, self.noise, (draws, 1)) * k), {
            b: np.ones((2, 3), dtype=np.float32) for b in O.BLOCKS}


def rng_of(key=0):
    return lambda batch, retry: np.random.default_rng([99, key, batch, retry])


def search(answer, method="muonh", **kw):
    f = Fake(answer, **kw)
    s = O.Search(f, f.best, O.REL_STEPS[method], rng_of())
    return f, s


@pytest.mark.parametrize("answer", [4.2, 22, 100, 127, 129, 140, 180, 182, 250, 257, 600, 2400, 11000])
def test_the_search_finds_the_answer(answer):
    f, s = search(answer, noise=0.002)
    r, boot = s.run()
    assert r["measured"] == pytest.approx(answer, rel=0.02)
    lo, hi = r["between"]
    assert lo <= r["measured"] <= hi and hi / lo < 1.6 and len(boot) == 500 and r["inside"]
    assert f.calls[0] == (128, 192, 0)
    first = [b for b, _, _ in f.calls]
    if answer > 128:                            # up by doubling, then one point between
        n = next(i for i, b in enumerate(first) if b >= answer)
        assert first[:n + 1] == [128 * 2 ** i for i in range(n + 1)]
        assert first[n + 1] == round(128 * 2 ** (n - 0.5))
    else:
        assert first[1] == 64


def test_the_ladder_and_the_point_between():
    f, s = search(600, noise=0.002)
    s.run()
    assert [b for b, _, _ in f.calls] == [128, 256, 512, 1024, 724]
    f, s = search(22, noise=0.002)
    s.run()
    assert [b for b, _, _ in f.calls] == [128, 64, 32, 16, 23]


@pytest.mark.parametrize("answer,side", [(0.9, "asked for batch 1"), (60000, "asked for batch 32768")])
def test_outside_the_range_of_batches(answer, side):
    f, s = search(answer, noise=0.002)
    with pytest.raises(O.Stopped, match=side):
        s.run()
    assert {b for b, _, _ in f.calls} <= {2 ** i for i in range(1, 15)}


@pytest.mark.parametrize("top,end,shifts", [(1.7, "high", 1), (0.55, "low", 1), (2.02, "high", 2)])
def test_the_step_size_range_is_shifted(top, end, shifts):
    f, s = search(600, noise=0.002, top=top)
    r, _ = s.run()
    assert r["measured"] == pytest.approx(600, rel=0.02) and r["inside"] and r["between"] == [512, 724]
    for batch in r["between"]:
        mine = [a for a in s.attempts if a["batch"] == batch]
        assert [a["retry"] for a in mine] == list(range(shifts + 1))
        assert mine[-1]["rel"] == pytest.approx([k * O.SHIFT[end] ** shifts for k in O.REL_STEPS["muonh"]])
        assert all(a["reason"] == f"range {end}" for a in mine[1:])
    assert len(r["repeats"]) >= 2 * shifts


def test_the_step_size_stays_at_the_end():
    f, s = search(600, noise=0.002, top=9)
    s.add(O.K_START, 192, "start")
    for k in (16, 18, 20, 19):                  # the shares of a range far from the best step size are no guide
        s.add(k, 192, "double")
    for a in s.attempts:
        a["share"] = 0.8 if a["batch"] < 700 else 0.95
    read = s.read

    def steady(a):
        read(a)
        a["share"] = 0.8 if a["batch"] < 700 else 0.95
        return a
    s.read = steady
    with pytest.raises(O.Stopped, match="after 3 shifts"):
        s.settle(192)
    assert max(a["retry"] for a in s.attempts) == 3


def test_resamples_that_do_not_cross_ask_for_an_outer_point():
    f, s = search(250, noise=0.05, key=3)
    r, boot = s.run()
    assert r["outer_points"] >= 1 and 362 in r["batches"]
    assert (r["resamples_below"] + r["resamples_above"]) / 500 <= 0.025
    assert 0 < r["ci"][0] < r["measured"] < r["ci"][1] < math.inf


def test_not_crossed_after_three_outer_points():
    class Flat(Fake):
        def share(self, batch):
            return 0.8 if batch <= 181 else 0.901
    f = Flat(0, noise=0.2)
    s = O.Search(f, f.best, O.REL_STEPS["muonh"], rng_of())
    with pytest.raises(O.Stopped, match="do not cross 90%|not crossed inside"):
        s.run()
    assert s.outer <= O.MAX_OUTER


def test_nan_stops_and_is_kept():
    f, s = search(600)
    real = f.__call__

    def broken(batch, rel, draws, retry):
        raw, extra = real(batch, rel, draws, retry)
        if batch == 512:
            raw[3, 2] = math.nan
        return raw, extra
    s.measure = broken
    with pytest.raises(O.Stopped, match="batch 512 is NaN"):
        s.run()
    assert int(s.arrays()["bad_batch"]) == 512 and np.isnan(s.arrays()["bad_raw"]).sum() == 1


def test_redo_measures_every_batch_again_with_384_draws():
    f, s = search(600, noise=0.1)
    before, _ = s.run()
    n = len(f.calls)
    after, _ = s.redo()
    assert f.calls[n:n + len(before["batches"])] == [(b, 384, 1) for b in before["batches"]]
    assert after["redone"] and not before["redone"] and set(after["draws"]) == {384}
    assert after["half_width"] < before["half_width"]


def test_a_search_read_back_is_the_same(tmp_path):
    f, s = search(250, noise=0.05, key=3)
    r, boot = s.run()
    R.write_npz(tmp_path / "x.npz", s.arrays())
    with np.load(tmp_path / "x.npz") as z:
        t = O.Search.load(z, f, rng_of())
    r2, boot2 = t.result()
    assert r2 == r and np.array_equal(boot, boot2)
    assert s.redo()[0] == t.redo()[0]


# ------------------------------------------------------------------------------ the judgements
EST = np.array(json.loads((EXP / "reference/estimates_2026-12-16.json").read_text())["estimate_with_kappa"]["muonh"]["0"]
               * 3) * np.repeat([1, 1.1, 0.9], 6)
STEPS18, NAMES = list(O.STEPS) * 3, [f"seed {s} step {t}" for s in O.SEEDS for t in O.STEPS]


def judged(x, noise=0.04, est=None, boot=None, key=0):
    """The judgement of x = measured / EST, with resamples of `noise` around it."""
    m = np.asarray(x) * EST
    boot = m * np.exp(np.random.default_rng(key).normal(0, noise, (500, 18))) if boot is None else boot
    return J.judge(m, boot, est or {"muonh": EST}, m / 2, m * 2, STEPS18, NAMES)


def test_constant_undecided_not_constant():
    level = np.linspace(-1, 1, 18)
    a = judged(0.9 * np.exp(level * math.log(1.15) / 2))["formulas"]["muonh"]
    assert a["main"]["verdict"] == "一定" and a["main"]["max_over_min"] == pytest.approx(1.15)
    two = np.full(18, 0.9)
    two[[4, 11]] = 0.9 / math.sqrt(1.44), 0.9 * math.sqrt(1.44)
    b = judged(two, noise=0.03)["formulas"]["muonh"]
    assert b["main"]["verdict"] == "決まらない" and b["main"]["ci"][0] <= 1.4 < b["main"]["max_over_min"]
    c = judged(0.9 * np.exp(level * math.log(2.0) / 2))["formulas"]["muonh"]
    assert c["main"]["verdict"] == "一定でない" and c["main"]["ci"][0] > 1.4


def test_one_point_and_step0():
    x = np.full(18, 0.9)
    x[7] *= 2
    r = judged(x, noise=0.01)["formulas"]["muonh"]
    assert r["main"]["verdict"] == "一定でない" and r["changed_by"] == ["seed 10 step 5"]
    assert r["without_step0"]["verdict"] == "一定でない"
    x = np.where(np.array(STEPS18) == 0, 2.0, 0.9)
    r = judged(x, noise=0.01)["formulas"]["muonh"]
    assert r["main"]["verdict"] == "一定でない" and r["without_step0"]["verdict"] == "一定" and r["changed_by"] == []


def test_best_formula_and_slope():
    level = np.tile(np.linspace(-1, 1, 6), 3)
    r = judged(np.full(18, 0.9), est={"muonh": EST, "muon": EST * np.exp(0.3 * level), "euclidean": EST ** 0.5})
    assert r["best_fit"]["formula"] == "muonh" and r["best_fit"]["second"] == "muon"
    assert not r["best_fit"]["about_the_same"] and r["best_fit"]["difference_ci"][0] > 0
    f = r["formulas"]
    assert f["muonh"]["slope"] == pytest.approx(1) and f["euclidean"]["slope"] == pytest.approx(2)
    assert f["muonh"]["slope_ci"][0] < 1 < f["muonh"]["slope_ci"][1]
    assert f["muon"]["sd_ln_x"] == pytest.approx(np.std(0.3 * level, ddof=1))
    r = judged(np.exp(np.random.default_rng(0).normal(0, 0.1, 18)), est={"muonh": EST, "muon": EST * 1.5})
    assert r["best_fit"]["about_the_same"] and r["best_fit"]["difference"] == pytest.approx(0, abs=1e-9)


def test_detail_7_replaces_only_in_the_standard_deviation_and_the_slope():
    m = 0.9 * EST
    boot = m * np.exp(np.random.default_rng(0).normal(0, 0.02, (500, 18)))
    boot[:10, 3], boot[8:14, 5] = math.inf, 0.0  # 14 resamples, two of them with both
    r = judged(np.full(18, 0.9), boot=boot, est={"muonh": EST, "muon": EST * np.exp(np.linspace(0, 1, 18))})
    assert r["replaced"] == 14 and r["replaced_share"] == 0.028 and r["replaced_flag"]
    assert all(math.isfinite(v) for v in r["best_fit"]["difference_ci"] + r["formulas"]["muonh"]["slope_ci"])
    assert r["formulas"]["muonh"]["main"]["ci"][1] == math.inf  # the main judgement keeps infinity
    assert r["formulas"]["muonh"]["main"]["verdict"] == "一定" and r["formulas"]["muonh"]["sd_ln_x"] < 1e-12
    finite, count = J.replaced(boot, m / 2, m * 2)
    assert finite[0, 3] == m[3] * 2 and finite[13, 5] == m[5] / 2 and count == 14
    boot[:] = m
    boot[:12, 3] = math.inf
    assert not judged(np.full(18, 0.9), boot=boot)["replaced_flag"]  # 2.4%


SEEDS18 = np.repeat(O.SEEDS, 6)
APART = np.repeat([0.95, 1.99, 2.73], 6)        # every seed at its own level, as measurement 1 found


def within(x, noise=0.02, est=None, boot=None):
    """Side result 5 of x = measured / EST, with resamples of `noise` around it."""
    m = np.asarray(x) * EST
    boot = m * np.exp(np.random.default_rng(0).normal(0, noise, (500, 18))) if boot is None else boot
    return A.within_seed(m, boot, est or {"muonh": EST, "muon": EST * np.exp(np.linspace(0, 1, 18))}, m / 2, m * 2,
                         SEEDS18)


def test_side_5_judges_every_seed_by_itself():
    assert judged(APART)["formulas"]["muonh"]["main"]["verdict"] == "一定でない"
    r = within(APART)["formulas"]["muonh"]
    assert [r["seeds"][str(s)]["verdict"] for s in O.SEEDS] == ["一定"] * 3
    assert all(r["seeds"][str(s)]["max_over_min"] == pytest.approx(1) for s in O.SEEDS)
    assert r["sentence"] == "1つの学習の中では、xは1.4倍の幅で同じだった" and r["residual_sd"] == pytest.approx(0, abs=1e-9)

    unsure, changed = APART.copy(), APART.copy()
    unsure[8] *= 1.42                           # seed 10 only: above 1.4, the interval reaches below it
    changed[14] *= 2                            # seed 20 only
    r = within(unsure)["formulas"]["muonh"]
    assert [r["seeds"][str(s)]["verdict"] for s in O.SEEDS] == ["一定", "決まらない", "一定"]
    assert r["seeds"]["10"]["max_over_min"] == pytest.approx(1.42) and r["sentence"] == "決まらない"
    r = within(changed)["formulas"]["muonh"]
    assert [r["seeds"][str(s)]["verdict"] for s in O.SEEDS] == ["一定", "一定", "一定でない"]
    assert r["seeds"]["20"]["ci"][0] > 1.4 and r["sentence"] == "1つの学習の中でも、xは変わった"
    both = np.where(np.arange(18) == 8, unsure, changed)
    assert within(both)["formulas"]["muonh"]["sentence"] == "1つの学習の中でも、xは変わった"  # one is enough


def test_side_5_sentences_are_those_of_the_preregistration():
    text = (EXP / "todo/todo1.md").read_text()
    assert list(A.WITHIN) == ["一定", "一定でない", "決まらない"] and all(f"「{s}」と書く" in text for s in A.WITHIN.values())


def test_side_5_standard_deviation():
    ln = np.array([0.1, -0.1, 0, 0, 0, 0] + [0.2, 0, 0, 0, 0, -0.2] + [0.3, 0.3, 0.3, -0.3, -0.3, -0.3])
    want = math.sqrt((0.02 + 0.08 + 0.54) / 15)
    assert A.residual_sd(APART * np.exp(ln), SEEDS18) == pytest.approx(want)
    other = np.tile([0.5, -0.5, 0, 0, 0, 0], 3)  # muon: ln x is ln - other around the level of the seed
    r = within(APART * np.exp(ln), est={"muonh": EST, "muon": EST * np.exp(other), "euclidean": EST * 7})
    f = r["formulas"]
    assert r["degrees_of_freedom"] == 15 and f["muonh"]["residual_sd"] == pytest.approx(want)
    assert f["muon"]["residual_sd"] == pytest.approx(math.sqrt(((ln - other) ** 2).sum() / 15))
    assert {r["best_fit"]["formula"], r["best_fit"]["second"]} == {"muonh", "euclidean"}  # a constant factor: no change
    assert r["best_fit"]["about_the_same"] and r["best_fit"]["difference"] == pytest.approx(0, abs=1e-9)
    r = within(APART * np.exp(ln), est={"muon": EST * np.exp(other), "muonh": EST})["best_fit"]
    assert (r["formula"], r["second"]) == ("muonh", "muon") and not r["about_the_same"]
    assert r["difference"] == pytest.approx(math.sqrt(((ln - other) ** 2).sum() / 15) - want)
    assert 0 < r["difference_ci"][0] < r["difference"] < r["difference_ci"][1]


def test_side_5_replaces_only_in_the_standard_deviation():
    m = APART * EST
    boot = m * np.exp(np.random.default_rng(0).normal(0, 0.02, (500, 18)))
    boot[:14, 8], boot[10:20, 3] = math.inf, 0.0  # seed 10 step 15 and seed 0 step 40: 20 resamples
    r = within(APART, boot=boot)
    seeds = r["formulas"]["muonh"]["seeds"]
    assert seeds["10"]["ci"][1] == math.inf and math.isfinite(seeds["20"]["ci"][1])
    assert seeds["10"]["verdict"] == "一定" and r["replaced"] == 20 and r["replaced_share"] == 0.04 and r["replaced_flag"]
    by_hand = boot.copy()
    by_hand[:14, 8], by_hand[10:20, 3] = m[8] * 2, m[3] / 2
    assert r["best_fit"]["difference_ci"] == within(APART, boot=by_hand)["best_fit"]["difference_ci"]
    assert all(math.isfinite(v) for v in r["best_fit"]["difference_ci"])


def test_figure_c_has_a_line_per_seed_and_axes_of_one_ratio():
    want = json.loads((EXP / "reference/estimates_2026-12-16.json").read_text())["estimate_with_kappa"]
    x = {(s, t, f): APART[i * 6] * want["muonh"][str(s)][k] / want[f][str(s)][k]
         for i, s in enumerate(O.SEEDS) for k, t in enumerate(O.STEPS) for f in O.FORMULAS}
    points = [dict(method=m, seed=s, step=t, x={f: x[s, t, f] * (1 if m == "muonh" else 50) for f in O.FORMULAS})
              for m in ("muon", "muonh") for s in O.SEEDS for t in O.STEPS]  # drawn in reverse: MuonH, then Muon
    fig = F.figure_c(F.plt(), dict(main=points[::-1]))
    ratios = []
    for ax, f in zip(fig.axes, O.FORMULAS):
        lines = {h.get_label(): h for h in ax.get_lines() if h.get_label().startswith("Seed")}
        assert list(lines) == ["Seed 0", "Seed 10", "Seed 20"]
        for s in O.SEEDS:
            assert list(lines[f"Seed {s}"].get_ydata()) == [x[s, t, f] for t in O.STEPS]
        for look in (lambda h: h.get_color(), lambda h: h.get_marker(), lambda h: str(h._dash_pattern)):
            assert len({look(h) for h in lines.values()}) == 3
        bottom, top = ax.get_ylim()
        assert ax.get_yscale() == "log" and all(bottom < x[s, t, f] < top for s in O.SEEDS for t in O.STEPS)
        ratios.append(top / bottom)
    assert ratios == pytest.approx([ratios[0]] * 3)
    assert len(fig.axes) == 3 and any("One step" in t.get_text() for t in fig.texts)
    F.plt().close(fig)


def test_the_supplement_has_a_line_per_seed_as_figure_c():
    made = {s: [x * (1 + 0.01 * i) for i in range(5)] for s, x in zip(O.SEEDS, (0.95, 1.99, 2.73))}
    points = [dict(method="muonh", seed=s, beta=b, estimate={f: 100.0 for f in O.FORMULAS},
                   x={"muonh": made[s][i], "muon": 9.0, "euclidean": 9.0},
                   result=dict(measured=100 * made[s][i], ci=[95 * made[s][i], 105 * made[s][i]]))
              for s in O.SEEDS for i, b in enumerate(O.BETAS)]
    fig = F.figure_s(F.plt(), dict(check=points[::-1]))
    right = fig.axes[3]
    lines = {h.get_label(): h for h in right.get_lines()}
    assert list(lines) == ["Seed 0", "Seed 10", "Seed 20", "Measured = estimate"]  # and no line of the mean
    for s in O.SEEDS:
        h = lines[f"Seed {s}"]
        assert list(h.get_ydata()) == made[s] and (h.get_color(), h.get_marker()) == F.SEED_STYLE[s][:2]
    assert 3 in right.get_yticks() and right.get_ylim()[0] < 0.95 and right.get_ylim()[1] > 3
    named = [t.get_text() for g in fig.legends for t in g.get_texts()]
    assert sorted(named) == sorted([*lines, "Measured, with its 95% interval", "Estimate, MuonH formula"])
    F.plt().close(fig)


def test_the_two_formulas_apart():
    want = json.loads((EXP / "reference/estimates_2026-12-16.json").read_text())["estimate_with_kappa"]
    e = {f: [v for s in O.SEEDS for v in want[f][str(s)]] for f in O.FORMULAS}
    a = J.apart(e["muonh"], e["muon"], NAMES, A.FRAGILE_POINT)
    assert a["change"] == pytest.approx(2.02, abs=0.01) and a["change_without"] == pytest.approx(1.71, abs=0.01)
    assert a["largest_ratio_at"] == A.FRAGILE_POINT and not a["cannot_tell_apart"]
    assert J.apart([1, 1.9], [1, 1], ["a", "b"], "z")["cannot_tell_apart"]


def test_criteria_6_to_8():
    assert J.criterion6({0: [1, 1.25], 10: [2, 2.1]})["ok"] and not J.criterion6({0: [1, 1.26], 10: [2, 2.1]})["ok"]
    good = dict(measured=100.0, inside=True, half_width=0.1, redone=False)
    assert J.criterion7({"a": good})["ok"] and J.criterion8({"a": good})["ok"]
    assert not J.criterion7({"a": dict(good, inside=False)})["ok"]
    assert not J.criterion7({"a": dict(good, measured=math.inf)})["ok"]
    wide = J.criterion8({"a": good, "b": dict(good, half_width=0.12, redone=True)})
    assert not wide["ok"] and wide["not_met"] == {"b": 0.12} and wide["redone"] == ["b"]


# ------------------------------------------------------------------------------ the commands, in a temporary tree
TRUE_X = 0.92


class FakeWeights:
    """Stands in for R.Weights: every condition answers TRUE_X times its estimate. hook(condition) may raise or change
    the made-up meter."""
    hook = staticmethod(lambda seed, step, beta, method, fake: fake)

    def __init__(self, place):
        want = json.loads((EXP / "reference/estimates_2026-12-16.json").read_text())
        self.e = {(s, t, f): want["estimate_with_kappa"][f][str(s)][i] / want["kappa"]
                  for s in O.SEEDS for i, t in enumerate(O.STEPS) for f in O.FORMULAS}

    def facts(self, seed, step):
        return dict(checkpoint="fake", checkpoint_sha256="0", loss=2.0,
                    estimates_without_kappa={f: self.e[seed, step, f] for f in O.FORMULAS}), {
                        b: np.ones(3) for b in O.BLOCKS}

    def meter(self, seed, step, beta, method):
        answer = TRUE_X * ref.kappa(beta, O.HISTORY) * self.e[seed, step, "muonh"]
        key = O.draw_seed(seed, step, beta, 0, 0) % 2 ** 32
        return self.hook(seed, step, beta, method, Fake(answer, noise=0.04, key=key))


def run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A git tree of its own with made-up checkpoints; the registered versions are those of this interpreter."""
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copy(REPO / ".gitignore", repo)
    run("git", "init", "-q", cwd=repo)
    run("git", "add", ".gitignore", cwd=repo)
    run("git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=/dev/null", "commit",
        "-qm", "start", cwd=repo)
    p = R.Place.of(repo)
    p.checkpoints.mkdir(parents=True)
    (p.checkpoints / "a.npz").write_bytes(b"weights")
    R.write_json(p.checkpoints / "manifest.json", dict(
        files={"a.npz": dict(sha256=R.sha256(p.checkpoints / "a.npz"), loss=1.0)},
        data_sha256={str(s): "0" for s in O.SEEDS}, made_at="now"))
    monkeypatch.setattr(R, "REGISTERED", {k: v.split("+")[0] for k, v in R.versions().items()})
    monkeypatch.setitem(R.COMMANDS, "check", lambda q: R.run_part(q, "check", FakeWeights))
    monkeypatch.setitem(R.COMMANDS, "main", lambda q: R.run_part(q, "main", FakeWeights))
    monkeypatch.setitem(R.COMMANDS, "precheck", lambda q: R.cmd_precheck(q, passing_items))
    threads = torch.get_num_threads()
    yield p
    torch.set_num_threads(threads)


def items(ok_until=5):
    def of(_place):
        for n in range(1, 6):
            yield n, n <= ok_until, {1: dict(last_line="ALL OK"), 2: {}, 3: dict(
                estimates=54, largest_gap=0.0, largest_gap_at="x"), 4: dict(largest_relative_change=0.0),
                5: dict(largest_gap_double=0.0)}[n]
    return of


passing_items = items()


def trial_dirs(p):
    return sorted(d.name for d in p.logs.glob("exp05-todo1-*"))


def test_check_needs_a_precheck(place, capsys):
    assert R.main(["check"], place) == 2
    assert "precheck" in capsys.readouterr().err and trial_dirs(place) == []
    assert R.cmd_precheck(place, items(ok_until=3)) == 1
    last = R.read_json(sorted((place.logs / "precheck").glob("*.json"))[-1])
    assert not last["passed"] and list(last["criteria"]) == ["1", "2", "3", "4"]  # stopped at the failure
    assert R.main(["check"], place) == 2
    assert "did not pass" in capsys.readouterr().err and trial_dirs(place) == []


def test_a_precheck_of_other_code_or_checkpoints_does_not_count(place, monkeypatch, capsys):
    assert R.main(["precheck"], place) == 0
    with monkeypatch.context() as m:
        m.setattr(R, "code_shas", lambda names=R.CODE_FILES: {n: "other" for n in names})
        assert R.main(["check"], place) == 2
    R.write_json(place.checkpoints / "manifest.json",
                 dict(R.read_json(place.checkpoints / "manifest.json"), made_at="later"))
    assert R.main(["check"], place) == 2 and trial_dirs(place) == []


def test_main_needs_check(place, capsys):
    assert R.main(["precheck"], place) == 0
    assert R.main(["main"], place) == 2
    assert "`check` is not complete" in capsys.readouterr().err and trial_dirs(place) == []


def test_uncommitted_changes_refuse_check(place, capsys):
    assert R.main(["precheck"], place) == 0
    (place.repo / "new.txt").write_text("x")
    assert R.main(["check"], place) == 2
    assert "uncommitted changes: ['new.txt']" in capsys.readouterr().err
    (place.repo / "new.txt").unlink()
    (place.repo / ".gitignore").write_text("logs/\ncheckpoints/\n#\n")
    assert R.main(["check"], place) == 2 and trial_dirs(place) == []
    run("git", "checkout", "-q", ".gitignore", cwd=place.repo)
    (place.repo / "Claude outputs" / "a b").mkdir(parents=True)
    (place.repo / "Claude outputs" / "a b" / "c d.md").write_text("x")
    assert R.uncommitted(place) == []


def test_other_versions_refuse(place, monkeypatch, capsys):
    assert R.main(["precheck"], place) == 0
    monkeypatch.setitem(R.REGISTERED, "torch", "2.13.9")
    assert R.main(["check"], place) == 2
    assert "registered 2.13.9" in capsys.readouterr().err and trial_dirs(place) == []


def test_changed_checkpoints_refuse(place, capsys):
    (place.checkpoints / "a.npz").write_bytes(b"other")
    for c in ("precheck", "checkpoints"):
        assert R.main([c], place) == 2
        assert "changed since they were made" in capsys.readouterr().err


def test_checkpoints_are_made_once_and_read_back(place, seed0, capsys):
    """The real checkpoints and the real way from them to a condition's record; only the progress is made up."""
    shutil.rmtree(place.checkpoints)
    assert R.main(["checkpoints"], place) == 0 and "made 18 checkpoints" in capsys.readouterr().out
    before = {f.name: (R.sha256(f), f.stat().st_mtime_ns) for f in place.checkpoints.iterdir()}
    assert len(before) == 19
    assert R.main(["checkpoints"], place) == 0 and "nothing was made" in capsys.readouterr().out
    assert before == {f.name: (R.sha256(f), f.stat().st_mtime_ns) for f in place.checkpoints.iterdir()}

    class MadeUp(R.Weights):
        def meter(self, seed, step, beta, method):
            ck = NoLoss(self(seed, step))
            ck.progress = lambda u, eta, method: 1 - (eta / 0.05 - 1) ** 2
            return O.Meter(ck, seed, step, beta, method, history=5)
    w = MadeUp(place)
    assert all(torch.equal(w(0, 40).w[b], seed0[2][40][b]) for b in O.BLOCKS)
    with pytest.raises(O.Stopped, match="asked for batch 1,"):  # the made-up share is 1 at every batch
        R.measure_condition(place, "check", 0, (5, 0.95, "muonh"), w, box := [])
    assert [a["batch"] for a in box[0].attempts] == [128, 64, 32, 16, 8, 4, 2]
    facts, grad = w.facts(0, 5)
    assert facts["loss"] == pytest.approx(2.248, abs=1e-3) and json.dumps(facts) and len(grad["W2"]) == 256
    path = place.checkpoints / R.checkpoint_name(0, 5)
    path.write_bytes(path.read_bytes() + b" ")
    assert R.main(["checkpoints"], place) == 2


def test_two_commands_at_once(place, capsys):
    with R.one_at_a_time(place):
        assert R.main(["precheck"], place) == 2
    assert "another command" in capsys.readouterr().err


def wide(seed, step, beta, method, fake):
    """Two conditions of main are too noisy for 192 draws; one of them is MuonH at step 5, taken from check."""
    if (seed, step, beta, method) in ((10, 40, 0.95, "muon"), (20, 5, 0.95, "muonh")):
        fake.noise = 0.11
    return fake


@pytest.fixture
def finished(place, monkeypatch, capsys):
    """precheck, check and main have run: (the tree, their exit codes, what they printed)."""
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(wide))
    codes = [R.main([c], place) for c in ("precheck", "check", "main")]
    return place, codes, capsys.readouterr().out


def test_the_whole_way(finished, capsys, monkeypatch):
    place, codes, out = finished
    assert codes == [0, 0, 0], out
    assert trial_dirs(place) == sorted(f"exp05-todo1-{p}_s{s}_a1" for p in R.PARTS for s in O.SEEDS)
    assert "[15/15]" in out and "[36/36]" in out and "criterion 6: pass" in out and "criterion 8: pass" in out

    led = R.read_json(place.logs / "exp05-todo1-main_s10_a1" / "ledger.json")
    assert led["status"] == "complete" and led["experiment"] == "exp05" and led["method"] == "muonh_muon_mlp"
    assert led["role"] == "main" and led["sessions"][0]["ended_at"] and len(led["conditions"]) == 12
    for k in ("commit", "preregistration_sha256", "code_sha256", "versions", "machine", "started_at", "ended_at"):
        assert led[k], k
    assert led["preregistration_sha256"] == R.sha256(EXP / "todo/todo1.md") and led["machine"]["threads"] == R.THREADS
    assert all(c["seconds"] >= 0 for c in led["conditions"].values())
    redone = [r for r in led["repeats"] if r["reason"] == "384 draws"]
    assert {r["condition"] for r in redone} == {"step040_b0950_muon"} and {r["draws"] for r in redone} == {384}

    main20 = R.load_conditions(place.logs / "exp05-todo1-main_s20_a1", "main")["step005_b0950_muonh"]
    check20 = R.load_conditions(place.logs / "exp05-todo1-check_s20_a1", "check")["step005_b0950_muonh"]
    assert main20["from_run"] == "exp05-todo1-check_s20_a1" and main20["result"]["redone"]
    assert main20["result"]["with_192_draws"]["measured"] == check20["result"]["measured"]
    assert check20["result"]["half_width"] > 0.1 >= main20["result"]["half_width"]
    main0 = R.load_conditions(place.logs / "exp05-todo1-main_s0_a1", "main")["step005_b0950_muonh"]
    check0 = R.load_conditions(place.logs / "exp05-todo1-check_s0_a1", "check")["step005_b0950_muonh"]
    assert main0["result"] == check0["result"]

    assert R.uncommitted(place) == []           # check and main write nothing into the tree
    assert R.main(["analyze"], place) == 0
    res = R.read_json(place.results / "todo1_analysis.json")
    j = res["judged_on_muonh"]
    assert j["points"] == 18 and j["formulas"]["muonh"]["main"]["verdict"] == "一定"
    assert j["formulas"]["euclidean"]["main"]["verdict"] == "一定でない" and j["best_fit"]["formula"] == "muonh"
    assert j["formulas"]["muonh"]["geometric_mean_x"] == pytest.approx(TRUE_X, rel=0.03)
    assert len(res["main"]) == 36 and len(res["check"]) == 15
    for key, level in (("side5_on_muonh", "muonh"), ("side5_reference_on_muon", "muonh")):  # both answer TRUE_X
        side = res[key]
        assert side["formulas"][level]["sentence"] == "1つの学習の中では、xは1.4倍の幅で同じだった"
        assert side["formulas"]["euclidean"]["sentence"] == "1つの学習の中でも、xは変わった"
        assert side["best_fit"]["formula"] == level and side["degrees_of_freedom"] == 15
    of = [p for p in res["main"] if p["method"] == "muonh" and p["seed"] == 10]
    xs = [p["x"]["muon"] for p in of]
    assert len(xs) == 6 and res["side5_on_muonh"]["formulas"]["muon"]["seeds"]["10"]["max_over_min"] == pytest.approx(
        max(xs) / min(xs))
    assert res["side5_on_muonh"] != res["side5_reference_on_muon"]
    assert res["pass_criteria"] == {str(n): True for n in range(1, 9)}
    p0 = res["main"][0]
    assert p0["x_without_kappa"]["muonh"] == pytest.approx(p0["x"]["muonh"] * p0["kappa"])
    text = (place.results / "todo1_tables.md").read_text()
    assert "## 副5：seedごとに分けた判定（MuonHの実測）" in text and "## 参考：副5を、Muonの実測で" in text
    assert "## 判定（MuonHの実測、18点）" in text and text.count("\n| 10 | 40 |") == 2 and "nan" not in text

    assert R.main(["figures"], place) == 0      # 1 if any text overlaps
    names = {f"{n}.{e}" for n in ("todo1_fig_a_cbs", "todo1_fig_b_x", "todo1_fig_c_x_by_seed", "todo1_fig_s_beta")
             for e in ("png", "pdf")}
    assert {f.name for f in place.figures.iterdir()} == names

    sent = fake_wandb(monkeypatch)
    assert R.main(["upload"], place) == 0
    assert [s.kw["id"] for s in sent] == [f"exp05-todo1-{p}_s{s}_a1" for p in R.PARTS for s in O.SEEDS]
    one = sent[3]
    assert one.kw["entity"] == "hasegawa01-allegheny-college" and one.kw["project"] == "soap-cbs"
    assert one.kw["group"] == "exp05-todo1" and one.kw["job_type"] == "main" and one.kw["name"] == one.kw["id"]
    assert one.kw["resume"] == "never" and len(one.rows) == 12 and one.files == ["ledger.json", "conditions", "raw"]
    assert R.main(["upload"], place) == 0 and len(sent) == 6  # not sent twice


def test_raw_values_changed_afterwards(finished, capsys):
    place, _, _ = finished
    raw = place.logs / "exp05-todo1-main_s0_a1" / "raw" / "step000_b0950_muon.npz"
    raw.write_bytes(raw.read_bytes() + b" ")
    assert R.main(["analyze"], place) == 2 and not place.results.exists()


def fake_wandb(monkeypatch, fail=()):
    sent = []

    class Run:
        step, url = 0, "https://wandb.invalid/run"

        def __init__(self, **kw):
            self.kw, self.rows, self.files, self.summary = kw, [], [], {}
            sent.append(self)

        def log(self, row, step):
            if "log" in fail:
                raise RuntimeError("no network")
            self.rows.append(row)

        def log_artifact(self, art):
            self.files = art.names

        def finish(self):
            pass

    class Artifact:
        def __init__(self, name, type):
            self.names = []

        def add_file(self, path):
            self.names.append(Path(path).name)

        def add_dir(self, path, name):
            self.names.append(name)

    def init(**kw):
        if "init" in fail:
            raise RuntimeError("the id exists")
        return Run(**kw)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=init, Artifact=Artifact))
    return sent


def test_interrupted_check_goes_on(place, monkeypatch, capsys):
    assert R.main(["precheck"], place) == 0
    assert R.main(["check"], place) == 0
    want = {s: R.load_conditions(place.logs / f"exp05-todo1-check_s{s}_a1", "check") for s in O.SEEDS}
    for d in place.logs.glob("exp05-todo1-*"):
        shutil.rmtree(d)

    def stop_here(seed, step, beta, method, fake):
        if (seed, beta) == (10, 0.9):
            raise KeyboardInterrupt
        return fake
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(stop_here))
    assert R.main(["check"], place) == 130
    led = R.read_json(place.logs / "exp05-todo1-check_s10_a1" / "ledger.json")
    assert led["status"] == "interrupted" and len(led["conditions"]) == 2
    assert R.main(["main"], place) == 2 and R.main(["upload"], place) == 2  # not finished: neither main nor W&B
    asked = []
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(lambda *a: (asked.append(a[:4]), a[4])[1]))
    assert R.main(["check"], place) == 0
    assert asked == [(10, 5, b, "muonh") for b in (0.9, 0.95, 0.975)] + [(20, 5, b, "muonh") for b in O.BETAS]
    assert trial_dirs(place) == [f"exp05-todo1-check_s{s}_a1" for s in O.SEEDS]
    led = R.read_json(place.logs / "exp05-todo1-check_s10_a1" / "ledger.json")
    assert led["status"] == "complete" and len(led["sessions"]) == 2 and led["failure_reason"] is None
    for s in O.SEEDS:
        got = R.load_conditions(place.logs / f"exp05-todo1-check_s{s}_a1", "check")
        assert {c: r["result"] for c, r in got.items()} == {c: r["result"] for c, r in want[s].items()}


def test_changed_code_does_not_go_on(place, monkeypatch, capsys):
    assert R.main(["precheck"], place) == 0
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())))
    assert R.main(["check"], place) == 130
    monkeypatch.setattr(R, "code_shas", lambda names=R.CODE_FILES: {n: "other" for n in names})
    assert R.main(["precheck"], place) == 0
    assert R.main(["check"], place) == 2
    assert "changed since exp05-todo1-check_s0_a1 began" in capsys.readouterr().err


def test_main_needs_the_code_check_ran_with(place, monkeypatch, capsys):
    assert [R.main([c], place) for c in ("precheck", "check")] == [0, 0]
    monkeypatch.setattr(R, "code_shas", lambda names=R.CODE_FILES: {n: "other" for n in names})
    assert R.main(["precheck"], place) == 0 and R.main(["main"], place) == 2
    assert "changed since `check`" in capsys.readouterr().err


def test_a_stop_rule_stops_the_run(place, monkeypatch, capsys):
    assert R.main(["precheck"], place) == 0

    def out_of_range(seed, step, beta, method, fake):
        fake.answer = 1e6 if (seed, beta) == (0, 0.8) else fake.answer
        return fake
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(out_of_range))
    assert R.main(["check"], place) == 1
    assert "STOPPED" in capsys.readouterr().out
    folder = place.logs / "exp05-todo1-check_s0_a1"
    led = R.read_json(folder / "ledger.json")
    assert led["status"] == "stopped" and "not crossed inside the range" in led["failure_reason"]
    assert (folder / "raw" / "step005_b0800_muonh_stopped.npz").exists() and trial_dirs(place) == [folder.name]
    assert R.main(["check"], place) == 2 and "Consult" in capsys.readouterr().err
    led["status"] = "invalid"                   # a mistake in the code: the trial is marked, the draws must change
    R.write_json(folder / "ledger.json", led)
    assert R.main(["check"], place) == 2 and "20261216" in capsys.readouterr().err
    monkeypatch.setattr(O, "DRAW_BASE", 20261217)
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(lambda *a: a[4]))
    assert R.main(["check"], place) == 0 and "exp05-todo1-check_s0_a2" in trial_dirs(place)


def test_failed_criterion_6_keeps_main_closed(place, monkeypatch, capsys):
    assert R.main(["precheck"], place) == 0

    def drift(seed, step, beta, method, fake):
        fake.answer *= 1 + 0.4 * beta
        return fake
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(drift))
    assert R.main(["check"], place) == 1
    assert "criterion 6: FAIL" in capsys.readouterr().out
    assert R.main(["main"], place) == 2 and "criterion 6" in capsys.readouterr().err


def test_still_wide_after_384_draws(place, monkeypatch, capsys):
    """Detail 8: criterion 8 is not met, but every condition is measured and the judgements are made."""
    def noisy(seed, step, beta, method, fake):
        fake.noise = 0.2 if (seed, step, method) == (0, 100, "muonh") else fake.noise
        return fake
    monkeypatch.setattr(FakeWeights, "hook", staticmethod(noisy))
    assert [R.main([c], place) for c in ("precheck", "check", "main")] == [0, 0, 1]
    out = capsys.readouterr().out
    assert "criterion 7: pass" in out and "criterion 8: FAIL" in out and "[36/36]" in out
    assert R.main(["analyze"], place) == 0
    res = R.read_json(place.results / "todo1_analysis.json")
    assert list(res["criterion8"]["not_met"]) == ["s0 step100_b0950_muonh"] and not res["pass_criteria"]["8"]


def test_failed_uploads(finished, monkeypatch, capsys):
    place, _, _ = finished
    ledger = place.logs / "exp05-todo1-check_s0_a1" / "ledger.json"
    fake_wandb(monkeypatch, fail=("init",))     # W&B already has the id, or no login: nothing of ours is there
    assert R.main(["upload"], place) == 1 and R.read_json(ledger)["wandb_status"] is None
    fake_wandb(monkeypatch, fail=("log",))
    assert R.main(["upload"], place) == 1 and R.read_json(ledger)["wandb_status"] == "failed"
    sent = fake_wandb(monkeypatch)
    assert R.main(["upload"], place) == 0 and sent[0].kw["resume"] == "allow"


def test_the_reference_files_are_unchanged():
    want = {"reference/muon_onestep_reference.py": "2003c5e579ad2cfb71c604742d0d1a180c9b4bdcd8a4977792d7a236bc6cdbd9",
            "reference/step5_weights.npz": "88c07b796779dbd47006afe91ba9d899ccb5d9da1728d2497de80ff4c670b499",
            "reference/estimates_2026-12-16.json": "15aba0c93ccaef3167ead23383e8f543c1263f6addc588ead07f86d828987316"}
    assert {n: R.sha256(EXP / n) for n in want} == want


def test_commands():
    assert list(R.COMMANDS) == ["checkpoints", "precheck", "check", "main", "analyze", "figures", "upload"]
    assert R.conditions("check") == [(5, b, "muonh") for b in (0.0, 0.8, 0.9, 0.95, 0.975)]
    assert len(R.conditions("main")) == 12 and {b for _, b, _ in R.conditions("main")} == {0.95}
    assert W.GROUP == "exp05-todo1" and R.REGISTERED == {"python": "3.14.11", "torch": "2.14.0", "numpy": "2.5.3"}


def test_the_numbers_of_the_preregistration():
    """todo1.md "測り方", "判定", "練習の合格基準" and the details, written out again."""
    assert (O.SEEDS, O.STEPS, O.BETAS) == ((0, 10, 20), (0, 5, 15, 40, 100, 300), (0.0, 0.8, 0.9, 0.95, 0.975))
    assert O.REL_STEPS == {"muon": (.7, .85, 1., 1.15, 1.35), "muonh": (.7, .85, 1., 1.2, 1.4)}
    assert O.SHIFT == {"low": 0.7, "high": 1.35} and (O.MAX_SHIFTS, O.MAX_OUTER) == (3, 3)
    assert (O.DRAWS, O.REDO_DRAWS, O.BOOT, O.HISTORY, O.DRAW_BASE) == (192, 384, 500, 200, 20261216)
    assert (O.LEVEL, O.NOT_CROSSED_MAX, O.HALF_WIDTH_MAX) == (0.9, 0.025, 0.1)
    assert [O.batch_at(k) for k in (O.K_MIN, O.K_START, O.K_START + 1, O.K_MAX)] == [2, 128, 181, 16384]
    assert (J.SPREAD_MAX, J.CHECK_SPREAD_MAX, J.APART_MIN, J.REPLACED_FLAG) == (1.4, 1.25, 1.96, 0.025)
    assert R.TOLERANCE == {2: 0.01, 3: 0.02, 4: 1e-5, 5: 1e-6} and (R.MAIN_BETA, R.CHECK_STEP) == (0.95, 5)
    assert [round(ref.kappa(b, O.HISTORY), 4) for b in O.BETAS] == [1.0, 0.1751, 0.0706, 0.0304, 0.014]
