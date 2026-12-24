"""exp07 part 11, commit 19 (the request of 2026-12-24, sec. 2.3): todo2's run table (todo2_items.py) and rules A to H
(todo2_rules.py), on made-up records. CPU only, no network. The expected values are written out here from todo2.md and
the request, not taken from the modules under test.
"""
import importlib.util
import math
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


I = _load("todo2_items", "exp07_todo2_items")
R = _load("todo2_rules", "exp07_todo2_rules")
T = _load("train_exp07", "exp07_train")

DATA, RES = "/content/track3data/fineweb10B", "/content/track3data/reserved_files.json"
TAUS = [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]
V15_TEXT = ["raw"] + [f"ewa{t}:{r}" for t in ("0.9", "0.95", "0.98", "0.99", "0.995", "0.998", "0.999")
                      for r in ("keep", "restore")]


def common(polar, mu, batch, lr, aux_mult, steps):
    """The keys every stage-2 run has (the request, sec. 2.1), written out."""
    return dict(polar=polar, mu=mu, batch_tokens=batch, lr_ref=lr, aux_mult=aux_mult, warmup_steps=0, seed=1,
                microbatch_seqs=64, max_steps=steps, data_dir=DATA, reserved_files=RES, ewa_taus=TAUS,
                ewa_radius=["keep", "restore"], val_subset_m=4, val_microbatch_seqs=64, val_grid="ends",
                target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
                ckpt_grid=None)


def check_valid(entry):
    run = dict(entry["run"], run_id=I.run_id(entry["unit"], 1))
    T.validate_run(run)
    return run


# ----------------------------------------------------------------------------- 1. the run table

def test_1_constants():
    assert (I.GROUP, I.PREFIX, I.EXPERIMENT) == ("exp07-todo2", "exp07-todo2-", "exp07")
    assert I.LINES == {1: ("svd", 0.0), 2: ("ns5", 0.0), 3: ("ns5", 0.95)}
    assert I.STEPS == {524288: 382, 65536: 3056} and I.MID_STEP == {524288: 191, 65536: 1528}
    assert 524288 * 382 == 65536 * 3056 == I.TOKENS == 200_278_016
    assert 524288 * 191 == 65536 * 1528 == I.TOKENS // 2
    assert I.DET_STEPS == 60
    assert I.GRIDS == {3: (0.009, 0.018, 0.036, 0.072), 2: (0.018, 0.036, 0.072, 0.144),
                       1: (0.018, 0.036, 0.072, 0.144)}
    assert I.EWA_TAUS == TAUS and I.EWA_RADIUS == ["keep", "restore"]
    assert (I.VAL_SUBSET_M, I.VAL_MBS, I.MBS) == (4, 64, 64)
    assert I.AUX_MULTS == (0.5, 2.0) and I.EXTRA_MAX == 2
    assert I.STAGE2_STOP == 48.9 and I.DRIVE_STOP_BYTES == 350_000_000_000
    assert R.V15 == V15_TEXT and len(R.V15) == 15
    assert R.V8("keep") == ["raw"] + [v for v in V15_TEXT[1:] if v.endswith(":keep")]
    assert R.V8("restore") == ["raw"] + [v for v in V15_TEXT[1:] if v.endswith(":restore")]
    with pytest.raises(ValueError):
        R.V8("both")
    # the names train_exp07 gives the versions of such a run
    assert T.version_names(TAUS, ["keep", "restore"]) == V15_TEXT


def test_1_det_runs():
    norm, det = I.det_units("a100", DATA, RES)
    assert norm["unit"] == "exp07-todo2-det_ns5_mu0950_b524288_lr0p018_s1_a100_norm"
    assert det["unit"] == "exp07-todo2-det_ns5_mu0950_b524288_lr0p018_s1_a100_det"
    for e in (norm, det):
        want = dict(common("ns5", 0.95, 524288, 0.018, 1.0, 60), timing=True, dump_step=None, extra_val=[])
        assert e["run"] == want
        run = check_valid(e)
        assert "polar_impl" not in run
    assert I.process_flags("det", mode=None, det_run=False) == dict(on_nonfinite="stop_process", resume_every="none",
                                                                    deterministic=False)
    assert I.process_flags("det", mode=None, det_run=True)["deterministic"] is True


def test_1_sweeps_and_order():
    for item, line, polar, mu in (("sweep3", 3, "ns5", 0.95), ("sweep2", 2, "ns5", 0.0), ("sweep1", 1, "svd", 0.0)):
        grid = {3: (0.009, 0.018, 0.036, 0.072)}.get(line, (0.018, 0.036, 0.072, 0.144))
        mult = 1.0 if line == 3 else 0.5
        entries = I.sweep_grid(item, "a100", mult, DATA, RES)
        assert [e["run"]["lr_ref"] for e in entries] == [grid[1], grid[2], grid[0], grid[3]]
        for e in entries:
            lr = e["run"]["lr_ref"]
            want = dict(common(polar, mu, 524288, lr, mult, 382), timing=False, dump_step=None,
                        extra_val=[dict(step=191, subset_m=4, versions="all")])
            assert e["run"] == want
            check_valid(e)
            assert e["unit"] == (f"exp07-todo2-sweep_{polar}_mu{round(mu * 1000):04d}_b524288_lr"
                                 f"{f'{lr:.4g}'.replace('.', 'p')}_s1_a100")
    names = [e["unit"] for e in I.sweep_grid("sweep3", "a100", 1.0, DATA, RES)]
    assert names == ["exp07-todo2-sweep_ns5_mu0950_b524288_lr0p018_s1_a100",
                     "exp07-todo2-sweep_ns5_mu0950_b524288_lr0p036_s1_a100",
                     "exp07-todo2-sweep_ns5_mu0950_b524288_lr0p009_s1_a100",
                     "exp07-todo2-sweep_ns5_mu0950_b524288_lr0p072_s1_a100"]
    for item in ("sweep3", "sweep2", "sweep1", "sweep1cur", "aux"):
        f = I.process_flags(item, mode="normal")
        assert f == dict(on_nonfinite="next_run", resume_every="none", deterministic=False)
        assert I.process_flags(item, mode="deterministic")["deterministic"] is True
    assert I.process_flags("ewa65k", mode="normal")["on_nonfinite"] == "stop_process"
    assert I.process_flags("ewa65k", mode="deterministic")["deterministic"] is True


def test_1_line1_polar_impl():
    with_impl = I.sweep_grid("sweep1", "a100", 1.0, DATA, RES, polar_impl="svd_batched")
    for e in with_impl:
        assert e["run"]["polar_impl"] == "svd_batched" and e["run"]["dump_step"] == 382
        run = check_valid(e)
        assert run["polar_impl"] == "svd_batched" and run["dump_step"] == 382
    without = I.sweep_grid("sweep1", "a100", 1.0, DATA, RES)
    for e in without:
        assert "polar_impl" not in e["run"] and e["run"]["dump_step"] is None
        check_valid(e)
    cur = I.sweep_grid("sweep1cur", "a100", 1.0, DATA, RES)
    assert [e["unit"] for e in cur][0] == "exp07-todo2-sweep_svd_mu0000_b524288_lr0p036_s1_a100_cur"
    for e in cur:
        assert "polar_impl" not in e["run"] and e["run"]["dump_step"] is None
        assert I.tag_of(e["unit"]) == "cur"
    with pytest.raises(ValueError):
        I.sweep_grid("sweep1cur", "a100", 1.0, DATA, RES, polar_impl="svd_batched")
    with pytest.raises(ValueError):
        I.sweep_grid("sweep3", "a100", 1.0, DATA, RES, polar_impl="svd_batched")
    with pytest.raises(ValueError):
        I.sweep_grid("sweep2", "a100", 1.0, DATA, RES, polar_impl="svd_batched")


def test_1_aux_and_ewa65k():
    aux = I.aux_units(0.02546, "a100", DATA, RES)
    assert [e["unit"] for e in aux] == ["exp07-todo2-aux_ns5_mu0950_b524288_lr0p02546_s1_a100_aux0p5",
                                        "exp07-todo2-aux_ns5_mu0950_b524288_lr0p02546_s1_a100_aux2"]
    for e, m in zip(aux, (0.5, 2.0)):
        assert e["run"] == dict(common("ns5", 0.95, 524288, 0.02546, m, 382), timing=False, dump_step=None,
                                extra_val=[dict(step=191, subset_m=4, versions="all")])
        check_valid(e)
    e = I.ewa65k_unit(0.0202, "l4", 2.0, DATA, RES)
    assert e["unit"] == "exp07-todo2-ewa65k_ns5_mu0950_b65536_lr0p0202_s1_l4"
    assert e["run"] == dict(common("ns5", 0.95, 65536, 0.0202, 2.0, 3056), timing=False, dump_step=None,
                            extra_val=[dict(step=1528, subset_m=4, versions="all")])
    check_valid(e)
    assert I.method("ns5", 0.95) == "muonh_l8_d384_ns5_mu0950"
    assert I.method("svd", 0.0) == "muonh_l8_d384_svd_mu0000"


def test_1_run_ids_and_lr_text():
    assert I.lr_text(0.009) == "0p009" and I.lr_text(0.0045) == "0p0045" and I.lr_text(0.02546) == "0p02546"
    assert I.lr_text(0.144) == "0p144" and I.lr_text(0.00225) == "0p00225"
    for bad in (1e-5, 0.00001234, 1e5, 0.0, -0.01, float("nan"), float("inf"), True, "0.01"):
        with pytest.raises(ValueError):
            I.lr_text(bad)
    # the points rules B and C add: 4 significant digits, the same value in the key and the name
    assert I.lr_round(math.sqrt(0.018 * 0.036)) == 0.02546
    assert I.lr_round(0.018 / 2) == 0.009 and I.lr_round(0.144 * 2) == 0.288
    assert abs(I.lr_round(math.sqrt(0.018 * 0.036)) / math.sqrt(0.018 * 0.036) - 1) < 5e-4
    u = I.unit_name("sweep", 2, 524288, 0.02546, "l4")
    assert u == "exp07-todo2-sweep_ns5_mu0000_b524288_lr0p02546_s1_l4"
    rid = I.run_id(u, 3)
    assert rid == u + "_a3" and I.parse_run_id(rid) == (u, 3)
    assert I.parse_run_id("exp07-todo1-gpucheck_svd_mu0000_b524288_s1_a100_a1") is None
    assert I.parse_run_id(u + "_a03") is None and I.parse_run_id(u + "_ax") is None
    assert (I.role_of(rid), I.gpu_of(rid), I.lr_of(rid), I.batch_of(rid), I.line_of_name(rid)) == (
        "sweep", "l4", 0.02546, 524288, 2)
    assert I.role_of("exp07-todo2-postcheck_a100_a1") == "postcheck"
    with pytest.raises(ValueError):
        I.unit_name("timing", 3, 524288, 0.018, "a100")


def test_1_prereqs_and_gpu():
    assert I.prereq_problems("polar", {}) == ["polar waits until setup has passed in this runtime"]
    assert I.prereq_problems("polar", dict(setup_here=True)) == []
    assert I.prereq_problems("det", dict(setup_here=True)) == ["det waits until polar is complete"]
    assert I.prereq_problems("sweep3", dict(setup_here=True, det_complete=True)) == [
        "sweep3 waits until rule H is decided"]
    assert I.prereq_problems("sweep2", dict(setup_here=True, aux_done=True, aux_decided=True)) == []
    assert len(I.prereq_problems("sweep1", dict(setup_here=True, aux_done=True))) == 1
    assert len(I.prereq_problems("postcheck", dict(setup_here=True, sweep1_done=True))) == 1
    assert I.prereq_problems("sweep1cur", dict(setup_here=True, postcheck_failed=True)) == []
    assert I.gpu_problems("sweep3", "a100", False, set()) == []
    assert I.gpu_problems("sweep3", "l4", False, set())  # the L4 needs --gpu-fallback-l4
    assert I.gpu_problems("sweep3", "l4", True, set()) == []
    for item in ("polar", "det", "sweep1", "postcheck", "sweep1cur"):
        assert I.gpu_problems(item, "l4", True, set()), item  # the A100 only
    assert I.gpu_problems("aux", "a100", False, {"l4"})  # sweep3 ran on the L4: aux too
    assert I.gpu_problems("aux", "l4", True, {"l4"}) == []
    assert I.group_of("aux") == ("sweep3", "aux") and I.group_of("sweep2") == ("sweep2",)
    assert I.gpu_problems("sweep3", "t4", True, set())


# ----------------------------------------------------------------------------- rules: made-up records

def row(step, kinds, losses, subset_m=4):
    return dict(step=step, kinds=kinds, subset_m=subset_m, versions={v: dict(loss=x) for v, x in losses.items()})


def _version(key):
    """ewa0p999_keep -> ewa0.999:keep (a keyword cannot hold the version's . and :)."""
    if key == "raw":
        return key
    tau, radius = key[3:].split("_")
    return f"ewa{tau.replace('p', '.')}:{radius}"


def losses(base, **over):
    """Every version of V15 at base, some changed."""
    out = {v: base for v in V15_TEXT}
    for k, x in over.items():
        assert _version(k) in out, k
        out[_version(k)] = x
    return out


def run_of(final, status="complete", max_steps=382, mid=None, name=None, lr=None):
    rows = [row(0, ["initial"], losses(10.0))]
    if mid is not None:
        rows.append(row(191, ["extra"], mid))
    if status == "complete":
        rows.append(row(max_steps, ["final"], final))
    return dict(status=status, rows=rows, max_steps=max_steps, name=name, lr=lr)


def pts(*pairs):
    return [dict(lr=lr, score=s) for lr, s in pairs]


# ----------------------------------------------------------------------------- 2. rules A, B and C

def test_2_score():
    r = run_of(losses(3.9, raw=3.95, ewa0p999_keep=3.8, ewa0p99_restore=3.7))
    assert R.score(r, R.V15) == 3.7
    assert R.score(r, R.V8("keep")) == 3.8
    assert R.score(r, ["raw"]) == 3.95
    assert R.score(run_of(None, status="nonfinite"), R.V15) is None
    assert R.score(run_of(None, status="interrupted"), R.V15) is None
    # the final row is the one of max_steps with kind final; an extra row is not
    r2 = run_of(losses(3.9), mid=losses(3.0))
    assert R.score(r2, R.V15) == 3.9
    bad = dict(status="complete", rows=[row(381, ["final"], losses(3.9))], max_steps=382)
    with pytest.raises(ValueError):
        R.score(bad, R.V15)
    with pytest.raises(ValueError):
        R.score(run_of({"raw": 3.9}), R.V15)


def test_2a_best_in_the_middle():
    out = R.sweep_next(pts((0.009, 3.9), (0.018, 3.8), (0.036, 3.85), (0.072, 3.95)), 0)
    assert out["kind"] == "done" and out["mark"] is None
    assert out["best"]["lr"] == 0.018 and out["lower"]["lr"] == 0.009 and out["upper"]["lr"] == 0.036
    assert out["center"] == 0.0202  # 0.018 x 2^(1/6), by hand in test 3


def test_2b_lower_edge_twice_then_mark():
    p = pts((0.009, 3.8), (0.018, 3.85), (0.036, 3.9), (0.072, 3.95))
    out = R.sweep_next(p, 0)
    assert (out["kind"], out["lr"], out["reason"]) == ("add", 0.0045, "B下")
    p.append(dict(lr=0.0045, score=3.7))
    out = R.sweep_next(p, 1)
    assert (out["kind"], out["lr"], out["reason"]) == ("add", 0.00225, "B下")
    p.append(dict(lr=0.00225, score=3.6))
    out = R.sweep_next(p, 2)
    assert out["kind"] == "done" and out["center"] == 0.00225 and out["mark"] == "端"
    assert out["lower"] is None and out["upper"]["lr"] == 0.0045
    # the upper edge alike
    q = pts((0.018, 3.95), (0.036, 3.9), (0.072, 3.85), (0.144, 3.8))
    out = R.sweep_next(q, 0)
    assert (out["kind"], out["lr"], out["reason"]) == ("add", 0.288, "B上")


def test_2c_upper_neighbour_diverged():
    p = pts((0.009, 3.95), (0.018, 3.9), (0.036, 3.8), (0.072, None))
    out = R.sweep_next(p, 0)
    assert (out["kind"], out["reason"]) == ("add", "C上")
    assert out["lr"] == 0.05091 == float(f"{math.sqrt(0.036 * 0.072):.4g}")
    assert abs(out["lr"] / (0.036 * math.sqrt(2)) - 1) < 5e-4
    q = pts((0.009, None), (0.018, 3.8), (0.036, 3.85), (0.072, 3.9))
    out = R.sweep_next(q, 0)
    assert (out["kind"], out["reason"], out["lr"]) == ("add", "C下", float(f"{math.sqrt(0.018 * 0.009):.4g}"))


def test_2d_added_point_becomes_best():
    p = pts((0.009, 3.95), (0.018, 3.9), (0.036, 3.8), (0.072, None), (0.05091, 3.7))
    out = R.sweep_next(p, 1)
    # neighbours of the new best: 0.036 below, 0.072 (diverged) above -> C上 again
    assert out["best"]["lr"] == 0.05091 and out["lower"]["lr"] == 0.036 and out["upper"]["lr"] == 0.072
    assert (out["kind"], out["reason"], out["lr"]) == ("add", "C上", float(f"{math.sqrt(0.05091 * 0.072):.4g}"))
    # the added point between two finite ones: rule D on unevenly spaced points
    p2 = pts((0.009, 3.95), (0.018, 3.9), (0.036, 3.8), (0.072, None), (0.05091, 3.75))
    p2[3]["score"] = 3.85
    out = R.sweep_next(p2, 1)
    assert out["kind"] == "done" and out["mark"] is None
    assert (out["lower"]["lr"], out["best"]["lr"], out["upper"]["lr"]) == (0.036, 0.05091, 0.072)
    assert out["parabola"] is not None and out["center"] == float(out["parabola"]["lr_bottom"])


def test_2e_two_added_still_not_settled():
    p = pts((0.009, 3.95), (0.018, 3.9), (0.036, 3.8), (0.072, None), (0.05091, 3.7), (0.06054, None))
    out = R.sweep_next(p, 2)
    assert out["kind"] == "done" and out["center"] == 0.05091 and out["mark"] == "隣の発散"
    # no lower neighbour after two runs: 端 (an edge wins over a diverged neighbour on the other side)
    q = pts((0.0045, 3.6), (0.009, 3.7), (0.018, None), (0.036, None), (0.072, None))
    assert R.sweep_next(q, 2)["mark"] == "端"


def test_2f_all_diverged():
    out = R.sweep_next(pts((0.009, None), (0.018, None), (0.036, None), (0.072, None)), 0)
    assert out["kind"] == "done" and out["center"] is None and out["mark"] == "全部発散"


def test_2g_order_when_both_sides_hold():
    # no lower neighbour and the upper diverged: B下 first
    out = R.sweep_next(pts((0.009, 3.8), (0.018, None), (0.036, None), (0.072, None)), 0)
    assert out["reason"] == "B下" and out["lr"] == 0.0045
    # no upper neighbour and the lower diverged: B上 before C下
    out = R.sweep_next(pts((0.018, None), (0.036, 3.9), (0.072, 3.8)), 0)
    assert out["reason"] == "B上" and out["lr"] == 0.144
    # both neighbours diverged: C下 before C上
    out = R.sweep_next(pts((0.009, None), (0.018, 3.8), (0.036, None), (0.072, None)), 0)
    assert out["reason"] == "C下" and out["lr"] == float(f"{math.sqrt(0.018 * 0.009):.4g}")


def test_2h_tie_to_the_smaller_lr():
    out = R.sweep_next(pts((0.009, 3.9), (0.018, 3.8), (0.036, 3.8), (0.072, 3.95)), 0)
    assert out["best"]["lr"] == 0.018 and out["lower"]["lr"] == 0.009 and out["upper"]["lr"] == 0.036
    assert out["kind"] == "done"
    with pytest.raises(ValueError):
        R.sweep_next(pts((0.009, 3.9), (0.009, 3.8)), 0)


# ----------------------------------------------------------------------------- 3. rule D

def test_3_even_spacing_by_hand():
    # x = log2 LR - log2 0.018 = -1, 0, 1; y = 3.9, 3.8, 3.85: y = 0.075 x^2 - 0.025 x + 3.8, bottom x = 1/6
    c = R.center(dict(lr=0.018, score=3.8), dict(lr=0.009, score=3.9), dict(lr=0.036, score=3.85))
    assert c["center"] == 0.0202  # 0.018 x 2^(1/6) = 0.020204...
    assert float(Decimal(c["parabola"]["x_bottom"])) - math.log2(0.018) == pytest.approx(1 / 6, abs=1e-12)
    assert Decimal(c["parabola"]["curvature_a"]) == Decimal("0.075")
    assert c["parabola"]["lr_bottom"] == "0.02020"  # 4 significant digits, the trailing zero kept


def test_3_uneven_spacing_by_hand():
    # x = -1, 0, 2 around 0.02; y - 2.9 = 1.0, 0.5, 2.0: a - b = 0.5, 4a + 2b = 1.5 -> a = 5/12, b = -1/12, x = 0.1
    c = R.center(dict(lr=0.02, score=3.4), dict(lr=0.01, score=3.9), dict(lr=0.08, score=4.9))
    assert c["center"] == 0.02144 == float(f"{0.02 * 2 ** 0.1:.4g}")
    # and against a least-squares fit through the three points of another uneven set
    lrs, ys = [0.036, 0.05091, 0.072], [3.8, 3.75, 3.85]
    a, b, _ = np.polyfit(np.log2(lrs), ys, 2)
    c = R.center(dict(lr=lrs[1], score=ys[1]), dict(lr=lrs[0], score=ys[0]), dict(lr=lrs[2], score=ys[2]))
    assert c["center"] == float(f"{2 ** (-b / (2 * a)):.4g}")


def test_3_four_digits():
    assert str(R.lr4(0.0202043)) == "0.02020"
    assert str(R.lr4(0.012345)) == "0.01235"  # half up
    assert str(R.lr4(0.099995)) == "0.1000"  # the carry adds a digit: one taken off
    assert str(R.lr4(Decimal("0.0144449"))) == "0.01444"
    for bad in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            R.lr4(bad)


def test_3_flat_or_downward():
    # collinear: the denominator is 0
    c = R.center(dict(lr=0.018, score=3.8), dict(lr=0.009, score=3.9), dict(lr=0.036, score=3.7))
    assert c["center"] == 0.018 and c["parabola"] is None
    # opens downward
    c = R.center(dict(lr=0.018, score=3.8), dict(lr=0.009, score=3.7), dict(lr=0.036, score=3.7))
    assert c["center"] == 0.018 and c["parabola"] is None


# ----------------------------------------------------------------------------- 4. rules E, F, G, H

def e_run(name, keep_min, restore_min, raw=3.0):
    """A run whose 7 keep versions have keep_min as their least and the restore ones restore_min (raw lower: it is
    not one of the 14)."""
    final = {"raw": raw}
    for i, t in enumerate(("0.9", "0.95", "0.98", "0.99", "0.995", "0.998", "0.999")):
        final[f"ewa{t}:keep"] = keep_min + 0.01 * i
        final[f"ewa{t}:restore"] = restore_min + 0.01 * (6 - i)
    return run_of(final, name=name)


def test_4_rule_e():
    zero = [e_run("a", 3.80, 3.81), e_run("b", 3.80, 3.79), e_run("c", 3.70, 3.72), e_run("d", 3.70, 3.68)]
    out = R.radius(zero)
    assert Decimal(out["mean"]) == 0 and out["radius"] == "keep"  # exactly 0 keeps
    assert [Decimal(d["delta"]) for d in out["deltas"]] == [Decimal("0.01"), Decimal("-0.01"), Decimal("0.02"),
                                                            Decimal("-0.02")]
    neg = zero[:3] + [e_run("d", 3.70, 3.67)]
    assert R.radius(neg)["radius"] == "restore"
    pos = zero[:3] + [e_run("d", 3.70, 3.69)]
    assert R.radius(pos)["radius"] == "keep"
    with pytest.raises(ValueError):
        R.radius([run_of(None, status="nonfinite", name="x")])


def test_4_recenter():
    keep_best_mid = {0.009: 3.9, 0.018: 3.8, 0.036: 3.85, 0.072: 3.95}
    restore_best_edge = {0.009: 3.7, 0.018: 3.8, 0.036: 3.85, 0.072: 3.95}
    runs = {lr: run_of(losses(4.0, raw=4.5, ewa0p999_keep=keep_best_mid[lr], ewa0p999_restore=restore_best_edge[lr]))
            for lr in keep_best_mid}
    by = {r: [dict(lr=lr, score=R.score(run, R.V8(r))) for lr, run in runs.items()] for r in ("keep", "restore")}
    k = R.recenter(by["keep"])
    assert k["center"] == 0.0202 and k["mark"] is None
    r = R.recenter(by["restore"])
    assert r["center"] == 0.009 and r["mark"] == "端"
    d = R.recenter(pts((0.009, 3.9), (0.018, 3.8), (0.036, None), (0.072, 3.95)))
    assert d["center"] == 0.018 and d["mark"] == "隣の発散"


def test_4_rule_f():
    assert R.aux({1.0: 3.8, 0.5: 3.8, 2.0: 3.9})["mult"] == 1.0
    assert R.aux({1.0: 3.8, 0.5: 3.7, 2.0: 3.7})["mult"] == 0.5
    assert R.aux({1.0: 3.8, 0.5: 3.9, 2.0: 3.7})["mult"] == 2.0
    assert R.aux({1.0: 3.8, 0.5: None, 2.0: None})["mult"] == 1.0
    assert R.aux({1.0: 3.8, 0.5: None, 2.0: 3.75})["mult"] == 2.0
    assert R.aux({1.0: 3.8, 0.5: 3.8, 2.0: 3.8})["mult"] == 1.0


def test_4_rule_g():
    top = run_of(losses(4.0, ewa0p999_keep=3.7, ewa0p999_restore=3.6), name="top")
    other = run_of(losses(4.0, ewa0p998_keep=3.7, ewa0p999_restore=3.6), name="other")
    assert R.tau_top([other, top], "keep")["add_09995"] is True
    out = R.tau_top([other], "keep")
    assert out["add_09995"] is False and out["runs"][0]["version"] == "ewa0.998:keep"
    # restore's 0.999 is not counted when the radius is keep, and is when it is restore
    assert R.tau_top([other], "restore")["add_09995"] is True
    # raw can be the least: then it is not 0.999
    raw_low = run_of(losses(4.0, raw=3.0, ewa0p999_keep=3.5), name="raw")
    assert R.tau_top([raw_low], "keep")["runs"][0]["version"] == "raw"


def timing(values, early=100.0):
    return [dict(step=s, step_s=early) for s in range(1, 12)] + [dict(step=12 + i, step_s=v)
                                                                 for i, v in enumerate(values)]


def detcall(**raised):
    return dict(methods=[dict(name=n, todo2=True, raised=r, error=None) for n, r in raised.items()])


def test_4_rule_h():
    norm, det = timing([0.172] * 49), timing([0.17716] * 49)
    assert 0.17716 / 0.172 > 1.03  # in binary floating point the ratio is over; in decimals it is exactly 1.03
    out = R.mode(norm, det, detcall(current=False), "current")
    assert out["mode"] == "deterministic" and out["ratio_ok"] is True
    assert (out["t_norm"], out["t_det"]) == (0.172, 0.17716)
    assert R.mode(norm, timing([0.17717] * 49), detcall(current=False), "current")["mode"] == "normal"
    # the method line 1 uses raised: normal even within 1.03
    assert R.mode(norm, det, detcall(current=False, svd_batched=True), "svd_batched")["mode"] == "normal"
    assert R.mode(norm, det, detcall(current=True, svd_batched=False), "svd_batched")["mode"] == "deterministic"
    with pytest.raises(ValueError):
        R.mode(norm, det, detcall(current=False), "svd_batched")
    # step 12 is counted, step 11 is not
    assert R.median_step_s([dict(step=11, step_s=100.0), dict(step=12, step_s=1.0)]) == 1.0


def test_4_report_100m():
    runs = [run_of(losses(3.9), mid=losses(4.2), name="a", lr=0.009),
            run_of(losses(3.8), mid=losses(4.3), name="b", lr=0.018),
            run_of(None, status="nonfinite", name="c", lr=0.072)]
    out = R.report_100m(runs, 191)
    assert out["mid"]["lr"] == 0.009 and out["final"]["lr"] == 0.018 and out["same"] is False


# ----------------------------------------------------------------------------- 5. cost rows and the cap

def test_5_cost_rows():
    rows = I.cost_rows(sessions_begun=0, done=set())
    assert [v for _, v in rows] == [Decimal(x) for x in ("4.2", "2.0", "1.1", "5.0", "2.5", "5.0", "11.6", "1.6",
                                                         "0.9")]
    assert sum(v for _, v in rows) == Decimal("33.9")  # todo2.md's 計
    assert [v for _, v in I.cost_rows(sessions_begun=1, done=set())][0] == Decimal("2.1")
    for n in (2, 3):
        assert all(name != I.ROW_NAMES["prep"] for name, _ in I.cost_rows(sessions_begun=n, done=set()))
    done = {"polar", "det", "sweep3", "aux", "sweep2", "sweep1"}
    assert [v for _, v in I.cost_rows(sessions_begun=2, done=done)] == [Decimal("1.6"), Decimal("0.9")]
    assert I.cost_rows(sessions_begun=2, done=done | {"ewa65k"}) == []
    # sweep1cur once postcheck failed: its row, and the compile row until it is done
    after = done | {"ewa65k"}
    assert [v for _, v in I.cost_rows(sessions_begun=2, done=after, sweep1cur_needed=True)] == [Decimal("0.9"),
                                                                                                Decimal("11.6")]
    assert I.cost_rows(sessions_begun=2, done=after | {"sweep1cur"}, sweep1cur_needed=True) == []
    ex = I.cost_rows(sessions_begun=2, done=after, extras=[("sweep3", 1), ("sweep1", 2), ("sweep2", 0)])
    assert [v for _, v in ex] == [Decimal("1.25"), Decimal("5.8")]


def test_5_cap():
    rows = I.cost_rows(sessions_begun=0, done=set())
    assert I.cost_total(Decimal("15.0"), rows) == (Decimal("48.9"), False)  # exactly 48.9 goes on
    total, over = I.cost_total(Decimal("15.01"), rows)
    assert total == Decimal("48.91") and over is True
    assert I.cost_total(Decimal("0"), [])[1] is False
    assert I.estimated_gpu_hours("sweep1") == round(11.6 / 9.59, 4)
