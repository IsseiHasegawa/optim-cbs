"""exp07 part 10 (the request of 2026-12-24, sec. 4, tests 1 to 9): todo2.md and the README's three part-10 places,
line 1's polar candidates (train_exp07.polar_many and the run key polar_impl), env_record's CPU and BLAS fields and
todo2_polar.py (measure, detcall, postcheck). CPU only, no GPU, no network, compile off.

The README's texts are kept here once, as written: undo_part10_readme gives back 1e4afdb's README (part 9) byte for
byte, and tests/test_exp07_part6.py, test_exp07_part7.py and test_exp07_part9.py undo part 10 first. This file imports
none of them (they import it). Tolerances are the request's and are not loosened here.
"""
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 11 (the README's part 11 tools) undone first in the README's test
from test_exp07_part11b import undo_part11_readme  # noqa: E402
# stage 2's results (todo2.md's last section; the README's status and todo2 line) undone first in tests 1 and 1 b
from test_exp07_stage2_results import undo_stage2_readme, undo_stage2_todo2  # noqa: E402
# part 13 (the README's status, todo3 line and part 12 and 13 tools) undone first in the README's test
from test_exp07_part13b import undo_part13_readme  # noqa: E402
# stage 3's results (the README's status line and todo3 line) undone first in the README's test
from test_exp07_stage3_results import undo_stage3_readme  # noqa: E402
# todo4 (the README's precedence note and todo4 line) undone first in the README's test
from test_exp07_todo4 import undo_todo4_readme  # noqa: E402
# part 14b (README line 8 and the tools of parts 14a and 14b) undone first in the README's test
from test_exp07_part14b_docs import undo_part14b_readme  # noqa: E402
# todo5 (the README's todo5 line) undone first in the README's test
from test_exp07_todo5 import undo_todo5_readme  # noqa: E402
# part 15 (the README's part 15 tools) undone first in the README's test
from test_exp07_part15b_docs import undo_part15_readme  # noqa: E402
# part 16 (the README's close-setup line) undone first in the README's test
from test_exp07_part16 import undo_part16_readme  # noqa: E402
# commit 37 (the README's todo4 line) undone first in the README's test
from test_exp07_todo4_results import undo_todo4_results_readme  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TODO2 = EXP / "todo" / "todo2.md"
README = EXP / "README.md"
TODO2_SHA256 = "d2f8b0f6b78edbd4ffafdc8ba02482778039d420b023beb72366583f1f3fb88d"  # the bytes the user approved
TODO2_BYTES, TODO2_LINES = 28_955, 228
README_SHA256 = "0d5126a46978b8747f34492728f09eeedccea307ccf3f2fdd1df5d366dac71bb"  # part 10 (commit 18)
README_COMMIT17_SHA256 = "c8d31ee71028ac004f9fd17cfebc4b4d881d9b81f29030495e69fdd2dc90f4b9"  # commit 17
README_BEFORE_SHA256 = "f8f94de611cd448d8cde1b9207eafc99097d68e9a8cbcee40af04d09c90b9313"  # 1e4afdb (part 9)
BASE_COMMIT = "1e4afdb"
TRAIN_BEFORE_SHA256 = "e6d74084215160302d165b0471c70290df036eaab71305a089ef7a655289c9d0"  # train_exp07.py at 1e4afdb
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")
CPU = torch.device("cpu")
TOL = 1e-6  # the request's sec. 2.6.4 and test 2


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load("todo2_polar", "exp07_todo2_polar_tool")
T = P.T  # train_exp07, as the tools load it ("exp07_train")
G = P.G  # todo1_gputests ("exp07_todo1_gputests_tool")
CPU_IMPLS = tuple(i for i in T.POLAR_IMPLS if i != "gesvda")


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- the README's texts (sec. 1.2, 2.7)

STATUS_OLD = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
              " (an A100 and an L4) and passed on 2026-12-24; stage 2 is not pre-registered yet.\n")
STATUS_NEW = ("Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+"
              " (an A100 and an L4) and passed on 2026-12-24; stage 2 (todo2) was approved on 2026-12-24 and its tools"
              " are being built.\n")
TODO2_LINE = ("- todo2: pilot stage 2 (the three lines' LR centers, the auxiliary AdamW's multiplier, the EWA radius,"
              " the top tau, line 1's polar method and the deterministic mode): [todo/todo2.md](todo/todo2.md)"
              " (approved 2026-12-24).\n")
TOOLS10 = ("\n## Tools (part 10)\n"
           "- `train_exp07.py`: the optional run key `polar_impl` (line 1 only) picks one of todo2.md's six candidates"
           " for the exact polar factor U V^T; a run without the key is computed as before.\n"
           "- `todo2_polar.py`: todo2.md's line-1 polar candidates: `measure` (the accuracy on 99 matrices, the time of"
           " the 48 matrices and the rule's choice), `detcall` (one call of each in the deterministic mode) and"
           " `postcheck` (a line-1 run's last-step dump).\n")


def undo_part10_readme(text):
    """The README of 1e4afdb (part 9) from today's: part 10's three places undone, each found exactly once."""
    for now, before in ((STATUS_NEW, STATUS_OLD), (TODO2_LINE, ""), (TOOLS10, "")):
        assert text.count(now) == 1, now[:40]
        text = text.replace(now, before)
    return text


# ----------------------------------------------------------------------------- test 1: todo2.md and the README

def test_01_todo2_md_is_the_approved_bytes():
    # stage 2's results undone first: the checks below are on the bytes the user approved
    data = undo_stage2_todo2(TODO2.read_bytes().decode("utf-8")).encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO2_SHA256
    assert len(data) == TODO2_BYTES and data.count(b"\n") == TODO2_LINES and data.endswith(b"\n")


def test_01_b_readme_has_part_10_in_its_three_places_only():
    # the checks below are part 10's, on commit 18's file
    text = undo_part11_readme(undo_stage2_readme(undo_part13_readme(undo_stage3_readme(
        undo_todo4_readme(undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(
            undo_todo4_results_readme(README.read_text(encoding="utf-8")))))))))))
    assert sha(text) == README_SHA256 and len(text.splitlines()) == 38
    for part in (STATUS_NEW, TODO2_LINE, TOOLS10):
        assert text.count(part) == 1, part[:40]
    lines = text.splitlines(keepends=True)
    assert lines[2] == STATUS_NEW  # (a): the third line
    i = lines.index(TODO2_LINE)  # (b): right after the todo1 line
    assert lines[i - 1].startswith("- todo1: pilot stage 1")
    assert text.endswith(TOOLS10)  # 2.7: after the last line, one blank line and three lines
    # commit 17's README is today's without 2.7; undone: every byte is 1e4afdb's
    assert sha(text[:-len(TOOLS10)]) == README_COMMIT17_SHA256
    before = undo_part10_readme(text)
    assert sha(before) == README_BEFORE_SHA256 and len(before.splitlines()) == 33
    assert before.count(STATUS_OLD) == 1 and "todo2" not in before and "part 10" not in before


# ----------------------------------------------------------------------------- inputs of the candidates

@pytest.fixture
def affinity(monkeypatch):
    """svd_cpu's worker count is len(os.sched_getaffinity(0)) (Linux, as on Colab); the Mac has no sched_getaffinity,
    so it is given here as every CPU, and the executor is made again for the test."""
    if not hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(os.cpu_count())), raising=False)
    monkeypatch.setattr(T, "_svd_cpu_pool", None)
    yield
    if T._svd_cpu_pool is not None:
        T._svd_cpu_pool.shutdown()


def designed(r, c, seed):
    """An r x c float32 matrix with min(r, c) singular values from 1 to 1e-3, equally spaced in log, and singular
    vectors from QR of Gaussians of a fixed seed."""
    k = min(r, c)
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(r, k, generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(c, k, generator=g, dtype=torch.float64))
    s = torch.logspace(0, -3, k, dtype=torch.float64)
    return ((U * s) @ V.T).float()


def inputs_of_test2():
    mats = [(n, m) for n, m in G.random_matrices("cpu")]
    mats += [(f"designed_{r}x{c}", designed(r, c, 20261224 + k)) for k, (r, c) in enumerate(G.RANDOM_SHAPES)]
    return mats


def quantities(C, P, P_cur):
    """(i), (ii), (iii) of the request's sec. 2.6.4, computed here in float64 on the CPU."""
    c, p, q = (x.detach().to("cpu", torch.float64) for x in (C, P, P_cur))
    sv = torch.linalg.svdvals(p)
    nuclear = float(torch.linalg.svdvals(c).sum())
    return (float((sv - 1).abs().max()), abs(float((c * p).sum()) - nuclear) / nuclear,
            float(torch.linalg.matrix_norm(p - q) / torch.linalg.matrix_norm(q)))


# ----------------------------------------------------------------------------- test 2: the candidates on the CPU

def test_02_five_candidates_meet_the_criteria_on_the_cpu(affinity, capsys):
    mats = inputs_of_test2()
    assert [tuple(m.shape) for _, m in mats] == [(384, 384), (1536, 384), (384, 1536)] * 2
    inputs = [m for _, m in mats]
    kept = [m.clone() for m in inputs]
    cur = T.polar_many(None, inputs)
    assert all(torch.equal(a, b) for a, b in zip(cur, [T.polar_via_svd(m) for m in inputs]))
    worst = {}
    for impl in CPU_IMPLS:
        out = T.polar_many(impl, inputs)
        assert len(out) == len(inputs)
        w = [0.0, 0.0, 0.0]
        for (name, Cm), Pm, Qm in zip(mats, out, cur, strict=True):
            assert Pm.shape == Cm.shape and Pm.dtype == torch.float32 and Pm.device == Cm.device, (impl, name)
            assert Pm.is_contiguous(), (impl, name)
            q = quantities(Cm, Pm, Qm)
            assert all(x <= TOL for x in q), (impl, name, q)
            # the tool's judge computes the same numbers (todo1_gputests.svd_judge for (i) and (ii))
            j = P.judge(Cm, Pm, Qm)
            assert (j["sv_minus_1_max"], j["inner_rel"], j["cur_rel"]) == pytest.approx(q, rel=1e-12, abs=1e-18)
            assert j["accept2"] and j["accept3"]
            w = [max(a, b) for a, b in zip(w, q)]
        worst[impl] = w
        assert all(torch.equal(a, b) for a, b in zip(inputs, kept)), impl  # the inputs are not changed
    with capsys.disabled():
        for impl, w in worst.items():
            measured(f"test 2 worst (i), (ii), (iii) of {impl}", ", ".join(f"{x:.3e}" for x in w))
    with pytest.raises(T.PolarImplError, match="gesvda is CUDA only"):
        T.polar_many("gesvda", inputs)


def test_02_b_the_fixed_settings_and_the_order():
    assert T.POLAR_IMPLS == ("svd_batched", "svd_cpu", "eigh_gram", "ns_converged", "qdwh", "gesvda")
    assert [T.POLAR_IMPL_SYMBOLS[i] for i in T.POLAR_IMPLS] == ["B1a", "B1b", "B2", "B3a", "B3b", "B4"]
    assert (T.NS_CONVERGED_TOL, T.NS_CONVERGED_MAX_ITER) == (1e-10, 100)
    assert (T.QDWH_L0, T.QDWH_TOL, T.QDWH_MAX_ITER, T.QDWH_QR_ABOVE) == (1e-15, 1e-14, 10, 100)
    assert list(T.POLAR_IMPL_SETTINGS) == list(T.POLAR_IMPLS)
    orient = {i: T.POLAR_IMPL_SETTINGS[i]["orientation"] for i in T.POLAR_IMPLS}
    assert orient == dict(svd_batched="wide", svd_cpu="wide", eigh_gram="wide", ns_converged="wide", qdwh="tall",
                          gesvda="tall")
    assert P.CURRENT == "current" and set(P.symbol(i) for i in (None,) + T.POLAR_IMPLS) == {
        "current", "B1a", "B1b", "B2", "B3a", "B3b", "B4"}
    # QDWH's weights tend to Halley's (3, 1, 3) at l = 1 (the paper's g_k(1) = 1); l_0 = 1e-15 stops after 6
    # iterations, 2 in the QR form and 4 in the Cholesky form
    assert T.qdwh_weights(1.0) == (3.0, 1.0, 3.0)
    ell, forms = T.QDWH_L0, []
    for _ in range(T.QDWH_MAX_ITER):
        a, b, c = T.qdwh_weights(ell)
        forms.append("qr" if c > T.QDWH_QR_ABOVE else "cholesky")
        ell = ell * (a + b * ell * ell) / (1 + c * ell * ell)
        if 1 - ell <= T.QDWH_TOL:
            break
    assert forms == ["qr", "qr", "cholesky", "cholesky", "cholesky", "cholesky"]


# qdwh against the paper: the user's answer of 2026-12-24, word for word
QDWH_NOTE_1 = ("反復の式・重み・ℓの更新・QRの形は、Nakatsukasa, Bai & Gygi (2010)の(3.3)(3.14)(3.15)(3.16)(4.6)と同じ。"
               "Choleskyの形は、同じ反復を(4.5)の形で計算したもの。c_k≤100でCholeskyに切り替えることは2010年の論文には"
               "なく、後の文献で提案されたもの（arXiv 1608.01164の2.2節が、その文献の[39]の提案として説明している。元の文献"
               "の本文は照合していない）。")
QDWH_NOTE_2 = ("止め方1−ℓ_{k+1}≤1e-14は、論文の止め方(3.21)ではなく、論文の評価‖X_k−U‖_2≤|1−ℓ_k|（ℓ_0がσ_min(X_0)の"
               "下界のとき）を使ったもの。ℓ_0=1e-15では、反復の回数は入力によらず6回（QR 2回、Cholesky 4回）。")


def test_02_f_qdwh_carries_the_two_notes_on_the_paper():
    assert T.QDWH_NOTES == (QDWH_NOTE_1, QDWH_NOTE_2)
    assert T.POLAR_IMPL_SETTINGS["qdwh"]["notes"] == [QDWH_NOTE_1, QDWH_NOTE_2]
    assert all("notes" not in T.POLAR_IMPL_SETTINGS[i] for i in T.POLAR_IMPLS if i != "qdwh")
    doc = inspect.cleandoc(T._qdwh.__doc__)  # Python 3.13 and later strip a docstring's indentation themselves
    one, two = doc.split("\n1. ", 1)[1].split("\n2. ", 1)
    assert "".join(x.strip() for x in one.splitlines()) == QDWH_NOTE_1
    assert "".join(x.strip() for x in two.splitlines()) == QDWH_NOTE_2


def test_02_c_the_48_matrices_make_two_batches_in_each_orientation():
    model = T.GPT(vocab_size=64, num_layers=T.NUM_LAYERS, model_dim=T.MODEL_DIM)
    mats = [p for p in model.blocks.parameters() if p.ndim == 2]
    assert len(mats) == 48
    wide = {k: len(v) for k, v in T._by_shape(mats, wide=True).items()}
    tall = {k: len(v) for k, v in T._by_shape(mats, wide=False).items()}
    assert wide == {(384, 384): 32, (384, 1536): 16} and tall == {(384, 384): 32, (1536, 384): 16}
    for groups in (T._by_shape(mats, wide=True), T._by_shape(mats, wide=False)):
        flips = sorted((i, f) for v in groups.values() for i, f, _ in v)
        assert [i for i, _ in flips] == list(range(48))
        assert sum(f for _, f in flips) == 8


def test_02_d_svd_cpu_uses_one_torch_thread_and_the_affinity_workers(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2}, raising=False)
    monkeypatch.setattr(T, "_svd_cpu_pool", None)
    seen, one = [], T._svd_one_cpu
    monkeypatch.setattr(T, "_svd_one_cpu", lambda x: (seen.append(torch.get_num_threads()), one(x))[1])
    threads = torch.get_num_threads()
    mats = [designed(24, 24, 1), designed(48, 24, 2), designed(24, 48, 3), designed(24, 24, 4)]
    out = T.polar_many("svd_cpu", mats)
    try:
        assert T._svd_cpu_pool._max_workers == 3 and seen == [1, 1, 1, 1] and torch.get_num_threads() == threads
        pool = T._svd_cpu_pool
        T.polar_many("svd_cpu", mats)
        assert T._svd_cpu_pool is pool  # made at the first use and kept
        for m, p in zip(mats, out):
            assert all(x <= TOL for x in quantities(m, p, T.polar_via_svd(m)))
    finally:
        T._svd_cpu_pool.shutdown()


def test_02_e_polar_many_refuses_other_inputs():
    with pytest.raises(ValueError, match="2-D float32"):
        T.polar_many("svd_batched", [torch.zeros(4, 4, dtype=torch.float64)])
    with pytest.raises(ValueError, match="is not one of"):
        T.polar_many("svd", [torch.zeros(4, 4)])
    assert T.polar_many("qdwh", []) == []


# ----------------------------------------------------------------------------- test 3: failures

def test_03_failures_raise():
    zero = torch.zeros(16, 32)
    with pytest.raises(T.PolarImplError, match="eigh_gram: an eigenvalue of X X\\^T is not > 0"):
        T.polar_many("eigh_gram", [designed(16, 32, 5), zero])
    with pytest.raises(T.PolarImplError, match="ns_converged: .* not met after 3 iterations"):
        T.polar_many("ns_converged", [designed(16, 32, 5)], ns_max_iter=3)
    # the same matrix converges under the fixed cap of 100
    assert len(T.polar_many("ns_converged", [designed(16, 32, 5)])) == 1


def test_03_b_qdwh_fails_on_nan_and_at_its_cap(monkeypatch):
    # ||X||_F = 0: NaN from the start, caught by the Cholesky form's check, or by the last check when every
    # iteration takes the QR form
    with pytest.raises(T.PolarImplError, match="qdwh: the Cholesky factorization of I \\+ c X\\^T X failed"):
        T.polar_many("qdwh", [torch.zeros(32, 16)])
    with monkeypatch.context() as m:
        m.setattr(T, "QDWH_QR_ABOVE", 0)
        with pytest.raises(T.PolarImplError, match="qdwh: P has NaN or Inf"):
            T.polar_many("qdwh", [torch.zeros(32, 16)])
        assert all(x <= TOL for x in quantities(designed(32, 16, 6), T.polar_many("qdwh", [designed(32, 16, 6)])[0],
                                                T.polar_via_svd(designed(32, 16, 6))))
    monkeypatch.setattr(T, "QDWH_MAX_ITER", 3)
    with pytest.raises(T.PolarImplError, match="qdwh: .* not met after 3 iterations"):
        T.polar_many("qdwh", [designed(32, 16, 6)])


# ----------------------------------------------------------------------------- test 4: the rule

def cand(name, ok=True, median=1.0, ok3=None):
    return dict(name=name, accept2=ok, accept3=ok if ok3 is None else ok3, median_s=median)


def test_04_the_rule_on_made_up_results():
    names = T.POLAR_IMPLS
    # the fastest that passed
    rows = [cand(names[0], median=0.5), cand(names[1], median=0.3), cand(names[2], median=0.4),
            cand(names[3], ok=False, median=0.1), cand(names[4], median=None), cand(names[5], ok=False, median=None)]
    assert P.choose(rows, 1.0)[0] == names[1]
    # none passed
    assert P.choose([cand(n, ok=False, median=0.1) for n in names], 1.0)[0] is None
    assert P.choose([cand(n, ok3=False, median=0.1) for n in names], 1.0)[0] is None
    # the fastest that passed is slower than the current method, or the same
    assert P.choose([cand(names[0], median=1.2)], 1.0)[0] is None
    assert P.choose([cand(names[0], median=1.0)], 1.0)[0] is None
    assert P.choose([cand(names[0], median=0.9), cand(names[1], median=1.0)], 1.0)[0] == names[0]
    # a method that raised (no time, or failed matrices) never passes
    assert P.choose([cand(names[2], median=None), cand(names[3], ok=False, median=0.01)], 1.0)[0] is None
    # the same median: the earlier in POLAR_IMPLS
    assert P.choose([cand(names[4], median=0.5), cand(names[2], median=0.5)], 1.0)[0] == names[2]
    # the current method without a time: none
    assert P.choose([cand(names[0], median=0.1)], None)[0] is None


# ----------------------------------------------------------------------------- test 5: a run without polar_impl

@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """train_exp07.py of 1e4afdb as a module of its own (git show, nothing written in the tree)."""
    src = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "show",
                          f"{BASE_COMMIT}:experiments/exp07_colab_abcd/train_exp07.py"],
                         capture_output=True, check=True).stdout
    assert hashlib.sha256(src).hexdigest() == TRAIN_BEFORE_SHA256
    path = tmp_path_factory.mktemp("train_1e4afdb") / "train_exp07.py"
    path.write_bytes(src)
    spec = importlib.util.spec_from_file_location("exp07_part10_train_1e4afdb", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


LINES = {1: ("svd", 0.0), 2: ("ns5", 0.0), 3: ("ns5", 0.95)}


def raw_run(line, **kw):
    polar, mu = LINES[line]
    r = dict(run_id=f"exp07-test-line{line}", polar=polar, mu=mu, batch_tokens=524288, lr_ref=0.018, aux_mult=1.0,
             warmup_steps=0, seed=1, microbatch_seqs=64, max_steps=382, data_dir="/content/exp07_data",
             reserved_files="/content/exp07_data/reserved_files.json", ewa_taus=[0.9, 0.95, 0.98, 0.99, 0.995, 0.998,
                                                                                 0.999],
             ewa_radius=["keep", "restore"], val_subset_m=4, val_microbatch_seqs=64, val_grid="ends",
             target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
             ckpt_grid=None, dump_step=382)
    r.update(kw)
    return r


def test_05_a_run_without_polar_impl_is_checked_and_hashed_as_at_1e4afdb(old):
    for line in LINES:
        raw = raw_run(line)
        new, before = T.validate_run(dict(raw)), old.validate_run(dict(raw))
        assert new == before and json.dumps(new) == json.dumps(before) and "polar_impl" not in new
        assert T.run_settings_sha256(new) == old.run_settings_sha256(before)
    assert T.RUN_OPTIONAL == old.RUN_OPTIONAL and T.RUN_KEYS == old.RUN_KEYS


def fixed_params(shapes, seed):
    g = torch.Generator().manual_seed(seed)
    ps = [torch.nn.Parameter(torch.randn(*s, generator=g) * 0.02) for s in shapes]
    grads = [torch.randn(*s, generator=g) for s in shapes]
    return ps, grads


SHAPES = ((24, 24), (48, 24), (24, 48), (24, 24), (48, 24))


def one_step(cls_mod, polar, mu, steps=1, seed=7, **kw):
    ps, grads = fixed_params(SHAPES, seed)
    opt = cls_mod.MuonH(ps, lr=0.018, mu=mu, polar=polar, compile_update=False, **kw)
    out = []
    for s in range(steps):
        for p, g in zip(ps, grads):
            p.grad = (g * (1 + s)).clone()
        opt.step()
        out.append(([p.detach().clone() for p in ps], [opt.state[p]["momentum"].clone() for p in ps],
                    [p.grad.clone() for p in ps]))
    return out, opt


def bits(t):
    return t.contiguous().view(torch.int32)


def test_05_b_muonh_without_polar_impl_is_1e4afdbs_bit_for_bit(old):
    for polar in ("svd", "ns5"):
        for mu in (0.0, 0.95):
            new, opt_new = one_step(T, polar, mu, steps=2)
            before, opt_old = one_step(old, polar, mu, steps=2)
            for (pn, mn, gn), (pb, mb, gb) in zip(new, before):
                for a, b in zip(pn + mn + gn, pb + mb + gb):
                    assert torch.equal(bits(a), bits(b)), (polar, mu)
            assert opt_new.param_groups[0].keys() == opt_old.param_groups[0].keys()
            assert opt_new.state_dict()["param_groups"] == opt_old.state_dict()["param_groups"]


# ----------------------------------------------------------------------------- test 6: a run with polar_impl

def test_06_validate_run_takes_polar_impl_on_line_1_only():
    for impl in T.POLAR_IMPLS:
        r = T.validate_run(raw_run(1, polar_impl=impl))
        assert r["polar_impl"] == impl
        assert T.run_settings_sha256(r) != T.run_settings_sha256(T.validate_run(raw_run(1)))
    for value in ("svd", "SVD_BATCHED", "", None, 1, True, ["qdwh"]):
        with pytest.raises(ValueError, match="polar_impl .* is not one of"):
            T.validate_run(raw_run(1, polar_impl=value))
    for line in (2, 3):
        with pytest.raises(ValueError, match="polar_impl 'qdwh' is given with polar 'ns5'"):
            T.validate_run(raw_run(line, polar_impl="qdwh"))
    with pytest.raises(ValueError, match="unknown keys \\['polar_implementation'\\]"):
        T.validate_run(raw_run(1, polar_implementation="qdwh"))


def test_06_b_muonh_with_a_candidate_steps_as_without_it(affinity):
    ref, opt_ref = one_step(T, "svd", 0.0)
    (pr, mr, gr), = ref
    for impl in CPU_IMPLS:
        out, opt = one_step(T, "svd", 0.0, polar_impl=impl)
        (pn, mn, gn), = out
        for a, b in zip(pn, pr):
            rel = float(torch.linalg.matrix_norm(a.double() - b.double()) / torch.linalg.matrix_norm(b.double()))
            assert rel <= TOL, (impl, rel)
        for a, b in zip(gn + mn, gr + mr):  # p.grad (C) and the momentum: the same bits
            assert torch.equal(bits(a), bits(b)), impl
        assert opt.polar_impl == impl and "polar_impl" not in opt.param_groups[0] and "polar_impl" not in opt.defaults
        assert opt.state_dict()["param_groups"] == opt_ref.state_dict()["param_groups"]
    ps, grads = fixed_params(SHAPES, 7)
    opt = T.MuonH(ps, lr=0.018, mu=0.0, polar="svd", compile_update=False, polar_impl="gesvda")
    for p, g in zip(ps, grads):
        p.grad = g.clone()
    with pytest.raises(T.PolarImplError, match="CUDA only"):
        opt.step()
    with pytest.raises(AssertionError):
        T.MuonH(ps, lr=0.018, mu=0.0, polar="ns5", compile_update=False, polar_impl="qdwh")


def test_06_c_with_momentum_the_candidate_takes_the_nesterov_input(affinity):
    ref, _ = one_step(T, "svd", 0.95, steps=2)
    out, _ = one_step(T, "svd", 0.95, steps=2, polar_impl="svd_batched")
    for (pn, mn, gn), (pr, mr, gr) in zip(out, ref):
        for a, b in zip(gn + mn, gr + mr):
            assert torch.equal(bits(a), bits(b))
        for a, b in zip(pn, pr):
            rel = float(torch.linalg.matrix_norm(a.double() - b.double()) / torch.linalg.matrix_norm(b.double()))
            assert rel <= TOL


# ----------------------------------------------------------------------------- test 7: a small CPU run

SEQ, VCS = 64, 2  # part 2's small runs: seq_len 64, one sequence a step, a val of 16 sequences


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_data(root, sizes, seed=0):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(root / names[-1], rng.integers(0, T.VOCAB_SIZE, size=n))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=8 * VCS * SEQ + 32))
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names,
                              "reserved": [{"name": "fineweb_train_000099.bin", "sha256": "0" * 64}]}))
    return root, js


@SLOW
def test_07_a_small_line_1_run_with_polar_impl(tmp_path, affinity):
    data, js = make_data(tmp_path / "d", [400])
    common = dict(polar="svd", mu=0.0, batch_tokens=SEQ, lr_ref=0.018, aux_mult=1.0, warmup_steps=0, seed=1,
                  microbatch_seqs=1, max_steps=2, data_dir=str(data), reserved_files=str(js), ewa_taus=[0.9],
                  ewa_radius=["keep"], val_subset_m=8, val_microbatch_seqs=1, val_grid="ends", target_loss=None,
                  fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None, ckpt_grid=None,
                  dump_step=2)
    runs = [T.validate_run(dict(common, run_id="with", polar_impl="svd_batched"), SEQ, VCS),
            T.validate_run(dict(common, run_id="without"), SEQ, VCS)]
    out = tmp_path / "out"
    res = T.run_all(runs, out, device=CPU, compile_on=False, process=dict(test=True), code="", seq_len=SEQ,
                    val_class_seqs=VCS, restore_check="always", on_nonfinite="stop_process", resume_every="none")
    assert [e["status"] for e in res] == ["complete", "complete"] and res.stopped is None
    cw = json.loads((out / "with" / "config.json").read_text())
    co = json.loads((out / "without" / "config.json").read_text())
    assert cw["run"]["polar_impl"] == "svd_batched" and "polar_impl" not in co["run"]
    assert cw["settings_sha256"] == T.run_settings_sha256(runs[0]) and co["settings_sha256"] == T.run_settings_sha256(
        runs[1])
    for key in ("cpu_model", "cpu_count", "cpu_affinity", "torch_num_threads", "torch_config", "torch_parallel_info"):
        assert key in cw["env"] and key in co["env"]
    dw = torch.load(out / "with" / "dump_step2.pt", map_location="cpu", weights_only=True)
    do = torch.load(out / "without" / "dump_step2.pt", map_location="cpu", weights_only=True)
    assert dw["polar_impl"] == "svd_batched" and "polar_impl" not in do
    assert set(dw) - set(do) == {"polar_impl"}
    # the same start, so the dumps' inputs of step 2 differ only by step 1's polar factors
    for n in do["names"]:
        a, b = dw["W_prev"][n].double(), do["W_prev"][n].double()
        assert float(torch.linalg.matrix_norm(a - b) / torch.linalg.matrix_norm(b)) <= TOL, n
    for f in out.rglob("*.pt"):
        f.unlink()


# ----------------------------------------------------------------------------- test 8: env_record

def test_08_env_record_has_the_cpu_and_blas_fields(old):
    new, before = T.env_record(CPU), old.env_record(CPU)
    assert {k: new[k] for k in before} == before
    added = set(new) - set(before)
    assert added == {"cpu_model", "cpu_count", "cpu_affinity", "torch_num_threads", "torch_config",
                     "torch_parallel_info"}
    assert new["cpu_count"] == os.cpu_count() and new["torch_num_threads"] == torch.get_num_threads()
    assert new["torch_config"] == torch.__config__.show()
    assert new["torch_parallel_info"] == torch.__config__.parallel_info()
    if hasattr(os, "sched_getaffinity"):
        assert new["cpu_affinity"] == len(os.sched_getaffinity(0))
    else:
        assert new["cpu_affinity"] is None
    json.dumps(new, allow_nan=False)


def test_08_b_the_cpu_model_is_proc_cpuinfos_first_model_name(monkeypatch):
    text = ("processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n\n"
            "processor\t: 1\nmodel name\t: Other CPU\n")

    def fake_open(path, *a, **k):
        if path == "/proc/cpuinfo":
            return io.StringIO(text)
        raise AssertionError(path)
    monkeypatch.setattr(T, "open", fake_open, raising=False)
    assert T._cpu_model() == "Intel(R) Xeon(R) CPU @ 2.20GHz"
    monkeypatch.setattr(T, "open", lambda *a, **k: (_ for _ in ()).throw(OSError("no /proc")), raising=False)
    assert T._cpu_model() is None
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 3}, raising=False)
    assert T.env_record(CPU)["cpu_affinity"] == 2


# ----------------------------------------------------------------------------- test 9: todo2_polar.py

DUMP_SHAPES = ((16, 16), (16, 16), (32, 16), (32, 16), (16, 32), (16, 32))


def write_dump(path, *, polar="ns5", mu=0.95, polar_impl=None, seed=11, zero=None):
    g = torch.Generator().manual_seed(seed)
    names = [f"blocks.{i}.w" for i in range(len(DUMP_SHAPES))]
    obj = dict(step=109, batch_start_token=108 * 64, batch_tokens=64, mu=mu, polar=polar, names=names)
    for key in ("W_prev", "M_prev", "G_raw", "C", "M"):
        obj[key] = {n: torch.randn(*s, generator=g) for n, s in zip(names, DUMP_SHAPES)}
    if zero is not None:
        obj["C"][names[zero]] = torch.zeros(DUMP_SHAPES[zero])
    if polar_impl is not None:
        obj["polar_impl"] = polar_impl
    torch.save(obj, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def run_tool(args, **kw):
    return P.main([str(a) for a in args], **kw)


def walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_keys(v)


@pytest.fixture
def test_mode(monkeypatch):
    monkeypatch.setenv("EXP07_TEST", "1")


def test_09_measure_writes_every_item(tmp_path, test_mode, affinity, capsys):
    dump, h = write_dump(tmp_path / "dump_step109.pt")
    out = tmp_path / "measure.json"
    assert run_tool(["measure", "--dump", dump, "--dump-sha256", h, "--out", out]) == 0
    res = json.loads(out.read_text())
    printed = capsys.readouterr().out
    assert printed.count("acceptance 2") == 7 and printed.strip().splitlines()[-1].startswith("chosen: ")
    assert res["tool"] == "todo2_polar.py" and res["command"] == "measure" and res["test_mode"] is True
    assert res["version"]["train_exp07"]["sha256"] == hashlib.sha256((EXP / "train_exp07.py").read_bytes()).hexdigest()
    assert res["version"]["todo2_polar"]["sha256"] == hashlib.sha256((EXP / "todo2_polar.py").read_bytes()).hexdigest()
    assert res["env"]["torch"] == torch.__version__ and "torch_config" in res["env"] and res["gpu"] is None
    assert res["precision"]["float32_matmul_precision"] == "highest"
    assert res["dump"]["path"] == str(dump.resolve()) and res["dump"]["sha256"] == h
    assert res["criteria"]["sv_minus_1_max"] == res["criteria"]["inner_rel"] == res["criteria"]["cur_rel"] == 1e-6
    assert res["n_inputs"] == 3 + 2 * len(DUMP_SHAPES)
    assert [m["name"] for m in res["methods"]] == ["current", *T.POLAR_IMPLS]
    assert [m["todo2"] for m in res["methods"]] == ["current", "B1a", "B1b", "B2", "B3a", "B3b", "B4"]
    for m in res["methods"]:
        assert m["settings"] == (P.CURRENT_SETTINGS if m["name"] == "current" else T.POLAR_IMPL_SETTINGS[m["name"]])
        assert len(m["matrices"]) == res["n_inputs"] and len(m["calls"]) == 5
        assert [c["group"] for c in m["calls"]] == ["random"] * 3 + ["C", "G_raw"]
        for r in m["matrices"]:
            assert {"input", "group", "shape", "sv_minus_1_max", "inner_rel", "cur_rel", "error", "accept2",
                    "accept3"} <= set(r)
        if m["name"] == "gesvda":  # CUDA only: every matrix fails and the time is null
            assert not m["accept2"] and not m["accept3"] and m["times_s"] is None and m["median_s"] is None
            assert {r["error"]["type"] for r in m["matrices"]} == {"PolarImplError"}
            assert m["time_error"]["type"] == "PolarImplError"
        else:
            assert m["accept2"] and m["accept3"], m["name"]
            assert len(m["times_s"]) == 5 and m["median_s"] == sorted(m["times_s"])[2]
    want = P.choose(res["methods"][1:], res["methods"][0]["median_s"])
    assert res["choice"]["polar_impl"] == want[0] and res["choice"]["reason"] == want[1]
    assert res["choice"]["current_median_s"] == res["methods"][0]["median_s"]
    assert not [k for k in walk_keys(res) if "loss" in str(k).lower()]  # no training loss is read or written


def test_09_b_measure_records_a_failing_candidate_and_goes_on(tmp_path, test_mode, affinity):
    """Test 3: ns_converged's smaller cap (the tests' argument) and eigh_gram on a zero C are recorded as failed; the
    other methods are measured."""
    dump, h = write_dump(tmp_path / "dump.pt", zero=0)
    out = tmp_path / "m.json"
    assert run_tool(["measure", "--dump", dump, "--dump-sha256", h, "--out", out], ns_max_iter=2) == 0
    res = json.loads(out.read_text())
    by = {m["name"]: m for m in res["methods"]}
    ns = by["ns_converged"]
    assert not ns["accept2"] and not ns["accept3"] and ns["median_s"] is None
    assert {r["error"]["type"] for r in ns["matrices"]} == {"PolarImplError"}
    assert all("not met after 2 iterations" in r["error"]["message"] for r in ns["matrices"])
    eg = by["eigh_gram"]
    c_call = [c for c in eg["calls"] if c["group"] == "C"][0]
    assert c_call["error"]["type"] == "PolarImplError" and "eigenvalue" in c_call["error"]["message"]
    assert all(not r["accept2"] for r in eg["matrices"] if r["group"] == "C")
    assert all(r["accept2"] and r["accept3"] for r in eg["matrices"] if r["group"] != "C")
    assert by["svd_batched"]["median_s"] is not None and len(by["svd_batched"]["matrices"]) == res["n_inputs"]
    assert res["choice"]["polar_impl"] not in ("ns_converged", "eigh_gram", "gesvda")


def test_09_c_a_wrong_sha256_or_an_existing_out_does_not_start(tmp_path, test_mode, capsys):
    dump, h = write_dump(tmp_path / "dump.pt")
    out = tmp_path / "m.json"
    for cmd in (["measure"], ["detcall", "--impls", "qdwh"], ["postcheck", "--impl", "qdwh"]):
        assert run_tool(cmd + ["--dump", dump, "--dump-sha256", "0" * 64, "--out", out]) == 2
        assert not out.exists() and "not --dump-sha256" in capsys.readouterr().err
    out.write_text("{}\n")
    assert run_tool(["measure", "--dump", dump, "--dump-sha256", h, "--out", out]) == 2
    assert out.read_text() == "{}\n" and "is not overwritten" in capsys.readouterr().err


def test_09_d_outside_the_test_mode_no_cuda_does_not_start(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("EXP07_TEST", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    dump, h = write_dump(tmp_path / "dump.pt")
    assert run_tool(["measure", "--dump", dump, "--dump-sha256", h, "--out", tmp_path / "m.json"]) == 2
    assert "no CUDA" in capsys.readouterr().err and not (tmp_path / "m.json").exists()
    # with CUDA, the float32 check is the next condition
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(T, "check_float32_precision", lambda: (_ for _ in ()).throw(RuntimeError("not highest")))
    assert run_tool(["measure", "--dump", dump, "--dump-sha256", h, "--out", tmp_path / "m.json"]) == 2
    assert "not highest" in capsys.readouterr().err
    # and outside the test mode the dump must hold the 48 MuonH matrices
    with pytest.raises(P.Refused, match="not the 48 MuonH matrices"):
        P.load_dump(dump, h)


def test_09_e_the_48_matrices_pass_the_dump_check(tmp_path, monkeypatch):
    monkeypatch.delenv("EXP07_TEST", raising=False)
    names = [f"m{i}" for i in range(48)]
    shapes = [(384, 384)] * 32 + [(1536, 384)] * 8 + [(384, 1536)] * 8
    obj = dict(names=names, G_raw={n: torch.empty(s) for n, s in zip(names, shapes)},
               C={n: torch.empty(s) for n, s in zip(names, shapes)})
    monkeypatch.setattr(P.T, "sha256_file", lambda path: "a" * 64)
    monkeypatch.setattr(P.torch, "load", lambda *a, **k: obj)
    path = tmp_path / "d.pt"
    path.write_bytes(b"x")
    assert P.load_dump(path, "a" * 64)[0] is obj
    obj["C"]["m0"] = torch.empty(1536, 384)
    with pytest.raises(P.Refused, match="C shapes"):
        P.load_dump(path, "a" * 64)


def test_09_f_detcall_in_the_deterministic_mode(tmp_path, test_mode, affinity, capsys):
    dump, h = write_dump(tmp_path / "dump.pt")
    out = tmp_path / "det.json"
    assert run_tool(["detcall", "--dump", dump, "--dump-sha256", h, "--impls", "svd_batched,qdwh,gesvda",
                     "--out", out]) == 0
    res = json.loads(out.read_text())
    assert res["deterministic"]["cublas_workspace_config"] == ":4096:8"
    assert res["deterministic"]["deterministic_algorithms"] is True
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and torch.are_deterministic_algorithms_enabled()
    assert [(m["name"], m["raised"]) for m in res["methods"]] == [
        ("current", False), ("svd_batched", False), ("qdwh", False), ("gesvda", True)]
    assert res["methods"][3]["error"]["type"] == "PolarImplError"
    assert res["dump"]["sha256"] == h and "env" in res and "version" in res
    for bad in ("svd", "qdwh,qdwh", ""):
        with pytest.raises(SystemExit):
            run_tool(["detcall", "--dump", dump, "--dump-sha256", h, "--impls", bad, "--out", tmp_path / "x.json"])


def test_09_g_postcheck(tmp_path, test_mode, affinity):
    dump, h = write_dump(tmp_path / "dump_step382.pt", polar="svd", mu=0.0, polar_impl="qdwh")
    out = tmp_path / "post.json"
    assert run_tool(["postcheck", "--dump", dump, "--dump-sha256", h, "--impl", "qdwh", "--out", out]) == 0
    res = json.loads(out.read_text())
    assert res["passed"] is True and res["polar_impl"] == "qdwh" and res["todo2"] == "B3b"
    assert len(res["matrices"]) == len(DUMP_SHAPES) and all(r["accept2"] and r["accept3"] for r in res["matrices"])
    assert all(r["input"].startswith("G_raw/") for r in res["matrices"])
    assert res["settings"] == T.POLAR_IMPL_SETTINGS["qdwh"] and res["criteria"]["cur_rel"] == 1e-6
    # a dump of another polar_impl, of line 3, or without polar_impl does not start
    for kw, impl in ((dict(polar="svd", mu=0.0, polar_impl="qdwh"), "svd_batched"),
                     (dict(polar="ns5", mu=0.95, polar_impl="qdwh"), "qdwh"),
                     (dict(polar="svd", mu=0.95, polar_impl="qdwh"), "qdwh"),
                     (dict(polar="svd", mu=0.0), "qdwh")):
        d, hh = write_dump(tmp_path / "other.pt", **kw)
        o = tmp_path / "o.json"
        assert run_tool(["postcheck", "--dump", d, "--dump-sha256", hh, "--impl", impl, "--out", o]) == 2
        assert not o.exists()


def test_09_h_postcheck_fails_when_a_matrix_fails(tmp_path, test_mode, affinity):
    dump, h = write_dump(tmp_path / "dump.pt", polar="svd", mu=0.0, polar_impl="ns_converged")
    out = tmp_path / "post.json"
    assert run_tool(["postcheck", "--dump", dump, "--dump-sha256", h, "--impl", "ns_converged", "--out", out],
                    ns_max_iter=2) == 0
    res = json.loads(out.read_text())
    assert res["passed"] is False and res["failed2"] == res["failed3"] == len(DUMP_SHAPES)
    assert res["error"]["type"] == "PolarImplError"


def test_09_i_the_cur_quantity_is_relative_to_the_current_method():
    m = designed(32, 16, 9)
    p = T.polar_via_svd(m)
    q = p.clone()
    q[0, 0] += 1e-3
    j = P.judge(m, q, p)
    want = 1e-3 / float(torch.linalg.matrix_norm(p.double()))
    assert j["cur_rel"] == pytest.approx(want, rel=1e-3) and not j["accept3"]
    bad = p.clone()
    bad[1, 1] = math.nan
    j = P.judge(m, bad, p)
    assert not j["accept2"] and not j["accept3"] and j["judge_error"] == "P has NaN or Inf"
    assert P.judge(m, p, None)["accept3"] is False
