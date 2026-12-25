"""exp07 part 14a, commit 30 (the request of 2026-12-25, sec. 7.1 item 2): train_exp07.py's line 1 polar input that is
not finite (part 14a (w)) and the run key common_step (part 14a (x), todo3.md rule X). CPU only, no GPU, no network,
compile off.

Test 1 reads train_exp07.py of commit 29 (63a8bfc) with git show (nothing is written in the tree) and compares runs
without common_step with it. The rule X runs train #37's model at seq_len 64 (one sequence a step, a val of 16
sequences) on data made so that the val loss falls and then rises: the first training file holds 200 tokens of 5
symbols, the val file the same 5 symbols, the second training file 5 other symbols. A reference run (target 0, never
reached) gives the raw val loss of every step; each case takes its common step C and its target from those losses,
as midpoints between two of them, so the case is the same whatever the losses are. Checkpoints of the full-size model
are large, so every run's .pt files are deleted as soon as the run (and its resume) is over. This file imports no other
part's test file. Tests that train are marked SLOW and skipped with EXP07_QUICK=1.
"""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TRAIN = EXP / "train_exp07.py"
BASE_COMMIT = "63a8bfc"  # commit 29
TRAIN_BEFORE_SHA256 = "2a631139412e6d133c3e72e0e45d2677e1ff31a41da0cc18fe708cf4e7f1c86f"  # train_exp07.py at commit 29
CPU = torch.device("cpu")
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load_train():
    spec = importlib.util.spec_from_file_location("exp07_part14a_train_exp07", TRAIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load_train()
SEQ = 64
VCS = 2
B = SEQ
T0 = 64
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def reserved(root, names):
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names,
                              "reserved": [{"name": "fineweb_train_000099.bin", "sha256": "0" * 64}]}))
    return js


def make_data(root, sizes, *, seed=0):
    """Random tokens of the whole vocabulary (as test_exp07_part12a.make_data)."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(root / names[-1], rng.integers(0, M.VOCAB_SIZE, size=n))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, M.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    return SimpleNamespace(dir=root, json=reserved(root, names), names=names)


def curve_data(root):
    """The val loss falls while the first file (5 symbols, the val's) is learnt and rises once the second (5 other
    symbols) is: seed 1 reads the files in name order."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    names = ["fineweb_train_000001.bin", "fineweb_train_000002.bin"]
    write_shard(root / names[0], rng.integers(0, 5, size=200))
    write_shard(root / names[1], rng.integers(1000, 1005, size=1200))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, 5, size=VAL_FILE_TOKENS))
    assert M.data_order(names, 1) == names
    return SimpleNamespace(dir=root, json=reserved(root, names), names=names)


BASE = dict(polar="ns5", mu=0.95, batch_tokens=B, lr_ref=0.018, aux_mult=1.0, warmup_steps=0, seed=1, microbatch_seqs=1,
            max_steps=3, ewa_taus=[0.9], ewa_radius=["restore"], val_subset_m=8, val_microbatch_seqs=1, val_grid="grid",
            target_loss=10.9, fine_margin=0.1, fine_from_start=False, stop_at_target=True, stop_versions=None,
            ckpt_grid=8)


def raw_spec(rid, data, **kw):
    r = dict(BASE, run_id=rid, data_dir=str(data.dir), reserved_files=str(data.json))
    r.update(kw)
    return r


def run_all(mod, runs, out, **kw):
    kw.setdefault("on_nonfinite", "stop_process")
    kw.setdefault("resume_every", "none")
    return mod.run_all(runs, out, device=CPU, compile_on=False, process=dict(test=True), code="", seq_len=SEQ,
                       val_class_seqs=VCS, restore_check="always", **kw)


def rows(path):
    return M.read_jsonl(path)


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


def files_of(d):
    d = Path(d)
    return sorted(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file()) if d.is_dir() else []


def no_seconds(rs):
    out = []
    for r in rs:
        r = {k: v for k, v in r.items() if k not in ("seconds", "train_time_s")}
        r["versions"] = {name: None if e is None else {k: v for k, v in e.items() if k != "seconds"}
                         for name, e in r["versions"].items()}
        out.append(r)
    return out


def stop_at(event, step):
    def hook(e, s):
        if (e, s) == (event, step):
            raise KeyboardInterrupt
    return hook


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """train_exp07.py of commit 29 as a module of its own (git show, nothing written in the tree)."""
    src = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "show",
                          f"{BASE_COMMIT}:experiments/exp07_colab_abcd/train_exp07.py"],
                         capture_output=True, check=True).stdout
    assert hashlib.sha256(src).hexdigest() == TRAIN_BEFORE_SHA256
    path = tmp_path_factory.mktemp("train_c29") / "train_exp07.py"
    path.write_bytes(src)
    spec_ = importlib.util.spec_from_file_location("exp07_part14a_train_c29", path)
    mod = importlib.util.module_from_spec(spec_)
    sys.modules[spec_.name] = mod
    spec_.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- runs without common_step: as before

NO_KEY_RUNS = [
    dict(BASE),
    dict(BASE, polar="svd", mu=0.0, polar_impl="ns_converged", val_grid="ends", ckpt_grid=None, target_loss=None,
         fine_margin=None, stop_at_target=False),
    dict(BASE, polar="svd", mu=0.0, polar_impl="svd_batched"),
    dict(BASE, polar="ns5", mu=0.0, val_grid="ends", ckpt_grid=None, target_loss=None, fine_margin=None,
         stop_at_target=False, extra_val=[dict(step=2, subset_m=1, versions=["raw"])], timing=True),
    dict(BASE, fine_from_start=True, stop_versions=["ewa0.9:restore"], ckpt_grid=4, max_steps=9),
]


@pytest.mark.parametrize("i", range(len(NO_KEY_RUNS)))
def test_01_validate_run_and_the_settings_sha_are_commit_29s_without_the_key(old, i):
    run = dict(NO_KEY_RUNS[i], run_id=f"K{i}", data_dir="/d", reserved_files="/r.json")
    new_v, old_v = M.validate_run(dict(run), SEQ, VCS), old.validate_run(dict(run), SEQ, VCS)
    assert new_v == old_v and "common_step" not in new_v
    assert M.run_settings_sha256(new_v) == old.run_settings_sha256(old_v)
    assert M.VAL_KINDS == ("initial", "coarse", "fine", "ckpt", "common", "final", "extra")
    assert M.RUN_IF_GIVEN == ("polar_impl", "common_step") and old.RUN_IF_GIVEN == ("polar_impl",)


@SLOW
@pytest.mark.parametrize("label, kw", [
    ("line3", dict()),
    ("line1_svd_batched", dict(polar="svd", mu=0.0, polar_impl="svd_batched")),
])
def test_01_b_a_small_run_without_the_key_is_commit_29s_bit_for_bit(old, tmp_path, label, kw):
    data = make_data(tmp_path / "data", [300, 300])
    got = {}
    try:
        for name, mod in (("new", M), ("old", old)):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(mod, "GRID_T0", T0)
                res = run_all(mod, [mod.validate_run(raw_spec("P", data, **kw), SEQ, VCS)], tmp_path / name)
            assert res.exit_code == 0 and res[0]["status"] == "complete", name
            d = tmp_path / name / "P"
            end = json.loads((d / "end.json").read_text())
            cfg = json.loads((d / "config.json").read_text())
            got[name] = dict(val=no_seconds(rows(d / "val.jsonl")), params=end["final_params_sha256"],
                             end={k: end[k] for k in ("status", "stop_reason", "steps", "S")}, stop=cfg["stop"],
                             loss=(d / "train_loss.jsonl").read_text(), files=files_of(d))
            assert "common" not in end and "common_step" not in cfg["stop"]
            drop_pt(tmp_path / name)
        assert got["new"] == got["old"]
        measured(f"test 1b {label} final_params_sha256", got["new"]["params"])
    finally:
        drop_pt(tmp_path)


def _muonh_pair(old, mu, impl="ns_converged"):
    g = torch.Generator().manual_seed(7)
    shapes = [(64, 256), (256, 64), (64, 64), (96, 32)]
    init = [torch.randn(*s, generator=g) for s in shapes]
    grads = [[torch.randn(*s, generator=g) for s in shapes] for _ in range(2)]
    out = {}
    for name, mod in (("new", M), ("old", old)):
        ps = [torch.nn.Parameter(x.clone()) for x in init]
        opt = mod.MuonH(ps, lr=0.05, mu=mu, polar="svd", compile_update=False, polar_impl=impl)
        out[name] = (ps, opt)
    return out, grads


@pytest.mark.parametrize("mu", [0.0, 0.95])
def test_01_c_muonh_with_ns_converged_two_steps_are_commit_29s(old, mu):
    pair, grads = _muonh_pair(old, mu)
    for k in range(2):
        for name, (ps, opt) in pair.items():
            for p, gr in zip(ps, grads[k]):
                p.grad = gr.clone()
            opt.step()
    (pn, on), (po, oo) = pair["new"], pair["old"]
    for a, b in zip(pn, po):
        assert torch.equal(a, b)
    for a, b in zip(pn, po):
        assert torch.equal(on.state[a]["momentum"], oo.state[b]["momentum"]) and torch.equal(a.grad, b.grad)


# ----------------------------------------------------------------------------- (w) a polar input that is not finite

@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_02_a_polar_input_that_is_not_finite_raises_nonfinite_before_polar_many(old, monkeypatch, bad):
    pair, grads = _muonh_pair(old, 0.0)
    ps, opt = pair["new"]
    before = [p.detach().clone() for p in ps]
    called = []
    monkeypatch.setattr(M, "polar_many", lambda *a, **k: called.append(1))
    for p, gr in zip(ps, grads[0]):
        p.grad = gr.clone()
    ps[2].grad[3, 5] = bad
    with pytest.raises(M.NonFinite, match=r"polar input C has NaN or Inf in 1 of 4 matrices \(polar_impl "
                                          r"ns_converged\); polar_many was not called"):
        opt.step()
    assert called == [] and all(torch.equal(p, b) for p, b in zip(ps, before))


@SLOW
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_02_b_a_small_line_1_run_ends_nonfinite(tmp_path, bad):
    """A gradient hook makes one MuonH matrix's gradient not finite; the run ends nonfinite (not exception, which
    PolarImplError would give), naming polar_impl, and the next run of the list starts with next_run."""
    data = make_data(tmp_path / "data", [300, 300])

    def on_start(model, optimizers):
        p = optimizers[1].param_groups[0]["params"][0]
        p.register_hook(lambda g: torch.full_like(g, bad))
    runs = [M.validate_run(raw_spec("N", data, polar="svd", mu=0.0, polar_impl="ns_converged", max_steps=2), SEQ,
                           VCS)]
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "GRID_T0", T0)
            res = run_all(M, runs, tmp_path / "out", on_start=on_start, on_nonfinite="next_run")
        end = json.loads((tmp_path / "out/N/end.json").read_text())
        assert end["status"] == "nonfinite" and end["steps"] == 0 and res.exit_code == 0
        assert "polar input C has NaN or Inf" in end["error"] and "ns_converged" in end["error"]
    finally:
        drop_pt(tmp_path)


# ----------------------------------------------------------------------------- (x) common_step's checks

def _common_run(**kw):
    r = dict(BASE, run_id="X", data_dir="/d", reserved_files="/r.json", max_steps=10, common_step=4,
             stop_at_target=False, stop_versions=["raw"], ckpt_grid=4, fine_from_start=True)
    r.update(kw)
    return r


def test_03_common_step_is_checked():
    ok = M.validate_run(_common_run(), SEQ, VCS)
    assert ok["common_step"] == 4 and M.run_settings_sha256(ok) != M.run_settings_sha256(
        M.validate_run({k: v for k, v in _common_run().items() if k != "common_step"}, SEQ, VCS))
    M.validate_run(_common_run(common_step=1), SEQ, VCS)
    M.validate_run(_common_run(common_step=9), SEQ, VCS)
    for value in (0, 10, 11, -1, 4.0, 4.5, True, "4", None):
        with pytest.raises(ValueError, match=r"common_step .* is not an integer in \[1, max_steps 10\)"):
            M.validate_run(_common_run(common_step=value), SEQ, VCS)
    for kw, why in ((dict(target_loss=None, fine_margin=None), "needs target_loss not null"),
                    (dict(stop_at_target=True), "needs stop_at_target false"),
                    (dict(val_grid="ends", fine_from_start=False, fine_margin=None), 'needs val_grid "grid"'),
                    (dict(ckpt_grid=None), "needs ckpt_grid not null"),
                    (dict(stop_versions=None), "needs stop_versions not null")):
        with pytest.raises(ValueError, match="common_step .*" + why):
            M.validate_run(_common_run(**kw), SEQ, VCS)


def test_03_b_val_rows_needed_counts_the_common_step(monkeypatch):
    """(vi): step 5 is on no grid of B = 64 tokens from T0 = 64 (coarse and ckpt_grid 4: 1, 2, 3, 4, 6, 8)."""
    monkeypatch.setattr(M, "GRID_T0", T0)
    run = M.validate_run(_common_run(common_step=5, fine_from_start=False, fine_margin=None), SEQ, VCS)
    assert M.grid_steps(B, 10, 4) == [1, 2, 3, 4, 6, 8]
    assert M.val_rows_needed(run, 5, None) == (True, {})
    without = M.validate_run({k: v for k, v in _common_run(fine_from_start=False, fine_margin=None).items()
                              if k != "common_step"}, SEQ, VCS)
    assert M.val_rows_needed(without, 5, None) == (False, {})
    assert M.val_rows_needed(run, 7, None) == (False, {}) and M.val_rows_needed(run, 6, None) == (True, {})


# ----------------------------------------------------------------------------- (x) rule X in small runs

XKW = dict(lr_ref=0.1, aux_mult=64.0, max_steps=11, val_grid="grid", fine_margin=None, fine_from_start=True,
           stop_at_target=False, stop_versions=["raw"], ckpt_grid=4)


def xspec(rid, data, C, target, **kw):
    return M.validate_run(raw_spec(rid, data, **dict(XKW, common_step=C, target_loss=target, **kw)), SEQ, VCS)


def record(out, rid):
    d = Path(out) / rid
    end = json.loads((d / "end.json").read_text())
    return SimpleNamespace(end=end, val=rows(d / "val.jsonl"), cfg=json.loads((d / "config.json").read_text()),
                           ckpts=sorted(int(f.stem[len("step"):]) for f in (d / "ckpt").glob("step*.pt")),
                           loss=(d / "train_loss.jsonl").read_text())


def raw_losses(val):
    return {r["step"]: r["versions"]["raw"]["loss"] for r in val if "extra" not in r["kinds"]}


@pytest.fixture(scope="module")
def rulex(tmp_path_factory):
    if os.environ.get("EXP07_QUICK") == "1":
        pytest.skip("EXP07_QUICK=1 skips the slow tests")
    root = tmp_path_factory.mktemp("exp07p14ax")
    ns = SimpleNamespace(root=root)
    try:
        data = curve_data(root / "data")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "GRID_T0", T0)
            ns.grid = M.grid_steps(B, 11, 4)  # the coarse grid and ckpt_grid 4
            assert ns.grid == [1, 2, 3, 4, 6, 8]
            # the reference and case (iii): the target 0 is never reached
            run_all(M, [xspec("ref", data, 5, 0.0)], root / "ref")
            ns.ref = record(root / "ref", "ref")
            drop_pt(root / "ref")
            L = raw_losses(ns.ref.val)
            assert sorted(L) == list(range(12))
            m = min(range(1, 12), key=lambda s: L[s])
            # the data's shape: falling to m, then rising to the end
            assert 4 <= m <= 8 and all(L[s] > L[s + 1] for s in range(m)) and all(L[s] < L[s + 1]
                                                                                 for s in range(m, 11))
            ns.L, ns.m = L, m
            # (i) below at C - 1 and C, C = m - 2, off the grid of fine_from_start false (only C's val and checkpoint
            # come from the key)
            ns.C1, ns.t1 = m - 2, (L[m - 3] + L[m - 4]) / 2
            run_all(M, [xspec("i", data, ns.C1, ns.t1, fine_from_start=False)], root / "i")
            ns.i = record(root / "i", "i")
            drop_pt(root / "i")
            # (ii) first below at C + 1: extended, then target_reached
            ns.C2, ns.t2 = m - 2, (L[m - 2] + L[m - 1]) / 2
            run_all(M, [xspec("ii", data, ns.C2, ns.t2)], root / "ii")
            ns.ii = record(root / "ii", "ii")
            drop_pt(root / "ii")
            # (iv) below at m only, above again at C = m + 2: not extended
            ns.C4, ns.t4 = m + 2, (L[m] + min(L[m - 1], L[m + 1])) / 2
            run_all(M, [xspec("iv", data, ns.C4, ns.t4)], root / "iv")
            ns.iv = record(root / "iv", "iv")
            drop_pt(root / "iv")
            # (v) before C: (iv) with a state at m + 1, stopped after step m + 2's training and resumed from the slot
            spec_v = xspec("v1", data, ns.C4, ns.t4)
            ns.v1_break = run_all(M, [spec_v], root / "v1", state_at_steps=[m + 1], hook=stop_at("step", m + 2))
            ns.v1_res = run_all(M, [spec_v], root / "v1", resume_from_slots=root / "v1/v1/resume",
                                state_at_steps=[m + 1])
            ns.v1 = record(root / "v1", "v1")
            ns.v1_resume = json.loads((root / "v1/v1/config.resume1.json").read_text())["resume"]
            drop_pt(root / "v1")
            # (v) after C: C = m - 2 and first below at m; the run without a break, and one with a state at m - 1,
            # stopped after step m's training and resumed
            ns.C5, ns.t5 = m - 2, (L[m - 1] + L[m]) / 2
            run_all(M, [xspec("u5", data, ns.C5, ns.t5)], root / "u5")
            ns.u5 = record(root / "u5", "u5")
            drop_pt(root / "u5")
            spec_r = xspec("u5", data, ns.C5, ns.t5)
            ns.r5_break = run_all(M, [spec_r], root / "r5", state_at_steps=[m - 1], hook=stop_at("step", m))
            ns.r5_res = run_all(M, [spec_r], root / "r5", resume_from_slots=root / "r5/u5/resume",
                                state_at_steps=[m - 1])
            ns.r5 = record(root / "r5", "u5")
            ns.r5_resume = json.loads((root / "r5/u5/config.resume1.json").read_text())["resume"]
            drop_pt(root / "r5")
        measured("rule X reference raw val losses", {s: round(x, 5) for s, x in L.items()})
        yield ns
    finally:
        drop_pt(root)


def kinds_at(val, step):
    return [r["kinds"] for r in val if r["step"] == step and "extra" not in r["kinds"]]


def same_losses(rec, ref_L):
    """The case's raw val losses are the reference's at the same steps (the target and C change no training)."""
    got = raw_losses(rec.val)
    assert got == {s: ref_L[s] for s in got}


@SLOW
def test_04_iii_never_below_runs_to_max_steps_without_S(rulex):
    x = rulex.ref
    assert x.end["status"] == "complete" and x.end["stop_reason"] == "max_steps" and x.end["steps"] == 11
    assert x.end["S"] == {"raw": None}
    assert x.end["common"] == dict(step=5, reached=True, crossed_by_common_step=False, extended=True)
    assert x.cfg["stop"]["common_step"] == 5
    assert kinds_at(x.val, 5) == [["fine", "ckpt", "common"]] and 5 in x.ckpts and x.ckpts[-1] == 11


@SLOW
def test_04_i_below_before_C_stops_at_C(rulex):
    x, C = rulex.i, rulex.C1
    assert rulex.L[C - 1] < rulex.t1 < rulex.L[C - 2] and rulex.L[C] < rulex.t1
    assert x.end["status"] == "complete" and x.end["stop_reason"] == "common_step" and x.end["steps"] == C
    assert x.end["common"] == dict(step=C, reached=True, crossed_by_common_step=True, extended=False)
    assert x.end["S"]["raw"] is not None and C - 2 < x.end["S"]["raw"] <= C - 1
    # fine_from_start false and no fine_margin: the coarse grid, and C's val and checkpoint, which only the key gives
    grid = rulex.grid
    assert C not in grid and [r["step"] for r in x.val] == [0] + [s for s in grid if s < C] + [C]
    assert kinds_at(x.val, C) == [["ckpt", "common", "final"]]
    assert x.ckpts == [s for s in grid if s < C] + [C] and x.ckpts[-1] == C
    same_losses(x, rulex.L)


@SLOW
def test_04_ii_not_below_by_C_is_extended_to_target_reached(rulex):
    x, C = rulex.ii, rulex.C2
    assert rulex.L[C + 1] < rulex.t2 < min(rulex.L[s] for s in range(C + 1))
    assert x.end["status"] == "complete" and x.end["stop_reason"] == "target_reached" and x.end["steps"] == C + 1
    assert x.end["common"] == dict(step=C, reached=True, crossed_by_common_step=False, extended=True)
    assert C < x.end["S"]["raw"] <= C + 1
    want = {"fine", "ckpt", "common"} | ({"coarse"} if C in rulex.grid else set())
    assert kinds_at(x.val, C) == [[k for k in M.VAL_KINDS if k in want]] and C in x.ckpts and x.ckpts[-1] == C + 1
    assert kinds_at(x.val, C + 1)[0][-1] == "final"
    same_losses(x, rulex.L)


@SLOW
def test_04_iv_below_and_back_above_by_C_is_not_extended(rulex):
    x, C, m = rulex.iv, rulex.C4, rulex.m
    assert rulex.L[m] < rulex.t4 and all(rulex.L[s] > rulex.t4 for s in range(C + 1) if s != m)
    assert x.end["status"] == "complete" and x.end["stop_reason"] == "common_step" and x.end["steps"] == C
    assert x.end["common"] == dict(step=C, reached=True, crossed_by_common_step=True, extended=False)
    assert m - 1 < x.end["S"]["raw"] <= m and x.ckpts[-1] == C
    assert kinds_at(x.val, C)[0][-2:] == ["common", "final"] and "ckpt" in kinds_at(x.val, C)[0]
    same_losses(x, rulex.L)


@SLOW
def test_04_v_a_resume_from_the_slots_before_and_after_C_stops_as_the_run_without_a_break(rulex):
    m = rulex.m
    for brk, res, x, want, step, rec in ((rulex.v1_break, rulex.v1_res, rulex.v1, rulex.iv, m + 1, rulex.v1_resume),
                                          (rulex.r5_break, rulex.r5_res, rulex.r5, rulex.u5, m - 1, rulex.r5_resume)):
        assert brk.exit_code == 130 and brk[0]["status"] == "stopped_by_user"
        assert res.exit_code == 0 and rec["slot"] == "a" and rec["step"] == step
        assert {k: x.end[k] for k in ("status", "stop_reason", "steps", "S", "common", "final_params_sha256")} == {
            k: want.end[k] for k in ("status", "stop_reason", "steps", "S", "common", "final_params_sha256")}
        assert no_seconds(x.val) == no_seconds(want.val) and x.loss == want.loss and x.ckpts == want.ckpts
    # before C: the run crossed at m, broke after m + 2's training, resumed at m + 1 and stopped at C = m + 2
    assert rulex.v1.end["stop_reason"] == "common_step" and rulex.v1.end["steps"] == rulex.C4 == m + 2
    # after C: resumed at m - 1 > C = m - 2, target_reached at m
    assert rulex.u5.end["stop_reason"] == "target_reached" and rulex.u5.end["steps"] == m
    assert rulex.u5.end["common"] == dict(step=m - 2, reached=True, crossed_by_common_step=False, extended=True)
