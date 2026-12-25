"""exp07 part 2 (the request of 2026-12-22, sec. 5): train_exp07.py's EWA copies, val classes and grids, stopping
rules and planner (part 2b), and its checkpoints, resume state, mirror and resume (part 2c). CPU only, no GPU, no
network, compile off. The tests 1 and 2 of sec. 5 are in test_exp07_part1.py (part 2a).

The runs are small: seq_len 64, one sequence a step, and a val of 16 sequences (2 per class), as sec. 5 allows; the
training defaults stay #37's. A run on the token grid sets GRID_T0 to 64 tokens, so that the grid's points fall within
a few steps; the grid's formula at #37's T_0 is checked by itself (test 6). Tests that train are marked SLOW and
skipped with EXP07_QUICK=1. Tolerances are the request's and are not loosened here.
"""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: earlier tests in the same process leave TF32, CUBLAS_WORKSPACE_CONFIG and deterministic
# algorithms on; full float32 and those off for this module and each test, and the state found put back after
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / "experiments" / "exp07_colab_abcd" / "train_exp07.py"
CPU = torch.device("cpu")
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load():
    # an explicit path and a name used nowhere else in the repo, so no other copy can be imported in its place
    spec = importlib.util.spec_from_file_location("exp07_part2_train_exp07", TRAIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load()
SEQ = 64  # seq_len in these tests
VCS = 2  # val sequences per class: 16 val sequences
B = SEQ  # one sequence a step (a CPU step of 64 tokens takes about 1.5 s)
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30  # the val, the 2 more tokens #37's loader reads, and some to spare


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_data(root, sizes, *, seed=0, val_tokens=VAL_FILE_TOKENS):
    """A training folder of fake shards, a val file, and the reserved_files.json beside the folder."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(root / names[-1], rng.integers(0, M.VOCAB_SIZE, size=n))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, M.VOCAB_SIZE, size=val_tokens))
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names,
                              "reserved": [{"name": "fineweb_train_000099.bin", "sha256": "0" * 64}]}))
    return SimpleNamespace(dir=root, json=js, names=names)


BASE = dict(polar="ns5", mu=0.95, batch_tokens=B, lr_ref=0.018, aux_mult=1.0, warmup_steps=0, seed=1, microbatch_seqs=1,
            max_steps=2, ewa_taus=[0.9], ewa_radius=["keep"], val_subset_m=8, val_microbatch_seqs=1, val_grid="ends",
            target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
            ckpt_grid=None)
NEW_KEYS = ("ewa_taus", "ewa_radius", "val_subset_m", "val_microbatch_seqs", "val_grid", "target_loss", "fine_margin",
            "fine_from_start", "stop_at_target", "stop_versions", "ckpt_grid")


def raw_spec(rid, data, **kw):
    r = dict(BASE, run_id=rid, data_dir=str(data.dir), reserved_files=str(data.json))
    r.update(kw)
    return r


def spec(rid, data, **kw):
    return M.validate_run(raw_spec(rid, data, **kw), SEQ, VCS)


def run_all(runs, out, **kw):
    kw.setdefault("on_nonfinite", "stop_process")
    kw.setdefault("resume_every", "none")
    return M.run_all(runs, out, device=CPU, compile_on=False, process=dict(test=True), code="", seq_len=SEQ,
                     val_class_seqs=VCS, restore_check="always", **kw)


def rec(out, rid):
    d = Path(out) / rid
    return SimpleNamespace(config=json.loads((d / "config.json").read_text()),
                           end=json.loads((d / "end.json").read_text()), loss=M.read_jsonl(d / "train_loss.jsonl"),
                           val=M.read_jsonl(d / "val.jsonl"), dir=d)


def fsha(tensors):
    """SHA-256 of tensors' float32 bytes, in order."""
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().float().contiguous().reshape(-1).numpy().tobytes())
    return h.hexdigest()


def main_rows(rows):
    return [r for r in rows if "extra" not in r["kinds"]]


def drop_pt(root):
    """Part 2c's runs write checkpoints and resume states of #37's full-size model (0.2 and 0.7 GB): the tests delete
    their .pt files (and .pt.tmp) when they end, and nothing else."""
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


# ----------------------------------------------------------------------------- part 2b (c): the run keys

def test_the_new_keys_have_no_default(tmp_path):
    data = make_data(tmp_path / "d", [200])
    full = raw_spec("K", data)
    assert set(NEW_KEYS) <= set(M.RUN_KEYS) and "val_every" not in M.RUN_KEYS
    assert set(M.RUN_OPTIONAL) == {"timing", "dump_step", "extra_val"}
    for key in NEW_KEYS:
        with pytest.raises(ValueError, match=f"missing \\['{key}'\\]"):
            M.validate_run({k: v for k, v in full.items() if k != key}, SEQ, VCS)
    with pytest.raises(ValueError, match="unknown keys \\['val_every'\\]"):
        M.validate_run(dict(full, val_every=1), SEQ, VCS)
    assert spec("K", data)["extra_val"] == []
    assert M.version_names([0.9, 0.995], ["keep", "restore"]) == [
        "raw", "ewa0.9:keep", "ewa0.9:restore", "ewa0.995:keep", "ewa0.995:restore"]


@pytest.mark.parametrize("change", [
    dict(ewa_taus=[]), dict(ewa_taus=[0.9, 0.9]), dict(ewa_taus=[1.0]), dict(ewa_taus=[0]), dict(ewa_taus=["0.9"]),
    dict(ewa_taus=0.9), dict(ewa_taus=[True]), dict(ewa_radius=["restore", "keep"]), dict(ewa_radius=[]),
    dict(ewa_radius="keep"), dict(val_subset_m=3), dict(val_subset_m=True), dict(val_subset_m=2.0),
    dict(val_microbatch_seqs=0), dict(val_microbatch_seqs=3), dict(val_grid="coarse"), dict(val_grid=None),
    dict(target_loss="3.9"), dict(target_loss=float("nan")), dict(target_loss=True),
    dict(target_loss=3.9, fine_margin=-0.1), dict(fine_margin=0.1), dict(fine_from_start=1),
    dict(stop_at_target=None), dict(stop_at_target=True), dict(stop_versions=[]), dict(stop_versions=["raw", "raw"]),
    dict(stop_versions=["ewa0.99:keep"]), dict(stop_versions="raw"), dict(ckpt_grid=2), dict(ckpt_grid=16),
    dict(ckpt_grid=True), dict(ckpt_grid=0), dict(extra_val={}),
    dict(extra_val=[dict(step=3, subset_m=8, versions="all")]),
    dict(extra_val=[dict(step=0, subset_m=3, versions="all")]), dict(extra_val=[dict(step=0, subset_m=8)]),
    dict(extra_val=[dict(step=0, subset_m=8, versions=[])]),
    dict(extra_val=[dict(step=0, subset_m=8, versions=["ewa0.9:restore"])]),
    dict(extra_val=[dict(step=0, subset_m=8, versions="all", kinds=["extra"])])])
def test_bad_values_of_the_new_keys_stop(tmp_path, change):
    data = make_data(tmp_path / "d", [200])
    with pytest.raises(ValueError):
        M.validate_run(raw_spec("K", data, **change), SEQ, VCS)


@pytest.mark.parametrize("change", [dict(fine_from_start=True),
                                    dict(stop_at_target=True, target_loss=10.0)])
def test_val_grid_ends_with_the_fine_grid_or_the_stop_stops_before_the_start(tmp_path, change):
    """The answer of 2026-12-22: with val_grid "ends", fine_from_start or stop_at_target true stops before the run."""
    data = make_data(tmp_path / "d", [200])
    M.validate_run(raw_spec("G", data, val_grid="grid", **change), SEQ, VCS)  # the grid's run is fine
    with pytest.raises(ValueError, match='is "ends", with which fine_from_start and stop_at_target must be false'):
        M.validate_run(raw_spec("G", data, **change), SEQ, VCS)
    js = tmp_path / "runs.json"
    js.write_text(json.dumps([raw_spec("G", data, **change)]))
    with pytest.raises(SystemExit) as e:
        M.main(["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite",
                "stop_process", "--resume-every", "none"], seq_len=SEQ, val_class_seqs=VCS)
    assert e.value.code == 2 and not (tmp_path / "out").exists()


# ----------------------------------------------------------------------------- test 3: the EWA copies

@SLOW
@pytest.mark.parametrize("W", [0, 2])
def test_03_the_copies_follow_the_hand_computation(tmp_path, monkeypatch, W):
    """With W = 0 and 2: each copy starts as the weights after W steps, and after every step it is, bit for bit, the
    hand computation in the same order (tau by tau, parameter by parameter, lerp_ with weight 1 - tau). The copies
    are float32, the embedding's too; the copy versions are null in the vals before step W."""
    data = make_data(tmp_path / "d", [400])
    taus, max_steps = [0.9, 0.99], 4
    log = dict(checks=[], model=None)

    class Watched(M.EWACopies):
        def __init__(self, params, taus, is_muonh):
            super().__init__(params, taus, is_muonh)
            log["init"] = {t: fsha(self.copies[t]) for t in self.taus}
            log["dtypes"] = sorted({str(c.dtype) for t in self.taus for c in self.copies[t]})
            log["embed_dtype"] = (params[0].dtype, self.copies[self.taus[0]][0].dtype)
            log["n_muonh"] = sum(is_muonh)
            self.hand = {t: [p.detach().float().clone() for p in params] for t in self.taus}

        def update(self, params):
            for t in self.taus:
                for c, p in zip(self.hand[t], params):
                    c.lerp_(p.detach().float(), 1 - t)
            super().update(params)
            log["checks"].append(all(torch.equal(a, b) for t in self.taus
                                     for a, b in zip(self.hand[t], self.copies[t])))

    real_set = M.set_hparams

    def watched_set(optimizers, step, warmup_steps):
        if step == W:  # set_hparams of step index W is called with the weights after W steps
            log["raw_at_W"] = fsha(log["model"].parameters())
        return real_set(optimizers, step, warmup_steps)

    def on_start(model, optimizers):
        log["model"] = model

    monkeypatch.setattr(M, "EWACopies", Watched)
    monkeypatch.setattr(M, "set_hparams", watched_set)
    extra = [dict(step=s, subset_m=8, versions="all") for s in (1, 2)]
    out = tmp_path / "out"
    run_all([spec("E", data, warmup_steps=W, max_steps=max_steps, ewa_taus=taus, extra_val=extra)], out,
            on_start=on_start)
    E = rec(out, "E")
    assert E.end["status"] == "complete" and E.end["stop_reason"] == "max_steps"
    assert E.config["ewa"]["start_step"] == W and E.config["ewa"]["dtype"] == "float32"
    assert log["init"] == {t: log["raw_at_W"] for t in taus}
    assert log["checks"] == [True] * (max_steps - W)
    assert log["dtypes"] == ["torch.float32"] and log["embed_dtype"] == (torch.bfloat16, torch.float32)
    assert log["n_muonh"] == 48
    for row in E.val:
        copies = [row["versions"][v] for v in ("ewa0.9:keep", "ewa0.99:keep")]
        if row["step"] < W:
            assert copies == [None, None], row["step"]
        else:
            assert all(c is not None for c in copies), row["step"]
    assert [(r["step"], r["kinds"]) for r in E.val] == [(0, ["initial"]), (1, ["extra"]), (2, ["extra"]),
                                                        (4, ["final"])]
    measured(f"test 3 W={W}: copies equal to the hand computation after steps", f"{len(log['checks'])}/"
             f"{max_steps - W}, start SHA {log['raw_at_W'][:16]}")


# ----------------------------------------------------------------------------- test 4: the versions

def _muonh_mask(model):
    return [name.startswith("blocks.") and p.ndim == 2 for name, p in model.named_parameters()]


def test_04_a_version_loads_and_the_raw_weights_come_back():
    """ewa<tau>:restore has the raw matrices' norms (relative 1e-6) on the 48 MuonH matrices and the copy elsewhere;
    ewa<tau>:keep is the copy (the embedding cast to bf16); loading the spare back gives the raw bits."""
    model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    M.init_params(model, 1)
    params, mask = list(model.parameters()), _muonh_mask(model)
    assert sum(mask) == 48
    ewa = M.EWACopies(params, [0.9], mask)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():  # the weights move away from the copy
        for _ in range(3):
            for p in params:
                p.add_((0.02 * torch.randn(p.shape, generator=g)).to(p.dtype))
            ewa.update(params)
    raw_sha = M.params_sha256(model)
    spare = [p.detach().clone() for p in params]
    ewa.load(params, 0.9, "restore", spare)
    worst = 0.0
    for p, c, r, m in zip(params, ewa.copies[0.9], spare, mask):
        if m:
            n_p, n_r = p.double().norm().item(), r.double().norm().item()
            worst = max(worst, abs(n_p / n_r - 1))
            assert not torch.equal(p, c)  # scaled
        else:
            assert torch.equal(p, c.to(p.dtype))
    measured("test 4 restore: max relative norm difference over the 48 matrices", f"{worst:.3e}")
    assert worst <= 1e-6
    ewa.load(params, 0.9, "keep", spare)
    assert all(torch.equal(p, c.to(p.dtype)) for p, c in zip(params, ewa.copies[0.9]))
    assert params[0].dtype == torch.bfloat16
    with torch.no_grad():
        for p, r in zip(params, spare):
            p.copy_(r)
    assert M.params_sha256(model) == raw_sha


@SLOW
def test_04_measuring_the_copies_leaves_the_training_unchanged(tmp_path, monkeypatch):
    """The training loss, the raw vals and the final parameters of a run with copies (both radii, two taus, an extra
    val) are those of the same run without copies (EWACopies replaced by nothing, so every copy version is null)."""
    data = make_data(tmp_path / "d", [400])
    kw = dict(max_steps=3, ewa_taus=[0.9, 0.99], ewa_radius=["keep", "restore"], val_subset_m=4,
              extra_val=[dict(step=2, subset_m=1, versions="all")])
    run_all([spec("A", data, **kw)], tmp_path / "a")
    monkeypatch.setattr(M, "EWACopies", lambda *args: None)
    run_all([spec("A", data, **kw)], tmp_path / "b")
    a, b = rec(tmp_path / "a", "A"), rec(tmp_path / "b", "A")
    assert a.end["status"] == b.end["status"] == "complete"
    assert [x["train_loss"] for x in a.loss] == [x["train_loss"] for x in b.loss] and len(a.loss) == 3
    assert a.end["final_params_sha256"] == b.end["final_params_sha256"]
    assert [r["versions"]["raw"] for r in a.val] != [] and len(a.val) == len(b.val) == 3
    for ra, rb in zip(a.val, b.val):
        assert ra["versions"]["raw"]["class_sums"] == rb["versions"]["raw"]["class_sums"]
        assert all(rb["versions"][v] is None for v in rb["versions"] if v != "raw")
        assert all(ra["versions"][v] is not None for v in ra["versions"])


def test_04_a_raw_weight_that_does_not_come_back_is_a_tool_error(tmp_path, monkeypatch):
    """The spare buffer spoilt while a version is loaded: the bits after the val are not the raw ones, and the run
    ends as tool_error at its first val (step 0), before any training."""
    data = make_data(tmp_path / "d", [400])
    real = M.EWACopies.load

    def spoiling(self, params, tau, radius, raw):
        real(self, params, tau, radius, raw)
        with torch.no_grad():
            raw[-1].add_(1)

    monkeypatch.setattr(M.EWACopies, "load", spoiling)
    res = run_all([spec("X", data), spec("Y", data)], tmp_path / "out")
    X = rec(tmp_path / "out", "X")
    assert X.end["status"] == "tool_error" and X.end["steps"] == 0 and "are not the ones before it" in X.end["error"]
    assert res.exit_code == 6 and not (tmp_path / "out" / "Y").exists()


# ----------------------------------------------------------------------------- test 5: the val classes

@SLOW
def test_05_the_class_sums_make_37s_val_and_each_subset(tmp_path):
    """On 16 val sequences (2 per class), at step 0: the 8 class sums over all val tokens are #37's val (the whole
    val in one microbatch) within relative 1e-6; each row's loss is its classes' sums over its tokens; subset 8 holds
    class 0 only. The data are too short for a step, so the run ends after its step-0 vals."""
    data = make_data(tmp_path / "d", [B - 10])
    extra = [dict(step=0, subset_m=m, versions=v) for m, v in ((2, "all"), (4, ["raw"]), (8, "all"))]
    out = tmp_path / "out"
    run_all([spec("V", data, val_subset_m=1, val_microbatch_seqs=2, ewa_radius=["keep", "restore"],
                  extra_val=extra)], out)
    V = rec(out, "V")
    assert V.end["status"] == "data_exhausted" and V.end["steps"] == 0
    assert [(r["step"], r["subset_m"], r["kinds"]) for r in V.val] == [
        (0, 1, ["initial"]), (0, 2, ["extra"]), (0, 4, ["extra"]), (0, 8, ["extra"])]
    model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    M.init_params(model, 1)
    x, y = next(M.distributed_data_generator(M.VAL_PATTERN, 8 * VCS * SEQ, SEQ, folder=data.dir, device=CPU))
    model.eval()
    with torch.no_grad():
        full37 = (model(x, y) / (8 * VCS * SEQ)).item()
    main = V.val[0]["versions"]["raw"]
    rel = abs(sum(main["class_sums"]) / (8 * VCS * SEQ) / full37 - 1)
    measured("test 5 class sums vs #37's val, relative", f"{rel:.3e}")
    assert rel <= 1e-6
    # the copy is the raw weights at step 0 (W = 0), so all versions give the same class sums
    assert all(v["class_sums"] == main["class_sums"] for v in V.val[0]["versions"].values())
    for row in V.val:
        classes = [r for r in range(8) if r % row["subset_m"] == 0]
        for name, v in row["versions"].items():
            assert v["loss"] == sum(v["class_sums"][r] for r in classes) / (len(classes) * VCS * SEQ), (row, name)
            assert all((v["class_sums"][r] is None) == (r not in classes) for r in range(8))
            assert all(v["class_sums"][r] == main["class_sums"][r] for r in classes)
    assert list(V.val[2]["versions"]) == ["raw"] and V.val[3]["versions"]["raw"]["class_sums"][1:] == [None] * 7


# ----------------------------------------------------------------------------- test 6: the grids

GRID_BY_HAND = {  # T_k = round(5,000,000 x 2^(k/8)) and the step ceil(T_k / B), computed in 50-digit Decimal
    524288: dict(fine=[10, 11, 12, 13, 14, 15, 17, 18, 20, 21, 23, 25], coarse=[10, 14, 20, 27, 39, 54, 77, 108, 153, 216],
                 ckpt8=[10, 20, 39, 77, 153, 306]),
    65536: dict(fine=[77, 84, 91, 99, 108, 118, 129, 140, 153, 167, 182, 198],
                coarse=[77, 108, 153, 216, 306, 432, 611, 864, 1221, 1727], ckpt8=[77, 153, 306, 611, 1221, 2442])}


@pytest.mark.parametrize("batch", [524288, 65536])
def test_06_the_grids_follow_the_formula(batch):
    hand = GRID_BY_HAND[batch]
    assert [M.grid_tokens(k) for k in range(13)] == [5000000, 5452539, 5946036, 6484198, 7071068, 7711054, 8408964,
                                                     9170040, 10000000, 10905077, 11892071, 12968396, 14142136]
    big = 10 ** 6
    assert M.grid_steps(batch, big, 1)[:12] == hand["fine"]
    assert M.grid_steps(batch, big, 4)[:10] == hand["coarse"] == M.grid_steps(batch, big, 4)[:10]
    assert M.grid_steps(batch, big, 8)[:6] == hand["ckpt8"]
    # the checkpoint steps (ckpt_grid 4 and 8) are in the coarse grid, up to 1.6B tokens
    max_steps = 1_600_000_000 // batch
    coarse = set(M.grid_steps(batch, max_steps, 4))
    assert set(M.grid_steps(batch, max_steps, 8)) <= coarse and set(M.grid_steps(batch, max_steps, 4)) == coarse
    assert coarse <= set(M.grid_steps(batch, max_steps, 1))
    # max_steps cuts the grid; points on one step are one point
    assert M.grid_steps(batch, hand["coarse"][3], 4) == hand["coarse"][:4]
    steps = M.grid_steps(batch, max_steps, 1)
    assert steps == sorted(set(steps))


# ----------------------------------------------------------------------------- tests 6 and 7 in runs: one process

def _first_crossings(rows, versions, target, steps):
    """The first of steps at which each version's val loss is below target (None: never)."""
    out = {}
    for v in versions:
        out[v] = next((r["step"] for r in rows if r["step"] in steps and r["versions"][v] is not None
                       and r["versions"][v]["loss"] < target), None)
    return out


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    """One process (run_all with a planner, GRID_T0 = 64 tokens, B = 64): coarse vals at steps 1, 2, 3, 4, 6, 8 and
    fine vals at every step. R1 measures every fine step (fine_from_start). From R1's losses the planner then gives:
    R2, whose fine grid switches on at the val c where a version first comes within fine_margin of the target; R3,
    which stops at c (stop_versions null); R4, whose single stop version crosses a target later than another
    version; R5, which reaches the target at its max_steps c."""
    root = tmp_path_factory.mktemp("exp07planned")
    data = make_data(root / "d", [600])
    out = root / "out"
    versions = ["raw", "ewa0.9:keep"]
    main_steps = [0, 1, 2, 3, 4, 6, 8]  # step 0, the coarse grid (ckpt_grid 4 is the coarse grid), the last step
    plan = {}

    def next_run(done):
        if len(done) == 1:
            rows = main_rows(rec(out, "R1").val)
            low = {r["step"]: min(r["versions"][v]["loss"] for v in versions) for r in rows}
            # c: the last main val step (before the last step) below every earlier main val, so that the fine
            # grid's points after it are few; the threshold halfway between it and the earlier vals
            c = max(s for s in main_steps[1:-1] if low[s] < min(low[t] for t in main_steps if t < s))
            theta = (low[c] + min(low[t] for t in main_steps if t < c)) / 2
            plan.update(c=c, theta=theta, low=low)
            # R4: a version v and a target that another version crosses earlier
            losses = sorted({r["versions"][v]["loss"] for r in rows if r["step"] in main_steps for v in versions})
            for t in [(a + b) / 2 for a, b in zip(losses, losses[1:])]:
                first = _first_crossings(rows, versions, t, main_steps)
                for v in versions:
                    others = [first[u] for u in versions if u != v and first[u] is not None]
                    if first[v] is not None and others and min(others) < first[v]:
                        plan.setdefault("single", (v, t, first[v], min(others)))
            return raw_spec("R2", data, target_loss=theta - 0.1, fine_margin=0.1, **COMMON)
        if len(done) == 2:
            return raw_spec("R3", data, target_loss=plan["theta"], stop_at_target=True, **COMMON)
        if len(done) == 3 and "single" in plan:
            v, t, _, _ = plan["single"]
            return raw_spec("R4", data, target_loss=t, stop_at_target=True, stop_versions=[v], **COMMON)
        if len(done) in (3, 4) and "R5" not in [d["run_id"] for d in done]:
            return raw_spec("R5", data, target_loss=plan["theta"], stop_at_target=True,
                            **dict(COMMON, max_steps=plan["c"], extra_val=[]))
        return None

    COMMON = dict(max_steps=8, val_grid="grid", ckpt_grid=4, extra_val=[dict(step=5, subset_m=1, versions=["raw"])])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "GRID_T0", 64)
        t = time.time()
        res = run_all([spec("R1", data, fine_from_start=True, **COMMON)], out, next_run=next_run)
        seconds = time.time() - t
    yield SimpleNamespace(out=out, res=res, plan=plan, versions=versions, main_steps=main_steps, seconds=seconds)
    drop_pt(root)  # part 2c: ckpt_grid 4 writes checkpoints


@SLOW
def test_06_the_vals_of_a_run_on_the_grid(planned):
    measured("tests 6-7 the planned process (R1-R5), seconds", f"{planned.seconds:.1f}")
    measured("tests 6-7 the planned process's ends", [(r["run_id"], r["status"], r["stop_reason"], r["steps"])
                                                       for r in planned.res])
    R1, R2 = rec(planned.out, "R1"), rec(planned.out, "R2")
    assert R1.config["val"]["coarse_steps"] == [1, 2, 3, 4, 6, 8] and R1.config["val"]["fine_steps"] == list(range(1, 9))
    assert R1.config["val"]["ckpt_steps"] == [1, 2, 3, 4, 6, 8]
    # R1: fine from the start, so every step has a val; step 0 and the last step have theirs; the extra row is separate
    assert [r["step"] for r in main_rows(R1.val)] == list(range(9)) and R1.end["fine_after_step"] == -1
    kinds = {r["step"]: r["kinds"] for r in main_rows(R1.val)}
    assert kinds[0] == ["initial"] and kinds[5] == ["fine"] and kinds[7] == ["fine"]
    assert kinds[4] == ["coarse", "fine", "ckpt"] and kinds[8] == ["coarse", "fine", "ckpt", "final"]
    assert [(r["step"], r["kinds"], r["subset_m"], list(r["versions"])) for r in R1.val if "extra" in r["kinds"]] == [
        (5, ["extra"], 1, ["raw"])]
    # R2: the fine grid from the step after c, the val within fine_margin of the target
    c = planned.plan["c"]
    assert R2.end["fine_after_step"] == c and R2.end["status"] == "complete" and R2.end["stop_reason"] == "max_steps"
    expected = sorted({0, 1, 2, 3, 4, 6, 8} | {s for s in range(1, 9) if s > c})
    assert [r["step"] for r in main_rows(R2.val)] == expected
    assert all("fine" not in r["kinds"] for r in main_rows(R2.val) if r["step"] <= c)
    assert all("fine" in r["kinds"] for r in main_rows(R2.val) if r["step"] > c)
    # the same weights in every run of the plan up to its end: the vals of R2 are R1's
    by_step = {r["step"]: r for r in main_rows(R1.val)}
    for r in main_rows(R2.val):
        assert all(r["versions"][k]["class_sums"] == by_step[r["step"]]["versions"][k]["class_sums"]
                   for k in r["versions"]), r["step"]
    measured("test 6 fine switch", f"c={c}, threshold {planned.plan['theta']!r}, R2 vals at {expected}")


@SLOW
def test_07_the_runs_stop_at_the_target(planned):
    c, theta = planned.plan["c"], planned.plan["theta"]
    R2, R3, R5 = (rec(planned.out, r) for r in ("R2", "R3", "R5"))
    # stop_at_target false: the run goes to max_steps, and its S are in end.json
    assert R2.end["stop_reason"] == "max_steps" and R2.end["steps"] == 8
    assert R2.end["S"] == M.crossing_steps(R2.val, theta - 0.1, planned.versions)
    # R3: stops at c, where a version first goes below the target
    assert R3.end["status"] == "complete" and R3.end["stop_reason"] == "target_reached" and R3.end["steps"] == c
    assert R3.val[-1]["step"] == c and "final" in R3.val[-1]["kinds"] and "ckpt" in R3.val[-1]["kinds"]
    assert min(R3.val[-1]["versions"][v]["loss"] for v in planned.versions) < theta
    assert all(min(r["versions"][v]["loss"] for v in planned.versions) >= theta for r in main_rows(R3.val)[:-1])
    assert R3.end["S"] == M.crossing_steps(R3.val, theta, planned.versions)
    assert set(R3.end["S"]) == set(planned.versions)
    # R5: the target and max_steps at the same step: target_reached
    assert R5.end["stop_reason"] == "target_reached" and R5.end["steps"] == c and R5.config["stop"]["max_steps"] == c
    # R4: one stop version; another version crossed the target earlier without stopping the run
    assert "single" in planned.plan, "no target where one version crosses later than another"
    v, t, at_v, at_other = planned.plan["single"]
    R4 = rec(planned.out, "R4")
    assert R4.end["stop_reason"] == "target_reached" and R4.end["steps"] == at_v > at_other
    assert list(R4.end["S"]) == [v] and R4.config["stop"]["stop_versions"] == [v]
    measured("test 7 stops", f"R3 at {c}; R4 on {v} at {at_v} (another version at {at_other}); R5 at {c} = max_steps")
    assert [r["run_id"] for r in planned.res] == ["R1", "R2", "R3", "R4", "R5"] and planned.res.stopped is None


def test_07_S_follows_the_formula():
    rows = [dict(step=0, kinds=["initial"], versions=dict(raw=dict(loss=4.5), e=None)),
            dict(step=10, kinds=["coarse"], versions=dict(raw=dict(loss=4.0), e=dict(loss=4.2))),
            dict(step=10, kinds=["extra"], versions=dict(raw=dict(loss=2.0))),
            dict(step=14, kinds=["coarse"], versions=dict(raw=dict(loss=3.8), e=dict(loss=3.85))),
            dict(step=20, kinds=["coarse", "final"], versions=dict(raw=dict(loss=3.7), e=dict(loss=3.95)))]
    S = M.crossing_steps(rows, 3.9, ["raw", "e"])
    assert S["raw"] == 10 + (14 - 10) * (4.0 - 3.9) / (4.0 - 3.8) and abs(S["raw"] - 12) < 1e-9
    assert S["e"] == 10 + (14 - 10) * (4.2 - 3.9) / (4.2 - 3.85)
    assert M.crossing_steps(rows, 4.3, ["e"]) == dict(e=10.0)  # below at its first point (step 0 is null)
    assert M.crossing_steps(rows, 3.0, ["raw", "e"]) == dict(raw=None, e=None)  # the extra row is not a point
    assert M.crossing_step([(0, 5.0), (3, 4.0)], 4.0) is None  # below, not equal
    assert M.crossing_step([], 4.0) is None


# ----------------------------------------------------------------------------- test 8: the planner

@SLOW
def test_08_the_planner_gives_the_next_runs(tmp_path):
    data = make_data(tmp_path / "d", [400])
    seen = []

    def next_run(done):
        seen.append([dict(run_id=d["run_id"], status=d["status"], stop_reason=d["stop_reason"], S=d.get("S"),
                          seed=d["run"]["seed"]) for d in done])
        if len(done) < 3:
            return raw_spec(f"P{len(done) + 1}", data, max_steps=1, seed=len(done) + 1, target_loss=20.0)
        return None

    out = tmp_path / "out"
    res = run_all([spec("P1", data, max_steps=1, target_loss=20.0)], out, next_run=next_run)
    assert [r["run_id"] for r in res] == ["P1", "P2", "P3"] and res.stopped is None and res.exit_code == 0
    assert [len(s) for s in seen] == [1, 2, 3]
    assert seen[2] == [dict(run_id=f"P{i}", status="complete", stop_reason="max_steps", S=dict(raw=0.0,
                            **{"ewa0.9:keep": 0.0}), seed=s) for i, s in ((1, 1), (2, 2), (3, 3))]
    assert all(rec(out, f"P{i}").end["status"] == "complete" for i in (1, 2, 3))

    # a planner's run with another batch stops before it starts; so does a used run_id
    for bad in (raw_spec("Q2", data, batch_tokens=2 * B), raw_spec("Q1", data)):
        out2 = tmp_path / f"out_{bad['run_id']}_{bad['batch_tokens']}"
        res = run_all([spec("Q1", data, max_steps=1)], out2, next_run=lambda done, bad=bad: bad)
        assert [r["run_id"] for r in res] == ["Q1"] and res.stopped == "invalid_next_run" and res.exit_code == 2
        assert ("batch_tokens" in res.error) or ("was used" in res.error)
        assert sorted(p.name for p in out2.iterdir()) == ["Q1"]

    # a process of planner runs only: the first run is the planner's, and gets the prechecks
    short = make_data(tmp_path / "short", [B - 10])
    gave = []
    res = run_all([], tmp_path / "out3", next_run=lambda done: None if gave else gave.append(1) or raw_spec("Z", short))
    assert [r["run_id"] for r in res] == ["Z"] and res.stopped == "data_exhausted"
    with pytest.raises(ValueError, match="no run"):
        run_all([], tmp_path / "out4")


# ----------------------------------------------------------------------------- part 2c: tests 9 to 13

T0 = 64  # GRID_T0 of part 2c's runs: the coarse grid's steps are 1, 2, 2, 3, 4, 6, 8, ... (k = 0, 4, 8, ...)
KW11 = dict(max_steps=6, warmup_steps=2, ckpt_grid=8)  # checkpoints at 1, 2, 4 and 6, resume states at 1, 2 and 4


def same_bits(x, y):
    return (x.dtype == y.dtype and x.shape == y.shape
            and torch.equal(x.contiguous().reshape(-1).view(torch.uint8), y.contiguous().reshape(-1).view(torch.uint8)))


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def no_seconds(rows):
    """A val row without its times (seconds, and part 3a's train_time_s), which are not the run's results."""
    out = []
    for r in rows:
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


# a new process: the command line's main with this file's sizes and GRID_T0, which keeps the run's last EWA copies
RESUME_MAIN = """import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("exp07_resume_cli", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.GRID_T0 = int(sys.argv[2])
made = []
class Kept(M.EWACopies):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        made.append(self)
M.EWACopies = Kept
try:
    M.main(sys.argv[5:], **eval(sys.argv[3]))
finally:
    torch.save({repr(t): c for t, c in made[-1].copies.items()} if made else None, sys.argv[4])
"""


def resume_in_a_new_process(root, js, out_dir, mirror_dir, state, ewa_out):
    args = ["--runs", str(js), "--out-dir", str(out_dir), "--no-compile", "--on-nonfinite", "stop_process",
            "--resume-every", "ckpt", "--mirror-dir", str(mirror_dir), "--resume-from", str(state)]
    t = time.time()
    p = subprocess.run([sys.executable, "-c", RESUME_MAIN, str(TRAIN), str(T0),
                        f"dict(seq_len={SEQ}, val_class_seqs={VCS}, restore_check='always')", str(ewa_out), *args],
                       cwd=root, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True,
                       timeout=1200)
    return p, time.time() - t


@pytest.fixture(scope="module")
def resumed(tmp_path_factory):
    """Test 11's runs, with KW11, a mirror each, and a resume state after every checkpoint but the last:
    A, without a break. B, stopped by a KeyboardInterrupt at step 5 (after the checkpoint and the state of step 4),
    then resumed from the mirror's state in a new process, into its own out-dir. C, stopped right after the
    checkpoint of step 4, before its state (so the latest state is step 2's and the checkpoint of step 4 is later),
    then resumed from the mirror's state in a new process into a new out-dir with no run folder (the answer of
    2026-12-22). The .pt files are deleted at the end (about 9 GB)."""
    if os.environ.get("EXP07_QUICK") == "1":
        pytest.skip("EXP07_QUICK=1 skips the slow tests")
    root = tmp_path_factory.mktemp("exp07resume")
    made = []

    class Kept(M.EWACopies):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            made.append(self)

    try:
        data = make_data(root / "data", [300, 300])
        js = root / "runs.json"
        js.write_text(json.dumps([raw_spec("R", data, **KW11)]))
        ns = SimpleNamespace(root=root, data=data, js=js, seconds={})
        kw = dict(resume_every="ckpt")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "GRID_T0", T0)
            mp.setattr(M, "EWACopies", Kept)
            t = time.time()
            ns.a = run_all([spec("R", data, **KW11)], root / "a", mirror_dir=root / "ma", **kw)
            ns.seconds["A"] = time.time() - t
            ns.ewa_a = {repr(tau): [c.clone() for c in cs] for tau, cs in made[-1].copies.items()}
            t = time.time()
            ns.b = run_all([spec("R", data, **KW11)], root / "b", mirror_dir=root / "mb", hook=stop_at("step", 5),
                           **kw)
            ns.seconds["B until the break"] = time.time() - t
            ns.c = run_all([spec("R", data, **KW11)], root / "c", mirror_dir=root / "mc", hook=stop_at("ckpt", 4),
                           **kw)
        ns.c_ckpt4_sha = file_sha(root / "mc/R/ckpt/step0000004.pt")
        ns.pb, ns.seconds["B resumed"] = resume_in_a_new_process(root, js, root / "b", root / "mb",
                                                                 root / "mb/R/resume/state.pt", root / "ewa_b.pt")
        ns.pc, ns.seconds["C resumed"] = resume_in_a_new_process(root, js, root / "c2", root / "mc",
                                                                 root / "mc/R/resume/state.pt", root / "ewa_c.pt")
        ns.ewa_b = torch.load(root / "ewa_b.pt", weights_only=True) if ns.pb.returncode == 0 else None
        ns.ewa_c = torch.load(root / "ewa_c.pt", weights_only=True) if ns.pc.returncode == 0 else None
        yield ns
    finally:
        drop_pt(root)


def _model_names_and_dtypes():
    model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    params = [(n, p.dtype, tuple(p.shape)) for n, p in model.named_parameters()]
    muonh = [n for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
    return model, params, muonh


@SLOW
def test_09_the_checkpoints_are_where_and_what_they_should_be(resumed, tmp_path, monkeypatch):
    a = resumed.root / "a/R"
    config, end = json.loads((a / "config.json").read_text()), json.loads((a / "end.json").read_text())
    monkeypatch.setattr(M, "GRID_T0", T0)
    want = sorted(set(M.grid_steps(B, 6, 8)) | {6})
    rows = M.read_jsonl(a / "ckpt_index.jsonl")
    assert [r["step"] for r in rows] == want == [1, 2, 4, 6]
    assert sorted(f.name for f in (a / "ckpt").iterdir()) == [M.ckpt_name(s) for s in want]
    for r in rows:  # the index's size and SHA-256 are the files'
        f = a / r["file"]
        assert r["file"] == f"ckpt/step{r['step']:07d}.pt" and r["tokens"] == r["step"] * B
        assert r["size"] == f.stat().st_size and r["sha256"] == file_sha(f) and r["seconds"] > 0
    # a val at each checkpoint step
    assert all("ckpt" in v["kinds"] for v in main_rows(M.read_jsonl(a / "val.jsonl")) if v["step"] in want)
    assert {v["step"] for v in main_rows(M.read_jsonl(a / "val.jsonl"))} >= set(want)
    assert config["deterministic"] == dict(enabled=False, cublas_workspace_config=None)

    model, params, muonh = _model_names_and_dtypes()
    assert len(muonh) == 48
    hp = M.batch_hparams(B, 0.018, 1.0)
    for r in rows:
        ck = torch.load(a / r["file"], weights_only=True)
        assert set(ck) == {"params", "momentum", "meta"}  # no AdamW state, no EWA copies
        assert [(n, t.dtype, tuple(t.shape)) for n, t in ck["params"].items()] == params
        assert {t.dtype for t in ck["params"].values()} == {torch.bfloat16, torch.float32}
        assert list(ck["momentum"]) == muonh and all(ck["momentum"][n].dtype == torch.float32 for n in muonh)
        eta = M.lr_multiplier(r["step"] - 1, 2)
        assert ck["meta"] == dict(
            run_id="R", step=r["step"], tokens=r["step"] * B, batch_tokens=B, seed=1, polar="ns5", mu=0.95,
            matrix_lr=hp["muon_lr"] * eta, aux_lr=dict(embed=hp["adam_lr_embed"] * eta, head=hp["adam_lr_head"] * eta,
                                                       scalar=hp["adam_lr_scalar"] * eta),
            lr_mult=eta, kappa=hp["kappa"], momentum_unit=ck["meta"]["momentum_unit"],
            config_sha256=file_sha(a / "config.json"), code_sha256=config["code"]["sha256"])
        assert "sum" in ck["meta"]["momentum_unit"]
    # the last checkpoint holds the run's final parameters
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(ck["params"][n])
    assert M.params_sha256(model) == end["final_params_sha256"]
    measured("test 9 checkpoint bytes", rows[0]["size"])
    measured("test 9 checkpoint write seconds", [round(r["seconds"], 3) for r in rows])

    # beta 0 and ckpt_grid 4, stopped by max_steps 5, which is not a grid step: no momentum, a checkpoint at 5
    data = make_data(tmp_path / "d", [400])
    try:
        run_all([spec("Z", data, mu=0.0, ckpt_grid=4, max_steps=5)], tmp_path / "out")
        z = tmp_path / "out/Z"
        assert M.grid_steps(B, 5, 4) == [1, 2, 3, 4]
        assert [r["step"] for r in M.read_jsonl(z / "ckpt_index.jsonl")] == [1, 2, 3, 4, 5]
        for r in M.read_jsonl(z / "ckpt_index.jsonl"):
            ck = torch.load(z / r["file"], weights_only=True)
            assert set(ck) == {"params", "meta"} and ck["meta"]["mu"] == 0.0
        # stopped by its target at step 0: a checkpoint at step 0 (the run's last step), with MuonH's zero momentum
        run_all([spec("S0", data, ckpt_grid=4, max_steps=5, val_grid="grid", target_loss=100.0,
                      stop_at_target=True)], tmp_path / "out")
        s0 = rec(tmp_path / "out", "S0")
        assert s0.end["stop_reason"] == "target_reached" and s0.end["steps"] == 0
        rows = M.read_jsonl(s0.dir / "ckpt_index.jsonl")
        assert [r["step"] for r in rows] == [0]
        ck = torch.load(s0.dir / rows[0]["file"], weights_only=True)
        assert ck["meta"]["lr_mult"] is None and ck["meta"]["matrix_lr"] == hp["muon_lr"]
        assert all(not t.any() for t in ck["momentum"].values()) and list(ck["momentum"]) == muonh
    finally:
        drop_pt(tmp_path)


@SLOW
def test_10_the_mirror_has_the_files_with_their_sha256(resumed):
    a, ma = resumed.root / "a/R", resumed.root / "ma/R"
    local = sorted(str(f.relative_to(a)) for f in a.rglob("*") if f.is_file())
    mirror = sorted(str(f.relative_to(ma)) for f in ma.rglob("*") if f.is_file())
    assert local == mirror and "resume/state.pt" in local and not [f for f in mirror if f.endswith(".tmp")]
    for rel in local:
        if rel != "mirror_log.jsonl":  # the mirror's copy of it was made before its own last rows
            assert file_sha(a / rel) == file_sha(ma / rel), rel
    assert (a / "mirror_log.jsonl").read_text().startswith((ma / "mirror_log.jsonl").read_text())
    log = M.read_jsonl(a / "mirror_log.jsonl")
    assert {r["result"] for r in log} == {"ok"}
    for r in log:
        if r["file"].startswith("ckpt/"):  # a checkpoint does not change after it is written
            assert r["sha256"] == file_sha(a / r["file"]) and r["size"] == (a / r["file"]).stat().st_size
    # the answer of 2026-12-22: at each checkpoint, the checkpoint, then the records, then the resume state
    for step in (1, 2, 4):
        files = [r["file"] for r in log if r["step"] == step]
        assert files[0] == M.ckpt_name(step).join(["ckpt/", ""]) and files[-1] == "resume/state.pt"
        assert all("/" not in f for f in files[1:-1]) and {"train_loss.jsonl", "val.jsonl"} <= set(files[1:-1])
    last = [r["file"] for r in log if r["step"] == 6]
    assert last[0] == "ckpt/step0000006.pt" and "resume/state.pt" not in last and "end.json" in last
    measured("test 10 copy seconds of the state and of a checkpoint",
             [round(r["seconds"], 3) for r in log if r["file"] in ("resume/state.pt", "ckpt/step0000001.pt")])


@SLOW
def test_10_a_copy_that_differs_is_a_tool_error(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "GRID_T0", T0)
    data = make_data(tmp_path / "d", [400])

    def spoil(tmp):
        if tmp.name == "step0000002.pt.tmp":
            with open(tmp, "r+b") as f:
                f.seek(5000)
                byte = f.read(1)
                f.seek(5000)
                f.write(bytes([byte[0] ^ 0xFF]))

    monkeypatch.setattr(M, "_mirror_test_hook", spoil)
    try:
        res = run_all([spec("X", data, max_steps=4, ckpt_grid=8)], tmp_path / "out", resume_every="ckpt",
                      mirror_dir=tmp_path / "m")
        x, m = tmp_path / "out/X", tmp_path / "m/X"
        assert res.stopped == "tool_error" and res.exit_code == 6 and res[0]["status"] == "tool_error"
        assert "ckpt/step0000002.pt: sha256_mismatch" in res[0]["error"]
        end = json.loads((x / "end.json").read_text())
        assert end["status"] == "tool_error" and "sha256_mismatch" in end["mirror_error"]
        log = M.read_jsonl(x / "mirror_log.jsonl")
        bad = [i for i, r in enumerate(log) if r["result"] != "ok"]
        assert log[bad[0]]["file"] == "ckpt/step0000002.pt" and log[bad[0]]["result"] == "sha256_mismatch"
        assert log[bad[0]]["copied_sha256"] != log[bad[0]]["sha256"] == file_sha(x / "ckpt/step0000002.pt")
        assert all(r["result"].startswith("skipped") for r in log[bad[0] + 1:]) and len(log) > bad[0] + 1
        assert not (m / "ckpt/step0000002.pt").exists() and (m / "ckpt/step0000002.pt.tmp").exists()
        assert (m / "ckpt/step0000001.pt").exists()
    finally:
        drop_pt(tmp_path)


@SLOW
def test_10_a_local_file_is_not_written_while_its_copy_waits(tmp_path, monkeypatch):
    """The copy of train_loss.jsonl after step 1's checkpoint is held for 4 s, longer than a step: the training,
    which writes the file at every step here, must wait for it, so no step ends during the hold and the file stays
    as it was copied."""
    monkeypatch.setattr(M, "GRID_T0", T0)
    monkeypatch.setattr(M, "TRAIN_LOG_EVERY", 1)
    data = make_data(tmp_path / "d", [400])
    seen, held = [], []

    def slow(tmp):
        if tmp.name == "train_loss.jsonl.tmp" and not held:
            n = len(seen)
            time.sleep(4)
            held.append((list(seen[n:]), file_sha(tmp_path / "out/Y/train_loss.jsonl") == file_sha(tmp)))

    monkeypatch.setattr(M, "_mirror_test_hook", slow)
    try:
        res = run_all([spec("Y", data, max_steps=3, ckpt_grid=8)], tmp_path / "out", resume_every="ckpt",
                      mirror_dir=tmp_path / "m", hook=lambda event, step: seen.append((event, step)))
        assert res[0]["status"] == "complete" and len(held) == 1
        during, unchanged = held[0]
        assert unchanged and not [s for e, s in during if e == "step"], during
        assert ("step", 2) in seen and {r["result"] for r in M.read_jsonl(tmp_path / "out/Y/mirror_log.jsonl")} == {
            "ok"}
    finally:
        drop_pt(tmp_path)


def _same_run(a, other, ewa_a, ewa_other):
    """The records, the final parameters, the MuonH momentum and the EWA copies of a run folder are A's, bit for
    bit; no row is missing or repeated."""
    assert (other / "train_loss.jsonl").read_text() == (a / "train_loss.jsonl").read_text()
    assert [r["step"] for r in M.read_jsonl(other / "train_loss.jsonl")] == list(range(1, 7))
    assert no_seconds(M.read_jsonl(other / "val.jsonl")) == no_seconds(M.read_jsonl(a / "val.jsonl"))
    assert [r["step"] for r in M.read_jsonl(other / "val.jsonl")] == [0, 1, 2, 4, 6]
    assert [r["step"] for r in M.read_jsonl(other / "ckpt_index.jsonl")] == [1, 2, 4, 6]
    end_a, end_o = (json.loads((d / "end.json").read_text()) for d in (a, other))
    assert end_o["status"] == "complete" and end_o["stop_reason"] == "max_steps" and end_o["steps"] == 6
    assert end_o["final_params_sha256"] == end_a["final_params_sha256"]
    ck_a = torch.load(a / "ckpt/step0000006.pt", weights_only=True)
    ck_o = torch.load(other / "ckpt/step0000006.pt", weights_only=True)
    for part in ("params", "momentum"):
        assert list(ck_a[part]) == list(ck_o[part])
        assert all(same_bits(ck_a[part][n], ck_o[part][n]) for n in ck_a[part]), part
    assert list(ewa_a) == list(ewa_other) == ["0.9"]
    assert all(same_bits(x, y) for x, y in zip(ewa_a["0.9"], ewa_other["0.9"], strict=True))


@SLOW
def test_11_a_run_resumed_in_a_new_process_is_the_run_without_a_break(resumed):
    r = resumed
    assert r.a.exit_code == 0 and r.a[0]["status"] == "complete"
    assert r.b.exit_code == 130 and r.b[0]["status"] == "stopped_by_user" and r.b[0]["steps"] == 5
    assert r.pb.returncode == 0, r.pb.stderr[-3000:]
    a, b, mb = r.root / "a/R", r.root / "b/R", r.root / "mb/R"
    resume = json.loads((b / "config.resume1.json").read_text())["resume"]
    assert resume["n"] == 1 and resume["step"] == 4 and resume["records_from"]["kind"] == "local"
    assert resume["state"] == str((mb / "resume/state.pt").resolve())
    _same_run(a, b, r.ewa_a, r.ewa_b)
    assert json.loads((b / "end.json").read_text())["resume"] == dict(n=1, step=4)
    # the rows after step 4 are set aside, not deleted, on both sides
    for d in (b, mb):
        for name in ("train_loss.jsonl", "val.jsonl", "ckpt_index.jsonl", "mirror_log.jsonl"):
            assert (d / f"{name}.pre_resume1").exists(), (d, name)
        assert json.loads((d / "end.pre_resume1.json").read_text())["status"] == "stopped_by_user"
    assert [x["step"] for x in M.read_jsonl(b / "train_loss.jsonl.pre_resume1")] == [1, 2, 3, 4, 5]
    assert (b / "train_loss.jsonl").read_text() == (mb / "train_loss.jsonl").read_text()
    assert (b / "end.json").read_text() == (mb / "end.json").read_text()
    measured("test 11 seconds", {k: round(v, 1) for k, v in r.seconds.items()})


@SLOW
def test_11_a_resume_from_the_mirror_on_a_new_machine_is_the_run_without_a_break(resumed):
    """The answer of 2026-12-22: C's mirror state (step 2), a new process and a new out-dir with no run folder."""
    r = resumed
    assert r.c[0]["status"] == "stopped_by_user" and r.c[0]["steps"] == 4
    assert r.pc.returncode == 0, r.pc.stderr[-3000:]
    a, c2, mc = r.root / "a/R", r.root / "c2/R", r.root / "mc/R"
    resume = json.loads((c2 / "config.resume1.json").read_text())["resume"]
    assert resume["n"] == 1 and resume["step"] == 2
    assert resume["records_from"] == dict(kind="mirror", path=str(mc.resolve()))
    _same_run(a, c2, r.ewa_a, r.ewa_c)
    # the checkpoint of step 4 written before the break went to ckpt/pre_resume1/ on the mirror's side; the
    # checkpoints up to the state's step stay on the mirror only (the records alone were copied)
    assert file_sha(mc / "ckpt/pre_resume1/step0000004.pt") == r.c_ckpt4_sha
    assert sorted(f.name for f in (mc / "ckpt").glob("step*.pt")) == [M.ckpt_name(s) for s in (1, 2, 4, 6)]
    assert sorted(f.name for f in (c2 / "ckpt").glob("step*.pt")) == [M.ckpt_name(s) for s in (4, 6)]
    for d in (c2, mc):
        assert [x["step"] for x in M.read_jsonl(d / "train_loss.jsonl.pre_resume1")] == [1, 2, 3, 4], d
        assert json.loads((d / "end.pre_resume1.json").read_text())["status"] == "stopped_by_user"
    assert (c2 / "val.jsonl").read_text() == (mc / "val.jsonl").read_text()


@SLOW
def test_11_a_resume_state_that_is_changed_or_not_the_runs_stops(resumed, tmp_path, capsys):
    good = resumed.root / "a/R/resume/state.pt"
    state = torch.load(good, weights_only=True)
    assert state["meta"]["step"] == 4 and set(state["sha256"]) == set(M.STATE_PARTS)
    name = next(iter(state["params"]))
    state["params"][name].view(-1)[0] += 1
    bad = tmp_path / "bad/R/resume/state.pt"
    bad.parent.mkdir(parents=True)
    torch.save(state, bad)
    del state
    js = tmp_path / "runs.json"
    out = tmp_path / "out"

    def main_resume(state_path, **change):
        js.write_text(json.dumps([raw_spec("R", resumed.data, **dict(KW11, **change))]))
        with pytest.raises(SystemExit) as e:
            M.main(["--runs", str(js), "--out-dir", str(out), "--no-compile", "--on-nonfinite", "stop_process",
                    "--resume-every", "ckpt", "--resume-from", str(state_path)], seq_len=SEQ, val_class_seqs=VCS)
        return e.value.code, capsys.readouterr().err

    try:
        code, err = main_resume(bad)
        assert code == 6 and "tool_error" in err and "['params']" in err
        assert not (out / "R").exists()  # nothing was made, copied or renamed
        for change in (dict(lr_ref=0.02), dict(run_id="Q")):  # not the run's state: exit 2 before any run
            code, err = main_resume(good, **change)
            assert code == 2 and "invalid_resume" in err, err
        assert not [f for f in (resumed.root / "a/R").rglob("*pre_resume*")] and not (out / "R").exists()
    finally:
        drop_pt(tmp_path)


def _fake_run(d, *, steps=4, ckpts=(1, 2, 4)):
    """A run folder as a stopped run leaves it, with tiny checkpoints: rows up to step `steps`."""
    (d / "ckpt").mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(dict(run_id=d.name)))
    rows = dict(train_loss=[dict(step=s, train_loss=10.0 - s) for s in range(1, steps + 1)],
                val=[dict(step=s, kinds=["ckpt"]) for s in (0, *ckpts)] + [dict(step=2, kinds=["extra"])],
                ckpt_index=[dict(step=s) for s in ckpts], mirror_log=[dict(file="x", step=s) for s in ckpts])
    for name, rs in rows.items():
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    (d / "log.txt").write_text("log\n")
    (d / "end.json").write_text(json.dumps(dict(status="stopped_by_user")))
    for s in ckpts:
        (d / "ckpt" / M.ckpt_name(s)).write_bytes(bytes([s]) * 10)


def _fake_state(monkeypatch, run, step):
    meta = dict(format=M.RESUME_FORMAT, run_id=run["run_id"], step=step, tokens=step * B,
                settings_sha256=M.run_settings_sha256(run), data_position=step * B)
    # part 12: a real state has a stop part (write_state's keys); prepare_resume reads fine_after from it
    stop = dict(fine_after=None, training_time=0.0, last_val_step=step)
    monkeypatch.setattr(M, "load_resume_state", lambda path: dict(meta=meta, stop=stop, sha256={}))


def test_a_resume_sets_rows_aside_on_both_sides_with_one_n(tmp_path, monkeypatch):
    data = make_data(tmp_path / "d", [200])
    # part 12: a real state has stop, checkpoints fall on ckpt_grid's points only, and 2.6 reads val steps from the keys
    monkeypatch.setattr(M, "GRID_T0", T0)
    run = spec("F", data, max_steps=6, ckpt_grid=8)
    assert M.grid_steps(B, 6, 8) == [1, 2, 4]  # the fake run's checkpoints
    _fake_state(monkeypatch, run, 2)
    out, mir = tmp_path / "out", tmp_path / "mir"
    local, side = out / "F", mir / "F"
    _fake_run(local)
    _fake_run(side)
    (side / "ckpt/pre_resume2").mkdir()  # an earlier resume's, on the mirror's side only: n is 3 on both sides
    (side / "resume").mkdir()
    (side / "resume/state.pt").write_bytes(b"state")
    for k in (1, 3):  # dumps (dump_step), before and after the state's step
        (local / f"dump_step{k}.pt").write_bytes(bytes([k]))
    before = {name: (local / name).read_text() for name in ("train_loss.jsonl", "val.jsonl", "ckpt_index.jsonl")}
    _, record = M.prepare_resume(run, out, side / "resume/state.pt", mir, dict(test=True))
    assert record["n"] == 3 and record["records_from"] == dict(kind="local", path=str(local.resolve()))
    for name, text in before.items():  # the rows up to step 2, line for line; the whole file set aside
        assert (local / f"{name}.pre_resume3").read_text() == text
        kept = [line for line in text.splitlines(keepends=True) if json.loads(line)["step"] <= 2]
        assert (local / name).read_text() == "".join(kept)
    assert [r["step"] for r in M.read_jsonl(local / "val.jsonl")] == [0, 1, 2, 2]
    assert (local / "dump_step1.pt").exists() and not (local / "dump_step3.pt").exists()
    assert (local / "dump_step3.pt.pre_resume3").read_bytes() == bytes([3])
    for d in (local, side):
        assert (d / "ckpt/pre_resume3/step0000004.pt").read_bytes() == bytes([4]) * 10
        assert sorted(f.name for f in (d / "ckpt").glob("step*.pt")) == [M.ckpt_name(1), M.ckpt_name(2)]
        assert (d / "end.pre_resume3.json").exists() and not (d / "end.json").exists()
        assert (d / "mirror_log.jsonl.pre_resume3").exists() and (d / "log.txt").read_text() == "log\n"
    # the mirror's side is renamed only: its cut records come with the run's first copies
    assert not (side / "train_loss.jsonl").exists() and (side / "ckpt/pre_resume2").is_dir()
    assert sorted(record["set_aside"]) == ["local", "mirror"]
    cfg = json.loads((local / "config.resume3.json").read_text())
    assert cfg["run_id"] == "F" and cfg["resume"]["n"] == 3 and cfg["resume"]["step"] == 2


def test_a_resume_checks_the_records_before_it_changes_anything(tmp_path, monkeypatch):
    data = make_data(tmp_path / "d", [200])
    # part 12: a real state has stop, checkpoints fall on ckpt_grid's points only, and 2.6 reads val steps from the keys
    monkeypatch.setattr(M, "GRID_T0", T0)
    run = spec("F", data, max_steps=6, ckpt_grid=8)
    assert M.grid_steps(B, 6, 8) == [1, 2, 4]  # the fake run's checkpoints
    _fake_state(monkeypatch, run, 2)

    def case(name, change=None, local=False):
        out, mir = tmp_path / name / "out", tmp_path / name / "mir"
        _fake_run(mir / "F")
        if local:
            _fake_run(out / "F")
        if change:
            change(mir / "F", out / "F")
        (mir / "F/resume").mkdir()
        (mir / "F/resume/state.pt").write_bytes(b"state")
        return out, mir

    # no local run folder: the records (not the checkpoints) come from the mirror's folder
    out, mir = case("new")
    _, record = M.prepare_resume(run, out, mir / "F/resume/state.pt", mir, {})
    assert record["records_from"] == dict(kind="mirror", path=str((mir / "F").resolve()))
    assert not (out / "F/ckpt").exists() and (out / "F/train_loss.jsonl.pre_resume1").exists()

    def no_loss_2(m, o):
        text = (m / "train_loss.jsonl").read_text().splitlines(keepends=True)
        (m / "train_loss.jsonl").write_text(text[0] + "".join(text[2:]))

    def only_extra_val_2(m, o):
        rows = [r for r in M.read_jsonl(m / "val.jsonl") if r["step"] != 2 or "extra" in r["kinds"]]
        (m / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def mirror_cannot_rename(m, o):
        (m / "ckpt/pre_resume1").write_text("a file where the folder would go")

    for name, change, local, match in (("loss", no_loss_2, False, "training loss of steps \\[2\\]"),
                                       ("val", only_extra_val_2, False, "lack the val at the state's step 2"),
                                       ("rename", mirror_cannot_rename, True, "mirror's records .* could not be set")):
        out, mir = case(name, change, local)
        listing = sorted(str(f.relative_to(tmp_path / name)) for f in (tmp_path / name).rglob("*"))
        with pytest.raises(M.ToolError, match=match):
            M.prepare_resume(run, out, mir / "F/resume/state.pt", mir, {})
        after = sorted(str(f.relative_to(tmp_path / name)) for f in (tmp_path / name).rglob("*"))
        moved = [f for f in after if f not in listing and ("pre_resume" in f or "config.resume" in f)]
        assert not moved, (name, moved)  # nothing set aside on either side
        assert [f for f in after if f.startswith("mir/")] == [f for f in listing if f.startswith("mir/")]
        if local:
            assert after == listing
    # a state of another run is not resumed (ValueError: the process stops with exit code 2)
    out, mir = case("other")
    with pytest.raises(ValueError, match="not run G's"):
        M.prepare_resume(spec("G", data, max_steps=6), out, mir / "F/resume/state.pt", mir, {})


def test_12_a_stream_started_at_tB_gives_the_batches_from_step_t(tmp_path):
    data = make_data(tmp_path / "d", [100, 37, 250, 64])
    files = [data.dir / n for n in data.names]
    total = 451
    for bt, seq in ((16, 8), (64, 64), (24, 8), (100, 50), (129, 43)):  # 100 and 387 are file boundaries
        ref = M.TokenStream(files, bt, seq, CPU)
        batches = []
        with pytest.raises(M.DataExhausted):
            while True:
                batches.append(ref.next_batch())
        assert len(batches) == (total - 1) // bt
        for t in range(len(batches) + 1):
            stream = M.TokenStream(files, bt, seq, CPU, start=t * bt)
            assert stream.position == t * bt
            for u in range(t, len(batches)):
                x, y = stream.next_batch()
                assert x.dtype == torch.int32 and y.dtype == torch.int64
                assert torch.equal(x, batches[u][0]) and torch.equal(y, batches[u][1]), (bt, t, u)
            with pytest.raises(M.DataExhausted):
                stream.next_batch()
    with pytest.raises(M.DataExhausted, match="fewer than the start"):
        M.TokenStream(files, 16, 8, CPU, start=total + 1)


@SLOW
def test_13_deterministic_is_set_and_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "unset-me")  # records the state found, so main's setting goes after
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    data = make_data(tmp_path / "d", [200])
    js = tmp_path / "runs.json"
    js.write_text(json.dumps([raw_spec("D", data, max_steps=1)]))
    seen = []
    try:
        M.main(["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite",
                "stop_process", "--resume-every", "none", "--deterministic"], seq_len=SEQ, val_class_seqs=VCS,
               on_start=lambda model, opts: seen.append(torch.are_deterministic_algorithms_enabled()))
        enabled = torch.are_deterministic_algorithms_enabled()
        env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    finally:
        torch.use_deterministic_algorithms(False)
    assert enabled and seen == [True] and env == ":4096:8"
    d = rec(tmp_path / "out", "D")
    assert d.end["status"] == "complete"
    assert d.config["deterministic"] == dict(enabled=True, cublas_workspace_config=":4096:8")
    assert d.config["process"]["deterministic"] is True and d.config["process"]["resume_every"] == "none"
