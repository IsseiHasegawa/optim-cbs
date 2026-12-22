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
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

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
                "stop_process"], seq_len=SEQ, val_class_seqs=VCS)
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
    return SimpleNamespace(out=out, res=res, plan=plan, versions=versions, main_steps=main_steps, seconds=seconds)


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
