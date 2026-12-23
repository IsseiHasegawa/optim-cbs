"""exp07 part 4a (the request of 2026-12-22, secs. 2 and 5, tests 1 to 8): Figure B's estimator (figb_estimate.py and
figb_probe.py). CPU only, compile off, short sequences (seq_len 64); the model is #37's 8 layers at width 384, so a
gradient of 64 tokens takes about 1.5 s on the Mac. Tests that run a whole estimate are SLOW (skipped with
EXP07_QUICK=1). The modules are loaded by their paths; figb_estimate loads train_exp07 under the tools' name
("exp07_train"), so its T is the tools' module.
"""
import hashlib
import importlib.util
import json
import math
import os
import re
import resource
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
EXP = REPO / "experiments" / "exp07_colab_abcd"
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")
CPU = torch.device("cpu")


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


FE = _load("figb_estimate", "exp07_figb_estimate")
GT = _load("todo1_gputests", "exp07_todo1_gputests_tool")
FP, T, C = FE.FP, FE.T, FE.C
SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
RESERVED = "fineweb_train_000018.bin"


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def rel(a, b):
    return abs(a - b) / abs(b) if b != 0 else abs(a - b)


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def reserved_files(root, n_tokens, *, seed=5, sha=None):
    """A reserved folder with a fake fineweb_train_000018.bin and the reserved_files.json naming it first."""
    d = root / "reserved"
    d.mkdir(parents=True, exist_ok=True)
    toks = np.random.default_rng(seed).integers(0, T.VOCAB_SIZE, size=n_tokens)
    write_shard(d / RESERVED, toks)
    js = root / "reserved_files.json"
    js.write_text(json.dumps({"train_files": ["fineweb_train_000001.bin", "fineweb_train_000002.bin"], "reserved": [
        {"name": RESERVED, "sha256": sha or C.sha256_file(d / RESERVED)},
        {"name": "fineweb_train_000019.bin", "sha256": "0" * 64}]}))
    return SimpleNamespace(dir=d, json=js, toks=toks, path=d / RESERVED)


def make_data(root, sizes, *, seed=0):
    """A training folder (fineweb_train_000001.bin, ...), its val file and a reserved file outside it."""
    data = root / "train"
    data.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i, n in enumerate(sizes, start=1):
        write_shard(data / f"fineweb_train_{i:06d}.bin", rng.integers(0, T.VOCAB_SIZE, size=n))
    write_shard(data / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    res = reserved_files(root, 64 * 140 + 9)  # 140 sequences, for test 7's N = 128
    spec = json.loads(res.json.read_text())
    spec["train_files"] = [f"fineweb_train_{i:06d}.bin" for i in range(1, len(sizes) + 1)]
    res.json.write_text(json.dumps(spec))
    return SimpleNamespace(dir=data, json=res.json, reserved=res)


def run_spec(rid, data, **kw):
    run = dict(run_id=rid, polar="ns5", mu=0.95, batch_tokens=4 * SEQ, lr_ref=0.018, aux_mult=1.0, warmup_steps=0,
               seed=1, microbatch_seqs=1, max_steps=3, data_dir=str(data.dir), reserved_files=str(data.json),
               ewa_taus=[0.9], ewa_radius=["keep"], val_subset_m=8, val_microbatch_seqs=1, val_grid="ends",
               target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
               ckpt_grid=4)
    run.update(kw)
    return T.validate_run(run, SEQ, VCS)


def train(runs, out):
    """train_exp07's runs on the CPU at seq_len 64 with the token grid from 64 (checkpoints at steps 1, 2, 3, ...)."""
    old = T.GRID_T0
    T.GRID_T0 = 64
    try:
        res = T.run_all(runs, out, device=CPU, compile_on=False, process=dict(test=True), code="",
                        on_nonfinite="stop_process", resume_every="none", seq_len=SEQ, val_class_seqs=VCS,
                        restore_check="always")
    finally:
        T.GRID_T0 = old
    assert res.exit_code == 0 and all(r["status"] == "complete" for r in res), res
    return res


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


@pytest.fixture(scope="module")
def run3(tmp_path_factory):
    """Line 3 (ns5, beta 0.95), B = 256 tokens (4 sequences, training microbatch 1), 3 steps, checkpoints at 1, 2 and
    3, the dump of step 3 (test 7's B, the answer of 2026-12-22)."""
    root = tmp_path_factory.mktemp("run3")
    data = make_data(root, [800, 800])
    out = root / "out"
    train([run_spec("L3", data, dump_step=3)], out)
    cfg = json.loads((out / "L3" / "config.json").read_text())
    yield SimpleNamespace(root=root, data=data, dir=out / "L3", cfg=cfg)
    drop_pt(root)


def fresh_model(ckpt=None, seed=1):
    model = T.build_model(CPU, False)
    if ckpt is None:
        T.init_params(model, seed)
    else:
        FE.put_params(model, ckpt["params"])
    return model, FE.muonh_named(model)


# ----------------------------------------------------------------------------- test 1: the probe's sequences

def rule_by_hand(path, n, seq_len):
    """The rule of the request's 2.1 written again with the standard library alone."""
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    tokens = int.from_bytes(data[8:12], "little", signed=True)
    count = (tokens - 1) // seq_len
    keys = {i: hashlib.sha256(("exp07-figB-probe:" + sha + ":" + str(i)).encode("utf-8")).hexdigest()
            for i in range(count)}
    return sorted(range(count), key=lambda i: keys[i])[:n], tokens, count


def test_1_the_probe_sequences_follow_the_rule(tmp_path):
    res = reserved_files(tmp_path, 64 * 300 + 17)
    rec = FP.make_record(res.dir, res.json, n=100, seq_len=SEQ)
    want, tokens, count = rule_by_hand(res.path, 100, SEQ)
    assert rec["seqs"] == want and len(set(rec["seqs"])) == 100
    assert (rec["file"], rec["file_sha256"], rec["file_tokens"], rec["n_seqs_in_file"]) == (
        RESERVED, C.sha256_file(res.path), tokens, count) and count == 300
    assert rec["rule"] == "exp07-figB-probe:<file_sha256>:<n>" and (rec["n"], rec["seq_len"]) == (100, SEQ)
    assert list(rec) == list(FP.KEYS)
    # the tokens of each sequence: inputs [64 n, 64 n + 64), targets one later
    x, y = FE.probe_tensors(res.path, rec["seqs"], SEQ, CPU)
    assert x.dtype == torch.int32 and y.dtype == torch.int64 and x.shape == (100, SEQ) == y.shape
    for i, s in enumerate(rec["seqs"]):
        assert np.array_equal(x[i].numpy(), res.toks[SEQ * s:SEQ * s + SEQ])
        assert np.array_equal(y[i].numpy(), res.toks[SEQ * s + 1:SEQ * s + SEQ + 1])
    # the whole file: the last sequence ends at token 64 x 300 + 1 <= 19,217
    assert FP.make_record(res.dir, res.json, n=300, seq_len=SEQ)["seqs"] == rule_by_hand(res.path, 300, SEQ)[0]
    with pytest.raises(FP.ProbeError, match="the file holds 300 sequences, fewer than 301"):
        FP.make_record(res.dir, res.json, n=301, seq_len=SEQ)
    # the same input gives the same bytes, in reserved_files.json's form
    text = FP.record_text(rec)
    assert text == FP.record_text(FP.make_record(res.dir, res.json, n=100, seq_len=SEQ)) == C.json_text(rec)
    assert text.endswith("}\n") and text.startswith('{\n "file": ')
    path = tmp_path / "probe_seqs.json"
    path.write_text(text)
    assert FP.read_record(path, res.dir, res.json, n=100, seq_len=SEQ) == rec
    # one index changed, the n or the seq_len not the expected: refused
    bad = dict(rec, seqs=list(rec["seqs"]))
    bad["seqs"][37] = next(i for i in range(count) if i not in rec["seqs"])
    path.write_text(FP.record_text(bad))
    with pytest.raises(FP.ProbeError, match="seqs are not the order the rule gives"):
        FP.read_record(path, res.dir, res.json, n=100, seq_len=SEQ)
    path.write_text(text)
    with pytest.raises(FP.ProbeError, match="rule, n or seq_len"):
        FP.read_record(path, res.dir, res.json, n=99, seq_len=SEQ)
    # the SHA-256 of reserved_files.json is not the file's: refused before anything is made
    other = reserved_files(tmp_path / "x", 64 * 300 + 17, sha="0" * 64)
    with pytest.raises(FP.ProbeError, match="SHA-256 .* reserved_files.json has 0000"):
        FP.make_record(other.dir, other.json, n=100, seq_len=SEQ)
    with pytest.raises(FP.ProbeError, match="SHA-256"):
        FP.read_record(path, other.dir, other.json, n=100, seq_len=SEQ)
    # a file changed after the record was made
    res.path.write_bytes(res.path.read_bytes()[:-2] + b"\x01\x00")
    with pytest.raises(FP.ProbeError, match="SHA-256"):
        FP.read_record(path, res.dir, res.json, n=100, seq_len=SEQ)


# ----------------------------------------------------------------------------- test 2: the gradient function

def batch_of_step(run, k):
    """Step k's batch (k from 1), from the run's data order, as the training read it."""
    files = [run.data.dir / n for n in run.cfg["data"]["order"]]
    B = run.cfg["run"]["batch_tokens"]
    return T.TokenStream(files, B, SEQ, CPU, start=(k - 1) * B).next_batch()


def test_2_the_gradient_function_is_the_training_steps_bit_for_bit(run3):
    dump = torch.load(run3.dir / "dump_step3.pt", map_location="cpu", weights_only=True)
    ckpt = FE.load_ckpt(run3.dir / "ckpt" / T.ckpt_name(2))
    assert dump["step"] == 3 and ckpt["meta"]["step"] == 2 and dump["batch_start_token"] == 2 * 256
    model, named = fresh_model(ckpt)
    assert [name for name, _ in named] == dump["names"] and len(named) == 48
    x, y = batch_of_step(run3, 3)
    g = FE.gradients(model, named, x, y, run3.cfg["run"]["microbatch_seqs"])
    assert list(g) == dump["names"]
    for name in dump["names"]:
        assert g[name].dtype == torch.float32 and torch.equal(g[name], dump["G_raw"][name]), name
    # the weights are the checkpoint's before (dump W_prev) and after
    assert all(torch.equal(ckpt["params"][n], dump["W_prev"][n]) for n in dump["names"])
    assert T.params_sha256(model) == FE.ckpt_params_sha256(ckpt["params"], model)
    # another step's batch gives another gradient
    x2, y2 = batch_of_step(run3, 2)
    g2 = FE.gradients(model, named, x2, y2, 1)
    assert not torch.equal(g2[dump["names"][0]], dump["G_raw"][dump["names"][0]])
    with pytest.raises(ValueError, match="are not microbatches of 3"):
        FE.gradients(model, named, x, y, 3)


def test_2_the_48_matrices_are_the_trainings_choice():
    model, named = fresh_model()
    opt = T.build_optimizers(model, T.batch_hparams(256, 0.018, 1.0), mu=0.95, polar="ns5", fused=False,
                             compile_update=False)
    ids = {id(p) for p in opt[1].param_groups[0]["params"]}
    assert [n for n, p in model.named_parameters() if id(p) in ids] == [n for n, _ in named]
    assert [(n, tuple(p.shape)) for n, p in named] == FE.expected_muonh()
    assert sum(1 for _, p in named if p.shape[0] == p.shape[1]) == 32


# ----------------------------------------------------------------------------- test 3: numerator, denominators, extras

SHAPES3 = {"sq": (6, 6), "tall": (12, 6), "wide": (6, 12)}


def direct(gs, *, n, b_mb, scale, W):
    """The request's 2.3, 2.4 and 2.6 from all the G_j stacked, in float64, centered directly."""
    R = n // b_mb
    out = {}
    for name in gs[0]:
        Gs = torch.stack([g[name].double() / scale for g in gs])
        rec = dict(numerator={})
        for P in (n // 4, n // 2, n):
            RP = P // b_mb
            dev = Gs[:RP] - Gs[:RP].mean(0)
            Crow = b_mb / (RP - 1) * torch.einsum("jik,jlk->il", dev, dev)
            Ccol = b_mb / (RP - 1) * torch.einsum("jki,jkl->il", dev, dev)
            lr, lc = torch.linalg.eigvalsh(Crow), torch.linalg.eigvalsh(Ccol)
            tr = dict(row=float(lr.clamp_min(0).sqrt().sum()), col=float(lc.clamp_min(0).sqrt().sum()))
            rec["numerator"][str(P)] = dict(row_eig=lr, col_eig=lc, tr_row=float(torch.trace(Crow)), **tr,
                                            nu=min(tr.values()), chosen="row" if tr["row"] <= tr["col"] else "col",
                                            row_ratio=float(lr.min() / lr.max()), col_ratio=float(lc.min() / lc.max()),
                                            row_clipped=int((lr < 0).sum()), col_clipped=int((lc < 0).sum()))
        Gbar, GA, GB = Gs.mean(0), Gs[:R // 2].mean(0), Gs[R // 2:].mean(0)

        def polar(X):
            U, _, Vh = torch.linalg.svd(X, full_matrices=False)
            return U @ Vh
        Wd = W[name].double()
        w = Wd / torch.linalg.norm(Wd)
        rec.update(D0=float(torch.linalg.svdvals(Gbar).sum()),
                   Di=0.5 * float((GA * polar(GB)).sum() + (GB * polar(GA)).sum()), W_fro=float(torch.linalg.norm(Wd)),
                   w_s1=float(torch.linalg.svdvals(w).sum()), X=float((w * GA).sum()), Y=float((w * GB).sum()),
                   Z=float((w * Gbar).sum()), sv_G=torch.linalg.svdvals(Gbar), sv_GA=torch.linalg.svdvals(GA),
                   sv_GB=torch.linalg.svdvals(GB), E=float(torch.linalg.svdvals((GA - GB) / 2).sum()),
                   tr_Sigma=rec["numerator"][str(n)]["tr_row"], G_fro2=float((Gbar ** 2).sum()),
                   GA_dot_GB=float((GA * GB).sum()))
        out[name] = rec
    return out


def compare_materials(have, want, n, tol, worst):
    """have: the estimator's per-matrix records; want: direct()'s. Every value within tol (relative; arrays relative to
    their largest entry); the worst relative difference is kept in worst."""
    def scalar(key, a, b, ctx):
        d = rel(a, b)
        worst[key] = max(worst.get(key, 0.0), d)
        assert d <= tol, (key, a, b, d, ctx)

    def array(key, a, b, ctx):
        d = float((a.double() - b.double()).abs().max() / b.double().abs().max())
        worst[key] = max(worst.get(key, 0.0), d)
        assert a.shape == b.shape and d <= tol, (key, d, ctx)
    for name, w in want.items():
        h = have[name]
        for P in (n // 4, n // 2, n):
            hp, wp = h["numerator"][str(P)], w["numerator"][str(P)]
            ratios = dict(row=wp["row_ratio"], col=wp["col_ratio"])  # the reference's lambda_min / lambda_max
            array("eig", hp["row"]["eig"], wp["row_eig"], (name, P, "row", ratios))
            array("eig", hp["col"]["eig"], wp["col_eig"], (name, P, "col", ratios))
            for side in ("row", "col"):
                ctx = (name, P, side, ratios)
                scalar("tr_sqrt", hp[side]["tr_sqrt"], wp[side], ctx)
                scalar("min_over_max", hp[side]["min_over_max"], wp[side + "_ratio"], ctx)
                assert hp[side]["clipped"] == wp[side + "_clipped"], ("clipped", hp[side]["clipped"],
                                                                      wp[side + "_clipped"], ctx)
            scalar("nu", hp["nu"], wp["nu"], (name, P, ratios))
            scalar("tr_row", hp["tr_row"], wp["tr_row"], (name, P, ratios))
            assert hp["chosen"] == wp["chosen"], ("chosen", name, P, ratios)
        for key in ("D0", "Di", "W_fro", "w_s1", "X", "Y", "Z", "E", "tr_Sigma", "G_fro2", "GA_dot_GB"):
            scalar(key, h[key], w[key], name)
        for key in ("sv_G", "sv_GA", "sv_GB"):
            array(key, h[key], w[key], name)


@pytest.mark.parametrize("mean", [0.3, 10.0])
def test_3_numerator_denominators_and_extras_against_a_direct_float64_computation(mean):
    """R = 16 microbatches of b_mb = 2 sequences of 4 tokens (G_j = g_j / 8), random float32 g_j; mean 10 is a mean
    larger than the noise (sd 1)."""
    n, b_mb, seq_len = 32, 2, 4
    g = torch.Generator().manual_seed(int(mean * 10))
    mu = {name: mean * torch.randn(*shape, generator=g) for name, shape in SHAPES3.items()}
    gs = [{name: (mu[name] + torch.randn(*shape, generator=g)).float() for name, shape in SHAPES3.items()}
          for _ in range(n // b_mb)]
    W = {name: torch.randn(*shape, generator=g) for name, shape in SHAPES3.items()}
    acc = FE.Sums(SHAPES3, n=n, b_mb=b_mb, seq_len=seq_len, b_B=4, n_blocks=8, device=CPU)
    for gj in gs:
        acc.add(gj)
    with pytest.raises(ValueError, match="more than R = 16"):
        acc.add(gs[0])
    have = {name: dict(rec) for name, rec in acc.numerators().items()}
    for name, rec in acc.denominators(W).items():
        have[name].update(rec)
    want = direct(gs, n=n, b_mb=b_mb, scale=b_mb * seq_len, W=W)
    worst = {}
    compare_materials(have, want, n, 1e-10, worst)
    for name in SHAPES3:
        assert [have[name]["numerator"][str(P)]["R_P"] for P in (8, 16, 32)] == [4, 8, 16]
        assert have[name]["tr_Sigma"] == have[name]["numerator"]["32"]["tr_row"]
    if mean > 1:  # the mean dominates: the plug-in D_0 is above the halves' D_i
        assert all(have[x]["D0"] > 0 for x in SHAPES3)
    measured(f"test 3 (mean {mean}) max relative differences", {k: f"{v:.3g}" for k, v in sorted(worst.items())})


# ----------------------------------------------------------------------------- test 4: the block constants

def direct_gains(Cm):
    O = T.zeropower_via_newtonschulz5(Cm).double()
    c = Cm.double()
    return dict(a=float((c * O).sum() / torch.linalg.svdvals(c).sum()), b=float(torch.linalg.svdvals(O).max()),
                ell=float(O.square().sum().sqrt()))


def test_4_the_block_constants_are_the_ns5_outputs_gains():
    g = torch.Generator().manual_seed(4)
    worst = dict(a=0.0, b=0.0, ell=0.0)
    for m, k in ((384, 384), (1536, 384), (384, 1536), (64, 32)):
        for scale in (1.0, 3e3):
            Cm = (scale * torch.randn(m, k, generator=g)).float()
            got, want = FE.block_constants(Cm, "ns5"), direct_gains(Cm)
            worst["a"] = max(worst["a"], rel(got["a"], want["a"]))
            worst["b"] = max(worst["b"], abs(got["b"] - want["b"]))
            worst["ell"] = max(worst["ell"], rel(got["ell"], want["ell"]))
            assert got["sigma"].dtype == torch.float64 and got["sigma"].shape == (min(m, k),)
            assert "ell_svd" not in got
    measured("test 4 max differences (a relative, b absolute, l relative)", worst)
    assert worst["a"] <= 1e-5 and worst["b"] <= 1e-5 and worst["ell"] <= 1e-5


def test_4_line_3s_input_is_muon_updates_two_lerps_bit_for_bit():
    g = torch.Generator().manual_seed(5)
    for m, k in ((384, 384), (1536, 384), (384, 1536)):
        G = (1e3 * torch.randn(m, k, generator=g)).float()
        M = (1e3 * torch.randn(m, k, generator=g)).float()
        G0, M0 = G.clone(), M.clone()
        M2, Ck = FE.nesterov_input(G, M, 0.95)
        grad, mom = G.clone(), M.clone()
        T.muon_update(grad, mom, 0.95, True, polar="ns5")  # its lerp_ leave C in grad and M' in mom
        assert torch.equal(Ck, grad) and torch.equal(M2, mom)
        assert torch.equal(G, G0) and torch.equal(M, M0)  # the copies only
        assert torch.equal(FE.block_inputs({"x": G}, {"x": M}, 0.95)["x"], grad)
        assert FE.block_inputs({"x": G}, None, 0.0)["x"] is G


def test_4_rank_quantiles_and_small_singular_values():
    g = torch.Generator().manual_seed(6)
    m, k = 40, 24
    U, _ = torch.linalg.qr(torch.randn(m, m, generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64))
    sv = torch.tensor([50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.03, 0.02] + [0.01] * 4 + [0.0] * 8,
                      dtype=torch.float64)
    Cm = (U[:, :k] @ torch.diag(sv) @ V.T).float()
    got = FE.block_constants(Cm, "svd")
    F = float(Cm.double().square().sum().sqrt())
    assert got["F"] == pytest.approx(F, rel=1e-15)
    assert float((got["sigma"][:16] - sv[:16]).abs().max()) <= 1e-5 * 50
    assert got["rank"] == 16 and got["ell_svd"] == 4.0
    s = (got["sigma"] / got["F"]).numpy()
    assert got["s_quantiles"] == pytest.approx(list(np.quantile(s, [0.0, 0.001, 0.01], method="linear")), rel=1e-12,
                                               abs=1e-15)
    # below 1e-3 after the division by F = 55.1: 0.05, 0.03, 0.02, the four 0.01 and the 8 zeros
    assert got["s_min"] == float(s.min()) and got["n_below"] == int((s < 1e-3).sum()) == 15
    fs = FE.f_ns5(torch.from_numpy(s))
    assert got["a"] == pytest.approx(float((torch.from_numpy(s) * fs).sum() / s.sum()), rel=1e-14)


def test_4_a_block_is_its_microbatches_summed_in_order():
    """b_B = 4 sequences in microbatches of b_mb = 2: block_gradient and Sums' block (the estimator's way) are the same
    to the bit, and within 1e-6 of the 4 sequences computed at once by the gradient function (mbs = 2)."""
    model, named = fresh_model(seed=3)
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, T.VOCAB_SIZE, (4, SEQ), generator=g).to(torch.int32)
    y = torch.randint(0, T.VOCAB_SIZE, (4, SEQ), generator=g)
    block = FE.block_gradient(model, named, x, y, 2)
    whole = FE.gradients(model, named, x, y, 2)
    acc = FE.Sums({n: tuple(p.shape) for n, p in named}, n=8, b_mb=2, seq_len=SEQ, b_B=4, n_blocks=2, device=CPU)
    for j in range(2):
        acc.add(FE.gradients(model, named, x[2 * j:2 * j + 2], y[2 * j:2 * j + 2], 2))
    assert all(torch.equal(acc.blocks[0][n], block[n]) for n in block) and acc.blocks[1] is None
    diff = math.sqrt(sum(float((block[n].double() - whole[n].double()).square().sum()) for n in block))
    ref = math.sqrt(sum(float(whole[n].double().square().sum()) for n in block))
    measured("test 4 block vs at once, relative", diff / ref)
    assert diff / ref <= 1e-6


# ----------------------------------------------------------------------------- test 5: the composites

def mat(shape, *, nu, nu4=None, nu2=None, rows=None, D0, Di, W_fro, w_s1, X, Y, Z, E=1.0, tr_Sigma=1.0, G_fro2=1.0,
        GA_dot_GB=1.0, blocks):
    """A matrix's materials as composites() reads them (the numerator at N/4, N/2 and N = 8,192)."""
    m, k = shape
    tr = rows or dict(row=nu, col=nu * 1.5)
    num = {str(P): dict(nu=v, row=dict(tr_sqrt=tr["row"]), col=dict(tr_sqrt=tr["col"]))
           for P, v in ((2048, nu4 or nu), (4096, nu2 or nu), (8192, nu))}
    return dict(shape=[m, k], r=min(m, k), numerator=num, D0=D0, Di=Di, W_fro=W_fro, w_s1=w_s1, X=X, Y=Y, Z=Z, E=E,
                tr_Sigma=tr_Sigma, G_fro2=G_fro2, GA_dot_GB=GA_dot_GB, blocks=blocks)


def blocks_of(a, b, ell, s_min, rank=384):
    return [dict(a=ai, b=bi, ell=li, s_min=si, rank=rank) for ai, bi, li, si in zip(a, b, ell, s_min)]


def materials_of(mats, *, mu=0.95, step=108, polar="ns5"):
    return dict(run=dict(names=list(mats), seq_len=1024, mu=mu, K=step + 1, n=8192, polar=polar), matrices=mats)


M1 = mat((384, 1536), nu=0.8, nu4=0.79, nu2=0.795, D0=2.0, Di=1.7, W_fro=20.0, w_s1=15.0, X=0.01, Y=0.012, Z=0.011,
         blocks=blocks_of([0.93, 0.92, 0.94], [1.15, 1.17, 1.16], [17.0, 17.5, 16.8], [2e-3, 1e-3, 3e-3]))
M2 = mat((384, 384), nu=0.5, nu4=0.49, nu2=0.52, rows=dict(row=0.5, col=0.5), D0=1.1, Di=0.9, W_fro=12.0, w_s1=16.0,
         X=-0.004, Y=0.003, Z=-0.0015, E=0.4, tr_Sigma=3.0, G_fro2=0.02, GA_dot_GB=0.015,
         blocks=blocks_of([0.91, 0.95], [1.18, 1.14], [17.2, 18.0], [5e-4, 8e-4]))


def versions_by_hand(m):
    """The request's table of 2.7 for one matrix of materials m."""
    a = min(b["a"] for b in m["blocks"])
    b = max(x["b"] for x in m["blocks"])
    ells = [x["ell"] for x in m["blocks"]]
    aL, bL = FE.a_ns(min(x["s_min"] for x in m["blocks"]))
    return dict(main=(a, b, max(ells) / min(ells), max(ells)), lemma4=(aL, bL, max(ells) / min(ells), max(ells)),
                lemma4_rho_ba=(aL, bL, bL / aL, math.sqrt(m["r"]) * bL))


def rads(m):
    sgn = lambda v: (v > 0) - (v < 0)  # noqa: E731
    return 0.5 * (m["X"] * sgn(m["Y"]) + m["Y"] * sgn(m["X"])) * m["w_s1"], abs(m["Z"]) * m["w_s1"]


def hand(kappa, num, den):
    """kappa num^2 / den^2 written out, with 2.7's rule: +inf when the denominator (sum) is 0 or below."""
    return math.inf if den <= 0 else kappa * num ** 2 / den ** 2


def check(have, want, worst, key):
    if want == math.inf:
        worst.setdefault("infinite", []).append(key)
        assert have == math.inf, (key, have)
        return
    d = rel(have, want)
    worst[key] = max(worst.get(key, 0.0), d)
    assert d <= 1e-12, (key, have, want)


def test_5i_one_matrix_is_eq_17_in_every_version():
    kap = FE.kappa_nes(0.95, 109)
    out = FE.composites(materials_of({"m": M1}))
    rU, rL = rads(M1)
    worst = {}
    for ver, (a, b, rho, _) in versions_by_hand(M1).items():
        for side, D, r in (("U", M1["D0"], rU), ("L", M1["Di"], rL)):
            gT = D - (b / a) * rho * r  # ||G||^T of eq. (17) with this side's estimate
            want = hand(kap, (b / a) * rho * M1["numerator"]["8192"]["nu"], gT)
            assert want < math.inf
            v = out["versions"][ver]
            for key in ("A", "A2"):
                check(v[key][side]["seq"], want, worst, f"{ver} {key} {side}")
            check(v["per_matrix"][side]["m"]["seq"], want, worst, f"{ver} per {side}")
            assert v["A"][side]["nonpositive"] == 0 and v["A"][side]["infinite"] is False
    assert "infinite" not in worst
    measured("test 5(i) max relative difference", max(worst.values()))


def test_5ii_two_matrices_by_hand():
    mats = {"p": M1, "q": M2}
    kap = FE.kappa_nes(0.95, 109)
    out = FE.composites(materials_of(mats))
    worst = {}
    nu = {x: mats[x]["numerator"]["8192"]["nu"] for x in mats}
    rad = {x: rads(mats[x]) for x in mats}
    for ver in FE.VERSIONS:
        k = {x: versions_by_hand(mats[x])[ver] for x in mats}
        t = {x: k[x][1] / k[x][0] * k[x][2] for x in mats}
        w = {x: mats[x]["W_fro"] * k[x][0] / k[x][3] for x in mats}
        a_s, b_s, rho_s = min(k[x][0] for x in mats), max(k[x][1] for x in mats), max(k[x][2] for x in mats)
        t_s = b_s / a_s * rho_s
        w2 = {x: mats[x]["W_fro"] / k[x][3] for x in mats}
        for i, (side, Dk) in enumerate((("U", "D0"), ("L", "Di"))):
            d = {x: mats[x][Dk] - t[x] * rad[x][i] for x in mats}
            A = hand(kap, w["p"] * t["p"] * nu["p"] + w["q"] * t["q"] * nu["q"], w["p"] * d["p"] + w["q"] * d["q"])
            check(out["versions"][ver]["A"][side]["seq"], A, worst, "A")
            d2 = {x: mats[x][Dk] - t_s * rad[x][i] for x in mats}
            A2 = hand(kap, t_s * (w2["p"] * nu["p"] + w2["q"] * nu["q"]), w2["p"] * d2["p"] + w2["q"] * d2["q"])
            check(out["versions"][ver]["A2"][side]["seq"], A2, worst, "A2")
            for x in mats:
                check(out["versions"][ver]["per_matrix"][side][x]["seq"], hand(kap, t[x] * nu[x], d[x]), worst,
                      "per matrix")
            if ver == "main":
                ceil = hand(kap, w["p"] * t["p"] * nu["p"] + w["q"] * t["q"] * nu["q"],
                            w["p"] * mats["p"]["E"] + w["q"] * mats["q"]["E"])
                check(out["ceiling"]["seq"], ceil, worst, "ceiling")
                for P in ("2048", "4096"):
                    nP = {x: mats[x]["numerator"][P]["nu"] for x in mats}
                    v = hand(kap, w["p"] * t["p"] * nP["p"] + w["q"] * t["q"] * nP["q"],
                             w["p"] * d["p"] + w["q"] * d["q"])
                    check(out["numerator_check"][P][side]["seq"], v, worst, "numerator check")
    for side, (Dk, i) in dict(U=("D0", 0), L=("Di", 1), plugin=("D0", 1)).items():
        den = sum(mats[x][Dk] - rad[x][i] for x in mats)
        check(out["B"][side]["seq"], hand(kap, nu["p"] + nu["q"], den), worst, "B")
    # Naganuma et al.: the small side (p is 384 x 1536: the row side; q square: the row side), no kappa, no radial
    small = mats["p"]["numerator"]["8192"]["row"]["tr_sqrt"] + mats["q"]["numerator"]["8192"]["row"]["tr_sqrt"]
    check(out["naganuma"]["U"]["seq"], hand(1.0, small, mats["p"]["D0"] + mats["q"]["D0"]), worst, "Naganuma")
    check(out["naganuma"]["L"]["seq"], hand(1.0, small, mats["p"]["Di"] + mats["q"]["Di"]), worst, "Naganuma")
    tr = mats["p"]["tr_Sigma"] + mats["q"]["tr_Sigma"]
    check(out["euclid"]["unbiased"]["seq"], tr / sum(mats[x]["G_fro2"] - mats[x]["tr_Sigma"] / 8192 for x in mats),
          worst, "Euclid")
    check(out["euclid"]["halves"]["seq"], tr / sum(mats[x]["GA_dot_GB"] for x in mats), worst, "Euclid")
    assert out["kappa_w"] == kap and out["K"] == 109
    # the tall side: a 1536 x 384 matrix takes the column side for Naganuma et al.
    tall = dict(M1, shape=[1536, 384])
    out2 = FE.composites(materials_of({"t": tall}))
    check(out2["naganuma"]["U"]["seq"], (1.5 * 0.8) ** 2 / 2.0 ** 2, worst, "Naganuma")
    infinite = worst.pop("infinite", [])
    # most comparisons are finite values; the infinite ones (the lemma 4 versions' t* with s_min 5e-4) are listed
    assert len(infinite) <= 8 and set(worst) == {"A", "A2", "per matrix", "ceiling", "numerator check", "B",
                                                 "Naganuma", "Euclid"}
    measured("test 5(ii) max relative differences", {k: f"{v:.3g}" for k, v in worst.items()})
    measured("test 5(ii) infinite on both sides", infinite)


def test_5iii_a_denominator_at_or_below_0_is_infinite_counted_and_not_null():
    # X and Y of one sign: rad^U = (0.004 + 0.003) / 2 x 16 = 0.056 > D0, so U < 0; D_i < 0, so L < 0
    neg = dict(M2, X=0.004, Y=0.003, D0=0.01, Di=-0.2)
    out = FE.composites(materials_of({"p": M1, "q": neg}))
    for ver in FE.VERSIONS:
        v = out["versions"][ver]
        assert v["per_matrix"]["U"]["q"]["infinite"] is True and v["per_matrix"]["U"]["q"]["seq"] == math.inf
        assert v["per_matrix"]["U"]["p"]["infinite"] is False
        assert v["A"]["U"]["nonpositive"] == 1 and v["A"]["L"]["nonpositive"] == 1
    only = FE.composites(materials_of({"q": neg}))
    assert only["versions"]["main"]["A"]["L"]["infinite"] is True and only["B"]["L"]["infinite"] is True
    assert only["naganuma"]["L"]["infinite"] is True and only["naganuma"]["L"]["nonpositive"] == 1
    assert only["versions"]["main"]["A"]["L"]["token"] == math.inf
    js = json.loads(C.json_text(FE.jsonable(dict(value=only["versions"]["main"]["A"]["L"], none=None,
                                                 neg=-math.inf, nan=math.nan))))
    assert js["value"]["seq"] == {"infinite": True} and js["value"][FE.tau_key(0.9)] == {"infinite": True}
    assert js["none"] is None and js["neg"] == {"infinite": True, "sign": "negative"} and js["nan"] == {"nan": True}
    zero = dict(M2, GA_dot_GB=-1.0)
    eu = FE.composites(materials_of({"q": zero}))["euclid"]["halves"]
    assert eu["infinite"] is True and eu["nonpositive"] == 1


def test_5iv_kappa_against_the_weights():
    beta = 0.95
    table = {}
    for K in (1, 2, 50, 109, 201):
        w = [1 - beta ** 2] + [(1 - beta) * beta ** (k + 1) for k in range(1, K)]
        s = sum(w)
        direct = sum((x / s) ** 2 for x in w)
        got = FE.kappa_nes(beta, K)
        table[K] = (got, direct, rel(got, direct))
        assert rel(got, direct) <= 1e-12
    measured("test 5(iv) kappa (K: formula, weights, relative difference)", table)
    assert abs(FE.kappa_nes(beta, 1) - 1) <= 1e-12
    assert abs(FE.kappa_nes(beta, 50) - 0.0352140) <= 1e-7
    assert abs(FE.kappa_nes(beta, 10 ** 6) - 0.0303910) <= 1e-7
    assert FE.kappa_w(0.0, 109) == 1.0 and FE.kappa_w(beta, 109) == FE.kappa_nes(beta, 109)


def test_5v_tau_factors_and_tokens():
    assert abs(FE.bnd_factor(0.9) - 379.73666) <= 1e-5 and abs(FE.bnd_factor(0.5) - 11.656854) <= 1e-5
    e = FE.composites(materials_of({"m": M1}))["versions"]["main"]["A"]["U"]
    assert e["token"] == e["seq"] * 1024
    assert e["bnd_tau0p9"] == e["token"] * FE.bnd_factor(0.9) and e["bnd_tau0p5"] == e["token"] * FE.bnd_factor(0.5)


def test_5vi_line_1_constants_are_1_and_sqrt_r():
    low = dict(M1, blocks=[dict(b, rank=383 if i == 1 else 384) for i, b in enumerate(M1["blocks"])])
    out = FE.composites(materials_of({"m": M1, "low": low}, mu=0.0, polar="svd"))
    assert out["kappa_w"] == 1.0 and out["rank_below_r"] == {"m": False, "low": True}
    for ver in FE.VERSIONS:
        for x in ("m", "low"):
            c = out["versions"][ver]["constants"][x]
            assert (c["a"], c["b"], c["rho"], c["t"]) == (1.0, 1.0, 1.0, 1.0) and c["ell_max"] == math.sqrt(384)


def test_5vii_lemma_4s_interval_gains():
    got = dict(a01=FE.a_ns(0.01), a0001=FE.a_ns(1e-4))
    measured("test 5(vii) a_NS, b_NS at 0.01 and 1e-4", got)
    assert abs(got["a01"][0] - 0.681831) <= 1e-5 and abs(got["a01"][1] - 1.134357) <= 1e-5
    assert abs(got["a0001"][0] - 0.0484731) <= 1e-5 and abs(got["a0001"][1] - 1.202369) <= 1e-5
    assert FE.f_ns5 is GT.f_ns5  # one f (the request's 2.5)


# ----------------------------------------------------------------------------- test 6: the order of the expectations

def test_6_u_above_and_l_below_the_true_value_on_average():
    """G fixed (8 x 4), w fixed, t = 1.5, the halves' means G + 0.5 x Gaussian noise, 4,000 draws: mean U > ||G||^T >
    mean L, each by more than 3 standard errors."""
    g = torch.Generator().manual_seed(7)
    G = torch.randn(8, 4, generator=g, dtype=torch.float64)
    W = torch.randn(8, 4, generator=g, dtype=torch.float64) + 0.5 * G
    t, sd, draws = 1.5, 0.5, 4000
    w = W / torch.linalg.norm(W)
    truth = float(torch.linalg.svdvals(G).sum()) - t * abs(float((w * G).sum())) * float(torch.linalg.svdvals(w).sum())
    U, L = [], []
    for _ in range(draws):
        A = G + sd * torch.randn(8, 4, generator=g, dtype=torch.float64)
        B = G + sd * torch.randn(8, 4, generator=g, dtype=torch.float64)
        d = FE.denominators(A + B, A, 2, W)  # R = 2: G_A = A, G_B = B, Gbar = (A + B) / 2
        rU, rL = FE.radial(d["X"], d["Y"], d["Z"], d["w_s1"])
        U.append(d["D0"] - t * rU)
        L.append(d["Di"] - t * rL)
    U, L = np.array(U), np.array(L)
    se_u, se_l = U.std(ddof=1) / math.sqrt(draws), L.std(ddof=1) / math.sqrt(draws)
    ratios = ((U.mean() - truth) / se_u, (truth - L.mean()) / se_l)
    measured("test 6 (mean U - ||G||^T) / se, (||G||^T - mean L) / se", ratios)
    assert ratios[0] > 3 and ratios[1] > 3


# ----------------------------------------------------------------------------- tests 7 and 8: whole estimates

def probe_file(run, n):
    path = run.root / f"probe_seqs_{n}.json"
    path.write_text(FP.record_text(FP.make_record(run.data.reserved.dir, run.data.json, n=n, seq_len=SEQ)))
    return path


def reference(ckpt_path, probe_path, data, *, n, b_mb):
    """The materials from per-microbatch gradients by torch.autograd.grad on a model of its own (not the gradient
    function), stacked and centered directly; the blocks as the float32 sums of their microbatches."""
    ckpt = FE.load_ckpt(ckpt_path)
    model, named = fresh_model(ckpt)
    rec = FP.read_record(probe_path, data.reserved.dir, data.json, n=n, seq_len=SEQ)
    x, y = FE.probe_tensors(data.reserved.path, rec["seqs"], SEQ, CPU)
    params = [p for _, p in named]
    gs = []
    for j in range(n // b_mb):
        loss = model(x[j * b_mb:(j + 1) * b_mb], y[j * b_mb:(j + 1) * b_mb])
        gs.append({name: v.detach().float() for (name, _), v in zip(named, torch.autograd.grad(loss, params))})
    mats = direct(gs, n=n, b_mb=b_mb, scale=b_mb * SEQ, W={nm: ckpt["params"][nm] for nm, _ in named})
    meta = ckpt["meta"]
    b_B = meta["batch_tokens"] // SEQ
    per = b_B // b_mb
    blocks = []
    for k in range(FE.N_BLOCKS):
        acc = {name: gs[k * per][name].clone() for name, _ in named}
        for j in range(k * per + 1, (k + 1) * per):
            for name, _ in named:
                acc[name] += gs[j][name]
        if meta["mu"] > 0:
            acc = {name: acc[name].lerp(ckpt["momentum"][name].lerp(acc[name], 1 - meta["mu"]), meta["mu"])
                   for name, _ in named}
        blocks.append(acc)
    return mats, blocks, ckpt


def subtractions(mats, comps):
    """The subtractions the composites are built from, each as (D, t rad, d): in every version the recorded U_l and
    L_l (constants d_U, d_L) and A2's d*_l = D - t* rad, and B's three denominators (t = 1)."""
    out = {}
    for x, m in mats.items():
        rU, rL = FE.radial(m["X"], m["Y"], m["Z"], m["w_s1"])
        for ver, v in comps["versions"].items():
            t, ts = v["constants"][x]["t"], v["A2_constants"]["t"]
            out[(ver, "U", x)] = (m["D0"], t * rU, v["constants"][x]["d_U"])
            out[(ver, "L", x)] = (m["Di"], t * rL, v["constants"][x]["d_L"])
            out[(ver, "A2 U", x)] = (m["D0"], ts * rU, m["D0"] - ts * rU)
            out[(ver, "A2 L", x)] = (m["Di"], ts * rL, m["Di"] - ts * rL)
        out[("B", "U", x)] = (m["D0"], rU, m["D0"] - rU)
        out[("B", "L", x)] = (m["Di"], rL, m["Di"] - rL)
        out[("B", "plugin", x)] = (m["D0"], rL, m["D0"] - rL)
    return out


def compare_estimate(materials, comps, ref, worst, n):
    """The materials and the composites against the reference: everything relative 1e-10, except the subtractions of
    subtractions() (the answer of 2026-12-22): their difference over max(|D|, t |rad|) within 1e-10, and the same
    sign (d <= 0 or not) on both sides."""
    mats, blocks, ckpt = ref
    compare_materials(materials["matrices"], mats, n, 1e-10, worst)
    polar = ckpt["meta"]["polar"]
    for name, have in materials["matrices"].items():
        for k, bk in enumerate(have["blocks"]):
            want = FE.block_constants(blocks[k][name], polar)
            for key in ("F", "a", "b", "ell", "s_min"):
                d = rel(bk[key], want[key])
                worst["block " + key] = max(worst.get("block " + key, 0.0), d)
                assert d <= 1e-10, (name, k, key, bk[key], want[key], d)
            assert bk["rank"] == want["rank"] and bk["n_below"] == want["n_below"], (name, k)
            assert torch.equal(bk["sigma"], want["sigma"]), (name, k)
    # the composites of the reference materials (composites() itself is test 5's)
    ref_mats = {name: dict(materials["matrices"][name]) for name in mats}
    for name, w in mats.items():
        ref_mats[name].update({k: w[k] for k in ("D0", "Di", "W_fro", "w_s1", "X", "Y", "Z", "E", "tr_Sigma",
                                                  "G_fro2", "GA_dot_GB")})
        ref_mats[name]["numerator"] = {P: dict(nu=w["numerator"][P]["nu"], row=dict(tr_sqrt=w["numerator"][P]["row"]),
                                               col=dict(tr_sqrt=w["numerator"][P]["col"]))
                                       for P in w["numerator"]}
    want = FE.composites(dict(run=materials["run"], matrices=ref_mats))

    have_sub, want_sub = subtractions(materials["matrices"], comps), subtractions(ref_mats, want)
    assert set(have_sub) == set(want_sub)
    for key, (D, trad, d) in want_sub.items():
        got = have_sub[key][2]
        assert (got <= 0) == (d <= 0), ("the sign of a denominator differs", key, D, trad, got, d)
        e = abs(got - d) / max(abs(D), abs(trad))
        if e >= worst.get("subtraction", (0.0,))[0]:
            worst["subtraction"] = (e, key, D, trad, d)
        assert e <= 1e-10, ("subtraction", key, D, trad, got, d, e)

    def walk(a, b, path):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            for k in a:
                walk(a[k], b[k], path + (k,))
        elif len(path) == 5 and path[0] == "versions" and path[2] == "constants" and path[4] in ("d_U", "d_L"):
            return  # compared above, by the size of their terms
        elif isinstance(a, float) and math.isfinite(a):
            d = rel(a, b)
            if d >= worst.get("composites", (0.0,))[0]:
                worst["composites"] = (d, path)
            assert d <= 1e-10, ("composite", path, a, b, d)
        else:
            assert a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b)), (
                "differs (a nonpositive count or an infinite flag included)", path, a, b)
    walk(comps, want, ())


@SLOW
def test_7_end_to_end_line_3_and_line_1(run3, tmp_path):
    """The values mode on a line 3 checkpoint (step 2, momentum) and on a line 1 checkpoint (beta 0, no momentum):
    N = 128 sequences of 64 tokens in microbatches of b_mb = 4 (R = 32; R_P = 8, 16, 32) and 8 blocks of b_B = 4
    (one microbatch each). The answer of 2026-12-22: at P = N/4 the 32 x 64 = 2,048 tokens are at least the larger side
    1,536, so every C is of full rank, as in production (8,192 tokens a microbatch, R_P >= 256); with N = 16 the
    near-zero eigenvalues of a rank-deficient C made the comparison a test of rounding."""
    t0 = time.perf_counter()
    n, b_mb = 128, 4
    assert (n // 4) * SEQ >= max(max(shape) for _, shape in FE.expected_muonh()) == 1536
    assert run3.cfg["run"]["batch_tokens"] == 4 * SEQ  # b_B = 4
    worst = {}
    out1 = tmp_path / "out1"
    train([run_spec("L1", run3.data, polar="svd", mu=0.0, max_steps=2)], out1)
    built = []
    real_build = T.build_model

    def spy(device, compile_on):
        built.append(real_build(device, compile_on))
        return built[-1]
    for ckpt_path in (run3.dir / "ckpt" / T.ckpt_name(2), out1 / "L1" / "ckpt" / T.ckpt_name(2)):
        before = C.sha256_file(ckpt_path)
        probe = probe_file(run3, n)
        T.build_model = spy
        try:
            materials, comps, info = FE.values_mode(ckpt_path, probe, run3.data.reserved.dir, run3.data.json, b_mb=b_mb,
                                                    device=CPU, compile_on=False, n=n, seq_len=SEQ)
        finally:
            T.build_model = real_build
        ckpt = FE.load_ckpt(ckpt_path)
        assert C.sha256_file(ckpt_path) == before
        assert T.params_sha256(built[-1]) == info["params_sha256"] == FE.ckpt_params_sha256(ckpt["params"], built[-1])
        assert (materials["run"]["R"], materials["run"]["b_B"], materials["run"]["P"]) == (32, 4, [32, 64, 128])
        assert materials["run"]["K"] == 3 and comps["kappa_w"] == FE.kappa_w(ckpt["meta"]["mu"], 3)
        assert FE.materials_finite(materials)
        compare_estimate(materials, comps, reference(ckpt_path, probe, run3.data, n=n, b_mb=b_mb), worst, n)
        if ckpt["meta"]["polar"] == "svd":
            assert all("ell_svd" in b for m in materials["matrices"].values() for b in m["blocks"])
            assert set(comps["rank_below_r"]) == set(materials["run"]["names"])
        del materials, comps, info
    sub, comp = worst.pop("subtraction"), worst.pop("composites")
    measured("test 7 max relative differences", {k: f"{v:.3g}" for k, v in sorted(worst.items())})
    measured("test 7 max composite relative difference (value, path)", comp)
    measured("test 7 max subtraction difference over max(|D|, t |rad|) (value, (version, side, matrix), D, t rad, d)",
             sub)
    measured("test 7 seconds and the process's largest resident memory (bytes)",
             (round(time.perf_counter() - t0, 1), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    drop_pt(out1)


@SLOW
def test_7_the_estimate_command_writes_by_rename_with_its_sha256(run3, tmp_path, capsys):
    n = 128  # test 7's sizes (the answer of 2026-12-22): b_mb 4, b_B 4
    probe = probe_file(run3, n)
    prefix = tmp_path / "est" / "point_s2"
    prefix.parent.mkdir()
    args = SimpleNamespace(ckpt=str(run3.dir / "ckpt" / T.ckpt_name(2)), probe_seqs=str(probe),
                           reserved_dir=str(run3.data.reserved.dir), reserved_json=str(run3.data.json), probe_mbs=4,
                           out=str(prefix), val_jsonl=str(run3.dir / "val.jsonl"))
    renames = []
    real = os.replace

    def spy(a, b):
        renames.append((Path(a).name, Path(b).name))
        return real(a, b)
    os.replace = spy
    try:
        assert FE.estimate_command(args, n=n, seq_len=SEQ, compile_on=False, device=CPU) == 0
    finally:
        os.replace = real
    names = sorted(p.name for p in prefix.parent.iterdir())
    assert names == ["point_s2.json", "point_s2.pt", "point_s2.sha256.json"]
    assert ("point_s2.pt.tmp", "point_s2.pt") in renames and ("point_s2.json.tmp", "point_s2.json") in renames
    shas = json.loads((prefix.parent / "point_s2.sha256.json").read_text())
    assert shas == {"point_s2.pt": C.sha256_file(prefix.parent / "point_s2.pt"),
                    "point_s2.json": C.sha256_file(prefix.parent / "point_s2.json")}
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [f"written: {k} sha256 {v}" for k, v in shas.items()] + ["written: point_s2.sha256.json"]
    js = json.loads((prefix.parent / "point_s2.json").read_text())
    p = js["point"]
    assert (p["step"], p["tokens"], p["K"], p["probe_mbs"]) == (2, 512, 3, 4)
    assert p["kappa_w"] == FE.kappa_nes(0.95, 3) and p["lr"]["matrix_lr"] is not None
    assert p["probe_seqs_sha256"] == C.sha256_file(probe) and p["reserved_file"] == RESERVED
    assert p["reserved_file_sha256"] == C.sha256_file(run3.data.reserved.path)
    assert p["ckpt_sha256"] == C.sha256_file(args.ckpt) and set(p["code"]) >= {"figb_estimate_sha256", "train"}
    mats = torch.load(prefix.parent / "point_s2.pt", map_location="cpu", weights_only=True)
    assert mats["format"] == FE.MATERIALS_FORMAT and len(mats["matrices"]) == 48
    assert set(js["composites"]["versions"]) == set(FE.VERSIONS)
    # the raw val loss at the checkpoint's step, from val.jsonl (a val is taken at every checkpoint step)
    rows = [r for r in T.read_jsonl(run3.dir / "val.jsonl") if r["step"] == 2]
    assert rows and p["val_raw"] == [dict(subset_m=r["subset_m"], kinds=r["kinds"], loss=r["versions"]["raw"]["loss"])
                                     for r in rows]
    drop_pt(tmp_path)


def fake_ckpt(path, *, batch_tokens=SEQ, mu=0.95, polar="ns5", step=4, seed=2):
    """An analysis checkpoint of train_exp07's form without training: #37's init and a random momentum."""
    model, named = fresh_model(seed=seed)
    g = torch.Generator().manual_seed(seed)
    obj = dict(params={n: p.detach().clone() for n, p in model.named_parameters()},
               meta=dict(run_id="F", step=step, tokens=step * batch_tokens, batch_tokens=batch_tokens, seed=seed,
                         polar=polar, mu=mu, matrix_lr=0.01, aux_lr={}, lr_mult=1.0, kappa=1.0))
    if mu > 0:
        obj["momentum"] = {n: 100 * torch.randn(p.shape, generator=g) for n, p in named}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    return path


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """N = 8 sequences, b_mb = 1, B = 64 tokens (b_B = 1): the smallest estimate (R = 8, 8 blocks of 1)."""
    root = tmp_path_factory.mktemp("small")
    res = reserved_files(root, 64 * 20 + 3)
    ckpt = fake_ckpt(root / "in" / "ckpt.pt")
    probe = root / "in" / "probe_seqs.json"
    probe.write_text(FP.record_text(FP.make_record(res.dir, res.json, n=8, seq_len=SEQ)))
    yield SimpleNamespace(root=root, res=res, ckpt=ckpt, probe=probe)
    drop_pt(root)


def time_argv(s, out):
    return ["time", "--ckpt", str(s.ckpt), "--probe-seqs", str(s.probe), "--reserved-dir", str(s.res.dir),
            "--reserved-json", str(s.res.json), "--probe-mbs", "8", "--out-record", str(out)]


def keys_of(x, out=None):
    out = set() if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(k)
            keys_of(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            keys_of(v, out)
    return out


def numbers_of(x, out=None):
    out = [] if out is None else out
    if isinstance(x, torch.Tensor):
        out.extend(x.flatten().tolist())
    elif isinstance(x, dict):
        for v in x.values():
            numbers_of(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            numbers_of(v, out)
    elif isinstance(x, float):
        out.append(x)
    return out


TIME_LINE = re.compile(r"^(status: (complete|failed)|seconds_total: [0-9]+\.[0-9]{3}|seconds_first_microbatch: "
                       r"([0-9]+\.[0-9]{3}|-)|max_gpu_memory_allocated_bytes: ([0-9]+|-))$")


@SLOW
def test_8_the_time_mode_keeps_no_values(small, tmp_path, capsys, monkeypatch):
    materials, comps, _ = FE.values_mode(small.ckpt, small.probe, small.res.dir, small.res.json, b_mb=1, device=CPU,
                                         compile_on=False, n=8, seq_len=SEQ)
    names = set(materials["run"]["names"])
    value_keys = (keys_of(materials["matrices"]) | keys_of(comps)) - names
    out = FE.time_mode(small.ckpt, small.probe, small.res.dir, small.res.json, b_mb=1, device=CPU, compile_on=False,
                       n=8, seq_len=SEQ)
    assert tuple(out) == FE.TIME_KEYS and not (keys_of(out) & value_keys), keys_of(out) & value_keys
    assert out["settings"] == dict(n=8, b_mb=1, R=8, b_B=1, n_blocks=8, n_matrices=48, compiled=False)
    assert set(out["stages"]) == set(FE.STAGES) and out["materials_finite"] is True and out["gpu_memory"] is None
    mb = out["material_bytes"]
    shapes = [tuple(s) for s in materials["run"]["shapes"]]
    assert mb["sums"] == 8 * sum(m * k + m * m + k * k for m, k in shapes) and mb["sum_copies"] == 2 * mb["sums"]
    assert mb["block_gradients"] == 4 * 8 * sum(m * k for m, k in shapes)
    # the command line: only --out-record appears, only the fixed lines are printed
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    before = sorted(str(p.relative_to(small.root)) for p in small.root.rglob("*")) + sorted(os.listdir(work))
    rec_path = work / "time_record.json"
    monkeypatch.setattr(FE, "MBS_CHOICES", (8, 32))
    assert FE.main(time_argv(small, rec_path), n=8, seq_len=SEQ, compile_on=False, device=CPU) == 1  # b_mb 8: R = 1
    cap = capsys.readouterr()
    assert cap.err == "" and all(TIME_LINE.match(x) for x in cap.out.strip().splitlines())
    rec = json.loads(rec_path.read_text())
    assert tuple(rec) == FE.TIME_RECORD_KEYS and rec["status"] == "failed" and rec["exception_type"] == "ValueError"
    after = sorted(str(p.relative_to(small.root)) for p in small.root.rglob("*")) + sorted(os.listdir(work))
    assert after == sorted(before + ["time_record.json"])[:len(after)] and set(after) - set(before) == {
        "time_record.json"}
    rec_path.unlink()
    # the same through the time command at b_mb 1 (the keywords of a test): complete
    args = FE.parse(time_argv(small, rec_path))
    args.probe_mbs = 1
    assert FE.time_command(args, n=8, seq_len=SEQ, compile_on=False, device=CPU) == 0
    cap = capsys.readouterr()
    lines = cap.out.strip().splitlines()
    assert cap.err == "" and len(lines) == 4 and all(TIME_LINE.match(x) for x in lines)
    assert lines[0] == "status: complete"
    rec = json.loads(rec_path.read_text())
    assert tuple(rec) == FE.TIME_RECORD_KEYS and not (keys_of(rec) & value_keys)
    assert set(os.listdir(work)) == {"time_record.json"}
    # no number of the materials or composites in the record (beyond the settings' small integers)
    values = {f"{v:.6g}" for v in numbers_of(materials["matrices"]) + numbers_of(comps)
              if isinstance(v, float) and math.isfinite(v) and abs(v) not in (0.0, 1.0)}
    text = rec_path.read_text()
    assert not [v for v in values if re.search(r"(?<![0-9.])" + re.escape(v) + r"(?![0-9])", text) and "." in v]


@SLOW
def test_8_a_forced_exception_carries_no_value(small, tmp_path, monkeypatch):
    """The weights moved during the estimate (a gradient call that also nudges a weight): the record has the type and
    the text, and the text has no number with a decimal point."""
    real = FE.gradients
    calls = []

    def nudging(model, named, inputs, targets, mbs):
        out = real(model, named, inputs, targets, mbs)
        if not calls:
            with torch.no_grad():
                named[0][1].add_(1e-3)
        calls.append(1)
        return out
    monkeypatch.setattr(FE, "gradients", nudging)
    rec_path = tmp_path / "r.json"
    args = FE.parse(time_argv(small, rec_path))
    args.probe_mbs = 1
    assert FE.time_command(args, n=8, seq_len=SEQ, compile_on=False, device=CPU) == 1
    rec = json.loads(rec_path.read_text())
    assert rec["exception_type"] == "ValueError" and rec["exception_text"] == \
        "the model's parameters changed during the estimate"
    assert set(rec["stages"]) == set(FE.STAGES) - {"weights_check"}


def test_8_early_exceptions_carry_no_value(small, tmp_path):
    """A probe record with one index changed, a checkpoint without its momentum, a b_mb that does not divide b_B, and
    no GPU for the production command line: each text names files, shapes or settings only."""
    texts = []
    bad = json.loads(small.probe.read_text())
    bad["seqs"][0] = next(i for i in range(20) if i not in bad["seqs"])
    probe = tmp_path / "probe_bad.json"
    probe.write_text(FP.record_text(bad))
    ck = torch.load(small.ckpt, map_location="cpu", weights_only=True)
    del ck["momentum"]
    nomom = tmp_path / "nomom.pt"
    torch.save(ck, nomom)
    for ckpt, pr, b_mb, device in ((small.ckpt, probe, 1, CPU), (nomom, small.probe, 1, CPU),
                                   (small.ckpt, small.probe, 2, CPU), (small.ckpt, small.probe, 1, None)):
        rec_path = tmp_path / "r.json"
        args = FE.parse(time_argv(SimpleNamespace(ckpt=ckpt, probe=pr, res=small.res), rec_path))
        args.probe_mbs = b_mb
        assert FE.time_command(args, n=8, seq_len=SEQ, compile_on=False, device=device) == 1
        rec = json.loads(rec_path.read_text())
        assert tuple(rec) == FE.TIME_RECORD_KEYS and rec["status"] == "failed" and rec["settings"] is None
        texts.append(rec["exception_text"])
    assert texts[0] == "probe_seqs.json's seqs are not the order the rule gives"
    assert texts[1] == "nomom.pt: mu > 0 and no momentum"
    assert texts[2].startswith("N 8 with b_mb 2: R must be")
    assert texts[3] == "figb_estimate.py runs on the GPU"
    assert not any(re.search(r"\d\.\d|e[-+]\d", t) for t in texts)
    nomom.unlink()
