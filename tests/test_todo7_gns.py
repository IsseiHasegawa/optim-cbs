"""Spec 10-6 sec. 10 (exp03 TODO7): the probe's copies of the training code, the choice of the 72 Muon matrices, the
estimators against hand computations and known covariances, the train region, the analysis rules, the ledger, the job
and submit scripts (DRY_RUN, stand-ins for squeue, sacct, sbatch, nvidia-smi and python) and the W&B upload. CPU only,
no network, no GPU. Helpers shared with TODO3 and TODO8 come from their test files."""
import inspect
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_todo3_sweep as T3  # noqa: E402
import test_todo8_sweep as T8  # noqa: E402
import track3_gns_analysis as AN  # noqa: E402
import track3_gns_ledger as GL  # noqa: E402
import track3_gns_probe as G  # noqa: E402
import track3_ledger as TL  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import track3_tuned_hparams as HP  # noqa: E402
import upload_track3_gns_wandb as UW  # noqa: E402

B1 = 524288
TUNED = REPO / "scripts" / "track3_sweep36_tuned.py"
SHA = {"scripts/track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
       "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
       "scripts/track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2"}


# ----------------------------------------------------------------------------- 1. the copies

@pytest.mark.parametrize("lines", [(31, 56), (63, 160)])
def test_the_probe_copies_the_training_code_unchanged(lines):
    a, b = lines
    src = TUNED.read_text().splitlines(keepends=True)
    probe = (REPO / "scripts" / "track3_gns_probe.py").read_text()
    begin = (f"# ----- begin copy: scripts/track3_sweep36_tuned.py lines {a}-{b} (SHA-256 4276e1a6...), "
             "unchanged -----\n")
    end = f"# ----- end copy: scripts/track3_sweep36_tuned.py lines {a}-{b} -----\n"
    assert probe.count(begin) == 1 and probe.count(end) == 1
    body = probe[probe.index(begin) + len(begin):probe.index(end)]
    assert body == "".join(src[a - 1:b])
    first = {(31, 56): "def _load_data_shard(file: Path):\n", (63, 160): "class RMSNorm(nn.Module):\n"}[lines]
    assert body.startswith(first)


def test_the_training_files_have_the_sha256_of_sec_1():
    assert {rel: SL.sha256_file(REPO / rel) for rel in SHA} == SHA == GL.TRAINING_SHA256
    assert {f"scripts/{k}": v for k, v in G.CODE_SHA256.items()} == SHA
    diff = subprocess.run(["git", "-C", str(REPO), "diff", "ccd2698", "--", *SHA], capture_output=True, text=True)
    assert diff.returncode == 0 and diff.stdout == ""


# ----------------------------------------------------------------------------- 2. the 72 matrices

def test_the_72_muon_matrices_are_the_trainings():
    with torch.device("meta"):
        model = G.GPT(vocab_size=50304, num_layers=12, model_dim=768)
    names, params = G.muon_matrices(model)
    want = [p for p in model.blocks.parameters() if p.ndim >= 2]  # track3_sweep36_tuned.py line 299
    assert len(params) == len(want) == 72 and all(a is b for a, b in zip(params, want))
    shapes = {n.split(".", 2)[2]: tuple(p.shape) for n, p in zip(names, params) if n.startswith("blocks.0.")}
    assert shapes == {"attn.q.weight": (768, 768), "attn.k.weight": (768, 768), "attn.v.weight": (768, 768),
                      "attn.proj.weight": (768, 768), "mlp.fc.weight": (3072, 768), "mlp.proj.weight": (768, 3072)}
    assert [G.transposed(p.shape) for p in params].count(True) == 12  # mlp.fc in every layer
    assert all(G.orient(torch.empty(p.shape, device="meta")).shape[0] == 768 for p in params)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    model = G.GPT(vocab_size=97, num_layers=1, model_dim=128)
    for p in model.parameters():  # the training's proj weights start at 0; here every gradient should be nonzero
        torch.nn.init.normal_(p, std=0.05)
    return model.float()


def test_gradients_are_the_mean_over_the_sequences_of_the_summed_loss():
    model = tiny_model()
    torch.manual_seed(1)
    inputs = torch.randint(0, 97, (8, 16))
    targets = torch.randint(0, 97, (8, 16))
    sums = G.Sums(n_blocks=2, block=2, opposite=False)
    names = G.gradients(model, inputs, targets, sums, n_mb=4, mbs=2)
    assert names == G.muon_matrices(model)[0] and sums.transposed == [False, False, False, False, True, False]
    assert all(p.grad is None for p in model.parameters())  # nothing kept after each microbatch
    # microbatch 1 (sequences 2, 3): the mean over its two sequences of each sequence's summed-loss gradient
    _, params = G.muon_matrices(model)
    per_seq = []
    for i in (2, 3):
        model.zero_grad()
        model(inputs[i:i + 1], targets[i:i + 1]).backward()
        per_seq.append([p.grad.detach().double().clone() for p in params])
    want = [G.orient((a + b) / 2) for a, b in zip(*per_seq)]
    got = [s1 - s0 for s1, s0 in zip(sums.S1[0], sums.shift)]  # block 0 holds microbatches 0 and 1
    for g, w in zip(got, want):
        assert torch.allclose(g, w, rtol=1e-5, atol=1e-9)


# --- revision 1: the fp32 record after the point, in two parts per microbatch

def test_r1_a_two_parts_give_the_microbatch_gradient():
    model = tiny_model().double()
    torch.manual_seed(2)
    inputs = torch.randint(0, 97, (16, 16))
    targets = torch.randint(0, 97, (16, 16))
    one, two = G.Sums(n_blocks=2, block=2, opposite=False), G.Sums(n_blocks=2, block=2, opposite=False)
    G.gradients(model, inputs, targets, one, n_mb=4, mbs=4)
    G.gradients(model, inputs, targets, two, n_mb=4, mbs=4, splits=2)
    for a, b in zip(one.shift + one.S1[0] + one.S1[1], two.shift + two.S1[0] + two.S1[1]):
        assert float((a - b).norm() / a.norm()) <= 1e-12
    with pytest.raises(ValueError, match="do not split"):
        G.gradients(model, inputs, targets, G.Sums(n_blocks=2, block=2), n_mb=4, mbs=4, splits=3)


REAL_GRADIENTS = G.gradients


def fp32_case(tmp_path, monkeypatch, fp32_fails, slow=False):
    """run_steps of a pilot on a tiny model, the main gradients and estimators stood in for (the fp32 stage either
    fails with an out of memory error or runs for real); returns (gradients calls, out dir, done, model, region)."""
    model = tiny_model()
    model.embed.bfloat16()
    calls = []
    out = tmp_path / "gns"
    out.mkdir()

    def grads(model_, inputs, targets, sums, n_mb, mbs=G.MBS, splits=1):
        calls.append(dict(n_mb=n_mb, mbs=mbs, splits=splits, embed=model_.embed.weight.dtype,
                          point_written=(out / "point_step003250.json").is_file()))
        if splits == 1:
            return G.muon_matrices(model_)[0]
        if not fp32_fails:
            return REAL_GRADIENTS(model_, inputs, targets, sums, n_mb, mbs, splits)
        model_(inputs[:2], targets[:2]).backward()  # a gradient left behind by the failed stage
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 12.28 GiB")

    main = dict(b_s1_tokens=1.0, b_simple_tokens=2.0)
    r_check = [dict(R=256, b_s1_tokens=3.0, b_simple_tokens=4.0)]
    monkeypatch.setattr(G, "gradients", grads)
    monkeypatch.setattr(G, "load_point", lambda path, sha, step: model.state_dict())
    monkeypatch.setattr(G, "val_loss", lambda *a: 3.3)
    monkeypatch.setattr(G, "check_eval_step", lambda *a: dict(eval_step=False))
    monkeypatch.setattr(G, "estimators_muon", lambda sums, names: dict(main=main, r_check=r_check))
    monkeypatch.setattr(G, "MAIN_SECONDS", -1 if slow else G.MAIN_SECONDS)
    cfg = dict(mode="pilot", steps=[3250], out=out, ckpt_dir=tmp_path, val_repeat=1, fp32=True)
    parent = dict(B=B1, K=3250, evals={}, save_steps=HP.save_steps(3250))
    base = dict(todo="todo7", mode="pilot", parent_run_id="p", batch_tokens=B1, train_steps=3250, probe_sha256="x")
    torch.manual_seed(3)
    region = (torch.randint(0, 97, (256 * 64, 8)), torch.randint(0, 97, (256 * 64, 8)))
    done = []
    G.run_steps(cfg, model, {3250: dict(sha256="s")}, region, (None, None), parent, base, done)
    return calls, out, done, model, region


def test_r1_b_the_main_gradients_are_not_split(tmp_path, monkeypatch):
    calls, _, _, _, _ = fp32_case(tmp_path, monkeypatch, fp32_fails=True)
    # the main: 1024 microbatches of 64; the fp32 record only after the point's JSON is written
    assert calls[0] == dict(n_mb=G.N_MB, mbs=64, splits=1, embed=torch.bfloat16, point_written=False)
    assert calls[1] == dict(n_mb=256, mbs=64, splits=2, embed=torch.float32, point_written=True)
    assert G.FP32_SPLITS == 2 and G.MBS == 64
    assert inspect.signature(REAL_GRADIENTS).parameters["splits"].default == 1


@pytest.mark.parametrize("slow", [False, True])
def test_r1_c_e_a_failed_fp32_stage_keeps_the_point_and_the_exit_code(tmp_path, monkeypatch, slow):
    _, out, done, model, _ = fp32_case(tmp_path, monkeypatch, fp32_fails=True, slow=slow)
    assert sorted(f.name for f in out.iterdir()) == ["fp32_step003250.json", "point_step003250.json"]
    point = json.loads((out / "point_step003250.json").read_text())
    assert point["step"] == 3250 and point["main"]["b_s1_tokens"] == 1.0 and not any("fp32" in k for k in point)
    fp = json.loads((out / "fp32_step003250.json").read_text())
    assert (fp["status"], fp["error_type"], fp["step"]) == ("failed", "OutOfMemoryError", 3250)
    assert "12.28 GiB" in fp["error"] and "b_s1_tokens" not in fp
    assert G.exit_code(done) == (G.EXIT_SLOW if slow else 0)  # the main results only
    assert model.embed.weight.dtype == torch.bfloat16  # (e) back after the exception
    assert all(p.grad is None for p in model.parameters())


def test_r1_the_fp32_stage_when_it_succeeds(tmp_path, monkeypatch):
    _, out, done, model, region = fp32_case(tmp_path, monkeypatch, fp32_fails=False)
    fp = json.loads((out / "fp32_step003250.json").read_text())
    assert fp["status"] == "ok" and (fp["bf16_b_s1_tokens"], fp["bf16_b_simple_tokens"]) == (3.0, 4.0)
    assert fp["splits"] == 2 and fp["blocks"] == [0, 1, 2, 3] and fp["seconds"]["total"] > 0
    assert model.embed.weight.dtype == torch.bfloat16 and G.exit_code(done) == 0
    # the same R = 256 estimate as an unsplit float32 run
    model.embed.float()
    ref = G.Sums(n_blocks=4, opposite=False)
    REAL_GRADIENTS(model, region[0], region[1], ref, 256)
    e = G.estimate(ref, (0, 1, 2, 3))[0]
    assert fp["b_s1_tokens"] == pytest.approx(e["b_s1_tokens"], rel=1e-4)
    assert fp["b_simple_tokens"] == pytest.approx(e["b_simple_tokens"], rel=1e-4)


# ----------------------------------------------------------------------------- 3. the estimators

def feed(shapes, n_blocks, block, seed=0, mean=0.3, scale=1.0, opposite=True):
    """Sums of random oriented float64 microbatch gradients; returns (sums, the gradients in order)."""
    gen = torch.Generator().manual_seed(seed)
    sums = G.Sums(n_blocks=n_blocks, block=block, opposite=opposite)
    raw = []
    for _ in range(n_blocks * block):
        gs = [G.orient(mean + scale * torch.randn(s, generator=gen, dtype=torch.float64)) for s in shapes]
        raw.append(gs)
        sums.add(gs)
    sums.transposed = [G.transposed(s) for s in shapes]
    return sums, raw


def test_a_r2_by_hand():
    sums, raw = feed([(3, 5), (4, 4)], n_blocks=2, block=1)
    e = G.estimate(sums, (0, 1))[0]
    R, B = 2, 128
    num = den = tr = f2 = 0.0
    for l in range(2):
        g0, g1 = raw[0][l].numpy(), raw[1][l].numpy()
        gm = (g0 + g1) / 2
        C = (B / (R - 1)) * (1 / R) * ((g0 - gm) @ (g0 - gm).T + (g1 - gm) @ (g1 - gm).T)
        num += np.sqrt(np.clip(np.linalg.eigvalsh(C), 0, None)).sum()
        den += np.linalg.svd(gm, compute_uv=False).sum()
        tr += np.trace(C)
        f2 += (gm * gm).sum()
    assert e["R"] == 2 and e["probe_batch_seq"] == 128
    assert e["b_s1_seq"] == pytest.approx(num ** 2 / den ** 2, rel=1e-10)
    assert e["b_simple_seq"] == pytest.approx(tr / f2, rel=1e-12)
    assert e["b_s1_tokens"] == pytest.approx(1024 * num ** 2 / den ** 2, rel=1e-10)
    corr = f2 - tr / B
    assert e["b_simple_corr_seq"] == (pytest.approx(tr / corr, rel=1e-12) if corr > 0 else None)


def test_b_the_shifted_sums_give_the_centred_covariance():
    sums, raw = feed([(5, 7), (6, 6), (9, 4)], n_blocks=16, block=4, mean=50.0)  # a large mean: shifting matters
    for blocks in ((0, 1, 2, 3), tuple(range(16)), (2, 5, 11)):
        Gb, C, R, B = G.covariance(sums, blocks)
        for l in range(3):
            X = torch.stack([raw[k * 4 + i][l] for k in blocks for i in range(4)])
            m = X.mean(0)
            direct = (B / (R - 1)) * (1 / R) * sum((x - m) @ (x - m).mT for x in X)
            assert torch.allclose(Gb[l], m, rtol=1e-14)
            assert float((C[l] - direct).abs().max() / direct.abs().max()) < 1e-12


def test_c_the_jackknife_is_the_estimate_without_one_block():
    shapes = [(4, 6), (7, 5), (5, 5)]
    sums, raw = feed(shapes, n_blocks=16, block=3, seed=3)
    res = G.estimators_muon(sums, ["a", "b", "c"])
    for k in (0, 7, 15):
        again = G.Sums(n_blocks=15, block=3)
        for j, gs in enumerate(raw):
            if j // 3 != k:
                again.add(gs)
        e = G.estimate(again, tuple(range(15)))[0]
        for key in ("b_s1_seq", "b_simple_seq", "b_simple_corr_seq"):
            assert res["jackknife"][k][key] == pytest.approx(e[key], rel=1e-10), (k, key)


def test_d_the_lower_denominator():
    gen = torch.Generator().manual_seed(5)
    Gt = [torch.randn(4, 6, generator=gen, dtype=torch.float64), torch.randn(5, 5, generator=gen, dtype=torch.float64)]
    true = sum(float(torch.linalg.svdvals(g).sum()) for g in Gt)
    # the two halves the same: D_low = sum |G|_S1
    same = G.Sums(n_blocks=16, block=1)
    for _ in range(16):
        same.add([g.clone() for g in Gt])
    assert G.lower_denominator(same) == pytest.approx(true, rel=1e-12)
    # independent noise: on average at most sum |G|_S1 (and the plain |G_bar|_S1 is above it on average)
    lows, plain = [], []
    for t in range(200):
        s = G.Sums(n_blocks=16, block=1, opposite=False)
        for _ in range(16):
            s.add([g + 2.0 * torch.randn(g.shape, generator=gen, dtype=torch.float64) for g in Gt])
        lows.append(G.lower_denominator(s))
        plain.append(sum(G.nuclear_norms(G.covariance(s, tuple(range(16)))[0])))
    assert np.mean(lows) <= true < np.mean(plain)


def test_e_only_more_rows_than_columns_are_turned():
    assert G.transposed((3072, 768)) and not G.transposed((768, 3072)) and not G.transposed((768, 768))
    x = torch.zeros(6, 4)
    assert G.orient(x).shape == (4, 6) and G.orient(x.mT).shape == (4, 6)
    assert G.orient(torch.zeros(5, 5)).shape == (5, 5)


@pytest.mark.parametrize("ratio, stops", [(-1.0001e-10, True), (-0.9999e-10, False), (0.0, False)])
def test_f_a_negative_eigenvalue_stops_at_1e_10(monkeypatch, ratio, stops):
    sums, _ = feed([(4, 6), (5, 5)], n_blocks=16, block=2)
    real = G.eigenvalues
    first = []

    def eig(mats):
        lam = real(mats)
        if not first:  # the covariances of the main estimate: one eigenvalue of the first matrix set to ratio x max
            first.append(1)
            lam[0] = lam[0].clone()
            lam[0][0] = ratio * float(lam[0].max())
        return lam
    monkeypatch.setattr(G, "eigenvalues", eig)
    if stops:
        with pytest.raises(G.ProbeStop, match="below -1e-10"):
            G.estimators_muon(sums, ["a", "b"])
    else:
        assert G.estimators_muon(sums, ["a", "b"])["min_eig_ratios"]["main"] == pytest.approx(ratio, abs=1e-14)


def test_g_the_covariance_is_per_sequence(tmp_path):
    """Per-sequence gradients G + A Z (Z with iid N(0, 1) entries): the row covariance is n A A^T. The probe's C from
    64-sequence microbatches must approach it (a wrong factor of 64 would be off by 64)."""
    rng = np.random.default_rng(7)
    shapes = [(3, 5), (6, 4)]  # the second is turned
    Gt = [rng.normal(size=s) for s in shapes]
    A = [rng.normal(size=(min(s), min(s))) * 0.5 for s in shapes]
    sums = G.Sums(n_blocks=16, block=64, opposite=False)
    for _ in range(1024):
        grads = []
        for g, a in zip(Gt, A):
            go = g.T if G.transposed(g.shape) else g
            Z = rng.normal(size=(64,) + go.shape)
            seqs = go + np.einsum("ij,sjk->sik", a, Z)
            grads.append(torch.from_numpy(seqs.mean(0)))
        sums.add(grads)
    sigma = [go.shape[1] * a @ a.T for go, a in zip([g.T if G.transposed(g.shape) else g for g in Gt], A)]
    Gb, C, R, B = G.covariance(sums, tuple(range(16)))
    tr_true = sum(np.trace(s) for s in sigma)
    half_true = sum(np.sqrt(np.clip(np.linalg.eigvalsh(s), 0, None)).sum() for s in sigma)
    tr = sum(float(c.diagonal().sum()) for c in C)
    half = sum(G.sqrt_trace(x) for x in G.eigenvalues(C))
    assert tr == pytest.approx(tr_true, rel=0.03) and half == pytest.approx(half_true, rel=0.03)
    e = G.estimate(sums, tuple(range(16)))[0]
    f2_true = sum((g * g).sum() for g in Gt)
    assert e["b_simple_seq"] == pytest.approx(tr_true / f2_true, rel=0.05)
    # R = 256 is farther than R = 1024 from the truth only by sampling, not by a factor
    small = G.estimate(sums, (0, 1, 2, 3))[0]
    assert small["tr_sigma"] == pytest.approx(tr_true, rel=0.08)


def test_h_the_nuclear_norms_are_summed_before_squaring():
    sums, raw = feed([(3, 8), (8, 3), (5, 5)], n_blocks=16, block=2, seed=9)
    e = G.estimate(sums, tuple(range(16)))[0]
    Gb, C, _, _ = G.covariance(sums, tuple(range(16)))
    a = [np.sqrt(np.clip(np.linalg.eigvalsh(c.numpy()), 0, None)).sum() for c in C]
    b = [np.linalg.svd(g.numpy(), compute_uv=False).sum() for g in Gb]
    assert e["b_s1_seq"] == pytest.approx(sum(a) ** 2 / sum(b) ** 2, rel=1e-10)
    wrong = sum(x ** 2 for x in a) / sum(x ** 2 for x in b)
    assert abs(e["b_s1_seq"] - wrong) > 1e-3 * wrong


def test_tokens_only_for_the_noise_scales_and_the_probe_batch():
    sums, _ = feed([(4, 6), (5, 5)], n_blocks=16, block=2, seed=13)
    res = G.estimators_muon(sums, ["a", "b"])
    keys = {k for part in (res["main"], res["lower"], res["opposite"], *res["r_check"], *res["jackknife"])
            for k in part if k.endswith("_tokens")}
    assert keys == {"b_s1_tokens", "b_s1_low_tokens", "b_s1_col_tokens", "b_simple_tokens", "b_simple_corr_tokens",
                    "probe_batch_tokens"}
    assert "num_s1_seq" in res["main"] and "num_s1_tokens" not in res["main"]
    assert "num_s1_col_seq" in res["opposite"] and "num_s1_col_tokens" not in res["opposite"]
    m = res["main"]
    for k in ("b_s1", "b_simple", "b_simple_corr", "probe_batch"):
        assert m[f"{k}_tokens"] == pytest.approx(1024 * m[f"{k}_seq"])
    assert res["lower"]["b_s1_low_tokens"] == pytest.approx(1024 * res["lower"]["b_s1_low_seq"])
    assert res["opposite"]["b_s1_col_tokens"] == pytest.approx(1024 * res["opposite"]["b_s1_col_seq"])
    assert G.tokens(dict(num_s1_seq=2.0, tr_sigma=3.0, b_s1_seq=4.0)) == dict(num_s1_seq=2.0, tr_sigma=3.0,
                                                                              b_s1_seq=4.0, b_s1_tokens=4096.0)


def test_i_the_opposite_side_has_the_same_trace():
    sums, _ = feed([(3, 8), (8, 3), (5, 5)], n_blocks=16, block=2, seed=11)
    res = G.estimators_muon(sums, ["a", "b", "c"])
    assert res["opposite"]["tr_col_vs_tr_max_rel_diff"] < 1e-12
    assert res["opposite"]["b_s1_col_seq"] > 0 and res["opposite"]["b_s1_col_tokens"] == pytest.approx(
        1024 * res["opposite"]["b_s1_col_seq"])
    assert len(res["jackknife"]) == 16 and [r["R"] for r in res["r_check"]] == [8, 16, 32]
    assert set(res["min_eig_ratios"]) >= {"main", "R8", "R16", "R32", "jackknife_0", "jackknife_15", "opposite"}


# ----------------------------------------------------------------------------- 4'. the data

def no_pin(monkeypatch):
    """CPU has no pinned memory: torch.empty without pin_memory while the copied loader runs (the copy is not
    changed)."""
    real = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: real(*a, **kw))


def write_shard(path, tokens):
    path.write_bytes(np.array([20240520, 1, len(tokens)] + [0] * 253, dtype=np.int32).tobytes()
                     + np.asarray(tokens, dtype=np.uint16).tobytes())


def test_the_train_region_is_shard_u_from_its_start(tmp_path, monkeypatch):
    d = tmp_path / "data" / "fineweb10B"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    shards = [rng.integers(0, 50000, size=3000) for _ in range(6)]
    for i, t in enumerate(shards):
        write_shard(d / f"fineweb_train_{i:06d}.bin", t)
    monkeypatch.chdir(tmp_path)
    no_pin(monkeypatch)
    monkeypatch.setattr(G, "first_runs", lambda: [(1000, 2), (1000, 4), (500, 11)])  # use 1, 2 and 3 shards
    monkeypatch.setattr(G, "REGION_TOKENS", 2001)
    inputs, targets, rec = G.train_region(G._load_data_shard)
    assert rec["shard_index"] == 3 and rec["shards_used_by_first_runs"] == {"1000_2": 1, "1000_4": 2, "500_11": 3}
    assert rec["file"].endswith("fineweb_train_000003.bin") and rec["start"] == 0 and rec["tokens"] == 2001
    assert np.array_equal(inputs.numpy(), shards[3][:2000]) and np.array_equal(targets.numpy(), shards[3][1:2001])
    # the training's loader cuts buf = tokens[pos:][:n + 1], inputs buf[:-1], targets buf[1:] (lines 50-52)
    assert inputs.dtype == torch.uint16
    monkeypatch.setattr(G, "REGION_TOKENS", 3001)
    with pytest.raises(G.ProbeStop, match="fewer than 3001"):
        G.train_region(G._load_data_shard)
    monkeypatch.setattr(G, "REGION_TOKENS", 2001)
    monkeypatch.setattr(G, "first_runs", lambda: [(1000, 12)])  # every shard used (2 batches each)
    with pytest.raises(G.ProbeStop, match="none after the first runs"):
        G.train_region(G._load_data_shard)
    monkeypatch.setattr(G, "first_runs", lambda: [(1000, 15)])  # more than the shards give
    with pytest.raises(G.ProbeStop, match="the shard plan of the first runs"):
        G.train_region(G._load_data_shard)


def test_the_val_loss_check_at_eval_steps():
    B, K = 524288, 3250
    steps = S.eval_steps(B, K, 65_536_000)
    assert 1625 in steps and 3250 in steps and 407 not in steps
    evals = {1625: 3.40, 3250: 3.2795}
    assert G.check_eval_step(407, 3.9, evals, B, K) == dict(eval_step=False)
    got = G.check_eval_step(3250, 3.2795 + 4.9e-4, evals, B, K)
    assert got["eval_step"] and got["diff"] == pytest.approx(4.9e-4)
    with pytest.raises(G.ProbeStop, match="differs from the parent's"):
        G.check_eval_step(3250, 3.2795 + 5.1e-4, evals, B, K)
    with pytest.raises(G.ProbeStop, match="no eval line"):
        G.check_eval_step(1625, 3.4, {}, B, K)


def test_the_environment_of_the_probe(tmp_path):
    base = dict(GNS_MODE="pilot", GNS_PARENT_RUN_ID="x", GNS_CKPT_DIR="/c", GNS_STEPS="3250",
                GNS_OUT=str(tmp_path / "o"), GNS_VAL_REPEAT="2", GNS_FP32="1")
    cfg = G.load_env(base)
    assert (cfg["mode"], cfg["steps"], cfg["val_repeat"], cfg["fp32"]) == ("pilot", [3250], 2, True)
    for change, message in ((dict(GNS_FP32=None), "requires GNS_VAL_REPEAT=2 and GNS_FP32=1"),
                            (dict(GNS_STEPS="407,813"), "one step"), (dict(GNS_X="1"), "unknown variables"),
                            (dict(GNS_MODE="run"), "for the pilot only"), (dict(GNS_STEPS="813,407"), "ascending"),
                            (dict(GNS_OUT=str(tmp_path)), "exists")):
        env = {k: v for k, v in dict(base, **change).items() if v is not None}
        with pytest.raises(SystemExit, match=message):
            G.load_env(env)
    run = G.load_env(dict(GNS_MODE="run", GNS_PARENT_RUN_ID="x", GNS_CKPT_DIR="/c", GNS_STEPS="407,813",
                          GNS_OUT=str(tmp_path / "o")))
    assert (run["val_repeat"], run["fp32"]) == (1, False)


def test_a_save_is_read_with_weights_only_and_checked(tmp_path):
    model = tiny_model()
    path = tmp_path / "step003250.pt"
    payload = dict(step=3250, model=model.state_dict(), optimizers=[{"state": {}, "param_groups": []}],
                   data_position=dict(shard=1, file="f", pos=3), config=dict(batch_tokens=B1, save_steps=[3250]),
                   batch_tokens=B1, train_steps=3250, code_sha256=G.CODE_SHA256["track3_sweep36_tuned.py"],
                   common_sha256=G.CODE_SHA256["track3_sweep_common.py"], torch="2.14.0", saved_at="t")
    torch.save(payload, path)
    sd = G.load_point(path, SL.sha256_file(path), 3250)
    assert set(sd) == set(model.state_dict())
    with pytest.raises(G.ProbeStop, match="SHA-256"):
        G.load_point(path, "0" * 64, 3250)
    with pytest.raises(G.ProbeStop, match="step"):
        G.load_point(path, SL.sha256_file(path), 1625)
    torch.save(dict(payload, code_sha256="x"), path)
    with pytest.raises(G.ProbeStop, match="code, common SHA-256"):
        G.load_point(path, SL.sha256_file(path), 3250)


# ----------------------------------------------------------------------------- 4. the analysis

def point(b, j, val_loss, s1, simple, K=None, jk=None, R=None, low=None, col=None, corr=None):
    K = K or HP.TABLE[b].dang_steps
    jk = jk if jk is not None else [(s1, simple)] * 16
    R = R or {256: (s1, simple), 512: (s1, simple), 1024: (s1, simple)}
    return dict(parent_run_id=f"p{b}", train_steps=K, j=j, step=HP.save_steps(K)[j - 1], val_loss=val_loss,
                main=dict(b_s1_tokens=s1, b_simple_tokens=simple, b_simple_corr_tokens=corr or simple * 1.1),
                jackknife=[dict(b_s1_tokens=a, b_simple_tokens=c) for a, c in jk],
                r_check=[dict(R=r, b_s1_tokens=a, b_simple_tokens=c) for r, (a, c) in R.items()],
                lower=dict(b_s1_low_tokens=low if low is not None else s1 * 1.5),
                opposite=dict(b_s1_col_tokens=col if col is not None else s1 * 0.9),
                denominator_undetermined=False, val_loss_check=dict(eval_step=False),
                min_eig_ratios=dict(main=1e-14), seconds=dict(main=300.0))


def curve(b, losses, s1=100_000.0, simple=50_000.0):
    return [point(b, j, L, s1 * j, simple * j) for j, L in enumerate(losses, 1)]


DOWN = [3.9, 3.6, 3.45, 3.37, 3.31, 3.285, 3.278, 3.27]  # reaches 3.28 at j = 7
HIGH = [3.9, 3.6, 3.45, 3.37, 3.33, 3.31, 3.30, 3.29]  # never


def test_a_jstar_and_the_parent():
    by = {B1: curve(B1, DOWN), B1 // 2: curve(B1 // 2, DOWN), B1 // 4: curve(B1 // 4, DOWN)}
    assert AN.main_parent(by)[:2] == (B1, 7)
    by[B1] = curve(B1, HIGH)
    assert AN.main_parent(by)[:2] == (B1 // 2, 7) and "1x never reaches" in AN.main_parent(by)[2]
    by[B1 // 2] = curve(B1 // 2, HIGH)
    by[B1 // 4] = curve(B1 // 4, HIGH)
    assert AN.main_parent(by)[:2] == (None, None)
    s = AN.analyse(by, border(), {}, HP.TABLE)
    assert s["estimates"]["b_s1"]["value"] is None and s["results"]["b_s1"]["c"] is None
    by = {B1: curve(B1, DOWN)}
    est = AN.averaged(AN.window(by[B1], 7), "b_s1")
    assert est["value"] == pytest.approx(100_000 * sum(range(1, 8)) / 7) and est["steps"] == HP.save_steps(3250)[:7]


def test_b_the_jackknife_standard_error():
    th = [1.0, 2.0, 4.0, 3.0] + [2.5] * 12
    m = sum(th) / 16
    assert AN.jackknife_se(th) == pytest.approx(math.sqrt(15 / 16 * sum((t - m) ** 2 for t in th)))
    pts = [point(B1, j, 3.5, 10.0, 5.0, jk=[(10.0 + k * j, 5.0) for k in range(16)]) for j in (1, 2)]
    e = AN.averaged(pts, "b_s1")
    thetas = [(10.0 + k + 10.0 + 2 * k) / 2 for k in range(16)]
    assert e["jackknife"] == thetas and e["se"] == pytest.approx(AN.jackknife_se(thetas))
    assert e["low"] == pytest.approx(10.0 - 1.96 * e["se"]) and e["high"] == pytest.approx(10.0 + 1.96 * e["se"])


@pytest.mark.parametrize("c, verdict, direction", [
    (0.25, "2倍以内", "below"), (0.2500001, "一致", None), (0.5, "一致", None),
    (0.5000001, "2倍以内", "above"), (1.0, "2倍以内", "above"), (1.0000001, "外れ", "above"),
    (0.125, "2倍以内", "below"), (0.1249999, "外れ", "below")])
def test_c_the_verdict_at_its_edges(c, verdict, direction):
    got = AN.judge(c, 0.25)
    assert got[:2] == (verdict, direction)
    if verdict == "外れ":
        assert got[2] == pytest.approx(c / 0.5 if direction == "above" else 0.25 / c)


def test_c_c_its_interval_and_the_one_sided_cases():
    kn = dict(case="determined", pair="r(1)", b_tokens=B1, reason=None)
    r = AN.compare("b_simple", dict(value=B1 / 0.4, low=B1 / 0.6, high=B1 / 0.2), kn)
    assert r["c"] == pytest.approx(0.4) and r["verdict"] == "一致"
    assert r["c_low"] == pytest.approx(0.2) and r["c_high"] == pytest.approx(0.6)
    assert r["interval_spans_edges"] == [pytest.approx(0.25), pytest.approx(0.5)]
    r = AN.compare("b_s1", dict(value=B1 / 5.0, low=B1 / 5.5, high=B1 / 4.5), kn)
    assert r["verdict"] == "一致" and r["interval_spans_edges"] == []
    first = dict(case="one_sided_first", pair="r(1/4)", b_tokens=131072, reason="x")
    r = AN.compare("b_simple", dict(value=131072 / 0.3, low=None, high=None), first)
    assert r["inequality"] == f"c > {AN.K_SIMPLE}" and r["consistent"] is True and r["c"] == pytest.approx(0.3)
    none = dict(case="one_sided_none", pair=None, b_tokens=2 * B1, reason="x")
    r = AN.compare("b_s1", dict(value=2 * B1 / 5.0, low=None, high=None), none)
    assert r["inequality"].startswith("c <= 4.026") and r["consistent"] is False


def test_d_the_s1_edge_is_solved_from_its_formula():
    assert AN.K_S1 == pytest.approx(4.026143, abs=1e-6)
    assert AN.r_spec(AN.K_S1, 1.0) == pytest.approx(0.6, abs=1e-12)
    assert AN.K_SIMPLE == pytest.approx(0.25, abs=1e-12)
    y = 1 / math.sqrt(AN.K_S1)
    assert (1 - y) ** 2 / (1 - y / math.sqrt(2)) ** 2 == pytest.approx(0.6, abs=1e-12)
    assert "4.026143" not in (REPO / "scripts" / "track3_gns_analysis.py").read_text().split('"""', 2)[2]


def test_e_the_predicted_ratios():
    assert AN.r_sgd(3.0, 2.0) == (2 * 3 + 2) / (2 * (3 + 2))
    assert AN.r_spec(2.0, 2.0) is None and AN.r_spec(1.0, 2.0) is None
    assert AN.r_spec(8.0, 2.0) == pytest.approx((1 - 0.5) ** 2 / (1 - math.sqrt(1 / 8)) ** 2)
    assert AN.r_sgd(1e12, 1.0) == pytest.approx(1.0) and AN.r_sgd(1e-12, 1.0) == pytest.approx(0.5)


def border(status="determined", first="r(1)", rs=(0.45, 0.55, 0.7, 0.8), ivs=None, bcrit=2e6):
    pairs = ["r(1/4)", "r(1/2)", "r(1)", "r(2)"]
    batches = [["1/4", "1/2"], ["1/2", "1"], ["1", "2"], ["2", "4"]]
    ivs = ivs or [(r - 0.02, r + 0.02) for r in rs]
    return dict(primary=dict(first_above_0_6=first, first_above_0_6_status=status,
                             expected_pairs=[dict(pair=p, batches=b) for p, b in zip(pairs, batches)],
                             r=[dict(pair=p, r=r, interval=list(iv)) for p, r, iv in zip(pairs, rs, ivs) if r]),
                recorded_only=dict(bcrit_tokens=bcrit))


def test_f_when_the_knee_is_determined():
    assert AN.knee(border()) == dict(case="determined", pair="r(1)", b_tokens=B1, reason=None)
    spans_before = [(0.43, 0.47), (0.55, 0.61), (0.68, 0.72), (0.78, 0.82)]
    kn = AN.knee(border(ivs=spans_before))
    assert kn["case"] == "undetermined" and "r(1/2)" in kn["reason"]
    spans_after = [(0.43, 0.47), (0.53, 0.57), (0.68, 0.72), (0.55, 0.9)]
    assert AN.knee(border(ivs=spans_after))["case"] == "determined"
    assert AN.knee(border(status="undetermined: missing pairs", first=None))["case"] == "undetermined"
    # none above 0.6, but an interval spans it: every one of the 4 pairs counts (todo7.md, 7)
    for i in range(4):
        rs = (0.45, 0.5, 0.55, 0.58)
        ivs = [(r - 0.01, r + 0.01) for r in rs]
        ivs[i] = (rs[i] - 0.01, 0.61)
        kn = AN.knee(border(status="none_above", first=None, rs=rs, ivs=ivs))
        assert kn["case"] == "undetermined" and kn["b_tokens"] is None
        pair = ["r(1/4)", "r(1/2)", "r(1)", "r(2)"][i]
        assert kn["reason"] == f"no pair is above 0.6, but the intervals of ['{pair}'] span 0.6"
    kn = AN.knee(border(status="none_above", first=None, rs=(0.45, 0.5, 0.55, 0.58),
                        ivs=[(0.44, 0.46), (0.49, 0.51), (0.54, 0.56), (0.57, 0.5999)]))
    assert kn["case"] == "one_sided_none" and kn["b_tokens"] == 2 * B1
    first = AN.knee(border(first="r(1/4)", rs=(0.7, 0.8, 0.85, 0.9)))
    assert first["case"] == "one_sided_first" and first["b_tokens"] == 131072
    # undetermined: the pairs whose measured interval holds the predicted r
    N = B1 / 0.4  # B_simple: r(B) = (2B + N) / (2(B + N))
    b = border(ivs=spans_before)
    want = [AN.r_sgd(B, N) for B in (131072, 262144, 524288, 1048576)]
    b["primary"]["r"] = [dict(x, interval=[w - 0.001, w + 0.001] if i % 2 == 0 else [0.0, 0.01])
                         for i, (x, w) in enumerate(zip(b["primary"]["r"], want))]
    m = AN.predicted_matches("b_simple", N, b)
    assert (m["n_inside"], m["n_pairs"]) == (2, 4) and [p["inside"] for p in m["pairs"]] == [True, False, True, False]
    m = AN.predicted_matches("b_s1", 4 * B1, b)  # B <= N everywhere: no prediction
    assert m["n_inside"] == 0 and all(p["predicted_r"] is None for p in m["pairs"])


def test_g_which_estimator_is_nearer():
    assert AN.nearer({"b_s1": dict(verdict="一致"), "b_simple": dict(verdict="外れ")}) == "b_s1"
    assert AN.nearer({"b_s1": dict(verdict="外れ"), "b_simple": dict(verdict="一致")}) == "b_simple"
    assert AN.nearer({"b_s1": dict(verdict="一致"), "b_simple": dict(verdict="一致")}) is None
    assert AN.nearer({"b_s1": dict(verdict="一致"), "b_simple": dict(verdict="2倍以内")}) is None


def test_h_zhangs_cumulative_definition():
    q = B1 // 4
    k = {q: 20000.0, 2 * q: 10000.0, B1: 6000.0, 2 * B1: 3500.0, 4 * B1: 2000.0}
    got = AN.cumulative_knee(k)
    # ratios: 1/2x 10000 / 10000 = 1.0, 1x 6000 / 5000 = 1.2 (not above), 2x 3500 / 2500 = 1.4
    assert got["b"] == "2" and got["ratios"] == {"1/2": 1.0, "1": pytest.approx(1.2), "2": pytest.approx(1.4)}
    assert AN.cumulative_knee({**k, B1: None})["b"] is None
    assert AN.cumulative_knee({q: None})["reason"] == "1/4x has no K*"
    assert AN.cumulative_knee({q: 20000.0, 2 * q: 10000.0})["reason"] == "no batch above 1.2"
    rec = AN.record_only(dict(b_s1=dict(value=100.0), b_simple=dict(value=50.0)), AN.knee(border()), border(), k)
    assert rec["cumulative_knee"]["r_quarter"] == 0.45 and "1/4x" in rec["cumulative_knee"]["note"]
    assert rec["b_cbs_kappa_0_9_tokens"] == pytest.approx(37970.0)
    assert rec["b_s1_over_theta_sq_tokens"] == pytest.approx(100 / 0.36)
    assert rec["bcrit_over_b_s1"] == pytest.approx(2e6 / 100)


def test_i_the_sensitivity():
    pts = curve(B1, DOWN)  # 1x, K = 3250, cooldown 0.7: steps <= 975 are before it (407, 813)
    by = {B1: pts, B1 // 2: curve(B1 // 2, HIGH), B1 // 4: curve(B1 // 4, DOWN)}
    s = AN.sensitivity(by, B1, 8, HP.TABLE)
    assert s["b_s1"]["before_cooldown"]["steps"] == [407, 813] and s["b_s1"]["before_cooldown"]["cooldown_frac"] == 0.7
    assert s["b_s1"]["before_cooldown"]["value"] == pytest.approx(150_000)
    assert s["b_s1"]["without_j8"] == pytest.approx(100_000 * 4)
    vals = [100_000.0 * j for j in range(1, 9)]
    w = [1 / (1 + v / B1) for v in vals]
    assert s["b_s1"]["weighted"] == pytest.approx(sum(a * v for a, v in zip(w, vals)) / sum(w))
    assert s["b_s1"]["parent_1/2x"] is None and s["b_s1"]["parent_1/4x"] == pytest.approx(400_000)
    assert s["b_simple"]["R"] == {R: pytest.approx(225_000) for R in (256, 512, 1024)}
    assert s["b_s1"]["lower_denominator"] == pytest.approx(1.5 * 450_000)
    assert s["b_s1"]["opposite"] == pytest.approx(0.9 * 450_000)
    assert s["b_simple"]["corrected"] == pytest.approx(1.1 * 225_000)
    # at 3.28: between j = 6 (3.285) and j = 7 (3.278), linear in the val loss
    assert s["1x_at_3.28"]["b_s1"] == pytest.approx(600_000 + (3.28 - 3.285) * 100_000 / (3.278 - 3.285))
    assert s["1/2x_at_3.28"]["b_s1"] is None
    assert len(s["b_simple"]["each_j"]) == 8 and s["b_simple"]["each_j"][0]["value"] == 50_000


def test_the_analysis_end_to_end(tmp_path):
    by = {b: curve(b, DOWN) for b in (B1 // 4, B1 // 2, B1, 2 * B1, 4 * B1)}
    s = AN.analyse(by, border(), {B1 // 4: 20000.0, B1 // 2: 10000.0}, HP.TABLE)
    assert (s["parent_batch_tokens"], s["jstar"]) == (B1, 7) and s["knee"]["case"] == "determined"
    for est in AN.ESTIMATORS:
        assert s["results"][est]["c"] == pytest.approx(B1 / s["estimates"][est]["value"])
    AN.plot(by, border(), s, tmp_path / "a.png", tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 1000 and (tmp_path / "b.png").stat().st_size > 1000
    rows = AN.point_rows(by)
    assert len(rows) == 40 and rows[0]["b_s1_se_tokens"] == 0.0 and rows[0]["eval_step"] is False


def drawn_figures(monkeypatch, by, s, tmp_path):
    """(gns figure, ratio figure) of AN.plot, kept open: plt.close is stood in for while it runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []
    monkeypatch.setattr(plt, "close", figs.append)
    AN.plot(by, border(), s, tmp_path / "a.png", tmp_path / "b.png")
    monkeypatch.undo()
    return figs


def test_r2_a_no_line_when_b_s1_predicts_no_ratio(tmp_path, monkeypatch):
    """Spec 10-6 revision 2: B_S1 above every batch of the grid gives no specSGD r(b); the legend says none and no line
    is drawn, while B_simple's line stays as it was."""
    by = {b: curve(b, DOWN) for b in (B1 // 4, B1 // 2, B1, 2 * B1, 4 * B1)}
    s = AN.analyse(by, border(), {B1 // 4: 20000.0, B1 // 2: 10000.0}, HP.TABLE)
    s["estimates"]["b_s1"]["value"] = 4_500_000.0
    s["estimates"]["b_simple"]["value"] = 200_000.0
    _, ratio = drawn_figures(monkeypatch, by, s, tmp_path)
    ax = ratio.axes[0]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    none = "Predicted from B_S1, specSGD form: none (B_S1 = 4.50M tokens > every batch)"
    assert none in legend and lines[none].get_linestyle() == "None" and len(lines[none].get_xdata()) == 0
    assert [k for k, ln in lines.items() if k.startswith("Predicted from B_S1") and len(ln.get_xdata())] == []
    assert len(lines["Predicted from B_simple, SGD form"].get_xdata()) == 61
    # a B_S1 below the grid's top: its line is drawn as before, with no "none" entry
    s["estimates"]["b_s1"]["value"] = 100_000.0
    _, ratio = drawn_figures(monkeypatch, by, s, tmp_path)
    lines = {ln.get_label(): ln for ln in ratio.axes[0].get_lines()}
    assert len(lines["Predicted from B_S1, specSGD form"].get_xdata()) == 61
    assert not any("none" in t.get_text() for t in ratio.axes[0].get_legend().get_texts())


def test_r2_b_the_target_line_is_in_the_gns_legend(tmp_path, monkeypatch):
    by = {b: curve(b, DOWN) for b in (B1 // 4, B1 // 2, B1, 2 * B1, 4 * B1)}
    s = AN.analyse(by, border(), {B1 // 4: 20000.0, B1 // 2: 10000.0}, HP.TABLE)
    gns, _ = drawn_figures(monkeypatch, by, s, tmp_path)
    assert "Val loss 3.28 (target)" in [t.get_text() for t in gns.axes[0].get_legend().get_texts()]


def test_r3_no_todo_on_the_figures(tmp_path, monkeypatch):
    """Spec 10-6 revision 3: no TODO in any text of the two figures (titles, axis labels, ticks, legends)."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    by = {b: curve(b, DOWN) for b in (B1 // 4, B1 // 2, B1, 2 * B1, 4 * B1)}
    s = AN.analyse(by, border(), {B1 // 4: 20000.0, B1 // 2: 10000.0}, HP.TABLE)
    figs = drawn_figures(monkeypatch, by, s, tmp_path)
    texts = []
    for fig in figs:
        fig.canvas.draw()  # the tick labels are made when drawn
        ax = fig.axes[0]
        texts.append([t.get_text() for t in fig.findobj(Text) if t.get_text()])
        assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel() and ax.get_legend().get_texts()
        assert any(t.get_text() for t in ax.get_yticklabels())
        plt.close(fig)
    gns, ratio = texts
    assert "Gradient noise scale of the Muon matrices along the per-batch tuned MuonW runs" in gns
    assert "Measured r(b) (per-batch tuned MuonW) and r(b) predicted from the gradient noise scale" in ratio
    assert [t for t in gns + ratio if "TODO" in t] == []


# ----------------------------------------------------------------------------- 5. the ledger, the scripts

def todo8_parents(led, root, change=None):
    """TODO8 first-run ledgers (complete, saves with files) for the 5 batches; change: {batch: fields}; returns
    {batch: ledger}."""
    change = change or {}
    out = {}
    for job, b in zip(("49883650", "49883651", "49883652", "49883653", "49883655"), sorted(HP.TABLE)):
        K = HP.TABLE[b].dang_steps
        path = T8.put_run8(led, root, b, K, job, HP.TABLE[b].dang_val_loss + 0.0001)
        rec = TL.read_ledger(path)
        save_dir = Path(rec["save_dir"])
        save_dir.mkdir(parents=True, exist_ok=True)
        saves = []
        for s in HP.save_steps(K):
            f = save_dir / f"step{s:06d}.pt"
            f.write_bytes(f"save {b} {s}".encode())
            saves.append(dict(step=s, path=str(f), bytes=f.stat().st_size, sha256=SL.sha256_file(f)))
        rec.update(saves=saves, **change.get(b, {}))
        TL.write_ledger(path, rec)
        out[b] = rec
    return out


def manifest_of(root):
    return root / "manifest_103.json"  # T3.ledger_inputs writes it with "{}\n"


def start7(led, root, mode, parent_job, job, **kw):
    pip = root / "pip_freeze.txt"
    return GL.start_record7(led, mode, parent_job, job, T3.COMMIT, "NVIDIA H100 80GB HBM3",
                            1 if mode == "pilot" else 2, manifest_of(root), {"torch": "2.14.0"}, pip,
                            root / "runs" / f"exp03-todo7-B{B1}_j{job}", "host", **kw)


def test_ledger_todo7_names_fields_and_checks(tmp_path):
    led = tmp_path / "ledger"
    parents = todo8_parents(led, tmp_path)
    rec = start7(led, tmp_path, "pilot", "49883652", "99999999")
    assert rec["run_id"] == "exp03-step4-todo7_gns_muonw_B524288_K3250_j99999999_pilot" and len(rec["run_id"]) <= 64
    assert len(GL.run_id7(2097152, 99999, "99999999", "pilot")) <= 64 and GL.RUN_ID7.match(rec["run_id"])
    assert all(rec[k] not in (None, "") for k in TL.REQUIRED_AT_START)
    assert (rec["role"], rec["method"], rec["wandb_group"], rec["todo"], rec["seed_role"], rec["global_sequences"],
            rec["tokens_per_update"]) == ("step4_gns", "muonw_dang_tuned", "exp03-step4-todo7", "todo7", "probe",
                                          65536, 67108864)
    assert rec["data_manifest_hash"] == parents[B1]["data_manifest_hash"] and rec["steps"] == [3250]
    assert rec["parent_checkpoint"] == [str(Path(parents[B1]["save_dir"]) / "step003250.pt")]
    assert rec["ckpt_sha256"] == {"3250": parents[B1]["saves"][-1]["sha256"]}
    assert set(rec["code_sha256"]) == {GL.PROBE, GL.LEDGER, GL.ANALYSIS, *SHA}
    run = start7(led, tmp_path, "run", "49883653", "5")
    assert run["run_id"] == "exp03-step4-todo7_gns_muonw_B1048576_K1625_j5" and run["steps"] == SAVES2
    with pytest.raises(SL.LedgerError, match="the pilot's parent is job 49883652"):
        start7(led, tmp_path, "pilot", "49883653", "6")


SAVES2 = [204, 407, 610, 813, 1016, 1219, 1422, 1625]


@pytest.mark.parametrize("change, message", [
    (dict(status="failed"), "status 'failed', not complete"), (dict(is_round1=False), "is_round1"),
    (dict(hparams_match=False), "hparams_match False"), (dict(invalid=True), "marked invalid"),
    (dict(manifest_sha256="0" * 64), "manifest")])
def test_precheck_refuses_a_parent_that_is_not_ready(tmp_path, change, message):
    led = tmp_path / "ledger"
    todo8_parents(led, tmp_path, {B1: change})
    with pytest.raises(SL.LedgerError, match=message):
        GL.precheck7(led, "pilot", "49883652", manifest_of(tmp_path))


def test_precheck_checks_the_saves_and_the_same_parent(tmp_path):
    led = tmp_path / "ledger"
    parents = todo8_parents(led, tmp_path)
    f = Path(parents[B1]["save_dir"]) / "step001625.pt"
    f.write_bytes(b"changed")
    with pytest.raises(SL.LedgerError, match="step001625.pt: its SHA-256 differs"):
        GL.precheck7(led, "pilot", "49883652", manifest_of(tmp_path))
    f.unlink()
    with pytest.raises(SL.LedgerError, match="step001625.pt is missing"):
        GL.precheck7(led, "pilot", "49883652", manifest_of(tmp_path))
    with pytest.raises(SL.LedgerError, match="0 TODO8 ledgers of job 1"):
        GL.precheck7(led, "pilot", "1", manifest_of(tmp_path))
    rec = start7(led, tmp_path, "run", "49883653", "70")
    SL.start(led, rec)
    with pytest.raises(SL.LedgerError, match="valid TODO7 ledgers of parent job 49883653, mode run exist"):
        GL.precheck7(led, "run", "49883653", manifest_of(tmp_path))
    assert GL.precheck7(led, "pilot", "49883653", manifest_of(tmp_path)) is not None  # another mode
    _, lines = GL.precheck7(led, "run", "49883653", manifest_of(tmp_path), retry_of_job="70")
    assert lines[-1].startswith("retry of exp03-step4-todo7_gns_muonw_B1048576_K1625_j70")
    with pytest.raises(SL.LedgerError, match="not the latest valid"):
        GL.precheck7(led, "run", "49883653", manifest_of(tmp_path), retry_of_job="69")


def finished7(led, root, mode, parent_job, job, points, stopped=None, exit_code=0, stopped_cap=False, fp32=None):
    rec = start7(led, root, mode, parent_job, job)
    path = SL.start(led, rec)
    res = Path(rec["results_dir"])
    res.mkdir(parents=True)
    for p in points:
        (res / f"point_step{p['step']:06d}.json").write_text(json.dumps(p))
    for r in fp32 or []:
        (res / f"fp32_step{r['step']:06d}.json").write_text(json.dumps(r))
    if stopped:
        (res / "stopped.json").write_text(json.dumps(dict(reason=stopped)))
    GL.finish7(path, exit_code, stopped_cap)
    return path


def pilot_point(val_loss, seconds=600.0):
    p = point(B1, 8, val_loss, 2e6, 1e6)
    p["seconds"] = dict(main=seconds)
    return p


def test_finish_and_the_pilot_gate(tmp_path):
    led = tmp_path / "ledger"
    parents = todo8_parents(led, tmp_path)
    full = parents[B1]["final_val_loss_full"]
    assert GL.pilot_gate(led)[0] is False
    path = finished7(led, tmp_path, "pilot", "49883652", "11", [pilot_point(full + 4e-4, 600.0)])
    rec = TL.read_ledger(path)
    assert rec["status"] == "complete" and rec["points"][0]["b_s1_tokens"] == 2e6 and rec["main_seconds_max"] == 600
    ok, lines, t, cap = GL.pilot_gate(led)
    assert ok and t == 600.0 and cap == math.ceil((8 * 1.3 * 600 + 900) / 3600) == 2
    assert GL.run_cap_hours(900) == 3 and GL.run_cap_hours(Fraction(2700, 13)) == 1  # 8 x 1.3 x T + 900 = 3,060
    # each failing pilot is the latest valid one in turn (the one before is marked invalid)
    for job, pt, kw, why in (("12", pilot_point(full + 6e-4), {}, "|diff| > 0.0005"),
                             ("13", pilot_point(full, 901.0), dict(exit_code=3), "main time 901.0 s > 900 s"),
                             ("14", None, dict(stopped="NaN at step 3250"), "the pilot is not complete")):
        for r in GL.valid7(led):
            if r["mode"] == "pilot":
                GL.invalidate7(led, r["job_id"], "the next case")
        finished7(led, tmp_path, "pilot", "49883652", job, [pt] if pt else [], **kw)
        ok, lines, _, cap = GL.pilot_gate(led)
        assert not ok and cap is None and any(why in x for x in lines), lines
    rec = TL.read_ledger(led / "exp03-step4-todo7_gns_muonw_B524288_K3250_j14_pilot.json")
    assert rec["status"] == "failed" and "stop condition: NaN" in rec["status_note"]
    path = finished7(led, tmp_path, "run", "49883653", "20", [point(2 * B1, 1, 3.9, 1.0, 1.0)], stopped_cap=True)
    assert TL.read_ledger(path)["status"] == "timeout"


@pytest.mark.parametrize("fp32, status, note", [
    ([dict(step=3250, status="failed", error_type="OutOfMemoryError", error="CUDA out of memory")], "failed",
     "step 3250: failed: OutOfMemoryError: CUDA out of memory"),
    ([dict(step=3250, status="ok", b_s1_tokens=5e6, b_simple_tokens=1e6, bf16_b_s1_tokens=4e6,
           bf16_b_simple_tokens=2e6)], "ok", "step 3250: fp32 R=256 B_S1 5000000.0 tokens (bf16 4000000.0)"),
    (None, "none", None)])
def test_r1_d_the_fp32_record_is_not_a_point(tmp_path, fp32, status, note):
    led = tmp_path / "ledger"
    parents = todo8_parents(led, tmp_path)
    path = finished7(led, tmp_path, "pilot", "49883652", "11",
                     [pilot_point(parents[B1]["final_val_loss_full"], 600.0)], fp32=fp32)
    rec = TL.read_ledger(path)
    assert rec["status"] == "complete" and rec["status_note"] is None and [p["step"] for p in rec["points"]] == [3250]
    assert rec["fp32_status"] == status and (rec["fp32_note"] == note or note in rec["fp32_note"])
    assert [Path(p).name for p in rec["artifact_paths"]] == ["point_step003250.json"] + (
        ["fp32_step003250.json"] if fp32 else [])
    ok, lines, t, cap = GL.pilot_gate(led)  # judged by the point alone
    assert ok and t == 600.0 and cap == 2
    assert any(x.startswith(f"fp32 record (not judged): {status}") for x in lines), lines
    assert [p["step"] for p in UW.points_of(rec)] == [3250]


@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    """invalidate tags the W&B runs; no network in the tests."""
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, tag="invalid": [])


def test_invalidate7(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    todo8_parents(led, tmp_path)
    SL.start(led, start7(led, tmp_path, "pilot", "49883652", "31"))
    calls = []
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, tag="invalid": calls.append((ids, tag)) or [])
    paths, _ = GL.invalidate7(led, "31", "a test")
    rec = TL.read_ledger(paths[0])
    assert rec["invalid"] is True and rec["invalid_reason"] == "a test" and rec["status"] == "running"
    assert calls == [([rec["run_id"]], "invalid")] and GL.valid7(led) == []
    with pytest.raises(SL.LedgerError, match="already marked"):
        GL.invalidate7(led, "31", "again")
    assert TL.read_ledger(led / f"{SL.run_id8(B1, 3250, '49883652')}.json").get("invalid") is None


# --- the job and submit scripts (DRY_RUN)

SCRIPTS = ["todo7_probe.sbatch", "todo7_submit.sh"]
COPIED = ["track3_gns_probe.py", "track3_gns_ledger.py", "track3_gns_analysis.py", "upload_track3_gns_wandb.py",
          "track3_sweep_ledger.py", "track3_ledger.py", "track3_log.py", "track3_tuned_hparams.py",
          "track3_sweep36_tuned.py", "track3_sweep_common.py", "track3_sweep_check.py"]


class Tree:
    """$HOME/soap-cbs-probe as a git repository with the TODO7 files, a $PROJECT with TODO8 parents and stand-ins."""

    def __init__(self, tmp):
        self.tmp, self.home = tmp, tmp / "home"
        self.repo, self.bin, self.project = self.home / "soap-cbs-probe", tmp / "bin", tmp / "project"
        for rel in [f"scripts/{n}" for n in COPIED] + [f"experiments/exp03_track3_baseline/{n}" for n in SCRIPTS]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        (self.project / "data" / "track3").mkdir(parents=True)
        (self.project / "data" / "track3" / "manifest_103.json").write_text("{}\n")  # as T3.ledger_inputs
        self.bin.mkdir()
        for path, body in ((envbin / "python", T3.FAKE_PYTHON), (envbin / "torchrun", "#!/bin/sh\nexit 0\n"),
                           (self.bin / "nvidia-smi", T3.FAKE_NVIDIA_SMI), (self.bin / "squeue", T3.FAKE_SQUEUE),
                           (self.bin / "sbatch", T3.FAKE_SBATCH), (self.bin / "sacct", T3.FAKE_SACCT)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"
        self.parents = todo8_parents(self.ledger, self.project / "inputs")
        shutil.copy(self.project / "data" / "track3" / "manifest_103.json", self.project / "inputs")

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "FAKE_", "GNS_", "TODO7_", "CUBLAS_"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID="4321", PROJECT=str(self.project), USER="u",
                   HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}",
                   CALLS=str(self.tmp / "sbatch_calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=300)

    def pilot(self, val_diff=1e-4, seconds=600.0, job="11"):
        full = self.parents[B1]["final_val_loss_full"]
        root = self.project / "inputs"
        return finished7(self.ledger, root, "pilot", "49883652", job, [pilot_point(full + val_diff, seconds)])


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_header():
    text = (EXP / "todo7_probe.sbatch").read_text().splitlines()
    for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                 "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
        assert line in text, line
    assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in text)


def test_submit_pilot_dry_run(tree):
    sacct = "100|exp03-todo7-B524288|00:30:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1"
    res = tree.run("todo7_submit.sh", "pilot", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN pilot display of the report (pytest -s)
    want = ("DRY_RUN: sbatch --job-name=exp03-todo7-B524288 --time=01:00:00 --export=ALL,TODO7_MODE=pilot,"
            "TODO7_PARENT_JOB=49883652,CAP_H=1,RETRY_OF= experiments/exp03_track3_baseline/todo7_probe.sbatch")
    assert want in res.stdout.splitlines()
    assert "cost: spent 1.00 SU (sacct, JobName exp03-todo7-*) + queued caps 0.00 SU + this job 2 SU = 3.00 SU" \
        in res.stdout
    assert "8 saves in" in res.stdout and "no valid TODO7 ledger of parent job 49883652, mode pilot" in res.stdout
    assert not (tree.tmp / "sbatch_calls.txt").exists()


def test_sbatch_pilot_dry_run(tree):
    res = tree.run("todo7_probe.sbatch", TODO7_MODE="pilot", TODO7_PARENT_JOB="49883652", CAP_H="1",
                   FAKE_LIMIT="1:00:00", GNS_STEPS="1", SWEEP_RECORD="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    (line,) = T3.dry_lines(res.stdout, "DRY_RUN: run probe:")
    head, cmd = line.split(" && env ", 1)
    words = shlex.split(cmd)
    env = dict(w.split("=", 1) for w in words if "=" in w and not w.startswith("--"))
    work = tree.project / "runs" / "exp03" / "exp03-todo7-B524288_j4321"
    parent = tree.parents[B1]
    assert head == f"DRY_RUN: run probe: cd {work}"
    assert env == dict(GNS_MODE="pilot", GNS_PARENT_RUN_ID=parent["run_id"], GNS_CKPT_DIR=parent["save_dir"],
                       GNS_STEPS="3250", GNS_OUT=f"{work}/gns", TORCHINDUCTOR_CACHE_DIR=f"{work}/inductor_cache",
                       TRITON_CACHE_DIR=f"{work}/triton_cache", GNS_VAL_REPEAT="2", GNS_FP32="1")
    assert words[-1] == f"{tree.repo}/scripts/track3_gns_probe.py"
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout and not work.exists()
    (ledger,) = T3.dry_lines(res.stdout, "DRY_RUN: ledger:")
    lw = shlex.split(ledger.split(":", 1)[1])
    assert lw[lw.index("--mode") + 1] == "pilot" and lw[lw.index("--cap-h") + 1] == "1"
    for kw, err in ((dict(CAP_H="2"), "the rule gives 1"), (dict(TODO7_PARENT_JOB="49883653"), "the pilot's parent"),
                    (dict(TODO7_MODE="x"), "pilot or run"), (dict(FAKE_LIMIT="2:00:00"), "time limit is '2:00:00'")):
        args = dict(TODO7_MODE="pilot", TODO7_PARENT_JOB="49883652", CAP_H="1", FAKE_LIMIT="1:00:00")
        args.update(kw)
        r = tree.run("todo7_probe.sbatch", **args)
        assert r.returncode == 1 and err in r.stderr, (kw, r.stderr)


def test_submit_run_waits_for_a_pilot_that_passed(tree):
    res = tree.run("todo7_submit.sh", "run", "49883653")
    assert res.returncode == 1 and "the pilot does not allow a run" in res.stderr and "no valid pilot" in res.stdout
    tree.pilot(val_diff=6e-4)
    res = tree.run("todo7_submit.sh", "run", "49883653")
    assert res.returncode == 1 and "|diff| > 0.0005" in res.stdout
    GL.invalidate7(tree.ledger, "11", "a test")
    tree.pilot(val_diff=1e-4, seconds=1000.0, job="12")
    res = tree.run("todo7_submit.sh", "run", "49883653")
    assert res.returncode == 1 and "main time 1000.0 s > 900 s" in res.stdout
    GL.invalidate7(tree.ledger, "12", "a test")
    tree.pilot(val_diff=-2e-4, seconds=700.0, job="13")
    res = tree.run("todo7_submit.sh", "run", "49883653")
    assert res.returncode == 0, res.stderr
    h = math.ceil((8 * 1.3 * 700 + 900) / 3600)
    assert h == 3 and (f"DRY_RUN: sbatch --job-name=exp03-todo7-B1048576 --time=03:00:00 --export=ALL,TODO7_MODE=run,"
                       f"TODO7_PARENT_JOB=49883653,CAP_H=3,RETRY_OF= experiments/exp03_track3_baseline/"
                       f"todo7_probe.sbatch") in res.stdout.splitlines()
    res = tree.run("todo7_probe.sbatch", TODO7_MODE="run", TODO7_PARENT_JOB="49883653", CAP_H="3",
                   FAKE_LIMIT="3:00:00")
    assert res.returncode == 0, res.stderr
    (line,) = T3.dry_lines(res.stdout, "DRY_RUN: run probe:")
    words = shlex.split(line.split(" && env ", 1)[1])  # bash's printf %q writes the commas as \,
    assert "GNS_STEPS=204,407,610,813,1016,1219,1422,1625" in words and not any("GNS_FP32" in w for w in words)


def test_submit_refuses_outside_the_probe_tree_and_above_20_su(tree):
    other = tree.home / "elsewhere"
    res = tree.run("todo7_submit.sh", "pilot", HOME=str(other))
    assert res.returncode == 1 and "not $HOME/soap-cbs-probe" in res.stderr
    sacct = "\n".join(f"{i}|exp03-todo7-B524288|03:00:00|gres/gpu:h100-80=1" for i in range(3))  # 18 SU
    res = tree.run("todo7_submit.sh", "pilot", FAKE_SACCT=sacct)
    assert res.returncode == 0 and "= 20.00 SU (limit 20)" in res.stdout  # at the limit: allowed
    one_more = sacct + "\n9|exp03-todo7-B1048576|00:01:00|gres/gpu:h100-80=1"
    res = tree.run("todo7_submit.sh", "pilot", FAKE_SACCT=one_more)
    assert res.returncode == 1 and "20.03 SU is above the TODO7 limit of 20 SU" in res.stderr  # + 1 min
    res = tree.run("todo7_submit.sh", "pilot", FAKE_SACCT="1|exp03-todo7-B524288|02:00:00|gres/gpu:h100-80=1",
                   FAKE_QUEUE="9 exp03-todo7-B1048576 PENDING 0:00 3:00:00")
    assert res.returncode == 0 and "spent 4.00 SU" in res.stdout and "queued caps 6.00 SU + this job 2 SU = 12.00" \
        in res.stdout
    res = tree.run("todo7_submit.sh", "pilot", FAKE_QUEUE="9 exp03-todo7-B524288 PENDING 0:00 1:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    for args in (("run",), ("run", "x"), ("retry",), ("x",), ()):
        res = tree.run("todo7_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args


def test_submit_retry(tree):
    root = tree.project / "inputs"
    finished7(tree.ledger, root, "pilot", "49883652", "40", [], stopped_cap=True)
    res = tree.run("todo7_submit.sh", "retry", "40")
    assert res.returncode == 0, res.stderr
    assert ("DRY_RUN: sbatch --job-name=exp03-todo7-B524288 --time=01:00:00 --export=ALL,TODO7_MODE=pilot,"
            "TODO7_PARENT_JOB=49883652,CAP_H=1,RETRY_OF=40 experiments/exp03_track3_baseline/todo7_probe.sbatch") \
        in res.stdout.splitlines()
    assert "never because of its values" in res.stdout
    res = tree.run("todo7_submit.sh", "retry", "41")
    assert res.returncode == 1 and "0 TODO7 ledgers of job 41" in res.stderr


# ----------------------------------------------------------------------------- W&B

class FakeRun(T3.FakeRun):
    def log(self, data, step=None):  # wandb's step is optional
        self.logged.append((step, data))


class FakeWandb(T3.FakeWandb):
    class Table:
        def __init__(self, columns, data):
            self.columns, self.data = columns, data

    def init(self, **kw):
        self.calls.append(kw)
        self.run = FakeRun()
        return self.run


def test_wandb_upload_of_a_todo7_job(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    parents = todo8_parents(led, tmp_path)
    path = finished7(led, tmp_path, "pilot", "49883652", "7", [pilot_point(parents[B1]["final_val_loss_full"])])
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert UW.upload(path) == 0
    kw = fake.calls[0]
    rid = "exp03-step4-todo7_gns_muonw_B524288_K3250_j7_pilot"
    assert (kw["id"], kw["name"], kw["group"], kw["job_type"]) == (rid, rid, "exp03-step4-todo7", "step4_gns")
    assert fake.run.summary["step3250/b_s1_tokens"] == 2e6 and fake.run.summary["status"] == "complete"
    (step, logged), = fake.run.logged
    assert logged["points"].data[0][0] == 3250 and TL.read_ledger(path)["wandb_status"] == "ok"
    assert UW.upload(path) == 2
