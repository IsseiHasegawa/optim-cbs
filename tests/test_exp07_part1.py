"""exp07 part 1 (the request of 2026-12-22, sec. 3.5): train_exp07.py, the training core taken from #37
(third_party/modded_nanogpt/track3_37_muonh.py). CPU only, no GPU, no network, compile off.

The numbered tests are the request's 1 to 16; the others check that the parts of #37 the table of sec. 3.2 does not
name are kept, and run the paths a pilot reaches (val, timing, data exhausted, an exception, the command line).
Tolerances are the request's and are not loosened here.

Part 2a (the part 2 request, sec. 2.3) adds the tests of its fixes 1 and 2 (the init on the CPU copied into the training
model, and the ends), which are the tests 1 and 2 of that request's sec. 5, and marks the tests that train with
SLOW: EXP07_QUICK=1 skips them. Part 2b changes the tests whose mechanism it changed: the run keys (val_every is gone,
the val, EWA and stop keys are new; RUN_KEYS_2B gives the part 1 tests' values), the val (8 classes, at step 0 and
the last step with val_grid "ends"), the timing record's ewa_s, and every data folder has a val file.
"""
import ast
import hashlib
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import textwrap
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
TRAIN = EXP / "train_exp07.py"
SRC37 = REPO / "third_party" / "modded_nanogpt" / "track3_37_muonh.py"
SHA37 = "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403"
CPU = torch.device("cpu")
# part 2a: a test that trains (or otherwise takes more than a few seconds) is skipped when EXP07_QUICK=1
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load():
    # an explicit path and a name used nowhere else in the repo, so no other copy can be imported in its place
    spec = importlib.util.spec_from_file_location("exp07_part1_train_exp07", TRAIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load()
SHAPES = [(384, 384), (1536, 384), (384, 1536), (32, 16), (16, 32), (7, 5), (64, 64)]


def f64(s):
    """The draft's f = phi^5 with the code's coefficients, phi(s) = a s + b s^3 + c s^5, in float64."""
    a, b, c = M.NS5_COEFFS
    for _ in range(M.NS5_STEPS):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


def randn(shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def measured(label, value):
    print(f"MEASURED {label}: {value}")


# ----------------------------------------------------------------------------- the code kept from #37

def test_37_is_unchanged_and_named_in_the_docstring():
    assert hashlib.sha256(SRC37.read_bytes()).hexdigest() == SHA37
    doc = M.__doc__
    assert "third_party/modded_nanogpt/track3_37_muonh.py" in doc and SHA37 in doc
    for k in range(1, 23):
        assert f"\n {k:2d}. " in doc or f"\n  {k}. " in doc, k


def _lines37(first, last):
    return "\n".join(SRC37.read_text().split("\n")[first - 1:last])


def test_the_parts_the_table_does_not_name_are_37s_text():
    src = TRAIN.read_text()
    # the model (sec. 3.4): Rotary, attention scale 0.12, ReLU^2, the logit soft cap, reduction="sum", bf16 embedding
    assert _lines37(62, 164).startswith("########################################\n#             Architecture")
    assert _lines37(62, 164) in src
    # the init lines (11) and the Hyperball step (7)
    assert _lines37(289, 314).startswith("    # initialize model parameters") and _lines37(289, 314) in src
    assert _lines37(197, 201) in src and _lines37(204, 204) in src and _lines37(206, 206) in src
    # the norms of 4 and 7: #37's four .norm() calls, and the decided replacement of each (2026-12-22)
    for line37, ours in [
            (177, "    X = X / (_fro_norm_f32(X, dim=(-2, -1), keepdim=True) + 1e-7)"),
            (202, "    p_norm = _fro_norm_f32(param)\n"),
            (203, "    u_norm = _fro_norm_f32(update)\n"),
            (205, "    new_norm = torch.clamp(_fro_norm_f32(new_param), min=eps)\n")]:
        assert ".norm(" in _lines37(line37, line37) and ours in src, line37
    calls = {n.func.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not calls & {"norm", "vector_norm", "matrix_norm"}  # no other norm left in the code
    # muon_update's formula lines (6)
    assert _lines37(191, 192) in src and _lines37(194, 195) in src
    # _load_data_shard (12): the header checks and the read; only pin_memory differs
    assert _lines37(34, 39) in src and _lines37(41, 44) in src
    # the param groups (sec. 3.4) and the val (19)
    assert "    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=" in src
    assert "                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=" in src
    assert "MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=" in src
    assert _lines37(327, 328) in src
    # the val (19, replaced by part 2b): #37's clock line around it is kept, one level deeper
    assert _lines37(373, 373) == "            training_time += time_since_last_val"
    assert "\n                training_time += time_since_last_val\n" in src
    # #37's decay is gone (8): no cooldown in any function
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node is not tree.body[0].value:
            assert "cooldown" not in node.value


def test_fro_norm_f32_against_float64():
    """The decision of 2026-12-22: the one norm function of 4 and 7 is within 1e-6 (relative) of float64's
    torch.linalg.norm; float32's .norm() on the same matrices is measured for the record only."""
    worst = 0.0
    for shape, seed in [((1536, 384), 40), ((384, 384), 41)]:
        x = randn(shape, seed)
        assert x.dtype == torch.float32
        ref = torch.linalg.norm(x.double()).item()
        ours = M._fro_norm_f32(x)
        assert ours.dtype == torch.float32 and ours.shape == ()
        keep = M._fro_norm_f32(x, dim=(-2, -1), keepdim=True)
        assert keep.shape == (1, 1) and torch.equal(keep.reshape(()), ours)
        rel = abs(ours.item() / ref - 1)
        rel_norm = abs(x.norm().item() / ref - 1)
        measured(f"norm {shape} relative diff from float64 linalg.norm", f"_fro_norm_f32 {rel:.3e}, "
                 f"float32 .norm() {rel_norm:.3e} (not judged)")
        worst = max(worst, rel)
    assert worst <= 1e-6


def test_no_bfloat16_in_ns5_polar_momentum_and_hyperball():
    for fn in (M.zeropower_via_newtonschulz5, M.polar_via_svd, M.muon_update, M.scale_invariant_update_):
        body = "\n".join(line.split("#")[0] for line in inspect.getsource(fn).splitlines())  # code, not comments
        assert "bfloat16" not in body and "half" not in body, fn.__name__


class DtypeLog(torch.overrides.TorchFunctionMode):
    """Every dtype of a tensor going into or out of a torch function inside the mode, also by the function's name."""

    def __init__(self):
        super().__init__()
        self.dtypes = set()
        self.by_func = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        todo = [args, kwargs or {}, out]
        here = self.by_func.setdefault(getattr(func, "__name__", repr(func)), set())
        while todo:
            x = todo.pop()
            if isinstance(x, torch.Tensor):
                self.dtypes.add(x.dtype)
                here.add(x.dtype)
            elif isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, dict):
                todo.extend(x.values())
        return out


@pytest.mark.parametrize("polar", ["ns5", "svd"])
def test_the_matrix_step_computes_in_float32_only(polar):
    """Failure 5 of the request: no bf16 (and on CUDA no TF32, test 14) in NS5, the SVD and the Hyperball norms.
    todo1.md revision 4 (part 6): line 1's SVD runs in float64 inside polar_via_svd (its input made float64, U V^T made
    float32 again); every other function of the step stays float32."""
    grad, mom, W = randn((96, 64), 1), randn((96, 64), 2), randn((96, 64), 3)
    with DtypeLog() as log:
        upd = M.muon_update(grad, mom, mu=0.95, polar=polar)
        M.scale_invariant_update_(W, upd, 0.018)
    if polar == "ns5":
        assert log.dtypes == {torch.float32}, log.dtypes
    else:
        assert log.dtypes == {torch.float32, torch.float64}, log.dtypes
        assert {f for f, d in log.by_func.items() if torch.float64 in d} == {"double", "linalg_svd", "matmul", "float"}
        assert log.by_func["linalg_svd"] == log.by_func["matmul"] == {torch.float64}
        assert log.by_func["double"] == log.by_func["float"] == {torch.float32, torch.float64}
    assert upd.dtype == W.dtype == torch.float32


# ----------------------------------------------------------------------------- 1-4: NS5 and the polar factor

def _ns5_case(shape, seed=0):
    C = randn(shape, seed)
    out = M.zeropower_via_newtonschulz5(C)
    Cd = C.double()
    U, S, Vh = torch.linalg.svd(Cd, full_matrices=False)
    s = S / (Cd.norm() + 1e-7)  # the code's normalisation ||C||_F + 1e-7
    return C, out, U, s, Vh


@pytest.mark.parametrize("shape", SHAPES)
def test_01_ns5_singular_values_are_f_of_the_normalised_ones(shape):
    C, out, U, s, Vh = _ns5_case(shape)
    assert out.dtype == torch.float32 and out.shape == C.shape
    got = torch.linalg.svdvals(out.double()).sort(descending=True).values
    want = f64(s).sort(descending=True).values
    diff = (got - want).abs().max().item()
    measured(f"test 1 NS5 singular values max |diff| {shape}", f"{diff:.3e}")
    assert diff <= 1e-5


@pytest.mark.parametrize("shape", SHAPES)
def test_02_ns5_matrix_is_U_f_V(shape):
    C, out, U, s, Vh = _ns5_case(shape)
    want = U @ torch.diag(f64(s)) @ Vh
    rel = ((out.double() - want).norm() / want.norm()).item()
    measured(f"test 2 NS5 matrix relative Frobenius diff {shape}", f"{rel:.3e}")
    assert rel <= 1e-4


def test_03_f_range_on_001_1():
    s = np.linspace(0.01, 1.0, 200_000)
    y = f64(s)
    measured("test 3 f min, max on [0.01, 1]", f"{y.min():.7f}, {y.max():.7f}")
    assert abs(y.min() - 0.68183) <= 1e-5 and abs(y.max() - 1.13436) <= 1e-5
    assert M.NS5_COEFFS == (3.4445, -4.7750, 2.0315) and M.NS5_STEPS == 5


@pytest.mark.parametrize("shape", SHAPES)
def test_04_polar_is_U_Vt(shape):
    C = randn(shape, 0)
    P = M.polar_via_svd(C)
    assert P.dtype == torch.float32 and P.shape == C.shape
    r = min(shape)
    sv = torch.linalg.svdvals(P.double())
    U, S, Vh = torch.linalg.svd(C.double(), full_matrices=False)
    P64 = U @ Vh
    dev = (sv - 1).abs().max().item()
    rel = ((P.double() - P64).norm() / P64.norm()).item()
    fro = abs(P.double().norm().item() ** 2 / r - 1)
    measured(f"test 4 polar {shape}", f"max |sv - 1| {dev:.3e}, rel diff {rel:.3e}, |fro^2 / r - 1| {fro:.3e}")
    assert dev <= 1e-5 and rel <= 1e-5 and fro <= 1e-5
    # muon_update's svd path returns it times sqrt(max(1, m / n)) (#37's line 194)
    g, m = C.clone(), torch.zeros_like(C)
    assert torch.equal(M.muon_update(g, m, mu=0.0, polar="svd"), P * max(1, shape[0] / shape[1]) ** 0.5)


# ----------------------------------------------------------------------------- 5-6: momentum and Hyperball

def _rel(x, y):
    return ((x.double() - y.double()).norm() / y.double().norm()).item()


def test_05_momentum_is_the_drafts_filter():
    beta, K = 0.95, 6
    G = [randn((64, 48), 10 + k) for k in range(K)]
    mom = torch.zeros(64, 48)
    worst_c = worst_m = 0.0
    for k in range(1, K + 1):
        grad = G[k - 1].clone()
        M.muon_update(grad, mom, mu=beta, polar="ns5")
        # eq. (7): C_K = sum_{j=0}^{K-1} w_j G_{K-j}, w_0 = 1 - beta^2, w_j = (1 - beta) beta^(j+1)
        wC = [1 - beta ** 2] + [(1 - beta) * beta ** (j + 1) for j in range(1, k)]
        refC = sum(w * G[k - 1 - j].double() for j, w in enumerate(wC))
        refM = (1 - beta) * sum(beta ** (k - j) * G[j - 1].double() for j in range(1, k + 1))
        worst_c, worst_m = max(worst_c, _rel(grad, refC)), max(worst_m, _rel(mom, refM))
    measured("test 5 momentum max relative diff C_K, M_K (K = 1..6)", f"{worst_c:.3e}, {worst_m:.3e}")
    assert worst_c <= 1e-6 and worst_m <= 1e-6
    # beta = 0: C_t and M_t are the gradient, bit for bit
    mom = torch.zeros(64, 48)
    for k in range(K):
        grad = G[k].clone()
        M.muon_update(grad, mom, mu=0.0, polar="ns5")
        assert torch.equal(grad, G[k]) and torch.equal(mom, G[k])


def _hyperball64(W, U, lr, eps=1e-10):
    """#37's lines 202-206 in float64."""
    W, U = W.double(), U.double()
    p_norm, u_norm = W.norm(), U.norm()
    new_param = W - lr * U * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    return new_param / new_norm * p_norm


@pytest.mark.parametrize("shape,mult", [((384, 384), 1.0), ((384, 384), 1.25), ((1536, 384), 1.5), ((384, 1536), 3.0)])
def test_06_hyperball_keeps_the_norm_and_is_37s_formula(shape, mult):
    worst_n = worst_w = 0.0
    for seed in range(3):
        W = randn(shape, 20 + seed) * (0.33 ** 0.5 / shape[1] ** 0.5) * mult  # #37's init of such a matrix
        U = M.zeropower_via_newtonschulz5(randn(shape, 30 + seed)) * max(1, shape[0] / shape[1]) ** 0.5
        for lr in (0.018, 0.0045):
            P = W.clone()
            M.scale_invariant_update_(P, U, lr)
            worst_n = max(worst_n, abs(P.double().norm().item() / W.double().norm().item() - 1))
            worst_w = max(worst_w, _rel(P, _hyperball64(W, U, lr)))
    measured(f"test 6 Hyperball {shape} x{mult}", f"| ||W+|| / ||W|| - 1 | {worst_n:.3e}, W+ vs float64 {worst_w:.3e}")
    assert worst_n <= 1e-6 and worst_w <= 1e-6


# ----------------------------------------------------------------------------- 7-8: the LR and the settings rules

@pytest.fixture(scope="module")
def model_cpu():
    return M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)


def test_07_lr_multiplier_and_every_group(model_cpu):
    hp = M.batch_hparams(131072, 0.018, 1.0)
    opts = M.build_optimizers(model_cpu, hp, mu=0.95, polar="ns5", fused=False, compile_update=False)
    groups = [g for o in opts for g in o.param_groups]
    assert len(groups) == 4  # MuonH's one group and the three AdamW groups
    base = [hp["adam_lr_embed"], hp["adam_lr_head"], hp["adam_lr_scalar"], hp["muon_lr"]]
    assert [g["initial_lr"] for g in groups] == base
    for W in (0, 1, 20):
        for t in range(60):
            want = 1.0 if W == 0 else min(1.0, (t + 1) / W)
            assert M.lr_multiplier(t, W) == want
            assert M.set_hparams(opts, t, W) == want
            assert [g["lr"] for g in groups] == [b * want for b in base], (W, t)
            if t + 1 >= W:  # after the warmup: constant, no decay
                assert [g["lr"] for g in groups] == base


def _values37():
    """#37's AdamW LRs, betas, eps, weight decay and MuonH LR, read from its source."""
    tree = ast.parse(SRC37.read_text())
    calls = {n.func.id: n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id in ("AdamW", "MuonH") and n.args}
    adam = calls["AdamW"]
    lrs = [ast.literal_eval(next(k.value for k in d.keywords if k.arg == "lr")) for d in adam.args[0].elts]
    kw = {k.arg: ast.literal_eval(k.value) for k in adam.keywords}
    muon_lr = ast.literal_eval(next(k.value for k in calls["MuonH"].keywords if k.arg == "lr"))
    return dict(lr_embed=lrs[0], lr_head=lrs[1], lr_scalar=lrs[2], betas=kw["betas"], eps=kw["eps"],
                weight_decay=kw["weight_decay"], muon_lr=muon_lr)


BATCHES = [32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]


@pytest.mark.parametrize("B", BATCHES)
@pytest.mark.parametrize("aux_mult", [0.5, 1.0, 2.0])
def test_08_matrix_and_aux_rules(B, aux_mult):
    v = _values37()
    assert (v["lr_embed"], v["lr_head"], v["lr_scalar"], v["muon_lr"]) == (0.910, 0.0064, 0.0195, 0.018)
    hp = M.batch_hparams(B, 0.018, aux_mult)
    kappa = B / 524_288
    assert hp["kappa"] == kappa
    assert hp["muon_lr"] == 0.018 * math.sqrt(kappa)
    for key in ("lr_embed", "lr_head", "lr_scalar"):
        assert hp["adam_" + key] == v[key] * min(math.sqrt(kappa), 1.0) * aux_mult, key
    assert hp["adam_beta2"] == 0.95 ** kappa
    assert (hp["adam_beta1"], hp["adam_eps"], hp["adam_weight_decay"]) == (v["betas"][0], v["eps"], v["weight_decay"])
    if B == 1_048_576:  # the AdamW LRs stay at 524,288's
        ref = M.batch_hparams(524_288, 0.018, aux_mult)
        assert [hp[k] for k in ("adam_lr_embed", "adam_lr_head", "adam_lr_scalar")] == \
               [ref[k] for k in ("adam_lr_embed", "adam_lr_head", "adam_lr_scalar")]


def test_08_batch_524288_aux_1_is_37_bit_for_bit(model_cpu):
    v = _values37()
    hp = M.batch_hparams(524_288, 0.018, 1.0)
    opts = M.build_optimizers(model_cpu, hp, mu=0.95, polar="ns5", fused=False, compile_update=False)
    adam, muon = opts
    got = [g["lr"].hex() if isinstance(g["lr"], float) else g["lr"] for g in adam.param_groups]
    assert got == [v["lr_embed"].hex(), v["lr_head"].hex(), v["lr_scalar"].hex()]
    for g in adam.param_groups:
        assert [x.hex() for x in g["betas"]] == [x.hex() for x in v["betas"]]
        assert g["eps"].hex() == v["eps"].hex() and g["weight_decay"].hex() == v["weight_decay"].hex()
        assert g["fused"] is False  # fused only on CUDA (10)
    assert muon.param_groups[0]["lr"].hex() == v["muon_lr"].hex() and muon.param_groups[0]["mu"] == 0.95


# ----------------------------------------------------------------------------- 9: the token stream

def write_shard(path, tokens):
    header = np.zeros(256, dtype=np.int32)
    header[:3] = (20240520, 1, len(tokens))  # #37's magic and version
    path.write_bytes(header.tobytes() + np.asarray(tokens, dtype=np.uint16).tobytes())


def make_data(root, sizes, *, seed=0, reserved=("fineweb_train_000099.bin",), val_tokens=8200, vocab=M.VOCAB_SIZE):
    """A training folder of fake shards fineweb_train_000001.bin ... and its reserved_files.json beside it. Part 2b:
    every run has a val, so the folder has a val file by default (8,200 tokens: 8 sequences of 1,024 and the loader's
    one more token)."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names, arrays = [], []
    for i, n in enumerate(sizes, start=1):
        name = f"fineweb_train_{i:06d}.bin"
        toks = rng.integers(0, vocab, size=n).astype(np.uint16)
        write_shard(root / name, toks)
        names.append(name)
        arrays.append(toks)
    if val_tokens:
        write_shard(root / "fineweb_val_000000.bin", rng.integers(0, vocab, size=val_tokens).astype(np.uint16))
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names, "reserved": [{"name": r, "sha256": "0" * 64} for r in reserved]}))
    return SimpleNamespace(dir=root, json=js, names=names, arrays=arrays)


SIZES9 = [37, 101, 64, 250, 9, 130, 77]


def _stream(data, seed, b, seq):
    names = M.data_order(M.check_data(data.dir, data.json), seed)
    return M.TokenStream([data.dir / n for n in names], b, seq, CPU)


def test_09a_batch_2b_step_t_is_batch_b_steps_2t_and_2t_plus_1(tmp_path):
    data = make_data(tmp_path / "d", SIZES9)
    seq, b = 8, 24
    for seed in (1, 2):
        big, small = _stream(data, seed, 2 * b, seq), _stream(data, seed, b, seq)
        n_big = (sum(SIZES9) - 1) // (2 * b)
        for t in range(n_big):
            xi, yi = big.next_batch()
            a_x, a_y = small.next_batch()
            b_x, b_y = small.next_batch()
            assert xi.dtype == torch.int32 and yi.dtype == torch.int64 and xi.shape == (2 * b // seq, seq)
            assert torch.equal(xi, torch.cat([a_x, b_x])) and torch.equal(yi, torch.cat([a_y, b_y])), (seed, t)
        # the steps checked cross file boundaries
        bounds = np.cumsum([SIZES9[int(n[-10:-4]) - 1] for n in M.data_order(data.names, seed)])
        assert any(t * 2 * b < e < (t + 1) * 2 * b + 1 for t in range(n_big) for e in bounds[:-1])


def test_09b_no_token_dropped_at_file_boundaries(tmp_path):
    data = make_data(tmp_path / "d", SIZES9)
    seq, b = 8, 16
    s = _stream(data, 1, b, seq)
    n = (sum(SIZES9) - 1) // b
    xs, ys = zip(*[s.next_batch() for _ in range(n)])
    joined = np.concatenate(data.arrays).astype(np.int64)
    assert joined.max() > 32767  # token ids above int16 survive the uint16 -> int32 / int64 casts
    assert np.array_equal(torch.cat([x.reshape(-1) for x in xs]).numpy(), joined[:n * b])
    assert np.array_equal(torch.cat([y.reshape(-1) for y in ys]).numpy(), joined[1:n * b + 1])


def test_09c_seed_order_of_17_files(tmp_path):
    data = make_data(tmp_path / "d", [20] * 17)
    names = sorted(data.names)
    assert M.data_order(data.names[::-1], 1) == names  # by name, whatever the list's order
    assert M.data_order(data.names, 2) == names[8:] + names[:8]
    assert M.data_order(data.names, 2)[0] == "fineweb_train_000009.bin"
    assert M.data_order(data.names, 3)[0] == "fineweb_train_000017.bin"  # (3 - 1) x 8 = 16
    assert M.data_order(data.names, 4)[0] == "fineweb_train_000008.bin"  # 24 mod 17 = 7
    x, _ = _stream(data, 2, 8, 4).next_batch()
    assert np.array_equal(x.reshape(-1).numpy(), data.arrays[8][:8].astype(np.int64))


def test_09d_the_stream_runs_out_with_its_own_exception(tmp_path):
    data = make_data(tmp_path / "d", [30, 25])
    s = _stream(data, 1, 8, 4)
    steps = 0
    with pytest.raises(M.DataExhausted):
        while True:
            s.next_batch()
            steps += 1
    assert steps == (55 - 1) // 8 and not issubclass(M.DataExhausted, StopIteration)
    with pytest.raises(M.DataExhausted):
        s.next_batch()


def test_09e_reserved_in_the_folder_or_a_different_listing_stops(tmp_path):
    data = make_data(tmp_path / "d", [20] * 4, reserved=("fineweb_train_000005.bin", "fineweb_train_000006.bin"))
    assert M.check_data(data.dir, data.json) == data.names
    write_shard(data.dir / "fineweb_train_000005.bin", np.zeros(20))  # a reserved file in the training folder
    with pytest.raises(ValueError, match="reserved files are in the training folder"):
        M.check_data(data.dir, data.json)
    (data.dir / "fineweb_train_000005.bin").unlink()
    write_shard(data.dir / "fineweb_train_000007.bin", np.zeros(20))  # a file the list does not have
    with pytest.raises(ValueError, match="only in the folder"):
        M.check_data(data.dir, data.json)
    (data.dir / "fineweb_train_000007.bin").unlink()
    (data.dir / "fineweb_train_000002.bin").unlink()  # a listed file missing
    with pytest.raises(ValueError, match="only in the list"):
        M.check_data(data.dir, data.json)
    write_shard(data.dir / "fineweb_train_000002.bin", np.zeros(20))
    for bad in ({"train_files": data.names}, {"train_files": data.names + data.names[:1], "reserved": []},
                {"train_files": data.names, "reserved": [{"name": data.names[0], "sha256": "0"}]},
                {"train_files": ["other.bin"], "reserved": []}):
        data.json.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            M.check_data(data.dir, data.json)


# ----------------------------------------------------------------------------- 10: the model and its init

def test_10_size_groups_and_init(model_cpu):
    model = model_cpu
    assert sum(p.numel() for p in model.parameters()) == 52_874_112 == M.N_PARAMS
    assert (M.NUM_LAYERS, M.MODEL_DIM, model.blocks[0].attn.num_heads, model.blocks[0].attn.head_dim) == (8, 384, 3, 128)
    opts = M.build_optimizers(model, M.batch_hparams(524_288, 0.018, 1.0), mu=0.95, polar="ns5", fused=False,
                              compile_update=False)
    adam, muon = opts
    blocks2d = [p for p in model.blocks.parameters() if p.ndim == 2]
    hidden = muon.param_groups[0]["params"]
    assert len(muon.param_groups) == 1 and len(hidden) == 48 and {id(p) for p in hidden} == {id(p) for p in blocks2d}
    g = adam.param_groups
    assert [p is model.embed.weight for p in g[0]["params"]] == [True]
    assert [p is model.proj.weight for p in g[1]["params"]] == [True]
    assert {id(p) for p in g[2]["params"]} == {id(p) for p in model.parameters() if p.ndim < 2}
    every = [id(p) for o in opts for grp in o.param_groups for p in grp["params"]]
    assert len(every) == len(set(every)) and set(every) == {id(p) for p in model.parameters()}

    M.init_params(model, 7)
    sha7 = M.params_sha256(model)
    M.init_params(model, 7)
    assert M.params_sha256(model) == sha7
    M.init_params(model, 8)
    assert M.params_sha256(model) != sha7
    # #37's init lines (296-314), taken from #37's file, on another model of the same shape after the same seed
    lines = SRC37.read_text().split("\n")[295:314]
    assert lines[0].strip() == "for name, p in model.named_parameters():" and lines[-1].strip() == "w.mul_(1.5)"
    other = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    torch.manual_seed(7)
    exec(textwrap.dedent("\n".join(lines)), {"model": other})
    M.init_params(model, 7)
    for (na, a), (nb, b) in zip(model.named_parameters(), other.named_parameters()):
        assert na == nb and a.dtype == b.dtype and torch.equal(a, b), na
    assert M.params_sha256(other) == sha7


# ----------------------------------------------------------------------------- 11-13: runs in one process

# part 2b: the new keys' values in the part 1 tests (one EWA copy, the val of class 0 at step 0 and the last step)
RUN_KEYS_2B = dict(ewa_taus=[0.9], ewa_radius=["keep"], val_subset_m=8, val_microbatch_seqs=1, val_grid="ends",
                   target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
                   ckpt_grid=None)
VAL_CLASS_SEQS = 1  # one sequence per val class in these tests


def spec(rid, data, **kw):
    r = dict(run_id=rid, polar="ns5", mu=0.95, batch_tokens=2048, lr_ref=0.018, aux_mult=1.0, warmup_steps=2,
             seed=1, microbatch_seqs=1, max_steps=2, data_dir=str(data.dir), reserved_files=str(data.json),
             **RUN_KEYS_2B)
    r.update(kw)
    return M.validate_run(r, val_class_seqs=VAL_CLASS_SEQS)


def run_all(runs, out, **kw):
    kw.setdefault("on_nonfinite", "stop_process")
    kw.setdefault("val_class_seqs", VAL_CLASS_SEQS)
    kw.setdefault("resume_every", "none")
    return M.run_all(runs, out, device=CPU, compile_on=False, process=dict(test=True), code="", **kw)


def records(out, rid):
    d = out / rid
    loss = [json.loads(x) for x in (d / "train_loss.jsonl").read_text().splitlines()] \
        if (d / "train_loss.jsonl").exists() else []
    return SimpleNamespace(config=json.loads((d / "config.json").read_text()), end=json.loads((d / "end.json").read_text()),
                           loss=loss, dir=d)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """One process (one run_all) of five runs, 8 CPU steps of the request's test 11 size (2 x 1,024 tokens,
    microbatch 1): A, B, C as test 11 (C is A again, after B), F (beta 0, the SVD, with timing and the val), G (beta 0,
    NS5; its data run out after step 1, which stops the process: part 2a), and H, which must not start."""
    root = tmp_path_factory.mktemp("exp07runs")
    data = make_data(root / "data", [2500, 2500, 2500])
    short = make_data(root / "short", [1500, 1500], seed=1)
    starts = []

    def on_start(model, optimizers):
        # the optimizers themselves are kept here (part 2b: the end records no longer hold them), so their ids stay
        starts.append(dict(opts=list(optimizers), states=[len(o.state) for o in optimizers],
                           grads=[p.grad is None for p in model.parameters()]))

    out = root / "out"
    specs = [spec("A", data, dump_step=2), spec("B", data, seed=2, dump_step=2), spec("C", data, dump_step=2),
             spec("F", data, polar="svd", mu=0.0, max_steps=1, dump_step=1, timing=True),
             spec("G", short, mu=0.0, max_steps=2, dump_step=1), spec("H", data, max_steps=1)]
    t = time.time()
    res = run_all(specs, out, on_start=on_start)
    seconds = time.time() - t
    yield SimpleNamespace(root=root, data=data, out=out, res=res, starts=starts, seconds=seconds)
    for p in out.glob("*/dump_step*.pt"):  # about 0.28 GB each
        p.unlink()


@SLOW
def test_11_runs_in_one_process_repeat_bit_for_bit_and_start_clean(runs):
    A, B, C = (records(runs.out, r) for r in "ABC")
    measured("test 11 the 5 runs of one process (8 steps, CPU, no compile), seconds", f"{runs.seconds:.1f}")
    for r in (A, B, C):
        assert r.end["status"] == "complete" and r.end["steps"] == 2 and r.end["tokens"] == 4096
        assert [x["step"] for x in r.loss] == [1, 2] and [x["tokens"] for x in r.loss] == [2048, 4096]
        assert [x["lr_mult"] for x in r.loss] == [0.5, 1.0]  # warmup 2
    # the same settings twice in one process (run B between them): the same bits
    assert A.config["init_params_sha256"] == C.config["init_params_sha256"]
    assert [x["train_loss"] for x in A.loss] == [x["train_loss"] for x in C.loss]
    assert A.end["final_params_sha256"] == C.end["final_params_sha256"]
    da, dc = torch.load(A.dir / "dump_step2.pt"), torch.load(C.dir / "dump_step2.pt")
    for key in ("W_prev", "M_prev", "G_raw", "C", "M"):
        assert all(torch.equal(da[key][n], dc[key][n]) for n in da["names"]), key
    # another seed: different init, data order, losses and parameters
    assert B.config["init_params_sha256"] != A.config["init_params_sha256"]
    assert B.config["data"]["order"] != A.config["data"]["order"]
    assert [x["train_loss"] for x in B.loss] != [x["train_loss"] for x in A.loss]
    assert B.end["final_params_sha256"] != A.end["final_params_sha256"]
    # every run started with new optimizers, no optimizer state and no gradient
    assert len(runs.starts) == 5
    for s in runs.starts:
        assert s["states"] == [0, 0] and all(s["grads"])
    assert len({id(o) for s in runs.starts for o in s["opts"]}) == 2 * len(runs.starts)


@SLOW
def test_11_the_runs_record_their_settings(runs):
    A = records(runs.out, "A")
    c = A.config
    assert c["run"]["run_id"] == "A" and c["run"]["polar"] == "ns5" and c["run"]["mu"] == 0.95
    assert c["model"] == dict(num_layers=8, model_dim=384, vocab_size=50304, seq_len=1024, n_params=52_874_112)
    hp = M.batch_hparams(2048, 0.018, 1.0)
    assert c["kappa"] == hp["kappa"] and c["kappa_fraction"] == "1/256" and c["matrix_lr"] == hp["muon_lr"]
    assert c["aux"]["beta2"] == 0.95 ** (2048 / 524288) and c["aux"]["lr_embed"] == hp["adam_lr_embed"]
    assert c["warmup_steps"] == 2
    assert c["data"]["order"] == runs.data.names and c["data"]["tokens"] == [2500] * 3
    assert c["data"]["stream_tokens"] == 7500 and c["data"]["steps_available"] == 3
    assert c["data"]["reserved_files_sha256"] == hashlib.sha256(runs.data.json.read_bytes()).hexdigest()
    assert c["float32"]["float32_matmul_precision"] == "highest" and c["float32"]["cuda_matmul_allow_tf32"] is False
    assert c["env"]["torch"] == torch.__version__ and c["env"]["python"] == sys.version.split()[0]
    assert c["code"]["sha256"] == hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    assert c["code"]["git_commit"] is None or len(c["code"]["git_commit"]) == 40
    assert c["optimizer_groups"]["muonh"] == [dict(lr=hp["muon_lr"], mu=0.95, polar="ns5", n_params=48)]
    log = (A.dir / "log.txt").read_text()
    assert "Running PyTorch" in log and "exp07_end:" in log and not (A.dir / "timing.jsonl").exists()
    # part 2b: val_grid "ends", so a val at step 0 and at the last step only
    assert [x.split()[0] for x in log.splitlines() if " val_loss:" in x] == ["step:0/2", "step:2/2"]
    assert records(runs.out, "B").config["data"]["order"] == runs.data.names[2:] + runs.data.names[:2]  # 8 mod 3


@SLOW
def test_12_the_training_loss_is_the_microbatch_sums_over_B(runs):
    A = records(runs.out, "A")
    model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    M.init_params(model, 1)
    assert M.params_sha256(model) == A.config["init_params_sha256"]
    stream = M.TokenStream([runs.data.dir / n for n in A.config["data"]["order"]], 2048, 1024, CPU)
    x, y = stream.next_batch()
    with torch.no_grad():
        total = sum(model(x[i:i + 1], y[i:i + 1]).double() for i in range(2)).item()
    rel = abs(A.loss[0]["train_loss"] / (total / 2048) - 1)
    measured("test 12 step 1 training loss vs direct, relative", f"{rel:.3e}")
    assert rel <= 1e-6


@SLOW
def test_13_the_dump_rebuilds_M_and_C_bit_for_bit(runs):
    A = records(runs.out, "A")
    d = torch.load(A.dir / "dump_step2.pt")
    assert d["step"] == 2 and d["batch_start_token"] == 2048 and d["mu"] == 0.95 and d["polar"] == "ns5"
    blocks2d = [n for n, p in M.GPT(M.VOCAB_SIZE, M.NUM_LAYERS, M.MODEL_DIM).named_parameters()
                if n.startswith("blocks.") and p.ndim == 2]
    assert d["names"] == blocks2d and len(blocks2d) == 48
    for n in d["names"]:
        M2 = torch.lerp(d["M_prev"][n], d["G_raw"][n], 1 - 0.95)  # #37's line 191
        C2 = torch.lerp(d["G_raw"][n], M2, 0.95)  # #37's line 192
        assert torch.equal(M2, d["M"][n]) and torch.equal(C2, d["C"][n]), n
        assert d["W_prev"][n].dtype == torch.float32 and not torch.equal(d["G_raw"][n], d["C"][n])


@SLOW
@pytest.mark.parametrize("rid,polar", [("F", "svd"), ("G", "ns5")])
def test_13_beta_0_runs_take_the_gradient_itself(runs, rid, polar):
    R = records(runs.out, rid)
    d = torch.load(R.dir / "dump_step1.pt")
    assert d["polar"] == polar and d["mu"] == 0.0 and d["batch_start_token"] == 0
    for n in d["names"]:
        assert torch.equal(d["M_prev"][n], torch.zeros_like(d["G_raw"][n]))
        assert torch.equal(d["C"][n], d["G_raw"][n]) and torch.equal(d["M"][n], d["G_raw"][n])


@SLOW
def test_the_data_runs_out_and_the_process_stops(runs):
    G = records(runs.out, "G")
    assert G.end["status"] == "data_exhausted" and G.end["steps"] == 1 and "needs 2049 tokens" in G.end["error"]
    assert [x["step"] for x in G.loss] == [1] and G.end["final_params_sha256"]  # step 1's loss written at the end
    assert G.config["data"]["steps_available"] == 1
    # part 2a (b): data_exhausted stops the process; the run after G does not start
    assert [r["run_id"] for r in runs.res] == ["A", "B", "C", "F", "G"] and not (runs.out / "H").exists()
    assert runs.res.stopped == "data_exhausted" and runs.res.exit_code == 3


@SLOW
def test_15_timing_mode_records_the_parts_of_a_step(runs):
    F = records(runs.out, "F")
    t = [json.loads(x) for x in (F.dir / "timing.jsonl").read_text().splitlines()]
    assert len(t) == 1 and set(t[0]) == {"step", "step_s", "data_s", "fwd_bwd_s", "adamw_s", "muonh_s", "ewa_s"}
    parts = t[0]["data_s"] + t[0]["fwd_bwd_s"] + t[0]["adamw_s"] + t[0]["muonh_s"] + t[0]["ewa_s"]
    assert abs(parts - t[0]["step_s"]) < 1e-9 and min(t[0].values()) >= 0
    measured("test 15 timing of F's step (CPU, SVD), seconds", json.dumps(t[0]))


@SLOW
def test_the_val_runs_on_the_runs_folder_val_file(runs):
    """Part 2b: the val at step 0 of subset 8 is class 0, here the val file's first sequence."""
    F = records(runs.out, "F")
    lines = [x for x in (F.dir / "log.txt").read_text().splitlines() if " val_loss:" in x]
    assert [x.split()[0] for x in lines] == ["step:0/1", "step:1/1"]
    assert F.config["val"]["tokens"] == 8 * 1024 and F.config["val"]["class_seqs"] == 1
    assert F.config["val"]["subset_m"] == 8 and F.config["val"]["pattern"] == "fineweb_val_*.bin"
    model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    M.init_params(model, 1)
    x, y = next(M.distributed_data_generator(M.VAL_PATTERN, 8 * 1024, 1024, folder=runs.data.dir, device=CPU))
    model.eval()
    with torch.no_grad():
        direct = model(x[:1], y[:1]) / 1024
    assert lines[0].split()[1] == f"val_loss:{direct:.5f}"
    row = [json.loads(r) for r in (F.dir / "val.jsonl").read_text().splitlines()][0]
    assert row["step"] == 0 and row["kinds"] == ["initial"] and row["versions"]["raw"]["class_sums"][1:] == [None] * 7


@SLOW
def test_an_exception_writes_the_records_and_ends_the_process(tmp_path):
    data = make_data(tmp_path / "data", [2500, 2500])

    def failing(model, optimizers):
        raise RuntimeError("planted failure")

    out = tmp_path / "out"
    res = run_all([spec("X", data), spec("Y", data)], out, on_start=failing)
    X = records(out, "X")
    assert X.end["status"] == "exception" and X.end["steps"] == 0 and "planted failure" in X.end["error"]
    assert X.end["final_params_sha256"] == X.config["init_params_sha256"]
    assert not (out / "Y").exists() and res.stopped == "exception" and res.exit_code == 1


# ----------------------------------------------------------------------------- part 2a: init on the CPU, the ends

SEQ = 64  # the part 2 request's sec. 5: a short seq_len in the tests (one CPU step of 128 tokens takes about 3 s)


def small(rid, data, **kw):
    """A run of 2 sequences of SEQ tokens, one microbatch, one step."""
    r = dict(run_id=rid, polar="ns5", mu=0.95, batch_tokens=2 * SEQ, lr_ref=0.018, aux_mult=1.0, warmup_steps=0,
             seed=1, microbatch_seqs=2, max_steps=1, data_dir=str(data.dir), reserved_files=str(data.json),
             **RUN_KEYS_2B)
    r.update(kw)
    return M.validate_run(r, SEQ, VAL_CLASS_SEQS)


def sha37(seed):
    """#37's init lines (296-314) from #37's file, on a new CPU model after torch.manual_seed(seed)."""
    lines = SRC37.read_text().split("\n")[295:314]
    model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    torch.manual_seed(seed)
    exec(textwrap.dedent("\n".join(lines)), {"model": model})
    return M.params_sha256(model)


def test_init_from_cpu_copies_37s_init(model_cpu):
    """Part 2a fix 1 (the request's sec. 5 test 1): the training model's values after the copy are #37's init lines
    on a CPU model, for the same seed; the dtypes are kept (the embedding stays bf16)."""
    cpu_model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    for seed in (1, 3):
        got, cpu = M.init_from_cpu(model_cpu, cpu_model, seed)
        assert got == cpu == sha37(seed), seed
    assert model_cpu.embed.weight.dtype == torch.bfloat16 and model_cpu.proj.weight.dtype == torch.float32
    # a model whose dtypes are not the CPU model's is refused, not converted
    other = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    other.embed.float()
    with pytest.raises(M.ToolError, match="is not the training model's"):
        M.init_from_cpu(other, cpu_model, 1)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS on this machine")
def test_init_from_cpu_on_mps_is_the_cpu_values():
    """Part 2a fix 1 on another device: the copy on MPS has the CPU model's bits."""
    mps = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM).to("mps")
    cpu_model = M.GPT(vocab_size=M.VOCAB_SIZE, num_layers=M.NUM_LAYERS, model_dim=M.MODEL_DIM)
    got, cpu = M.init_from_cpu(mps, cpu_model, 1)
    assert got == cpu == sha37(1) and next(mps.parameters()).device.type == "mps"
    measured("part 2a MPS init SHA-256", got)


def test_a_run_records_the_init_of_both_models(tmp_path):
    """Part 2a fix 1 in a run: config.json has both SHA-256, equal to #37's lines on a CPU model."""
    short = make_data(tmp_path / "d", [50, 50])  # too short for a step: no training
    out = tmp_path / "out"
    res = run_all([small("I", short, seed=2)], out, seq_len=SEQ)
    I = records(out, "I")
    assert I.end["status"] == "data_exhausted" and res.exit_code == 3
    assert I.config["init_params_sha256"] == I.config["cpu_init_params_sha256"] == sha37(2)
    assert I.config["on_nonfinite"] == "stop_process"


def test_an_init_that_differs_from_the_cpu_model_is_a_tool_error(tmp_path, monkeypatch):
    """Part 2a fix 1: the run stops before its first step as tool_error, its records written, and the process stops."""
    data = make_data(tmp_path / "d", [1000, 1000])
    real = M.init_from_cpu

    def faulty(model, cpu_model, seed):
        real(model, cpu_model, seed)
        with torch.no_grad():
            model.proj.weight[0, 0] += 1  # a copy gone wrong
        return M.params_sha256(model), M.params_sha256(cpu_model)

    monkeypatch.setattr(M, "init_from_cpu", faulty)
    out = tmp_path / "out"
    res = run_all([small("T1", data), small("T2", data)], out, seq_len=SEQ)
    T1 = records(out, "T1")
    assert T1.end["status"] == "tool_error" and T1.end["steps"] == 0 and "differs from the CPU model's" in T1.end["error"]
    assert T1.config["init_params_sha256"] != T1.config["cpu_init_params_sha256"]
    assert not (out / "T2").exists() and res.stopped == "tool_error" and res.exit_code == 6


def main_small(tmp_path, specs, on_start=None, on_nonfinite="stop_process"):
    """main() as the command line runs it, at SEQ; returns its exit code (0 when it returns)."""
    js = tmp_path / "runs.json"
    js.write_text(json.dumps([dict(r) for r in specs]))
    try:
        M.main(["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite", on_nonfinite,
                "--resume-every", "none"], on_start=on_start, seq_len=SEQ, val_class_seqs=VAL_CLASS_SEQS)
    except SystemExit as e:
        return e.code
    return 0


def _raise(exc):
    def on_start(model, optimizers):
        raise exc
    return on_start


@pytest.mark.parametrize("status,exc,code", [
    ("oom", torch.cuda.OutOfMemoryError("planted: CUDA out of memory"), 4),
    ("stopped_by_user", KeyboardInterrupt(), 130),
    ("tool_error", M.ToolError("planted tool failure"), 6),
    ("exception", RuntimeError("planted failure"), 1)])
def test_an_end_that_stops_the_process(tmp_path, status, exc, code):
    """Part 2a fix 2 (the request's sec. 5 test 2): the run's records are written, the next run's folder is not made,
    and the exit code is not 0."""
    data = make_data(tmp_path / "d", [1000, 1000])
    assert main_small(tmp_path, [small("E1", data), small("E2", data)], on_start=_raise(exc)) == code != 0
    E1 = records(tmp_path / "out", "E1")
    assert E1.end["status"] == status and E1.end["steps"] == 0 and E1.end["error"]
    assert E1.end["final_params_sha256"] == E1.config["init_params_sha256"] and (E1.dir / "log.txt").exists()
    assert not (tmp_path / "out" / "E2").exists()


def test_data_exhausted_stops_the_process(tmp_path):
    short = make_data(tmp_path / "d", [50, 50])
    data = make_data(tmp_path / "d2", [1000, 1000])
    assert main_small(tmp_path, [small("D1", short), small("D2", data)]) == 3
    D1 = records(tmp_path / "out", "D1")
    assert D1.end["status"] == "data_exhausted" and "needs 129 tokens" in D1.end["error"]
    assert not (tmp_path / "out" / "D2").exists()


def _nan_first_run():
    calls = []

    def on_start(model, optimizers):
        calls.append(1)
        if len(calls) == 1:
            with torch.no_grad():
                model.blocks[0].attn.v.weight[0, 0] = float("nan")
    return on_start


@SLOW
def test_nonfinite_follows_on_nonfinite(tmp_path, monkeypatch):
    """Part 2a fix 2: one parameter set to NaN gives a NaN val loss at step 0 (part 2b: every run has a val there),
    and the run ends as nonfinite. next_run starts the next run (which ends complete, so the one after it starts
    too); stop_process stops with a non-zero exit code. A NaN AdamW LR gives a finite loss at step 1 and a NaN one
    at step 2, found when the losses are written (every step here)."""
    data = make_data(tmp_path / "d", [1000, 1000])
    t = time.time()
    out = tmp_path / "next" / "out"
    (tmp_path / "next").mkdir()
    code = main_small(tmp_path / "next", [small("N1", data), small("N2", data), small("N3", data, seed=2)],
                      on_start=_nan_first_run(), on_nonfinite="next_run")
    assert code == 0
    N1, N2, N3 = (records(out, r) for r in ("N1", "N2", "N3"))
    assert N1.end["status"] == "nonfinite" and "at step 0 is not finite" in N1.end["error"]
    assert N1.end["steps"] == 0 and N1.loss == [] and (N1.dir / "val.jsonl").exists()
    assert N2.end["status"] == "complete" and N3.end["status"] == "complete"
    assert math.isfinite(N2.loss[0]["train_loss"])
    (tmp_path / "stop").mkdir()
    code = main_small(tmp_path / "stop", [small("S1", data), small("S2", data)], on_start=_nan_first_run())
    assert code == 5
    assert records(tmp_path / "stop" / "out", "S1").end["status"] == "nonfinite"
    assert not (tmp_path / "stop" / "out" / "S2").exists()

    def nan_lr(model, optimizers):
        for g in optimizers[0].param_groups:
            g["initial_lr"] = float("nan")

    monkeypatch.setattr(M, "TRAIN_LOG_EVERY", 1)
    (tmp_path / "train").mkdir()
    assert main_small(tmp_path / "train", [small("L1", data, max_steps=3)], on_start=nan_lr) == 5
    L1 = records(tmp_path / "train" / "out", "L1")
    assert L1.end["status"] == "nonfinite" and L1.end["error"] == "training loss at step 2 is not finite"
    assert L1.end["steps"] == 2 and math.isfinite(L1.loss[0]["train_loss"]) and math.isnan(L1.loss[1]["train_loss"])
    measured("part 2a nonfinite test (5 runs, 4 steps at seq_len 64), seconds", f"{time.time() - t:.1f}")


# ----------------------------------------------------------------------------- 14-16

def test_14_float32_precision_is_checked_at_the_start(tmp_path):
    data = make_data(tmp_path / "data", [2500, 2500])
    js = tmp_path / "runs.json"
    js.write_text(json.dumps(dict(spec("P", data))))
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="not full float32"):
            M.check_float32_precision()
        with pytest.raises(SystemExit) as e:
            M.main(["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite",
                    "stop_process", "--resume-every", "none"])
        assert e.value.code == 2 and not (tmp_path / "out").exists()
        with pytest.raises(RuntimeError, match="not full float32"):
            run_all([M.validate_run(json.loads(js.read_text()))], tmp_path / "out3")
    finally:
        torch.set_float32_matmul_precision(old)
    assert torch.get_float32_matmul_precision() == "highest"
    rec = M.check_float32_precision()
    assert rec["float32_matmul_precision"] == "highest" and rec["cuda_matmul_allow_tf32"] is False


CONDITIONS = ("polar", "mu", "batch_tokens", "lr_ref", "aux_mult", "warmup_steps", "seed", "microbatch_seqs",
              "max_steps", "data_dir", "reserved_files")  # the request's sec. 3.4


def test_15_an_experiment_condition_has_no_default(tmp_path):
    data = make_data(tmp_path / "data", [2500, 2500])
    assert set(CONDITIONS) <= set(M.RUN_KEYS) and not set(CONDITIONS) & set(M.RUN_OPTIONAL)
    full = dict(spec("Q", data))
    for key in list(full):
        if key in M.RUN_OPTIONAL:
            continue
        obj = {k: v for k, v in full.items() if k != key}
        with pytest.raises(ValueError, match=f"missing \\['{key}'\\]"):
            M.validate_run(obj)
        js = tmp_path / f"runs_{key}.json"
        js.write_text(json.dumps([obj]))
        with pytest.raises(SystemExit) as e:
            M.main(["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite",
                    "stop_process", "--resume-every", "none"])
        assert e.value.code == 2
    for argv in ([], ["--runs", "x.json"], ["--out-dir", str(tmp_path)], ["--runs", str(js), "--out-dir",
                                                                             str(tmp_path / "out")]):
        with pytest.raises(SystemExit):
            M.main(argv)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", [
    dict(polar="newton"), dict(mu=1.0), dict(mu=-0.1), dict(mu=True), dict(batch_tokens=3000),
    dict(microbatch_seqs=3), dict(microbatch_seqs=0), dict(lr_ref=0), dict(aux_mult=float("nan")),
    dict(warmup_steps=-1), dict(seed=0), dict(max_steps=0), dict(val_subset_m=3), dict(timing=1),
    dict(dump_step=3), dict(dump_step=0), dict(run_id="a/b"), dict(extra=1), dict(seed=1.0)])
def test_15_bad_values_stop(tmp_path, change):
    data = make_data(tmp_path / "data", [2500, 2500])
    obj = dict(spec("Q", data))
    obj.update(change)
    with pytest.raises(ValueError):
        M.validate_run(obj)


def test_one_batch_and_microbatch_per_process_checked_before_any_run(tmp_path):
    data = make_data(tmp_path / "data", [2500, 2500])
    out = tmp_path / "out"
    for second in (spec("R2", data, batch_tokens=4096), spec("R2", data, batch_tokens=2048, microbatch_seqs=2),
                   spec("R1", data)):
        with pytest.raises(ValueError):
            run_all([spec("R1", data), second], out)
        assert not out.exists() or not any(out.iterdir())
    (out / "R1").mkdir(parents=True)
    with pytest.raises(ValueError, match="exists already"):
        run_all([spec("R1", data)], out)


def test_16_the_module_is_this_worktrees_file():
    path = Path(M.__file__).resolve()
    assert path == TRAIN.resolve() and REPO.resolve() in path.parents
    assert Path(__file__).resolve().parents[1] == REPO
    # not the exp06 working folder ~/Documents/soap-cbs
    assert Path.home() / "Documents" / "soap-cbs" not in [path, *path.parents]
    measured("test 16 module file", str(path))


CLI_MAIN = """import importlib.util, sys
spec = importlib.util.spec_from_file_location("exp07_cli", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.main(sys.argv[3:], **eval(sys.argv[2]))
"""


@SLOW
def test_the_command_line_runs(tmp_path):
    """main() in a new process, on data too short for one step (no training: CPU steps are slow). Part 2a (b):
    data_exhausted stops the process with exit code 3. Part 2b: a run's first val is #37's 10,485,760 val tokens,
    too many for a CPU test, so the new process calls main(argv) with one val sequence per class (CLI_MAIN); the
    command line itself runs on the same files, whose val is too short for #37's val, and stops before any run."""
    data = make_data(tmp_path / "data", [1000, 1000])
    js = tmp_path / "runs.json"
    js.write_text(json.dumps(dict(spec("CLI", data, max_steps=1))))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    args = ["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite", "stop_process",
            "--resume-every", "none"]
    p = subprocess.run([sys.executable, str(TRAIN), *args], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 2 and "the val needs 10485762 tokens" in p.stderr, p.stderr[-3000:]
    assert not (tmp_path / "out").exists()
    p = subprocess.run([sys.executable, "-c", CLI_MAIN, str(TRAIN), "dict(val_class_seqs=1)", *args], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 3, p.stderr[-3000:]
    assert "run CLI ended as data_exhausted; the process stops" in p.stderr
    R = records(tmp_path / "out", "CLI")
    assert R.end["status"] == "data_exhausted" and R.end["steps"] == 0 and R.loss == []
    assert R.config["process"]["compile"] is False
    assert R.config["process"]["runs_sha256"] == hashlib.sha256(js.read_bytes()).hexdigest()
    assert (tmp_path / "out" / "CLI" / "log.txt").read_text().startswith(TRAIN.read_text())
    assert not (tmp_path / "logs").exists()  # #37's logs/<uuid>.txt is not made
