"""Tests for spec 0-6 (specs/exp00/0-6_klsoap.md sec. 4): the KL-SOAP fetch script, the composite optimizer (KL-SOAP for
the block matrices, SOAP for the embedding and norm gains) and the checks V1-V8.

CPU only, no network. kl_opt.py runs in eager mode (its @torch.compile disabled, decision B); V3 also tries compiled.
T14 (the spec 0-1 to 0-5 tests still pass) is the full `pytest tests` run. Needs third_party/kl_opt.py
(python scripts/fetch_kl_opt.py).
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch._dynamo

REPO = Path(__file__).resolve().parents[1]
BASE_COMMIT = "32e804a"  # main before spec 0-6
SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY = dict(vocab=256, d_model=32, n_layer=1, n_head=2, d_ff=64)
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
CATEGORIES = ("blocks_2d", "embedding", "norm")
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")
OT_S20 = "0.0035"  # S = 20 for the tiny model with B = 4, L = 16

pytestmark = pytest.mark.skipif(not (REPO / "third_party" / "kl_opt.py").exists(),
                                reason="third_party/kl_opt.py missing: run python scripts/fetch_kl_opt.py")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")


@pytest.fixture(autouse=True)
def eager_and_outside_slurm(monkeypatch):
    # kl_opt.py decorates its preconditioner updates with @torch.compile, which cannot build on this Mac (see V3).
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    for name in SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rng.integers(0, 32, N_TRAIN_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, 20 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


def argv(data_dir, tmp, *extra, optimizer="klsoap", lr="1e-3", ot="0", steps="6", wandb=False):
    a = ["--experiment", "exp02", "--wandb-group", "exp02-t", "--role", "test", "--seed", "7", "--seed-role", "test",
         "--horizon-ot", ot, "--est-gpu-hours", "0.01", "--cap-gpu-hours", "1", "--global-batch", "4",
         "--micro-batch", "2", "--optimizer", optimizer, "--lr", lr, "--eval-seqs", "4", "--warmup-steps", "2",
         "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"), "--ckpt-dir", str(tmp / "ckpt"),
         *TINY_MODEL, *extra]
    if steps is not None:
        a += ["--max-steps", steps]
    return a if wandb else a + ["--no-wandb"]


def run(data_dir, tmp, *extra, **kw):
    return T.train(T.parse_args(argv(data_dir, tmp, *extra, **kw)))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


def category(name, p):
    return "embedding" if name == "embed.weight" else ("blocks_2d" if p.dim() >= 2 else "norm")


def assert_same(a, b):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


# ----------------------------------------------------------------------------- direct use of the composite

def tiny_model(seed=7):
    torch.manual_seed(seed)
    return T.GPT(TINY["vocab"], TINY["d_model"], TINY["n_layer"], TINY["n_head"], TINY["d_ff"], SEQ_LEN)


def klsoap_args(data_dir, tmp, lr="1e-3"):
    return T.parse_args(argv(data_dir, tmp, lr=lr))


def batches(k, seed=0):
    rng = np.random.default_rng(seed)
    rows = [torch.from_numpy(rng.integers(0, 32, (4, SEQ_LEN + 1)).astype(np.int64)) for _ in range(k)]
    return [(r[:, :-1], r[:, 1:]) for r in rows]


def backward(model, batch):
    for p in model.parameters():
        p.grad = None
    model(*batch).backward()


def split(model):
    named = list(model.named_parameters())
    blocks = [p for n, p in named if p.dim() >= 2 and n.startswith("blocks.")]
    others = [p for n, p in named if not (p.dim() >= 2 and n.startswith("blocks."))]
    return blocks, others


# ----------------------------------------------------------------------------- V1-V6

def test_v1_routing(data_dir, tmp_path):
    model = tiny_model()
    opt, routing = T.build_optimizer(model, klsoap_args(data_dir, tmp_path))
    kl, soap = opt.parts
    assert type(kl).__name__ == "KLOpt" and type(soap).__name__ == "SOAP"
    kl_ids = {id(p) for g in kl.param_groups for p in g["params"]}
    soap_ids = {id(p) for g in soap.param_groups for p in g["params"]}
    named = dict(model.named_parameters())
    assert kl_ids == {id(p) for n, p in named.items() if p.dim() == 2 and n.startswith("blocks.")}
    assert soap_ids == {id(named["embed.weight"])} | {id(p) for p in named.values() if p.dim() == 1}
    assert not kl_ids & soap_ids and len(kl_ids) + len(soap_ids) == len(list(model.parameters()))
    assert sum(p is named["embed.weight"] for g in opt.param_groups for p in g["params"]) == 1  # tied, counted once
    route = {r["name"]: r for r in routing}
    assert all(route[n]["optimizer"] == ("klsoap" if p.dim() == 2 and n.startswith("blocks.") else "soap")
               for n, p in named.items())
    assert all(route[n]["note"] == "1-D: Adam-type" for n, p in named.items() if p.dim() == 1)
    # The production embedding is one-sided in SOAP (50,257 > max_precond_dim); the tiny one (256) is not.
    assert route["embed.weight"]["note"] == ""


def test_v2_inclusion(data_dir, tmp_path):
    """The composite with SOAP in place of KL-SOAP is a plain SOAP run (each parameter's update is independent)."""
    args = klsoap_args(data_dir, tmp_path)
    SOAP = T.load_soap()
    soap_kwargs = dict(lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps, weight_decay=args.weight_decay,
                       precondition_frequency=args.precondition_frequency, max_precond_dim=args.max_precond_dim)
    a, b = tiny_model(), tiny_model()
    composite = T.klsoap_optimizer(*split(a), args, block_optimizer=lambda ps: SOAP(ps, **soap_kwargs))
    plain = SOAP(b.parameters(), **soap_kwargs)
    for batch in batches(13):  # past a basis refresh (precondition frequency 10)
        backward(a, batch)
        backward(b, batch)
        composite.step()
        plain.step()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
        assert_same(composite.state[pa], plain.state[pb])


def kl_standalone(params, args):
    KLOpt = T.load_klopt()
    return KLOpt(params, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps, weight_decay=args.weight_decay,
                 precondition_frequency=args.precondition_frequency, **T.KLSOAP_SETTINGS)


def compare_kl_side(data_dir, tmp_path, k=13):
    args = klsoap_args(data_dir, tmp_path)
    a, b = tiny_model(), tiny_model()
    composite = T.klsoap_optimizer(*split(a), args)
    blocks_b = split(b)[0]
    standalone = kl_standalone(blocks_b, args)
    for batch in batches(k):
        backward(a, batch)
        for pa, pb in zip(a.parameters(), b.parameters()):
            pb.grad = pa.grad.clone()
        composite.step()
        standalone.step()
    for pa, pb in zip(split(a)[0], blocks_b):
        assert torch.equal(pa, pb)
        assert_same(composite.state[pa], standalone.state[pb])


def test_v3_klsoap_side_eager(data_dir, tmp_path):
    compare_kl_side(data_dir, tmp_path)


def test_v3_klsoap_side_compiled(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(torch._dynamo.config, "disable", False)
    torch._dynamo.reset()
    try:
        compare_kl_side(data_dir, tmp_path, k=3)
    except Exception as e:
        if any(word in type(e).__name__ for word in ("Inductor", "Compile", "Backend")):
            first = next((line for line in str(e).splitlines() if "error:" in line), str(e).splitlines()[0])
            pytest.skip(f"torch.compile unavailable on this machine: {type(e).__name__}: {first.strip()[:200]}")
        raise
    finally:
        torch._dynamo.reset()


def test_v4_step_count_and_refresh(data_dir, tmp_path):
    args = klsoap_args(data_dir, tmp_path)
    model = tiny_model()
    opt = T.klsoap_optimizer(*split(model), args)
    kl = opt.parts[0]
    refreshed, previous = [], None
    k = 23
    for u, batch in enumerate(batches(k), start=1):
        backward(model, batch)
        opt.step()
        q = [[t.clone() for t in kl.state[p]["Q"]] for p in split(model)[0]]
        if previous is not None and any(not torch.equal(x, y) for qp, pp in zip(q, previous) for x, y in zip(qp, pp)):
            refreshed.append((u, kl.state[split(model)[0][0]]["step"]))
        previous = q
    assert {int(s["step"]) for s in opt.state.values()} == {k - 1}  # both sides; the first update is skipped
    assert refreshed == [(11, 10), (21, 20)]  # state step % precondition_frequency == 0


def test_v5_lr(data_dir, tmp_path, monkeypatch):
    seen = {}
    orig_build, orig_take = T.build_optimizer, T.TokenStream.take

    def build(model, args):
        opt, routing = orig_build(model, args)
        seen.update(opt=opt, base=[g["lr"] for g in opt.param_groups], lrs=[])
        return opt, routing

    def take(self, n):
        seen["lrs"].append([g["lr"] for g in seen["opt"].param_groups])
        return orig_take(self, n)

    monkeypatch.setattr(T, "build_optimizer", build)
    monkeypatch.setattr(T.TokenStream, "take", take)
    run(data_dir, tmp_path, "--decay-frac", "0.5", "--final-lr-frac", "0.1", "--run-id", "lr", ot=OT_S20, steps=None)
    assert len(seen["base"]) == 2 and len(seen["lrs"]) == 20  # one group per side
    for u, lrs in enumerate(seen["lrs"], start=1):
        mult = T.lr_multiplier(u, 2, 20, 10, 0.1)
        assert lrs == [b * mult for b in seen["base"]] and lrs[0] == lrs[1]


def test_v6_weight_decay_after_update(data_dir, tmp_path):
    lr, wd = 0.05, 0.1
    args = klsoap_args(data_dir, tmp_path, lr=str(lr))
    model = tiny_model()
    opt = T.klsoap_optimizer(*split(model), args)
    data = batches(3)
    for batch in data[:2]:  # u = 1 (skipped) and u = 2, so u = 3 below is a real update
        backward(model, batch)
        opt.step()
    model_state, opt_state = model.state_dict(), opt.state_dict()
    results = {}
    for name, decay in (("with", wd), ("without", 0.0)):
        m = tiny_model()
        m.load_state_dict(model_state)
        o = T.klsoap_optimizer(*split(m), args)
        # load_state_dict keeps tensors that need no cast, so each run gets its own copy of the state.
        o.load_state_dict(copy.deepcopy(opt_state))
        for g in o.param_groups:
            g["weight_decay"] = decay
        backward(m, data[2])
        o.step()
        results[name] = dict(m.named_parameters())
    for n, p in results["with"].items():
        q = results["without"][n].detach()
        # Exactly the native form p += -lr*wd*p applied to the updated weights (decay after the update) ...
        assert torch.equal(p.detach(), q.clone().add_(q, alpha=-lr * wd)), n
        # ... which is (1 - lr*wd) x the weights up to float32 rounding.
        assert torch.allclose(p.detach(), (1 - lr * wd) * q, rtol=1e-6, atol=0), n


# ----------------------------------------------------------------------------- V7, V8: check_correctness.py

def test_v7_v8_check_correctness(data_dir, tmp_path):
    out = tmp_path / "cc"
    model_flags = [a for a in TINY_MODEL if a not in ("--no-compile", "--precision", "fp32")]
    cmd = [sys.executable, str(REPO / "scripts" / "check_correctness.py"), "--optimizers", "klsoap", "--lrs", "1e-3",
           "--k", "6", "--global-batch", "4", "--micro-batch", "4", "--out-dir", str(out), "--no-wandb",
           "--experiment", "exp00", "--wandb-group", "exp00-check-klsoap", "--data-dir", str(data_dir),
           "--ledger-dir", str(tmp_path / "ledger"), "--eval-seqs", "4", *model_flags]
    env = dict(os.environ, TORCH_COMPILE_DISABLE="1")  # eager kl_opt.py in the train.py subprocesses too
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path, env=env)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    row = json.loads((out / "correctness_summary.json").read_text())["results"][0]
    assert row["optimizer"] == "klsoap" and row["passed"] is True
    assert row["resume_ok"] and row["resume_diff"] == 0.0  # V7: weights and full state identical after resume
    assert row["accum_ok"] and row["step_counters"] == [11]  # V8: 2k = 12 batches, first update skipped


# ----------------------------------------------------------------------------- T9-T13

@pytest.fixture
def take_calls(monkeypatch):
    calls = []
    orig = T.TokenStream.take

    def take(self, n):
        calls.append(n)
        return orig(self, n)

    monkeypatch.setattr(T.TokenStream, "take", take)
    return calls


def test_t9_guards(data_dir, tmp_path, take_calls, monkeypatch):
    monkeypatch.setattr(T, "KL_OPT_FILE", tmp_path / "missing" / "kl_opt.py")
    with pytest.raises(RuntimeError, match="missing; fetch it with: python scripts/fetch_kl_opt.py"):
        run(data_dir, tmp_path, "--run-id", "m")
    changed = tmp_path / "kl_opt.py"
    changed.write_bytes((REPO / "third_party" / "kl_opt.py").read_bytes() + b"\n# edited\n")
    monkeypatch.setattr(T, "KL_OPT_FILE", changed)
    with pytest.raises(RuntimeError, match="does not match the pinned commit a02e622"):
        run(data_dir, tmp_path, "--run-id", "c")
    assert take_calls == []
    assert not (tmp_path / "ledger" / "m.json").exists() and not (tmp_path / "ledger" / "c.json").exists()


@pytest.fixture(scope="module")
def base_module(tmp_path_factory):
    root = tmp_path_factory.mktemp("base")
    src = subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:scripts/train.py"], text=True)
    (root / "scripts").mkdir()
    (root / "scripts" / "train_base.py").write_text(src)
    (root / "third_party").mkdir()
    shutil.copy(REPO / "third_party" / "soap.py", root / "third_party" / "soap.py")
    return load_module(root / "scripts" / "train_base.py", "train_base")


def capture_losses(module, monkeypatch):
    losses = []
    orig = module.GPT.forward

    def forward(self, idx, targets):
        out = orig(self, idx, targets)
        if torch.is_grad_enabled():
            losses.append(out.item())
        return out

    monkeypatch.setattr(module.GPT, "forward", forward)
    return losses


@pytest.mark.parametrize("optimizer", ["adamw", "soap", "muon"])
def test_t10_other_methods_unchanged(data_dir, tmp_path, base_module, monkeypatch, optimizer):
    monkeypatch.setattr(base_module, "git_commit", lambda: "base")  # the base copy lives outside the repository
    common = argv(data_dir, tmp_path, "--save-final", "--log-every", "1", optimizer=optimizer, steps="5")
    old_losses = capture_losses(base_module, monkeypatch)
    base_module.train(base_module.parse_args(common + ["--run-id", "old"]))
    new_losses = capture_losses(T, monkeypatch)
    # Spec 0-7: the Muon aux LR is --lr x --aux-lr-ratio; 1e-3 x 0.3 == 3e-4 (the base's fixed aux LR) exactly.
    aux = ["--aux-lr-ratio", "0.3"] if optimizer == "muon" else []
    T.train(T.parse_args(common + ["--run-id", "new", *aux]))
    assert len(old_losses) == 10 and old_losses == new_losses
    load = lambda r: torch.load(tmp_path / "ckpt" / r / "final.pt", map_location="cpu", weights_only=False)
    a, b = load("old"), load("new")
    assert_same(a["model"], b["model"])
    assert_same(a["optimizer"], b["optimizer"])


def fetch(*args):
    return subprocess.run([sys.executable, str(REPO / "scripts" / "fetch_kl_opt.py"), *args], capture_output=True,
                          text=True)


def test_t11_fetch_script(tmp_path):
    fake = tmp_path / "fake_kl_opt.py"
    fake.write_bytes(b"# a fake kl_opt.py\n")
    good = hashlib.sha256(fake.read_bytes()).hexdigest()
    res = fetch("--url", fake.as_uri(), "--sha256", good, "--out", str(tmp_path / "ok.py"))
    assert res.returncode == 0 and (tmp_path / "ok.py").read_bytes() == fake.read_bytes()
    assert f"sha256:  {good}" in res.stdout and fake.as_uri() in res.stdout
    res = fetch("--url", fake.as_uri(), "--sha256", "0" * 64, "--out", str(tmp_path / "bad.py"))
    assert res.returncode == 1 and "mismatch" in res.stderr
    assert not (tmp_path / "bad.py").exists() and not (tmp_path / "bad.py.tmp").exists()
    res = fetch("--from-json", "--out", str(tmp_path / "json.py"))
    assert res.returncode == 0, res.stderr
    assert hashlib.sha256((tmp_path / "json.py").read_bytes()).hexdigest() == T.KL_SHA256
    assert (tmp_path / "json.py").read_bytes() == (REPO / "third_party" / "kl_opt.py").read_bytes()
    assert "commit:  a02e6221556301cf84f9607c73f327910afb2b95" in res.stdout


def test_t12_clamp_fraction_unit():
    def vec(n, capped):
        cap = max(10, min(n, 4000))
        v = torch.full((n,), 2.0)
        v[:capped] = cap
        return v
    states = [dict(eigen_sqrt_inv=[vec(384, 5), vec(1024, 0)]), dict(eigen_sqrt_inv=[vec(1152, 7), vec(5, 2)]),
              dict(eigen_sqrt_inv=[vec(5000, 3)]), dict()]  # caps 384, 1024, 1152, 10, 4000; one state not built yet
    got = T.klsoap_clamp_fraction(states)
    assert float(got) == (5 + 0 + 7 + 2 + 3) / (384 + 1024 + 1152 + 5 + 5000)
    assert T.klsoap_clamp_fraction([dict(), dict(Q=None)]) is None


@pytest.fixture
def fake_wandb(monkeypatch):
    runs = []

    class FakeRun:
        def __init__(self, **kwargs):
            self.init_kwargs, self.logs, self.summary, self.url = kwargs, [], {}, "fake://run"

        def log(self, data, step=None):
            self.logs.append((step, dict(data)))

        def save(self, *a, **k):
            pass

        def finish(self, exit_code=None):
            pass

        def by_step(self):
            merged = {}
            for step, data in self.logs:
                merged.setdefault(step, {}).update(data)
            return merged

    def init(**kwargs):
        runs.append(FakeRun(**kwargs))
        return runs[-1]

    module = types.SimpleNamespace(init=init, Table=lambda columns, data: ("table", columns, data), runs=runs)
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


@pytest.fixture
def hooks(monkeypatch):
    """Callbacks after opt.step(): post(opt, named)."""
    h = dict(post=[])
    orig = T.build_optimizer

    def build(model, args):
        opt, routing = orig(model, args)
        named = list(model.named_parameters())
        h.update(opt=opt, named=named)
        step = opt.step

        def wrapped():
            step()
            for f in h["post"]:
                f(opt, named)

        opt.step = wrapped
        return opt, routing

    monkeypatch.setattr(T, "build_optimizer", build)
    return h


def test_t12_clamp_fraction_logged(data_dir, tmp_path, fake_wandb, hooks):
    """Capped entries are written into the state after each step; the logged fraction counts exactly those."""
    expected = []

    def cap_some(opt, named):
        kl = opt.parts[0]
        capped = total = 0
        for p in (p for g in kl.param_groups for p in g["params"]):
            for v in kl.state[p]["eigen_sqrt_inv"]:
                v[:3] = max(10, min(v.numel(), 4000))
                capped += int((v == max(10, min(v.numel(), 4000))).sum())
                total += v.numel()
        expected.append(capped / total)

    hooks["post"].append(cap_some)
    record = run(data_dir, tmp_path, "--log-every", "1", "--diag-every", "1", "--run-id", "c", wandb=True)
    logged = fake_wandb.runs[0].by_step()
    for u, fraction in enumerate(expected, start=1):
        assert logged[u]["klsoap/clamp_fraction/mean"] == pytest.approx(fraction, rel=1e-12)
        assert logged[u]["klsoap/clamp_fraction/max"] == pytest.approx(fraction, rel=1e-12)
    assert record["klsoap_clamp_fraction_mean"] == pytest.approx(sum(expected) / len(expected), rel=1e-12)
    hooks["post"].clear()
    assert run(data_dir, tmp_path, "--run-id", "a", optimizer="adamw")["klsoap_clamp_fraction_mean"] is None


def test_t13_diagnostics(data_dir, tmp_path, fake_wandb, hooks):
    direct = []

    def moments(opt, named):
        norms = {c: [0.0, 0.0] for c in CATEGORIES}
        for n, p in named:
            s = opt.state[p]
            norms[category(n, p)][0] += float(s["exp_avg"].double().square().sum())
            norms[category(n, p)][1] += float(s["exp_avg_sq"].double().sum())
        direct.append({c: (math.sqrt(m), math.sqrt(v)) for c, (m, v) in norms.items()})

    hooks["post"].append(moments)
    record = run(data_dir, tmp_path, "--log-every", "2", "--diag-every", "1", "--run-id", "d", ot=OT_S20, steps=None,
                 wandb=True)
    assert record["decay_order"] == "after the update"
    assert record["skipped_updates"] == dict(method="klsoap", updates=[1])
    lr_wd = 1e-3 * 0.1
    xs = [0.0] + [lr_wd * T.lr_multiplier(u, 2, 20, 0, None) for u in range(2, 21)]  # u = 1 skipped on both sides
    for c in CATEGORIES:
        assert record["decay_totals"][c]["sum_lr_wd"] == pytest.approx(sum(xs), rel=1e-12)
    fake = fake_wandb.runs[0]
    cfg = fake.init_kwargs["config"]["optimizer_config"]
    assert cfg["bias_correction"] == dict(klsoap=False, soap=True)
    assert cfg["defaults_source"].startswith("kl_opt.py at a02e622")
    assert cfg["klsoap_settings"]["cast_dtype"] == "torch.float32" and cfg["klsoap_settings"]["using_klsoap"] is True
    assert (cfg["beta1"], cfg["beta2"], cfg["weight_decay"]) == (0.9, 0.98, 0.1)
    logged = fake.by_step()
    assert all(f"diag/{c}/delta_norm/mean" in logged[2] for c in CATEGORIES)
    moment_steps = [u for u in sorted(logged) if "moment/blocks_2d/m_norm" in logged[u]]
    assert moment_steps == list(range(1, 21))  # S = 20: the token points fall on every step
    for u in moment_steps:
        for c in CATEGORIES:  # blocks_2d from the KL-SOAP side, embedding and norm from the SOAP side
            m, v = direct[u - 1][c]
            got = logged[u]
            assert got[f"moment/{c}/skipped"] == 0
            assert got[f"moment/{c}/m_norm"] == pytest.approx(m, rel=1e-5, abs=1e-12)
            assert got[f"moment/{c}/v_norm"] == pytest.approx(v, rel=1e-5, abs=1e-12)


# ----------------------------------------------------------------------------- T15, T16 (added after review)

def test_t15_refresh_records(data_dir, tmp_path, monkeypatch, hooks):
    marks = []
    orig = T.soap_refreshed

    def refreshed(opt):
        marks.append(orig(opt))
        return marks[-1]

    monkeypatch.setattr(T, "soap_refreshed", refreshed)
    soap_steps = []
    hooks["post"].append(lambda opt, named: soap_steps.append(
        {int(s["step"]) for s in opt.parts[1].state.values()}))
    record = run(data_dir, tmp_path, "--measure-skip", "0", "--run-id", "r", steps="23")
    assert len(marks) == 23
    assert [u for u, m in enumerate(marks, start=1) if m] == [11, 21]  # KL-SOAP state step 10 and 20
    # The SOAP side reaches state step 10 and 20 at the same updates, so it refreshes there too.
    assert [u for u, s in enumerate(soap_steps, start=1) if s and min(s) % 10 == 0 and min(s) > 0] == [11, 21]
    stats = record["throughput"]
    assert stats["soap_refresh_count"] == 2
    assert stats["soap_refresh_opt_step_median_s"] is not None and stats["opt_step_median_s"] is not None


@pytest.mark.parametrize("value", ["1", None])
def test_t16_compile_state_in_env(data_dir, tmp_path, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    else:
        monkeypatch.setenv("TORCH_COMPILE_DISABLE", value)
    record = run(data_dir, tmp_path, "--run-id", "e", optimizer="adamw", steps="1")
    assert record["env"]["TORCH_COMPILE_DISABLE"] == value
    on_disk = json.loads((tmp_path / "ledger" / "e.json").read_text())
    assert on_disk["env"]["TORCH_COMPILE_DISABLE"] == value


def test_t17_soap_refresh_records(data_dir, tmp_path, monkeypatch):
    # The same timing records for a SOAP run, which no earlier test covered (mutation R5).
    marks = []
    orig = T.soap_refreshed

    def refreshed(opt):
        marks.append(orig(opt))
        return marks[-1]

    monkeypatch.setattr(T, "soap_refreshed", refreshed)
    record = run(data_dir, tmp_path, "--measure-skip", "0", "--run-id", "s", optimizer="soap", steps="23")
    assert len(marks) == 23
    assert [u for u, m in enumerate(marks, start=1) if m] == [11, 21]  # SOAP state step 10 and 20
    stats = record["throughput"]
    assert stats["soap_refresh_count"] == 2
    assert stats["soap_refresh_opt_step_median_s"] is not None and stats["opt_step_median_s"] is not None
