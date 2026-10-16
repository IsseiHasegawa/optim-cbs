"""Tests for spec 0-4 (specs/exp00/0-4_clipping_decay_diagnostics.md sec. 4): optimizer defaults with sources,
gradient clipping, weight-decay totals, per-step diagnostics and moment norms.

CPU only, no network. W&B is replaced by a stand-in module that keeps what the run logs. T12 (the spec 0-1 to 0-3
tests still pass) is the full `pytest tests` run.
"""
import importlib.util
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
BASE_COMMIT = "318747f"  # main before spec 0-4
SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
CATEGORIES = ("blocks_2d", "embedding", "norm")
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_module(REPO / "scripts" / "train.py", "train")


@pytest.fixture(autouse=True)
def outside_slurm(monkeypatch):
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


def argv(data_dir, tmp, *extra, optimizer="adamw", lr="1e-3", role="test", ot="0", steps="6", wandb=False):
    a = ["--experiment", "exp02", "--wandb-group", "exp02-t", "--role", role, "--seed", "7", "--seed-role", "test",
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


# ----------------------------------------------------------------------------- stand-ins and hooks

class FakeRun:
    def __init__(self, **kwargs):
        self.init_kwargs, self.logs, self.saves, self.events = kwargs, [], [], []
        self.summary, self.url = {}, "fake://run"

    def log(self, data, step=None):
        self.logs.append((step, dict(data)))
        self.events.append("log")

    def save(self, path, base_path=None, policy=None):
        self.saves.append(dict(path=path, base_path=base_path, policy=policy))
        self.events.append("save")

    def finish(self, exit_code=None):
        self.events.append("finish")

    def by_step(self):
        merged = {}
        for step, data in self.logs:
            merged.setdefault(step, {}).update(data)
        return merged


@pytest.fixture
def fake_wandb(monkeypatch):
    runs = []

    def init(**kwargs):
        runs.append(FakeRun(**kwargs))
        return runs[-1]

    module = types.SimpleNamespace(init=init, Table=lambda columns, data: ("table", columns, data), runs=runs)
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


@pytest.fixture
def hooks(monkeypatch):
    """Callbacks around opt.step(): pre(opt, named) and post(opt, named), with named = model.named_parameters()."""
    h = dict(pre=[], post=[])
    orig = T.build_optimizer

    def build(model, args):
        opt, routing = orig(model, args)
        named = list(model.named_parameters())
        h.update(opt=opt, named=named)
        step = opt.step

        def wrapped(*a, **k):
            for f in h["pre"]:
                f(opt, named)
            out = step(*a, **k)
            for f in h["post"]:
                f(opt, named)
            return out

        opt.step = wrapped
        return opt, routing

    monkeypatch.setattr(T, "build_optimizer", build)
    return h


def group_of(opt):
    return {id(p): g for g in opt.param_groups for p in g["params"]}


def norms_by_category(tensors):
    """{category: Euclidean norm} in float64 for {name: (param, tensor)}."""
    sq = {c: 0.0 for c in CATEGORIES}
    for name, (p, t) in tensors.items():
        sq[category(name, p)] += float(t.double().square().sum())
    return {c: math.sqrt(v) for c, v in sq.items()}


# ----------------------------------------------------------------------------- T1, T2: computation unchanged

@pytest.fixture(scope="module")
def base_module(tmp_path_factory):
    root = tmp_path_factory.mktemp("base")
    src = subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:scripts/train.py"], text=True)
    (root / "scripts").mkdir()
    (root / "scripts" / "train_base.py").write_text(src)
    (root / "third_party").mkdir()
    shutil.copy(REPO / "third_party" / "soap.py", root / "third_party" / "soap.py")  # the base checks its hash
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


def final_state(tmp, run_id):
    ckpt = torch.load(tmp / "ckpt" / run_id / "final.pt", map_location="cpu", weights_only=False)
    return ckpt["model"], ckpt["optimizer"]


@pytest.mark.parametrize("optimizer, extra", [("adamw", ()), ("muon", ()), ("soap", ("--weight-decay", "0.01"))])
def test_t1_unchanged_computation(data_dir, tmp_path, base_module, monkeypatch, optimizer, extra):
    monkeypatch.setattr(base_module, "git_commit", lambda: "base")  # the base copy lives outside the repository
    # OT = 0 with --log-every 1: the moment norms are read at every step, so every diagnostic runs.
    common = argv(data_dir, tmp_path, "--save-final", "--log-every", "1", *extra, optimizer=optimizer, steps="5")
    old_losses = capture_losses(base_module, monkeypatch)
    base_module.train(base_module.parse_args(common + ["--run-id", "old"]))
    new_losses = capture_losses(T, monkeypatch)
    # Spec 0-7: the Muon aux LR is --lr x --aux-lr-ratio; 1e-3 x 0.3 == 3e-4 (the base's fixed aux LR) exactly.
    aux = ["--aux-lr-ratio", "0.3"] if optimizer == "muon" else []
    record = T.train(T.parse_args(common + ["--run-id", "new", "--diag-every", "1", *aux]))
    assert record["clip_norm"] is None and record["clipping"] is False and record["diag_every"] == 1
    assert len(old_losses) == 10 and old_losses == new_losses
    assert_same(final_state(tmp_path, "old"), final_state(tmp_path, "new"))


@pytest.mark.parametrize("optimizer", ["adamw", "muon", "soap"])
def test_t2_diagnostics_read_only(data_dir, tmp_path, fake_wandb, monkeypatch, optimizer):
    results = {}
    for k in ("1", "2", "0"):
        losses = capture_losses(T, monkeypatch)
        T.train(T.parse_args(argv(data_dir, tmp_path, "--save-final", "--log-every", "1", "--diag-every", k,
                                  "--run-id", f"k{k}", optimizer=optimizer, steps="5", wandb=True)))
        results[k] = (list(losses), final_state(tmp_path, f"k{k}"))
    assert results["1"][0] == results["2"][0] == results["0"][0]
    assert_same(results["1"][1], results["2"][1])
    assert_same(results["1"][1], results["0"][1])
    logged = fake_wandb.runs[0].by_step()
    assert "diag/blocks_2d/delta_norm/mean" in logged[1]  # the diagnostics did run with K = 1


# ----------------------------------------------------------------------------- T3: SOAP default

def test_t3_soap_default(data_dir, tmp_path, fake_wandb, hooks):
    args = T.parse_args(argv(data_dir, tmp_path, optimizer="soap", steps="2", wandb=True))
    assert args.weight_decay == 0.1
    cfg = T.optimizer_config(args)
    assert cfg["weight_decay"] == 0.1 and "weight_decay" in cfg["defaults_used"]
    assert cfg["defaults_source"] == 'SOAP paper arXiv 2409.11321v2 App. A (beta1, decay "following Wortsman et al.")'
    T.train(args)
    assert {g["weight_decay"] for g in hooks["opt"].param_groups} == {0.1}
    assert fake_wandb.runs[0].init_kwargs["config"]["optimizer_config"] == cfg
    explicit = T.optimizer_config(T.parse_args(argv(data_dir, tmp_path, "--weight-decay", "0.01", optimizer="soap")))
    assert "weight_decay" not in explicit["defaults_used"]
    assert T.sha256_json(explicit) != T.sha256_json(cfg)


# ----------------------------------------------------------------------------- T4, T5: clipping and the norms file

@pytest.fixture
def preclip_norms(monkeypatch):
    """Pre-clip global gradient norm of every step, computed directly in float64."""
    norms = []
    orig = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm, *a, **k):
        params = list(params)
        norms.append(math.sqrt(sum(float(p.grad.double().square().sum()) for p in params)))
        return orig(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    return norms


def test_t4_clipping(data_dir, tmp_path, fake_wandb, hooks, preclip_norms):
    threshold = 1e-4
    applied = []
    hooks["pre"].append(lambda opt, named: applied.append(
        math.sqrt(sum(float(p.grad.double().square().sum()) for _, p in named))))
    record = run(data_dir, tmp_path, "--clip-norm", str(threshold), "--log-every", "3", "--run-id", "clip", wandb=True)
    assert min(preclip_norms) > threshold  # the threshold is below every step's norm
    assert record["clip_norm"] == threshold and record["clipping"] is True
    assert record["clip_count"] == 6 and record["clip_rate"] == 1.0
    # torch scales by threshold / (norm + 1e-6), so the applied norm is threshold * norm / (norm + 1e-6).
    assert all(rel(a, threshold) <= 1e-6 / min(preclip_norms) + 1e-9 for a in applied)
    logged = fake_wandb.runs[0].by_step()
    assert logged[1]["clip/rate"] == 1.0 and logged[6]["clip/rate"] == 1.0

    preclip_norms.clear()
    applied.clear()
    free = run(data_dir, tmp_path, "--log-every", "3", "--run-id", "free", wandb=True)
    assert free["clip_count"] == 0 and free["clip_rate"] == 0.0
    assert all(rel(a, n) <= 1e-12 for a, n in zip(applied, preclip_norms))
    assert fake_wandb.runs[1].by_step()[6]["clip/rate"] == 0.0


@pytest.mark.parametrize("clip", ["inf", "1e-4"])
def test_t5_grad_norms_file(data_dir, tmp_path, preclip_norms, clip):
    record = run(data_dir, tmp_path, "--clip-norm", clip, "--run-id", "g")
    saved = np.load(record["grad_norms_path"])
    assert Path(record["grad_norms_path"]) == tmp_path / "ckpt" / "g" / "grad_norms.npy"
    assert saved.dtype == np.float32 and len(saved) == 6 == len(preclip_norms)
    assert all(rel(float(s), n) <= 1e-6 for s, n in zip(saved, preclip_norms))


def test_t5_grad_norms_at_checkpoint(data_dir, tmp_path):
    record = run(data_dir, tmp_path, "--save-every", "4", "--run-id", "c")
    assert len(np.load(record["grad_norms_path"])) == 6
    # The file is also written at each save; the save at step 4 left 4 values before the end overwrote it.
    snapshots = []
    orig = T.Diagnostics.save_grad_norms

    def save(self, path, step):
        out = orig(self, path, step)
        snapshots.append(len(np.load(path)))
        return out

    T.Diagnostics.save_grad_norms = save
    try:
        run(data_dir, tmp_path, "--save-every", "4", "--run-id", "c2")
    finally:
        T.Diagnostics.save_grad_norms = orig
    assert snapshots == [4, 6]


# ----------------------------------------------------------------------------- T6, T7: per-step diagnostics

def brute_force(hooks, soap=False):
    """Per step and category, the quantities of sec. 3.4.1 computed directly in float64 (one .item() each)."""
    steps = []
    before = {}

    def pre(opt, named):
        groups = group_of(opt)
        first_soap_step = soap and not any("Q" in s for s in opt.state.values())
        before["theta"] = {n: (p, p.detach().double().clone()) for n, p in named}
        before["x"] = {category(n, p): 0.0 if first_soap_step else groups[id(p)]["lr"] * groups[id(p)]["weight_decay"]
                       for n, p in named}

    def post(opt, named):
        theta, x = before["theta"], before["x"]
        delta = {n: (p, p.detach().double() - t) for n, (p, t) in theta.items()}
        driven = {n: (p, p.detach().double() - t + x[category(n, p)] * t) for n, (p, t) in theta.items()}
        pn = norms_by_category(theta)
        steps.append({c: dict(delta_norm=norms_by_category(delta)[c], param_norm=pn[c], decay_norm=x[c] * pn[c],
                              grad_driven_norm=norms_by_category(driven)[c]) for c in CATEGORIES})

    hooks["pre"].append(pre)
    hooks["post"].append(post)
    return steps


# Per-tensor norms are float32 (sec. 3.5.7), so the diagnostics are checked to 1e-5 relative.
TOL = 1e-5


@pytest.mark.parametrize("every", [1, 2])
def test_t6_per_step_diagnostics(data_dir, tmp_path, fake_wandb, hooks, every):
    steps = brute_force(hooks)
    # lr 1e-2: every category's weights move by >= 1e-3 relative per step (checked below), so using theta(t+1)
    # where theta(t) belongs would exceed the 1e-5 tolerance.
    run(data_dir, tmp_path, "--log-every", "3", "--diag-every", str(every), "--run-id", "d", lr="1e-2", steps="7",
        wandb=True)
    assert all(s[c]["delta_norm"] >= 1e-3 * s[c]["param_norm"] for s in steps for c in CATEGORIES)
    logged = fake_wandb.runs[0].by_step()
    log_points = [1, 3, 6]
    start = 0
    for point in log_points:
        computed = [u for u in range(start + 1, point + 1) if u % every == 0]
        for c in CATEGORIES:
            for q in T.DIAG_QUANTITIES:
                key = f"diag/{c}/{q}"
                if not computed:
                    assert f"{key}/mean" not in logged[point]
                    continue
                values = [steps[u - 1][c][q] for u in computed]
                assert rel(logged[point][f"{key}/mean"], sum(values) / len(values)) <= TOL, (point, key)
                assert rel(logged[point][f"{key}/max"], max(values)) <= TOL, (point, key)
        start = point
    assert all("diag/norm/delta_norm/mean" not in logged.get(u, {}) for u in (2, 4, 5, 7))  # not log points


def test_t6_soap_first_update(data_dir, tmp_path, fake_wandb, hooks):
    # SOAP's first step changes no parameter and applies no decay (sec. 3.3.4): every quantity but ||theta|| is 0.
    steps = brute_force(hooks, soap=True)
    run(data_dir, tmp_path, "--log-every", "1", "--diag-every", "1", "--run-id", "s", optimizer="soap", steps="3",
        wandb=True)
    first = fake_wandb.runs[0].by_step()[1]
    for c in CATEGORIES:
        assert first[f"diag/{c}/delta_norm/mean"] == 0.0
        assert first[f"diag/{c}/decay_norm/mean"] == 0.0
        assert first[f"diag/{c}/grad_driven_norm/mean"] == 0.0
        assert first[f"diag/{c}/param_norm/mean"] > 0
    second = fake_wandb.runs[0].by_step()[2]
    for c in CATEGORIES:
        for q in T.DIAG_QUANTITIES:
            assert rel(second[f"diag/{c}/{q}/mean"], steps[1][c][q]) <= TOL


def test_t7_adamw_decay_split(data_dir, tmp_path, fake_wandb, hooks):
    expected = []

    def post(opt, named):
        groups = group_of(opt)
        lr_update = {}
        for n, p in named:
            s, g = opt.state[p], groups[id(p)]
            beta1, beta2 = g["betas"]
            t = float(s["step"])
            m, v = s["exp_avg"].double(), s["exp_avg_sq"].double()
            update = (m / (1 - beta1 ** t)) / (v.sqrt() / math.sqrt(1 - beta2 ** t) + g["eps"])
            lr_update[n] = (p, g["lr"] * update)
        expected.append(norms_by_category(lr_update))

    hooks["post"].append(post)
    # lr 1e-2: the update is large next to the float32 rounding of the weights.
    run(data_dir, tmp_path, "--log-every", "1", "--diag-every", "1", "--run-id", "a", lr="1e-2", wandb=True)
    logged = fake_wandb.runs[0].by_step()
    for u, exp in enumerate(expected, start=1):
        for c in CATEGORIES:
            assert rel(logged[u][f"diag/{c}/grad_driven_norm/mean"], exp[c]) <= TOL, (u, c)


# ----------------------------------------------------------------------------- T8: decay totals

def expected_totals(lr_wd, n, W, S, K, m, skipped=()):
    totals = {}
    for c, (lr, wd) in lr_wd.items():
        xs = [0.0 if u in skipped else lr * T.lr_multiplier(u, W, S, K, m) * wd for u in range(1, n + 1)]
        totals[c] = dict(sum_lr_wd=sum(xs), shrink=math.prod(1 - x for x in xs))
    return totals


def assert_totals(got, want):
    for c in CATEGORIES:
        for k in ("sum_lr_wd", "shrink"):
            assert rel(got[c][k], want[c][k]) <= 1e-12 if want[c][k] else got[c][k] == 0.0, (c, k)


def test_t8_decay_totals_constant(data_dir, tmp_path):
    # Closed form for a constant LR: sum = n lr wd, shrink = (1 - lr wd)^n.
    record = run(data_dir, tmp_path, "--warmup-steps", "0", "--run-id", "c", steps="9")
    lr, wd = 1e-3, 0.1
    totals = record["decay_totals"]
    for c in ("blocks_2d", "embedding"):
        assert rel(totals[c]["sum_lr_wd"], 9 * lr * wd) <= 1e-12
        assert rel(totals[c]["shrink"], (1 - lr * wd) ** 9) <= 1e-12
    assert totals["norm"] == dict(sum_lr_wd=0.0, shrink=1.0)  # AdamW does not decay 1-D gains


@pytest.mark.parametrize("optimizer, lr_wd, skipped", [
    ("adamw", dict(blocks_2d=(1e-3, 0.1), embedding=(1e-3, 0.1), norm=(1e-3, 0.0)), ()),
    ("soap", dict(blocks_2d=(1e-3, 0.1), embedding=(1e-3, 0.1), norm=(1e-3, 0.1)), (1,)),
    # aux AdamW LR = --lr x 0.015 since spec 0-7 (was the fixed 3e-4)
    ("muon", dict(blocks_2d=(1e-3, 0.01), embedding=(1e-3 * 0.015, 0.01), norm=(1e-3 * 0.015, 0.01)), ()),
])
def test_t8_decay_totals_schedule(data_dir, tmp_path, fake_wandb, optimizer, lr_wd, skipped):
    # OT 0.0035 gives S = 20 for the tiny model; warmup 2, decay over the last half to 0.1.
    schedule = ("--decay-frac", "0.5", "--final-lr-frac", "0.1", "--log-every", "5")
    record = run(data_dir, tmp_path, *schedule, "--run-id", "s", optimizer=optimizer, ot="0.0035", steps=None,
                 wandb=True)
    assert record["horizon_steps"] == 20 and record["grad_norms_first_step"] == 1
    assert_totals(record["decay_totals"], expected_totals(lr_wd, 20, 2, 20, 10, 0.1, skipped))
    assert record["skipped_updates"] == dict(method=optimizer, updates=list(skipped))
    assert record["decay_order"] == ("after the update" if optimizer == "soap" else "before the update")
    logged = fake_wandb.runs[0].by_step()
    partial = expected_totals(lr_wd, 10, 2, 20, 10, 0.1, skipped)
    assert_totals({c: dict(sum_lr_wd=logged[10][f"decay/{c}/sum_lr_wd"], shrink=logged[10][f"decay/{c}/shrink"])
                   for c in CATEGORIES}, partial)


def test_t8_decay_totals_after_resume(data_dir, tmp_path):
    schedule = ("--decay-frac", "0.5", "--final-lr-frac", "0.1")
    run(data_dir, tmp_path, *schedule, "--save-final", "--run-id", "part", ot="0.0035", steps="8")
    record = run(data_dir, tmp_path, *schedule, "--resume", str(tmp_path / "ckpt" / "part" / "final.pt"),
                 "--run-id", "rest", ot="0.0035", steps=None)
    lr_wd = dict(blocks_2d=(1e-3, 0.1), embedding=(1e-3, 0.1), norm=(1e-3, 0.0))
    assert_totals(record["decay_totals"], expected_totals(lr_wd, 20, 2, 20, 10, 0.1))  # from u = 1, not from 9
    assert len(np.load(record["grad_norms_path"])) == 12 and record["grad_norms_first_step"] == 9  # this run only


# ----------------------------------------------------------------------------- T9, T10: moment norms

MOMENT_KEYS = dict(adamw=("exp_avg", "exp_avg_sq"), soap=("exp_avg", "exp_avg_sq"))


def direct_moments(hooks, optimizer):
    """Per step: ||g|| before opt.step() and ||m||, sqrt(sum v) after it, by category, read directly."""
    steps = []
    pending = {}

    def pre(opt, named):
        pending["g"] = norms_by_category({n: (p, p.grad) for n, p in named})

    def post(opt, named):
        groups = group_of(opt)
        ms, vs = {}, {c: 0.0 for c in CATEGORIES}
        has_v = {c: False for c in CATEGORIES}
        for n, p in named:
            muon_group = optimizer == "muon" and groups[id(p)]["use_muon"]
            m_key, v_key = ("momentum_buffer", None) if muon_group else ("exp_avg", "exp_avg_sq")
            ms[n] = (p, opt.state[p][m_key])
            if v_key:
                vs[category(n, p)] += float(opt.state[p][v_key].double().sum())
                has_v[category(n, p)] = True
        steps.append(dict(g=pending["g"], m=norms_by_category(ms),
                          v={c: math.sqrt(vs[c]) if has_v[c] else None for c in CATEGORIES}))

    hooks["pre"].append(pre)
    hooks["post"].append(post)
    return steps


@pytest.mark.parametrize("optimizer", ["adamw", "soap", "muon"])
def test_t9_moment_norms(data_dir, tmp_path, fake_wandb, hooks, optimizer):
    steps = direct_moments(hooks, optimizer)
    run(data_dir, tmp_path, "--log-every", "2", "--run-id", "m", optimizer=optimizer, wandb=True)
    logged = fake_wandb.runs[0].by_step()
    points = [1, 2, 4, 6]  # OT = 0: the log points
    assert [u for u in logged if "moment/norm/m_norm" in logged[u]] == points
    for u in points:
        d, got = steps[u - 1], logged[u]
        assert got["tokens"] == u * 4 * SEQ_LEN
        for c in CATEGORIES:
            assert got[f"moment/{c}/skipped"] == 0
            assert rel(got[f"moment/{c}/g_norm"], d["g"][c]) <= TOL
            if d["m"][c] == 0:  # SOAP's first step: the moments were just created as zeros
                assert optimizer == "soap" and u == 1 and got[f"moment/{c}/m_norm"] == 0.0
                assert f"moment/{c}/m_over_g" in got and got[f"moment/{c}/m_over_g"] == 0.0
            else:
                assert rel(got[f"moment/{c}/m_norm"], d["m"][c]) <= TOL
                assert rel(got[f"moment/{c}/m_over_g"], d["m"][c] / d["g"][c]) <= TOL
            if d["v"][c] is None:  # Muon's hidden weights keep no second moment
                assert optimizer == "muon" and c == "blocks_2d" and f"moment/{c}/v_norm" not in got
            elif d["v"][c] == 0:
                assert got[f"moment/{c}/v_norm"] == 0.0
            else:
                assert rel(got[f"moment/{c}/v_norm"], d["v"][c]) <= TOL


def test_t9_muon_gradient_taken_before_step(data_dir, tmp_path, fake_wandb, hooks):
    after = []
    hooks["post"].append(lambda opt, named: after.append(
        norms_by_category({n: (p, p.grad) for n, p in named})["blocks_2d"]))
    steps = direct_moments(hooks, "muon")
    run(data_dir, tmp_path, "--log-every", "1", "--run-id", "mu", optimizer="muon", steps="3", wandb=True)
    logged = fake_wandb.runs[0].by_step()
    for u in (1, 2, 3):
        assert rel(logged[u]["moment/blocks_2d/g_norm"], steps[u - 1]["g"]["blocks_2d"]) <= TOL
        assert rel(after[u - 1], steps[u - 1]["g"]["blocks_2d"]) > 1e-3  # Muon did overwrite p.grad


def test_t9_unplanned_save_has_no_gradient_norm(data_dir, tmp_path, fake_wandb):
    # A GPU-hour cap stop saves at a step that was not planned: m and v are recorded, ||g|| is not.
    record = run(data_dir, tmp_path, "--cap-gpu-hours", "1e-12", "--log-every", "100", "--run-id", "cap",
                 ot="0.1729", wandb=True)
    assert record["status"] == "stopped_cap" and record["throughput"]["steps_done"] == 1
    got = fake_wandb.runs[0].by_step()[1]
    assert got["moment/blocks_2d/m_norm"] > 0 and got["moment/blocks_2d/v_norm"] > 0
    assert "moment/blocks_2d/g_norm" not in got and "moment/blocks_2d/m_over_g" not in got
    assert got["moment/g_missing"] == "unplanned save"


def expected_token_steps(S, n_points=200):
    """For each k, the first step s whose cumulative tokens s B L reach k S B L / n_points: 200 s >= k S."""
    return sorted({next(s for s in range(1, S + 1) if n_points * s >= k * S) for k in range(1, n_points + 1)})


def test_t10_token_points(data_dir, tmp_path, fake_wandb):
    for S in (1000, 1001, 20, 326_768 // 1000):
        assert T.token_point_steps(S * 64, 64) == expected_token_steps(S)
    assert T.token_point_steps(1000 * 64, 64)[-1] == 1000  # k = 200 lands on the last step of the horizon
    # OT 0.1729 gives S = 1001; points at steps 6, 11, 16, 21, ...; saves every 7 steps add 7, 14, 21.
    record = run(data_dir, tmp_path, "--save-every", "7", "--log-every", "100", "--run-id", "tp", ot="0.1729",
                 steps="23", wandb=True)
    assert record["horizon_steps"] == 1001
    logged = fake_wandb.runs[0].by_step()
    written = [u for u in sorted(logged) if "moment/norm/m_norm" in logged[u]]
    tokens = [s for s in expected_token_steps(1001) if s <= 23]
    assert tokens == [6, 11, 16, 21]
    assert written == sorted(set(tokens) | {7, 14, 21})
    assert all(logged[u]["tokens"] == u * 4 * SEQ_LEN and "moment/norm/g_norm" in logged[u] for u in written)
    assert [(logged[u]["moment/k_first"], logged[u]["moment/k_last"]) for u in tokens] == [(1, 1), (2, 2), (3, 3),
                                                                                           (4, 4)]
    assert all("moment/k_first" not in logged[u] for u in (7, 14))  # planned saves that are not token points


def test_t10_several_points_on_one_step(data_dir, tmp_path, fake_wandb):
    # S = 20 < 200: ten points fall on each step, measured once and recorded as k_first..k_last.
    assert T.token_points(20 * 64, 64)[1] == list(range(1, 11)) and T.token_points(20 * 64, 64)[20][-1] == 200
    run(data_dir, tmp_path, "--log-every", "100", "--run-id", "k", ot="0.0035", steps="3", wandb=True)
    logged = fake_wandb.runs[0].by_step()
    assert [(logged[u]["moment/k_first"], logged[u]["moment/k_last"]) for u in (1, 2, 3)] == [(1, 10), (11, 20),
                                                                                             (21, 30)]


# ----------------------------------------------------------------------------- T11, T13

@pytest.mark.parametrize("role", ["tune", "confirm"])
def test_t11_diag_off_rejected(data_dir, tmp_path, role):
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, "--diag-every", "0", role=role))


@pytest.mark.usefixtures("preflight_passes")  # role pilot on the Mac CPU (spec 0-7 sec. 6a-2)
def test_t11_diag_off_accepted_for_pilot(data_dir, tmp_path, fake_wandb):
    record = run(data_dir, tmp_path, "--diag-every", "0", "--log-every", "1", "--run-id", "p", role="pilot",
                 wandb=True)
    assert record["status"] == "complete" and record["diag_every"] == 0
    assert not any(k.startswith("diag/") for d in fake_wandb.runs[0].by_step().values() for k in d)
    with pytest.raises(SystemExit):
        T.parse_args(argv(data_dir, tmp_path, "--diag-every", "-1"))


def test_t13_wandb_attachment(data_dir, tmp_path, fake_wandb):
    record = run(data_dir, tmp_path, "--run-id", "w", wandb=True)
    fake = fake_wandb.runs[0]
    path = tmp_path / "ckpt" / "w" / "grad_norms.npy"
    # Other files may be attached too (eval_curve.jsonl, spec 0-5); grad_norms.npy exactly once, after the last log.
    expected = dict(path=str(path), base_path=str(path.parent), policy="now")
    assert fake.saves.count(expected) == 1
    save_events = [i for i, e in enumerate(fake.events) if e == "save"]
    at = save_events[fake.saves.index(expected)]
    assert max(i for i, e in enumerate(fake.events) if e == "log") < at < fake.events.index("finish")
    assert fake.events[-1] == "finish"
    assert record["grad_norms_path"] == str(path)


# ----------------------------------------------------------------------------- T14-T16 (added after review)

def test_t14_post_clip_gradient(data_dir, tmp_path, fake_wandb, hooks, monkeypatch):
    threshold = 1e-4
    pre, post = [], []
    orig = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm, *a, **k):
        pre.append(norms_by_category({n: (p, p.grad) for n, p in hooks["named"]}))
        return orig(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    hooks["pre"].append(lambda opt, named: post.append(norms_by_category({n: (p, p.grad) for n, p in named})))
    record = run(data_dir, tmp_path, "--clip-norm", str(threshold), "--log-every", "1", "--run-id", "pc",
                 wandb=True)
    assert record["clip_rate"] == 1.0 and record["g_kind"] == "post_clip"
    assert fake_wandb.runs[0].init_kwargs["config"]["g_kind"] == "post_clip"
    logged = fake_wandb.runs[0].by_step()
    for u in range(1, 7):
        got = logged[u]
        assert rel(math.sqrt(sum(got[f"moment/{c}/g_norm"] ** 2 for c in CATEGORIES)), threshold) <= TOL
        for c in CATEGORIES:
            assert rel(got[f"moment/{c}/g_norm"], post[u - 1][c]) <= TOL
            assert got[f"moment/{c}/g_norm"] < 0.1 * pre[u - 1][c]  # the clip fired, so it is not the pre-clip norm
            assert rel(got[f"moment/{c}/m_over_g"], got[f"moment/{c}/m_norm"] / post[u - 1][c]) <= TOL


@pytest.mark.parametrize("optimizer", ["adamw", "soap", "muon"])
def test_t15_float32_norms_suffice(data_dir, tmp_path, hooks, optimizer):
    """Every tensor whose norm the diagnostics take: weights, gradients, moments, updates and their split."""
    tensors = []
    before = {}

    def pre(opt, named):
        tensors.extend(p.detach().clone() for _, p in named)
        tensors.extend(p.grad.detach().clone() for _, p in named)
        before.update({n: p.detach().clone() for n, p in named})

    def post(opt, named):
        groups = group_of(opt)
        for n, p in named:
            x = groups[id(p)]["lr"] * groups[id(p)]["weight_decay"]
            tensors.append(p.detach() - before[n])
            tensors.append(p.detach() - before[n] + x * before[n])
            tensors.extend(v.detach().clone() for v in opt.state[p].values() if torch.is_tensor(v) and v.dim() > 0)

    hooks["pre"].append(pre)
    hooks["post"].append(post)
    run(data_dir, tmp_path, "--run-id", "f", optimizer=optimizer, lr="1e-2", steps="4")
    tensors = [t for t in tensors if t.dtype == torch.float32 and t.abs().max() > 0]
    f32 = torch._foreach_norm(tensors)
    worst = max(rel(float(a), float(t.double().norm())) for a, t in zip(f32, tensors))
    assert worst <= 1e-5, worst


def strict_json(text):
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")
    return json.loads(text, parse_constant=reject)


def test_t16_strict_json_ledger(data_dir, tmp_path):
    record = run(data_dir, tmp_path, "--run-id", "j")
    on_disk = strict_json((tmp_path / "ledger" / "j.json").read_text())
    assert on_disk["clip_norm"] is None and on_disk["clipping"] is False
    assert on_disk["nonfinite_fields"] == [] == record["nonfinite_fields"]
    assert on_disk == strict_json(json.dumps(record, default=str))
    run(data_dir, tmp_path, "--clip-norm", "1.5", "--run-id", "j2")
    finite = strict_json((tmp_path / "ledger" / "j2.json").read_text())
    assert finite["clip_norm"] == 1.5 and finite["clipping"] is True
    with pytest.raises(ValueError):
        strict_json('{"clip_norm": Infinity}')  # the parser does reject what the old ledger wrote


def test_t17_diverged_run(data_dir, tmp_path, capsys):
    # lr 1e6 makes the tiny model's loss non-finite after a few steps (4 on the Mac, 2026-10-12).
    record = run(data_dir, tmp_path, "--run-id", "div", lr="1e6", steps="20")
    assert record["status"] == "diverged" and record["throughput"]["steps_done"] < 20
    on_disk = strict_json((tmp_path / "ledger" / "div.json").read_text())
    assert on_disk["status"] == "diverged"
    assert "throughput.final_train_loss" in on_disk["nonfinite_fields"]
    for name in on_disk["nonfinite_fields"]:
        node = on_disk
        for part in name.split("."):
            node = node[int(part)] if isinstance(node, list) else node[part]
        assert node is None, name
    # stdout keeps its values (check_correctness.py reads it); nonfinite_fields lists what the file replaced.
    assert not math.isfinite(record["throughput"]["final_train_loss"])
    assert record["nonfinite_fields"] == on_disk["nonfinite_fields"]
    printed = capsys.readouterr().out
    stdout_record = json.loads(printed[printed.index("{"):])
    assert not math.isfinite(stdout_record["throughput"]["final_train_loss"])
    assert stdout_record["nonfinite_fields"] == on_disk["nonfinite_fields"]


def test_t17_every_ledger_write_is_strict(data_dir, tmp_path, monkeypatch):
    # sec. 3.2.6 covers all three writes: the start record, the failure before the loop, and the end. A NaN estimate
    # (argparse accepts "nan") puts a non-finite number into the record from the start.
    at_start = []
    orig = T.TokenStream.take

    def take(self, n):
        if not at_start:
            at_start.append(strict_json((tmp_path / "ledger" / "s.json").read_text()))
        return orig(self, n)

    monkeypatch.setattr(T.TokenStream, "take", take)
    record = run(data_dir, tmp_path, "--est-gpu-hours", "nan", "--run-id", "s")
    assert at_start[0]["status"] == "running" and at_start[0]["nonfinite_fields"] == ["estimated_gpu_hours"]
    end = strict_json((tmp_path / "ledger" / "s.json").read_text())
    assert end["estimated_gpu_hours"] is None and end["nonfinite_fields"] == ["estimated_gpu_hours"]
    assert math.isnan(record["estimated_gpu_hours"])  # the in-memory record (stdout) keeps the value

    def failing_init(**kwargs):
        raise ConnectionError("wandb.init failed")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=failing_init))
    with pytest.raises(ConnectionError):
        run(data_dir, tmp_path, "--est-gpu-hours", "nan", "--run-id", "f", wandb=True)
    failed = strict_json((tmp_path / "ledger" / "f.json").read_text())
    assert failed["status"] == "failed" and failed["nonfinite_fields"] == ["estimated_gpu_hours"]
