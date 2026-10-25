"""Spec 10-2 sec. 10 (exp03 TODO2): the copy of #36 and its diff, the eval and record steps, the shard plan, the settings,
the lr check, the Recorder, the observation script, the comparison, the ledger, the data manifest, the W&B upload
(wandb mocked) and the job scripts with stand-ins for nvidia-smi, squeue, sacct, sbatch, python and torchrun. CPU only,
no network. Test 1 writes experiments/exp03_track3_baseline/results/todo2_diff_36.txt (the same bytes every time)."""
import ast
import copy
import difflib
import json
import math
import os
import random
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(EXP))
import todo2_check as G  # noqa: E402
import track3_data_manifest as M  # noqa: E402
import track3_ledger as L  # noqa: E402
import track3_probe as P  # noqa: E402
import track3_probe_compare as PC  # noqa: E402
import track3_sweep_check as SC  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import upload_track3_sweep_wandb as W  # noqa: E402

ORIG = REPO / "third_party" / "modded_nanogpt" / "track3_36_muon.py"
NEW = REPO / "scripts" / "track3_sweep36.py"
DIFF_OUT = EXP / "results" / "todo2_diff_36.txt"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
B1, K1 = 524288, 3250
SEP = "=" * 100


# ----------------------------------------------------------------------------- 1. the diff against #36

# Spec 10-2 sec. 3, the table (with revision 1, R2: the saves after 310 and 349): #36 line -> the lines that replace
# it, and #36 line -> the lines added after it.
REPLACE = {
    249: ["batch_size = cfg.batch_tokens"],
    267: ["    train_steps = cfg.train_steps"],
    328: ["        if step in eval_steps:"],
    329: [],
    359: ["            loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])",
          "            loss.backward()",
          "            if log_this: rec.microbatch(i, loss)"],
}
ADD_AFTER = {
    20: ["sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))", "import track3_sweep_common as sweep"],
    246: ["cfg = sweep.load_config()", "print0(sweep.config_line(cfg))"],
    250: ['plan = sweep.shard_plan("data/fineweb10B/fineweb_train_*.bin", batch_size, cfg.train_steps)'],
    310: ["    eval_steps = sweep.eval_steps(batch_size, train_steps, cfg.eval_tokens)",
          "    record_steps = sweep.record_steps(batch_size, train_steps, cfg.record_tokens)",
          "    rec = sweep.Recorder(cfg, optimizers, batch_size, train_steps, plan, eval_steps, record_steps, print0)",
          "    save_steps = sweep.save_steps(cfg, train_steps)"],
    345: ["            rec.eval(step, val_loss, training_time)"],
    349: ["        if step in save_steps: rec.save(step, model)"],
    357: ["        log_this = step in record_steps"],
    362: ["        if log_this: rec.full_batch(step)"],
    364: ["        rec.lr(step)"],
    366: ["        if log_this: rec.after_step(step)"],
    370: ["    rec.finish()"],
}
# data loader, model, optimizer, val_tokens and mbs, initialization and optimizers, set_hparams (spec 10-2 sec. 10.1)
UNCHANGED = [(27, 52), (55, 156), (159, 213), (248, 248), (250, 250), (269, 298), (300, 310)]


def lines(path):
    return path.read_text().splitlines()


def test_sweep36_changes_36_only_where_the_table_says():
    a, b = lines(ORIG), lines(NEW)
    assert len(a) == 372 and S.sha256_file(ORIG) == "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec"
    removed, added_after, kept = set(), {}, set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            kept |= set(range(i1 + 1, i2 + 1))
        elif tag == "insert":
            added_after.setdefault(i1, []).extend(b[j1:j2])
        else:  # replace or delete: #36 lines i1+1 .. i2
            removed |= set(range(i1 + 1, i2 + 1))
            added_after.setdefault(i2, []).extend(b[j1:j2])
    assert removed == set(REPLACE)
    # what stands after each #36 line: its replacement (if any) and then the table's additions
    want = {}
    for n in sorted(set(REPLACE) | set(ADD_AFTER)):
        new_lines = REPLACE.get(n, []) + ADD_AFTER.get(n, [])
        if n == 329:  # 328 and 329 are one replaced block
            continue
        if n == 328:
            new_lines = REPLACE[328] + REPLACE[329]
            n = 329
        want[n] = new_lines
    assert {k: v for k, v in added_after.items() if v} == {k: v for k, v in want.items() if v}
    for lo, hi in UNCHANGED:
        assert set(range(lo, hi + 1)) <= kept, (lo, hi)
    compile(NEW.read_text(), str(NEW), "exec")
    diff = "".join(difflib.unified_diff(ORIG.read_text().splitlines(keepends=True), NEW.read_text().splitlines(keepends=True),
                                        fromfile="third_party/modded_nanogpt/track3_36_muon.py",
                                        tofile="scripts/track3_sweep36.py"))
    DIFF_OUT.parent.mkdir(exist_ok=True)
    DIFF_OUT.write_text(diff)


def test_sweep36_calls_exist_with_their_arguments():
    """Every sweep.<name>(...) and rec.<name>(...) of the copy exists in track3_sweep_common with that many arguments."""
    tree = ast.parse(NEW.read_text())
    calls = [(n.func.value.id, n.func.attr, len(n.args)) for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
             and n.func.value.id in ("sweep", "rec")]
    assert {(o, a) for o, a, _ in calls} == {
        ("sweep", "load_config"), ("sweep", "config_line"), ("sweep", "shard_plan"), ("sweep", "eval_steps"),
        ("sweep", "record_steps"), ("sweep", "Recorder"), ("sweep", "save_steps"), ("rec", "eval"),
        ("rec", "microbatch"), ("rec", "full_batch"), ("rec", "lr"), ("rec", "after_step"), ("rec", "save"),
        ("rec", "finish")}
    import inspect
    for owner, attr, n in calls:
        f = getattr(S if owner == "sweep" else S.Recorder, attr)
        params = [p for p in inspect.signature(f).parameters.values() if p.default is p.empty and p.name != "self"]
        assert len(params) == n, (attr, n)
    # the shard plan is checked before the model is built, the settings before the shard plan
    text = NEW.read_text()
    assert text.index("cfg = sweep.load_config()") < text.index("plan = sweep.shard_plan(") < text.index("model = GPT(")
    # the save of step s comes after its eval and before its training, and that of step K before the break
    assert (text.index("rec.eval(step, val_loss") < text.index("if step in save_steps: rec.save(step, model)")
            < text.index("        if step == train_steps:\n            break"))


# ----------------------------------------------------------------------------- 2. eval and record steps

def ceil_fraction(a, b):
    return math.ceil(Fraction(a, b))


def rule(B, K, I, last):
    out, m = {0} | ({K} if last else set()), 1
    while ceil_fraction(m * I, B) < K:
        out.add(ceil_fraction(m * I, B))
        m += 1
    return sorted(out)


def test_eval_and_record_steps_of_the_spec():
    e = S.eval_steps(B1, K1, 65_536_000)
    assert e == list(range(0, 3251, 125)) and len(e) == 27
    r = S.record_steps(B1, K1, 13_107_200)
    assert r == list(range(0, 3226, 25)) and len(r) == 130 and K1 not in r
    assert S.eval_steps(2 * B1, 1600, 65_536_000)[:5] == [0, 63, 125, 188, 250]
    assert S.eval_steps(4 * B1, 800, 65_536_000)[:5] == [0, 32, 63, 94, 125]
    quarter = S.eval_steps(B1 // 4, 12_900, 65_536_000)
    assert quarter == list(range(0, 12_501, 500)) + [12_900]
    for B, K, I in ((B1, K1, 65_536_000), (2 * B1, 1600, 65_536_000), (4 * B1, 800, 65_536_000),
                    (B1 // 4, 12_900, 65_536_000), (3 * 65536, 50_000, 65_536_000), (7 * 65536, 999, 13_107_200),
                    (B1, K1, 13_107_200), (B1, 7, 10 ** 12)):
        for last, f in ((True, S.eval_steps), (False, S.record_steps)):
            got = f(B, K, I)
            assert got == rule(B, K, I, last) and got == sorted(set(got)) and (K in got) is last
        assert SC.eval_steps(B, K, I) == S.eval_steps(B, K, I)  # the check's own integer copy


def test_ceil_div_is_integer_only():
    a = 2 ** 60 + 1
    assert math.ceil(a / 2) == 2 ** 59  # floating point loses the +1
    assert S.ceil_div(a, 2) == 2 ** 59 + 1 and S.ceil_div(10 ** 30 + 1, 10 ** 15) == 10 ** 15 + 1
    for bad in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            S.ceil_div(bad, 1)


# ----------------------------------------------------------------------------- 3. the shard plan

def write_header(path, tokens, magic=S.MAGIC, version=S.VERSION):
    path.write_bytes(struct.pack("<3i", magic, version, tokens) + bytes(S.HEADER_BYTES - 12))


def shards(root, sizes, start=1):
    d = root / "data" / "fineweb10B"
    d.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(sizes, start):
        write_header(d / f"fineweb_train_{k:06d}.bin", n)
    return "data/fineweb10B/fineweb_train_*.bin"


def reference_count(sizes, B, K):
    """#36 lines 43-51 on the shard lengths: (shards loaded, tokens dropped at the switches)."""
    file_iter = iter(sizes)
    tokens, pos = next(file_iter), 0
    loaded, dropped = 1, 0
    for _ in range(K):
        if pos + B + 1 >= tokens:
            dropped += tokens - pos
            tokens, pos = next(file_iter), 0
            loaded += 1
        pos += B
    return loaded, dropped


def test_shard_plan_matches_the_loader_rule(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rnd = random.Random(20261025)
    for trial in range(30):
        B = 65536 * rnd.choice((1, 2, 3, 8))
        sizes = [rnd.randrange(B + 1, 12 * B) for _ in range(40)]
        K = rnd.randrange(1, 60)
        d = tmp_path / f"t{trial}"
        pattern = shards(d, sizes)
        monkeypatch.chdir(d)
        plan = S.shard_plan(pattern, B, K)
        loaded, dropped = reference_count(sizes, B, K)
        assert (plan["shards_used"], plan["discarded_tokens"]) == (loaded, dropped), trial
        assert plan["consumed_tokens"] == K * B and sum(s["batches"] for s in plan["shards"]) == K


def test_shard_plan_of_100m_token_shards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pattern = shards(tmp_path, [100_000_000] * 20)
    one = S.shard_plan(pattern, B1, 191)  # 190 batches fit in one shard; the 191st loads the second
    assert one["shards"][0] == dict(file=str(tmp_path / "data/fineweb10B/fineweb_train_000001.bin"),
                                    tokens=100_000_000, batches=190, discarded=385_280)
    assert S.shard_plan(pattern, B1 // 2, 400)["shards"][0]["discarded"] == 123_136
    full = S.shard_plan(pattern, B1, K1)
    assert full["shards_used"] == 18 and full["discarded_tokens"] == 17 * 385_280 and full["shards_available"] == 20


def test_shard_plan_stops_before_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pattern = shards(tmp_path, [100_000_000] * 3)
    with pytest.raises(SystemExit, match=r"3 shards match .* give 570 of the 3250 batches.*about 18 shards"):
        S.shard_plan(pattern, B1, K1)
    write_header(tmp_path / "data" / "fineweb10B" / "fineweb_train_000002.bin", 100, magic=1)
    with pytest.raises(SystemExit, match="magic 1"):
        S.shard_plan(pattern, B1, 10)
    with pytest.raises(SystemExit, match="0 shards match"):
        S.shard_plan("data/none_*.bin", B1, 10)


# ----------------------------------------------------------------------------- 4. the settings

def env_of(**kw):
    return {"SWEEP_BATCH_TOKENS": str(B1), "SWEEP_TRAIN_STEPS": str(K1), **kw}


def test_config_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = S.load_config(env_of(HOME="/x"), ["code.py"])
    assert cfg == S.Config(B1, K1, 65_536_000, 13_107_200, True, str(tmp_path / "sweep"))
    cfg = S.load_config(env_of(SWEEP_RECORD="0", SWEEP_EVAL_TOKENS="13107200", SWEEP_OUT=str(tmp_path / "o")),
                        ["code.py"])
    assert (cfg.record, cfg.eval_tokens, cfg.out) == (False, 13_107_200, str(tmp_path / "o"))
    line = S.config_line(cfg)
    assert line.startswith("sweep_config: {") and "val_loss" not in line and "\n" not in line
    body = json.loads(line[len("sweep_config: "):])
    assert body["config"]["batch_tokens"] == B1 and set(body["backend"]) == {
        "cuda_matmul_allow_tf32", "cudnn_allow_tf32", "float32_matmul_precision", "deterministic_algorithms",
        "cudnn_benchmark", "cudnn_deterministic", "CUBLAS_WORKSPACE_CONFIG"}
    assert body["common_sha256"] == S.sha256_file(REPO / "scripts" / "track3_sweep_common.py")


@pytest.mark.parametrize("env, argv, message", [
    (dict(SWEEP_TRAIN_STEPS="3250"), ["c"], "SWEEP_BATCH_TOKENS is required"),
    (dict(SWEEP_BATCH_TOKENS=str(B1)), ["c"], "SWEEP_TRAIN_STEPS is required"),
    (env_of(SWEEP_BATCH_TOKENS="524289"), ["c"], "not a multiple of 65536"),
    (env_of(SWEEP_BATCH_TOKENS="32768"), ["c"], "not a multiple of 65536"),
    (env_of(SWEEP_TRAIN_STEPS="0"), ["c"], "positive integer"),
    (env_of(SWEEP_TRAIN_STEPS="3e3"), ["c"], "positive integer"),
    (env_of(SWEEP_RECORD="yes"), ["c"], "SWEEP_RECORD must be 0 or 1"),
    (env_of(SWEEP_EVAL_TOKEN="1"), ["c"], r"unknown variables \['SWEEP_EVAL_TOKEN'\]"),
    (env_of(), ["c", "1"], "takes no arguments"),
])
def test_config_stops(tmp_path, monkeypatch, env, argv, message):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match=message):
        S.load_config(env, argv)


def test_config_stops_if_the_output_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sweep").mkdir()
    with pytest.raises(SystemExit, match="exists"):
        S.load_config(env_of(), ["c"])
    with pytest.raises(SystemExit, match="exists"):
        S.load_config(env_of(SWEEP_OUT=str(tmp_path / "sweep")), ["c"])


# ----------------------------------------------------------------------------- 5. the lr check

def set_hparams_of_36():
    """#36 lines 301-310 (set_hparams), taken from the file itself."""
    src = "\n".join(line[4:] for line in lines(ORIG)[300:310])
    assert src.startswith("def set_hparams(step, cooldown_frac=0.7):")
    return src


class Mom(torch.optim.Optimizer):
    """A stand-in for Muon: one group, momentum, no dist."""

    def __init__(self, params, lr=0.025, weight_decay=0.05):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state[p]
                if len(st) == 0:
                    st["momentum"] = torch.zeros_like(p)
                st["momentum"].lerp_(p.grad, 0.05)
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(st["momentum"], alpha=-g["lr"])


class Tiny(nn.Module):
    def __init__(self, vocab=16, dim=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
        self.proj = nn.Linear(dim, vocab)
        self.vocab = vocab

    def forward(self, x, y):
        h = self.embed(x)
        for b in self.blocks:
            h = b(h).relu().square()
        return F.cross_entropy(self.proj(h).view(-1, self.vocab), y.view(-1), reduction="sum")


def optimizers_36(model):
    """#36 lines 287-298 on the small model (Mom in place of Muon)."""
    o1 = torch.optim.AdamW([dict(params=[model.embed.weight], lr=0.7), dict(params=[model.proj.weight], lr=0.004),
                            dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.015)],
                           betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001)
    o2 = Mom([p for p in model.blocks.parameters() if p.ndim >= 2], lr=0.025, weight_decay=0.05)
    opts = [o1, o2]
    for opt in opts:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return opts


def write_lr_records(out, B, K, I=65_536_000, plan=None):
    """The records of a run with no training: the lr of every step set by #36's set_hparams, written by the Recorder,
    and finite val losses at the eval steps."""
    model = Tiny()
    opts = optimizers_36(model)
    ns = dict(train_steps=K, optimizers=opts)
    exec(set_hparams_of_36(), ns)
    cfg = S.Config(B, K, I, 13_107_200, False, str(out))
    evals = S.eval_steps(B, K, I)
    rec = S.Recorder(cfg, opts, B, K, plan or dict(consumed_tokens=K * B, discarded_tokens=0), evals,
                     S.record_steps(B, K, cfg.record_tokens), lambda *a, **k: None)
    for step in range(K + 1):
        if step in evals:
            rec.eval(step, torch.tensor(4.0 - step / K), float(step))
        if step == K:
            break
        ns["set_hparams"](step)
        rec.lr(step)
    rec.finish()
    return out


@pytest.mark.parametrize("B, K", [(B1, K1), (4 * B1, 800), (B1 // 4, 12_900)])
def test_lr_check_passes_on_36s_schedule_and_fails_one_ulp_off(tmp_path, B, K):
    out = write_lr_records(tmp_path / "sweep", B, K)
    result = SC.check(out)
    assert result["verdict"] == "pass", result["reasons"]
    assert result["n_lr_lines"] == K and result["eval_steps"] == S.eval_steps(B, K, 65_536_000)
    rows = (out / "metrics.jsonl").read_text().splitlines()
    k = next(i for i, r in enumerate(rows) if json.loads(r).get("step") == K - 1 and json.loads(r)["kind"] == "lr")
    r = json.loads(rows[k])
    r["lr"][1][0] = math.nextafter(r["lr"][1][0], 1.0)
    rows[k] = json.dumps(r)
    (out / "metrics.jsonl").write_text("\n".join(rows) + "\n")
    bad = SC.check(out)
    assert bad["verdict"] == "fail" and bad["lr_mismatches"] == 1 and bad["first_lr_mismatch"]["step"] == K - 1
    assert SC.main([str(out)]) == 1


def test_lr_check_other_failures(tmp_path):
    out = write_lr_records(tmp_path / "a", B1, 40)
    assert SC.check(out)["verdict"] == "pass"
    rows = (out / "metrics.jsonl").read_text().splitlines()
    lr_rows = [i for i, r in enumerate(rows) if json.loads(r)["kind"] == "lr"]
    del rows[lr_rows[5]]  # one step missing
    (out / "metrics.jsonl").write_text("\n".join(rows) + "\n")
    assert "not exactly one per step" in SC.check(out)["reasons"][0]
    out = write_lr_records(tmp_path / "b", B1, 40)
    text = (out / "metrics.jsonl").read_text().replace('"val_loss": 4.0,', '"val_loss": NaN,')
    (out / "metrics.jsonl").write_text(text)
    assert any("not finite at steps [0]" in x for x in SC.check(out)["reasons"])
    out = write_lr_records(tmp_path / "c", B1, 40, plan=dict(consumed_tokens=39 * B1))
    assert any("consumed tokens" in x for x in SC.check(out)["reasons"])


# ----------------------------------------------------------------------------- 6. the Recorder

def batch(seed, n_seq=6, T=4, vocab=16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (n_seq, T), generator=g)
    return x, torch.randint(0, vocab, (n_seq, T), generator=g)


def train_step(model, opts, step, inputs, targets, mbs=2, rec=None, log_this=False, check=None):
    """#36 lines 357-367 (with the table's lines when rec is given); check(stage) is called around the records."""
    for i in range(len(inputs) // mbs):
        loss = model(inputs[i * mbs:(i + 1) * mbs], targets[i * mbs:(i + 1) * mbs])
        loss.backward()
        if rec is not None and log_this:
            if check:
                check("mb", i)
            rec.microbatch(i, loss)
            if check:
                check("mb_after", i)
    if rec is not None and log_this:
        rec.full_batch(step)
    ns = dict(train_steps=10, optimizers=opts)
    exec(set_hparams_of_36(), ns)
    ns["set_hparams"](step)
    if rec is not None:
        rec.lr(step)
    for opt in opts:
        opt.step()
    if rec is not None and log_this:
        if check:
            check("before_after_step", None)
        rec.after_step(step)
        if check:
            check("after_after_step", None)
    model.zero_grad(set_to_none=True)


def state_bytes(model, opts):
    out = [("w", n, p.detach().clone()) for n, p in model.named_parameters()]
    out += [("g", n, p.grad.detach().clone()) for n, p in model.named_parameters() if p.grad is not None]
    for oi, o in enumerate(opts):
        for gi, g in enumerate(o.param_groups):
            out.append(("c", f"{oi}.{gi}", {k: v for k, v in g.items() if k != "params"}))
            for pi, p in enumerate(g["params"]):
                for k, v in sorted(o.state.get(p, {}).items()):
                    out.append(("s", f"{oi}.{gi}.{pi}.{k}", v.detach().clone() if torch.is_tensor(v) else v))
    return out


def same_bytes(xs, ys):
    assert len(xs) == len(ys)
    for (ka, na, a), (kb, nb, b) in zip(xs, ys):
        assert (ka, na) == (kb, nb)
        if torch.is_tensor(a):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)), (ka, na)
        else:
            assert a == b


def test_recorder_reads_only_and_records_the_first_microbatch(tmp_path):
    torch.manual_seed(0)
    plain = Tiny()
    recorded = copy.deepcopy(plain)
    opts_p, opts_r = optimizers_36(plain), optimizers_36(recorded)
    B = 6 * 4
    cfg = S.Config(B, 10, 1_000_000, 2 * B, True, str(tmp_path / "sweep"))
    rec = S.Recorder(cfg, opts_r, B, 10, dict(consumed_tokens=10 * B), [0, 10], [0, 2], lambda *a, **k: None)
    snaps = {}

    def check(stage, i):
        snaps.setdefault(stage, []).append(state_bytes(recorded, opts_r))

    for step in range(4):
        x, y = batch(step)
        log_this = step in (0, 2)
        train_step(plain, opts_p, step, x, y)
        train_step(recorded, opts_r, step, x, y, rec=rec, log_this=log_this, check=check)
        same_bytes(state_bytes(plain, opts_p), state_bytes(recorded, opts_r))
    for before, after in (("mb", "mb_after"), ("before_after_step", "after_after_step")):
        for a, b in zip(snaps[before], snaps[after]):
            same_bytes(a, b)
    rec.finish()
    rows = [json.loads(r) for r in (tmp_path / "sweep" / "metrics.jsonl").read_text().splitlines()]
    grads = [r for r in rows if r["kind"] == "grad"]
    assert [r["step"] for r in grads] == [0, 2] and [r["step"] for r in rows if r["kind"] == "lr"] == [0, 1, 2, 3]
    names = ["adamw_g0", "adamw_g1", "adamw_g2", "mom_g0"]
    assert sorted(grads[0]["first_mb_sqsum"]) == sorted(names) and grads[0]["first_mb_tokens"] == 65536
    # the first microbatch's gradient alone, from the weights the recorded step 2 started from
    torch.manual_seed(0)
    fresh = Tiny()
    opts_f = optimizers_36(fresh)
    for step in range(2):
        train_step(fresh, opts_f, step, *batch(step))
    x, y = batch(2)
    loss = fresh(x[:2], y[:2])
    loss.backward()
    for name, (o, gi) in zip(names, ((0, 0), (0, 1), (0, 2), (1, 0))):
        want = sum(p.grad.float().square().sum() for p in opts_f[o].param_groups[gi]["params"]).item()
        assert grads[1]["first_mb_sqsum"][name] == want
    assert grads[1]["train_loss_first_mb"] == loss.item() / 65536
    full = sum(fresh(x[i * 2:(i + 1) * 2], y[i * 2:(i + 1) * 2]).item() for i in range(3))
    assert grads[1]["train_loss_batch"] == pytest.approx(full / B, rel=1e-6)
    assert all(v > 0 for v in grads[1]["update_norm"].values())
    summary = json.loads((tmp_path / "sweep" / "summary.json").read_text())
    assert summary["finished"] is True and summary["b"] == f"{Fraction(B, 524288)}"
    assert summary["group_names"] == [names[:3], names[3:]]


def test_recorder_with_records_off_writes_no_grad_line(tmp_path):
    torch.manual_seed(1)
    model = Tiny()
    opts = optimizers_36(model)
    cfg = S.Config(24, 3, 24, 24, False, str(tmp_path / "sweep"))
    rec = S.Recorder(cfg, opts, 24, 3, dict(consumed_tokens=72), [0, 1, 2, 3], [0, 1, 2], lambda *a, **k: None)
    for step in range(3):
        rec.eval(step, torch.tensor(3.0), 0.0)
        train_step(model, opts, step, *batch(step), rec=rec, log_this=True)
    rec.eval(3, torch.tensor(2.5), 1.0)
    rec.finish()
    kinds = [json.loads(r)["kind"] for r in (tmp_path / "sweep" / "metrics.jsonl").read_text().splitlines()]
    assert "grad" not in kinds and kinds.count("lr") == 3 and kinds.count("eval") == 4
    summary = json.loads((tmp_path / "sweep" / "summary.json").read_text())
    assert summary["final_val_loss"] == 2.5 and summary["n_eval_points"] == 4 and summary["val_loss_all_finite"]


def test_recorder_writes_the_summary_at_exit(tmp_path):
    script = tmp_path / "run.py"
    script.write_text(f"""
import sys, torch
sys.path.insert(0, {str(REPO / 'scripts')!r})
import track3_sweep_common as S
p = torch.nn.Parameter(torch.zeros(2))
o = torch.optim.AdamW([p])
cfg = S.Config(65536, 5, 65536, 65536, True, {str(tmp_path / 'sweep')!r})
rec = S.Recorder(cfg, [o], 65536, 5, dict(consumed_tokens=1), [0, 5], [0], print)
rec.eval(0, torch.tensor(1.5), 0.0)
raise SystemExit(0)
""")
    subprocess.run([sys.executable, str(script)], check=True)
    summary = json.loads((tmp_path / "sweep" / "summary.json").read_text())
    assert summary["finished"] is False and summary["n_eval_points"] == 1 and summary["final_val_loss"] is None


# ----------------------------------------------------------------------------- 7. the observation script

TARGET = """
import json, os, sys
import torch
with open(sys.argv[0]) as f:
    code = f.read()
with open(os.environ["T_ARGV"], "w") as f:
    json.dump(sys.argv, f)
class Plain(torch.optim.Optimizer):
    def __init__(self, params, lr=0.1):
        super().__init__(params, dict(lr=lr))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state[p]
                if len(st) == 0:
                    st["m"] = torch.zeros_like(p)
                st["m"].mul_(0.9).add_(p.grad)
                p.sub_(g["lr"] * st["m"])
torch.manual_seed(0)
w1 = torch.nn.Parameter(torch.randn(4, 3))
w2 = torch.nn.Parameter(torch.randn(3))
o1 = torch.optim.AdamW([w1], lr=0.01)
o2 = Plain([w2])
order = os.environ.get("T_ORDER", "12")
for step in range(int(os.environ.get("T_STEPS", "20"))):
    loss = ((w1 @ w2).tanh() ** 2).sum()
    loss.backward()
    for c in (order if step < 2 else "12"):
        (o1 if c == "1" else o2).step()
    o1.zero_grad()
    o2.zero_grad()
print("done", step)
"""


def run_probe(tmp_path, name, extra_args=(), **env):
    tmp_path.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "target.py"
    if not target.exists():
        target.write_text(TARGET)
    run = tmp_path / name
    run.mkdir()
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PROBE_", "SWEEP_", "T_", "CUBLAS"))}
    e.update(PROBE_TARGET=str(target), PROBE_OUT=str(run / "probe"), PROBE_DETERMINISTIC="0",
             T_ARGV=str(run / "argv.json"))
    e.update(env)
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "track3_probe.py"), *extra_args], env=e, cwd=run,
                         capture_output=True, text=True, timeout=120)
    return run, res


def test_probe_saves_and_stops(tmp_path):
    run, res = run_probe(tmp_path, "a", extra_args=("ignored", "7"), PROBE_STEPS="0,1,5", PROBE_STOP="5")
    assert res.returncode == 0, res.stderr
    assert "done" not in res.stdout  # stopped at s = 5, before the 6th update
    assert json.loads((run / "argv.json").read_text()) == [str(tmp_path / "target.py")]
    assert sorted(p.name for p in (run / "probe").iterdir()) == ["probe_meta.json", "s000000.pt", "s000001.pt",
                                                                   "s000005.pt"]
    meta = json.loads((run / "probe" / "probe_meta.json").read_text())
    assert (meta["stopped_at"], meta["saved"], meta["deterministic"]) == (5, [0, 1, 5], False)
    assert meta["target_sha256"] == S.sha256_file(tmp_path / "target.py")
    s0 = torch.load(run / "probe" / "s000000.pt", weights_only=True)
    torch.manual_seed(0)
    assert torch.equal(s0["optimizers"][0]["groups"][0]["params"][0], torch.randn(4, 3))
    assert [o["cls"] for o in s0["optimizers"]] == ["AdamW", "Plain"] and s0["optimizers"][1]["groups"][0]["state"] == [{}]
    assert s0["optimizers"][0]["groups"][0]["config"]["lr"] == 0.01 and s0["optimizers"][0]["groups"][0]["dtypes"] == [
        "torch.float32"]
    s1 = torch.load(run / "probe" / "s000001.pt", weights_only=True)
    assert set(s1["optimizers"][0]["groups"][0]["state"][0]) == {"step", "exp_avg", "exp_avg_sq"}
    assert set(s1["optimizers"][1]["groups"][0]["state"][0]) == {"m"}
    # saving does not change the computation: s = 5 is the same with saves at every step before it
    other, res = run_probe(tmp_path, "b", PROBE_STEPS="0,1,2,3,4,5", PROBE_STOP="5")
    assert res.returncode == 0, res.stderr
    assert (other / "probe" / "s000005.pt").read_bytes() == (run / "probe" / "s000005.pt").read_bytes()


@pytest.mark.parametrize("order", ["21", "112", "1"])
def test_probe_stops_on_another_step_order(tmp_path, order):
    run, res = run_probe(tmp_path, "a", T_ORDER=order, PROBE_STEPS="0,5", PROBE_STOP="5")
    assert res.returncode != 0 and "AssertionError" in res.stderr and "once per update, in this order" in res.stderr


def test_probe_deterministic_mode_and_settings(tmp_path):
    run, res = run_probe(tmp_path, "a", PROBE_DETERMINISTIC="1", PROBE_SEED="1", PROBE_STEPS="0,2", PROBE_STOP="2")
    assert res.returncode != 0 and "CUBLAS_WORKSPACE_CONFIG is None, :4096:8 expected" in res.stderr
    run, res = run_probe(tmp_path, "b", PROBE_DETERMINISTIC="1", PROBE_SEED="1", PROBE_STEPS="0,2", PROBE_STOP="2",
                         CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stderr
    meta = json.loads((run / "probe" / "probe_meta.json").read_text())
    assert meta["deterministic"] is True and meta["backend"]["deterministic_algorithms"] is True and meta["seed"] == 1
    assert meta["backend"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    for env, message in ((dict(PROBE_STOP="3"), "PROBE_STOP must equal the largest"),
                         (dict(PROBE_STEPS="0,x"), "comma-separated"), (dict(PROBE_DETERMINISTIC="2"), "1 or 0"),
                         (dict(PROBE_TARGET="target.py"), "absolute path")):
        with pytest.raises(SystemExit, match=message):
            P.settings({**dict(PROBE_TARGET=str(tmp_path / "target.py"), PROBE_OUT=str(tmp_path / "new"),
                               PROBE_DETERMINISTIC="0"), **env})
    with pytest.raises(SystemExit, match="exists"):
        P.settings(dict(PROBE_TARGET=str(tmp_path / "target.py"), PROBE_OUT=str(run), PROBE_DETERMINISTIC="0"))
    assert P.DEFAULT_STEPS == SL.PROBE_STEPS and P.DEFAULT_STOP == SL.PROBE_STOP == max(P.DEFAULT_STEPS)


# ----------------------------------------------------------------------------- 8. the comparison

def track3_log(run, vals, code=b"x = 1\n", total=K1, config=None):
    """A Track 3 log; with config, the sweep_config line of the new code (after the header, as print0 writes it)."""
    (run / "logs").mkdir(exist_ok=True)
    body = "".join(f"step:{s}/{total} val_loss:{v} train_time:{s / 10:.3f}s step_avg:1.00ms\n" for s, v in vals)
    line = "" if config is None else "sweep_config: " + json.dumps(dict(config=config)) + "\n"
    (run / "logs" / "abc.txt").write_bytes(code + b"\n" + f"{SEP}\nRunning PyTorch fake\n{SEP}\n{line}{body}".encode())


VALS = [(0, "10.82584"), (5, "4.58985")]


def probe_pair(tmp_path):
    a, res = run_probe(tmp_path, "a", PROBE_STEPS="0,1,5", PROBE_STOP="5")
    assert res.returncode == 0, res.stderr
    b, res = run_probe(tmp_path, "b", PROBE_STEPS="0,1,5", PROBE_STOP="5")
    assert res.returncode == 0, res.stderr
    track3_log(a, VALS)
    track3_log(b, VALS)
    return a, b


def edit_save(path, f):
    save = torch.load(path, weights_only=True)
    f(save)
    path.unlink()
    torch.save(save, path)


def test_compare_pass_and_one_flipped_bit(tmp_path):
    a, b = probe_pair(tmp_path)
    out = PC.compare(a, b)
    assert out["verdict"] == "pass", out["reasons"]
    assert out["steps_a"] == [0, 1, 5] and out["val_loss"]["common_steps"] == [0, 5] and out["differing_total"] == 0
    assert [p["tensors"] for p in out["per_step"]] == [2, 6, 6]  # 2 parameters; AdamW state 3 tensors, Plain's 1

    def flip(save):
        t = save["optimizers"][1]["groups"][0]["params"][0]
        t.view(torch.uint8)[0] ^= 1
    edit_save(b / "probe" / "s000005.pt", flip)
    out = PC.compare(a, b)
    assert out["verdict"] == "fail" and out["differing_total"] == 1
    first = out["first_difference"]
    assert (first["s"], first["location"], first["shape"], first["reason"]) == (
        5, dict(optimizer=1, group=0, param=0, item="param"), [3], "bytes")
    assert 0 < first["max_abs_diff"] < 1e-5
    assert str(b / "probe" / "s000005.pt") in out["inputs"] and str(a / "logs" / "abc.txt") in out["inputs"]


def test_compare_sees_a_nan_payload_and_a_state_entry(tmp_path):
    a, b = probe_pair(tmp_path)

    def nan_state(save):
        save["optimizers"][0]["groups"][0]["state"][0]["exp_avg"].view(-1)[0] = float("nan")
    edit_save(a / "probe" / "s000001.pt", nan_state)
    edit_save(b / "probe" / "s000001.pt", nan_state)
    assert PC.compare(a, b)["verdict"] == "pass"  # the same NaN bytes are equal
    edit_save(b / "probe" / "s000001.pt", lambda s: s["optimizers"][0]["groups"][0]["state"][0]["exp_avg"].view(
        torch.int32).view(-1).__setitem__(0, 0x7fc00001))
    out = PC.compare(a, b)
    assert out["verdict"] == "fail" and out["first_difference"]["location"]["item"] == "state.exp_avg"
    assert out["first_difference"]["max_abs_diff"] == "nan"


def test_compare_group_settings_val_lines_and_sets(tmp_path):
    a, b = probe_pair(tmp_path)
    edit_save(b / "probe" / "s000000.pt", lambda s: s["optimizers"][0]["groups"][0]["config"].update(lr=0.02))
    out = PC.compare(a, b)
    assert out["verdict"] == "fail" and out["config_s0_differences"] == [
        dict(optimizer=0, group=0, key="lr", values=["0.01", "0.02"])]
    a, b = probe_pair(tmp_path / "2")
    track3_log(b, [(0, "10.82584"), (5, "4.58986")])
    out = PC.compare(a, b)
    assert out["verdict"] == "fail" and out["val_loss"]["differing_steps"] == [5]
    a, b = probe_pair(tmp_path / "3")
    (b / "probe" / "s000001.pt").unlink()
    out = PC.compare(a, b)
    assert out["verdict"] == "fail" and "the sets of s differ: [0, 1, 5] vs [0, 5]" in out["reasons"]


def test_compare_cli_records_and_output(tmp_path, capsys):
    a, b = probe_pair(tmp_path)
    track3_log(b, VALS, config=dict(record=True, save_steps=[]))
    (b / "sweep").mkdir()
    (b / "sweep" / "metrics.jsonl").write_text(
        '{"kind": "eval", "step": 0}\n{"kind": "lr", "step": 0}\n{"kind": "grad", "step": 0}\n')
    out = tmp_path / "c.json"
    assert PC.main([str(a), str(b), "--out", str(out), "--check-records"]) == 0
    result = json.loads(out.read_text())
    assert result["verdict"] == "pass" and result["records_b"]["ok"] is True
    assert result["records_b"]["counts"] == {"eval": 1, "lr": 1, "grad": 1}
    assert str(b / "sweep" / "metrics.jsonl") in result["inputs"]
    assert PC.main([str(a), str(b), "--out", str(out)]) == 2  # never replaced
    assert "records_b" not in PC.compare(a, b)


# ----------------------------------------------------------------------------- 9. the ledger

def ledger_inputs(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest, pip = root / "manifest_103.json", root / "pip_freeze.txt"
    manifest.write_text("{}\n")
    pip.write_text("torch==2.14.0\n")
    return manifest, pip


SWEEP_ARGS = dict(orig=(None, None, None), origrep=(None, None, None), new=(65_536_000, 13_107_200, 1),
                  e25=(13_107_200, 13_107_200, 1), new0=(65_536_000, 13_107_200, 0), full=(65_536_000, 13_107_200, 1))
SAVE_ARGS = dict(orig=None, origrep=None, new=(125, 250), e25=(125, 250), new0=(125, 250),
                 full=(407, 813, 1219, 1625, 2032, 2438, 2844, 3250))


def save_dir_of(root, check, job):
    """Where todo2_det.sbatch and todo2_full.sbatch put the saves of the check."""
    if SAVE_ARGS[check] is None:
        return None
    if check == "full":
        return f"{root}/checkpoints/{SL.run_id(check, 'prod', B1, K1, job)}/"
    return str(root / "runs" / f"{check}_det" / "ckpt")


def make_record(root, check, job="12345678", **kw):
    manifest, pip = ledger_inputs(root)
    e, r, en = SWEEP_ARGS[check]
    kw = dict(dict(save_steps=SAVE_ARGS[check], save_dir=save_dir_of(root, check, job),
                   probe_seed=SL.PROBE_SEED if SL.CHECKS[check]["probe"] else None), **kw)
    return SL.start_record(check, SL.mode_of(check), B1, K1, job, COMMIT, "NVIDIA H100 80GB HBM3", 2, manifest,
                           {"torch": "2.14.0"}, pip, root / "runs" / f"{check}_{SL.mode_of(check)}", "host",
                           eval_tokens=e, record_tokens=r, record_enabled=en, **kw)


def test_ledger_required_fields_and_names(tmp_path):
    for check in SL.CHECKS:
        rec = make_record(tmp_path, check, job="99999999")
        assert all(rec[k] not in (None, "") for k in SL.REQUIRED_AT_START)
        assert rec["run_id"] == f"exp03-step4-todo2_muon36_{check}_{SL.mode_of(check)}_B524288_K3250_j99999999"
        assert len(rec["run_id"]) <= 64 and SL.RUN_ID.match(rec["run_id"])
        assert (rec["role"], rec["method"], rec["horizon_ot"], rec["seed_role"], rec["seed"]) == (
            "step4_verify", "muon_track3_36", "sweep_K3250", "verify", "torch_default" if check == "full" else "probe:1")
        assert (rec["global_sequences"], rec["tokens_per_update"], rec["planned_tokens"], rec["model_parameters"]) == (
            512, B1, K1 * B1, 162_354_816)
        assert rec["estimated_gpu_hours"] == (1.2 if check == "full" else 0.25)
        assert rec["data_manifest_hash"] == L.sha256_file(tmp_path / "manifest_103.json")
        if check in ("orig", "origrep"):
            assert rec["optimizer_config_hash"] == rec["code_sha256"] == L.sha256_file(ORIG) and rec["common_sha256"] is None
        else:
            joined = NEW.read_bytes() + (REPO / "scripts" / "track3_sweep_common.py").read_bytes()
            import hashlib
            assert rec["optimizer_config_hash"] == rec["lr_schedule_hash"] == hashlib.sha256(joined).hexdigest()
        assert (rec["probe_stop_step"] is None) is (check == "full")
        assert rec["save_steps"] == (None if SAVE_ARGS[check] is None else list(SAVE_ARGS[check]))
        assert rec["save_dir"] == save_dir_of(tmp_path, check, "99999999") and rec["saves"] is None
    assert len(SL.run_id("origrep", "det", B1, K1, "4" * 12)) <= 64
    with pytest.raises(L.LedgerError, match="at most 64"):
        SL.run_id("origrep", "det", 4 * B1 * 1000, 123456, "4" * 12)


@pytest.mark.parametrize("args, message", [
    (("orig", "det", B1, K1, 65_536_000, 13_107_200, 1), "reads no eval"),
    (("orig", "det", 2 * B1, 1600, None, None, None), "B 524288 and K 3250"),
    (("new", "det", B1, K1, 13_107_200, 13_107_200, 1), r"not \(13107200, 13107200, 1\)"),
    (("new", "prod", B1, K1, 65_536_000, 13_107_200, 1), "runs in mode det"),
    (("full", "det", B1, K1, 65_536_000, 13_107_200, 1), "runs in mode prod"),
    (("seed", "det", B1, K1, None, None, None), "unknown check"),
    (("orig", "det", B1, K1, None, None, None, (125, 250), "/r/ckpt"), "has no saves"),
    (("new", "det", B1, K1, 65_536_000, 13_107_200, 1), r"saves at steps \[125, 250\], not \[\]"),
    (("new0", "det", B1, K1, 65_536_000, 13_107_200, 0, (125,), "/r/ckpt"), r"not \[125\]"),
    (("e25", "det", B1, K1, 13_107_200, 13_107_200, 1, (125, 250), None), "save directory is required"),
    (("full", "prod", B1, K1, 65_536_000, 13_107_200, 1, (125, 250), "/c/x/"), r"saves at steps \[407, 813"),
    (("orig", "det", B1, K1, None, None, None), "with PROBE_SEED=1, not None"),
    (("e25", "det", B1, K1, 13_107_200, 13_107_200, 1, (125, 250), "/r/ckpt", 0), "with PROBE_SEED=1, not 0"),
    (("full", "prod", B1, K1, 65_536_000, 13_107_200, 1, SL.FULL_SAVE, "/c/x/", 1), "takes no probe seed"),
])
def test_ledger_refuses_settings_of_another_check(args, message):
    with pytest.raises(L.LedgerError, match=message):
        SL.check_settings(*args)


def test_ledger_refuses_another_save_directory(tmp_path):
    with pytest.raises(L.LedgerError, match="saves to .*new_det/ckpt, not /elsewhere"):
        make_record(tmp_path, "new", save_dir="/elsewhere")
    with pytest.raises(L.LedgerError, match="named after the run_id"):
        make_record(tmp_path, "full", save_dir=f"{tmp_path}/checkpoints/other/")
    assert SL.main(["start", "--check", "new", "--mode", "det", "--batch-tokens", str(B1), "--train-steps", str(K1),
                    "--ledger-dir", str(tmp_path / "l"), "--job-id", "5", "--work-dir", str(tmp_path / "w"),
                    "--commit", COMMIT, "--gpu-model", "g", "--manifest", str(tmp_path / "manifest_103.json"),
                    "--versions", '{"torch": "2.14.0"}', "--pip-freeze", str(tmp_path / "pip_freeze.txt"),
                    "--host", "h", "--cap-h", "2", "--eval-tokens", "65536000", "--record-tokens", "13107200",
                    "--record-enabled", "1", "--save-steps", "125,250", "--save-dir", str(tmp_path / "w" / "ckpt"),
                    "--probe-seed", "1"]) == 0
    rec = SL.read_ledger(tmp_path / "l" / f"{SL.run_id('new', 'det', B1, K1, '5')}.json")
    assert (rec["save_steps"], rec["save_dir"], rec["seed"]) == ([125, 250], str(tmp_path / "w" / "ckpt"), "probe:1")


def test_ledger_start_refuses_an_existing_file_and_is_strict_json(tmp_path):
    rec = make_record(tmp_path, "new")
    path = SL.start(tmp_path / "ledger", rec)
    before = path.read_bytes()
    with pytest.raises(L.LedgerError, match="exists"):
        SL.start(tmp_path / "ledger", rec)
    assert path.read_bytes() == before and json.loads(before)["status"] == "running"
    rec = SL.read_ledger(path)
    rec["final_val_loss"] = float("nan")
    L.write_ledger(path, rec)
    text = path.read_text()
    assert "NaN" not in text and json.loads(text)["nonfinite_fields"] == ["final_val_loss"]


def fake_probe_run(run, code_file, saves=SL.PROBE_STEPS, stopped_at=250, vals=((0, "10.82584"), (125, "4.58985"),
                                                                                  (250, "4.09567"))):
    (run / "probe").mkdir(parents=True)
    for s in saves:
        torch.save(dict(s=s, optimizers=[]), run / "probe" / f"s{s:06d}.pt")
    (run / "probe" / "probe_meta.json").write_text(json.dumps(dict(stopped_at=stopped_at)))
    track3_log(run, vals, code=(REPO / code_file).read_bytes())


@pytest.mark.parametrize("case, status", [("ok", "complete"), ("missing", "failed"), ("nometa", "failed"),
                                          ("nan", "diverged"), ("cap", "stopped_cap")])
def test_ledger_finish_of_an_observation_run(tmp_path, case, status):
    rec = make_record(tmp_path, "new", job="7")
    SL.start(tmp_path / "ledger", rec)
    run = Path(rec["work_dir"])
    saves = SL.PROBE_STEPS[:-1] if case in ("missing", "cap") else SL.PROBE_STEPS
    vals = ((0, "10.82584"), (125, "nan")) if case == "nan" else ((0, "10.82584"), (125, "4.58985"), (250, "4.09567"))
    fake_probe_run(run, SL.NEW_CODE, saves=saves, stopped_at=None if case in ("nometa", "cap") else 250, vals=vals)
    rid, got = SL.finish(tmp_path / "ledger", "new", "det", B1, K1, "7", 0, case == "cap")
    assert got == status
    out = SL.read_ledger(tmp_path / "ledger" / f"{rid}.json")
    assert out["code_in_log_matches"] is True and out["status"] == status
    if case == "ok":
        assert out["probe_saved"] == list(SL.PROBE_STEPS) and out["probe_stopped_at"] == 250
        assert out["saves"] == []  # this run's sweep/ has no save line
        assert (out["final_step"], out["final_val_loss"], out["n_val_points"]) == (250, 4.09567, 3)
        assert out["gpu_memory_used_max_mib"] is None and out["gpu_memory_note"] is None
    with pytest.raises(L.LedgerError, match="not running"):
        SL.finish(tmp_path / "ledger", "new", "det", B1, K1, "7", 0, False)


def test_ledger_finish_of_the_full_run(tmp_path):
    rec = make_record(tmp_path, "full", job="8")
    SL.start(tmp_path / "ledger", rec)
    run = Path(rec["work_dir"])
    run.mkdir(parents=True)
    track3_log(run, [(s, "4.00000" if s < K1 else "3.27900") for s in S.eval_steps(B1, K1, 65_536_000)],
               code=NEW.read_bytes())
    (run / "gpu_memory.csv").write_text("t, 100, 81559, 0\nt, 40123, 81559, 97\n")
    (run / "sweep").mkdir()
    saves = [dict(kind="save", step=s, path=f"/c/step{s:06d}.pt", bytes=10 + s, sha256=f"{s:064x}", seconds=1.5)
             for s in SAVE_ARGS["full"]]
    (run / "sweep" / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in saves) + '{"kind": "sa')
    rid, status = SL.finish(tmp_path / "ledger", "full", "prod", B1, K1, "8", 0, False)
    out = SL.read_ledger(tmp_path / "ledger" / f"{rid}.json")
    assert (status, out["final_val_loss"], out["final_step"], out["gpu_memory_used_max_mib"]) == (
        "complete", 3.279, K1, 40123)
    assert out["saves"] == [{k: r[k] for k in ("step", "path", "bytes", "sha256")} for r in saves]


def test_ledger_latest_and_retry_of(tmp_path):
    d = tmp_path / "ledger"
    assert SL.latest(d, "det") is None
    for job, checks in (("100", ("orig", "new", "e25")), ("101", ("orig",))):
        for c in checks:
            SL.start(d, make_record(tmp_path / job, c, job=job, ledger_dir=d, retry_of_job="100" if job == "101" else None))
    job, first, complete, statuses = SL.latest(d, "det")
    assert (job, complete) == ("101", False) and first.endswith("_orig_det_B524288_K3250_j101")
    rec = SL.read_ledger(d / f"{first}.json")
    assert rec["retry_of"] == SL.run_id("orig", "det", B1, K1, "100") and rec["retry_of_job"] == "100"
    new = make_record(tmp_path / "x", "new", job="102", ledger_dir=d, retry_of_job="101")
    assert new["retry_of"] is None and new["retry_of_job"] == "101"  # job 101 never got to new


# ----------------------------------------------------------------------------- 10. the manifest

def write_bin(path, tokens):
    path.write_bytes(struct.pack("<3i", M.MAGIC, M.VERSION, tokens) + bytes(M.HEADER_BYTES - 12) + bytes(2 * tokens))


def test_manifest_of_103_train_files(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MIN_VAL_TOKENS", 40)
    d = tmp_path / "fineweb10B"
    d.mkdir()
    for name in M.expected_files(103):
        write_bin(d / name, 50)
    assert len(M.expected_files(103)) == 104 and M.expected_files(20) == M.EXPECTED
    out = tmp_path / "manifest_103.json"
    assert M.main([str(d), "--hf-revision", "rev", "--train-files", "103", "--out", str(out)]) == 0
    assert len(json.loads(out.read_text())["files"]) == 104
    assert json.loads((tmp_path / "manifest_103_meta.json").read_text())["manifest_sha256"] == L.sha256_file(out)
    assert not (tmp_path / "manifest.json").exists() and not (tmp_path / "manifest_meta.json").exists()
    # without the arguments: the 21 files of TODO1 are expected, so 104 fail and nothing is written
    code, message = M.write(d, "rev")
    assert code == 1 and "not exactly the 21 expected" in message and "unexpected ['fineweb_train_000021.bin'" in message
    assert not (tmp_path / "manifest.json").exists()
    (d / "fineweb_train_000050.bin").unlink()
    assert M.main([str(d), "--hf-revision", "rev", "--train-files", "103", "--out", str(tmp_path / "m2.json")]) == 1


# ----------------------------------------------------------------------------- the W&B upload

class FakeRun:
    def __init__(self, step=0):
        self.step, self.logged, self.summary, self.artifacts, self.url = step, [], {}, [], "https://wandb/run"

    def log(self, data, step):
        self.logged.append((step, data))

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        pass


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, path):
        self.files.append(path)


class FakeWandb:
    Artifact = FakeArtifact

    def __init__(self, step=0, fail=False):
        self.calls, self.step, self.fail = [], step, fail

    def init(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise RuntimeError("no network")
        self.run = FakeRun(self.step)
        return self.run


def finished_new_run(tmp_path):
    rec = make_record(tmp_path, "new", job="9")
    path = SL.start(tmp_path / "ledger", rec)
    run = Path(rec["work_dir"])
    fake_probe_run(run, SL.NEW_CODE)
    (run / "sweep").mkdir()
    rows = [dict(kind="eval", step=0, tokens=0, val_loss=10.8, train_time_s=0.0),
            dict(kind="lr", step=0, lr=[[0.7, 0.004, 0.015], [0.025]]),
            dict(kind="grad", step=0, tokens=0, batch_tokens=B1, first_mb_tokens=65536,
                 first_mb_sqsum=dict(adamw_g0=1.0, muon_g0=2.0), batch_sqsum=dict(adamw_g0=3.0, muon_g0=4.0),
                 update_norm=dict(adamw_g0=0.5, muon_g0=0.25), train_loss_first_mb=10.9, train_loss_batch=10.85),
            dict(kind="lr", step=1, lr=[[0.7, 0.004, 0.015], [0.025]])]
    (run / "sweep" / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "sweep" / "summary.json").write_text(json.dumps(dict(
        group_names=[["adamw_g0", "adamw_g1", "adamw_g2"], ["muon_g0"]], shard_plan=dict(discarded_tokens=123))))
    SL.finish(tmp_path / "ledger", "new", "det", B1, K1, "9", 0, False)
    return path, run


def test_wandb_upload_of_a_new_code_run(tmp_path, monkeypatch):
    path, run = finished_new_run(tmp_path)
    attach = tmp_path / "compare_orig_new.json"
    attach.write_text("{}\n")
    fake = FakeWandb(step=1)  # an earlier attempt had uploaded step 0
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert W.upload(path, [str(attach)]) == 0
    kw = fake.calls[0]
    rec = SL.read_ledger(path)
    assert (kw["id"], kw["name"], kw["resume"], kw["group"], kw["job_type"]) == (
        rec["run_id"], rec["run_id"], "allow", "exp03-step4-todo2", "step4_verify")
    assert [s for s, _ in fake.run.logged] == [1] and fake.run.logged[0][1] == {
        "lr/adamw_g0": 0.7, "lr/adamw_g1": 0.004, "lr/adamw_g2": 0.015, "lr/muon_g0": 0.025}
    assert fake.run.summary["consumed_tokens"] == 250 * B1 and fake.run.summary["planned_discarded_tokens"] == 123
    names = sorted(Path(f).name for f in fake.run.artifacts[0].files)
    assert names == ["abc.txt", "compare_orig_new.json", "metrics.jsonl", "pip_freeze.txt", "probe_meta.json",
                     "summary.json"]
    assert rec["wandb_status"] == "ok"
    assert W.upload(path) == 2  # ok: never uploaded again
    rows = W.history(rec)
    assert rows[0]["grad/batch_sqsum/muon_g0"] == 4.0 and rows[0]["val_loss"] == 10.8


def test_wandb_failure_is_recorded(tmp_path, monkeypatch):
    path, _ = finished_new_run(tmp_path)
    monkeypatch.setitem(sys.modules, "wandb", FakeWandb(fail=True))
    assert W.upload(path) == 1
    out = SL.read_ledger(path)
    assert out["wandb_status"] == "failed" and "no network" in out["wandb_error"] and out["status"] == "complete"


# ----------------------------------------------------------------------------- 11. the job scripts

SCRIPTS = ["todo2_fetch_data.sbatch", "todo2_det.sbatch", "todo2_full.sbatch", "todo2_submit.sh"]
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    *upload_track3_sweep_wandb.py) echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit ${FAKE_UPLOAD_EXIT:-0} ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
# torchrun --standalone --nproc_per_node=1 <script>: writes what the run would write in its directory
FAKE_TORCHRUN = """#!REALPY
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import torch
args = sys.argv[1:]
project = Path(os.environ["PROJECT"])
keep = ("SWEEP_", "PROBE_", "CUBLAS_", "TORCHINDUCTOR_", "TRITON_")
with open(project / "torchrun_calls.txt", "a") as f:
    f.write(json.dumps(dict(argv=args, cwd=os.getcwd(),
                            env={k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)})) + "\\n")
script = args[2]
sys.path.insert(0, str(Path(script).parent))
import track3_sweep_check as SC
import track3_sweep_common as S
check = Path.cwd().name.rsplit("_", 1)[0]
probe = script.endswith("track3_probe.py")
target = os.environ["PROBE_TARGET"] if probe else script
new = target.endswith("track3_sweep36.py")
B, K = 524288, 3250
differ = os.environ.get("FAKE_DIFFER") == check
steps = [0, 125, 250] if probe else S.eval_steps(B, K, 65536000)
vals = {0: 10.82584, 125: 4.58985 + (0.00001 if differ else 0), 250: 4.09567, K: float(os.environ.get("FAKE_FINAL", "3.279"))}
save_steps = [int(x) for x in os.environ["SWEEP_SAVE_STEPS"].split(",")] if "SWEEP_SAVE_STEPS" in os.environ else []
record = os.environ.get("SWEEP_RECORD") == "1"
Path("logs").mkdir()
with open("logs/0f0f.txt", "wb") as f:
    f.write(Path(target).read_bytes() + b"\\n" + ("=" * 100 + "\\nRunning PyTorch fake\\n" + "=" * 100 + "\\n").encode())
    if new:
        f.write(("sweep_config: " + json.dumps(dict(config=dict(record=record, save_steps=save_steps))) + "\\n").encode())
    for s in steps:
        f.write(f"step:{s}/{K} val_loss:{vals.get(s, 4.0):.5f} train_time:{s / 10:.3f}s step_avg:1.00ms\\n".encode())
if new:
    out = Path("sweep")
    out.mkdir()
    rows = []
    skip = os.environ.get("FAKE_NO_SAVE_" + check)
    for s in range(251 if probe else K + 1):
        if s in steps:
            rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=vals.get(s, 4.0), train_time_s=s / 10))
        if s in save_steps and str(s) != skip:
            d = Path(os.environ["SWEEP_SAVE_DIR"])
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"step{s:06d}.pt"
            torch.save(dict(step=s), path)
            rows.append(dict(kind="save", step=s, path=str(path), bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seconds=0.5))
        if s == K:
            break
        rows.append(dict(kind="lr", step=s, lr=[[SC.ref_lr(v, s, K) for v in g] for g in SC.REF_LR["36"]]))
        if s % 25 == 0 and record:
            rows.append(dict(kind="grad", step=s))
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(dict(finished=not probe, config=dict(
        batch_tokens=B, train_steps=K, eval_tokens=int(os.environ.get("SWEEP_EVAL_TOKENS", "65536000")),
        save_steps=save_steps),
        shard_plan=dict(consumed_tokens=K * B, discarded_tokens=17 * 385280))))
if probe:
    d = Path(os.environ["PROBE_OUT"])
    d.mkdir()
    for s in (0, 1, 2, 3, 10, 50, 125, 250):
        p = torch.full((3,), float(s)) + (1e-3 if differ and s == 10 else 0)
        torch.save(dict(s=s, optimizers=[dict(cls="AdamW", groups=[dict(config=dict(lr=0.7), params=[p], shapes=[[3]],
                                                                          dtypes=["torch.float32"], state=[{}])])]),
                   d / f"s{s:06d}.pt")
    (d / "probe_meta.json").write_text(json.dumps(dict(stopped_at=250)))
else:
    # the job starts nvidia-smi just after torchrun; wait (at most 5 s) for its first samples, as a real run would
    gpu = Path("gpu_memory.csv")
    for _ in range(100):
        if gpu.exists() and gpu.stat().st_size:
            break
        time.sleep(0.05)
(project / "torchrun_started").touch()
# a child process, as the real workers are: the job's USR1 trap sends SIGTERM to the children of torchrun
if subprocess.run(["sleep", os.environ.get("FAKE_SLEEP", "0")]).returncode != 0:
    sys.exit(143)
sys.exit(int(os.environ.get("FAKE_EXIT_" + check, "0")))
""".replace("REALPY", sys.executable)
FAKE_NVIDIA_SMI = """#!/bin/sh
case " $* " in
    *" -l "*) echo "$*" >> "$PROJECT/nvidia_smi_loops.txt"; printf 't, 1024, 81559, 0\\nt, 40123, 81559, 97\\n'; exec sleep 600 ;;
    *) echo 'NVIDIA H100 80GB HBM3, 81559 MiB, 570.86.15' ;;
esac
"""
FAKE_SQUEUE = """#!/bin/sh
case " $* " in
    *" -j "*) echo "${FAKE_LIMIT:-2:00:00}" ;;
    *) [ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE" ;;
esac
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
n=$(wc -l < "$CALLS" | tr -d ' ')
echo "Submitted batch job 900$n"
"""
FAKE_SACCT = """#!/bin/sh
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
JOB = "4321"
COPIED = ["track3_log.py", "track3_ledger.py", "track3_data_manifest.py", "track3_sweep_ledger.py",
          "track3_sweep_common.py", "track3_sweep36.py", "track3_probe.py", "track3_probe_compare.py",
          "track3_sweep_check.py", "upload_track3_sweep_wandb.py"]


class Tree:
    """A git repository with the TODO2 files, a $PROJECT and a bin/ of stand-ins."""

    def __init__(self, tmp):
        self.tmp, self.repo, self.bin, self.project = tmp, tmp / "repo", tmp / "bin", tmp / "project"
        for rel in [f"scripts/{n}" for n in COPIED] + [f"experiments/exp03_track3_baseline/{n}"
                                                       for n in SCRIPTS + ["todo2_check.py"]]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        self.commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        (self.project / "data" / "track3" / "fineweb10B").mkdir(parents=True)
        (self.project / "data" / "track3" / "manifest_103.json").write_text('{"files": []}\n')
        self.bin.mkdir()
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN),
                           (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI), (self.bin / "squeue", FAKE_SQUEUE),
                           (self.bin / "sbatch", FAKE_SBATCH), (self.bin / "sacct", FAKE_SACCT)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "FAKE_", "SWEEP_", "PROBE_", "CUBLAS_"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB, PROJECT=str(self.project), USER="u",
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=300)

    def lines(self, name):
        path = self.project / name
        return path.read_text().splitlines() if path.exists() else []

    def torchrun_calls(self):
        return [json.loads(x) for x in self.lines("torchrun_calls.txt")]

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def work(self, name="exp03-todo2-det", job=JOB):
        return self.project / "runs" / "exp03" / f"{name}_j{job}"


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_headers():
    for name in ("todo2_det.sbatch", "todo2_full.sbatch"):
        text = (EXP / name).read_text().splitlines()
        for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                     "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
            assert line in text, (name, line)
        assert not any(x.startswith("#SBATCH --time") for x in text)  # given by todo2_submit.sh
    data = (EXP / "todo2_fetch_data.sbatch").read_text().splitlines()
    for line in ["#SBATCH --gpus=v100-32:1", "#SBATCH --time=01:00:00", "#SBATCH --no-requeue"]:
        assert line in data


def dry_lines(out, prefix):
    return [x for x in out.splitlines() if x.startswith(prefix)]


def run_line(line):
    """'DRY_RUN: run <c>: cd <dir> && env K=V ... argv...' -> (dir, {K: V}, argv)."""
    head, cmd = line.split(" && env ", 1)
    words = shlex.split(cmd)  # undoes printf %q, which bash 3.2 also applies to commas
    env = dict(w.split("=", 1) for w in words if "=" in w and not w.startswith("--"))
    return head.split(": cd ", 1)[1], env, [w for w in words if "=" not in w or w.startswith("--")]


def test_det_dry_run_commands(tree):
    res = tree.run("todo2_det.sbatch", "det", CAP_H="2", CUBLAS_WORKSPACE_CONFIG=":16:8", SWEEP_RECORD="0",
                   PROBE_STEPS="0,1")
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the commands of the report (pytest -s)
    out = res.stdout.splitlines()
    export = out.index("DRY_RUN: exported before every process: CUBLAS_WORKSPACE_CONFIG=:4096:8")
    runs = dry_lines(res.stdout, "DRY_RUN: run ")
    assert len(runs) == 3 and all(out.index(r) > export for r in runs)
    parsed = {r.split(":", 2)[1].split()[1]: run_line(r) for r in runs}
    work = tree.work()
    caches = set()
    for c, (cwd, env, argv) in parsed.items():
        assert cwd == f"{work}/{c}_det"
        assert argv[0].endswith("/envs/soap/bin/torchrun") and argv[1:] == [
            "--standalone", "--nproc_per_node=1", f"{tree.repo}/scripts/track3_probe.py"]
        assert (env["PROBE_OUT"], env["PROBE_DETERMINISTIC"]) == (f"{cwd}/probe", "1")
        assert env["TORCHINDUCTOR_CACHE_DIR"] == f"{cwd}/inductor_cache" and env["TRITON_CACHE_DIR"] == f"{cwd}/triton_cache"
        caches.add(env["TORCHINDUCTOR_CACHE_DIR"])
        assert "PROBE_STEPS" not in env and "PROBE_STOP" not in env
    assert len(caches) == 3
    assert parsed["orig"][1]["PROBE_TARGET"] == f"{tree.repo}/third_party/modded_nanogpt/track3_36_muon.py"
    assert not any(k.startswith("SWEEP_") for k in parsed["orig"][1])
    sweep = {c: {k: v for k, v in parsed[c][1].items() if k.startswith("SWEEP_") and not k.startswith("SWEEP_SAVE_")}
             for c in ("new", "e25")}
    assert sweep["new"] == dict(SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_RECORD="1")
    assert sweep["e25"] == dict(sweep["new"], SWEEP_EVAL_TOKENS="13107200")
    assert parsed["new"][1]["PROBE_TARGET"] == parsed["e25"][1]["PROBE_TARGET"] == f"{tree.repo}/scripts/track3_sweep36.py"
    compares = dry_lines(res.stdout, "DRY_RUN: compare:")
    assert [c.split("track3_probe_compare.py ")[1].strip() for c in compares] == [
        f"{work}/orig_det {work}/new_det --out {work}/compare_orig_new.json --check-records",
        f"{work}/new_det {work}/e25_det --out {work}/compare_new_e25.json --check-records"]
    ledgers = dry_lines(res.stdout, "DRY_RUN: ledger new:")
    assert " --eval-tokens 65536000 --record-tokens 13107200 --record-enabled 1 " in ledgers[0]
    assert "DRY_RUN: nothing was run" in res.stdout and not tree.ledger.exists() and not (tree.project / "runs").exists()
    assert tree.lines("torchrun_calls.txt") == []


def test_diag_dry_run_and_refusals(tree):
    res = tree.run("todo2_det.sbatch", "diag", "--ref-job", "77", CAP_H="2")
    assert res.returncode == 1 and "exp03-todo2-det_j77/orig_det/probe is missing" in res.stderr
    ref = tree.work(job="77") / "orig_det" / "probe"
    ref.mkdir(parents=True)
    res = tree.run("todo2_det.sbatch", "diag", "--ref-job", "77", CAP_H="2")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    runs = {r.split(":", 2)[1].split()[1]: run_line(r) for r in dry_lines(res.stdout, "DRY_RUN: run ")}
    assert set(runs) == {"origrep", "new0"}
    assert {k: v for k, v in runs["new0"][1].items() if k.startswith("SWEEP_") and not k.startswith("SWEEP_SAVE_")} == dict(
        SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_RECORD="0")
    work = tree.work("exp03-todo2-diag")
    assert [c.split("track3_probe_compare.py ")[1].strip() for c in dry_lines(res.stdout, "DRY_RUN: compare:")] == [
        f"{ref.parent} {work}/origrep_det --out {work}/compare_orig_origrep.json",
        f"{ref.parent} {work}/new0_det --out {work}/compare_orig_new0.json --check-records"]
    for args, extra, message in ((("diag",), dict(CAP_H="2"), "usage"), (("det", "x"), dict(CAP_H="2"), "usage"),
                                 (("det",), dict(), "CAP_H must be"),
                                 (("det",), dict(CAP_H="2", FAKE_LIMIT="5:00:00"), "time limit is '5:00:00'"),
                                 (("det",), dict(CAP_H="2", RETRY_OF="abc"), "RETRY_OF must be")):
        res = tree.run("todo2_det.sbatch", *args, **extra)
        assert res.returncode == 1 and message in res.stderr, (args, res.stderr)


def test_full_dry_run_command(tree):
    res = tree.run("todo2_full.sbatch", CAP_H="2", CUBLAS_WORKSPACE_CONFIG=":4096:8", SWEEP_EVAL_TOKENS="1")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout
    (line,) = dry_lines(res.stdout, "DRY_RUN: run full:")
    cwd, env, argv = run_line(line)
    work = tree.work("exp03-todo2-full")
    assert cwd == f"{work}/full_prod" and "track3_probe.py" not in line and "CUBLAS" not in line
    assert argv[1:] == ["--standalone", "--nproc_per_node=1", f"{tree.repo}/scripts/track3_sweep36.py"]
    assert {k: v for k, v in env.items() if not k.startswith("SWEEP_SAVE_")} == dict(
        SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_RECORD="1",
        TORCHINDUCTOR_CACHE_DIR=f"{cwd}/inductor_cache", TRITON_CACHE_DIR=f"{cwd}/triton_cache")
    assert f"DRY_RUN: check: {tree.project}/envs/soap/bin/python scripts/track3_sweep_check.py {cwd}/sweep > " \
           f"{work}/sweep_check.json" in res.stdout
    assert f"> {cwd}/gpu_memory.csv (until torchrun ends)" in res.stdout and not tree.ledger.exists()


def test_det_real_run_writes_ledgers_compares_and_uploads(tree):
    res = tree.run("todo2_det.sbatch", "det", dry=False, CAP_H="2", SLURM_JOB_NAME="exp03-todo2-det",
                   CUBLAS_WORKSPACE_CONFIG=":16:8", SWEEP_EVAL_TOKENS="1", PROBE_STOP="3")
    assert res.returncode == 0, res.stdout + res.stderr
    calls = tree.torchrun_calls()
    work = tree.work()
    assert [Path(c["cwd"]).name for c in calls] == ["orig_det", "new_det", "e25_det"]
    assert all(c["env"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" for c in calls)
    # only the job's own settings reach the runs: those of the submitting shell are dropped
    assert sorted(calls[0]["env"]) == ["CUBLAS_WORKSPACE_CONFIG", "PROBE_DETERMINISTIC", "PROBE_OUT", "PROBE_SEED",
                                       "PROBE_TARGET", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"]
    assert "SWEEP_EVAL_TOKENS" not in calls[1]["env"] and calls[2]["env"]["SWEEP_EVAL_TOKENS"] == "13107200"
    assert len({c["env"]["TORCHINDUCTOR_CACHE_DIR"] for c in calls}) == 3
    for c in ("orig", "new", "e25"):
        rec = SL.read_ledger(tree.ledger / f"{SL.run_id(c, 'det', B1, K1, JOB)}.json")
        assert (rec["status"], rec["code_in_log_matches"], rec["probe_stopped_at"]) == ("complete", True, 250)
        assert rec["protocol_revision"] == tree.commit and rec["work_dir"] == str(work / f"{c}_det")
        assert os.readlink(work / f"{c}_det" / "data" / "fineweb10B") == str(tree.project / "data/track3/fineweb10B")
    on, ne = (json.loads((work / f).read_text()) for f in ("compare_orig_new.json", "compare_new_e25.json"))
    assert on["verdict"] == ne["verdict"] == "pass" and on["records_b"]["ok"] is ne["records_b"]["ok"] is True
    assert on["records_b"]["save_steps"] == ne["records_b"]["save_steps"] == [125, 250]
    for c in ("new", "e25"):
        assert sorted(p.name for p in (work / f"{c}_det" / "ckpt").iterdir()) == ["step000125.pt", "step000250.pt"]
        rec = SL.read_ledger(tree.ledger / f"{SL.run_id(c, 'det', B1, K1, JOB)}.json")
        assert [s["step"] for s in rec["saves"]] == [125, 250] and rec["save_dir"] == str(work / f"{c}_det" / "ckpt")
    uploads = tree.lines("upload_calls.txt")
    assert len(uploads) == 3 and uploads[1].endswith(f"--attach {work}/compare_orig_new.json")
    assert uploads[2].endswith(f"--attach {work}/compare_new_e25.json") and "--attach" not in uploads[0]
    # the condition to submit B_full holds now, and the submit script sees it
    assert G.gate_full(tree.ledger)[0] is True
    res = tree.run("todo2_submit.sh", "full")
    assert res.returncode == 0, res.stdout + res.stderr
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo2-full --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF= "
        "experiments/exp03_track3_baseline/todo2_full.sbatch"]
    res = tree.run("todo2_submit.sh", "det")
    assert res.returncode == 1 and "use: todo2_submit.sh retry det" in res.stderr
    res = tree.run("todo2_submit.sh", "retry", "det")
    assert res.returncode == 1 and "is complete; there is nothing to retry" in res.stderr


def test_det_a_difference_is_a_result_and_blocks_full(tree):
    res = tree.run("todo2_det.sbatch", "det", dry=False, CAP_H="2", FAKE_DIFFER="new")
    assert res.returncode == 0, res.stdout + res.stderr
    out = json.loads((tree.work() / "compare_orig_new.json").read_text())
    assert out["verdict"] == "fail" and out["first_difference"]["s"] == 10 and out["val_loss"]["differing_steps"] == [125]
    assert json.loads((tree.work() / "compare_new_e25.json").read_text())["verdict"] == "fail"
    holds, text = G.gate_full(tree.ledger)
    assert holds is False and "  compare_orig_new.json: fail" in text
    res = tree.run("todo2_submit.sh", "full")
    assert res.returncode == 1 and "does not hold" in res.stderr and dry_lines(res.stdout, "DRY_RUN: sbatch") == []


def test_det_stops_after_a_run_that_is_not_complete(tree):
    res = tree.run("todo2_det.sbatch", "det", dry=False, CAP_H="2", FAKE_EXIT_new="1")
    assert res.returncode == 1 and "new is complete (torchrun exit 1); the runs after it are not started" in res.stderr
    assert [Path(c["cwd"]).name for c in tree.torchrun_calls()] == ["orig_det", "new_det"]
    assert sorted(p.name.split("_muon36_")[1].split("_")[0] for p in tree.ledger.iterdir()) == ["new", "orig"]
    assert not (tree.work() / "compare_orig_new.json").exists() and len(tree.lines("upload_calls.txt")) == 2
    assert G.gate_full(tree.ledger)[0] is False
    res = tree.run("todo2_submit.sh", "retry", "det")
    assert res.returncode == 0, res.stderr
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [
        f"DRY_RUN: sbatch --job-name=exp03-todo2-det --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF={JOB} "
        "experiments/exp03_track3_baseline/todo2_det.sbatch det"]


def test_det_usr1_stops_the_run_and_the_rest(tree):
    proc = subprocess.Popen(["/bin/bash", "experiments/exp03_track3_baseline/todo2_det.sbatch", "det"],
                            cwd=tree.repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=tree.env(False, dict(CAP_H="2", FAKE_SLEEP="600")))
    started = tree.project / "torchrun_started"
    deadline = time.time() + 120
    while not started.exists() and time.time() < deadline and proc.poll() is None:
        time.sleep(0.05)
    assert started.exists(), proc.communicate()
    time.sleep(0.3)
    proc.send_signal(signal.SIGUSR1)
    out, err = proc.communicate(timeout=120)
    assert proc.returncode == 1, out + err
    rec = SL.read_ledger(tree.ledger / f"{SL.run_id('orig', 'det', B1, K1, JOB)}.json")
    assert rec["stopped_cap"] is True and rec["status"] == "complete"  # its saves were all written before the signal
    assert [Path(c["cwd"]).name for c in tree.torchrun_calls()] == ["orig_det"]


def test_full_real_run(tree):
    res = tree.run("todo2_full.sbatch", dry=False, CAP_H="2", SLURM_JOB_NAME="exp03-todo2-full",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stdout + res.stderr
    (call,) = tree.torchrun_calls()
    assert "CUBLAS_WORKSPACE_CONFIG" not in call["env"] and not any(k.startswith("PROBE_") for k in call["env"])
    assert call["argv"] == ["--standalone", "--nproc_per_node=1", f"{tree.repo}/scripts/track3_sweep36.py"]
    rec = SL.read_ledger(tree.ledger / f"{SL.run_id('full', 'prod', B1, K1, JOB)}.json")
    assert (rec["status"], rec["final_val_loss"], rec["gpu_memory_used_max_mib"]) == ("complete", 3.279, 40123)
    check = json.loads((tree.work("exp03-todo2-full") / "sweep_check.json").read_text())
    assert check["verdict"] == "pass" and check["n_lr_lines"] == K1
    assert [s["step"] for s in check["saves"] if s["ok"]] == list(SAVE_ARGS["full"])
    assert [s["step"] for s in rec["saves"]] == list(SAVE_ARGS["full"])
    assert len(tree.lines("upload_calls.txt")) == 1


def test_submit_dry_run_data_det_and_refusals(tree):
    sacct = "\n".join(["100|exp03-todo2-data|00:06:00|billing=1,gres/gpu:v100-32=1,gres/gpu=1",
                       "101|exp03-todo2-det|01:00:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1",
                       "102|exp03-todo1-muon36-r1|02:00:00|gres/gpu:h100-80=1"])
    res = tree.run("todo2_submit.sh", "data", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo2-data experiments/exp03_track3_baseline/todo2_fetch_data.sbatch"]
    assert "  spent: 2.10 SU" in res.stdout and "exp03-todo1" not in res.stdout
    assert "caps of the jobs to submit now: 1.00 SU" in res.stdout and "13 SU" in res.stdout
    res = tree.run("todo2_submit.sh", "det")
    assert res.returncode == 0, res.stderr
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo2-det --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF= "
        "experiments/exp03_track3_baseline/todo2_det.sbatch det"]
    assert "caps of the jobs to submit now: 4.00 SU" in res.stdout and "do not pull" in res.stdout
    res = tree.run("todo2_submit.sh", "det", FAKE_QUEUE="555 exp03-todo2-det PENDING 0:00 2:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    res = tree.run("todo2_submit.sh", "full")
    assert res.returncode == 1 and "not met: no det ledger" in res.stdout and dry_lines(res.stdout, "DRY_RUN: sbatch") == []
    res = tree.run("todo2_submit.sh", "diag", "--ref-job", "5")
    assert res.returncode == 1 and "orig of the det job 5" in res.stderr
    for args in (("retry", "data"), ("retry",), ("diag",), ("full", "x"), ("seed",)):
        res = tree.run("todo2_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args
    (tree.repo / "new.txt").write_text("x")
    res = tree.run("todo2_submit.sh", "det")
    assert res.returncode == 1 and "not clean" in res.stderr


def test_submit_asks_before_a_real_submission(tree):
    res = tree.run("todo2_submit.sh", "data", dry=False, stdin="no\n")
    assert res.returncode == 1 and tree.sbatch_calls() == []
    res = tree.run("todo2_submit.sh", "det", dry=False, stdin="yes\n")
    assert res.returncode == 0 and "exp03-todo2-det 9001" in res.stdout


def test_fetch_dry_run(tree):
    res = tree.run("todo2_fetch_data.sbatch")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    assert "/data/track3/cached_fineweb10B.py 103" in res.stdout
    (line,) = dry_lines(res.stdout, "DRY_RUN: manifest:")
    assert line.endswith(f"--train-files 103 --out {tree.project}/data/track3/manifest_103.json")
    assert "DRY_RUN: nothing was copied or downloaded" in res.stdout


def test_fetch_compares_with_the_todo1_manifest(tmp_path):
    """The comparison snippet of todo2_fetch_data.sbatch, run on two small manifests."""
    text = (EXP / "todo2_fetch_data.sbatch").read_text()
    snippet = text.split("AGAINST_TODO1_PY='", 1)[1].split("\n'\n", 1)[0]
    old = dict(hf_revision="889765ea", files=[dict(name="a.bin", sha256="1", bytes=3), dict(name="b.bin", sha256="2",
                                                                                            bytes=3)])
    new = dict(hf_revision="ffff", files=[dict(name="a.bin", sha256="1", bytes=3), dict(name="b.bin", sha256="9",
                                                                                        bytes=3)])
    paths = []
    for name, m in (("old.json", old), ("new.json", new)):
        (tmp_path / name).write_text(json.dumps(m))
        paths.append(str(tmp_path / name))
    res = subprocess.run([sys.executable, "-c", snippet, *paths], capture_output=True, text=True, check=True)
    assert "WARNING: hf revision ffff differs from that of manifest.json, 889765ea" in res.stdout
    assert "WARNING: b.bin differs from manifest.json" in res.stdout and "1 of the 2 files" in res.stdout


# ----------------------------------------------------------------------------- 12. the save steps (revision 1)

def test_save_steps_equal_of_the_spec():
    assert S.save_steps_equal(3250, 8) == [407, 813, 1219, 1625, 2032, 2438, 2844, 3250] == list(SAVE_ARGS["full"])
    assert SL.FULL_SAVE == tuple(S.save_steps_equal(3250, 8)) and SL.DET_SAVE == (125, 250)
    rnd = random.Random(8)
    for K, n in [(10**18 + 7, 3), (2**60 + 1, 8), (7, 8)] + [(rnd.randrange(1, 10**6), rnd.randrange(1, 20))
                                                              for _ in range(200)]:
        assert S.save_steps_equal(K, n) == [ceil_fraction(K * j, n) for j in range(1, n + 1)], (K, n)
    # float division would round here: ceil(K / 3) with K = 10**18 + 7
    assert S.save_steps_equal(10**18 + 7, 3)[0] == 333333333333333336
    for bad in ((3250.0, 8), (3250, 0), (True, 8)):
        with pytest.raises(ValueError):
            S.save_steps_equal(*bad)


def test_save_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = S.load_config(env_of(SWEEP_SAVE_STEPS="125,250", SWEEP_SAVE_DIR=str(tmp_path / "ckpt")), ["c"])
    assert (cfg.save_steps, cfg.save_dir) == ((125, 250), str(tmp_path / "ckpt"))
    assert S.save_steps(cfg, K1) == {125, 250}
    assert json.loads(S.config_line(cfg)[len("sweep_config: "):])["config"]["save_steps"] == [125, 250]
    cfg = S.load_config(env_of(SWEEP_SAVE_STEPS="3250", SWEEP_SAVE_DIR="ckpt"), ["c"])
    assert S.save_steps(cfg, K1) == {3250}
    none = S.load_config(env_of(), ["c"])
    assert (none.save_steps, none.save_dir, S.save_steps(none, K1)) == ((), None, set())
    (tmp_path / "there").mkdir()
    for env, message in (
            (dict(SWEEP_SAVE_STEPS="125,3251", SWEEP_SAVE_DIR="d"), "3251, more than SWEEP_TRAIN_STEPS 3250"),
            (dict(SWEEP_SAVE_STEPS="125,125", SWEEP_SAVE_DIR="d"), "duplicates"),
            (dict(SWEEP_SAVE_STEPS="250,125", SWEEP_SAVE_DIR="d"), "not ascending"),
            (dict(SWEEP_SAVE_STEPS="0,125", SWEEP_SAVE_DIR="d"), "positive integers"),
            (dict(SWEEP_SAVE_STEPS="", SWEEP_SAVE_DIR="d"), "positive integers"),
            (dict(SWEEP_SAVE_STEPS="125,250"), "SWEEP_SAVE_DIR is required"),
            (dict(SWEEP_SAVE_STEPS="125,250", SWEEP_SAVE_DIR=""), "SWEEP_SAVE_DIR is required"),
            (dict(SWEEP_SAVE_STEPS="125,250", SWEEP_SAVE_DIR=str(tmp_path / "there")), "exists"),
            (dict(SWEEP_SAVE_DIR="d"), "without SWEEP_SAVE_STEPS")):
        with pytest.raises(SystemExit, match=message):
            S.load_config(env_of(**env), ["c"])
    assert not (tmp_path / "d").exists() and not (tmp_path / "sweep").exists()
    with pytest.raises(ValueError):
        S.save_steps(cfg, 3000)


# ----------------------------------------------------------------------------- 13. the save (revision 1)

def reference_position(sizes, B, step):
    """#36 lines 43-51 on the shard lengths after `step` batches: (index of the shard loaded, pos)."""
    file_iter = iter(enumerate(sizes))
    (i, tokens), pos = next(file_iter), 0
    for _ in range(step):
        if pos + B + 1 >= tokens:
            (i, tokens), pos = next(file_iter), 0
        pos += B
    return i, pos


def weights_and_states(model, opts):
    return [x for x in state_bytes(model, opts) if x[0] != "g"]


def test_save_reads_only_and_loads_back_bit_for_bit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    B, K = 6 * 4, 12
    sizes = [3 * B + 1, 3 * B + 5, 4 * B, 7 * B]  # the loader switches after 2, then after 3 more batches
    plan = S.shard_plan(shards(tmp_path, sizes), B, K)
    for step in range(K + 1):
        i, pos = reference_position(sizes, B, step)
        assert S.data_position(plan, step) == dict(shard=i, file=plan["shards"][i]["file"], pos=pos), step
    assert [S.data_position(plan, s)["shard"] for s in (2, 3, 5, 6)] == [0, 1, 1, 2]
    assert [S.data_position(plan, s) for s in (5, 6)] == [dict(shard=1, file=plan["shards"][1]["file"], pos=3 * B),
                                                          dict(shard=2, file=plan["shards"][2]["file"], pos=B)]
    torch.manual_seed(0)
    model = Tiny()
    opts = optimizers_36(model)
    cfg = S.Config(B, K, B, B, True, str(tmp_path / "sweep"), (4, 5), str(tmp_path / "ckpt"))
    rec = S.Recorder(cfg, opts, B, K, plan, S.eval_steps(B, K, B), S.record_steps(B, K, B), lambda *a, **k: None)
    for step in range(4):
        train_step(model, opts, step, *batch(step))
    model(*batch(9)).backward()  # gradients present at the save, so that they are checked too
    before, rng, backend = state_bytes(model, opts), torch.get_rng_state(), S.backend_settings()
    rec.save(4, model)
    # (a) nothing is written, no random number is drawn, no backend setting is changed
    same_bytes(before, state_bytes(model, opts))
    assert torch.equal(rng, torch.get_rng_state()) and S.backend_settings() == backend
    path = tmp_path / "ckpt" / "step000004.pt"
    assert sorted(p.name for p in path.parent.iterdir()) == ["step000004.pt"]
    # (b) a new model and new optimizers take the save back bit for bit
    payload = torch.load(path, map_location="cpu", weights_only=True)
    torch.manual_seed(1)
    fresh = Tiny()
    opts_f = optimizers_36(fresh)
    assert not all(torch.equal(p, q) for p, q in zip(model.parameters(), fresh.parameters()))
    fresh.load_state_dict(payload["model"])
    for o, sd in zip(opts_f, payload["optimizers"]):
        o.load_state_dict(sd)
    same_bytes(weights_and_states(model, opts), weights_and_states(fresh, opts_f))
    assert [type(o).__name__ for o in opts_f] == ["AdamW", "Mom"] and len(payload["optimizers"]) == 2
    # (c) the data position is the shard plan counted up to step batches, and the rest of the payload
    assert payload["data_position"] == S.data_position(plan, 4) == dict(
        shard=1, file=plan["shards"][1]["file"], pos=2 * B)
    assert (payload["step"], payload["batch_tokens"], payload["train_steps"]) == (4, B, K)
    assert payload["config"] == dict(batch_tokens=B, train_steps=K, eval_tokens=B, record_tokens=B, record=True,
                                     out=str(tmp_path / "sweep"), save_steps=(4, 5), save_dir=str(tmp_path / "ckpt"))
    assert payload["code_sha256"] == rec.files["code_sha256"] and payload["common_sha256"] == S.sha256_file(
        REPO / "scripts" / "track3_sweep_common.py")
    assert payload["torch"] == str(torch.__version__) and type(payload["torch"]) is str and payload["saved_at"]
    # (d) a failure before the rename leaves no step000005.pt and no temporary file
    def fail(*a):
        raise RuntimeError("disk full")
    monkeypatch.setattr(S.os, "replace", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        rec.save(5, model)
    monkeypatch.undo()
    assert sorted(p.name for p in path.parent.iterdir()) == ["step000004.pt"]
    with pytest.raises(SystemExit, match="exists"):
        rec.save(4, model)
    rec.finish()
    rows = [json.loads(r) for r in (tmp_path / "sweep" / "metrics.jsonl").read_text().splitlines()]
    (save,) = [r for r in rows if r["kind"] == "save"]
    assert save == dict(kind="save", step=4, path=str(path.resolve()), bytes=path.stat().st_size,
                        sha256=S.sha256_file(path), seconds=save["seconds"]) and save["seconds"] >= 0
    summary = json.loads((tmp_path / "sweep" / "summary.json").read_text())
    assert summary["save_steps"] == [4, 5] and summary["saves"] == [save]


def test_sweep_check_of_the_saves(tmp_path):
    out = write_lr_records(tmp_path / "sweep", B1, 40)
    summary = json.loads((out / "summary.json").read_text())
    summary["config"]["save_steps"] = [20, 40]
    (out / "summary.json").write_text(json.dumps(summary))
    result = SC.check(out)
    assert result["verdict"] == "fail" and "the saves of steps [20, 40] are missing" in result["reasons"][0]
    with open(out / "metrics.jsonl", "a") as f:
        for s in (20, 40):
            p = tmp_path / f"step{s:06d}.pt"
            p.write_bytes(bytes([s]) * 100)
            f.write(json.dumps(dict(kind="save", step=s, path=str(p), bytes=100, sha256=S.sha256_file(p),
                                    seconds=1.0)) + "\n")
    result = SC.check(out)
    assert result["verdict"] == "pass", result["reasons"]
    assert [x["ok"] for x in result["saves"]] == [True, True]
    (tmp_path / "step000040.pt").write_bytes(bytes([41]) * 100)
    result = SC.check(out)
    assert result["verdict"] == "fail" and [x["ok"] for x in result["saves"]] == [True, False]
    (tmp_path / "step000040.pt").unlink()
    assert SC.check(out)["saves"][1]["reason"] == "the file is missing"


# ----------------------------------------------------------------------------- 14. --check-records (revision 1)

def records_run(run, record, save_steps, kinds=("eval", "lr", "grad"), saves=None):
    """The sweep_config line and metrics.jsonl of a new-code run, with save lines and files for `saves`."""
    track3_log(run, VALS, config=dict(record=record, save_steps=list(save_steps)))
    (run / "sweep").mkdir(exist_ok=True)
    rows = [dict(kind=k, step=0) for k in kinds]
    for s in (save_steps if saves is None else saves):
        p = run / "ckpt" / f"step{s:06d}.pt"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x")
        rows.append(dict(kind="save", step=s, path=str(p), bytes=1, sha256="0" * 64, seconds=0.1))
    (run / "sweep" / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_compare_check_records_is_part_of_the_verdict(tmp_path):
    a, b = probe_pair(tmp_path)
    records_run(b, True, (1, 5))
    out = PC.compare(a, b, records=True)
    assert out["verdict"] == "pass" and out["records_b"]["ok"] is True, out["reasons"]
    # records on and no grad line
    records_run(b, True, (1, 5), kinds=("eval", "lr"))
    out = PC.compare(a, b, records=True)
    assert out["verdict"] == "fail" and out["records_b"]["problems"] == ["no grad line"]
    assert out["reasons"] == [f"the records of {b}: no grad line"]
    assert PC.compare(a, b)["verdict"] == "pass"  # without --check-records the records are not looked at
    # a save line missing, and a save file missing
    records_run(b, True, (1, 5), saves=(1,))
    out = PC.compare(a, b, records=True)
    assert out["verdict"] == "fail" and out["records_b"]["save_lines_missing"] == [5]
    records_run(b, True, (1, 5))
    (b / "ckpt" / "step000005.pt").unlink()
    out = PC.compare(a, b, records=True)
    assert out["verdict"] == "fail" and out["records_b"]["save_files_missing"] == [5]
    # records off (new0): no grad line is required, the saves still are
    records_run(b, False, (1, 5), kinds=("eval", "lr"))
    out = PC.compare(a, b, records=True)
    assert out["verdict"] == "pass" and out["records_b"]["required"] == ["eval", "lr"], out["reasons"]
    records_run(b, False, (1, 5), kinds=("eval",), saves=())
    out = PC.compare(a, b, records=True)
    assert out["verdict"] == "fail" and out["records_b"]["problems"] == ["no lr line", "no save line for steps [1, 5]"]
    # no sweep_config line in the log: the settings are not known, so the check fails
    track3_log(b, VALS)
    out = PC.compare(a, b, records=True)
    assert out["verdict"] == "fail" and "0 sweep_config lines" in out["records_b"]["problems"][0]


# ----------------------------------------------------------------------------- 15. the saves of the jobs (revision 1)

def test_saves_reach_the_runs_of_the_jobs(tree):
    res = tree.run("todo2_det.sbatch", "det", CAP_H="2", SWEEP_SAVE_STEPS="1", SWEEP_SAVE_DIR="/x")
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the commands of the report (pytest -s)
    parsed = {r.split(":", 2)[1].split()[1]: run_line(r) for r in dry_lines(res.stdout, "DRY_RUN: run ")}
    work = tree.work()
    for c in ("new", "e25"):
        assert parsed[c][1]["SWEEP_SAVE_STEPS"] == "125,250"
        assert parsed[c][1]["SWEEP_SAVE_DIR"] == f"{work}/{c}_det/ckpt"
    assert not any(k.startswith("SWEEP_") for k in parsed["orig"][1])
    (ledger,) = dry_lines(res.stdout, "DRY_RUN: ledger e25:")
    assert " ".join(shlex.split(ledger)).count(f" --save-steps 125,250 --save-dir {work}/e25_det/ckpt ") == 1
    assert "--save-steps" not in dry_lines(res.stdout, "DRY_RUN: ledger orig:")[0]
    (tree.work(job="77") / "orig_det" / "probe").mkdir(parents=True)
    res = tree.run("todo2_det.sbatch", "diag", "--ref-job", "77", CAP_H="2")
    assert res.returncode == 0, res.stderr
    parsed = {r.split(":", 2)[1].split()[1]: run_line(r) for r in dry_lines(res.stdout, "DRY_RUN: run ")}
    assert parsed["new0"][1]["SWEEP_SAVE_STEPS"] == "125,250"
    assert parsed["new0"][1]["SWEEP_SAVE_DIR"] == f"{tree.work('exp03-todo2-diag')}/new0_det/ckpt"
    assert not any(k.startswith("SWEEP_") for k in parsed["origrep"][1])

    res = tree.run("todo2_full.sbatch", CAP_H="2", SWEEP_SAVE_STEPS="1")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    rid = SL.run_id("full", "prod", B1, K1, JOB)
    (line,) = dry_lines(res.stdout, "DRY_RUN: run full:")
    _, env, _ = run_line(line)
    assert env["SWEEP_SAVE_STEPS"] == "407,813,1219,1625,2032,2438,2844,3250"
    assert env["SWEEP_SAVE_DIR"] == f"{tree.project}/checkpoints/{rid}/"
    (ledger,) = dry_lines(res.stdout, "DRY_RUN: ledger:")
    assert " ".join(shlex.split(ledger)).endswith(
        f" --save-steps 407,813,1219,1625,2032,2438,2844,3250 --save-dir {tree.project}/checkpoints/{rid}/")
    (tree.project / "checkpoints" / rid).mkdir(parents=True)
    res = tree.run("todo2_full.sbatch", CAP_H="2")
    assert res.returncode == 1 and f"checkpoints/{rid}/ exists; refusing to run" in res.stderr


def test_det_job_fails_the_comparison_if_a_save_is_missing(tree):
    res = tree.run("todo2_det.sbatch", "det", dry=False, CAP_H="2", FAKE_NO_SAVE_e25="250")
    assert res.returncode == 0, res.stdout + res.stderr  # a comparison that fails is a result
    work = tree.work()
    assert json.loads((work / "compare_orig_new.json").read_text())["verdict"] == "pass"
    ne = json.loads((work / "compare_new_e25.json").read_text())
    assert ne["verdict"] == "fail" and ne["records_b"]["save_lines_missing"] == [250]
    assert G.gate_full(tree.ledger)[0] is False


# ----------------------------------------------------------------------------- 16. the probe seed (revision 2)

# No seed of its own, as #36: the initial values come from whatever seed the process has.
SEED_TARGET = """
import torch
w = torch.nn.Parameter(torch.randn(5, 4))
b = torch.nn.Parameter(torch.empty(4).normal_(std=0.5))
opt = torch.optim.AdamW([w, b], lr=0.01)
for step in range(5):
    ((w @ b).tanh() ** 2).sum().backward()
    opt.step()
    opt.zero_grad()
"""


def seeded_probe(tmp_path, name, **env):
    (tmp_path / "target.py").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "target.py").write_text(SEED_TARGET)
    return run_probe(tmp_path, name, PROBE_DETERMINISTIC="1", CUBLAS_WORKSPACE_CONFIG=":4096:8", PROBE_STEPS="0,3",
                     PROBE_STOP="3", **env)


def probe_tensors(run, s):
    groups = torch.load(run / "probe" / f"s{s:06d}.pt", weights_only=True)["optimizers"][0]["groups"]
    return [p for g in groups for p in g["params"]]


def test_probe_seed_fixes_the_initial_values(tmp_path):
    runs = {}
    for name, seed in (("a", "1"), ("b", "1"), ("c", "2")):
        runs[name], res = seeded_probe(tmp_path, name, PROBE_SEED=seed)
        assert res.returncode == 0, res.stderr
        meta = json.loads((runs[name] / "probe" / "probe_meta.json").read_text())
        assert meta["seed"] == int(seed) and meta["deterministic"] is True and meta["stopped_at"] == 3
    a, b, c = (runs[n] / "probe" / "s000000.pt" for n in "abc")
    assert a.read_bytes() == b.read_bytes()
    xs, ys = probe_tensors(runs["a"], 0), probe_tensors(runs["b"], 0)
    assert len(xs) == len(ys) == 2 and all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(xs, ys))
    assert (runs["a"] / "probe" / "s000003.pt").read_bytes() == (runs["b"] / "probe" / "s000003.pt").read_bytes()
    assert a.read_bytes() != c.read_bytes()
    assert not any(torch.equal(x, y) for x, y in zip(probe_tensors(runs["a"], 0), probe_tensors(runs["c"], 0)))
    # the seed is set just before the code: its first random numbers are those of torch.manual_seed(1)
    torch.manual_seed(1)
    w = torch.randn(5, 4)
    assert torch.equal(probe_tensors(runs["a"], 0)[0], w)

    run, res = seeded_probe(tmp_path, "d")
    assert res.returncode != 0 and "PROBE_SEED is required with PROBE_DETERMINISTIC=1" in res.stderr
    assert not (run / "probe").exists()
    run, res = run_probe(tmp_path, "e", PROBE_STEPS="0,3", PROBE_STOP="3")  # PROBE_DETERMINISTIC=0: optional
    assert res.returncode == 0, res.stderr
    assert json.loads((run / "probe" / "probe_meta.json").read_text())["seed"] is None
    base = dict(PROBE_TARGET=str(tmp_path / "target.py"), PROBE_OUT=str(tmp_path / "new"), PROBE_DETERMINISTIC="0")
    assert P.settings(dict(base, PROBE_SEED="0")).seed == 0 and P.settings(base).seed is None
    assert P.settings(dict(base, PROBE_SEED=str(2**64 - 1))).seed == 2**64 - 1
    for bad in ("-1", "x", "1.0", "", str(2**64)):
        with pytest.raises(SystemExit, match="PROBE_SEED must be an integer"):
            P.settings(dict(base, PROBE_SEED=bad))


# ----------------------------------------------------------------------------- 17. the seed of the jobs (revision 2)

def test_probe_seed_reaches_every_observation_run_and_not_full(tree):
    res = tree.run("todo2_det.sbatch", "det", CAP_H="2", PROBE_SEED="7")
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the commands of the report (pytest -s)
    parsed = {r.split(":", 2)[1].split()[1]: run_line(r) for r in dry_lines(res.stdout, "DRY_RUN: run ")}
    (tree.work(job="77") / "orig_det" / "probe").mkdir(parents=True)
    res = tree.run("todo2_det.sbatch", "diag", "--ref-job", "77", CAP_H="2", PROBE_SEED="7")
    assert res.returncode == 0, res.stderr
    parsed.update({r.split(":", 2)[1].split()[1]: run_line(r) for r in dry_lines(res.stdout, "DRY_RUN: run ")})
    assert sorted(parsed) == sorted(["orig", "new", "e25", "origrep", "new0"])
    for c, (_, env, _) in parsed.items():
        assert (env["PROBE_SEED"], env["PROBE_DETERMINISTIC"]) == ("1", "1"), c
    ledgers = dry_lines(res.stdout, "DRY_RUN: ledger ")
    assert len(ledgers) == 2 and all(" ".join(shlex.split(x)).endswith(" --probe-seed 1") for x in ledgers)

    res = tree.run("todo2_full.sbatch", CAP_H="2", PROBE_SEED="7")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    (line,) = dry_lines(res.stdout, "DRY_RUN: run full:")
    assert "PROBE_" not in line and "--probe-seed" not in dry_lines(res.stdout, "DRY_RUN: ledger:")[0]

    # a real det job: the runs get the seed, the ledgers say probe:1
    res = tree.run("todo2_det.sbatch", "det", dry=False, CAP_H="2", PROBE_SEED="7")
    assert res.returncode == 0, res.stdout + res.stderr
    assert [c["env"]["PROBE_SEED"] for c in tree.torchrun_calls()] == ["1", "1", "1"]
    for c in ("orig", "new", "e25"):
        rec = SL.read_ledger(tree.ledger / f"{SL.run_id(c, 'det', B1, K1, JOB)}.json")
        assert (rec["seed_role"], rec["seed"]) == ("verify", "probe:1")


# ----------------------------------------------------------------------------- 18. invalid jobs (revision 2)

REASON = ("probe without a fixed seed: the initial weights differ across processes, so the comparison could not test "
          "the code (spec 10-2 revision 2)")


class TagRun:
    def __init__(self, rid, tags):
        self.id, self.tags, self.storage_id, self.calls = rid, list(tags), f"storage-{rid}", []

    def _exec(self, query, **kw):
        self.calls.append((query, kw))
        return {}


class TagWandb:
    """wandb with only Api().run(path), recording the tag mutations."""

    def __init__(self, fail_run=None, tags=("exp03",)):
        self.runs, self.fail_run, self.tags = {}, fail_run, tags

    def Api(self):
        return self

    def run(self, path):
        rid = path.rsplit("/", 1)[1]
        if rid == self.fail_run:
            raise RuntimeError("could not find run")
        self.runs[path] = TagRun(rid, self.tags)
        return self.runs[path]


def det_job(root, ledger, job, checks=("orig", "new", "e25"), verdicts=None):
    for c in checks:
        SL.start(ledger, make_record(root / job, c, job=job))
    for name, v in (verdicts or {}).items():  # the job's directory, the parent of the run directories
        (root / job / "runs").mkdir(parents=True, exist_ok=True)
        (root / job / "runs" / name).write_text(json.dumps(dict(verdict=v)))


def files_of(d):
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir())}


def test_invalidate_adds_three_fields_and_tags_wandb(tmp_path, monkeypatch, capsys):
    d = tmp_path / "ledger"
    det_job(tmp_path, d, "100")
    det_job(tmp_path, d, "101", checks=("orig",))
    nan = d / f"{SL.run_id('new', 'det', B1, K1, '100')}.json"
    rec = SL.read_ledger(nan)
    rec["final_val_loss"] = float("nan")
    L.write_ledger(nan, rec)
    before = files_of(d)
    fake = TagWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert SL.main(["invalidate", "--job", "100", "--reason", REASON, "--ledger-dir", str(d)]) == 0
    after = files_of(d)
    assert sorted(after) == sorted(before)  # no file made or removed
    mine = sorted(f"{SL.run_id(c, 'det', B1, K1, '100')}.json" for c in ("orig", "new", "e25"))
    for name in before:
        if name not in mine:
            assert after[name] == before[name]
            continue
        old, new = json.loads(before[name]), json.loads(after[name])
        assert set(new) - set(old) == {"invalid", "invalid_reason", "invalidated_at"}
        assert {k: v for k, v in new.items() if k in old} == old
        assert (new["invalid"], new["invalid_reason"]) == (True, REASON) and new["invalidated_at"]
        # the bytes of the record as it was, then the three keys
        assert after[name].startswith(before[name].rstrip(b"}\n"))
    assert json.loads(after[nan.name])["nonfinite_fields"] == ["final_val_loss"]
    rids = sorted(n[:-5] for n in mine)
    assert sorted(fake.runs) == [f"{SL.WANDB_ENTITY}/{SL.WANDB_PROJECT}/{r}" for r in rids]
    assert (SL.WANDB_ENTITY, SL.WANDB_PROJECT) == (W.ENTITY, W.PROJECT)
    for run in fake.runs.values():
        ((query, kw),) = run.calls
        assert kw == dict(id=run.storage_id, tags=["exp03", "invalid"]) and "config" not in query
    assert "WARNING" not in capsys.readouterr().err
    # a second time: refused, nothing written
    assert SL.main(["invalidate", "--job", "100", "--reason", REASON, "--ledger-dir", str(d)]) == 1
    assert "already marked" in capsys.readouterr().err and files_of(d) == after
    for args, message in ((["--job", "102"], "no ledger of job 102"), (["--job", "1x"], "must be a job id"),
                          (["--job", "101", "--reason", " "], "must say why")):
        argv = ["invalidate", *args, "--ledger-dir", str(d)]
        argv += [] if "--reason" in args else ["--reason", REASON]
        assert SL.main(argv) == 1 and message in capsys.readouterr().err
    assert files_of(d) == after


@pytest.mark.parametrize("failure", ["run", "import"])
def test_invalidate_writes_the_ledgers_if_wandb_fails(tmp_path, monkeypatch, capsys, failure):
    d = tmp_path / "ledger"
    det_job(tmp_path, d, "100")
    fake = TagWandb(fail_run=SL.run_id("new", "det", B1, K1, "100"))
    monkeypatch.setitem(sys.modules, "wandb", fake if failure == "run" else None)  # None: import fails
    assert SL.main(["invalidate", "--job", "100", "--reason", REASON, "--ledger-dir", str(d)]) == 0
    assert all(SL.read_ledger(p)["invalid"] is True for p in d.iterdir())
    err = capsys.readouterr().err
    if failure == "run":
        assert err.count("WARNING") == 1 and "the tag was not added (RuntimeError" in err
        assert len(fake.runs) == 2 and all(len(r.calls) == 1 for r in fake.runs.values())  # the others were tagged
    else:
        assert "WARNING: W&B is not reachable" in err


def test_latest_and_gate_full_ignore_invalid_jobs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", TagWandb())
    d = tmp_path / "ledger"
    det_job(tmp_path, d, "99", verdicts={"compare_orig_new.json": "pass", "compare_new_e25.json": "pass"})
    det_job(tmp_path, d, "100", verdicts={"compare_orig_new.json": "fail", "compare_new_e25.json": "fail"})
    assert SL.latest(d, "det")[0] == "100" and G.gate_full(d)[0] is False
    SL.invalidate(d, "100", REASON)
    assert SL.latest(d, "det")[0] == "99"
    holds, lines = G.gate_full(d)
    assert holds is True and lines[0].startswith("latest det job 99:")
    SL.invalidate(d, "99", REASON)
    assert SL.latest(d, "det") is None and SL.invalid_jobs(d, "det") == ["99", "100"]
    holds, lines = G.gate_full(d)
    assert holds is False and lines == [f"not met: no det ledger in {d} (invalid jobs ignored: 99, 100)"]
    assert SL.latest(d, "full") is None and SL.invalid_jobs(d, "full") == []


def test_submit_after_every_ledger_of_the_stage_is_invalid(tree, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", TagWandb())
    det_job(tree.tmp, tree.ledger, "49822575")
    res = tree.run("todo2_submit.sh", "det")
    assert res.returncode == 1 and "use: todo2_submit.sh retry det" in res.stderr
    SL.invalidate(tree.ledger, "49822575", REASON)
    res = tree.run("todo2_submit.sh", "det")
    assert res.returncode == 0, res.stderr
    assert "(invalid jobs ignored: 49822575)" in res.stdout
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [  # a new job: RETRY_OF is empty
        "DRY_RUN: sbatch --job-name=exp03-todo2-det --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF= "
        "experiments/exp03_track3_baseline/todo2_det.sbatch det"]
    res = tree.run("todo2_submit.sh", "retry", "det")
    assert res.returncode == 1 and "no earlier det job to retry" in res.stderr
    res = tree.run("todo2_submit.sh", "full")
    assert res.returncode == 1 and "invalid jobs ignored: 49822575" in res.stdout
    # a ledger that is not invalid refuses a new job, as before
    det_job(tree.tmp, tree.ledger, "49900000", checks=("orig",))
    res = tree.run("todo2_submit.sh", "det")
    assert res.returncode == 1 and "use: todo2_submit.sh retry det" in res.stderr and "_j49900000=" in res.stderr

    (tree.work(job="49900000") / "orig_det" / "probe").mkdir(parents=True)
    det_job(tree.tmp, tree.ledger, "49900001", checks=("origrep", "new0"))
    res = tree.run("todo2_submit.sh", "diag", "--ref-job", "49900000")
    assert res.returncode == 1 and "use: todo2_submit.sh retry diag" in res.stderr
    SL.invalidate(tree.ledger, "49900001", REASON)
    res = tree.run("todo2_submit.sh", "diag", "--ref-job", "49900000")
    assert res.returncode == 0, res.stderr
    assert dry_lines(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo2-diag --time=02:00:00 --export=ALL,CAP_H=2,RETRY_OF= "
        "experiments/exp03_track3_baseline/todo2_det.sbatch diag --ref-job 49900000"]
