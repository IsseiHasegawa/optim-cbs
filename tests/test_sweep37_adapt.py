"""Spec 11-4a sec. 8 item 12 (exp03 stream M stage 3): the stage-3 copy scripts/track3_sweep37_adapt.py differs from
scripts/track3_sweep37_tuned.py only within the lines of D1-D11 (sec. 10 N), its calls exist with their arguments, and
its loop, run on the CPU at a reduced size, gives sec. 7.1's twelve sub-runs that track3_muonh_s3_check.verify passes:
with B at "1x" the stage-2 copy's state, records and probe row bit for bit ((i)), at "1/4x" the scaled states ((i')),
the switches with their normalization ((ii)), Algorithm 1 ((iii)) and the simple schedule. CPU only, no GPU, no network.

The reduced size (sizes only, every rule the same): sequences of 6 tokens, microbatches of 2 sequences (12 tokens),
"1x" 48 tokens (B1, ROWS and T_STEP of track3_muonh_s3 keyed by 12, 24, 48, 96, 192 for 1/4x .. 4x), the probe every
480 tokens, an eval every 240 and a record every 96 tokens; tests/test_sweep37.py's 72-matrix model and small shards.
As there, the parts of the copies run here are taken from the files, with torch.distributed a stand-in at world size 1,
the @torch.compile line dropped and the loader's device "cuda" and pin_memory replaced for the CPU."""
import ast
import difflib
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.optim import AdamW

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sweep37 as T37  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_muonh_composite as COMP  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_check as CK  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402

OLD = REPO / "scripts" / "track3_sweep37_tuned.py"
NEW = REPO / "scripts" / "track3_sweep37_adapt.py"
OLD_SHA = "82e25267bf0fc4a1d329c8a9a28bd7eeb9d28a30be5065c1204fd099b964acc2"  # main 22541a1 (= 917183f)
FAKE_DIST = SimpleNamespace(get_world_size=lambda: 1, get_rank=lambda: 0, all_gather=lambda outs, t: None,
                            all_reduce=lambda t, op=None: None, barrier=lambda: None, broadcast=lambda t, src: None,
                            ReduceOp=SimpleNamespace(SUM="sum"))


# ----------------------------------------------------------------------------- 12. the difference (sec. 4, 10 N)

# Spec 11-4a sec. 4: the lines of the stage-2 copy (main 22541a1) that D1-D11 may change
RANGES = dict(D1=(1, 18), D2=(34, 37), D3=(56, 69), D4=(277, 288), D5a=(304, 304), D5=(338, 352), D6=(357, 366),
              D7=(367, 369), D7b=(383, 383), D8=(370, 382), D9=(384, 385), D10=(392, 461), D11=(462, 463))
# (old lines replaced (first, last) or the old line the new lines follow, lines removed, lines added): the hunks
HUNKS = [((2, 5), 4, 4), ((37, None), 0, 2), ((277, 281), 5, 3), ((284, 284), 1, 0), ((286, 286), 1, 1),
         ((304, 304), 1, 0), ((338, 342), 5, 9), ((350, 350), 1, 1), ((352, 352), 1, 1), ((357, 361), 5, 5),
         ((366, 369), 4, 5), ((375, 380), 6, 7), ((383, 385), 3, 3), ((392, 392), 1, 0), ((400, 400), 1, 2),
         ((403, 403), 1, 1), ((418, 418), 1, 1), ((420, 420), 1, 1), ((432, 432), 1, 1), ((436, 437), 2, 3),
         ((440, 441), 2, 1), ((446, 446), 1, 1), ((451, 451), 1, 5), ((453, 453), 1, 2), ((457, 457), 1, 1),
         ((460, 461), 2, 4), ((463, 463), 1, 1)]


def hunks():
    a, b = OLD.read_text().splitlines(), NEW.read_text().splitlines()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append(((i1 + 1, i2) if i2 > i1 else (i1, None), a[i1:i2], b[j1:j2]))
    return out


def inside(where):
    first, last = where[0], where[1] if where[1] is not None else where[0]
    return all(any(lo <= x <= hi for lo, hi in RANGES.values()) for x in range(first, last + 1))


def test_the_old_copy_is_main_22541a1s():
    assert S.sha256_file(OLD) == OLD_SHA and len(OLD.read_text().splitlines()) == 465


def test_the_copy_differs_only_within_d1_to_d11():
    got = hunks()
    assert [(w, len(r), len(a)) for w, r, a in got] == HUNKS
    assert all(inside(w) for w, _, _ in got), [w for w, _, _ in got if not inside(w)]
    assert len(NEW.read_text().splitlines()) - 465 == sum(a - r for _, r, a in HUNKS) == 11
    compile(NEW.read_text(), str(NEW), "exec")


def test_d1_d2_d3_the_docstring_imports_and_kept_loader():
    got = {w: (r, a) for w, r, a in hunks()}
    doc = got[(2, 5)][1]
    assert "spec 11-4a sec. 4" in doc[0] and "D1-D11" in doc[2] and "tests/test_sweep37_adapt.py" in doc[2] + doc[3]
    assert got[(37, None)][1] == ["import track3_muonh_s3 as S3", "import track3_muonh_composite as COMP"]
    old, new = OLD.read_text(), NEW.read_text()
    part = T37.between(OLD, "def distributed_data_generator", "\n\n######")
    assert part in T37.between(NEW, "def distributed_data_generator", "\n\n######")  # D3: unchanged, eval data only
    assert new.count("distributed_data_generator(") == 2 and 'S3.TokenLoader("data/fineweb10B/fineweb_train_*.bin"' \
        in new and old.count("distributed_data_generator(") == 3


def test_the_copys_order():
    text = NEW.read_text()
    order = ["s3cfg = S3.load_config()", "plan = S3.shard_bound(T, S3.B_MAX)", "res = cbs.reserved(plan)",
             "model = GPT(", "    B_start = S3.start_batch(s3cfg)", "    optimizers = [optimizer1, optimizer2]",
             "    def set_hparams(read, B_sched, B_actual):", "    train_loader = S3.TokenLoader(",
             "    rec = S3.AdaptRecorder(", "        hp_used = S3.hparams_record(", "    save_steps = S3.save_steps(",
             "    driver = S3.ProbeDriver(", "        if driver.eval_due(read, step):",
             "            rec.eval(step, val_loss, training_time, read)", "        if step in save_steps:",
             "        if read == T:\n            break", "        B_sched = driver.before_step(step, read)",
             "        B_actual = min(B_sched, T - read)", "        inputs, targets = train_loader.next(B_actual)",
             "        log_this = driver.record_due(read, step)", "            loss.backward()",
             "            if log_this: rec.microbatch(i, loss)", "            driver.trace_loss(loss)",
             "            dist.all_reduce(p.grad", "        if log_this: rec.full_batch(step)",
             "        driver.trace_before()", "                p.grad.mul_(S3.B1 / B_actual)",
             "        set_hparams(read, B_sched, B_actual)", "        driver.trace_after()", "        rec.lr(step)",
             "            opt.step()", "        if log_this: rec.after_step(step, read, B_actual)",
             "        model.zero_grad(set_to_none=True)", "        driver.after_step(step, read, B_sched, B_actual,",
             "        step, read = step + 1, read + B_actual", "    rec.finish()", "    driver.finish()",
             "dist.destroy_process_group()"]
    pos = [text.index(x) for x in order]
    assert pos == sorted(pos) and all(text.count(x) == 1 for x in order)
    assert "hooks." not in text and "train_steps" not in text.split("def distributed_data_generator")[1]


def test_the_copys_calls_exist_with_their_arguments():
    """Every S3.f(...), rec.f(...) and driver.f(...) of the copy exists and takes the arguments it is given."""
    S3._torch_parts()
    tree = ast.parse(NEW.read_text())
    owners = dict(S3=S3, rec=S3.AdaptRecorder, driver=S3.ProbeDriver, train_loader=S3.TokenLoader, sweep=S, cbs=C)
    seen = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                and n.func.value.id in owners:
            f = getattr(owners[n.func.value.id], n.func.attr)
            sig = inspect.signature(f)
            params = [p for p in sig.parameters.values() if p.name != "self"]
            required = [p for p in params if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD]
            required_kw = {p.name for p in params if p.default is p.empty and p.kind == p.KEYWORD_ONLY}
            kws = {k.arg for k in n.keywords}
            positional = [p for p in params if p.kind == p.POSITIONAL_OR_KEYWORD]
            assert len(required) <= len(n.args) <= len(positional), n.func.attr
            assert kws >= required_kw and kws <= {p.name for p in params}, n.func.attr
            seen.add((n.func.value.id, n.func.attr))
    assert {("driver", h) for h in ("eval_due", "before_step", "record_due", "trace_loss", "trace_before",
                                    "trace_after", "after_step", "finish")} <= seen
    assert {("rec", h) for h in ("eval", "save", "microbatch", "full_batch", "lr", "after_step", "finish")} <= seen


# ----------------------------------------------------------------------------- the reduced size

SEQ_LEN, MB_SEQ = T37.SEQ_LEN, T37.MB_SEQ
MB = SEQ_LEN * MB_SEQ  # 12 tokens a microbatch
B1S = 4 * MB  # "1x"
SCALED = dict(B1=B1S, MB_TOKENS=MB, B_MIN=MB, B_MAX=16 * MB, I_PROBE=10 * B1S, EVAL_TOKENS=5 * B1S,
              RECORD_TOKENS=2 * B1S)
REAL_B = (131072, 262144, 524288, 1048576, 2097152)


@pytest.fixture
def scaled(monkeypatch, tmp_path):
    """track3_muonh_s3 at the reduced size, the small shards in the current directory, a CPU torch.cuda.synchronize."""
    for k, v in SCALED.items():
        monkeypatch.setattr(S3, k, v)
    sizes = [MB * 2 ** i for i in range(5)]
    monkeypatch.setattr(S3, "ROWS", {b: S3.ROWS[r] for b, r in zip(sizes, REAL_B)})
    monkeypatch.setattr(S3, "T_STEP", {b: S3.T_STEP[r] for b, r in zip(sizes, REAL_B)})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.chdir(tmp_path)
    T37.write_small_shards(tmp_path)
    res = C.reserved(dict(pattern=C.TRAIN_PATTERN, shards_used=95), seqs=T37.PROBE_SEQS, seq_len=SEQ_LEN,
                     expected_blocks=T37.SMALL_BLOCKS)
    return SimpleNamespace(tmp=tmp_path, res=res, work=tmp_path / "job")


def init_model():
    """Tiny72 with #37's init (the copy's own lines), each matrix then set to the radius of its kind exactly, so that
    the radius check sees #37's ratios on matrices this small."""
    torch.manual_seed(0)
    model = T37.Tiny72()
    exec(T37.between(NEW, "    # initialize model parameters.", "    # create the optimizer(s)"), dict(model=model))
    with torch.no_grad():
        for name, p in model.named_parameters():
            k = COMP.kind_of(name)
            if k is not None:
                p.mul_(0.4 * COMP.RATIOS[k[1]] / p.norm())
    return model


def val_data():
    gen = torch.Generator().manual_seed(7)
    buf = torch.randint(0, T37.V, (4 * SEQ_LEN + 1,), generator=gen)
    return buf[:-1].to(torch.int32).view(-1, SEQ_LEN), buf[1:].view(-1, SEQ_LEN), 4 * SEQ_LEN


def print_to(lines):
    def print0(s, console=False, log=True):
        lines.append(s)
    return print0


def s3_config(out, mode, T, **kw):
    base = dict(mode=mode, level="0950", mult="1000", tokens=T, estimator=None, plan=None, plan_key=None, t0=None,
                batch=None, forced=(), probe=False, normalize=True, trace=False, determinism="keep", record=True,
                out=str(out), save_steps=(), save_dir=None)
    base.update(kw)
    return S3.Config(**base)


def run_new(env, name, cfg):
    """The stage-3 copy's optimizers, set_hparams, hparams.json, Recorder, driver and loop (taken from the file) for
    cfg, in env.work/<name>/; returns the namespace after the loop."""
    S3._torch_parts()
    model = init_model()
    lines = []
    ns = dict(model=model, AdamW=AdamW, MuonH=T37.optimizer_parts(NEW)["MuonH"], S3=S3, s3cfg=cfg, T=cfg.tokens)
    exec(T37.between(NEW, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    exec(T37.through(NEW, "    def set_hparams(read, B_sched, B_actual):", 'group["betas"] = S3.betas(B_actual)\n'),
         ns)
    load = T37.load_shard_of_copy()
    ns["train_loader"] = S3.TokenLoader(C.TRAIN_PATTERN, load, seq_len=SEQ_LEN, device="cpu")
    ns["rec"] = S3.AdaptRecorder(cfg, ns["optimizers"], ns["train_loader"], print_to(lines))
    ns.update(dist=FAKE_DIST, sweep=S, COMP=COMP, track3_muonh_hparams=HP, cbs=C, os=os, json=json,
              print0=print_to(lines))
    exec(T37.between(NEW, "    if dist.get_rank() == 0:\n        groups", "    save_steps = S3.save_steps"), ns)
    ns["save_steps"] = S3.save_steps(cfg)
    ns["driver"] = S3.ProbeDriver(cfg, model, ns["optimizers"], env.res, out=cfg.out, print0=print_to(lines),
                                  load_shard=load, seq_len=SEQ_LEN, probe_seqs=T37.PROBE_SEQS,
                                  probe_mb_seq=T37.PROBE_MB)
    val_inputs, val_targets, val_tokens = val_data()
    ns.update(torch=torch, time=time, val_inputs=val_inputs, val_targets=val_targets, val_tokens=val_tokens,
              mbs=MB_SEQ)
    exec(T37.through(NEW, "    for p in model.parameters():\n        dist.broadcast", "    driver.finish()\n"), ns)
    ns["lines"] = lines
    return ns


def run_old(env, name, B, K, row, ccfg, save_steps=()):
    """The stage-2 copy's optimizers, set_hparams, Recorder, Hooks and loop for one setting, in env.work/<name>/."""
    sub = env.work / name
    model = init_model()
    lines = []
    ns = dict(model=model, AdamW=AdamW, MuonH=T37.optimizer_parts(OLD)["MuonH"], hp=row)
    exec(T37.between(OLD, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    optimizers = ns["optimizers"]
    plan = S.shard_plan(C.TRAIN_PATTERN, B, K)
    cfg = S.Config(B, K, SCALED["EVAL_TOKENS"], SCALED["RECORD_TOKENS"], True, str(sub / "sweep"), tuple(save_steps),
                   str(sub / "ckpt") if save_steps else None)
    eval_steps = S.eval_steps(B, K, cfg.eval_tokens)
    record_steps = S.record_steps(B, K, cfg.record_tokens)
    rec = S.Recorder(cfg, optimizers, B, K, plan, eval_steps, record_steps, print_to(lines))
    load = T37.load_shard_of_copy()
    hooks = C.Hooks(ccfg, model, optimizers, B, K, eval_steps, plan, env.res, out=cfg.out, print0=print_to(lines),
                    load_shard=load, ns_fn=T37.optimizer_parts(OLD)["zeropower_via_newtonschulz5"], seq_len=SEQ_LEN,
                    probe_seqs=T37.PROBE_SEQS, probe_mb_seq=T37.PROBE_MB, train_mb_seq=MB_SEQ)
    val_inputs, val_targets, val_tokens = val_data()
    loader = T37.loader_of_copy()
    ns.update(dist=FAKE_DIST, torch=torch, time=time, val_inputs=val_inputs, val_targets=val_targets,
              val_tokens=val_tokens, mbs=MB_SEQ, eval_steps=eval_steps, record_steps=record_steps,
              save_steps=S.save_steps(cfg, K), train_steps=K, rec=rec, hooks=hooks, batch_size=B,
              set_hparams=T37.set_hparams_of(OLD, optimizers, K), print0=print_to(lines),
              distributed_data_generator=lambda pattern, b: loader(pattern, b, seq_len=SEQ_LEN))
    exec(T37.through(OLD, "    train_loader = distributed_data_generator(", "    hooks.finish()\n"), ns)
    return ns


DET_K = 15
JUMP = ((0, MB), (20 * MB, 2 * MB), (20 * MB + 8 * MB, 4 * MB), (28 * MB + 16 * MB, 8 * MB),
        (44 * MB + 32 * MB, 16 * MB))  # switch steps 20, 24, 28, 32; 4 steps at 4x
JUMP_T = 76 * MB + 64 * MB
ONE = ((0, MB), (20 * MB, 16 * MB))
ONE_T = 20 * MB + 3 * 16 * MB + 8 * MB  # 3 steps at 4x and a last one of half
SIMPLE_T = 250 * MB
ALG1_T = 3 * SCALED["I_PROBE"]


def write_plan(path, theta="0.000001"):
    path.write_text(json.dumps(dict(theta=theta, t0_neg="-0.1", t0_stop="0.35")))
    return str(path)


def run_all(env, theta="0.000001"):
    """The twelve sub-runs of sec. 7.1 at the reduced size, in env.work."""
    w = env.work
    plan = write_plan(env.tmp / "check_plan.json", theta)
    dang = HP.TABLE["dang"]
    run_old(env, "det_s2", B1S, DET_K, dang[524288], C.Config("dang", "steps", "off", "off", (5, 10), "keep"), (10,))
    run_new(env, "det_s3", s3_config(w / "det_s3" / "sweep", "fixed", DET_K * B1S, batch=B1S, probe=True,
                                     save_steps=(10,), save_dir=str(w / "det_s3" / "ckpt")))
    run_old(env, "det_q_s2", MB, DET_K, dang[131072], C.Config("dang", "off", "off", "off", (), "keep"), (1, 10))
    run_new(env, "det_q_s3", s3_config(w / "det_q_s3" / "sweep", "fixed", DET_K * MB, batch=MB,
                                       save_steps=(1, 10), save_dir=str(w / "det_q_s3" / "ckpt")))
    for name, points, T in (("jump", JUMP, JUMP_T), ("one", ONE, ONE_T)):
        for norm in ("on", "off"):
            run_new(env, f"{name}_{norm}", s3_config(w / f"{name}_{norm}" / "sweep", "forced", T, forced=points,
                                                     normalize=norm == "on", trace=True))
    for name, key in (("simple_neg", "t0_neg"), ("simple_stop", "t0_stop")):
        t0 = json.loads(Path(plan).read_text())[key]
        run_new(env, name, s3_config(w / name / "sweep", "simple", SIMPLE_T, plan=plan, plan_key=key, t0=t0))
    for name, est in (("alg1_up", "muonh_up"), ("alg1_s1", "s1_d0")):
        run_new(env, name, s3_config(w / name / "sweep", "adapt", ALG1_T, estimator=est, plan=plan, plan_key="theta",
                                     probe=True))
    (w / CK.FUSED_FILE).write_text(json.dumps(CK.fused_check("cpu")))


def simulate_simple(t0, T):
    """(B_sched of each step, B_actual of the last) by simple_schedule and simple_next alone."""
    taus = S3.simple_schedule(t0, T)
    B, done, read, out = S3.B_MIN, (0, False), 0, []
    while read < T:
        n, done = S3.simple_next(read, T, done, taus)
        B *= 2 ** n
        out.append(B)
        last = min(B, T - read)
        read += last
    return out, last


@pytest.fixture
def check_scaled(monkeypatch, scaled):
    """track3_muonh_s3_check's expectations at the reduced size (computed, as sec. 7.1's are)."""
    monkeypatch.setattr(CK, "DET_STEP", 10)
    monkeypatch.setattr(CK, "DET_EVALS", [0, 5, 10, 15])
    monkeypatch.setattr(CK, "DET_GRADS", list(range(0, DET_K, 2)))
    monkeypatch.setattr(CK, "SWITCH", dict(jump_on=[20, 24, 28, 32], one_on=[20]))
    monkeypatch.setattr(CK, "CONST_STEP", 10)
    simple = {}
    last = dict(one_on=8 * MB, one_off=8 * MB)
    for name, t0 in (("simple_neg", "-0.1"), ("simple_stop", "0.35")):
        Bs, last[name] = simulate_simple(t0, SIMPLE_T)
        simple[name] = dict(start=Bs[0], doublings=sum(b != a for a, b in zip(Bs, Bs[1:])), end=Bs[-1])
    monkeypatch.setattr(CK, "SIMPLE", simple)
    monkeypatch.setattr(CK, "LAST_ACTUAL", last)
    return scaled


def test_the_twelve_sub_runs_pass_the_check_at_the_reduced_size(check_scaled):
    env = check_scaled
    run_all(env)
    out, code = CK.verify(env.work)
    assert {k: p["verdict"] for k, p in out["parts"].items()} == {k: "pass" for k, _ in CK.PARTS}, out["parts"]
    assert code == 0 and out["verdict"] == "pass"
    # the simple schedules start and stop as sec. 7.1 says, scaled
    assert CK.SIMPLE["simple_neg"]["start"] == 2 * MB and CK.SIMPLE["simple_neg"]["doublings"] == 3
    assert CK.SIMPLE["simple_stop"]["start"] == MB and CK.SIMPLE["simple_stop"]["end"] == 8 * MB
    # (iii): B changed at the first point and the probe points are m 2, 4 in blocks 1, 3
    assert out["parts"]["alg1_up"]["n_changes"] >= 1 and out["parts"]["alg1_up"]["n_probes"] == 2
    # the closed records of (i') 5 and (ii) 4 are written, and only there
    for name in ("det_q_s3", "jump_on", "jump_off", "one_on", "one_off"):
        assert (env.work / name / "sweep" / CK.CLOSED_RECORD).is_file()
    for name in ("jump", "one"):
        on, off = (json.loads((env.work / f"{name}_{x}" / "sweep" / CK.CLOSED_RECORD).read_text())["switches"]
                   for x in ("on", "off"))
        assert [s["step"] for s in on] == [s["step"] for s in off] == CK.SWITCH[f"{name}_on"]
        # this small model's gradient is mostly noise, so the ratios are not the real model's (about 1 normalized,
        # 2 and more not); the normalization still divides each switch's growth
        assert all(0 < a["grad_sq_ratio"] < b["grad_sq_ratio"] for a, b in zip(on, off))
        assert all(set(s["update_over_lr"]) == {"adamw_g0", "adamw_g1", "adamw_g2", "muonh_g0"} for s in on)
    text = json.dumps(out)
    assert "grad_sq_ratio" not in text and "val_loss_diff" not in text


def test_the_stage_2_and_stage_3_copies_are_the_same_at_1x(check_scaled):
    """(i) on the CPU: the saves, the metrics rows and the probe row of the two copies at "1x", bit for bit."""
    env = check_scaled
    w = env.work
    dang = HP.TABLE["dang"]
    old = run_old(env, "det_s2", B1S, DET_K, dang[524288], C.Config("dang", "steps", "off", "off", (5, 10), "keep"),
                  (10,))
    new = run_new(env, "det_s3", s3_config(w / "det_s3" / "sweep", "fixed", DET_K * B1S, batch=B1S, probe=True,
                                           save_steps=(10,), save_dir=str(w / "det_s3" / "ckpt")))
    assert all(torch.equal(a, b) for a, b in zip(old["model"].parameters(), new["model"].parameters()))
    assert T37.same_state([o.state_dict() for o in old["optimizers"]], [o.state_dict() for o in new["optimizers"]])
    got = CK.check_det(w)
    assert got["verdict"] == "pass", got
    # one bit off in a save: fail
    path = w / "det_s3" / "ckpt" / "step000010.pt"
    save = torch.load(path, weights_only=True)
    t = save["model"]["blocks.3.mlp.fc.weight"]
    t.view(torch.int32)[0, 0] ^= 1
    torch.save(save, path)
    assert CK.check_det(w)["reasons"] == ["model tensor"]


def test_a_new_copy_line_and_a_leak_free_console(check_scaled):
    """The console and the log lines of the stage-3 copy: eval lines with tokens, the driver's status lines, never theta
    or a point's n and m (sec. 6, 10 H)."""
    env = check_scaled
    plan = write_plan(env.tmp / "plan.json", theta="0.123456789")
    ns = run_new(env, "alg1_up", s3_config(env.work / "alg1_up" / "sweep", "adapt", ALG1_T, estimator="muonh_up",
                                           plan=plan, plan_key="theta", probe=True))
    lines = ns["lines"]
    evals = [x for x in lines if " val_loss:" in x]
    assert evals[0].startswith(f"step:0 tokens:0/{ALG1_T} val_loss:") and evals[-1].startswith(
        f"step:{ns['step']} tokens:{ALG1_T}/{ALG1_T} val_loss:")
    steps = [x for x in lines if x.startswith("step:") and " val_loss:" not in x]
    assert len(steps) == ns["step"] and all("tokens" not in x and "/" not in x.split()[0] for x in steps)
    assert not any("0.123456789" in x or "1.2345" in x for x in lines)
    alg = [json.loads(x) for x in (env.work / "alg1_up" / "sweep" / S3.ALG1_FILE).read_text().splitlines()]
    for r in alg:
        for v in (r["muonh_up"]["n"], r["muonh_up"]["m"]):
            if v is not None:
                assert not any(repr(v) in x or f"{v:.5f}" in x for x in lines)
