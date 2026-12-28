"""exp07 TODO6 (Figure C): the GPU tests t1-t4 before Figure C's first run (todo/todo6.md "GPUのテスト", the approval's
items 1 and 5; design v3.1 sec. 5.3; the part 19a request of 2026-12-27, sec. 5).

    python -u todo6_gputest.py t1 --root <exp07 root> --gate <gate folder> --out <new folder> --process-log <jsonl>
        --gpu-kind a100|h100 --data-dir <dir> --reserved-files <json> --probe-seqs <json> --reserved-dir <dir>
        --reserved-json <json>
    (t2 and t3 take the same arguments; t4 takes --out, --process-log and --gpu-kind only)

t1 (deterministic): the present path (train_exp07.py, --deterministic, --resume-every none, ckpt_grid 4, batch 65,536,
    to the step of T_4) and the new one (todo6_train.py run, arm fixed, test lr_ref_constant and stop_after_decision 1)
    at line 3's 65,536 lr_ref of gate.json: the checkpoint of that step (raw weights and momentum) and every val row's
    losses up to it, bit for bit.
t2 (normal mode): a short adaptive run (c3 1e12, B_cap 131,072, stop_after_decision 3) whose three decision
    estimates are made by one estimator process; after the run, each of its three checkpoints is estimated again in
    a new figb_estimate.py estimate process (--probe-mbs 8). The 5 quantities x 3 points of todo5_estimate's
    comparison, relative difference <= 1e-3 each; the first decision must have changed the batch.
t3 (deterministic): an adaptive run with fake estimates (c3 1; 131,072, 196,608, 196,608) and stop_after_decision 3,
    unbroken, and three runs cut by --die-at (after_state at j = 1, after_ckpt and after_decision at j = 2) and
    resumed from the slots: the j = 3 checkpoint's tensors, decisions.jsonl (less times, paths, SHA-256 and attempts),
    the val losses and the training loss rows, bit for bit; and the rules checked from the unbroken run's records.
t4 (normal mode): the fused AdamW's v-hat across a batch switch, on parameters shaped as Figure C's three AdamW groups
    (embedding bfloat16, head and scalars float32): (a) v-hat before and after the switch's factor, (b) one step after
    the switch against a float64 reference from the state before the switch; float32 states 1e-6, bfloat16 2^-8.

Every command writes record.json (passed, the quantities compared, the differences and the allowed differences, never
a value itself; the GPU's name, PyTorch's version, the mode, the code's SHA-256) and manifest.json into --out (a new
folder), and prints only passed or not passed and the file names. The test runs are made under
<root>/todo6/gputest_runs/<--out's name>/, apart from Figure C's runs. The child processes' screens go to files in
--out. Process records (role gputest) as todo6_train's.
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
I4 = _load("todo4_items", "exp07_todo4_items")
TE = _load("todo5_estimate", "exp07_todo5_estimate")
R5 = _load("todo5_run", "exp07_todo5_run_tool")
R5.SHA_CACHE_ON = False
IN = _load("todo6_inputs", "exp07_todo6_inputs")
RU = _load("todo6_rules", "exp07_todo6_rules")
TR = _load("todo6_train", "exp07_todo6_train")
PL = _load("todo6_plan", "exp07_todo6_plan")

RECORD_FORMAT = "exp07-todo6-gputest-1"
MANIFEST_FORMAT = "exp07-todo6-gputest-manifest-1"
TESTS = ("t1", "t2", "t3", "t4")
T2_REL = 1e-3  # the approval's item 5 (todo5's first check's threshold)
T2_C3 = 1e12
T2_B_CAP = 131_072
T3_FAKE = {"1": 131_072.0, "2": 196_608.0, "3": 196_608.0}
T3_BATCHES = (131_072, 196_608, 196_608)
T3_CUTS = (("cut1", "after_state", 1), ("cut2", "after_ckpt", 2), ("cut3", "after_decision", 2))
T4_TOL = {torch.float32: 1e-6, torch.bfloat16: 2.0 ** -8}  # the change log's row 56 (b)
T4_STEPS = 5
T4_SHAPES = dict(embed=(64, 32), head=(32, 64), scalars=(16,))
BIG_MINUTES = "1000000"
ADAMW = T.AdamW  # t4's optimizer and switch (the tests put made-up wrong ones in their place)
SWITCH = TR.apply_batch
DECISION_DROP = ("written_at", "estimate_seconds", "ckpt", "estimate")  # t3: times, paths, SHA-256 and attempts


class TestStop(Exception):
    """A stop before a pass or fail (the message names keys or files, never a value)."""


def screen(s):
    print(s, flush=True)


# ----------------------------------------------------------------------------- the children

def child_command(kind, argv, compile_on):
    """The command line of a child (kind: train_exp07, todo6_train or figb_estimate). The tests replace this function
    with one that runs the module's main at their sizes."""
    script = dict(train_exp07="train_exp07.py", todo6_train="todo6_train.py", figb_estimate="figb_estimate.py")[kind]
    extra = [] if compile_on else ["--no-compile"]
    if kind == "figb_estimate":
        extra = []  # figb_estimate.py has no --no-compile; it always compiles on the GPU
    return [sys.executable, "-u", str(HERE / script)] + list(argv) + extra


def run_child(kind, argv, out, label, compile_on):
    """Run a child to its end; its stdout and stderr go to <out>/<label>.out.txt. Returns the exit code."""
    log = Path(out) / f"{label}.out.txt"
    with open(log, "a") as f:
        p = subprocess.run(child_command(kind, argv, compile_on), stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


# ----------------------------------------------------------------------------- the setup

def setup(args):
    """gate.json (checked as todo6_analysis.check_gate checks it), the inputs and the fixed values; the adaptive
    arm's seed-1 spec of production (todo6_plan.run_spec) as the base of the test specs. The tests replace this."""
    inp = IN.read_inputs(args.root)
    fixed = PL.fixed_values(args.root)
    probe = dict(probe_seqs=args.probe_seqs, reserved_dir=args.reserved_dir, reserved_json=args.reserved_json)
    base = PL.run_spec(args.gate, inp, fixed, arm="adapt", seed=1, attempt=1, gpu_kind=args.gpu_kind,
                       selected_version=None, data_dir=args.data_dir, reserved_files=args.reserved_files, probe=probe)
    gate = json.loads((Path(args.gate) / "gate.json").read_text())
    return dict(gate=gate, base=base, fixed=fixed)


def test_spec(base, run_id, **kw):
    s = json.loads(json.dumps(base))
    s.update(run_id=run_id, **kw)
    if s["arm"] != base["arm"]:
        s["name"] = f"l3_{s['arm']}_s{s['seed']}"
    return TR.validate_spec(s, T_SEQ[0], T_VCS[0])


# the sizes of the children's records (the tests' small sizes are set by their replacement of child_command and of
# these two, so the specs are checked at the children's sizes)
T_SEQ = [T.SEQ_LEN]
T_VCS = [T.VAL_CLASS_SEQS]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj))
    return path


def decision_steps(B0, batches, n):
    """The steps of decisions j = 1..n when the batch is B0 up to the first and batches[j-1] after decision j."""
    out, tokens, B, step = [], 0, B0, 0
    while len(out) < n:
        before, tokens, step = tokens, tokens + B, step + 1
        j = RU.decision_crossed(before, tokens)
        if j is not None:
            out.append(step)
            B = batches[j - 1]
    return out


def bits_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.is_floating_point():
        iv = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16,
              torch.bfloat16: torch.int16}[a.dtype]
        return torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))
    return torch.equal(a, b)


def compare_tensors(a, b):
    """{name: tensor} twice: the number of tensors whose bits differ (a missing name counts) and the largest absolute
    difference."""
    names = sorted(set(a) | set(b))
    bad, worst = 0, 0.0
    for n in names:
        if n not in a or n not in b or not bits_equal(a[n], b[n]):
            bad += 1
            if n in a and n in b and a[n].shape == b[n].shape:
                worst = max(worst, float((a[n].double() - b[n].double()).abs().max()))
            else:
                worst = math.inf
    return dict(tensors=len(names), differing=bad, max_abs_difference=worst)


def ckpt_parts(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj["params"], obj.get("momentum") or {}, obj["meta"]


def val_losses(rows):
    """(step, tokens, kinds, {version: loss}) of the val rows (extra left out)."""
    return [(r["step"], r["tokens"], sorted(r["kinds"]),
             {v: (None if e is None else e["loss"]) for v, e in sorted(r["versions"].items())})
            for r in rows if "extra" not in r["kinds"]]


def compare_rows(a, b):
    """Two lists of rows: the number of rows that differ (a row present in one only counts)."""
    n = max(len(a), len(b))
    return dict(rows=n, differing=sum(1 for i in range(n) if i >= len(a) or i >= len(b) or
                                      json.dumps(a[i], sort_keys=True) != json.dumps(b[i], sort_keys=True)))


def run_dir_of(work, run_id):
    return Path(work) / "runs" / run_id


def train_args(spec_path, work, plog_dir, label, *, deterministic, extra=()):
    a = ["run", "--spec", str(spec_path), "--out-dir", str(Path(work) / "runs"), "--mirror-dir",
         str(Path(work) / "mirror"), "--process-log", str(Path(plog_dir) / f"{label}.jsonl"),
         "--state-every-minutes", BIG_MINUTES]
    if deterministic:
        a.append("--deterministic")
    return a + list(extra)


def end_of(rd):
    p = Path(rd) / "end.json"
    return json.loads(p.read_text()) if p.is_file() else None


# ----------------------------------------------------------------------------- t1

def t1(args, env, work, out, rec):
    gate, base = env["gate"], env["base"]
    B0 = RU.B0
    lr = [g["lr_ref"] for g in gate["groups"] if g["batch"] == B0]
    if len(lr) != 1 or not (isinstance(lr[0], (int, float)) and lr[0] > 0):
        raise TestStop("gate.json has no line-3 group of batch B0 with an lr_ref")
    lr = lr[0]
    s1 = decision_steps(B0, [B0], 1)[0]
    on_grid = s1 in T.grid_steps(B0, s1, 4)
    rec["checks"]["decision_step_on_the_ckpt_grid"] = on_grid
    if not on_grid:
        raise TestStop("the step of T_4 is not on train_exp07's checkpoint grid")
    old_id, new_id = "exp07-todo6-gputest-t1-present", "exp07-todo6-gputest-t1-new"
    old = dict(run_id=old_id, polar=base["polar"], mu=base["mu"], batch_tokens=B0, lr_ref=lr,
               aux_mult=base["aux_mult"], warmup_steps=base["warmup_steps"], seed=1,
               microbatch_seqs=base["microbatch_seqs"], max_steps=s1, data_dir=base["data_dir"],
               reserved_files=base["reserved_files"], ewa_taus=base["ewa_taus"], ewa_radius=base["ewa_radius"],
               val_subset_m=base["val_subset_m"], val_microbatch_seqs=base["val_microbatch_seqs"], val_grid="grid",
               target_loss=base["target_loss"], fine_margin=base["fine_margin"], fine_from_start=False,
               stop_at_target=True, stop_versions=base["stop_versions"], ckpt_grid=4)
    T.validate_run(dict(old), T_SEQ[0], T_VCS[0])
    old_spec = write_json(work / "t1_present_runs.json", [old])
    new = test_spec(base, new_id, arm="fixed", c3=None, c_r=None,
                    test=dict(lr_ref_constant=lr, stop_after_decision=1))
    new_spec = write_json(work / "t1_new_spec.json", new)
    code_old = run_child("train_exp07", ["--runs", str(old_spec), "--out-dir", str(work / "present"),
                                         "--on-nonfinite", "stop_process", "--resume-every", "none",
                                         "--deterministic"], out, "t1_present", args.compile_on)
    code_new = run_child("todo6_train", train_args(new_spec, work, args.plog_dir, f"{args.process}_t1new",
                                                   deterministic=True), out, "t1_new", args.compile_on)
    rec["children"] = dict(present=code_old, new=code_new)
    if code_old != 0 or code_new != 0:
        raise TestStop("a child process did not end with exit code 0")
    od, nd = work / "present" / old_id, run_dir_of(work, new_id)
    ne = end_of(nd)
    if ne is None or (ne["status"], ne["stop_reason"]) != ("complete", "test_stop"):
        raise TestStop("the new path's run did not end with test_stop")
    p_old, m_old, _ = ckpt_parts(od / "ckpt" / T.ckpt_name(s1))
    p_new, m_new, _ = ckpt_parts(nd / "ckpt" / T.ckpt_name(s1))
    cp, cm = compare_tensors(p_old, p_new), compare_tensors(m_old, m_new)
    v_old = [(s, t, v) for s, t, _, v in val_losses(T.read_jsonl(od / "val.jsonl")) if s <= s1]
    v_new = [(s, t, v) for s, t, _, v in val_losses(T.read_jsonl(nd / "val.jsonl")) if s <= s1]
    cv = compare_rows(v_old, v_new)
    rec["compared"] = ["ckpt params", "ckpt momentum", "val losses (every row up to the step of T_4)"]
    rec["differences"] = dict(ckpt_params=dict(cp, allowed="bit equal"), ckpt_momentum=dict(cm, allowed="bit equal"),
                              val_losses=dict(cv, allowed="bit equal"))
    return cp["differing"] == 0 and cm["differing"] == 0 and cv["differing"] == 0 and len(v_old) > 0


# ----------------------------------------------------------------------------- t2

def t2(args, env, work, out, rec):
    base = env["base"]
    rid = "exp07-todo6-gputest-t2"
    s = test_spec(base, rid, c3=T2_C3, B_cap=T2_B_CAP, test=dict(stop_after_decision=3))
    sp = write_json(work / "t2_spec.json", s)
    code = run_child("todo6_train", train_args(sp, work, args.plog_dir, f"{args.process}_t2train",
                                               deterministic=False), out, "t2_train", args.compile_on)
    rec["children"] = dict(train=code)
    rd = run_dir_of(work, rid)
    e = end_of(rd)
    if code != 0 or e is None or (e["status"], e["stop_reason"]) != ("complete", "test_stop"):
        raise TestStop("the test run did not end with test_stop and exit code 0")
    decs = T.read_jsonl(rd / "decisions.jsonl")
    if [d["j"] for d in decs] != [1, 2, 3]:
        raise TestStop("decisions.jsonl does not hold j = 1, 2, 3")
    changed = decs[0]["batch_before"] == RU.B0 and decs[0]["batch_after"] == T2_B_CAP
    rec["checks"]["first_decision_changed_the_batch"] = changed
    diffs, worst = {}, 0.0
    for d in decs:
        if d["estimate"] is None or d["estimate"].get("prefix") is None:
            raise TestStop("a decision has no estimate files")
        in_run = json.loads((rd / (d["estimate"]["prefix"] + ".json")).read_text())
        prefix = work / f"t2_reestimate_j{d['j']}"
        c = run_child("figb_estimate", ["estimate", "--ckpt", str(rd / d["estimate"]["ckpt"]), "--probe-seqs",
                                        s["probe"]["probe_seqs"], "--reserved-dir", s["probe"]["reserved_dir"],
                                        "--reserved-json", s["probe"]["reserved_json"], "--probe-mbs",
                                        str(s["probe"]["probe_mbs"]), "--out", str(prefix), "--val-jsonl",
                                        str(rd / "val.jsonl")], out, f"t2_reestimate_j{d['j']}", args.compile_on)
        rec["children"][f"reestimate_j{d['j']}"] = c
        if c != 0:
            raise TestStop("a figb_estimate.py estimate process did not end with exit code 0")
        again = json.loads(prefix.with_name(prefix.name + ".json").read_text())
        if again["point"]["ckpt_sha256"] != in_run["point"]["ckpt_sha256"]:
            raise TestStop("the estimates are not of the same checkpoint")
        for q in TE.COMPARE_QUANTITIES:
            r = TE.rel_diff(TE._seq(in_run["composites"], q), TE._seq(again["composites"], q))
            diffs[f"j{d['j']}:" + ".".join(q)] = r
            worst = max(worst, r)
    rec["compared"] = [".".join(q) + " seq" for q in TE.COMPARE_QUANTITIES]
    rec["differences"] = dict(relative_differences=diffs, max_relative_difference=worst, allowed=T2_REL)
    return changed and len(diffs) == 15 and worst <= T2_REL


# ----------------------------------------------------------------------------- t3

def t3_check_rules(spec, rd, steps):
    """The rules from the unbroken run's records: each step's batch and tokens; after each switch the optimizer's
    settings, grad_scale and the exp_avg_sq factor (sec. 2.3); the checkpoints' grad_scale and momentum_scale."""
    out = {}
    B0 = spec["B0"]
    rows = sorted(T.read_jsonl(rd / "train_loss.jsonl"), key=lambda r: r["step"])
    expect_B, tok, ok = B0, 0, True
    batches = list(T3_BATCHES)
    for r in rows:
        tok += expect_B
        ok &= r["batch"] == expect_B and r["tokens"] == tok
        if r["step"] in steps:
            expect_B = batches[steps.index(r["step"])]
    out["steps_batch_and_tokens"] = ok and [r["step"] for r in rows] == list(range(1, len(rows) + 1))
    decs = T.read_jsonl(rd / "decisions.jsonl")
    ok_set, ok_scale = True, True
    for d in decs:
        after = d["batch_after"]
        sa = d["settings_after"]
        if after == d["batch_before"]:
            ok_set &= sa is None
            continue
        hp, old = TR.hparams(spec, after), TR.hparams(spec, d["batch_before"])
        t = sa["exp_avg_sq_t"]
        ok_set &= all(sa[k] == hp[k] for k in ("muon_lr", "adam_lr_embed", "adam_lr_head", "adam_lr_scalar",
                                               "adam_beta2"))
        ok_set &= sa["grad_scale"] == B0 / after
        ok_set &= sa["exp_avg_sq_factor"] == (1 - hp["adam_beta2"] ** t) / (1 - old["adam_beta2"] ** t)
        ok_set &= t == float(d["step"])
        _, _, meta = ckpt_parts(rd / d["ckpt"]["file"])
        ok_scale &= meta["grad_scale"] == B0 / d["batch_before"] and meta["momentum_scale"] == d["batch_before"] / B0
    out["decisions_batches"] = [d["batch_after"] for d in decs] == list(T3_BATCHES)
    out["settings_after_switch"] = ok_set
    out["ckpt_grad_and_momentum_scale"] = ok_scale
    return out


def decision_view(rows):
    return [{k: v for k, v in r.items() if k not in DECISION_DROP} for r in rows]


def t3(args, env, work, out, rec):
    base = env["base"]
    steps = decision_steps(RU.B0, list(T3_BATCHES), 3)
    at = ",".join(str(s) for s in steps[:2])
    specs = {}
    for label in ("whole",) + tuple(c[0] for c in T3_CUTS):
        rid = f"exp07-todo6-gputest-t3-{label}"
        specs[label] = test_spec(base, rid, c3=1.0, test=dict(fake_estimates=dict(T3_FAKE), stop_after_decision=3))
        write_json(work / f"t3_{label}_spec.json", specs[label])
    rec["children"] = {}

    def go(label, extra, tag):
        return run_child("todo6_train", train_args(work / f"t3_{label}_spec.json", work, args.plog_dir,
                                                   f"{args.process}_t3{label}{tag}", deterministic=True,
                                                   extra=["--state-at-steps", at] + extra),
                         out, f"t3_{label}{tag}", args.compile_on)
    rec["children"]["whole"] = go("whole", [], "")
    for label, event, j in T3_CUTS:
        rec["children"][label] = go(label, ["--die-at", f"{event}:{steps[j - 1]}"], "")
        slots = work / "mirror" / specs[label]["run_id"] / "resume"
        rec["children"][f"{label}_resume"] = go(label, ["--resume-from-slots", str(slots)], "_resume")
    want = dict(whole=0, **{c[0]: TR.EXIT_DIE for c in T3_CUTS}, **{f"{c[0]}_resume": 0 for c in T3_CUTS})
    if rec["children"] != want:
        raise TestStop("a child process's exit code is not the expected one")
    ref = run_dir_of(work, specs["whole"]["run_id"])
    if (end_of(ref) or {}).get("stop_reason") != "test_stop":
        raise TestStop("the unbroken run did not end with test_stop")
    p0, m0, _ = ckpt_parts(ref / "ckpt" / T.ckpt_name(steps[2]))
    d0 = decision_view(T.read_jsonl(ref / "decisions.jsonl"))
    v0 = val_losses(T.read_jsonl(ref / "val.jsonl"))
    l0 = [(r["step"], r["train_loss"], r["tokens"], r["batch"]) for r in T.read_jsonl(ref / "train_loss.jsonl")]
    diffs, ok = {}, True
    for label, _, _ in T3_CUTS:
        rd = run_dir_of(work, specs[label]["run_id"])
        if (end_of(rd) or {}).get("stop_reason") != "test_stop":
            raise TestStop("a resumed run did not end with test_stop")
        p, m, _ = ckpt_parts(rd / "ckpt" / T.ckpt_name(steps[2]))
        d = dict(ckpt_params=compare_tensors(p0, p), ckpt_momentum=compare_tensors(m0, m),
                 decisions=compare_rows(d0, decision_view(T.read_jsonl(rd / "decisions.jsonl"))),
                 val_losses=compare_rows(v0, val_losses(T.read_jsonl(rd / "val.jsonl"))),
                 train_loss_rows=compare_rows(l0, [(r["step"], r["train_loss"], r["tokens"], r["batch"])
                                                   for r in T.read_jsonl(rd / "train_loss.jsonl")]))
        ok &= all(x["differing"] == 0 for x in d.values())
        diffs[label] = dict(d, allowed="bit equal")
    rules = t3_check_rules(specs["whole"], ref, steps)
    rec["checks"].update(rules)
    rec["compared"] = ["j=3 ckpt params", "j=3 ckpt momentum", "decisions.jsonl (less " + ", ".join(DECISION_DROP) +
                       ")", "val losses", "train_loss rows (train_loss, tokens, batch)"]
    rec["differences"] = diffs
    return ok and all(rules.values())


# ----------------------------------------------------------------------------- t4

def t4_params(device):
    g = torch.Generator().manual_seed(1)
    out = []
    for name, shape in T4_SHAPES.items():
        dtype = torch.bfloat16 if name == "embed" else torch.float32
        out.append(torch.nn.Parameter((torch.randn(shape, generator=g) * 0.1).to(device=device, dtype=dtype)))
    return out


def t4_grads(params, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(p.shape, generator=g).to(device=p.device, dtype=p.dtype) for p in params]


def t4(args, env, work, out, rec):
    device = args.device
    fused = device.type == "cuda"
    params = t4_params(device)
    hp_old = T.batch_hparams(RU.B0, 0.01, 1.0)
    hp_new = T.batch_hparams(2 * RU.B0, 0.01, 1.0)
    opt = ADAMW([dict(params=[params[0]], lr=hp_old["adam_lr_embed"]),
                 dict(params=[params[1]], lr=hp_old["adam_lr_head"]),
                 dict(params=[params[2]], lr=hp_old["adam_lr_scalar"])],
                betas=(hp_old["adam_beta1"], hp_old["adam_beta2"]), eps=hp_old["adam_eps"],
                weight_decay=hp_old["adam_weight_decay"], fused=fused)
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
    for i in range(T4_STEPS):
        for p, g in zip(params, t4_grads(params, 100 + i)):
            p.grad = g
        opt.step()
    before = [dict(m=opt.state[p]["exp_avg"].double().clone(), v=opt.state[p]["exp_avg_sq"].double().clone(),
                   t=float(opt.state[p]["step"]), dtype=str(opt.state[p]["exp_avg_sq"].dtype).replace("torch.", ""))
              for p in params]
    b2o, b2n, b1, eps = hp_old["adam_beta2"], hp_new["adam_beta2"], hp_new["adam_beta1"], hp_new["adam_eps"]
    factor, t = SWITCH([opt, SimpleNamespace(param_groups=[])], hp_new, b2o)
    groups = {}
    ok = True
    grads = t4_grads(params, 999)
    for name, p, b in zip(T4_SHAPES, params, before):
        v_after = opt.state[p]["exp_avg_sq"].double()
        vh_old = b["v"] / (1 - b2o ** t)
        vh_new = v_after / (1 - b2n ** t)
        den = torch.maximum(vh_old.abs(), vh_new.abs())
        rel = torch.where(den > 0, (vh_old - vh_new).abs() / den.clamp_min(1e-300), torch.zeros_like(den))
        groups[name] = dict(state_dtype=b["dtype"], a=float(rel.max()))
    with torch.no_grad():
        for group in opt.param_groups:
            group["lr"], group["weight_decay"] = 1.0, 0.0
        for p in params:
            p.zero_()
    for p, g in zip(params, grads):
        p.grad = g
    opt.step()
    for name, p, b, g in zip(T4_SHAPES, params, before, grads):
        g64 = g.double()
        m = b1 * b["m"] + (1 - b1) * g64
        v = b2n * (b["v"] * ((1 - b2n ** t) / (1 - b2o ** t))) + (1 - b2n) * g64 * g64
        t1_ = t + 1
        ref = -(m / (1 - b1 ** t1_)) / ((v / (1 - b2n ** t1_)).sqrt() + eps)
        act = p.detach().double()
        b_rel = float((act - ref).norm() / ref.norm())
        tol = T4_TOL[torch.bfloat16 if groups[name]["state_dtype"] == "bfloat16" else torch.float32]
        groups[name].update(b=b_rel, allowed=tol, passed=groups[name]["a"] <= tol and b_rel <= tol)
        ok &= groups[name]["passed"]
    rec["checks"]["fused"] = fused
    rec["compared"] = ["(a) v-hat before and after the factor (largest elementwise relative difference)",
                       "(b) one step after the switch against the float64 reference (norm ratio)"]
    rec["differences"] = groups
    del factor
    return ok


# ----------------------------------------------------------------------------- the command line

def parse(argv):
    ap = argparse.ArgumentParser(description="exp07 TODO6: the GPU tests t1-t4.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in TESTS:
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--process-log", required=True)
        p.add_argument("--gpu-kind", required=True, choices=PL.GPU_KINDS)
        if name != "t4":
            p.add_argument("--root", required=True)
            p.add_argument("--gate", required=True)
            for a in ("--data-dir", "--reserved-files", "--probe-seqs", "--reserved-dir", "--reserved-json"):
                p.add_argument(a, required=True)
    return ap.parse_args(argv)


def code_sha256():
    return {n: T.sha256_file(HERE / n) for n in ("todo6_gputest.py", "todo6_train.py", "todo6_estimate.py",
                                                 "train_exp07.py", "figb_estimate.py", "todo5_estimate.py")}


def main(argv=None, *, compile_on=True, device=None):
    """The command line; compile_on and device are the tests' (the command line has no way to set them)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parse(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    out = Path(args.out)
    if out.exists():
        screen(f"todo6_gputest {args.cmd}: stopped (the record folder exists)")
        return 2
    deterministic = args.cmd in ("t1", "t3")
    process = TR.process_name("gputest")
    plog = TR.ProcessLog(args.process_log, process)
    plog.start("gputest", argv, code_sha256())
    code, ended_by, err = 1, "exception", None
    try:
        out.mkdir(parents=True)
        dev = device if device is not None else (torch.device("cuda") if torch.cuda.is_available()
                                                 else torch.device("cpu"))
        args.device, args.compile_on, args.process = dev, compile_on, process
        args.plog_dir = Path(args.process_log).parent
        rec = dict(format=RECORD_FORMAT, test=args.cmd, passed=False, compared=[], differences={}, checks={},
                   gpu_kind=args.gpu_kind, gpu_name=TR.gpu_name() if dev.type == "cuda" else None,
                   torch=torch.__version__, deterministic=deterministic, compile=compile_on,
                   code_sha256=code_sha256(), started_at=C.iso(), seconds=None, stopped=None)
        t0 = time.perf_counter()
        try:
            if args.cmd == "t4":
                env, work = None, None
            else:
                env = setup(args)
                work = Path(args.root) / "todo6" / "gputest_runs" / out.name / args.cmd
                if work.exists():
                    raise TestStop("the test's run folder exists")
                work.mkdir(parents=True)
            passed = dict(t1=t1, t2=t2, t3=t3, t4=t4)[args.cmd](args, env, work, out, rec)
        except (TestStop, IN.StopAndAsk) as e:
            passed, rec["stopped"] = False, f"{type(e).__name__}: {e}"
        rec["passed"] = bool(passed)
        rec["seconds"] = time.perf_counter() - t0
        rec["gpu_memory"] = FE.gpu_memory(dev)
        C.write_checked(out / "record.json", C.json_text(FE.jsonable(rec)))
        files = {p.name: T.sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
        C.write_checked(out / "manifest.json", C.json_text(dict(format=MANIFEST_FORMAT, files=files)))
        screen(f"todo6_gputest {args.cmd}: " + ("passed" if passed else "not passed"))
        for name in ("record.json", "manifest.json"):
            screen(f"written: {name} sha256 {T.sha256_file(out / name)}")
        code, ended_by = (0 if passed else 1), ("passed" if passed else "not_passed")
        return code
    except BaseException as e:  # noqa: BLE001 - every exit after process_start has its process_end
        err = TR.error_of(e)
        code, ended_by = 1, "exception"
        screen(f"todo6_gputest {args.cmd}: stopped ({type(e).__name__})")
        return code
    finally:
        plog.end(code, ended_by, err)


if __name__ == "__main__":
    sys.exit(main())
