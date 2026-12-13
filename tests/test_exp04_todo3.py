"""exp04 TODO3 (todo/todo3.md, revisions 1 and 2): train_small37_cbs.py's difference from train_small37.py and its
arguments; its training with and without the estimate record (bit for bit on the CPU) and the record against stream M's
own (scripts/track3_sweep37_cbs.py's Hooks at the same steps); the points; the rules of diverged and of the target val
loss; the tools on a stand-in Colab; the check and its pass criterion; the W&B upload; the notebook and the secrets;
the TODO2 files and the scripts the record imports, unchanged; the GPU rule of revision 2 (the four A100s, with
env_probe's own A100-SXM4-40GB-only rule unchanged for TODO1 and TODO2). CPU only, no GPU, no network.

The training parts are taken from the files as tests/test_exp04_todo2.py takes them (its stand-ins are used:
torch.distributed at world size 1, the @torch.compile line above muon_update dropped, CPU batches, torch.cuda noting
each synchronize()). The Colab machine is a temporary folder (EXP04_TEST=1, EXP04_CONTENT) as in the TODO1 and TODO2
tests; torchrun is a stand-in that writes a log, a console and the estimate records in train_small37_cbs.py's form.
"""
import argparse
import copy
import datetime
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor
from torch.optim import AdamW

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp04_small_scale_colab"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp04_cbs as X  # noqa: E402
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK2  # noqa: E402
import exp04_todo3_check as CHK  # noqa: E402
import env_probe as EP  # noqa: E402
import test_exp04_todo1 as T1  # noqa: E402  (its stand-ins and helpers; none of its tests or fixtures)
import test_exp04_todo2 as T2T  # noqa: E402  (its stand-ins for the CPU training; none of its tests or fixtures)
import todo1_ledger as LED  # noqa: E402
import todo2_common as T2  # noqa: E402
import todo3_common as T  # noqa: E402
import todo3_run as R3  # noqa: E402
import todo3_upload_wandb as UP3  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_log  # noqa: E402
import track3_sweep37_cbs as S37  # noqa: E402

PY = sys.executable
ORIG = T2T.ORIG
SMALL = EXP / "train_small37.py"
COPY = EXP / "train_small37_cbs.py"
BASE = "exp04-todo3-base"
# The four A100s of todo3.md revision 2, as nvidia-smi names them, and their memory.total in MiB
A100_40 = ("NVIDIA A100-SXM4-40GB", 40960)
A100_80 = ("NVIDIA A100-SXM4-80GB", 81920)
PCIE_40 = ("NVIDIA A100-PCIE-40GB", 40960)
PCIE_80 = ("NVIDIA A100 80GB PCIe", 81920)
A100S = (A100_40, A100_80, PCIE_40, PCIE_80)
EXPECTED = ("one of NVIDIA A100-SXM4-40GB (40,960 MiB), NVIDIA A100-SXM4-80GB (81,920 MiB), NVIDIA A100-PCIE-40GB "
            "(40,960 MiB), NVIDIA A100 80GB PCIe (81,920 MiB) expected (todo3.md revision 2)")
POINTS = (95, 190, 286, 381, 476, 572, 667, 762)
SECRET_NAMES = T2T.SECRET_NAMES
FAKE_DIST = T2T.FAKE_DIST
V, DIM, LAYERS, SEQ, MBS, B_TINY = T2T.V, T2T.DIM, T2T.LAYERS, T2T.SEQ, T2T.MBS, T2T.B_TINY


# ----------------------------------------------------------------------------- 0. files kept as they are

KEPT_SHA = {
    # TODO2's files (the user's answer of 2026-12-12: not one byte changes)
    "experiments/exp04_small_scale_colab/train_small37.py":
        "47f074a8d2c8f8b459ef69c789a514997ba1ce72a4bf254851c490d19c3b06fa",
    "experiments/exp04_small_scale_colab/todo2_common.py":
        "d3d71d07b97da29014ce3da6bce6109a5d6d4a22da568137dacf48dfcc387f90",
    "experiments/exp04_small_scale_colab/todo2_run.py":
        "394a328fa53639efad5c65f7e72d92c5ea709d3e77be7e2b97c6071463555799",
    "experiments/exp04_small_scale_colab/exp04_todo2_check.py":
        "05cd7dac723f745ace25e07bc08d32c213281ca1c9747e9cf76d58950ae51968",
    "experiments/exp04_small_scale_colab/todo2_upload_wandb.py":
        "f7e77cb884f0f20814940163d52d4618341ecc9e9b6c9c3b2dbcafe2add57a31",
    "experiments/exp04_small_scale_colab/notebooks/todo2_colab.ipynb":
        "c55d3daa23bf42b4304d657b9cecdbb7ac49bc0258b0b41f9ac4826859d7e61d",
    "tests/test_exp04_todo2.py": "4f9e99e6d567364385ef9517924acab79e2ea28556051b97b988bad5b709612b",
    # the production estimators and stream M's record, imported unchanged (todo3.md revision 1)
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "scripts/track3_sweep37_cbs.py": "0eb59aa2ade88ad720efbfd07b7548fde7fea85fe5dd16a4e50de212a9136003",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
}


@pytest.mark.parametrize("rel", sorted(KEPT_SHA))
def test_the_todo2_files_and_the_estimators_are_unchanged(rel):
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == KEPT_SHA[rel]


def test_the_record_imports_the_production_modules():
    assert Path(X.P.__file__).resolve() == REPO / "scripts" / "track3_cbs_probe.py"
    assert Path(X.E.__file__).resolve() == REPO / "scripts" / "track3_cbs_estimators.py"
    assert Path(X.S37.__file__).resolve() == REPO / "scripts" / "track3_sweep37_cbs.py"
    files = X.code_files()
    assert {k: v["sha256"] for k, v in files.items() if k != "exp04_cbs"} == {
        "track3_cbs_probe": KEPT_SHA["scripts/track3_cbs_probe.py"],
        "track3_cbs_estimators": KEPT_SHA["scripts/track3_cbs_estimators.py"],
        "track3_sweep37_cbs": KEPT_SHA["scripts/track3_sweep37_cbs.py"]}
    assert files["exp04_cbs"]["sha256"] == hashlib.sha256((EXP / "exp04_cbs.py").read_bytes()).hexdigest()
    # the check lists spec 13-2's forms (it is standard library only, so it names them itself)
    assert CHK.FORMS == P.FORMS and CHK.S1_FORMS == P.S1_FORMS and X.TRAIN_FILE == "cbs_train"


# ----------------------------------------------------------------------------- 1. train_small37_cbs.py's changes

PARSE_LINES = (36, 60)  # def parse_args ... return args, in train_small37.py
# the changes outside parse_args: (train_small37.py line the added lines follow, or the lines replaced; removed; added)
DIFF_OUTSIDE = [
    ((22, None), [], ["import re"]),
    ((63, None), [], ["if args.cbs_steps:", "    sys.path.append(str(Path(__file__).resolve().parent))",
                      "    import exp04_cbs"]),
    ((389, None), [], [
        "    # exp04 TODO3: stream M's record of the training's microbatches at the steps of --cbs-steps (exp04_cbs.py)",
        "    cbs = None", "    if args.cbs_steps:",
        "        cbs = exp04_cbs.Hooks(model, optimizers, batch_size=batch_size, train_steps=train_steps, "
        "steps=args.cbs_steps,",
        "                              out=args.cbs_out, print0=print0, ns_fn=zeropower_via_newtonschulz5, mb_seq=mbs)",
        ""]),
    ((406, 406), ["        if step == train_steps or step % 125 == 0:"],
     ["        if step == train_steps or step % args.val_every == 0:"]),
    ((441, None), [], ["        if cbs is not None:",
                       "            cbs.begin_microbatches(step, len(inputs) // mbs, inputs, targets)"]),
    ((443, None), [], ["            if cbs is not None:", "                cbs.after_microbatch(i)"]),
    ((446, None), [], ["        # exp04 TODO3: before opt.step(), since muon_update overwrites p.grad",
                       "        if cbs is not None:", "            cbs.before_opt_step(step)"]),
    ((459, None), [], ["    if cbs is not None:", "        cbs.finish()"]),
]


def hunks(a, b):
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append(((i1 + 1, i2) if i2 > i1 else (i1, None), a[i1:i2], b[j1:j2]))
    return out


def test_the_copy_differs_from_train_small37_only_by_the_record_and_the_val_interval():
    """Outside parse_args: the import of exp04_cbs only with --cbs-steps, the hooks at stream M's places, each behind
    `if cbs is not None`, and the val interval read from args; nothing else."""
    a, b = SMALL.read_text().splitlines(), COPY.read_text().splitlines()
    got = hunks(a, b)
    inside = [h for h in got if PARSE_LINES[0] <= h[0][0] <= PARSE_LINES[1]]
    outside = [h for h in got if h not in inside]
    assert outside == DIFF_OUTSIDE
    assert all(PARSE_LINES[0] <= h[0][0] and (h[0][1] or h[0][0]) <= PARSE_LINES[1] for h in inside) and inside
    assert a[PARSE_LINES[0] - 1] == "def parse_args(argv):" and a[PARSE_LINES[1] - 1] == "    return args"
    compile(COPY.read_text(), str(COPY), "exec")


def test_the_hooks_are_where_stream_m_calls_them():
    """The order of stream M's training (scripts/track3_sweep37_tuned.py): begin_microbatches after the assert, before
    the microbatch loop; after_microbatch after each backward; before_opt_step after the all_reduce, before
    set_hparams; finish after the loop."""
    text = COPY.read_text()
    order = ["    assert len(inputs) % mbs == 0\n", "cbs.begin_microbatches(", ").backward()\n", "cbs.after_microbatch(i)",
             "dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)\n", "cbs.before_opt_step(step)", "set_hparams(step)\n",
             "        model.zero_grad(set_to_none=True)\n", "    if cbs is not None:\n        cbs.finish()",
             "\ndist.destroy_process_group()"]
    loop = text[text.index("# --------------- TRAINING SECTION"):]
    pos = [loop.index(x) for x in order]
    assert pos == sorted(pos)
    tuned = (REPO / "scripts" / "track3_sweep37_tuned.py").read_text()
    stream = tuned[tuned.index("# --------------- TRAINING SECTION"):]
    for x in ("hooks.begin_microbatches(step, len(inputs) // mbs, inputs, targets)", "hooks.after_microbatch(i)",
              "hooks.before_opt_step(step)", "hooks.finish()"):
        assert x in stream


def parse_args_of_copy():
    src = T2T.between(COPY, "def parse_args(argv):", "\nargs = parse_args(sys.argv[1:])")
    ns = dict(argparse=argparse, re=re)
    exec(src, ns)
    return ns["parse_args"]


def test_parse_args_defaults_are_train_small37_s():
    a = parse_args_of_copy()([])
    assert (a.num_layers, a.model_dim, a.batch_size, a.schedule_tokens, a.train_steps, a.stop_step, a.num_trials) == \
        (12, 768, 524288, 3250 * 524288, 3250, None, None)
    assert (a.cbs_steps, a.cbs_out, a.val_every) == ((), None, 125)


def test_parse_args_of_the_table_row():
    run = T.BY_NAME["base"]
    a = parse_args_of_copy()(run.train_args(cbs_out="/content/exp04_runs/x"))
    assert (a.num_layers, a.model_dim, a.batch_size, a.schedule_tokens, a.train_steps, a.stop_step) == \
        (8, 384, 524288, 400031744, 763, None)
    assert a.cbs_steps == POINTS and a.cbs_out == "/content/exp04_runs/x" and run.problems() == []
    # without its folder the row refuses to make the arguments
    with pytest.raises(K.ToolError, match="needs its folder"):
        run.train_args()


@pytest.mark.parametrize("argv", [
    ["--cbs-steps", "95"],                                           # no folder
    ["--cbs-out", "/x"],                                             # a folder without steps
    ["--cbs-steps", "95,95", "--cbs-out", "/x"], ["--cbs-steps", "190,95", "--cbs-out", "/x"],
    ["--cbs-steps", "0,95", "--cbs-out", "/x"], ["--cbs-steps", "95,", "--cbs-out", "/x"],
    ["--cbs-steps", "a", "--cbs-out", "/x"], ["--cbs-steps", " 95", "--cbs-out", "/x"],
    ["--cbs-steps", "-5", "--cbs-out", "/x"],
    ["--schedule-tokens", "400031744", "--cbs-steps", "763", "--cbs-out", "/x"],    # 763 does not train
    ["--schedule-tokens", "400031744", "--stop-step", "250", "--cbs-steps", "250", "--cbs-out", "/x"],
    ["--cbs-steps", "95", "--cbs-out", "/x", "2"],                   # num_trials with the record
    ["--schedule-tokens", "367001601"], ["--stop-step", "100"], ["--batch-size", "100000"],
])
def test_parse_args_stops_on_a_wrong_argument(argv, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args_of_copy()(argv)
    assert e.value.code == 2 and "error" in capsys.readouterr().err


def test_parse_args_the_last_step_that_trains():
    p = parse_args_of_copy()
    assert p(["--schedule-tokens", "400031744", "--cbs-steps", "762", "--cbs-out", "/x"]).cbs_steps == (762,)
    a = p(["--schedule-tokens", "400031744", "--stop-step", "250", "--cbs-steps", "1,249", "--cbs-out", "/x"])
    assert a.cbs_steps == (1, 249) and a.stop_step == 250


@pytest.mark.parametrize("argv, trials, imported", [
    (["train_small37_cbs.py"], 1, False),
    (["train_small37_cbs.py", "3"], 3, False),
    (["train_small37_cbs.py", "--num-layers", "8", "--cbs-steps", "95", "--cbs-out", "/x"], 1, True),
])
def test_exp04_cbs_is_imported_only_with_the_record(argv, trials, imported):
    lines = T2T.between(COPY, "args = parse_args(sys.argv[1:])", "\n\n\n")
    line_37 = "num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1"
    assert ORIG.read_text().count(line_37) == COPY.read_text().count(line_37) == 1
    fake_sys = SimpleNamespace(argv=list(argv), path=[])
    ns = dict(parse_args=parse_args_of_copy(), sys=fake_sys, Path=Path, __file__=str(COPY))
    exec(lines + "\n" + line_37, ns)
    assert ns["num_trials"] == trials and ("exp04_cbs" in ns) is imported
    assert fake_sys.path == ([str(EXP)] if imported else [])


# ----------------------------------------------------------------------------- 2. the training on the CPU

TINY_K = 60
TINY_POINTS = T.todo3_points(TINY_K)  # (7, 15, 22, 30, 37, 45, 52, 59): todo3.md's rule at K = 60


def run3(path, K_steps=TINY_K, cbs_steps=(), out=None, module=None, val_every=125):
    """#37's init, optimizers, schedule and training loop from path, for the 2-layer model on the CPU (as
    test_exp04_todo2.run_section), with the copy's arguments and, for the record, exp04_cbs (or a stand-in module)."""
    torch.manual_seed(0)
    model = T2T.architecture(path)["GPT"](vocab_size=V, num_layers=LAYERS, model_dim=DIM)
    optim = dict(torch=torch, Tensor=Tensor, dist=FAKE_DIST)
    src = T2T.between(path, "def zeropower_via_newtonschulz5",
                      "########################################\n#                Setup")
    assert src.count("@torch.compile\n") == 1
    exec(src.replace("@torch.compile\n", ""), optim)
    events, snaps = [], {}
    gen = torch.Generator().manual_seed(2)
    val = torch.randint(0, V, (4 * SEQ + 1,), generator=gen)

    def print0(s, console=False, log=True):
        events.append(("print", s))
        m = re.match(r"^step:(\d+)/\d+ val_loss:", s)
        if m:
            snaps[int(m[1])] = ([p.detach().clone() for p in model.parameters()],
                                [copy.deepcopy(o.state_dict()) for o in ns["optimizers"]])
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
    ns = dict(model=model, torch=T2T.TorchProxy(events), time=time, dist=FAKE_DIST, AdamW=AdamW, MuonH=optim["MuonH"],
              zeropower_via_newtonschulz5=optim["zeropower_via_newtonschulz5"], train_steps=K_steps,
              batch_size=B_TINY, mbs=MBS, val_tokens=4 * SEQ, print0=print0,
              val_inputs=val[:-1].to(torch.int32).view(-1, SEQ), val_targets=val[1:].view(-1, SEQ),
              distributed_data_generator=lambda pattern, bs: T2T.batches(),
              args=SimpleNamespace(stop_step=None, val_every=val_every, cbs_steps=tuple(cbs_steps),
                                   cbs_out=None if out is None else str(out)),
              exp04_cbs=module or X)
    for name in ("init", "opt", "sched", "loop"):
        exec(compile(T2T.between(path, *T2T.SECTIONS[name]), str(path), "exec"), ns)
    final = ([p.detach().clone() for p in model.parameters()], [copy.deepcopy(o.state_dict()) for o in ns["optimizers"]])
    return SimpleNamespace(events=events, snaps=snaps, final=final, rng=torch.get_rng_state(), out=out)


def rows_of(out, name="cbs_train.jsonl"):
    return [json.loads(x) for x in (Path(out) / name).read_text().splitlines()]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """#37, train_small37.py, the copy without the record and the copy with it, 60 steps each (run once)."""
    out = tmp_path_factory.mktemp("cbs") / "x"
    return SimpleNamespace(orig=run3(ORIG), small=run3(SMALL), plain=run3(COPY), rec=run3(COPY, cbs_steps=TINY_POINTS,
                                                                                            out=out))


def test_without_the_record_the_copy_trains_as_37_and_train_small37(tiny):
    for other in (tiny.orig, tiny.small):
        assert T2T.same(other.final, tiny.plain.final) and torch.equal(other.rng, tiny.plain.rng)
        assert T2T.val_losses(other.events) == T2T.val_losses(tiny.plain.events)
    # train_small37.py's lines and synchronizes, one for one
    kinds = lambda r: [(k, re.sub(r"[0-9.]+", "#", s or "")) for k, s in r.events]  # noqa: E731
    assert kinds(tiny.small) == kinds(tiny.plain)
    assert not any(s.startswith("muonh_cbs") for k, s in tiny.plain.events if k == "print")


def test_the_record_changes_nothing_of_the_training(tiny):
    """Parameters, optimizer state (MuonH's momentum, AdamW's moments and steps), every val loss and the random state:
    the same, bit for bit, with and without the record (todo3.md "記録が学習を変えないこと")."""
    assert T2T.same(tiny.rec.final, tiny.plain.final) and torch.equal(tiny.rec.rng, tiny.plain.rng)
    assert T2T.val_losses(tiny.rec.events) == T2T.val_losses(tiny.plain.events)
    assert sorted(tiny.rec.snaps) == sorted(tiny.plain.snaps) == [0, TINY_K]
    for s in tiny.plain.snaps:
        assert T2T.same(tiny.rec.snaps[s], tiny.plain.snaps[s])
    # the training's own lines and synchronizes are the same; the record adds its muonh_cbs lines only
    own = lambda r: [(k, re.sub(r"[0-9.]+", "#", s or "")) for k, s in r.events  # noqa: E731
                     if not (s or "").startswith("muonh_cbs")]
    assert own(tiny.rec) == own(tiny.plain)


def test_the_record_writes_one_row_per_point(tiny):
    rows = rows_of(tiny.rec.out)
    assert [r["step"] for r in rows] == list(TINY_POINTS) and all(r["kind"] == "cbs_train" for r in rows)
    for r in rows:
        s = r["step"]
        assert (r["K"], r["beta"], r["tokens"], r["R"], r["b"], r["mb_seq"]) == (s + 1, 0.95, s * B_TINY, 2, MBS, MBS)
        assert r["lr_mult"] == S37.lr_mult(s, TINY_K, 1.0) == 1 - s / TINY_K
        assert r["status"] in ("ok", "no_estimate", "invalid") and set(r["seconds"]) == {
            "collect", "estimate", "decomposition", "ns", "total"}
        if r["status"] != "invalid":
            assert len(r["matrices"]) == 12 and set(r["estimates"]["muonh"]) == set(P.FORMS)
        assert len(r["ns"]) == 12  # the Newton-Schulz input record, every matrix
    events = rows_of(tiny.rec.out, "cbs_events.jsonl")
    assert events[0]["kind"] == "radius" and len(events[0]["names"]) == 12
    batch = [e for e in events if e["kind"] == "train_batch"]
    stepped = [e for e in events if e["kind"] == "train_step"]
    assert [e["step"] for e in batch] == [e["step"] for e in stepped] == list(TINY_POINTS)
    assert [e["status"] for e in stepped] == [r["status"] for r in rows]
    # the training batch's SHA-256: inputs and the last target, as uint16 little-endian bytes
    gen = T2T.batches()
    want = {}
    for s in range(TINY_K):
        inputs, targets = next(gen)
        if s in TINY_POINTS:
            buf = torch.cat([inputs.reshape(-1).to(torch.int64), targets.reshape(-1)[-1:].to(torch.int64)])
            want[s] = hashlib.sha256(buf.numpy().astype("<u2").tobytes()).hexdigest()
    assert {e["step"]: e["sha256"] for e in batch} == want
    assert all(e["tokens_before"] == e["step"] * B_TINY and e["tokens"] == B_TINY + 1 for e in batch)
    summary = json.loads((tiny.rec.out / "cbs_summary.json").read_text())
    assert summary["finished"] is True and summary["n_matrices"] == 12 and summary["errors"] == []
    assert summary["points"] == [[s, m] for m, s in enumerate(TINY_POINTS, 1)] and len(summary["done"]) == 8


def test_the_log_lines_hold_no_estimate(tiny):
    lines = [s for k, s in tiny.rec.events if k == "print" and s.startswith("muonh_cbs")]
    forms = [r"^muonh_cbs: config \{.*\}$", r"^muonh_cbs: points: train 8; 12 matrices$",
             r"^muonh_cbs: cbs_train step \d+ m \d+ (ok|no_estimate|invalid|error) \d+\.\d{3}s$", r"^muonh_cbs: wrote .+$"]
    assert all(any(re.match(f, s) for f in forms) for s in lines) and len(lines) == 1 + 1 + 8 + 1
    config = json.loads(lines[0][len("muonh_cbs: config "):])
    assert set(config) == {"steps", "batch_tokens", "train_steps", "n_matrices", "mb_seq", "beta", "cooldown_frac",
                           "determinism", "code_sha256"}
    assert config["code_sha256"] == {k: v["sha256"] for k, v in X.code_files().items()}
    assert str(tiny.rec.out) not in lines[0]  # no path: a path holding "val_loss" would make the log unreadable
    assert config["n_matrices"] == 12 and config["steps"] == list(TINY_POINTS) and config["determinism"] == "keep"
    assert not any("val_loss" in s for s in lines)
    # the readers of the log: no line of the record is malformed
    log = "\n".join(s for k, s in tiny.rec.events if k == "print") + "\n"
    assert not T2.read_timing(log.encode())["malformed"]
    parsed = track3_log.parse(b"code\n" + b"=" * 100 + b"\n" + log.encode())
    assert len(parsed.trials) == 1 and not parsed.trials[0].malformed
    assert T.cbs_config(log.encode())["steps"] == list(TINY_POINTS)


def stream_m_module():
    """A stand-in exp04_cbs whose Hooks are stream M's own (MUONH_TRAIN_CBS=steps, probe and NS off, keep)."""
    def make(model, optimizers, *, batch_size, train_steps, steps, out, print0, ns_fn, mb_seq):
        ccfg = S37.Config("rec37", "off", "steps", "off", tuple(steps), "keep")
        res = dict(shards=[dict(index=95, file="s0", tokens=1)], first_index=95, blocks=[], seqs=8192, seq_len=1024)
        return S37.Hooks(ccfg, model, optimizers, batch_size, train_steps, [], {}, res, out=out, print0=print0,
                         load_shard=None, ns_fn=ns_fn, train_mb_seq=mb_seq)
    return SimpleNamespace(Hooks=make)


def test_the_record_is_stream_m_s(tiny, tmp_path, monkeypatch):
    """The same loop with stream M's Hooks (its 72 matrices set to the tiny model's 12): every value of every row of
    cbs_train.jsonl is the same; only the seconds differ (todo3.md revision 1: the method of exp03 stream M)."""
    monkeypatch.setattr(S37, "N_MATRICES", 12)
    m = run3(COPY, cbs_steps=TINY_POINTS, out=tmp_path / "m", module=stream_m_module())
    assert T2T.same(m.final, tiny.plain.final) and torch.equal(m.rng, tiny.plain.rng)
    ours, theirs = rows_of(tiny.rec.out), rows_of(tmp_path / "m")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    assert strip(ours) == strip(theirs) and len(ours) == 8
    # numbers, not only failures: as at step 762 of the base run, the last point is below Algorithm 1's LR floor
    assert [r["status"] for r in ours] == ["ok"] * 7 + ["no_estimate"]
    assert all(r["estimates"]["muonh"]["up"]["b_muonh_seq"] > 0 and r["estimates"]["kappa_w"] > 0 for r in ours)
    ev_ours = [e for e in rows_of(tiny.rec.out, "cbs_events.jsonl") if e["kind"] != "train_batch"]
    ev_theirs = [e for e in rows_of(tmp_path / "m", "cbs_events.jsonl") if e["kind"] != "train_batch"]
    drop = ("seconds", "sync_seconds")
    assert [{k: v for k, v in e.items() if k not in drop} for e in ev_ours] == \
        [{k: v for k, v in e.items() if k not in drop} for e in ev_theirs]


@pytest.mark.parametrize("target, reason", [("collector_v2", "collector: RuntimeError: test"),
                                            ("composite2", "estimate: RuntimeError: test")])
def test_a_failed_estimate_is_an_invalid_point_and_the_training_goes_on(tiny, tmp_path, monkeypatch, target, reason):
    def boom(*a, **k):
        raise RuntimeError("test")
    monkeypatch.setattr(P, target, boom)
    r = run3(COPY, cbs_steps=TINY_POINTS, out=tmp_path / "f")
    assert T2T.same(r.final, tiny.plain.final) and torch.equal(r.rng, tiny.plain.rng)
    assert T2T.val_losses(r.events) == T2T.val_losses(tiny.plain.events)
    rows = rows_of(tmp_path / "f")
    assert [x["step"] for x in rows] == list(TINY_POINTS)
    assert all(x["status"] == "invalid" and x["reason"] == reason for x in rows)
    assert all(not T.point_valid(x)[0] for x in rows)


def test_the_matrices_are_counted_from_the_model():
    """48 for the 8-layer model (todo3.md), 12 for the 2-layer one; the rule is MuonH's own param list."""
    for layers, dim, n in ((8, 384, 48), (2, 128, 12), (12, 768, 72)):
        with torch.device("meta"):
            model = T2T.architecture(COPY)["GPT"](vocab_size=64, num_layers=layers, model_dim=dim)
        named = [q for name, q in model.named_parameters() if name.startswith("blocks.") and q.ndim == 2]
        assert len(named) == n and {id(q) for q in named} == {id(q) for q in model.blocks.parameters() if q.ndim == 2}
    assert not re.search(r"N_MATRICES|\b72\b|\b48\b", (EXP / "exp04_cbs.py").read_text().split('"""', 2)[2])


def tiny_hooks(tmp_path, steps=TINY_POINTS, K_steps=TINY_K):
    torch.manual_seed(0)
    model = T2T.architecture(COPY)["GPT"](vocab_size=V, num_layers=LAYERS, model_dim=DIM)
    optim = dict(torch=torch, Tensor=Tensor, dist=FAKE_DIST)
    exec(T2T.between(COPY, "def zeropower_via_newtonschulz5", "########################################\n#"
                     "                Setup").replace("@torch.compile\n", ""), optim)
    opt = optim["MuonH"]([q for q in model.blocks.parameters() if q.ndim == 2], lr=0.018)
    opt.param_groups[0]["cooldown_frac"] = 1.0
    return X.Hooks(model, [opt], batch_size=B_TINY, train_steps=K_steps, steps=steps, out=tmp_path / "h",
                   print0=lambda *a, **k: None, ns_fn=optim["zeropower_via_newtonschulz5"], mb_seq=MBS)


@pytest.mark.parametrize("steps, words", [((0, 5), "not in 1..59"), ((5, 60), "not in 1..59"),
                                          ((7, 5), "ascending"), ((5, 5), "ascending"), ((), "ascending")])
def test_the_hooks_refuse_wrong_steps_before_training(tmp_path, steps, words):
    with pytest.raises(SystemExit, match=words):
        tiny_hooks(tmp_path, steps)


def test_the_hooks_need_world_size_1(tmp_path, monkeypatch):
    monkeypatch.setattr(S37, "_rank_world", lambda: (0, 2))
    with pytest.raises(SystemExit, match="world size 1"):
        tiny_hooks(tmp_path)


def test_the_val_interval_is_one_setting():
    """The loop reads the interval from args only (a later --val-every-tokens sets args.val_every)."""
    r = run3(COPY, val_every=20)
    assert [s for s, _, _ in T2T.val_losses(r.events)] == ["0", "20", "40", "60"]
    assert "125" not in T2T.between(COPY, "    train_loader = distributed_data_generator(", "\ndist.destroy")


# ----------------------------------------------------------------------------- 3. the points, the table, the rules

def test_the_points_are_todo3_md_s():
    assert T.todo3_points(763) == POINTS == T.BY_NAME["base"].cbs_steps
    assert POINTS == tuple(math.floor(j * 763 / 8) for j in range(1, 8)) + (762,)
    # the LR multiplier at each point (#37's MuonH: cooldown_frac 1.0) and Algorithm 1's floor 0.1
    mults = [S37.lr_mult(s, 763, 1.0) for s in POINTS]
    assert all(m >= 0.1 for m in mults[:-1]) and mults[-1] < 0.1


def test_the_table_is_todo3_md():
    """todo3.md "固定する条件": 8 layers, width 384, batch 524,288, 763 steps, no stop step, the eight points."""
    (run,) = T.RUNS
    assert (run.name, run.num_layers, run.model_dim, run.batch_size, run.schedule_tokens, run.stop_step,
            run.cbs_steps, run.after) == ("base", 8, 384, 524288, 400031744, None, POINTS, None)
    assert (run.train_steps, run.end_step, run.end_tokens) == (763, 763, 400031744)
    assert run.val_steps() == [0, 125, 250, 375, 500, 625, 750, 763]
    assert run.train_args(cbs_out="/w") == ("--num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens "
                                            "400031744 --cbs-steps 95,190,286,381,476,572,667,762 --cbs-out /w").split()
    assert T.method(run) == "muonh37_l8_d384" and T.model_parameters(8, 384) == 52_874_112


def test_a_later_row_is_one_more_line():
    """A row with a stop step and its own points (the next TODO's form) passes the same rules."""
    run = T.Run("b131k", 8, 384, 131072, 400031744, stop_step=2000, cbs_steps=(250, 1999), after="base")
    assert run.problems() == [] and run.end_step == 2000 and run.val_steps()[-1] == 2000
    a = parse_args_of_copy()(run.train_args(cbs_out="/w"))
    assert (a.train_steps, a.stop_step, a.cbs_steps) == (3052, 2000, (250, 1999))


@pytest.mark.parametrize("row, words", [
    (T.Run("x", 8, 384, 524288, 400031744, cbs_steps=(95, 763)), "not in 1..762"),
    (T.Run("x", 8, 384, 524288, 400031744, cbs_steps=(190, 95)), "ascending"),
    (T.Run("x", 8, 384, 524288, 400031744, stop_step=250, cbs_steps=(250,)), "not in 1..249"),
    (T.Run("x", 8, 384, 524288, 400031744, stop_step=100), "multiple of 125"),
    (T.Run("x", 8, 384, 100000, 400031744), "multiple of 65536"),
    (T.Run("Base_1", 8, 384, 524288, 400031744), "lowercase"),
])
def test_a_wrong_row_is_found_before_anything_starts(row, words):
    assert any(words in p for p in row.problems())


def texts(*pairs):
    return [(s, 763, v) for s, v in pairs]


@pytest.mark.parametrize("pairs, step", [
    (((0, "10.82584"), (125, "4.50000"), (250, "4.60000")), 250),       # exactly 0.1
    (((0, "10.82584"), (125, "4.50000"), (250, "4.59999")), None),      # 0.09999
    (((0, "4.00000"), (125, "4.10000")), 125),                          # step 125 against step 0
    (((0, "4.00000"), (125, "3.50000"), (250, "3.70000"), (375, "3.60000")), 250),  # the val just before only
    (((0, "4.00000"), (125, "3.50000"), (250, "3.55000"), (375, "3.64999")), None),  # 0.14999 over two vals
    (((0, "4.00000"), (125, "nan"), (250, "4.50000")), None),           # a non-finite value is nonfinite's
    (((0, "4.00000"), (750, "3.85000"), (763, "3.95000")), 763),        # at the last val too
])
def test_the_rule_of_diverged(pairs, step):
    got = T.diverged_point(texts(*pairs))
    assert (got and got["step"]) == step
    if got:
        assert Decimal(got["rise"]) >= Decimal("0.1") and got["previous_step"] < got["step"]


def test_diverged_is_judged_per_log(tmp_path):
    """Each log on its own: a second log starts again at step 0."""
    (tmp_path / "logs").mkdir()
    line = "step:{}/763 val_loss:{} train_time:0.000s step_avg:1.00ms\n"
    (tmp_path / "logs" / "a.txt").write_text("".join(line.format(s, v) for s, v in ((0, "10.82584"), (125, "4.00000"))))
    (tmp_path / "logs" / "b.txt").write_text("".join(line.format(s, v) for s, v in (
        (0, "10.82584"), (125, "4.20000"), (250, "4.25000"))))
    assert T.diverged_in(tmp_path) is None
    (tmp_path / "logs" / "b.txt").write_text("".join(line.format(s, v) for s, v in (
        (0, "10.82584"), (125, "4.20000"), (250, "4.30000"))))
    assert T.diverged_in(tmp_path)["step"] == 250


@pytest.mark.parametrize("text, want", [("3.84740", "3.85740"), ("2.87650", "2.88650"), ("3.99995", "4.00995"),
                                        ("10.00000", "10.01000"), ("nan", None), ("inf", None), ("-inf", None),
                                        ("x", None)])
def test_the_target_val_loss(text, want):
    """The last val loss as printed + 0.01, 5 decimals, in decimal arithmetic (never a float's last digits)."""
    got, number = T.target_val_loss(text)
    assert got == want and (number == float(want) if want else number is None)


@pytest.mark.parametrize("row, valid", [
    (dict(status="ok", estimates=dict(muonh=dict(up={}))), True),
    (dict(status="no_estimate", estimates=dict(muonh=dict(up={}))), True),
    (dict(status="invalid", reason="eigenvalue ratio below", estimates=dict(muonh=dict(up={}))), False),
    (dict(status="invalid", reason="collector: x"), False),
    (dict(status="ok"), False), (None, False),
])
def test_a_valid_point(row, valid):
    """todo3.md revision 1 "合格基準": not invalid, with MuonH's estimates in the row; no_estimate is valid."""
    assert T.point_valid(row)[0] is valid


# ----------------------------------------------------------------------------- 4. the tools on a stand-in Colab

FAKE_TORCHRUN3 = r'''#!{python}
import json, os, sys, time, uuid
conf = json.load(open(os.environ["FAKE_CONF"]))
with open(os.environ["FAKE_PIDS"], "a") as f:
    f.write(f"torchrun {{os.getpid()}}\n")
if conf.get("env_out"):
    json.dump(dict(os.environ), open(conf["env_out"], "w"))
i = next(k for k, a in enumerate(sys.argv) if a.endswith("train_small37_cbs.py"))
script, opts = sys.argv[i], dict(zip(sys.argv[i + 1::2], sys.argv[i + 2::2]))
B, S = int(opts["--batch-size"]), int(opts["--schedule-tokens"])
total = S // B
stop = int(opts.get("--stop-step", total))
points = [int(x) for x in opts["--cbs-steps"].split(",")] if "--cbs-steps" in opts else []
cbs_out, rows = opts.get("--cbs-out"), conf.get("cbs_rows", {{}})
os.makedirs("logs", exist_ok=True)
log = f"logs/{{uuid.uuid4()}}.txt"
print(log, flush=True)
with open(log, "wb") as f:
    f.write(open(script, "rb").read() + b"\n")
def out(s, console=True):
    with open(log, "a") as f:
        f.write(s + "\n")
    if console:
        print(s, flush=True)
def cbs(name, row):
    with open(os.path.join(cbs_out, name), "a") as f:
        f.write(json.dumps(row) + "\n")
out("=" * 100, False)
out(conf.get("running", {running!r}), False)
out("=" * 100, False)
out(f"exp04_args: num_layers:{{opts['--num-layers']}} model_dim:{{opts['--model-dim']}} batch_size:{{B}} "
    f"schedule_tokens:{{S}} train_steps:{{total}} stop_step:{{opts.get('--stop-step')}}", False)
out(f"exp04_timing: process_start at:{{time.time():.3f}}")
if points:
    cbs("cbs_events.jsonl", dict(kind="radius", step=0, when="before step 0", names=["m0"], shapes=[[1, 1]],
                                 w_frob=[1.0]))
    open(os.path.join(cbs_out, "cbs_train.jsonl"), "a").close()
    out("muonh_cbs: config " + json.dumps(dict(steps=points, n_matrices=48), sort_keys=True))
tt = 0.0
for s in range(stop + 1):
    if s % 125 == 0 or s == total:
        v = float(conf.get("values", {{}}).get(str(s), 4.0 - s * 0.0002))
        c = time.time()
        out(f"step:{{s}}/{{total}} val_loss:{{v:.5f}} train_time:{{tt:.3f}}s step_avg:100.00ms")
        out(f"exp04_timing: val step:{{s}} clock_stop:{{c:.3f}} start:{{c:.3f}} end:{{time.time():.3f}} "
            f"max_memory_allocated:{{conf.get('alloc', 2000000000)}}")
    if s == stop:
        break
    if s == conf.get("die_at"):
        print("Traceback (most recent call last):\nRuntimeError: something", flush=True)
        sys.exit(1)
    if s in points:
        m = points.index(s) + 1
        row = dict(rows.get(str(s), dict(status="ok", estimates=dict(muonh=dict()))), kind="cbs_train", step=s)
        cbs("cbs_events.jsonl", dict(kind="train_batch", step=s, m=m, sha256="0" * 64, tokens=B + 1,
                                     tokens_before=s * B, seconds=0.01))
        cbs("cbs_train.jsonl", row)
        cbs("cbs_events.jsonl", dict(kind="train_step", step=s, m=m, record="cbs_train", status=row["status"],
                                     sync_seconds=0.05, w_frob=[1.0], seconds=0.2))
        out(f"muonh_cbs: cbs_train step {{s}} m {{m}} {{row['status']}} 0.200s")
    time.sleep(conf.get("step_sleep", 0))
    tt += 0.1
    print(f"step:{{s + 1}}/{{total}} train_time:{{tt:.3f}}s step_avg:100.00ms", flush=True)
    if s + 1 in (1, 50):
        out(f"exp04_timing: step_end step:{{s + 1}} at:{{time.time():.3f}} train_time:{{tt:.3f}}")
if points:
    with open(os.path.join(cbs_out, "cbs_summary.json"), "w") as f:
        json.dump(dict(finished=True, n_matrices=48, errors=[]), f)
    print(f"muonh_cbs: wrote {{cbs_out}}", flush=True)
sys.exit(conf.get("exit", 0))
'''
START3 = r'''import argparse, json, sys
repo, run, overrides = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, repo + "/experiments/exp04_small_scale_colab")
import exp04_common as K
import todo3_run as R
args = argparse.Namespace(run=run, data=None, drive=None, torchrun=None, dry_run=False)
try:
    code = R.start(args, _test_overrides=overrides)
except K.ToolError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    code = 1
sys.exit(code)
'''
TOOLS3 = ("train_small37.py", "todo2_common.py", "todo2_run.py", "exp04_todo2_check.py", "todo2_upload_wandb.py",
          "train_small37_cbs.py", "exp04_cbs.py", "todo3_common.py", "todo3_run.py", "exp04_todo3_check.py",
          "todo3_upload_wandb.py")
COPIED3 = T1.COPIED + tuple(f"experiments/exp04_small_scale_colab/{n}" for n in TOOLS3)


def cbs_row(step, status=None, null=(), K_steps=763, B=524288, n=48):
    """A cbs_train row in record_train's form with known values: per form i (up, lo, d0t0, dit0) B_core = 100 (i + 1)
    + step sequences and B_muonh = B_core / 2; S1 50 and 51 sequences; B_simple 10 sequences."""
    lr = 1 - step / K_steps
    muonh = {}
    for i, f in enumerate(P.FORMS):
        core = None if f in null else float(100 * (i + 1) + step)
        muonh[f] = dict(D=-1.0 if f in null else float(i + 2), note=f"signal <= 0: D = -1.0" if f in null else None,
                        b_core_seq=core, b_core_tokens=None if core is None else core * 1024,
                        b_muonh_seq=None if core is None else core / 2,
                        b_muonh_tokens=None if core is None else core * 512)
    s1 = {f: dict(D=1.0, note=None, b_s1_seq=50.0 + j, b_s1_tokens=(50.0 + j) * 1024) for j, f in enumerate(P.S1_FORMS)}
    est = dict(R=8, b=64, B_seq=B // 1024, B_tokens=B, beta=0.95, K=step + 1, kappa_w=0.5, kappa_stationary=0.05,
               N=1.0, N_s1=1.0, muonh=muonh, width=1.5, radial=dict(up=0.1, lo=0.2, up_over_d0=0.01, lo_over_di=0.02),
               s1=s1, simple=dict(tr_sigma=1.0, grad_sq=2.0, b_simple_seq=10.0, b_simple_tokens=10240.0,
                                  b_simple_corr_seq=11.0, b_simple_corr_tokens=11264.0, corr_note=None),
               invalid=False, invalid_reason=None)
    reasons = [] if lr >= 0.1 else [f"lr below floor: {lr} < 0.1"]
    row = dict(kind="cbs_train", step=step, tokens=step * B, B_seq=B // 1024, B_tokens=B, R=8, b=64, mb_seq=64, k=1,
               lr_mult=lr, beta=0.95, K=step + 1, kappa=dict(kappa_w=0.5, kappa_stationary=0.05),
               status=status or ("no_estimate" if reasons else "ok"), reason=None,
               estimates=est, matrices=[dict(name=f"m{i}") for i in range(n)], alg1_terms=None,
               alg1={k: dict(status="no_estimate" if reasons else "ok", reasons=list(reasons)) for k in P.PROBE_KEYS},
               ns=[dict(name=f"m{i}") for i in range(n)],
               seconds=dict(collect=0.1, estimate=0.05, decomposition=0.02, ns=0.03, total=0.3))
    if status == "invalid":
        row.update(reason="estimate: RuntimeError: boom")
        for key in ("estimates", "matrices"):
            row.pop(key)
    return row


@pytest.fixture(scope="module")
def template3(tmp_path_factory):
    repo = tmp_path_factory.mktemp("template3") / "optim-cbs"
    names = list(COPIED3) + [str(p.relative_to(REPO)) for p in (REPO / "third_party" / "modded_nanogpt").iterdir()
                             if p.is_file()]
    for rel in names:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, repo / rel)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    T1.git(repo, "add", "-A")
    T1.git(repo, "commit", "-q", "-m", "base")
    return repo


class Colab3:
    def __init__(self, tmp, template, monkeypatch):
        self.tmp = tmp
        self.content = tmp / "content"
        self.repo = self.content / "optim-cbs"
        shutil.copytree(template, self.repo, symlinks=True)
        self.head = T1.git(self.repo, "rev-parse", "HEAD")
        self.drive = self.content / "drive" / "MyDrive" / "optim-cbs" / "exp04" / "todo3"
        self.drive.mkdir(parents=True)
        (self.content / "drive" / ".exp04_test_mounted").write_text("")
        data = self.content / "track3data" / "fineweb10B"
        data.mkdir(parents=True)
        (data / "fineweb_val_000000.bin").write_bytes(b"x")
        manifest = data.parent / "manifest.json"
        manifest.write_text('{"fake": true}\n')
        (tmp / "boot_id").write_text("boot-A\n")
        fakes = tmp / "fakes"
        fakes.mkdir()
        self.torchrun = T1.write_exe(fakes / "torchrun", FAKE_TORCHRUN3.format(python=PY, running=T1.RUNNING))
        smi = T1.write_exe(fakes / "nvidia-smi", T1.FAKE_SMI.format(python=PY))
        probe = T1.write_exe(fakes / "probe-python", T1.FAKE_PROBE.format(python=PY))
        (tmp / "start3.py").write_text(START3)
        self.pids = tmp / "pids.txt"
        self.confs = {n: tmp / f"{n}.json" for n in ("torchrun", "smi", "probe")}
        self.rows = {str(s): cbs_row(s) for s in POINTS}
        for p in self.confs.values():
            p.write_text("{}")
        self.conf("torchrun")
        self.env = dict(
            EXP04_TEST="1", EXP04_CONTENT=str(self.content), EXP04_BOOT_ID_FILE=str(tmp / "boot_id"),
            EXP04_TEST_MANIFEST_SHA256=K.sha256_file(manifest), EXP04_NVIDIA_SMI=str(smi),
            EXP04_PYTHON_FOR_PROBE=str(probe), EXP04_TORCHRUN=str(self.torchrun),
            FAKE_CONF=str(self.confs["torchrun"]), FAKE_SMI_CONF=str(self.confs["smi"]),
            FAKE_PROBE_CONF=str(self.confs["probe"]), FAKE_PIDS=str(self.pids),
            EXP04_T3_POLL_S="0.05", EXP04_T3_HEARTBEAT_S="0.3", EXP04_T3_SMI_S="0.05", EXP04_T3_DRIVE_SYNC_S="0.2",
            EXP04_T3_START_WAIT_S="30", EXP04_T3_WATCH_S="0.1", EXP04_T_KILL_GRACE_S="1",
            EXP04_T_DRIVE_TIMEOUT_S="5")
        for k, v in self.env.items():
            monkeypatch.setenv(k, v)
        for k in ("PYTORCH_CUDA_ALLOC_CONF", "EXP04_TEST_FAIL"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(K, "REPO", self.repo)

    def conf(self, which, **values):
        base = dict(cbs_rows=self.rows) if which == "torchrun" else {}
        self.confs[which].write_text(json.dumps(dict(base, **values)))

    def start(self, run="base", extra=None):
        overrides = dict(self.env, **(extra or {}))
        cmd = [PY, str(self.tmp / "start3.py"), str(self.repo), run, json.dumps(overrides)]
        return subprocess.run(cmd, env=T1.base_env(), capture_output=True, text=True, timeout=180)

    def cli(self, tool, *args, extra=None):
        env = T1.base_env(dict(self.env, **(extra or {})))
        return subprocess.run([PY, str(self.repo / "experiments" / "exp04_small_scale_colab" / tool), *args],
                              env=env, capture_output=True, text=True, timeout=180)

    def work(self, rid):
        return self.content / "exp04_runs" / rid

    def on_drive(self, rid):
        return K.read_json(self.drive / rid / "ledger.json")

    def started(self, rid):
        return T1.wait_for(lambda: (self.work(rid) / "started.json").exists() and
                           K.read_json(self.work(rid) / "started.json"))

    def closed(self, rid, timeout=120):
        def done():
            path = self.work(rid) / "ledger.json"
            rec = K.read_json(path) if path.exists() else {}
            pid_file = self.work(rid) / "supervisor.pid"
            alive = pid_file.exists() and K.pid_alive(int(pid_file.read_text()))
            return rec if rec.get("status") not in (None, "running") and not alive else None
        return T1.wait_for(done, timeout)

    def pid_lines(self):
        return [line.split() for line in self.pids.read_text().splitlines()] if self.pids.exists() else []

    def cleanup(self):
        pids = [int(p.read_text()) for p in (self.content / "exp04_runs").glob("*/supervisor.pid")]
        pids += [int(n) for _, n in self.pid_lines()]
        for pid in pids:
            if K.pid_alive(pid) and str(self.tmp) in K.command_line(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.fixture
def colab3(tmp_path, template3, monkeypatch):
    c = Colab3(tmp_path, template3, monkeypatch)
    yield c
    c.cleanup()


def ns3(run="base", dry=False):
    return argparse.Namespace(run=run, data=None, drive=None, torchrun=None, dry_run=dry)


def refused(match):
    with pytest.raises(K.ToolError, match=match):
        R3.start(ns3(), _test_overrides={})


def put_trial(drive, attempt, status, **kw):
    """A TODO3 trial on Drive as the tools leave it (the fields the checks read)."""
    run = T.BY_NAME["base"]
    rid = T.run_id("base", attempt)
    rec = dict(run_id=rid, protocol_revision="c" * 40, role="base", method=T.method(run),
               horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch_size // 1024,
               tokens_per_update=run.batch_size, seed_role="none", seed="torch_default",
               model_parameters=T.model_parameters(8, 384), planned_tokens=run.end_tokens,
               gpu_model="NVIDIA A100-SXM4-40GB", gpu_count=1, estimated_gpu_hours=0.3, hard_gpu_hour_cap=1.0,
               gpu_name=A100_40[0], gpu_memory_total_mib=A100_40[1],
               data_manifest_hash="m", optimizer_config_hash="o", lr_schedule_hash="o", experiment="exp04",
               name="base", attempt=attempt, status=status, batch_size=run.batch_size, stop_step=None,
               train_steps=run.train_steps, end_step=run.end_step, cbs_steps=list(run.cbs_steps),
               start_epoch=time.time() - 5000, start_time=K.iso(), heartbeats=[], runtime_id="rt-old",
               stop_requests_accepted=[], test_mode=False, work_dir=str(Path(drive).parent / "nowhere" / rid))
    rec.update(kw)
    folder = Path(drive) / rid
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "ledger.json").write_text(K.json_text(rec))
    return rec


def no_secret_values(text):
    return not any(v in text for v in T1.SECRETS.values())


def test_base_runs_to_complete_with_every_record(colab3):
    env_out = colab3.tmp / "torchrun_env.json"
    colab3.conf("torchrun", env_out=str(env_out))
    res = colab3.start(extra=T1.SECRETS)
    assert res.returncode == 0, res.stderr
    rid = f"{BASE}_a1"
    assert f"run id: {rid}" in res.stdout
    rec = colab3.closed(rid)
    assert rec["status"] == "complete", rec["status_note"]
    work = colab3.work(rid)
    assert rec["command"][1:] == ["--standalone", "--nproc_per_node=1",
                                  str(colab3.repo / "experiments/exp04_small_scale_colab/train_small37_cbs.py"),
                                  *"--num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 400031744 "
                                   "--cbs-steps 95,190,286,381,476,572,667,762 --cbs-out".split(), str(work)]
    assert rec["code_in_log_matches"] is True and rec["torchrun_exit_code"] == 0 and rec["test_mode"] is True
    assert rec["final_step"] == 763 and rec["tokens_trained"] == 400_031_744 and rec["last_train_step"] == 763
    assert rec["timing_complete"] is True and rec["exp04_args"]["stop_step"] is None
    assert [p[0] for p in rec["val_points"]] == [0, 125, 250, 375, 500, 625, 750, 763]
    assert (rec["role"], rec["method"], rec["experiment"], rec["wandb_group"], rec["wandb_run_name"]) == \
        ("base", "muonh37_l8_d384", "exp04", "exp04-todo3", rid)
    assert rec["model_parameters"] == 52_874_112 and rec["planned_tokens"] == 400_031_744
    assert rec["hard_gpu_hour_cap"] == 1.0 and rec["cap_s"] == 3600 and rec["attempt"] == 1 and rec["retry_of"] is None
    assert all(rec[k] not in (None, "") for k in LED.REQUIRED_AT_START)
    assert rec["cbs_steps"] == list(POINTS) and rec["end_step"] == 763 and rec["stop_step"] is None
    assert rec["cbs_sha256"] == K.sha256_file(colab3.repo / T.CBS_REL)
    # the estimate records and the target (todo3.md "記録")
    assert rec["cbs_points_valid"] == 8 and [p["step"] for p in rec["cbs_points"]] == list(POINTS)
    assert [p["status"] for p in rec["cbs_points"]] == ["ok"] * 7 + ["no_estimate"]
    assert rec["cbs_files"] == {n: True for n in T.CBS_FILES} and rec["cbs_config"]["steps"] == list(POINTS)
    assert rec["final_val_loss_text"] == "3.84740" and rec["target_val_loss"] == "3.85740"
    assert rec["diverged"] is None and rec["cbs_drive_copy"]["ok"] is True
    drive = colab3.on_drive(rid)
    assert drive["status"] == "complete" and drive["drive_pending"] is False
    for name in ("torchrun.out", "gpu_memory.csv", "supervisor.out", "started.json", f"logs/{rec['track3_logs'][0]}",
                 *T.CBS_FILES):
        assert (colab3.drive / rid / name).exists(), name
    for name in T.CBS_FILES:
        assert (colab3.drive / rid / name).read_bytes() == (work / name).read_bytes()
    # secrets: never in torchrun's environment, the record or the Drive files
    env = json.loads(env_out.read_text())
    assert not any(n in env for n in SECRET_NAMES)
    for path in (colab3.drive / rid).rglob("*"):
        if path.is_file():
            assert no_secret_values(path.read_text(errors="replace")), path
    assert T.current_file().read_text().strip() == rid
    # watch: the step, the time and the points; never a val loss or an estimate
    w = colab3.cli("todo3_run.py", "watch", "--run-id", rid)
    assert w.returncode == 0 and "the trial has ended" in w.stdout
    assert "train step 763/763" in w.stdout and "estimate points 8/8" in w.stdout and "complete" in w.stdout
    assert "3.84740" not in w.stdout and "val_loss" not in w.stdout and "b_muonh" not in w.stdout


def test_a_jump_of_the_val_loss_stops_the_run_as_diverged(colab3):
    colab3.conf("torchrun", values={"250": "4.07500"}, step_sleep=0.02)  # 3.97500 at 125: exactly 0.1 above
    assert colab3.start().returncode == 0
    rid = f"{BASE}_a1"
    rec = colab3.closed(rid)
    assert rec["status"] == "diverged" and rec["stop_kind"] == "diverged", rec["status_note"]
    assert (rec["stop"]["step"], rec["stop"]["previous_step"], rec["stop"]["rise"]) == (250, 125, "0.10000")
    assert rec["diverged"]["step"] == 250 and rec["last_train_step"] < 763 and rec["final_step"] == 250
    assert rec["target_val_loss"] is None and "0.10000 above 3.97500 at step 125" in rec["status_note"]
    refused("ended diverged: no later TODO3 run starts")


def test_a_jump_at_the_last_val_ends_diverged_without_a_stop(colab3):
    colab3.conf("torchrun", values={"763": "3.95000"})  # 3.85000 at 750
    assert colab3.start().returncode == 0
    rec = colab3.closed(f"{BASE}_a1")
    assert rec["status"] == "diverged" and rec["stop_kind"] is None and rec["torchrun_exit_code"] == 0
    assert rec["final_step"] == 763 and rec["diverged"]["step"] == 763 and rec["target_val_loss"] is None


def test_a_rise_below_0_1_goes_on(colab3):
    colab3.conf("torchrun", values={"250": "4.07499"})
    assert colab3.start().returncode == 0
    rec = colab3.closed(f"{BASE}_a1")
    assert rec["status"] == "complete" and rec["diverged"] is None


@pytest.mark.parametrize("status", T.STOP_ALL)
def test_any_stop_status_refuses_every_later_start(colab3, status):
    put_trial(colab3.drive, 1, status)
    refused(f"ended {status}: no later TODO3 run starts")


def test_a_running_trial_a_late_finish_or_a_complete_run_refuses(colab3):
    put_trial(colab3.drive, 1, "running")
    refused("still running")
    shutil.rmtree(colab3.drive / f"{BASE}_a1")
    put_trial(colab3.drive, 1, "complete")
    refused("already has")
    (colab3.drive / f"{BASE}_a1" / "ledger.late_finish.json").write_text("{}")
    refused("a closed record met a newer end")


def test_after_an_interrupted_trial_the_next_attempt_names_it(colab3):
    put_trial(colab3.drive, 1, "interrupted")
    (colab3.drive / f"{BASE}_a2").mkdir()  # a start that failed before torchrun: its number is skipped
    assert colab3.start().returncode == 0
    rec = colab3.closed(f"{BASE}_a3")
    assert rec["attempt"] == 3 and rec["retry_of"] == f"{BASE}_a1" and rec["failed_starts_before"] == [f"{BASE}_a2"]
    assert rec["status"] == "complete" and colab3.on_drive(f"{BASE}_a1")["status"] == "interrupted"


def test_an_environment_that_is_not_todo3_s_only_refuses(colab3):
    colab3.conf("smi", name="Tesla T4", total=15360)
    refused(re.escape("gpu: GPU 'Tesla T4'"))
    assert not any(colab3.drive.iterdir()) and not (colab3.content / "exp04_runs").exists()


def test_a_dirty_tree_refuses(colab3):
    (colab3.repo / "experiments" / "exp04_small_scale_colab" / "exp04_cbs.py").write_text("changed\n")
    refused("the working tree is not clean")


def test_dry_run_makes_nothing_and_shows_the_command(colab3, capsys):
    assert R3.start(ns3(dry=True), _test_overrides={}) == 0
    out = capsys.readouterr().out
    assert "dry run: nothing is made" in out and f"run id: {BASE}_a1" in out
    assert ("train_small37_cbs.py --num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 400031744 "
            f"--cbs-steps 95,190,286,381,476,572,667,762 --cbs-out {colab3.work(BASE + '_a1')}") in out
    assert "(diverged)" in out
    assert not any(colab3.drive.iterdir()) and not (colab3.content / "exp04_runs").exists()


def test_a_nonfinite_val_loss_stops_the_run(colab3):
    colab3.conf("torchrun", values={"125": "nan"}, step_sleep=0.02)
    assert colab3.start().returncode == 0
    rec = colab3.closed(f"{BASE}_a1")
    assert rec["status"] == "nonfinite" and rec["stop_kind"] == "nonfinite" and rec["stop"]["step"] == 125
    assert rec["final_step"] == 125 and rec["last_train_step"] < 763
    refused("ended nonfinite")


def test_an_exception_and_the_cap(colab3):
    colab3.conf("torchrun", die_at=60)
    assert colab3.start().returncode == 0
    rec = colab3.closed(f"{BASE}_a1")
    assert rec["status"] == "exception" and rec["torchrun_exit_code"] == 1


def test_the_cap_stops_a_run_that_still_trains(colab3):
    colab3.conf("torchrun", step_sleep=0.05)
    assert colab3.start(extra=dict(EXP04_T3_CAP_S="1")).returncode == 0
    rec = colab3.closed(f"{BASE}_a1")
    assert rec["status"] == "stopped_cap" and rec["stop_kind"] == "cap" and rec["cap_s"] == 1.0
    assert rec["last_train_step"] < 763


def test_stop_while_training_is_stopped_by_user(colab3):
    colab3.conf("torchrun", step_sleep=0.05, values={"0": 7.12345})
    assert colab3.start().returncode == 0
    rid = f"{BASE}_a1"
    st = colab3.started(rid)
    T1.wait_for(lambda: T2.train_lines(colab3.work(rid) / "torchrun.out"))
    os.kill(st["supervisor_pid"], signal.SIGINT)  # what a cell's stop button sends first: ignored
    time.sleep(0.3)
    assert K.pid_alive(st["supervisor_pid"])
    res = colab3.cli("todo3_run.py", "stop", "--run-id", rid)
    assert res.returncode == 0 and "stopped_by_user" in res.stdout and "TODO3" in res.stdout
    rec = colab3.closed(rid)
    assert rec["status"] == "stopped_by_user" and len(rec["stop_requests_accepted"]) == 1
    assert not K.pid_alive(st["torchrun_pid"])
    w = colab3.cli("todo3_run.py", "watch", "--run-id", rid)
    assert w.returncode == 0 and "stopped_by_user" in w.stdout and "7.12345" not in w.stdout
    assert colab3.cli("todo3_run.py", "stop", "--run-id", rid).returncode == 1


def test_the_supervisor_s_exception_is_a_tool_error(colab3):
    colab3.conf("torchrun", step_sleep=0.05)
    assert colab3.start(extra=dict(EXP04_TEST_FAIL="supervisor_exception")).returncode == 0
    rid = f"{BASE}_a1"
    tr = colab3.started(rid)["torchrun_pid"]
    rec = colab3.closed(rid)
    assert rec["status"] == "tool_error" and "supervisor exception" in rec["status_note"]
    assert not K.pid_alive(tr) and colab3.on_drive(rid)["status"] == "tool_error"


def put_running(colab3, beat_age, runtime="rt-old"):
    rec = put_trial(colab3.drive, 1, "running", runtime_id=runtime,
                    heartbeats=[dict(at=K.iso(), epoch=time.time() - beat_age, runtime_id=runtime)])
    folder = colab3.drive / rec["run_id"]
    (folder / "logs" / "a.txt").write_bytes(synthetic_log(stop_at=125))
    (folder / "torchrun.out").write_text("step:130/763 train_time:13.000s step_avg:100.00ms\n")
    write_cbs(folder, [cbs_row(95)], finished=None)
    return rec


def test_classify_from_another_runtime_and_in_the_same_one(colab3):
    K.ensure_runtime_id()
    rec = put_running(colab3, beat_age=601)
    assert R3.classify(rec["run_id"], colab3.drive) == "interrupted"
    got = colab3.on_drive(rec["run_id"])
    ev = got["classify_evidence"]
    assert ev["last_eval_step"] == 125 and ev["last_train_step"] == 130 and [p[0] for p in got["val_points"]] == [0, 125]
    assert ev["drive_files"]["cbs_train.jsonl"]["rows"] == 1 and ev["drive_files"]["cbs_events.jsonl"]["rows"] == 3
    assert "last_lines" not in ev["drive_files"]["cbs_train.jsonl"]
    assert all(got[k] == rec[k] for k in LED.REQUIRED_AT_START)
    shutil.rmtree(colab3.drive / rec["run_id"])
    rec = put_running(colab3, beat_age=100)
    with pytest.raises(K.ToolError, match="at most 600 s"):
        R3.classify(rec["run_id"], colab3.drive)
    own, _ = K.ensure_runtime_id()
    shutil.rmtree(colab3.drive / rec["run_id"])
    rec = put_running(colab3, beat_age=5, runtime=own)
    assert R3.classify(rec["run_id"], colab3.drive) == "tool_error"


def test_the_commands_refuse_other_run_ids(colab3):
    res = colab3.cli("todo3_run.py", "watch", "--run-id", "exp04-todo2-b524k_a1")
    assert res.returncode == 1 and "not a TODO3 run id" in res.stderr
    assert T.parse_run_id("exp04-todo3-b131k_a1") is None and T.parse_run_id(f"{BASE}_a12") == ("base", 12)
    assert T2.parse_run_id(f"{BASE}_a1") is None  # and TODO2's tools do not take TODO3's ids


def test_the_estimate_records_go_to_drive_with_the_trial(colab3, monkeypatch):
    """The periodic copy and the copy of a closed record left pending both take the three files (todo1_ledger's own
    list of a trial's files is not changed)."""
    work, drive_dir = colab3.work(f"{BASE}_a1"), colab3.drive / f"{BASE}_a1"
    work.mkdir(parents=True)
    write_cbs(work, [cbs_row(s) for s in POINTS])
    rec = put_trial(colab3.drive, 1, "running", drive_dir=str(drive_dir), work_dir=str(work))
    K.write_local(work / "ledger.json", K.json_text(rec))
    sync = R3.DriveSync(work, drive_dir, 1)
    sync.once()
    for n in T.CBS_FILES:
        assert (drive_dir / n).read_bytes() == (work / n).read_bytes()
        (drive_dir / n).unlink()
    assert "cbs_train.jsonl" not in LED.RUN_FILES
    K.write_local(work / "ledger.json", K.json_text(dict(rec, status="complete", drive_pending=True)))
    calls = []
    monkeypatch.setattr(LED, "repush_pending", lambda: calls.append(1) or [])
    R3.repush_pending()
    assert calls == [1] and all((drive_dir / n).exists() for n in T.CBS_FILES)


# ----------------------------------------------------------------------------- 5. the check

P0 = 1000.0  # the process start of a synthetic trial


def synthetic_log(stop_at=763, step_s=0.5, val_s=(8.0, 3.0, 3.2), compile_s=60.0, values=None):
    """A log in train_small37_cbs.py's form with known times (as test_exp04_todo2.synthetic_log): process start P0,
    step 1 ends at P0 + compile_s, step 50 at P0 + 100 with train_time 70, then step_s per step (the record's seconds
    inside) and each val after the first lasting val_s[1], val_s[2], val_s[1], ...; vals every 125 steps and at 763."""
    run = T.BY_NAME["base"]
    code = (REPO / T.CODE_REL).read_bytes()
    out = [code + b"\n", b"=" * 100 + b"\n", T1.RUNNING.encode() + b"\n", b"=" * 100 + b"\n"]
    line = lambda s: out.append(s.encode() + b"\n")  # noqa: E731
    line(f"exp04_args: num_layers:8 model_dim:384 batch_size:524288 schedule_tokens:400031744 train_steps:763 "
         f"stop_step:None")
    line(f"exp04_timing: process_start at:{P0:.3f}")
    line("muonh_cbs: config " + json.dumps(dict(steps=list(POINTS), n_matrices=48), sort_keys=True))
    line("step:0/763 val_loss:10.82584 train_time:0.000s step_avg:nanms")
    line(f"exp04_timing: val step:0 clock_stop:{P0 + 40:.3f} start:{P0 + 40:.3f} end:{P0 + 40 + val_s[0]:.3f} "
         f"max_memory_allocated:1000000000")
    line(f"exp04_timing: step_end step:1 at:{P0 + compile_s:.3f} train_time:20.000")
    line(f"exp04_timing: step_end step:50 at:{P0 + 100:.3f} train_time:70.000")
    wall, tt, k, prev = P0 + 100, 70.0, 0, 50
    for s in [x for x in run.val_steps() if 0 < x <= stop_at]:
        for m, p in enumerate(POINTS, 1):
            if prev <= p < s:
                line(f"muonh_cbs: cbs_train step {p} m {m} ok 0.300s")
        wall += (s - prev) * step_s
        tt += (s - prev) * step_s
        prev = s
        d = val_s[1 + k % 2]
        k += 1
        v = float((values or {}).get(s, 4.0 - s * 0.0002))
        line(f"step:{s}/763 val_loss:{v:.5f} train_time:{tt:.3f}s step_avg:500.00ms")
        line(f"exp04_timing: val step:{s} clock_stop:{wall - 0.0005:.4f} start:{wall:.4f} end:{wall + d:.4f} "
             f"max_memory_allocated:{1000000000 * (1 + k)}")
        wall += d
    return b"".join(out)


def write_cbs(folder, rows, B=524288, finished=True):
    """cbs_train.jsonl, cbs_events.jsonl and cbs_summary.json as exp04_cbs.py writes them: per point a train_batch row
    of 0.01 s and a train_step row of 0.2 s with 0.05 s of synchronization (the rows' collect is 0.1 s)."""
    folder = Path(folder)
    events = [dict(kind="radius", step=0, when="before step 0", names=["m0"], shapes=[[1, 1]], w_frob=[1.0])]
    for m, r in enumerate(rows, 1):
        events += [dict(kind="train_batch", step=r["step"], m=m, sha256="0" * 64, tokens=B + 1,
                        tokens_before=r["step"] * B, seconds=0.01),
                   dict(kind="train_step", step=r["step"], m=m, record="cbs_train", status=r["status"],
                        sync_seconds=0.05, w_frob=[1.0], seconds=0.2)]
    (folder / T.CBS_TRAIN).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / T.CBS_EVENTS).write_text("".join(json.dumps(e) + "\n" for e in events))
    if finished is not None:
        (folder / T.CBS_SUMMARY).write_text(json.dumps(dict(finished=finished, n_matrices=48, errors=[]), indent=1))


def put_measured(drive, attempt, status, stop_at=763, rows=None, values=None, smi=(1000, 5000, 4000), **kw):
    rec = put_trial(drive, attempt, status, torchrun_start_epoch=P0 - 3, **kw)
    folder = Path(drive) / rec["run_id"]
    (folder / "logs" / "a.txt").write_bytes(synthetic_log(stop_at=stop_at, values=values))
    tt, lines = [0.0], []
    for s in range(1, stop_at + 1):
        tt.append(20.0 if s == 1 else tt[-1] + (50.0 / 49 if s <= 50 else 0.5))
        lines.append(f"step:{s}/763 train_time:{tt[-1]:.3f}s step_avg:1.00ms")
    (folder / "torchrun.out").write_text("\n".join(lines) + "\n")
    (folder / "gpu_memory.csv").write_text("\n".join(
        T1.smi_line(datetime.datetime(2026, 12, 12, 12, 0, i), u) for i, u in enumerate(smi)) + "\n")
    write_cbs(folder, [cbs_row(s) for s in POINTS if s < stop_at] if rows is None else rows)
    return rec


def put_todo2_check(content, step_s=0.4, alloc=900.0, smi=4500, run_s=400.0, gpu=None):
    """A TODO2 check output with b524k's values (its form: exp04_todo2_check.check); with gpu (name, MiB), also the
    record of its b524k trial in the TODO2 folder, as TODO2's tools leave it beside the check folder."""
    folder = Path(content) / "drive" / "MyDrive" / "optim-cbs" / "exp04" / "todo2" / "check"
    folder.mkdir(parents=True, exist_ok=True)
    if gpu is not None:
        trial = folder.parent / "exp04-todo2-b524k_a1"
        trial.mkdir(parents=True, exist_ok=True)
        (trial / "ledger.json").write_text(json.dumps(dict(run_id=trial.name, gpu_name=gpu[0],
                                                           gpu_memory_total_mib=gpu[1])))
    res = dict(trials=[dict(run_id="exp04-todo2-b524k_a1", name="b524k", status="complete", window=dict(step_s=step_s),
                            torch_max_memory_allocated_mib=alloc, nvidia_smi_memory_used_max_mib=smi),
                       dict(run_id="exp04-todo2-b65k_a1", name="b65k", status="complete", window=dict(step_s=0.1))],
               estimates=dict(b524k=dict(runs=[dict(tokens=300_000_000, steps=573, a=dict(vals=6, seconds=1.0)),
                                               dict(tokens=400_000_000, steps=763, a=dict(vals=8, seconds=run_s))])))
    path = folder / "todo2_timing_20261213T020157Z.json"
    path.write_text(json.dumps(res))
    return path


def test_the_measured_values_of_a_complete_base(colab3):
    rec = put_measured(colab3.drive, 1, "complete")
    m = CHK.measure3(colab3.drive / rec["run_id"], rec)
    w, wo = m["window"], m["without_estimates"]
    assert (w["first_step"], w["last_step"], w["steps"]) == (51, 763, 713) and w["step_s"] == pytest.approx(0.5)
    assert wo["points"] == 8 and wo["overhead_s"] == pytest.approx(8 * 0.31) and wo["sync_s"] == pytest.approx(0.4)
    assert wo["step_s"] == pytest.approx((713 * 0.5 - 8 * 0.31) / 713)
    assert wo["tokens_per_s"] == pytest.approx(713 * 524288 / (713 * 0.5 - 8 * 0.31))
    assert m["run_elapsed_s"] == pytest.approx(100 + 713 * 0.5 + 4 * 3.0 + 3 * 3.2)
    assert m["final_val"] == dict(step=763, val_loss="3.84740") and m["compile_s"] == pytest.approx(60.0)
    assert [s for s, _ in m["val_loss_texts"]] == [0, 125, 250, 375, 500, 625, 750, 763]
    assert m["torch_max_memory_allocated_mib"] == pytest.approx(8e9 / 2**20)
    assert m["timing_malformed"] == [] and m["cbs_config"]["steps"] == list(POINTS)
    pts = m["estimates"]["points"]
    assert [p["step"] for p in pts] == list(POINTS) and all(p["valid"] for p in pts) and m["points_valid"] == 8
    p = pts[0]
    assert p["forms"]["up"] == dict(D=2.0, b_core_tokens=195 * 1024.0, b_muonh_tokens=195 * 512.0, note=None)
    assert p["forms"]["dit0"]["b_muonh_tokens"] == 495 * 512.0 and p["kappa_w"] == 0.5 and p["n_matrices"] == 48
    assert p["s1"]["di"]["b_s1_tokens"] == 51 * 1024.0 and p["simple"]["b_simple_tokens"] == 10240.0
    assert p["overhead_s"] == pytest.approx(0.31) and p["seconds"]["total"] == 0.3 and p["lr_mult"] == 1 - 95 / 763
    assert pts[-1]["status"] == "no_estimate" and pts[-1]["no_estimate_reasons"][0].startswith("lr below floor")
    assert set(m["inputs_sha256"]) >= {"ledger.json", "logs/a.txt", *T.CBS_FILES}


def test_the_check_passes_a_complete_base_and_compares_with_todo2(colab3, capsys):
    put_trial(colab3.drive, 1, "interrupted")  # nothing on Drive but its record
    put_measured(colab3.drive, 2, "complete", retry_of=f"{BASE}_a1")
    put_todo2_check(colab3.content)
    out = colab3.tmp / "check"
    assert CHK.main(["--drive", str(colab3.drive), "--out", str(out)]) == 0
    res = json.loads(sorted(out.glob("todo3_base_*.json"))[-1].read_text())
    md = sorted(out.glob("todo3_base_*.md"))[-1].read_text()
    p = res["pass_criterion"]["per_run"]["base"]
    assert res["pass_criterion"]["all"] is True and p["ok"] is True and p["trial"] == f"{BASE}_a2"
    assert (p["target_val_loss"], p["target_val_loss_float"]) == ("3.85740", 3.8574)
    assert p["points_valid"] == 8 and p["invalid_points"] == [] and p["consult"] is False
    assert p["no_estimate"] == [dict(step=762, reasons=[f"lr below floor: {1 - 762 / 763} < 0.1"])]
    c = p["comparison"]
    assert c["step_s_minus_todo2"] == pytest.approx(0.1) and c["run_elapsed_minus_todo2_s"] == pytest.approx(78.1)
    assert c["smi_minus_todo2_mib"] == 500 and c["torch_minus_todo2_mib"] == pytest.approx(8e9 / 2**20 - 900)
    assert res["todo2"]["trial"] == "exp04-todo2-b524k_a1" and res["commit"] == colab3.head
    assert "target val loss (+ 0.01, 5 decimals): 3.85740" in md and "val loss at step 763: 3.84740" in md
    assert "- passed: yes" in md and "no_estimate at step 762 (valid)" in md and "INVALID" not in md
    assert f"| 95 | ok | yes | {1 - 95 / 763:,.4f} | 0.50000 | {195 * 1024:,} | {195 * 512:,} |" in md
    assert md in capsys.readouterr().out


@pytest.mark.parametrize("change, ok, words", [
    (dict(rows=[cbs_row(s, null=("lo", "dit0") if s == 95 else ()) for s in POINTS]), True,
     "null at step 95 (valid): forms ['lo', 'dit0']"),
    (dict(rows=[cbs_row(s, status="invalid" if s == 381 else None) for s in POINTS]), False,
     "INVALID at steps [381]: not passed, consult"),
    (dict(rows=[cbs_row(s) for s in POINTS if s != 476]), False, "INVALID at steps [476]"),
    (dict(rows=[cbs_row(s) for s in POINTS] + [cbs_row(500)]), True, "points valid 8/8"),
])
def test_the_pass_criterion_of_the_points(colab3, change, ok, words):
    put_measured(colab3.drive, 1, "complete", **change)
    res = CHK.check(colab3.drive)
    p = res["pass_criterion"]["per_run"]["base"]
    assert p["ok"] is ok and res["pass_criterion"]["all"] is ok and p["consult"] is (not ok)
    assert words in CHK.markdown(res)


def test_a_trial_that_did_not_complete_gives_no_target(colab3):
    put_measured(colab3.drive, 1, "stopped_cap", stop_at=500)
    res = CHK.check(colab3.drive)
    p = res["pass_criterion"]["per_run"]["base"]
    assert p["ok"] is False and p["trial"] is None and p["target_val_loss"] is None
    assert res["trials"][0]["final_val"] == dict(step=500, val_loss="3.90000") and res["trials"][0]["partial"] is True
    assert res["todo2"]["note"] == "TODO2's check output was not found"
    # a complete record whose log does not reach step 763 gives no target either
    shutil.rmtree(colab3.drive / f"{BASE}_a1")
    put_measured(colab3.drive, 1, "complete", stop_at=750)
    p = CHK.check(colab3.drive)["pass_criterion"]["per_run"]["base"]
    assert p["reached_end_step"] is False and p["target_val_loss"] is None and p["ok"] is False


def test_the_check_never_replaces_an_earlier_output(colab3, monkeypatch, capsys):
    put_measured(colab3.drive, 1, "complete")
    out = colab3.tmp / "check"
    monkeypatch.setattr(CHK2, "stamp", lambda: "20261212T180000Z")
    assert CHK.main(["--drive", str(colab3.drive), "--out", str(out)]) == 0
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(first) == ["todo3_base_20261212T180000Z.json", "todo3_base_20261212T180000Z.md"]
    assert CHK.main(["--drive", str(colab3.drive), "--out", str(out)]) == 1
    assert "not replaced" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    monkeypatch.setattr(CHK2, "stamp", lambda: "20261212T180001Z")
    assert CHK.main(["--drive", str(colab3.drive), "--out", str(out),
                     "--todo2-check", str(put_todo2_check(colab3.tmp, step_s=0.45))]) == 0
    assert UP3.latest_check(out).name == "todo3_base_20261212T180001Z.json" and len(list(out.iterdir())) == 4
    res = json.loads(UP3.latest_check(out).read_text())
    assert res["todo2"]["step_s"] == 0.45


# ----------------------------------------------------------------------------- 6. W&B

def test_upload_one_trial(colab3, monkeypatch):
    monkeypatch.delenv("WANDB_DIR", raising=False)
    fake = T1.FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    put_measured(colab3.drive, 1, "complete", final_val_loss_text="3.84740", target_val_loss="3.85740",
                 cbs_points_valid=8, env=dict(values=dict(PATH="/bin"), other_names=["WANDB_API_KEY", "GITHUB_PAT"]),
                 env_probe=dict(gpu_name="NVIDIA A100-SXM4-40GB", env=dict(values=dict(PATH="/bin"),
                                                                          other_names=["MY_TOKEN"])))
    rid = f"{BASE}_a1"
    put_todo2_check(colab3.content)
    assert CHK.main(["--drive", str(colab3.drive)]) == 0
    path = colab3.drive / rid / "ledger.json"
    assert UP3.upload(path, UP3.latest_check(colab3.drive / "check")) == 0
    kw = fake.inits[0]
    assert (kw["entity"], kw["project"], kw["group"], kw["id"], kw["name"], kw["job_type"], kw["resume"]) == \
        ("hasegawa01-allegheny-college", "soap-cbs", "exp04-todo3", rid, rid, "base", "allow")
    cfg = json.dumps(kw["config"])
    assert kw["config"]["env"] == dict(PATH="/bin") and not any(n in cfg for n in SECRET_NAMES)
    steps = [s for s, _ in fake.logged]
    assert steps == sorted(steps) == list(range(764))
    rows = dict(fake.logged)
    assert rows[125]["val_loss"] == pytest.approx(3.975) and rows[763]["val_loss"] == pytest.approx(3.8474)
    assert rows[95]["cbs/b_muonh_up_tokens"] == 195 * 512.0 and rows[95]["cbs/b_core_dit0_tokens"] == 495 * 1024.0
    assert rows[95]["cbs/valid"] == 1 and rows[95]["cbs/kappa_w"] == 0.5 and rows[95]["cbs/b_s1_di_tokens"] == 51 * 1024
    assert rows[95]["cbs/b_simple_tokens"] == 10240.0 and rows[95]["cbs/D_up"] == 2.0
    assert rows[95]["cbs/overhead_seconds"] == pytest.approx(0.31) and "train_time_console" in rows[95]
    assert sum(any(k.startswith("cbs/") for k in r) for _, r in fake.logged) == 8
    s = fake.summary
    assert (s["status"], s["final_val_loss"], s["target_val_loss"], s["target_val_loss_float"]) == \
        ("complete", "3.84740", "3.85740", 3.8574)
    assert s["check_target_val_loss"] == "3.85740" and s["check_passed"] is True and s["points_valid"] == 8
    assert s["step_s"] == pytest.approx(0.5) and s["step_s_without_estimates"] == pytest.approx((356.5 - 2.48) / 713)
    assert s["comparison_todo2"]["step_s_minus_todo2"] == pytest.approx(0.1)
    names = sorted(Path(f).name for f in fake.artifacts[0].files)
    assert names == sorted(["a.txt", "torchrun.out", "gpu_memory.csv", *T.CBS_FILES])
    assert os.environ["WANDB_DIR"] == str(K.wandb_dir()) and K.read_json(path)["wandb_status"] == "ok"
    assert UP3.upload(path) == 2 and len(fake.inits) == 1


def test_a_null_estimate_is_left_out_of_the_history(colab3):
    put_measured(colab3.drive, 1, "complete", rows=[cbs_row(s, null=("up",)) for s in POINTS])
    rows = UP3.estimate_rows(colab3.drive / f"{BASE}_a1", T.BY_NAME["base"])
    assert sorted(rows) == list(POINTS) and "cbs/b_muonh_up_tokens" not in rows[95]
    assert rows[95]["cbs/b_muonh_lo_tokens"] == 295 * 512.0


def test_upload_refuses_other_ids_a_running_trial_and_test_records_in_real_mode(colab3, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", T1.FakeWandb())
    rec = put_measured(colab3.drive, 1, "complete", test_mode=True)
    put_trial(colab3.drive, 2, "running")
    assert UP3.upload(colab3.drive / rec["run_id"] / "ledger.json") == 2
    shutil.rmtree(colab3.drive / f"{BASE}_a2")
    monkeypatch.delenv("EXP04_TEST")
    assert UP3.upload(colab3.drive / rec["run_id"] / "ledger.json") == 2
    other = colab3.drive / "exp04-todo2-b524k_a1"
    other.mkdir()
    (other / "ledger.json").write_text(json.dumps(dict(run_id="exp04-todo2-b524k_a1")))
    assert UP3.upload(other / "ledger.json") == 2


# ----------------------------------------------------------------------------- 7. notebook, secrets

def test_the_notebook():
    path = EXP / "notebooks" / "todo3_colab.ipynb"
    nb = json.loads(path.read_text())
    text = path.read_text()
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c.get("outputs") == [] and c.get("execution_count") is None for c in nb["cells"]
               if c["cell_type"] == "code")
    assert "%env" not in text and not re.search(r"import\s+torch|from\s+torch", "\n".join(code))
    for cell in code:
        for line in cell.splitlines():
            if line.startswith("!"):
                assert not re.search(r"&&|;|\||(^|\s)cd\s", line), line
                assert line.startswith("!python -u /content/optim-cbs/") or line.startswith("!python -m pip install")
    assert not re.search(r"ghp_|github_pat_|hf_[A-Za-z0-9]{20}|[0-9a-f]{40}", text)
    assert "GITHUB_TOKEN_OPTIMCBS" in text and "WANDB_API_KEY" in text and "del token" in text and "del env" in text
    joined = "\n".join(code)
    assert 'replace(env["WANDB_API_KEY"], "<key>")' in joined and 'replace(token, "<token>")' in joined
    starts = [c for c in code if "todo3_run.py start" in c]
    assert [re.search(r"--run (\S+)", c)[1] for c in starts] == ["base"]
    order = ["drive.mount", "GITHUB_TOKEN_OPTIMCBS", "pip install torch==2.14.0",
             "todo3_run.py probe --out /content/exp04_tmp/env_probe_todo3.json", "fetch_data.py", "start --run base",
             "exp04_todo3_check.py", "todo3_upload_wandb.py", "flush_and_unmount"]
    pos = [text.index(x) for x in order]
    assert pos == sorted(pos)
    assert "exp04/todo3/exp04-todo3-*/ledger.json" in joined and "todo2" not in joined.replace("todo2_", "")
    assert "diverged" in "".join(nb["cells"][0]["source"])
    # todo3.md revision 2: either A100, said where the runtime is chosen and where the environment is checked
    assert "env_probe.py" not in joined
    probe_at = next(i for i, c in enumerate(nb["cells"]) if "todo3_run.py probe" in "".join(c["source"]))
    probe_note = "".join(nb["cells"][probe_at - 1]["source"])
    for note in ("".join(nb["cells"][0]["source"]), probe_note):
        assert all(n in note for n in ("A100-SXM4-40GB", "A100-SXM4-80GB", "A100-PCIE-40GB", "A100 80GB PCIe", "改定2"))
    assert nb["metadata"] == json.loads((EXP / "notebooks" / "todo2_colab.ipynb").read_text())["metadata"]
    # the note before a group of code cells says what they do and what normal output looks like
    assert nb["cells"][0]["cell_type"] == "markdown"
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and nb["cells"][i - 1]["cell_type"] == "markdown":
            assert "正常なら" in "".join(nb["cells"][i - 1]["source"]) or "STOP_RUN_ID" in "".join(c["source"]) \
                or "CLASSIFY_RUN_ID" in "".join(c["source"])


def test_no_new_text_holds_an_em_dash_or_a_secret():
    """The new files, and of train_small37_cbs.py the lines it adds (#37's own docstrings are kept as they are)."""
    added = [line for _, _, new in hunks(SMALL.read_text().splitlines(), COPY.read_text().splitlines()) for line in new]
    texts = ["\n".join(added), Path(__file__).read_text()] + [
        (EXP / n).read_text() for n in ("exp04_cbs.py", "todo3_common.py", "todo3_run.py", "exp04_todo3_check.py",
                                        "todo3_upload_wandb.py", "notebooks/todo3_colab.ipynb")]
    for text in texts:
        assert "\u2014" not in text and no_secret_values(text)


# ----------------------------------------------------------------------------- 8. the GPU (todo3.md revision 2)

# GPUs TODO3 refuses: the other GPUs Colab offers and others; an A100 name with the other size's memory.total or with
# another one (40,536 MiB: what older drivers report for a PCIe 40GB); names that are not exactly nvidia-smi's (older
# drivers' without "NVIDIA ", another case, another spelling); and a memory.total that is not an int (env_probe reads
# it with int())
OTHER_GPUS = [("NVIDIA L4", 23034), ("Tesla T4", 15360), ("NVIDIA H100 80GB HBM3", 81559),
              ("NVIDIA H100 80GB HBM3", 81920), ("NVIDIA L4", 40960), ("NVIDIA A10", 23028),
              ("NVIDIA A800-SXM4-80GB", 81920),
              ("NVIDIA A100-SXM4-40GB", 81920), ("NVIDIA A100-SXM4-80GB", 40960), ("NVIDIA A100-SXM4-80GB", 81559),
              ("NVIDIA A100-PCIE-40GB", 81920), ("NVIDIA A100 80GB PCIe", 40960), ("NVIDIA A100-PCIE-40GB", 40536),
              ("A100-PCIE-40GB", 40960), ("A100-SXM4-40GB", 40960), ("NVIDIA A100 80GB PCIE", 81920),
              ("NVIDIA A100-PCIE-80GB", 81920), ("NVIDIA A100-SXM4-80GB", 81920.0), ("NVIDIA A100-SXM4-80GB", "81920"),
              (None, None)]


def probe_of(name, mib, **change):
    """An env_probe record on a free GPU with the expected software, its findings by env_probe's own rule."""
    info = dict(gpu_name=name, gpu_memory_total_mib=mib, gpu_driver="580.82.07", gpu_memory_used_mib=0,
                gpu_processes=0, python="3.12.14", torch="2.14.0+cu130", cuda="13.0", cuda_available=True,
                torchrun="/usr/local/bin/torchrun", torchrun_shebang_python=sys.executable)
    if name is None:
        info["gpu_error"] = "exit 9: "
    info.update(change)
    info["failures"] = [dict(kind=k, reason=r) for k, r in EP.failures(info)]
    return info


@pytest.fixture
def no_alloc_conf(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)


def env_probe_gpu_findings(gpu):
    """How many findings of kind gpu env_probe's own rule (the A100-SXM4-40GB, 40,960 MiB) gives: name, memory."""
    return (gpu[0] != A100_40[0]) + (gpu[1] != A100_40[1])


@pytest.mark.parametrize("gpu", A100S)
def test_todo3_accepts_the_four_a100s_and_env_probe_s_rule_stays_40gb_sxm4_only(no_alloc_conf, gpu):
    probe = probe_of(*gpu)
    problems, aside = T.probe_problems(probe, 1 if probe["failures"] else 0)
    assert problems == [] and T.gpu_accepted(*gpu)
    # env_probe (TODO1's and TODO2's check, not changed) still finds the other three wrong; TODO3 sets that aside
    assert [f["kind"] for f in probe["failures"]] == ["gpu"] * env_probe_gpu_findings(gpu)
    assert aside == [f["reason"] for f in probe["failures"]]
    assert T.GPUS == A100S


@pytest.mark.parametrize("gpu", OTHER_GPUS)
def test_todo3_refuses_any_other_gpu(no_alloc_conf, gpu):
    problems, aside = T.probe_problems(probe_of(*gpu), 1)
    assert not T.gpu_accepted(*gpu) and len(problems) == 1
    assert problems[0].startswith(f"gpu: GPU {gpu[0]!r}, memory.total {gpu[1]} MiB; {EXPECTED}")
    assert aside  # env_probe's own findings, never the reason given
    if gpu[0] is None:
        assert problems[0].endswith("(exit 9: )")


@pytest.mark.parametrize("change, kind", [
    (dict(torch="2.9.0+cu126"), "torch"), (dict(torch=None, torch_error="exit 1: no torch"), "torch"),
    (dict(cuda="12.6"), "cuda"), (dict(cuda_available=False), "cuda"), (dict(gpu_processes=1), "busy"),
    (dict(gpu_processes=None), "busy"), (dict(gpu_memory_used_mib=101), "busy"),
    (dict(torchrun_shebang_python="/no/such/python3"), "shebang"), (dict(torchrun=None), "shebang"),
])
def test_on_an_80gb_a100_every_other_condition_still_refuses(no_alloc_conf, change, kind):
    problems, aside = T.probe_problems(probe_of(*A100_80, **change), 1)
    assert [p.split(":")[0] for p in problems] == [kind] and len(aside) == 2


def test_on_an_80gb_a100_pytorch_cuda_alloc_conf_still_refuses(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    problems, _ = T.probe_problems(probe_of(*A100_80), 1)
    assert problems == ["alloc_conf: PYTORCH_CUDA_ALLOC_CONF is set"]


def test_env_probe_s_exit_code_must_match_its_findings(no_alloc_conf):
    p40, p80 = probe_of(*A100_40), probe_of(*A100_80)
    assert T.probe_problems(p40, 0)[0] == [] and T.probe_problems(p80, 1)[0] == []
    assert T.probe_problems(p40, 1)[0] == ["env_probe exit 1"]
    assert T.probe_problems(p80, 0)[0] == ["env_probe exit 0"]
    assert T.probe_problems(p80, -9)[0] == ["env_probe exit -9"]
    # TODO1's run_probe when env_probe wrote no record
    problems, _ = T.probe_problems(dict(failures=[dict(kind="probe", reason="Traceback ...")]), 1)
    assert problems[0].startswith("gpu: GPU None") and problems[1:] == ["probe: Traceback ..."]


@pytest.mark.parametrize("gpu", A100S)
def test_base_runs_on_any_of_the_four_a100s_and_the_record_names_it(colab3, gpu):
    colab3.conf("smi", name=gpu[0], total=gpu[1])
    res = colab3.start()
    assert res.returncode == 0, res.stderr
    rid = f"{BASE}_a1"
    rec = colab3.closed(rid)
    assert rec["status"] == "complete", rec["status_note"]
    assert (rec["gpu_name"], rec["gpu_memory_total_mib"], rec["gpu_model"]) == (*gpu, gpu[0])
    assert colab3.on_drive(rid)["gpu_name"] == gpu[0] and colab3.on_drive(rid)["gpu_memory_total_mib"] == gpu[1]
    line = [x for x in rec["checks"] if R3.PROBE_CHECK in x]
    assert len(line) == 1 and line[0].startswith(f"ok      {R3.PROBE_CHECK}: {T.gpu_text(*gpu)}, torch 2.14.0+cu130")
    # env_probe's record keeps its own findings (its 40GB-only rule); the start's line says they were set aside
    assert [f["kind"] for f in rec["env_probe"]["failures"]] == ["gpu"] * env_probe_gpu_findings(gpu)
    assert ("set aside" in line[0]) is (gpu != A100_40)
    if gpu == A100_80:
        assert line[0].endswith("A100-SXM4-40GB-only GPU findings set aside (todo3.md revision 2): GPU "
                                "'NVIDIA A100-SXM4-80GB', NVIDIA A100-SXM4-40GB expected; memory.total 81920 MiB, "
                                "40960 expected")
    if gpu == PCIE_40:
        assert line[0].endswith("set aside (todo3.md revision 2): GPU 'NVIDIA A100-PCIE-40GB', NVIDIA A100-SXM4-40GB "
                                "expected")


@pytest.mark.parametrize("gpu", [("NVIDIA L4", 23034), ("Tesla T4", 15360), ("NVIDIA H100 80GB HBM3", 81559),
                                 ("NVIDIA A100-SXM4-40GB", 81920), ("NVIDIA A100-SXM4-80GB", 40960),
                                 ("NVIDIA A100-PCIE-40GB", 81920), ("NVIDIA A100 80GB PCIe", 40960),
                                 ("A100-PCIE-40GB", 40960)])
def test_start_refuses_any_other_gpu(colab3, gpu):
    colab3.conf("smi", name=gpu[0], total=gpu[1])
    refused(re.escape(f"gpu: GPU {gpu[0]!r}, memory.total {gpu[1]} MiB; {EXPECTED}"))
    assert not any(colab3.drive.iterdir()) and not (colab3.content / "exp04_runs").exists()


def test_start_on_an_80gb_a100_still_refuses_another_torch(colab3):
    colab3.conf("smi", name=A100_80[0], total=A100_80[1])
    colab3.conf("probe", versions=dict(torch="2.9.0+cu126"))
    refused(re.escape("torch: torch '2.9.0+cu126', 2.14.0+cu130 expected"))
    assert not any(colab3.drive.iterdir()) and not (colab3.content / "exp04_runs").exists()


def test_dry_run_on_an_80gb_a100_lists_the_check(colab3, capsys):
    colab3.conf("smi", name=A100_80[0], total=A100_80[1])
    assert R3.start(ns3(dry=True), _test_overrides={}) == 0
    out = capsys.readouterr().out
    assert f"ok      {R3.PROBE_CHECK}: NVIDIA A100-SXM4-80GB (81,920 MiB)" in out
    assert "every check that ran holds" in out and not (colab3.content / "exp04_runs").exists()


@pytest.mark.parametrize("gpu, code, words", [
    (A100_40, 0, "all TODO3 conditions hold (todo3.md revision 2): NVIDIA A100-SXM4-40GB (40,960 MiB)"),
    (A100_80, 0, "all TODO3 conditions hold (todo3.md revision 2): NVIDIA A100-SXM4-80GB (81,920 MiB)"),
    (PCIE_40, 0, "all TODO3 conditions hold (todo3.md revision 2): NVIDIA A100-PCIE-40GB (40,960 MiB)"),
    (PCIE_80, 0, "all TODO3 conditions hold (todo3.md revision 2): NVIDIA A100 80GB PCIe (81,920 MiB)"),
    (("Tesla T4", 15360), 1, f"NOT MET gpu: GPU 'Tesla T4', memory.total 15360 MiB; {EXPECTED}"),
    (("NVIDIA L4", 23034), 1, "NOT MET gpu: GPU 'NVIDIA L4', memory.total 23034 MiB"),
    (("NVIDIA H100 80GB HBM3", 81559), 1, "NOT MET gpu: GPU 'NVIDIA H100 80GB HBM3', memory.total 81559 MiB"),
    (("NVIDIA A100-SXM4-80GB", 40960), 1, "NOT MET gpu: GPU 'NVIDIA A100-SXM4-80GB', memory.total 40960 MiB"),
])
def test_the_notebook_s_probe(colab3, gpu, code, words):
    colab3.conf("smi", name=gpu[0], total=gpu[1])
    out = colab3.content / "exp04_tmp" / "env_probe_todo3.json"
    res = colab3.cli("todo3_run.py", "probe", "--out", str(out))
    assert res.returncode == code, res.stdout + res.stderr
    assert words in (res.stdout if code == 0 else res.stderr)
    assert f"gpu_name: {gpu[0]}\ngpu_memory_total_mib: {gpu[1]}\n" in res.stdout and f"written: {out}" in res.stdout
    # one line per finding of env_probe's own rule: the name, the memory.total
    assert res.stdout.count("set aside (env_probe's GPU rule is TODO1's and TODO2's: the A100-SXM4-40GB only)") == \
        env_probe_gpu_findings(gpu)
    assert ("all TODO3 conditions hold" in res.stdout) is (code == 0) and ("NOT MET" in res.stderr) is (code == 1)
    assert (K.read_json(out)["gpu_name"], K.read_json(out)["gpu_memory_total_mib"]) == gpu


def test_the_notebook_s_probe_on_an_80gb_a100_still_refuses_a_busy_gpu(colab3):
    colab3.conf("smi", name=A100_80[0], total=A100_80[1], apps=[123])
    res = colab3.cli("todo3_run.py", "probe", "--out", str(colab3.content / "exp04_tmp" / "p.json"))
    assert res.returncode == 1 and "NOT MET busy: 1 processes on the GPU, 0 expected" in res.stderr
    assert "NOT MET gpu" not in res.stderr


def test_the_probe_never_reads_an_earlier_output(colab3, monkeypatch, no_alloc_conf):
    out = K.tmp_dir() / "env_probe_todo3.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(probe_of(*A100_80)))  # an earlier output that would pass
    seen = []
    monkeypatch.setattr(R3.R1, "run_probe", lambda o, t: (seen.append(Path(o).exists()), (1, {}))[1])
    assert R3.probe_command(out, None) == 1 and seen == [False]
    with pytest.raises(K.ToolError, match="must be in"):
        R3.probe_command(colab3.tmp / "elsewhere.json", None)
    assert seen == [False]


@pytest.mark.parametrize("gpu, code", [(A100_40, 0), (A100_80, 1), (PCIE_40, 1), (PCIE_80, 1),
                                       (("Tesla T4", 15360), 1)])
def test_env_probe_itself_still_accepts_the_40gb_sxm4_a100_only(colab3, gpu, code):
    """TODO1's and TODO2's check, env_probe --expect-a100, is not changed: it refuses the other three A100s."""
    colab3.conf("smi", name=gpu[0], total=gpu[1])
    res = colab3.cli("env_probe.py", "--expect-a100", "--out", str(colab3.content / "exp04_tmp" / "p.json"))
    assert res.returncode == code, res.stderr
    if gpu == A100_80:
        assert "NOT MET (gpu): GPU 'NVIDIA A100-SXM4-80GB', NVIDIA A100-SXM4-40GB expected" in res.stderr
        assert "NOT MET (gpu): memory.total 81920 MiB, 40960 expected" in res.stderr
    assert (K.EXPECT_GPU, K.EXPECT_GPU_MIB) == A100_40


@pytest.mark.parametrize("mine, todo2_record, same", [
    (A100_80, A100_40, False), (A100_40, A100_40, True), (A100_80, None, False), (A100_40, None, True),
    (A100_80, A100_80, True), ((None, None), A100_40, None),
    (PCIE_40, A100_40, False), (PCIE_80, A100_40, False), (PCIE_40, None, False), (PCIE_80, PCIE_80, True),
])
def test_the_check_names_the_gpu_and_says_when_it_is_not_todo2_s(colab3, mine, todo2_record, same):
    put_measured(colab3.drive, 1, "complete", gpu_name=mine[0], gpu_memory_total_mib=mine[1])
    path = put_todo2_check(colab3.content, gpu=todo2_record)
    res = CHK.check(colab3.drive)
    m = res["trials"][0]
    assert (m["gpu_name"], m["gpu_memory_total_mib"]) == mine
    theirs = todo2_record or A100_40
    source = (str(path.parent.parent / "exp04-todo2-b524k_a1" / "ledger.json") if todo2_record
              else CHK.TODO2_GPU_SOURCE)
    assert (res["todo2"]["gpu_name"], res["todo2"]["gpu_memory_total_mib"], res["todo2"]["gpu_source"]) == \
        (*theirs, source)
    c = res["pass_criterion"]["per_run"]["base"]["comparison"]
    assert (c["gpu_name"], c["gpu_memory_total_mib"], c["todo2_gpu_name"], c["todo2_gpu_memory_total_mib"]) == \
        (*mine, *theirs)
    assert c["todo2_gpu_source"] == source and c["same_gpu_as_todo2"] is same
    assert c["step_s_minus_todo2"] == pytest.approx(0.1)  # the comparison itself is made as before
    assert res["pass_criterion"]["all"] is True  # the GPU is not part of the pass criterion
    md = CHK.markdown(res)
    assert f"- GPU: {T.gpu_text(*mine)}; TODO2: {T.gpu_text(*theirs)} ({source})" in md
    assert f"| 8/8 | {T.gpu_text(*mine)} |" in md
    if same is False:
        note = (f"- NOTE: the GPU is not TODO2's ({T.gpu_text(*mine)} here, {T.gpu_text(*theirs)} in TODO2): the "
                "differences with TODO2 are between two GPUs, and the time the estimate record adds is a reference "
                "value (todo3.md revision 2)")
        assert c["gpu_note"] == note[len("- NOTE: "):] and note in md
        assert md.index("- NOTE: the GPU") < md.index("- step ms:") < md.index("- run s:")
    elif same is True:
        assert c["gpu_note"] is None and "- NOTE:" not in md
    else:
        assert "is not known" in c["gpu_note"] and "- NOTE: the GPU of this trial or of TODO2 is not known" in md


def test_without_todo2_s_check_the_gpu_is_still_compared(colab3):
    put_measured(colab3.drive, 1, "complete", gpu_name=A100_80[0], gpu_memory_total_mib=A100_80[1])
    res = CHK.check(colab3.drive)
    assert res["todo2"]["note"] == "TODO2's check output was not found"
    c = res["pass_criterion"]["per_run"]["base"]["comparison"]
    assert c["same_gpu_as_todo2"] is False and c["todo2_gpu_source"] == CHK.TODO2_GPU_SOURCE
    assert c["todo2_step_s"] is None and c["step_s_minus_todo2"] is None


def test_a_todo2_record_of_another_trial_or_unreadable_is_not_used(colab3):
    put_measured(colab3.drive, 1, "complete", gpu_name=A100_80[0], gpu_memory_total_mib=A100_80[1])
    path = put_todo2_check(colab3.content, gpu=A100_80)
    led = path.parent.parent / "exp04-todo2-b524k_a1" / "ledger.json"
    led.write_text(json.dumps(dict(run_id="exp04-todo2-b524k_a2", gpu_name=A100_80[0], gpu_memory_total_mib=81920)))
    assert CHK.check(colab3.drive)["todo2"]["gpu_source"] == CHK.TODO2_GPU_SOURCE
    led.write_text("{not json")
    ref = CHK.check(colab3.drive)["todo2"]
    assert (ref["gpu_name"], ref["gpu_memory_total_mib"], ref["gpu_source"]) == (*A100_40, CHK.TODO2_GPU_SOURCE)


def test_upload_carries_the_gpu_to_w_and_b(colab3, monkeypatch):
    monkeypatch.setenv("WANDB_DIR", str(colab3.tmp / "unused"))  # restored after the test; upload sets its own
    fake = T1.FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    put_measured(colab3.drive, 1, "complete", gpu_name=A100_80[0], gpu_memory_total_mib=A100_80[1],
                 gpu_model=A100_80[0])
    put_todo2_check(colab3.content, gpu=A100_40)
    assert CHK.main(["--drive", str(colab3.drive)]) == 0
    path = colab3.drive / f"{BASE}_a1" / "ledger.json"
    assert UP3.upload(path, UP3.latest_check(colab3.drive / "check")) == 0
    cfg = fake.inits[0]["config"]
    assert (cfg["gpu_name"], cfg["gpu_memory_total_mib"], cfg["gpu_model"]) == (*A100_80, A100_80[0])
    c = fake.summary["comparison_todo2"]
    assert (c["gpu_name"], c["gpu_memory_total_mib"], c["todo2_gpu_name"], c["todo2_gpu_memory_total_mib"]) == \
        (*A100_80, *A100_40)
    assert c["same_gpu_as_todo2"] is False and "reference value" in c["gpu_note"]
