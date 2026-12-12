"""exp04 TODO2 (todo/todo2.md, revision 1): the training code's difference from #37, its arguments and its training
(bit for bit against #37 on the CPU), the tools on a stand-in Colab, the measured values and the times of one run,
the W&B upload, the notebook and the secrets. CPU only, no GPU, no network.

The parts of #37 and of train_small37.py run here are taken from the files themselves, with three changes made in the
tests only (as tests/test_sweep37.py): torch.distributed is a stand-in at world size 1, the @torch.compile line above
muon_update is dropped, and the loader is replaced by CPU batches; torch.cuda is a stand-in that records each
synchronize(). The Colab machine is a temporary folder (EXP04_TEST=1, EXP04_CONTENT), as in tests/test_exp04_todo1.py,
whose stand-ins for nvidia-smi and for the Python that looks at torch are used here; torchrun is a stand-in that writes
a log in train_small37.py's form.
"""
import argparse
import ast
import copy
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp04_small_scale_colab"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK  # noqa: E402
import test_exp04_todo1 as T1  # noqa: E402  (its stand-ins and helpers; none of its tests or fixtures)
import todo1_ledger as LED  # noqa: E402
import todo2_common as T  # noqa: E402
import todo2_run as R2  # noqa: E402
import todo2_upload_wandb as UP2  # noqa: E402

PY = sys.executable
ORIG = REPO / "third_party" / "modded_nanogpt" / "track3_37_muonh.py"
COPY = EXP / "train_small37.py"
SHA_37 = "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403"
B524K, B65K = "exp04-todo2-b524k", "exp04-todo2-b65k"
SECRET_NAMES = ("GITHUB_PAT", "MY_TOKEN", "WANDB_API_KEY", "TORCH_AUTH_TOKEN")
FAKE_DIST = SimpleNamespace(get_world_size=lambda: 1, get_rank=lambda: 0, all_gather=lambda outs, t: None,
                            all_reduce=lambda t, op=None: None, barrier=lambda: None, broadcast=lambda t, src: None,
                            ReduceOp=SimpleNamespace(SUM="sum"))


def between(path, start, end):
    """The source of path from `start` up to (not including) `end`, dedented."""
    text = Path(path).read_text()
    i = text.index(start)
    return textwrap.dedent(text[i:text.index(end, i)])


# ----------------------------------------------------------------------------- 1. train_small37.py against #37

def test_37_is_unchanged():
    assert hashlib.sha256(ORIG.read_bytes()).hexdigest() == SHA_37


PARSE_BLOCK_HEAD = ["", "", "########################################", "#         exp04: the arguments         #",
                    "########################################", "", "def parse_args(argv):"]
PARSE_BLOCK_TAIL = ["args = parse_args(sys.argv[1:])",
                    "sys.argv[1:] = [] if args.num_trials is None else [args.num_trials]  # #37 reads num_trials from "
                    "sys.argv[-1]"]
# (#37 lines removed (first, last), or the #37 line the added lines follow; removed lines; added lines or None for the
# argument block, which is checked on its own)
DIFF = [
    ((20, None), [], ["T_PROCESS_START = time.time()  # exp04: the start of todo2.md's compile time",
                      "import argparse"]),
    ((27, None), [], None),
    ((266, None), [], [
        'print0(f"exp04_args: num_layers:{args.num_layers} model_dim:{args.model_dim} batch_size:{args.batch_size}"',
        '       + f" schedule_tokens:{args.schedule_tokens} train_steps:{args.train_steps} stop_step:{args.stop_step}")',
        'print0(f"exp04_timing: process_start at:{T_PROCESS_START:.3f}", console=True)']),
    ((269, 269), ["batch_size = 8 * 64 * 1024"], ["batch_size = args.batch_size"]),
    ((273, 273), ["model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()"],
     ["model = GPT(vocab_size=50304, num_layers=args.num_layers, model_dim=args.model_dim).cuda()"]),
    ((287, 287), ["    train_steps = 3250"], ["    train_steps = args.train_steps"]),
    ((373, None), [], ["            # exp04: the val's own times; the sync makes them independent of what the barrier "
                       "waits for",
                       "            val_clock_stop = time.time()", "            torch.cuda.synchronize()",
                       "            val_start = time.time()"]),
    ((383, None), [], ["            torch.cuda.synchronize()",
                       '            print0(f"exp04_timing: val step:{step} clock_stop:{val_clock_stop:.3f} '
                       'start:{val_start:.3f}"',
                       '                   + f" end:{time.time():.3f} max_memory_allocated:'
                       '{torch.cuda.max_memory_allocated()}", console=True)']),
    ((389, 389), ["        if step == train_steps:"], ["        if step == train_steps or step == args.stop_step:"]),
    ((408, None), [], ["        # exp04: the end of step 1 (the compile time) and of step 50 (the start of the speed "
                       "window), after the GPU",
                       "        if step + 1 in (1, 50):", "            torch.cuda.synchronize()",
                       '            print0(f"exp04_timing: step_end step:{step + 1} at:{time.time():.3f}"',
                       '                   + f" train_time:{training_time + (time.perf_counter() - t0):.3f}", '
                       'console=True)']),
]


def test_the_copy_differs_from_37_only_by_the_allowed_changes():
    """Arguments, train_steps and stop_step, and the time and memory records (the request, sec. 1.1); nothing else."""
    a, b = ORIG.read_text().splitlines(), COPY.read_text().splitlines()
    got = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            got.append(((i1 + 1, i2) if i2 > i1 else (i1, None), a[i1:i2], b[j1:j2]))
    assert [(w, r) for w, r, _ in got] == [(w, r) for w, r, _ in DIFF]
    for (where, _, added), (_, _, want) in zip(got, DIFF):
        if want is not None:
            assert added == want, where
    block = got[1][2]
    assert block[:len(PARSE_BLOCK_HEAD)] == PARSE_BLOCK_HEAD and block[-2:] == PARSE_BLOCK_TAIL
    # the argument block holds the function parse_args and the two lines that use it, nothing else
    body = ast.parse("\n".join(block)).body
    assert [type(n).__name__ for n in body] == ["FunctionDef", "Assign", "Assign"] and body[0].name == "parse_args"
    assert len(b) - len(a) == sum(len(x[2]) - len(x[1]) for x in got) == 51
    compile(COPY.read_text(), str(COPY), "exec")


# the parts of #37 that the copy keeps as they are
SAME = [
    ('"""\ntrain_gpt_simple_muonh.py', "import uuid"),
    ("def _load_data_shard", "\n\n######"),
    ("class RMSNorm", "########################################\n#              Optimizer"),
    ("def zeropower_via_newtonschulz5", "########################################\n#                Setup"),
    ("# torchrun sets these env variables", "\nval_tokens"),
    ("val_tokens = 20 * 524288", "\nbatch_size"),
    ("mbs = 64\nval_inputs", "\nmodel = GPT"),
    ("model.compile(dynamic=False)", "    # we want to minimize this"),
    ("    # initialize model parameters.", "\n\n    ########################################\n    #        Training"),
    ("    train_loader = distributed_data_generator", "            # exp04: the val's own times"),
    ("            model.eval()", "            torch.cuda.synchronize()\n            print0(f\"exp04_timing: val"),
    ("            model.train()", "        if step == train_steps"),
    ("            break\n\n        # --------------- TRAINING SECTION", "        # exp04: the end of step 1"),
    ("\ndist.destroy_process_group()", None),
]


@pytest.mark.parametrize("start, end", SAME)
def test_kept_parts_are_37s(start, end):
    orig, new = ORIG.read_text(), COPY.read_text()
    assert orig.count(start) == new.count(start) == 1
    i, j = orig.index(start), new.index(start)
    stop = len(orig) if end is None or end not in orig[i:] else orig.index(end, i)
    if end is not None and end not in orig[i:]:  # the end marker is one of the copy's additions
        stop = i + new[j:].index(end)
        part = new[j:j + (stop - i)]
        assert orig[i:i + len(part)] == part and len(part) > 20
        return
    part = orig[i:stop]
    assert len(part) > 20 and new[j:j + len(part)] == part


def parse_args_of_copy():
    src = between(COPY, "def parse_args(argv):", "\nargs = parse_args(sys.argv[1:])")
    ns = dict(argparse=argparse)
    exec(src, ns)
    return ns["parse_args"]


def test_parse_args_defaults_are_37s_run():
    a = parse_args_of_copy()([])
    assert (a.num_layers, a.model_dim, a.batch_size, a.schedule_tokens, a.train_steps, a.stop_step, a.num_trials) == \
        (12, 768, 524288, 3250 * 524288, 3250, None, None)


@pytest.mark.parametrize("run", T.RUNS, ids=lambda r: r.name)
def test_parse_args_of_the_table_rows(run):
    a = parse_args_of_copy()(run.train_args())
    assert (a.num_layers, a.model_dim, a.batch_size, a.schedule_tokens, a.train_steps, a.stop_step) == \
        (run.num_layers, run.model_dim, run.batch_size, run.schedule_tokens, run.train_steps, run.stop_step)
    assert run.problems() == []


@pytest.mark.parametrize("argv", [
    ["--schedule-tokens", "367001601"],                              # not a multiple of the batch
    ["--batch-size", "65536", "--schedule-tokens", "367001600", "--stop-step", "100"],   # not a multiple of 125
    ["--batch-size", "524288", "--schedule-tokens", "367001600", "--stop-step", "750"],  # over train_steps 700
    ["--stop-step", "0"], ["--stop-step", "-125"],
    ["--batch-size", "100000", "--schedule-tokens", "100000"],       # not whole microbatches
    ["--num-layers", "0"], ["--model-dim", "-1"], ["--batch-size", "0"],
    ["--learning-rate", "1"], ["1", "2"],
])
def test_parse_args_stops_on_a_wrong_argument(argv, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args_of_copy()(argv)
    assert e.value.code == 2 and "error" in capsys.readouterr().err


def test_parse_args_stop_step_at_the_end_of_the_schedule():
    a = parse_args_of_copy()(["--batch-size", "524288", "--schedule-tokens", "367001600", "--stop-step", "625"])
    assert a.train_steps == 700 and a.stop_step == 625
    a = parse_args_of_copy()(["--batch-size", "524288", "--schedule-tokens", str(125 * 524288), "--stop-step", "125"])
    assert a.train_steps == a.stop_step == 125


@pytest.mark.parametrize("argv, trials", [
    (["train_small37.py"], 1),
    (["train_small37.py", "3"], 3),
    (["train_small37.py", "--num-layers", "8", "--stop-step", "250", "--batch-size", "524288",
      "--schedule-tokens", "367001600"], 1),
    (["train_small37.py", "--num-layers", "8", "2", "--model-dim", "384"], 2),
])
def test_num_trials_is_37s_last_argument(argv, trials):
    """The two lines after parse_args leave in sys.argv only #37's optional num_trials, which #37's own line reads."""
    lines = between(COPY, "args = parse_args(sys.argv[1:])", "\n\n\n")
    line_37 = "num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1"
    assert ORIG.read_text().count(line_37) == COPY.read_text().count(line_37) == 1
    fake_sys = SimpleNamespace(argv=list(argv))
    ns = dict(parse_args=parse_args_of_copy(), sys=fake_sys)
    exec(lines + "\n" + line_37, ns)
    assert ns["num_trials"] == trials and fake_sys.argv[0] == "train_small37.py"


def test_the_table_is_todo2_md():
    """todo2.md "固定する条件" and "手順" exactly (the user's answer of 2026-12-12)."""
    assert [dataclass_tuple(r) for r in T.RUNS] == [
        ("b524k", 8, 384, 524288, 367001600, 250, None), ("b65k", 8, 384, 65536, 367001600, 2000, "b524k")]
    assert [r.train_args() for r in T.RUNS] == [
        "--num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 367001600 --stop-step 250".split(),
        "--num-layers 8 --model-dim 384 --batch-size 65536 --schedule-tokens 367001600 --stop-step 2000".split()]
    assert [(r.train_steps, r.stop_tokens) for r in T.RUNS] == [(700, 131072000), (5600, 131072000)]


def dataclass_tuple(r):
    return (r.name, r.num_layers, r.model_dim, r.batch_size, r.schedule_tokens, r.stop_step, r.after)


@pytest.mark.parametrize("row, words", [
    (T.Run("x", 8, 384, 65536, 367001600, 100), "multiple of 125"),
    (T.Run("x", 8, 384, 100000, 367001600, 125), "multiple of 65536"),
    (T.Run("x", 8, 384, 524288, 367001601, 125), "not a multiple of the batch"),
    (T.Run("x", 8, 384, 524288, 367001600, 750), "at most 700"),
    (T.Run("X_1", 8, 384, 524288, 367001600, 250), "lowercase"),
])
def test_a_wrong_row_is_found_before_anything_starts(row, words):
    assert any(words in p for p in row.problems())


def architecture(path):
    ns = dict(torch=torch, nn=nn, F=F, Tensor=Tensor)
    exec(between(path, "class RMSNorm", "########################################\n#              Optimizer"), ns)
    return ns


@pytest.mark.parametrize("layers, dim", [(12, 768), (8, 384)])
def test_model_parameters(layers, dim):
    with torch.device("meta"):
        model = architecture(COPY)["GPT"](vocab_size=T.VOCAB, num_layers=layers, model_dim=dim)
    assert sum(p.numel() for p in model.parameters()) == T.model_parameters(layers, dim)
    assert T.model_parameters(12, 768) == LED.MODEL_PARAMETERS == 162_354_816  # TODO1's number for #36 and #37
    assert T.model_parameters(8, 384) == 52_874_112


# ----------------------------------------------------------------------------- 2. training on the CPU, bit for bit

V, DIM, LAYERS, SEQ, MBS = 64, 128, 2, 16, 2
B_TINY = 4 * SEQ  # 4 sequences: 2 microbatches of MBS
SECTIONS = dict(
    init=("    # initialize model parameters.", "    # create the optimizer(s)"),
    opt=("    # create the optimizer(s)", "    # learning rate schedule"),
    sched=("    # learning rate schedule", "\n\n    ########################################\n    #        Training"),
    loop=("    train_loader = distributed_data_generator(", "\ndist.destroy_process_group()"),
)


class TorchProxy:
    """torch, with torch.cuda replaced: each synchronize() is noted in the events next to the printed lines."""

    def __init__(self, events):
        self.cuda = SimpleNamespace(synchronize=lambda: events.append(("sync", None)),
                                    max_memory_allocated=lambda: 4242)

    def __getattr__(self, name):
        return getattr(torch, name)


def batches(seed=1):
    gen = torch.Generator().manual_seed(seed)
    while True:
        buf = torch.randint(0, V, (B_TINY + 1,), generator=gen)
        yield buf[:-1].to(torch.int32).view(-1, SEQ), buf[1:].view(-1, SEQ)


def run_section(path, K_steps, stop_step=None):
    """#37's init, optimizers, schedule and training loop, from path, for a 2-layer model on the CPU."""
    torch.manual_seed(0)
    model = architecture(path)["GPT"](vocab_size=V, num_layers=LAYERS, model_dim=DIM)
    optim = dict(torch=torch, Tensor=Tensor, dist=FAKE_DIST)
    src = between(path, "def zeropower_via_newtonschulz5", "########################################\n#                Setup")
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
    ns = dict(model=model, torch=TorchProxy(events), time=time, dist=FAKE_DIST, AdamW=AdamW, MuonH=optim["MuonH"],
              train_steps=K_steps, batch_size=B_TINY, mbs=MBS, val_tokens=4 * SEQ, print0=print0,
              val_inputs=val[:-1].to(torch.int32).view(-1, SEQ), val_targets=val[1:].view(-1, SEQ),
              distributed_data_generator=lambda pattern, bs: batches(), args=SimpleNamespace(stop_step=stop_step))
    for name in ("init", "opt", "sched", "loop"):
        exec(compile(between(path, *SECTIONS[name]), str(path), "exec"), ns)
    final = ([p.detach().clone() for p in model.parameters()], [copy.deepcopy(o.state_dict()) for o in ns["optimizers"]])
    return SimpleNamespace(events=events, snaps=snaps, final=final, rng=torch.get_rng_state())


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def val_losses(events):
    """[(step, total, val loss text)] of the printed val lines."""
    return [(m[1], m[2], m[3]) for kind, s in events if kind == "print"
            for m in [re.match(r"^step:(\d+)/(\d+) val_loss:(\S+) ", s)] if m]


def test_the_copy_trains_as_37_bit_for_bit():
    """Default arguments (no stop step): the same parameters, optimizer state, val losses and random state."""
    orig, new = run_section(ORIG, 60), run_section(COPY, 60)
    assert same(orig.final, new.final) and torch.equal(orig.rng, new.rng)
    assert val_losses(orig.events) == val_losses(new.events)
    assert [s for s, _, _ in val_losses(new.events)] == ["0", "60"]
    steps = [s for k, s in new.events if k == "print" and re.match(r"^step:\d+/60 train_time", s)]
    assert len(steps) == 60
    # #37 prints nothing of exp04 and calls no synchronize
    assert not any(k == "sync" or s.startswith("exp04") for k, s in orig.events)


def test_a_stop_step_ends_right_after_its_val_with_37s_state_there():
    """stop_step 125 of a 250-step schedule: the state after the val at 125 is #37's at its val at 125 (the lr
    schedule is the 250-step one), and nothing is trained after it."""
    orig, new = run_section(ORIG, 250), run_section(COPY, 250, stop_step=125)
    assert same(orig.snaps[125], new.final) and same(new.snaps[125], new.final)
    assert val_losses(new.events) == val_losses(orig.events)[:2]
    assert [(s, t) for s, t, _ in val_losses(new.events)] == [("0", "250"), ("125", "250")]
    trained = [s for k, s in new.events if k == "print" and re.match(r"^step:\d+/250 train_time", s)]
    assert len(trained) == 125 and new.events[-1][1].startswith("exp04_timing: val step:125 ")


def test_the_timing_lines_come_after_a_synchronize():
    new = run_section(COPY, 60)
    ev = new.events
    vals = [i for i, (k, s) in enumerate(ev) if k == "print" and s.startswith("exp04_timing: val ")]
    marks = [i for i, (k, s) in enumerate(ev) if k == "print" and s.startswith("exp04_timing: step_end ")]
    assert len(vals) == 2 and len(marks) == 2
    for i in vals:  # sync, the val line, sync, the timing line
        assert ev[i - 1] == ("sync", None) and re.match(r"^step:\d+/60 val_loss:", ev[i - 2][1])
        assert ev[i - 3] == ("sync", None)
    for i in marks:  # the console line of the step, sync, the mark
        assert ev[i - 1] == ("sync", None) and re.match(r"^step:(1|50)/60 train_time:", ev[i - 2][1])
    assert sum(k == "sync" for k, _ in ev) == 2 * 2 + 2
    timing = T.read_timing("\n".join(s for k, s in ev if k == "print").encode() + b"\n")
    assert sorted(timing["step_end"]) == [1, 50] and [v["step"] for v in timing["vals"]] == [0, 60]
    for v in timing["vals"]:
        assert v["clock_stop"] <= v["start"] <= v["end"] and v["max_memory_allocated"] == 4242
    assert timing["step_end"][50]["train_time"] >= timing["step_end"][1]["train_time"] and not timing["malformed"]


# ----------------------------------------------------------------------------- 3. the tools on a stand-in Colab

FAKE_TORCHRUN2 = r'''#!{python}
import json, os, sys, time, uuid
conf = json.load(open(os.environ["FAKE_CONF"]))
with open(os.environ["FAKE_PIDS"], "a") as f:
    f.write(f"torchrun {{os.getpid()}}\n")
if conf.get("env_out"):
    json.dump(dict(os.environ), open(conf["env_out"], "w"))
i = next(k for k, a in enumerate(sys.argv) if a.endswith("train_small37.py"))
script, opts = sys.argv[i], dict(zip(sys.argv[i + 1::2], sys.argv[i + 2::2]))
B, S, stop = int(opts["--batch-size"]), int(opts["--schedule-tokens"]), int(opts["--stop-step"])
total = S // B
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
out("=" * 100, False)
out(conf.get("running", {running!r}), False)
out("=" * 100, False)
out(f"exp04_args: num_layers:{{opts['--num-layers']}} model_dim:{{opts['--model-dim']}} batch_size:{{B}} "
    f"schedule_tokens:{{S}} train_steps:{{total}} stop_step:{{stop}}", False)
out(f"exp04_timing: process_start at:{{time.time():.3f}}")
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
        if conf.get("oom"):
            print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
        else:
            print("Traceback (most recent call last):\nRuntimeError: something", flush=True)
        sys.exit(1)
    time.sleep(conf.get("step_sleep", 0))
    tt += 0.1
    print(f"step:{{s + 1}}/{{total}} train_time:{{tt:.3f}}s step_avg:100.00ms", flush=True)
    if s + 1 in (1, 50):
        out(f"exp04_timing: step_end step:{{s + 1}} at:{{time.time():.3f}} train_time:{{tt:.3f}}")
end = time.time() + conf.get("hang_after", 0)
while time.time() < end:
    time.sleep(0.05)
sys.exit(conf.get("exit", 0))
'''
START2 = r'''import argparse, json, sys
repo, run, overrides = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, repo + "/experiments/exp04_small_scale_colab")
import exp04_common as K
import todo2_run as R
args = argparse.Namespace(run=run, data=None, drive=None, torchrun=None, dry_run=False)
try:
    code = R.start(args, _test_overrides=overrides)
except K.ToolError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    code = 1
sys.exit(code)
'''
TOOLS2 = ("train_small37.py", "todo2_common.py", "todo2_run.py", "exp04_todo2_check.py", "todo2_upload_wandb.py")
COPIED2 = T1.COPIED + tuple(f"experiments/exp04_small_scale_colab/{n}" for n in TOOLS2)


@pytest.fixture(scope="module")
def template2(tmp_path_factory):
    repo = tmp_path_factory.mktemp("template2") / "optim-cbs"
    names = list(COPIED2) + [str(p.relative_to(REPO)) for p in (REPO / "third_party" / "modded_nanogpt").iterdir()
                             if p.is_file()]
    for rel in names:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, repo / rel)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    T1.git(repo, "add", "-A")
    T1.git(repo, "commit", "-q", "-m", "base")
    return repo


class Colab2:
    def __init__(self, tmp, template, monkeypatch):
        self.tmp = tmp
        self.content = tmp / "content"
        self.repo = self.content / "optim-cbs"
        shutil.copytree(template, self.repo, symlinks=True)
        self.head = T1.git(self.repo, "rev-parse", "HEAD")
        self.drive = self.content / "drive" / "MyDrive" / "optim-cbs" / "exp04" / "todo2"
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
        self.torchrun = T1.write_exe(fakes / "torchrun", FAKE_TORCHRUN2.format(python=PY, running=T1.RUNNING))
        smi = T1.write_exe(fakes / "nvidia-smi", T1.FAKE_SMI.format(python=PY))
        probe = T1.write_exe(fakes / "probe-python", T1.FAKE_PROBE.format(python=PY))
        (tmp / "start2.py").write_text(START2)
        self.pids = tmp / "pids.txt"
        self.confs = {n: tmp / f"{n}.json" for n in ("torchrun", "smi", "probe")}
        for p in self.confs.values():
            p.write_text("{}")
        self.env = dict(
            EXP04_TEST="1", EXP04_CONTENT=str(self.content), EXP04_BOOT_ID_FILE=str(tmp / "boot_id"),
            EXP04_TEST_MANIFEST_SHA256=K.sha256_file(manifest), EXP04_NVIDIA_SMI=str(smi),
            EXP04_PYTHON_FOR_PROBE=str(probe), EXP04_TORCHRUN=str(self.torchrun),
            FAKE_CONF=str(self.confs["torchrun"]), FAKE_SMI_CONF=str(self.confs["smi"]),
            FAKE_PROBE_CONF=str(self.confs["probe"]), FAKE_PIDS=str(self.pids),
            EXP04_T2_POLL_S="0.05", EXP04_T2_HEARTBEAT_S="0.3", EXP04_T2_SMI_S="0.05", EXP04_T2_DRIVE_SYNC_S="0.2",
            EXP04_T2_START_WAIT_S="30", EXP04_T2_WATCH_S="0.1", EXP04_T_KILL_GRACE_S="1",
            EXP04_T_DRIVE_TIMEOUT_S="5")
        for k, v in self.env.items():
            monkeypatch.setenv(k, v)
        for k in ("PYTORCH_CUDA_ALLOC_CONF", "EXP04_TEST_FAIL"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(K, "REPO", self.repo)

    def conf(self, which, **values):
        self.confs[which].write_text(json.dumps(values))

    def start(self, run, extra=None):
        overrides = dict(self.env, **(extra or {}))
        cmd = [PY, str(self.tmp / "start2.py"), str(self.repo), run, json.dumps(overrides)]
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

    def closed(self, rid, timeout=90):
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
def colab2(tmp_path, template2, monkeypatch):
    c = Colab2(tmp_path, template2, monkeypatch)
    yield c
    c.cleanup()


def ns2(run, dry=False):
    return argparse.Namespace(run=run, data=None, drive=None, torchrun=None, dry_run=dry)


def refused(run, match):
    with pytest.raises(K.ToolError, match=match):
        R2.start(ns2(run), _test_overrides={})


def put_trial(drive, name, attempt, status, **kw):
    """A TODO2 trial on Drive as the tools leave it (the fields the checks read)."""
    run = T.BY_NAME[name]
    rid = T.run_id(name, attempt)
    rec = dict(run_id=rid, protocol_revision="c" * 40, role="timing", method=T.method(run),
               horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch_size // 1024,
               tokens_per_update=run.batch_size, seed_role="none", seed="torch_default",
               model_parameters=T.model_parameters(8, 384), planned_tokens=run.stop_tokens,
               gpu_model="NVIDIA A100-SXM4-40GB", gpu_count=1, estimated_gpu_hours=0.17, hard_gpu_hour_cap=1.0,
               data_manifest_hash="m", optimizer_config_hash="o", lr_schedule_hash="o", experiment="exp04",
               name=name, attempt=attempt, status=status, batch_size=run.batch_size, stop_step=run.stop_step,
               train_steps=run.train_steps, start_epoch=time.time() - 5000, start_time=K.iso(), heartbeats=[],
               runtime_id="rt-old", stop_requests_accepted=[], test_mode=False,
               work_dir=str(Path(drive).parent / "nowhere" / rid))
    rec.update(kw)
    folder = Path(drive) / rid
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "ledger.json").write_text(K.json_text(rec))
    return rec


def no_secret_values(text):
    return not any(v in text for v in T1.SECRETS.values())


def test_b524k_runs_to_complete_with_every_record(colab2):
    env_out = colab2.tmp / "torchrun_env.json"
    colab2.conf("torchrun", env_out=str(env_out))
    res = colab2.start("b524k", extra=T1.SECRETS)
    assert res.returncode == 0, res.stderr
    rid = f"{B524K}_a1"
    assert f"run id: {rid}" in res.stdout
    rec = colab2.closed(rid)
    assert rec["status"] == "complete", rec["status_note"]
    assert rec["command"][1:] == ["--standalone", "--nproc_per_node=1",
                                  str(colab2.repo / "experiments/exp04_small_scale_colab/train_small37.py"),
                                  *"--num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 367001600 "
                                   "--stop-step 250".split()]
    assert rec["code_in_log_matches"] is True and rec["torchrun_exit_code"] == 0 and rec["test_mode"] is True
    assert rec["final_step"] == 250 and rec["tokens_trained"] == 131_072_000 and rec["last_train_step"] == 250
    assert rec["timing_complete"] is True and rec["exp04_args"]["train_steps"] == 700
    assert [p[0] for p in rec["val_points"]] == [0, 125, 250]
    assert (rec["role"], rec["method"], rec["experiment"], rec["wandb_group"], rec["wandb_run_name"]) == \
        ("timing", "muonh37_l8_d384", "exp04", "exp04-todo2", rid)
    assert rec["model_parameters"] == 52_874_112 and rec["planned_tokens"] == 131_072_000
    assert rec["hard_gpu_hour_cap"] == 1.0 and rec["cap_s"] == 3600 and rec["attempt"] == 1 and rec["retry_of"] is None
    assert all(rec[k] not in (None, "") for k in LED.REQUIRED_AT_START)
    # the fields todo2.md "記録" names
    for k in ("protocol_revision", "gpu_name", "gpu_memory_total_mib", "software", "command", "start_time",
              "end_time", "status", "batch_size", "final_step", "tokens_trained", "wandb_run_id"):
        assert rec.get(k) not in (None, ""), k
    assert rec["gpu_name"] == "NVIDIA A100-SXM4-40GB" and rec["gpu_memory_total_mib"] == 40960
    assert rec["software"]["torch"] == "2.14.0+cu130" and rec["running_pytorch"]["cuda"] == "13.0"
    assert rec["torch_max_memory_allocated_bytes"] == 2_000_000_000 and rec["gpu_memory_used_max_mib"] == 30000
    drive = colab2.on_drive(rid)
    assert drive["status"] == "complete" and drive["drive_pending"] is False
    for name in ("torchrun.out", "gpu_memory.csv", "supervisor.out", "started.json", f"logs/{rec['track3_logs'][0]}"):
        assert (colab2.drive / rid / name).exists(), name
    # secrets: never in torchrun's environment, the record or the Drive files
    env = json.loads(env_out.read_text())
    assert not any(n in env for n in SECRET_NAMES)
    for path in (colab2.drive / rid).rglob("*"):
        if path.is_file():
            assert no_secret_values(path.read_text(errors="replace")), path
    assert T.current_file().read_text().strip() == rid


def test_b65k_starts_only_after_b524k_is_complete(colab2):
    refused("b65k", "starts only after b524k is complete")
    put_trial(colab2.drive, "b524k", 1, "interrupted")
    refused("b65k", "starts only after b524k is complete")


def test_b65k_after_b524k_runs_its_own_row(colab2):
    put_trial(colab2.drive, "b524k", 1, "complete")
    res = colab2.start("b65k")
    assert res.returncode == 0, res.stderr
    rec = colab2.closed(f"{B65K}_a1")
    assert rec["status"] == "complete" and rec["final_step"] == 2000 and rec["tokens_trained"] == 131_072_000
    assert rec["command"][-6:] == ["--batch-size", "65536", "--schedule-tokens", "367001600", "--stop-step", "2000"]
    assert [p[0] for p in rec["val_points"]] == list(range(0, 2001, 125)) and rec["global_sequences"] == 64


@pytest.mark.parametrize("status", T.STOP_ALL)
def test_any_stop_status_refuses_every_later_start(colab2, status):
    put_trial(colab2.drive, "b524k", 1, status)
    refused("b524k", f"ended {status}: no later TODO2 run starts")
    refused("b65k", f"ended {status}")


def test_a_running_trial_or_a_late_finish_refuses(colab2):
    put_trial(colab2.drive, "b524k", 1, "running")
    refused("b524k", "still running")
    shutil.rmtree(colab2.drive / f"{B524K}_a1")
    put_trial(colab2.drive, "b524k", 1, "complete")
    (colab2.drive / f"{B524K}_a1" / "ledger.late_finish.json").write_text("{}")
    refused("b65k", "a closed record met a newer end")


def test_a_complete_run_is_not_run_again(colab2):
    put_trial(colab2.drive, "b524k", 1, "complete")
    refused("b524k", "already has")


def test_after_an_interrupted_trial_the_next_attempt_names_it(colab2):
    put_trial(colab2.drive, "b524k", 1, "interrupted")
    (colab2.drive / f"{B524K}_a2").mkdir()  # a start that failed before torchrun: its number is skipped
    assert colab2.start("b524k").returncode == 0
    rec = colab2.closed(f"{B524K}_a3")
    assert rec["attempt"] == 3 and rec["retry_of"] == f"{B524K}_a1" and rec["failed_starts_before"] == [f"{B524K}_a2"]
    assert rec["status"] == "complete" and colab2.on_drive(f"{B524K}_a1")["status"] == "interrupted"


@pytest.mark.parametrize("which, conf, words", [
    ("smi", dict(name="Tesla T4", total=15360), "gpu: GPU 'Tesla T4'"),
    ("probe", dict(versions=dict(torch="2.9.0+cu126")), "torch: torch '2.9.0+cu126'"),
    ("smi", dict(used=500), "busy: memory.used 500 MiB"),
])
def test_an_environment_that_is_not_todo2_s_only_refuses(colab2, which, conf, words):
    colab2.conf(which, **conf)
    refused("b524k", re.escape(words))
    assert not any(colab2.drive.iterdir()) and not (colab2.content / "exp04_runs").exists()


def test_a_dirty_tree_or_another_manifest_refuses(colab2, monkeypatch):
    (colab2.repo / "experiments" / "exp04_small_scale_colab" / "train_small37.py").write_text("changed\n")
    refused("b524k", "the working tree is not clean")
    T1.git(colab2.repo, "checkout", "--", ".")
    monkeypatch.setenv("EXP04_TEST_MANIFEST_SHA256", "0" * 64)
    refused("b524k", "the data manifest")


def test_dry_run_makes_nothing_and_shows_the_command(colab2, capsys):
    assert R2.start(ns2("b524k", dry=True), _test_overrides={}) == 0
    out = capsys.readouterr().out
    assert "dry run: nothing is made" in out and f"run id: {B524K}_a1" in out
    assert "train_small37.py --num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 367001600 " \
           "--stop-step 250" in out
    assert not any(colab2.drive.iterdir()) and not (colab2.content / "exp04_runs").exists()
    assert not (K.tmp_dir() / "runtime_id").exists()


def test_an_existing_lock_refuses(colab2):
    K.tmp_dir().mkdir(parents=True)
    (K.tmp_dir() / "start.lock").write_text("1\n")
    res = colab2.start("b524k")
    assert res.returncode == 1 and "start.lock exists" in res.stderr and not any(colab2.drive.iterdir())


def test_a_nonfinite_val_loss_stops_the_run(colab2):
    colab2.conf("torchrun", values={"125": "nan"}, step_sleep=0.05)
    assert colab2.start("b524k").returncode == 0
    rec = colab2.closed(f"{B524K}_a1")
    assert rec["status"] == "nonfinite" and rec["stop_kind"] == "nonfinite" and rec["stop"]["step"] == 125
    assert rec["final_step"] == 125 and rec["last_train_step"] < 250 and rec["val_points"][-1][1] is None
    assert "nan" in rec["nonfinite_fields"][0] or rec["nonfinite_fields"]
    refused("b65k", "ended nonfinite")


@pytest.mark.parametrize("oom, status", [(True, "oom"), (False, "exception")])
def test_oom_and_exception(colab2, oom, status):
    colab2.conf("torchrun", die_at=60, oom=oom)
    assert colab2.start("b524k").returncode == 0
    rec = colab2.closed(f"{B524K}_a1")
    assert rec["status"] == status and rec["torchrun_exit_code"] == 1 and rec["final_step"] == 0
    assert bool(rec["oom_lines"]) is oom


def test_the_cap_stops_a_run_that_still_trains(colab2):
    colab2.conf("torchrun", step_sleep=0.05)
    assert colab2.start("b524k", extra=dict(EXP04_T2_CAP_S="1")).returncode == 0
    rec = colab2.closed(f"{B524K}_a1")
    assert rec["status"] == "stopped_cap" and rec["stop_kind"] == "cap" and rec["cap_s"] == 1.0
    assert rec["hard_gpu_hour_cap"] == 1.0 and rec["last_train_step"] < 250


def test_stop_while_training_is_stopped_by_user_and_watch_shows_no_val_loss(colab2):
    colab2.conf("torchrun", step_sleep=0.05, values={"0": 7.12345})
    assert colab2.start("b524k").returncode == 0
    rid = f"{B524K}_a1"
    st = colab2.started(rid)
    T1.wait_for(lambda: T.train_lines(colab2.work(rid) / "torchrun.out"))
    os.kill(st["supervisor_pid"], signal.SIGINT)  # what a cell's stop button sends first: ignored
    time.sleep(0.3)
    assert K.pid_alive(st["supervisor_pid"])
    res = colab2.cli("todo2_run.py", "stop", "--run-id", rid)
    assert res.returncode == 0 and "stopped_by_user" in res.stdout
    rec = colab2.closed(rid)
    assert rec["status"] == "stopped_by_user" and len(rec["stop_requests_accepted"]) == 1
    assert not K.pid_alive(st["torchrun_pid"])
    w = colab2.cli("todo2_run.py", "watch", "--run-id", rid)
    assert w.returncode == 0 and "stopped_by_user" in w.stdout and "the trial has ended" in w.stdout
    assert "7.12345" not in w.stdout and "val_loss" not in w.stdout
    assert colab2.cli("todo2_run.py", "stop", "--run-id", rid).returncode == 1


def test_the_supervisor_s_exception_is_a_tool_error(colab2):
    colab2.conf("torchrun", step_sleep=0.05)
    assert colab2.start("b524k", extra=dict(EXP04_TEST_FAIL="supervisor_exception")).returncode == 0
    rid = f"{B524K}_a1"
    tr = colab2.started(rid)["torchrun_pid"]
    rec = colab2.closed(rid)
    assert rec["status"] == "tool_error" and "supervisor exception" in rec["status_note"]
    assert not K.pid_alive(tr) and colab2.on_drive(rid)["status"] == "tool_error"


def test_without_started_json_the_trial_is_closed_as_tool_error(colab2):
    res = colab2.start("b524k", extra=dict(EXP04_TEST_FAIL="no_started", EXP04_T2_START_WAIT_S="1"))
    assert res.returncode == 1 and "closed as tool_error" in res.stderr
    assert colab2.on_drive(f"{B524K}_a1")["status"] == "tool_error" and not colab2.pid_lines()


def put_running(colab2, beat_age, runtime="rt-old"):
    rec = put_trial(colab2.drive, "b524k", 1, "running", runtime_id=runtime,
                    heartbeats=[dict(at=K.iso(), epoch=time.time() - beat_age, runtime_id=runtime)])
    folder = colab2.drive / rec["run_id"]
    (folder / "logs" / "a.txt").write_bytes(synthetic_log(T.BY_NAME["b524k"], stop_at=125))
    (folder / "torchrun.out").write_text("step:130/700 train_time:13.000s step_avg:100.00ms\n")
    return rec


def test_classify_from_another_runtime(colab2):
    K.ensure_runtime_id()
    rec = put_running(colab2, beat_age=601)
    assert R2.classify(rec["run_id"], colab2.drive) == "interrupted"
    got = colab2.on_drive(rec["run_id"])
    assert got["classify_evidence"]["last_eval_step"] == 125 and got["classify_evidence"]["last_train_step"] == 130
    assert [p[0] for p in got["val_points"]] == [0, 125] and got["track3_log_sha256"]
    assert all(got[k] == rec[k] for k in LED.REQUIRED_AT_START)
    # the next start is attempt 2, a retry of attempt 1
    assert R2.start(ns2("b524k", dry=True), _test_overrides={}) == 0


def test_classify_refuses_a_fresh_heartbeat_and_closes_in_the_same_runtime_as_tool_error(colab2):
    rec = put_running(colab2, beat_age=100)
    with pytest.raises(K.ToolError, match="at most 600 s"):
        R2.classify(rec["run_id"], colab2.drive)
    assert colab2.on_drive(rec["run_id"])["status"] == "running"
    own, _ = K.ensure_runtime_id()
    shutil.rmtree(colab2.drive / rec["run_id"])
    rec = put_running(colab2, beat_age=5, runtime=own)
    assert R2.classify(rec["run_id"], colab2.drive) == "tool_error"
    with pytest.raises(K.ToolError, match="not running"):
        R2.classify(rec["run_id"], colab2.drive)


def test_the_commands_refuse_other_run_ids(colab2):
    res = colab2.cli("todo2_run.py", "watch", "--run-id", "exp04-colab-todo1_muon36_r1_a1")
    assert res.returncode == 1 and "not a TODO2 run id" in res.stderr
    assert T.parse_run_id("exp04-todo2-b131k_a1") is None and T.parse_run_id(f"{B65K}_a12") == ("b65k", 12)


# ----------------------------------------------------------------------------- 4. the measured values

P0 = 1000.0  # the process start of a synthetic trial


def synthetic_log(run, stop_at=None, step_s=0.5, val_s=(8.0, 3.0, 3.2), compile_s=60.0, values=None,
                  console_to=None):
    """A log in train_small37.py's form with known times: process start P0, step 1 ends at P0 + compile_s, step 50
    at P0 + 100 with train_time 70, then step_s per step and each val after the first lasting val_s[1], val_s[2],
    val_s[1], ... (the barrier wait 0.5 ms). stop_at: the last val step (default the run's stop step)."""
    stop_at = run.stop_step if stop_at is None else stop_at
    code = (REPO / T.CODE_REL).read_bytes()
    out = [code + b"\n", b"=" * 100 + b"\n", T1.RUNNING.encode() + b"\n", b"=" * 100 + b"\n"]
    line = lambda s: out.append(s.encode() + b"\n")  # noqa: E731
    line(f"exp04_args: num_layers:8 model_dim:384 batch_size:{run.batch_size} schedule_tokens:{run.schedule_tokens} "
         f"train_steps:{run.train_steps} stop_step:{run.stop_step}")
    line(f"exp04_timing: process_start at:{P0:.3f}")
    line(f"step:0/{run.train_steps} val_loss:10.82584 train_time:0.000s step_avg:nanms")
    line(f"exp04_timing: val step:0 clock_stop:{P0 + 40:.3f} start:{P0 + 40:.3f} end:{P0 + 40 + val_s[0]:.3f} "
         f"max_memory_allocated:1000000000")
    line(f"exp04_timing: step_end step:1 at:{P0 + compile_s:.3f} train_time:20.000")
    line(f"exp04_timing: step_end step:50 at:{P0 + 100:.3f} train_time:70.000")
    wall, tt, k = P0 + 100, 70.0, 0
    for s in range(125, stop_at + 1, 125):
        wall += (s - max(50, s - 125)) * step_s
        tt += (s - max(50, s - 125)) * step_s
        d = val_s[1 + k % 2]
        k += 1
        v = (values or {}).get(s, 4.0 - s * 0.0002)
        line(f"step:{s}/{run.train_steps} val_loss:{v:.5f} train_time:{tt:.3f}s step_avg:500.00ms")
        line(f"exp04_timing: val step:{s} clock_stop:{wall - 0.0005:.4f} start:{wall:.4f} end:{wall + d:.4f} "
             f"max_memory_allocated:{1000000000 * (1 + k)}")
        wall += d
    return b"".join(out)


def put_measured(drive, name, attempt, status, stop_at=None, console_to=None, smi=(1000, 5000, 4000), **kw):
    run = T.BY_NAME[name]
    rec = put_trial(drive, name, attempt, status, torchrun_start_epoch=P0 - 3, **kw)
    folder = Path(drive) / rec["run_id"]
    data = synthetic_log(run, stop_at=stop_at)
    (folder / "logs" / "a.txt").write_bytes(data)
    last = run.stop_step if console_to is None else console_to
    tt = [0.0]
    lines = []
    for s in range(1, last + 1):  # console train_time: 20 s at step 1, then 0.5 s a step (not the synced value)
        tt.append(20.0 if s == 1 else tt[-1] + (50.0 / 49 if s <= 50 else 0.5))
        lines.append(f"step:{s}/{run.train_steps} train_time:{tt[-1]:.3f}s step_avg:1.00ms")
    (folder / "torchrun.out").write_text("\n".join(lines) + "\n")
    (folder / "gpu_memory.csv").write_text("\n".join(
        T1.smi_line(__import__("datetime").datetime(2026, 12, 12, 12, 0, i), u) for i, u in enumerate(smi)) + "\n")
    return rec


def brute_vals(steps, every):
    return len([s for s in range(steps + 1) if s % every == 0 or s == steps])


def test_the_measured_values_of_a_complete_b524k(colab2):
    put_measured(colab2.drive, "b524k", 1, "complete")
    m = CHK.measure(colab2.drive / f"{B524K}_a1", colab2.on_drive(f"{B524K}_a1"))
    assert m["partial"] is False and m["last_val_step"] == 250 and m["compile_s"] == pytest.approx(60.0)
    assert m["torchrun_start_to_step1_s"] == pytest.approx(63.0)
    w = m["window"]
    assert (w["first_step"], w["last_step"], w["steps"], w["end_source"]) == (51, 250, 200, "val line (synced)")
    assert w["seconds"] == pytest.approx(100.0) and w["step_s"] == pytest.approx(0.5)
    assert w["tokens_per_s"] == pytest.approx(200 * 524288 / 100.0)
    assert w["seconds_from_records"] == pytest.approx(100.0) and abs(w["records_minus_train_time_s"]) < 1e-3
    assert m["val_first_s"] == pytest.approx(8.0) and m["val_median_s"] == pytest.approx(3.1)
    assert m["val_count"] == 3 and m["barrier_wait_max_s"] == pytest.approx(0.0005, abs=1e-4)
    assert m["torch_max_memory_allocated_mib"] == pytest.approx(3e9 / 2**20)
    assert m["nvidia_smi_memory_used_max_mib"] == 5000 and m["values_complete"] is True
    assert m["own_predicted_s"] == pytest.approx(60 + 249 * 0.5 + 2 * 3.1)
    assert m["own_elapsed_s"] == pytest.approx(100 + 75 * 0.5 + 3.0 + 125 * 0.5 + 3.2)
    assert [x[0] for x in m["val_losses"]] == [0, 125, 250]


def test_a_b65k_window_with_vals_inside(colab2):
    put_measured(colab2.drive, "b65k", 1, "complete")
    m = CHK.measure(colab2.drive / f"{B65K}_a1", colab2.on_drive(f"{B65K}_a1"))
    w = m["window"]
    assert w["steps"] == 1950 and w["seconds"] == pytest.approx(1950 * 0.5)
    assert w["seconds_from_records"] == pytest.approx(1950 * 0.5, abs=0.01)
    assert m["val_count"] == 17 and m["val_median_s"] == pytest.approx(statistics.median([3.0, 3.2] * 8))


def test_a_partial_trial_is_measured_from_what_its_log_holds(colab2):
    put_measured(colab2.drive, "b65k", 1, "stopped_cap", stop_at=875, console_to=950)
    m = CHK.measure(colab2.drive / f"{B65K}_a1", colab2.on_drive(f"{B65K}_a1"))
    assert m["partial"] is True and m["status"] == "stopped_cap" and m["last_val_step"] == 875
    assert m["window"]["last_step"] == 875 and m["window"]["end_source"] == "val line (synced)"
    assert m["window"]["step_s"] == pytest.approx(0.5) and m["val_count"] == 8 and m["values_complete"] is True
    # no val line after step 50: the console's last line is the end, marked not synced
    put_measured(colab2.drive, "b524k", 1, "exception", stop_at=0, console_to=100)
    m = CHK.measure(colab2.drive / f"{B524K}_a1", colab2.on_drive(f"{B524K}_a1"))
    assert m["window"]["end_source"] == "console (not synced)" and m["window"]["steps"] == 50
    assert m["window"]["step_s"] == pytest.approx(0.5, abs=0.01) and m["val_median_s"] is None
    assert m["values_complete"] is False


@pytest.mark.parametrize("batch", [524288, 65536])
@pytest.mark.parametrize("tokens", CHK.TOKENS)
def test_the_time_of_one_run(batch, tokens):
    e = CHK.estimate(60.0, 0.5, 3.1, batch, tokens)
    steps = math.ceil(tokens / batch)
    assert e["steps"] == steps
    for key, every in (("a", 125), ("b", 65_536_000 // batch)):
        vals = brute_vals(steps, every)
        assert e[key]["vals"] == vals and e[key]["val_every_steps"] == every
        assert e[key]["seconds"] == pytest.approx(60.0 + (steps - 1) * 0.5 + (vals - 1) * 3.1)
    assert (e["b"]["val_every_steps"], e["a"]["val_every_steps"]) == ((125, 125) if batch == 524288 else (1000, 125))


def test_hand_computed_times():
    """3e8 tokens at batch 524,288: 573 steps, vals at 0, 125, ..., 500 and 573 (6); at 65,536: 4,578 steps, (a) 38
    vals, (b) 6 vals (0, 1000, ..., 4000, 4578)."""
    e = CHK.estimate(60.0, 0.5, 3.1, 524288, 300_000_000)
    assert (e["steps"], e["a"]["vals"], e["b"]["vals"]) == (573, 6, 6)
    assert e["a"]["seconds"] == pytest.approx(60 + 572 * 0.5 + 5 * 3.1) == pytest.approx(361.5)
    e = CHK.estimate(60.0, 0.1, 3.1, 65536, 300_000_000)
    assert (e["steps"], e["a"]["vals"], e["b"]["vals"]) == (4578, 38, 6)
    assert e["b"]["seconds"] == pytest.approx(60 + 4577 * 0.1 + 5 * 3.1)
    assert CHK.estimate(None, 0.1, 3.1, 65536, 300_000_000)["a"]["seconds"] is None


def test_the_check_writes_json_and_markdown_without_val_losses(colab2, capsys):
    put_measured(colab2.drive, "b524k", 1, "complete")
    put_trial(colab2.drive, "b65k", 1, "interrupted")  # nothing on Drive but its record
    put_measured(colab2.drive, "b65k", 2, "complete", retry_of=f"{B65K}_a1")
    (colab2.drive / f"{B65K}_a3").mkdir()  # a start that failed
    out = colab2.tmp / "check"
    assert CHK.main(["--drive", str(colab2.drive), "--out", str(out)]) == 0
    res = json.loads(CHK.latest_json(out).read_text())
    md = CHK.latest_json(out).with_suffix(".md").read_text()
    assert res["pass_criterion"]["all"] is True and res["commit"] == colab2.head
    assert res["estimates"]["b524k"]["trial"] == f"{B524K}_a1" and res["estimates"]["b65k"]["trial"] == f"{B65K}_a2"
    assert [t["run_id"] for t in res["trials"]] == [f"{B524K}_a1", f"{B65K}_a1", f"{B65K}_a2", f"{B65K}_a3"]
    assert res["trials"][3]["status"] == "start_failed" and res["trials"][1]["partial"] is True
    e = res["estimates"]["b524k"]["runs"][0]
    assert e["a"]["minutes"] == pytest.approx((60 + 572 * 0.5 + 5 * 3.1) / 60)
    assert "3.94000" not in md and "val_loss" not in md and "10.82584" not in md
    assert any(abs(v - 3.95) < 1e-9 for _, v in res["trials"][0]["val_losses"])
    assert "both runs: yes" in md and "| 524,288 | exp04-todo2-b524k_a1 | 300,000,000 | 573 | 6, 6.0 |" in md
    assert md in capsys.readouterr().out


def test_the_pass_criterion_needs_both_runs_complete(colab2):
    put_measured(colab2.drive, "b524k", 1, "complete")
    put_measured(colab2.drive, "b65k", 1, "stopped_cap", stop_at=875, console_to=950)
    res = CHK.check(colab2.drive)
    assert res["pass_criterion"]["per_run"]["b524k"]["ok"] is True
    assert res["pass_criterion"]["per_run"]["b65k"]["ok"] is False and res["pass_criterion"]["all"] is False
    est = res["estimates"]["b65k"]
    assert est["partial"] is True and est["status"] == "stopped_cap" and est["step_s"] == pytest.approx(0.5)
    assert "(partial, stopped_cap)" in CHK.markdown(res)


def test_a_nonfinite_val_loss_becomes_null_in_the_json(colab2):
    rec = put_measured(colab2.drive, "b524k", 1, "nonfinite", stop_at=125)
    path = colab2.drive / rec["run_id"] / "logs" / "a.txt"
    path.write_bytes(path.read_bytes().replace(b"val_loss:3.97500", b"val_loss:nan"))
    out = colab2.tmp / "check"
    assert CHK.main(["--drive", str(colab2.drive), "--out", str(out)]) == 0
    res = json.loads(CHK.latest_json(out).read_text())
    assert res["trials"][0]["val_losses"][1] == [125, None] and res["nonfinite_fields"]


def test_the_check_never_replaces_an_earlier_output(colab2, monkeypatch, capsys):
    put_measured(colab2.drive, "b524k", 1, "complete")
    out = colab2.tmp / "check"
    monkeypatch.setattr(CHK, "stamp", lambda: "20261212T180000Z")
    assert CHK.main(["--drive", str(colab2.drive), "--out", str(out)]) == 0
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(first) == ["todo2_timing_20261212T180000Z.json", "todo2_timing_20261212T180000Z.md"]
    assert CHK.main(["--drive", str(colab2.drive), "--out", str(out)]) == 1
    assert "not replaced" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    monkeypatch.setattr(CHK, "stamp", lambda: "20261212T180001Z")
    assert CHK.main(["--drive", str(colab2.drive), "--out", str(out)]) == 0
    assert CHK.latest_json(out).name == "todo2_timing_20261212T180001Z.json" and len(list(out.iterdir())) == 4


# ----------------------------------------------------------------------------- 5. W&B

def test_upload_one_trial(colab2, monkeypatch):
    monkeypatch.delenv("WANDB_DIR", raising=False)
    fake = T1.FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    put_measured(colab2.drive, "b524k", 1, "complete", env=dict(values=dict(PATH="/bin", TORCH_X="1"),
                                                                other_names=["WANDB_API_KEY", "GITHUB_PAT"]),
                 env_probe=dict(gpu_name="NVIDIA A100-SXM4-40GB", env=dict(values=dict(PATH="/bin"),
                                                                          other_names=["MY_TOKEN"])))
    rid = f"{B524K}_a1"
    assert CHK.main(["--drive", str(colab2.drive)]) == 0
    path = colab2.drive / rid / "ledger.json"
    assert UP2.upload(path, CHK.latest_json(colab2.drive / "check")) == 0
    kw = fake.inits[0]
    assert (kw["entity"], kw["project"], kw["group"], kw["id"], kw["name"], kw["job_type"], kw["resume"]) == \
        ("hasegawa01-allegheny-college", "soap-cbs", "exp04-todo2", rid, rid, "timing", "allow")
    cfg = json.dumps(kw["config"])
    assert kw["config"]["env"] == dict(PATH="/bin", TORCH_X="1") and kw["config"]["env_probe"]["env"] == dict(PATH="/bin")
    assert not any(n in cfg for n in SECRET_NAMES) and kw["config"]["batch_size"] == 524288
    steps = [s for s, _ in fake.logged]
    assert steps == sorted(steps) and steps[0] == 0 and steps[-1] == 250 and len(steps) == 251
    rows = dict(fake.logged)
    assert rows[125]["val_loss"] == pytest.approx(3.975) and rows[125]["val_seconds"] == pytest.approx(3.0)
    assert rows[250]["train_time"] == pytest.approx(170.0) and "train_time_console" in rows[7]
    assert fake.summary["status"] == "complete" and fake.summary["step_s"] == pytest.approx(0.5)
    assert fake.summary["compile_s"] == pytest.approx(60.0) and fake.summary["partial"] is False
    assert len(fake.artifacts[0].files) == 3 and os.environ["WANDB_DIR"] == str(K.wandb_dir())
    assert K.read_json(path)["wandb_status"] == "ok"
    assert UP2.upload(path) == 2 and len(fake.inits) == 1


def test_upload_waits_while_a_trial_runs_and_refuses_test_records_in_real_mode(colab2, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", T1.FakeWandb())
    rec = put_measured(colab2.drive, "b524k", 1, "complete", test_mode=True)
    put_trial(colab2.drive, "b65k", 1, "running")
    assert UP2.upload(colab2.drive / rec["run_id"] / "ledger.json") == 2
    shutil.rmtree(colab2.drive / f"{B65K}_a1")
    monkeypatch.delenv("EXP04_TEST")
    assert UP2.upload(colab2.drive / rec["run_id"] / "ledger.json") == 2


# ----------------------------------------------------------------------------- 6. notebook, secrets, TODO1 kept

def test_the_notebook():
    path = EXP / "notebooks" / "todo2_colab.ipynb"
    nb = json.loads(path.read_text())
    text = path.read_text()
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c.get("outputs") == [] for c in nb["cells"] if c["cell_type"] == "code")
    assert "%env" not in text and not re.search(r"import\s+torch|from\s+torch", "\n".join(code))
    for cell in code:
        for line in cell.splitlines():
            if line.startswith("!"):
                assert not re.search(r"&&|;|\||(^|\s)cd\s", line), line
                assert line.startswith("!python -u /content/optim-cbs/") or line.startswith("!python -m pip install")
    assert not re.search(r"ghp_|github_pat_|hf_[A-Za-z0-9]{20}|[0-9a-f]{40}", text)
    assert "GITHUB_TOKEN_OPTIMCBS" in text and "WANDB_API_KEY" in text and "del token" in text and "del env" in text
    joined = "\n".join(code)  # the cells' own text (in the file the quotes are escaped)
    assert 'replace(env["WANDB_API_KEY"], "<key>")' in joined and 'replace(token, "<token>")' in joined
    starts = [c for c in code if "todo2_run.py start" in c]
    assert [re.search(r"--run (\S+)", c)[1] for c in starts] == ["b524k", "b65k"]
    order = ["drive.mount", "GITHUB_TOKEN_OPTIMCBS", "pip install torch==2.14.0", "env_probe.py --expect-a100",
             "fetch_data.py", "start --run b524k", "start --run b65k", "exp04_todo2_check.py", "todo2_upload_wandb.py",
             "flush_and_unmount"]
    pos = [text.index(x) for x in order]
    assert pos == sorted(pos)
    # the note before a group of code cells says what they do and what normal output looks like
    assert nb["cells"][0]["cell_type"] == "markdown"
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and nb["cells"][i - 1]["cell_type"] == "markdown":
            assert "正常なら" in "".join(nb["cells"][i - 1]["source"]) or "STOP_RUN_ID" in "".join(c["source"]) \
                or "CLASSIFY_RUN_ID" in "".join(c["source"])


def test_child_environments_and_records_never_hold_secrets(colab2):
    env = dict(os.environ, **T1.SECRETS, PATH="/bin", TORCHINDUCTOR_CACHE_DIR="/x")
    child = K.child_env(env)
    assert not any(n in child for n in SECRET_NAMES) and child["PATH"] == "/bin"
    rec = K.env_record(env)
    assert no_secret_values(json.dumps(rec)) and rec["values"]["TORCHINDUCTOR_CACHE_DIR"] == "/x"


TODO1_SHA = {
    "experiments/exp04_small_scale_colab/exp04_common.py":
        "5d24ff0c0d75f3d7afe85631cfffb1545e7def1b036b903d854b7a6718d2ee5b",
    "experiments/exp04_small_scale_colab/env_probe.py":
        "c664974e494f6863a2174e53973d84dae8e47a9fb49b8e4518839a59a8922f3d",
    "experiments/exp04_small_scale_colab/fetch_data.py":
        "88a1a63d7ade8f5ddad88c63a972115bfc236dcbafc022fb946fffbdc8476dcd",
    "experiments/exp04_small_scale_colab/session.py":
        "477e207e9e492e15654d8399b93a990016745946cd5377b6415a4b4dcf02b8c6",
    "experiments/exp04_small_scale_colab/todo1_run.py":
        "b08d90534ad9aad421f747cb392af9bb69ba443e4e4b1db2c6be8039faed5d1f",
    "experiments/exp04_small_scale_colab/todo1_ledger.py":
        "31b8150a31fed4b058e90938445efc0f421008dcfff3c007dc282f4e2b3255c7",
    "experiments/exp04_small_scale_colab/exp04_todo1_check.py":
        "cc2188bf95fd332ed3f9ef18903e69d101faa35a1fa7398da445e52efa9e8bd5",
    "experiments/exp04_small_scale_colab/todo1_upload_wandb.py":
        "3c639f8b56eb60e1255cd07cf3387f2fb669d924cfc56d09ff29d5494cd72b51",
    "experiments/exp04_small_scale_colab/notebooks/todo1_colab.ipynb":
        "4f581583fbe139fccce48c2d95feb1829ed38330e561382329b77b82a5eed568",
    "tests/test_exp04_todo1.py": "9717d66ef4a382c4e6cc5475c8c5fd368c013c5bbb8b05a34febbec6a40999c6",
    "scripts/track3_log.py": "87fa54fc79346f7b237f1bc0fe061d7ff5c4c36832eab43c3e4c61773168c7a2",
}


@pytest.mark.parametrize("rel", sorted(TODO1_SHA))
def test_the_todo1_tools_are_unchanged(rel):
    """TODO2 uses them as they are (main bc8a0ab)."""
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == TODO1_SHA[rel]
