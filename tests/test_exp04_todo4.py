"""exp04 TODO4 (todo/todo4.md, revision 1): train_small37_sweep.py's difference from train_small37.py and its arguments;
its training on the CPU (#37 bit for bit by default and with the settings of batch 524,288; the val by tokens; the
microbatch of 32 against 64; the seed and the initial parameters); the runs, their names, times and caps; the plan
(todo4_plan.py: every rule of todo4.md and revision 1, production's round25, Fit and next_k); the tools on a stand-in
Colab (todo4_run.py: start, the supervisor, watch, stop, classify, the session); the check (K*, the knee, the base
run's interval means); the W&B upload; the notebook and the secrets; the TODO1 to TODO3 files and the production
scripts the plan imports, unchanged. CPU only, no GPU, no network.

The training parts are taken from the files as tests/test_exp04_todo2.py takes them (its stand-ins are used:
torch.distributed at world size 1, the @torch.compile line above muon_update dropped, CPU batches, torch.cuda noting
each synchronize()). The Colab machine is a temporary folder (EXP04_TEST=1, EXP04_CONTENT) as in the TODO1 to TODO3
tests; torchrun is a stand-in that writes a log and a console in train_small37_sweep.py's form, with final val losses
from a known curve.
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
import struct
import subprocess
import sys
import time
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.optim import AdamW

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp04_small_scale_colab"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp04_common as K  # noqa: E402
import exp04_todo2_check as CHK2  # noqa: E402
import exp04_todo4_check as CHK  # noqa: E402
import test_exp04_todo1 as T1  # noqa: E402  (its stand-ins and helpers; none of its tests or fixtures)
import test_exp04_todo2 as T2T  # noqa: E402  (its stand-ins for the CPU training; none of its tests or fixtures)
import test_exp04_todo3 as T3T  # noqa: E402  (its stand-ins of the estimate rows; none of its tests or fixtures)
import todo1_ledger as LED  # noqa: E402
import todo2_common as T2  # noqa: E402
import todo4_common as C  # noqa: E402
import todo4_plan as PL  # noqa: E402
import todo4_run as R4  # noqa: E402
import todo4_upload_wandb as UP  # noqa: E402
import track3_sweep_plan as SP  # noqa: E402

PY = sys.executable
ORIG = T2T.ORIG
SMALL = EXP / "train_small37.py"
COPY = EXP / "train_small37_sweep.py"
REF = 524288
TARGET = 3.89389
SECRET_NAMES = T2T.SECRET_NAMES
FAKE_DIST = T2T.FAKE_DIST
V, DIM, LAYERS, SEQ, MBS, B_TINY = T2T.V, T2T.DIM, T2T.LAYERS, T2T.SEQ, T2T.MBS, T2T.B_TINY
NEW_FILES = ("train_small37_sweep.py", "todo4_common.py", "todo4_plan.py", "todo4_run.py", "exp04_todo4_check.py",
             "todo4_upload_wandb.py", "todo4_bstar.py", "todo4_figure.py", "notebooks/todo4_colab.ipynb")


# ----------------------------------------------------------------------------- 0. files kept as they are

KEPT_SHA = {
    # TODO1 to TODO3: their tools, notebooks and tests (the request: they are not changed; importing them is allowed)
    "experiments/exp04_small_scale_colab/exp04_common.py":
        "5d24ff0c0d75f3d7afe85631cfffb1545e7def1b036b903d854b7a6718d2ee5b",
    "experiments/exp04_small_scale_colab/todo1_ledger.py":
        "31b8150a31fed4b058e90938445efc0f421008dcfff3c007dc282f4e2b3255c7",
    "experiments/exp04_small_scale_colab/todo1_run.py":
        "b08d90534ad9aad421f747cb392af9bb69ba443e4e4b1db2c6be8039faed5d1f",
    "experiments/exp04_small_scale_colab/env_probe.py":
        "c664974e494f6863a2174e53973d84dae8e47a9fb49b8e4518839a59a8922f3d",
    "experiments/exp04_small_scale_colab/fetch_data.py":
        "88a1a63d7ade8f5ddad88c63a972115bfc236dcbafc022fb946fffbdc8476dcd",
    "experiments/exp04_small_scale_colab/notebooks/todo1_colab.ipynb":
        "4f581583fbe139fccce48c2d95feb1829ed38330e561382329b77b82a5eed568",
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
    "experiments/exp04_small_scale_colab/train_small37_cbs.py":
        "1d142b9f9d20a6c2a94c9e9f25341d49cf26bc582824e57e9414a70100258dda",
    "experiments/exp04_small_scale_colab/exp04_cbs.py":
        "f21517c2d75ccb076101df084927c0838d1feebd72228c6d04b8b3aedd9d4d47",
    "experiments/exp04_small_scale_colab/todo3_common.py":
        "eb61f3d0390488a30526a67e2eb43402cfc59c6997afeb08a36ee20cdcd607b9",
    "experiments/exp04_small_scale_colab/todo3_run.py":
        "c1ffc8e0ee5bb17c35173cefc47659b933b0475375c0b43b0b8621cd75130da0",
    "experiments/exp04_small_scale_colab/exp04_todo3_check.py":
        "32b37c885483f9a0657180d24590e7ce1eea3a59f49353d8637f818f25806229",
    "experiments/exp04_small_scale_colab/todo3_upload_wandb.py":
        "4227bc555c4293bd9f9633a75ade1f1a3f5fc5a3df701549224f2cf3a12eb87a",
    "experiments/exp04_small_scale_colab/notebooks/todo3_colab.ipynb":
        "a1c8975aaf52428f0032191967876e44803097ab55c39ebba5742cb12bc8e7f6",
    "tests/test_exp04_todo1.py": "9717d66ef4a382c4e6cc5475c8c5fd368c013c5bbb8b05a34febbec6a40999c6",
    "tests/test_exp04_todo2.py": "4f9e99e6d567364385ef9517924acab79e2ea28556051b97b988bad5b709612b",
    "tests/test_exp04_todo3.py": "37d6fcb66c7d87f40b66fb64cfbffcb273cbd2757f4597f2a3ae868ee1e047c3",
    # production's sequential rules and the readers the tools import (scripts/: not changed)
    "scripts/track3_sweep_plan.py": "0e23ca51c4597a9c7b2535f15819670d99adbe23362da36a01336d812a203481",
    "scripts/track3_sweep_ledger.py": "f8c3e5070c1a004be90a8e0d519550e8bdbb229a62e83f90168b078e00b7fae4",
    "scripts/track3_ledger.py": "43dd69090f267d58bc11084fa36ec72fd0a1ca3c02068aaf933675f47cbc58fc",
    "scripts/track3_log.py": "87fa54fc79346f7b237f1bc0fe061d7ff5c4c36832eab43c3e4c61773168c7a2",
    # #37 itself
    "third_party/modded_nanogpt/track3_37_muonh.py": "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403",
}


@pytest.mark.parametrize("rel", sorted(KEPT_SHA))
def test_the_earlier_files_and_the_production_scripts_are_unchanged(rel):
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == KEPT_SHA[rel]


def test_the_plan_imports_production_s_rules():
    assert Path(PL.SP.__file__).resolve() == REPO / "scripts" / "track3_sweep_plan.py"
    assert PL.SP is SP and R4.SP is SP
    # todo4.md's own values, not production's (whose module defaults are exp03's)
    assert (C.TARGET_TEXT, C.SIGMA, C.Z, C.MARGIN, C.MARGIN2, C.STEP, C.MAX_NEW) == \
        ("3.89389", 0.0013, 1.96, Decimal("0.005"), Decimal("0.010"), 25, 4)
    assert SP.STEP == C.STEP and SP.BETA_B_RANGE == (Fraction(1, 3), 3)


# ----------------------------------------------------------------------------- 1. train_small37_sweep.py

def hunks(a, b):
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append(((i1 + 1, i2) if i2 > i1 else (i1, None), a[i1:i2], b[j1:j2]))
    return out


# (train_small37.py line the added lines follow, or the lines replaced; removed; added)
DIFF = [
    ((22, None),
     [],
     ['import hashlib', 'import json', 'import math', 'from fractions import Fraction']),
    ((37, 39),
     ['    """The model, batch and run length of an exp04 run; the defaults give #37\'s run. train_steps is the '
      "schedule's",
      "    tokens over the batch, and a run with stop_step ends right after its val there (exp04 todo2.md). #37's "
      'optional',
      '    last argument num_trials is kept."""'],
     ['    """The model, batch, run length, val interval, microbatch, settings rule and seed of an exp04 run; the '
      'defaults',
      "    give #37's run. train_steps is the schedule's tokens over the batch. #37's optional last argument "
      'num_trials is',
      '    kept (exp04 todo4.md)."""']),
    ((45, 45),
     ['    ap.add_argument("--stop-step", type=int, default=None)'],
     ['    ap.add_argument("--val-every-tokens", type=int, default=None, help="default: #37\'s every 125 steps")',
      '    ap.add_argument("--microbatch", type=int, choices=(64, 32), default=64, help="training sequences")',
      '    ap.add_argument("--batch-rule", choices=("none", "todo4"), default="none")',
      '    ap.add_argument("--seed", type=int, default=None, help="default: no seed is set, as #37")']),
    ((51, 53),
     ["    # one GPU: the batch must be whole microbatches of 64 x 1024 tokens (#37's mbs), checked before the "
      'compile',
      '    if args.batch_size % (64 * 1024):',
      '        ap.error(f"--batch-size {args.batch_size} is not a multiple of 64 x 1024 tokens")'],
     ['    if args.val_every_tokens is not None and args.val_every_tokens <= 0:',
      '        ap.error("--val-every-tokens must be positive")',
      '    if args.seed is not None and args.seed < 0:',
      '        ap.error("--seed must not be negative")',
      '    # one GPU: the batch must be whole microbatches of 1024-token sequences, checked before the compile',
      '    if args.batch_size % (args.microbatch * 1024):',
      '        ap.error(f"--batch-size {args.batch_size} is not a multiple of {args.microbatch} x 1024 tokens")']),
    ((57, 59),
     ['    # a val step of #37 (every 125 steps), so that the run ends on a val line',
      '    if args.stop_step is not None and not (0 < args.stop_step <= args.train_steps and args.stop_step % 125 '
      '== 0):',
      '        ap.error(f"--stop-step {args.stop_step} is not a positive multiple of 125 at most '
      '{args.train_steps}")'],
     []),
    ((60, None),
     [],
     ['',
      '',
      'def val_step(step, batch_size, val_every_tokens):',
      '    """Whether #37\'s loop runs a val before training step `step` (the last step\'s val is the loop\'s own): '
      'every 125',
      '    steps as #37 without val_every_tokens; with it, step 0 and the first step at which the tokens trained '
      'reach each',
      '    multiple of it (exp04 todo4.md revision 1, item 6)."""',
      '    if val_every_tokens is None:',
      '        return step % 125 == 0',
      '    return step == 0 or step * batch_size // val_every_tokens > (step - 1) * batch_size // val_every_tokens',
      '',
      '',
      "REF_BATCH = 8 * 64 * 1024  # #37's batch: kappa = 1",
      '',
      '',
      'def batch_hparams(batch_size, rule):',
      '    """The optimizers\' settings: #37\'s (rule none), or exp04 todo4.md\'s rule from #37\'s at kappa = batch '
      '/ 524,288',
      "    (rule todo4): MuonH lr 0.018 sqrt(kappa), the AdamW lrs #37's x sqrt(kappa), AdamW beta2 0.95^kappa; "
      "beta1, MuonH's",
      "    mu and the rest stay #37's. At kappa = 1 the rule gives #37's values exactly (sqrt(1) and x^1 are "
      'exact)."""',
      '    hp = dict(muon_lr=0.018, adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195, '
      'adam_beta1=0.8,',
      '              adam_beta2=0.95)',
      '    if rule == "todo4":',
      '        kappa = batch_size / REF_BATCH',
      '        root = math.sqrt(kappa)',
      '        hp.update(muon_lr=0.018 * root, adam_lr_embed=0.910 * root, adam_lr_head=0.0064 * root,',
      '                  adam_lr_scalar=0.0195 * root, adam_beta2=0.95 ** kappa)',
      '    return hp',
      '',
      '',
      'def params_sha256(model):',
      '    """SHA-256 of every parameter\'s name, dtype, shape and bytes, in the order of named_parameters."""',
      '    h = hashlib.sha256()',
      '    for name, p in model.named_parameters():',
      '        t = p.detach().cpu().contiguous()',
      '        h.update(f"{name}:{t.dtype}:{tuple(t.shape)}\\n".encode())',
      '        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())',
      '    return h.hexdigest()']),
    ((304, 304),
     ['       + f" schedule_tokens:{args.schedule_tokens} train_steps:{args.train_steps} '
      'stop_step:{args.stop_step}")'],
     ['       + f" schedule_tokens:{args.schedule_tokens} train_steps:{args.train_steps} stop_step:None")']),
    ((309, None),
     [],
     ["train_mbs = args.microbatch  # exp04 TODO4: the training's microbatch; the val keeps #37's 64",
      'hp = batch_hparams(batch_size, args.batch_rule)']),
    ((326, None),
     [],
     ['',
      '    # exp04 TODO4: an explicit seed (todo4.md "seed") right before #37\'s init, which sets every parameter',
      '    if args.seed is not None:',
      '        torch.manual_seed(args.seed)',
      '        torch.cuda.manual_seed_all(args.seed)']),
    ((360, 364),
     ['    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.910),',
      '                        dict(params=[model.proj.weight], lr=0.0064),',
      '                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.0195)],',
      '                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)',
      '    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=0.018)'],
     ['    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=hp["adam_lr_embed"]),',
      '                        dict(params=[model.proj.weight], lr=hp["adam_lr_head"]),',
      '                        dict(params=[p for p in model.parameters() if p.ndim < 2], '
      'lr=hp["adam_lr_scalar"])],',
      '                       betas=(hp["adam_beta1"], hp["adam_beta2"]), eps=1e-10, weight_decay=0.001, '
      'fused=True)',
      '    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp["muon_lr"])']),
    ((374, None),
     [],
     ['    # exp04 TODO4: the settings the optimizers hold (todo4.md "batchごとの設定")',
      '    print0("todo4_hparams: " + json.dumps(dict(',
      '        batch_rule=args.batch_rule, kappa=str(Fraction(batch_size, REF_BATCH)), microbatch=train_mbs,',
      '        val_microbatch=mbs, val_every_tokens=args.val_every_tokens, seed=args.seed,',
      '        adamw=[dict(lr=g["initial_lr"], betas=list(g["betas"]), eps=g["eps"], '
      'weight_decay=g["weight_decay"],',
      '                    cooldown_frac=g["cooldown_frac"]) for g in optimizer1.param_groups],',
      '        muonh=[dict(lr=g["initial_lr"], mu=g["mu"], cooldown_frac=g["cooldown_frac"])',
      '               for g in optimizer2.param_groups]), sort_keys=True), console=True)']),
    ((397, None),
     [],
     ['    # exp04 TODO4: the initial parameters (todo4.md "seed"), before the clock starts',
      '    print0(f"todo4_init: seed:{args.seed} params_sha256:{params_sha256(model)}", console=True)']),
    ((406, 406),
     ['        if step == train_steps or step % 125 == 0:'],
     ['        if step == train_steps or val_step(step, batch_size, args.val_every_tokens):']),
    ((435, 435),
     ['        if step == train_steps or step == args.stop_step:'],
     ['        if step == train_steps:']),
    ((441, 443),
     ['        assert len(inputs) % mbs == 0',
      '        for i in range(len(inputs) // mbs):',
      '            model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()'],
     ['        assert len(inputs) % train_mbs == 0',
      '        for i in range(len(inputs) // train_mbs):',
      '            model(inputs[i*train_mbs:(i+1)*train_mbs], targets[i*train_mbs:(i+1)*train_mbs]).backward()']),
]


def test_37_and_train_small37_are_unchanged():
    assert hashlib.sha256(ORIG.read_bytes()).hexdigest() == T2T.SHA_37


def test_the_copy_differs_from_train_small37_only_by_todo4_s_changes():
    """The arguments (val by tokens, microbatch, batch rule, seed; no stop step), the settings rule, the checksum, the
    seed right before #37's init, the optimizers' settings from the rule, the two todo4 lines, the val rule and the
    training microbatch; nothing else."""
    got = hunks(SMALL.read_text().splitlines(), COPY.read_text().splitlines())
    assert got == DIFF


def copy_functions():
    """parse_args, val_step, REF_BATCH, batch_hparams and params_sha256 of the copy."""
    ns = dict(argparse=argparse, hashlib=hashlib, math=math, torch=torch)
    exec(T2T.between(COPY, "def parse_args(argv):", "\nargs = parse_args(sys.argv[1:])"), ns)
    return ns


FN = copy_functions()


def test_parse_args_defaults_are_37s_run():
    a = FN["parse_args"]([])
    assert (a.num_layers, a.model_dim, a.batch_size, a.schedule_tokens, a.train_steps, a.val_every_tokens,
            a.microbatch, a.batch_rule, a.seed, a.num_trials) == \
        (12, 768, 524288, 3250 * 524288, 3250, None, 64, "none", None, None)


@pytest.mark.parametrize("run", [C.Run(32768, 3375, 1), C.Run(65536, 5525, 1), C.Run(REF, 763, 2),
                                 C.Run(1048576, 1125, 2), C.Run(131072, 9150, 1)])
def test_parse_args_of_a_todo4_run(run):
    a = FN["parse_args"](run.train_args())
    assert (a.num_layers, a.model_dim, a.batch_size, a.schedule_tokens, a.train_steps, a.val_every_tokens,
            a.microbatch, a.batch_rule, a.seed) == \
        (8, 384, run.batch, run.K * run.batch, run.K, 65_536_000, 32 if run.batch == 32768 else 64, "todo4", run.seed)


@pytest.mark.parametrize("argv", [["--microbatch", "16"], ["--seed", "-1"], ["--val-every-tokens", "0"],
                                  ["--batch-size", "32768"], ["--batch-size", "65536", "--schedule-tokens", "100000"],
                                  ["--batch-rule", "sqrt"], ["--stop-step", "125"], ["--model-dim", "0"]])
def test_parse_args_stops_on_a_wrong_argument(argv, capsys):
    with pytest.raises(SystemExit):
        FN["parse_args"](argv)
    capsys.readouterr()


def test_batch_32768_needs_microbatch_32():
    a = FN["parse_args"](["--batch-size", "32768", "--schedule-tokens", str(32768 * 100), "--microbatch", "32"])
    assert (a.batch_size, a.microbatch, a.train_steps) == (32768, 32, 100)


def brute_vals(batch, K_steps):
    """Step 0, step K, and for each multiple of 65,536,000 below K x batch the first step whose tokens reach it."""
    out, m = {0, K_steps}, 1
    while m * 65_536_000 < K_steps * batch:
        out.add(next(t for t in range(K_steps + 1) if t * batch >= m * 65_536_000))
        m += 1
    return sorted(out)


@pytest.mark.parametrize("batch", C.BATCHES)
@pytest.mark.parametrize("which", ["small", "kmax"])
def test_the_val_rule_of_the_copy_is_the_runs_val_steps(batch, which):
    """Revision 1 item 6, through the copy's own val_step and by brute force: step 0, the first step at which the
    tokens trained reach each multiple of 65,536,000, and step K."""
    K_steps = C.k_max(batch) if which == "kmax" else 775
    by_copy = [s for s in range(K_steps + 1) if s == K_steps or FN["val_step"](s, batch, 65_536_000)]
    assert by_copy == C.Run(batch, K_steps, 1).val_steps() == brute_vals(batch, K_steps)


def test_the_val_steps_of_batch_524288_are_37s():
    """At 524,288, 65,536,000 tokens are exactly 125 steps: the sigma run has the base run's val steps."""
    assert C.Run(REF, 763, 2).val_steps() == [0, 125, 250, 375, 500, 625, 750, 763]
    assert [s for s in range(3251) if FN["val_step"](s, REF, None)] == list(range(0, 3251, 125))


def test_the_settings_rule():
    bh = FN["batch_hparams"]
    literal = dict(muon_lr=0.018, adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195, adam_beta1=0.8,
                   adam_beta2=0.95)
    # #37's numbers are these (its optimizer lines), and kappa = 1 gives them exactly
    src = ORIG.read_text()
    for text in ("lr=0.910)", "lr=0.0064)", "lr=0.0195)]", "betas=(0.8, 0.95)", "lr=0.018)"):
        assert text in src, text
    assert bh(REF, "none") == bh(REF, "todo4") == bh(65536, "none") == literal
    assert FN["REF_BATCH"] == C.REF_BATCH == REF
    for b in C.BATCHES:
        hp = bh(b, "todo4")
        assert hp == C.batch_hparams(b)  # the tools' copy of the rule is the training's, exactly
        k = b / REF
        assert hp["muon_lr"] == pytest.approx(0.018 * math.sqrt(k), rel=1e-15)
        assert hp["adam_lr_embed"] == pytest.approx(0.910 * math.sqrt(k), rel=1e-15)
        assert hp["adam_lr_head"] == pytest.approx(0.0064 * math.sqrt(k), rel=1e-15)
        assert hp["adam_lr_scalar"] == pytest.approx(0.0195 * math.sqrt(k), rel=1e-15)
        assert hp["adam_beta2"] == pytest.approx(0.95 ** k, rel=1e-15) and hp["adam_beta1"] == 0.8
    assert bh(65536, "todo4")["muon_lr"] == pytest.approx(0.018 / math.sqrt(8))
    assert bh(1048576, "todo4")["adam_beta2"] == pytest.approx(0.9025)


# ----------------------------------------------------------------------------- 2. training on the CPU

SECTIONS4 = dict(seed=("    # exp04 TODO4: an explicit seed", "    # initialize model parameters."), **T2T.SECTIONS)


class Torch4:
    """torch, with torch.cuda replaced: synchronize() and the CUDA seed are noted in the events."""

    def __init__(self, events):
        self.cuda = SimpleNamespace(synchronize=lambda: events.append(("sync", None)),
                                    max_memory_allocated=lambda: 4242,
                                    manual_seed_all=lambda s: events.append(("cuda_seed", s)))

    def __getattr__(self, name):
        return getattr(torch, name)


def run4(K_steps=0, *, seed=None, rule="none", rule_batch=REF, val_every=None, train_mbs=MBS, val_mbs=MBS,
         torch_seed=0, batch_size=B_TINY, sections=("seed", "init", "opt", "sched", "loop")):
    """The copy's seed, init, optimizers, schedule and training loop for a 2-layer model on the CPU; the model is
    made after torch.manual_seed(torch_seed), as tests/test_exp04_todo2.run_section makes #37's."""
    torch.manual_seed(torch_seed)
    model = T2T.architecture(COPY)["GPT"](vocab_size=V, num_layers=LAYERS, model_dim=DIM)
    optim = dict(torch=torch, Tensor=Tensor, dist=FAKE_DIST)
    src = T2T.between(COPY, "def zeropower_via_newtonschulz5",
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
            snaps[int(m[1])] = [p.detach().clone() for p in model.parameters()]
    ns = dict(model=model, torch=Torch4(events), time=time, dist=FAKE_DIST, AdamW=AdamW, MuonH=optim["MuonH"],
              train_steps=K_steps, batch_size=batch_size, mbs=val_mbs, train_mbs=train_mbs, val_tokens=4 * SEQ,
              print0=print0, val_inputs=val[:-1].to(torch.int32).view(-1, SEQ), val_targets=val[1:].view(-1, SEQ),
              distributed_data_generator=lambda pattern, bs: T2T.batches(),
              args=SimpleNamespace(seed=seed, batch_rule=rule, val_every_tokens=val_every),
              hp=FN["batch_hparams"](rule_batch, rule), json=json, Fraction=Fraction, REF_BATCH=FN["REF_BATCH"],
              params_sha256=FN["params_sha256"], val_step=FN["val_step"])
    for name in sections:
        exec(compile(T2T.between(COPY, *SECTIONS4[name]), str(COPY), "exec"), ns)
    final = ([p.detach().clone() for p in model.parameters()],
             [copy.deepcopy(o.state_dict()) for o in ns.get("optimizers", [])])
    return SimpleNamespace(events=events, snaps=snaps, final=final, rng=torch.get_rng_state(), model=model,
                           text="".join(s + "\n" for k, s in events if k == "print").encode())


def test_the_copy_trains_as_37_bit_for_bit_by_default():
    """No seed, rule none, the val every 125 steps: #37's parameters, optimizer state, val losses and random state."""
    orig, new = T2T.run_section(ORIG, 130), run4(130)
    assert T2T.same(orig.final, new.final) and torch.equal(orig.rng, new.rng)
    assert T2T.same(orig.snaps[125][0], new.snaps[125])
    assert T2T.val_losses(orig.events) == T2T.val_losses(new.events)
    assert [s for s, _, _ in T2T.val_losses(new.events)] == ["0", "125", "130"]
    assert not any(k == "cuda_seed" for k, _ in new.events)


def test_the_settings_of_batch_524288_train_as_37_bit_for_bit():
    """The rule todo4 at kappa = 1 (the settings of the sigma run and of batch 524,288): #37 bit for bit."""
    orig, new = T2T.run_section(ORIG, 60), run4(60, rule="todo4", rule_batch=REF)
    assert T2T.same(orig.final, new.final) and torch.equal(orig.rng, new.rng)
    assert T2T.val_losses(orig.events) == T2T.val_losses(new.events)
    hp = C.hparams_line(new.text)
    assert hp["kappa"] == str(Fraction(B_TINY, REF)) and hp["batch_rule"] == "todo4"
    assert [g["lr"] for g in hp["adamw"]] == [0.910, 0.0064, 0.0195] and hp["muonh"][0]["lr"] == 0.018
    assert {tuple(g["betas"]) for g in hp["adamw"]} == {(0.8, 0.95)}


def test_the_val_by_tokens_changes_only_when_the_val_runs():
    """A val every 20 batches of a 50-step run: vals at 0, 20, 40, 50, and #37's training (the val changes no
    state)."""
    orig, new = T2T.run_section(ORIG, 50), run4(50, val_every=20 * B_TINY)
    assert T2T.same(orig.final, new.final) and torch.equal(orig.rng, new.rng)
    vals = T2T.val_losses(new.events)
    assert [s for s, _, _ in vals] == ["0", "20", "40", "50"]
    assert [v for v in vals if v[0] in ("0", "50")] == T2T.val_losses(orig.events)


def test_another_batch_s_settings_change_the_training():
    a, b = run4(20, rule="todo4", rule_batch=REF), run4(20, rule="todo4", rule_batch=65536)
    assert not T2T.same(a.final[0], b.final[0])
    hp = C.hparams_line(b.text)
    assert hp["muonh"][0]["lr"] == C.batch_hparams(65536)["muon_lr"]


STEP_SRC = T2T.between(COPY, "        assert len(inputs) % train_mbs == 0",
                       "        for name, p in model.named_parameters():")


def grads(train_mbs, double=False, mean=False):
    """The gradients of one batch of 4 sequences by the copy's own training microbatch loop."""
    torch.manual_seed(0)
    model = T2T.architecture(COPY)["GPT"](vocab_size=V, num_layers=LAYERS, model_dim=DIM)
    if double:
        model = model.double()
    inputs, targets = next(T2T.batches(5))
    m = model
    if mean:  # the bug the test must catch: a mean over each microbatch instead of #37's sum
        def m(x, y):
            return model(x, y) / y.numel()
    exec(STEP_SRC, dict(model=m, inputs=inputs, targets=targets, train_mbs=train_mbs))
    return {n: p.grad.double().clone() for n, p in model.named_parameters()}


def rel_diffs(a, b):
    return {n: ((a[n] - b[n]).norm() / b[n].norm()).item() for n in a if b[n].norm() > 0}


# The microbatch of 32 sequences (batch 32,768) against 64. #37's loss is a sum over the tokens (reduction="sum")
# and the gradients add up over the microbatches, so the two give the same gradient in exact arithmetic: checked in
# float64 to 1e-12 (measured 2.8e-16). In the native dtypes the embedding is bf16 and the whole forward runs in bf16
# (Linear casts its weight to the input's dtype), so the summation order of a different microbatch moves each
# gradient by rounding only; the bound is 2^-6 per tensor (relative Frobenius norm): 4 x bf16's unit roundoff 2^-8,
# and about the native forward's own distance from float64 on this model (measured at most 1.5e-2). Measured: at
# most 2.7e-3. A mean instead of the sum, or a lost microbatch, moves the gradient by about 100% (measured 1.0).
MB_EXACT, MB_NATIVE = 1e-12, 2.0 ** -6


def test_microbatch_32_and_64_give_the_same_gradient():
    exact = rel_diffs(grads(2, double=True), grads(4, double=True))
    assert len(exact) == sum(1 for _ in T2T.architecture(COPY)["GPT"](V, LAYERS, DIM).parameters())  # none is 0
    assert max(exact.values()) < MB_EXACT
    native = rel_diffs(grads(2), grads(4))
    assert max(native.values()) < MB_NATIVE
    # the bound would catch a mean over each microbatch
    assert min(rel_diffs(grads(2, mean=True), grads(4)).values()) > 0.5


def test_a_seed_alone_sets_the_initial_parameters():
    """The seed is set right before #37's init, which sets every parameter: the random draws before it (the model's
    own construction) do not matter; another seed gives other parameters; no seed is #37's init."""
    def sha(**kw):
        r = run4(sections=("seed", "init"), **kw)
        return FN["params_sha256"](r.model), r
    a, ra = sha(seed=1, torch_seed=0)
    b, _ = sha(seed=1, torch_seed=5)
    c, _ = sha(seed=2, torch_seed=0)
    assert a == b != c
    assert ("cuda_seed", 1) in ra.events
    none, _ = sha(seed=None, torch_seed=0)
    torch.manual_seed(0)
    model = T2T.architecture(ORIG)["GPT"](vocab_size=V, num_layers=LAYERS, model_dim=DIM)
    exec(compile(T2T.between(ORIG, *T2T.SECTIONS["init"]), str(ORIG), "exec"), dict(model=model, torch=torch))
    assert none == FN["params_sha256"](model) != a


INIT_SCRIPT = r'''import argparse, hashlib, math, sys, textwrap
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import Tensor, nn
import torch.nn.functional as F
text = Path(sys.argv[1]).read_text()
def between(start, end):
    i = text.index(start)
    return textwrap.dedent(text[i:text.index(end, i)])
ns = dict(torch=torch, nn=nn, F=F, Tensor=Tensor)
exec(between("class RMSNorm", "########################################\n#              Optimizer"), ns)
fn = dict(argparse=argparse, hashlib=hashlib, math=math, torch=torch)
exec(between("def parse_args(argv):", "\nargs = parse_args(sys.argv[1:])"), fn)
model = ns["GPT"](vocab_size=64, num_layers=2, model_dim=128)
seed = None if sys.argv[2] == "none" else int(sys.argv[2])
exec(between("    # exp04 TODO4: an explicit seed", "    # initialize model parameters."),
     dict(torch=torch, args=SimpleNamespace(seed=seed)))
exec(between("    # initialize model parameters.", "    # create the optimizer(s)"), dict(model=model, torch=torch))
print(torch.initial_seed(), fn["params_sha256"](model))
'''


def test_without_a_seed_two_processes_start_from_different_parameters_and_with_one_from_the_same(tmp_path):
    """Two separate CPU processes each, the copy's seed section and #37's init. Without a seed they start from
    different parameters: torch 2.14 starts the default generator from a different seed in every process
    (torch.initial_seed() differs), as exp03 saw on the GPU (job 49822575). With --seed 1 both start from the same
    parameters, which are also the ones this process makes with seed 1."""
    script = tmp_path / "init.py"
    script.write_text(INIT_SCRIPT)

    def two(seed):
        outs = [subprocess.run([PY, str(script), str(COPY), seed], capture_output=True, text=True, timeout=300,
                               env=T1.base_env()) for _ in range(2)]
        assert all(o.returncode == 0 for o in outs), [o.stderr for o in outs]
        return [o.stdout.split() for o in outs]
    (seed_a, sha_a), (seed_b, sha_b) = two("none")
    assert seed_a != seed_b and sha_a != sha_b
    (_, sha_1), (_, sha_2) = two("1")
    assert sha_1 == sha_2 == FN["params_sha256"](run4(sections=("seed", "init"), seed=1).model)
    assert re.fullmatch(r"[0-9a-f]{64}", sha_1) and sha_1 not in (sha_a, sha_b)


def test_the_todo4_lines_are_read_by_the_tools():
    """todo4_init and todo4_hparams as the copy prints them: read by todo4_common, and not malformed exp04 lines for
    TODO2's reader."""
    r = run4(3, seed=7)
    init = C.init_line(r.text)
    assert init == dict(seed="7", params_sha256=FN["params_sha256"](run4(sections=("seed", "init"), seed=7).model))
    timing = T2.read_timing(r.text)
    assert timing["malformed"] == [] and [v["step"] for v in timing["vals"]] == [0, 3]
    assert r.text.decode().count("todo4_init: ") == 1 and r.text.decode().count("todo4_hparams: ") == 1
    order = [s.split(":")[0] for k, s in r.events if k == "print" and s.startswith("todo4_")]
    assert order == ["todo4_hparams", "todo4_init"]


@pytest.mark.parametrize("run", [C.Run(b, 100, s) for b in C.BATCHES for s in (1, 2)] + [C.Run(REF, 763, 2)])
def test_the_settings_line_of_each_batch_is_the_tools_expectation(run):
    """The copy's todo4_hparams line for a run's arguments (its batch, microbatch, val interval, seed) is what
    todo4_common expects of that run; the record's check compares the two."""
    r = run4(sections=("seed", "init", "opt"), seed=run.seed, rule="todo4", rule_batch=run.batch,
             val_every=C.VAL_EVERY_TOKENS, train_mbs=run.microbatch, val_mbs=64, batch_size=run.batch)
    assert C.hparams_line(r.text) == C.expected_hparams_line(run)
    assert C.settings_hash(run) == K.sha256_bytes(json.dumps(C.hparams_line(r.text), sort_keys=True).encode())


# ----------------------------------------------------------------------------- 3. runs, names, times

def test_k_max():
    assert {b: C.k_max(b) for b in C.BATCHES} == {32768: 36600, 65536: 18300, 131072: 9150, 262144: 4575,
                                                  524288: 2275, 1048576: 1125}
    assert all(C.k_max(b) * b <= 1_200_000_000 < (C.k_max(b) + 25) * b for b in C.BATCHES)


def test_names_roles_and_arguments():
    sig = C.Run(REF, 763, 2)
    assert (sig.role, sig.name, C.run_id(sig, 1)) == ("sigma", "b524288_k763_s2", "exp04-todo4-b524288_k763_s2_a1")
    assert C.Run(REF, 675, 1).role == "sweep" and C.Run(65536, 1925, 2).role == "seedrep"
    assert C.parse_run_id("exp04-todo4-b65536_k5525_s1_a3") == (C.Run(65536, 5525, 1), 3)
    for bad in ("exp04-todo4-b65536_k5525_s1", "exp04-todo4-b65536_k5525_s1_a0", "exp04-todo4-b065536_k5525_s1_a1",
                "exp04-todo4-b65536_k5525_s0_a1", "exp04-todo3-base_a1", "", None):
        assert C.parse_run_id(bad) is None, bad
    assert [C.Run(b, 100, 1).microbatch for b in C.BATCHES] == [32, 64, 64, 64, 64, 64]
    assert C.Run(32768, 3375, 1).train_args() == [
        "--num-layers", "8", "--model-dim", "384", "--batch-size", "32768", "--schedule-tokens", str(3375 * 32768),
        "--val-every-tokens", "65536000", "--microbatch", "32", "--batch-rule", "todo4", "--seed", "1"]
    assert len(C.run_id(C.Run(1048576, 36600, 2), 99)) <= UP.MAX_ID


def test_the_problems_of_a_run():
    assert C.Run(REF, 763, 2).problems() == []  # the sigma run: K = 763 is the base run's, not a multiple of 25
    assert C.Run(REF, 763, 1).problems() and C.Run(65536, 110, 1).problems() and C.Run(65536, 18325, 1).problems()
    assert C.Run(100000, 100, 1).problems() and C.Run(65536, 100, 3).problems()
    assert C.Run(65536, 18300, 1).problems() == [] and C.Run(32768, 25, 2).problems() == []


def test_hand_computed_estimates_and_caps():
    """todo4.md "止める規則とやり直し": cap = max(2 x estimate, 1 h); the estimate from TODO2's values (90 s
    compile, 988.3 ms and 168.0 ms per step, a line through them, the first val 31.3 s, the others 6.7 s)."""
    assert C.step_ms(REF) == pytest.approx(988.3) and C.step_ms(65536) == pytest.approx(168.0)
    assert C.step_ms(131072) == pytest.approx(168.0 + 65536 * 820.3 / 458752)
    sig = C.Run(REF, 763, 2)
    assert sig.estimate_s() == pytest.approx(90 + 763 * 0.9883 + 31.3 + 7 * 6.7)
    assert sig.cap_s() == 3600
    big = C.Run(65536, 18300, 1)  # 1000 steps per 65,536,000 tokens: vals at 0, 1000, ..., 18000, 18300
    assert len(big.val_steps()) == 20
    assert big.estimate_s() == pytest.approx(90 + 18300 * 0.168 + 31.3 + 19 * 6.7)
    assert big.cap_s() == pytest.approx(2 * big.estimate_s())


# ----------------------------------------------------------------------------- 4. the plan

BASE_PT = dict(batch=REF, K=763, seed=None, role="base", run_id=C.BASE_RUN_ID, L_text="3.88389", new=False)


def entry(batch, K_steps, seed, L=None, state="complete", status=None, attempt=1):
    """(Run, read_runs' entry) of one run."""
    run = C.Run(batch, K_steps, seed)
    rid = C.run_id(run, attempt)
    status = status or dict(complete="complete", running="running", retry="interrupted", failed="oom")[state]
    return run, dict(run=run, run_id=rid, status=status, L_text=L if state == "complete" else None, record={},
                     state=state, trials=[rid])


SIGMA = entry(REF, 763, 2, "3.88519")
B675 = entry(REF, 675, 1, "3.89614")  # with the base run: both sides, K*(524,288) = 690.37, beta_1 = -0.09996


def plan(*entries):
    return PL.compute(BASE_PT, dict(entries))


def curve(b, K_steps, seed, bc, beta=0.1):
    """A known curve: K*(b) = S_min (1 + bc / b), with K*(524,288) = 763 / e^0.1 (the base run is 0.01 below the
    target); L = 3.89389 - beta ln(K / K*(b)), seed 2 runs 0.0013 higher."""
    kstar = (763 / math.exp(0.1)) / (1 + bc / REF) * (1 + bc / b)
    return f"{TARGET - beta * math.log(K_steps / kstar) + (0.0013 if seed == 2 else 0):.5f}"


def simulate(bc, beta=0.1, outcome=None, limit=60):
    """Run the plan to its end on the known curve: (the runs in order, the last plan, the runs' view)."""
    runs, seq = {}, []
    for _ in range(limit):
        res = PL.compute(BASE_PT, runs)
        if res["state"] != "next":
            return seq, res, runs
        q = res["next"][0]
        st = (outcome or {}).get(f"b{q['batch']}_k{q['K']}_s{q['seed']}", "complete")
        run, e = entry(q["batch"], q["K"], q["seed"], curve(q["batch"], q["K"], q["seed"], bc, beta), state=st)
        runs[run] = e
        seq.append(run.name)
    raise AssertionError("the plan did not end")


def test_the_sigma_run_is_the_first_run():
    res = plan()
    assert res["state"] == "next" and [q["name"] for q in res["next"]] == ["b524288_k763_s2"]
    assert res["next"][0]["role"] == "sigma" and res["batches"] == {}
    assert plan(entry(REF, 763, 2, state="running"))["state"] == "wait"
    assert plan(entry(REF, 763, 2, state="running"))["next"] == []
    assert [q["name"] for q in plan(entry(REF, 763, 2, state="retry"))["next"]] == ["b524288_k763_s2"]
    res = plan(SIGMA)
    assert [(q["name"], q["order"]) for q in res["next"]] == [("b524288_k675_s1", "524,288 first")]


@pytest.mark.parametrize("L, ok", [("3.88389", False), ("3.88000", False), ("3.88756", False), ("3.88757", True),
                                   ("4.00643", True), ("4.00644", False)])
def test_beta1_must_be_negative_with_its_size_in_0_03_to_1(L, ok):
    """beta_1 is the slope of the base run and K = 675 (|beta_1| 0.02995 and 0.03003 around 0.03, 0.99996 and 1.00004
    around 1); out of range, nothing is planned and the plan says stop and ask."""
    res = plan(SIGMA, entry(REF, 675, 1, L))
    raw = SP.Fit([763, 675], [3.88389, float(L)]).beta
    assert res["beta1"]["value"] == raw and res["beta1"]["in_range"] is ok
    if ok:
        assert not any("beta_1" in c for c in res["consult"])
    else:
        assert res["state"] == "consult" and res["next"] == [] and "beta_1" in res["consult"][0]
        assert list(res["batches"]) == ["524288"] and res["batches"]["524288"]["state"] == "consult"


def test_both_ends_of_the_beta1_range_are_allowed(monkeypatch):
    raw = abs(SP.Fit([763, 675], [3.88389, 3.88757]).beta)
    monkeypatch.setattr(C, "BETA1_RANGE", (raw, 1.0))
    assert plan(SIGMA, entry(REF, 675, 1, "3.88757"))["beta1"]["in_range"] is True
    monkeypatch.setattr(C, "BETA1_RANGE", (0.01, raw))
    assert plan(SIGMA, entry(REF, 675, 1, "3.88757"))["beta1"]["in_range"] is True
    monkeypatch.setattr(C, "BETA1_RANGE", (0.01, raw * (1 - 1e-12)))
    assert plan(SIGMA, entry(REF, 675, 1, "3.88757"))["state"] == "consult"


def test_after_524288_the_other_batches_start_in_ascending_order_from_its_k_star():
    res = plan(SIGMA, B675)
    x = res["batches"]["524288"]
    assert x["state"] == "identified" and x["fit"]["kstar"] == pytest.approx(690.3654, abs=1e-4)
    assert x["fit"]["kstar"] == SP.Fit([675, 763], [3.89614, 3.88389]).kstar(TARGET)
    kstar = x["fit"]["kstar"]
    assert [(q["batch"], q["K"]) for q in res["next"]] == [(65536, 5525), (131072, 2750), (262144, 1375)]
    assert [q["K"] for q in res["next"]] == [SP.round25(Fraction(kstar) * REF / b) for b in (65536, 131072, 262144)]
    assert res["beta1"]["value"] == pytest.approx(-0.09996, abs=1e-5)
    assert res["next"][0]["reason"].startswith("2: no run yet")
    # the cut to K_max (todo4.md "Kの決め方" 2)
    assert PL.first_k(65536, 2400) == 18300 and PL.first_k(65536, 2000) == 16000


def test_the_next_k_is_production_s_next_k_with_todo4_s_values():
    beta1 = plan(SIGMA, B675)["beta1"]["value"]
    # one point above: towards 3.88889 with beta_1; 2750 exp(0.06111 / 0.09996) = 5067.9, round25 5075
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.95000"))["batches"]["131072"]
    assert (x["state"], x["next_k"], x["beta"], x["l_aim"], x["k_ref"]) == ("next", 5075, beta1, "3.88889", 2750)
    assert x["next_k"] == SP.next_k(2750, 3.95, 3.88889, beta1, 9150, [2750])[0]
    assert x["k_formula"] == pytest.approx(2750 * math.exp(0.06111 / abs(beta1)))
    assert x["beta_reason"].startswith("one point")
    # twice K_ref at most, and K_max
    assert plan(SIGMA, B675, entry(131072, 2750, 1, "4.20000"))["batches"]["131072"]["next_k"] == 5500
    assert plan(SIGMA, B675, entry(131072, 6000, 1, "4.20000"))["batches"]["131072"]["next_k"] == 9150
    # one point below: towards 3.89889, at least half K_ref
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.80000"))["batches"]["131072"]
    assert (x["next_k"], x["l_aim"]) == (1375, "3.89889")
    # two points: beta_b if it is within 1/3-3 x beta_1, else beta_1
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.95000"), entry(131072, 5075, 1, "3.92000"))["batches"]["131072"]
    assert x["beta"] == SP.Fit([2750, 5075], [3.95, 3.92]).beta and x["beta_reason"].startswith("beta_b")
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.95000"), entry(131072, 5075, 1, "3.94500"))["batches"]["131072"]
    assert x["beta"] == beta1 and "outside" in x["beta_reason"]


def test_both_sides_bounded_is_identified_else_one_more_beyond_the_point_nearer_the_target():
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.89600"), entry(131072, 2775, 1, "3.89200"))["batches"]["131072"]
    assert x["state"] == "identified" and x["fit"]["bounded"]
    lo_hi = SP.Fit([2750, 2775], [3.896, 3.892]).fieller(target=TARGET, sigma=0.0013, z=1.96)
    assert (x["fit"]["kstar_low"], x["fit"]["kstar_high"]) == lo_hi
    # not bounded: 3.89350 is nearer than 3.89450, so one more aims 0.010 below the target from it
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.89450"), entry(131072, 2800, 1, "3.89350"))["batches"]["131072"]
    assert x["state"] == "next" and x["rule"].startswith("4: both sides, not bounded") and not x["fit"]["bounded"]
    assert (x["k_ref"], x["l_ref"], x["l_aim"]) == (2800, "3.89350", "3.88389")
    assert x["next_k"] == SP.next_k(2800, 3.8935, 3.88389, x["beta"], 9150, [2750, 2800])[0] == 3325


def test_unidentified_and_unfittable():
    pts = [(1000, "3.89500"), (1100, "3.89300"), (1200, "3.89450"), (1300, "3.89200")]
    x = plan(SIGMA, B675, *[entry(131072, k, 1, L) for k, L in pts])["batches"]["131072"]
    assert x["state"] == "unidentified" and x["n_new"] == 4
    x = plan(SIGMA, B675, entry(131072, 1000, 1, "3.88000"), entry(131072, 2000, 1, "3.90000"))["batches"]["131072"]
    assert x["state"] == "unfittable" and x["fit"]["beta"] > 0


def test_rule_5_k_max_and_half_the_smallest_k():
    above = [entry(131072, k, 1, L) for k, L in ((2750, "3.99000"), (3500, "3.98000"), (4500, "3.97000"),
                                                 (6000, "3.96000"))]
    x = plan(SIGMA, B675, *above)["batches"]["131072"]
    assert (x["state"], x["next_k"]) == ("next", 9150) and x["rule"].startswith("5:")
    x = plan(SIGMA, B675, *above, entry(131072, 9150, 1, "3.95000"))["batches"]["131072"]
    assert x["state"] == "censored_above"
    # a run at K_max still above the target ends the batch at once (decision 5)
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.99000"), entry(131072, 9150, 1, "3.95000"))["batches"]["131072"]
    assert x["state"] == "censored_above" and x["n_new"] == 2
    below = [entry(131072, k, 1, L) for k, L in ((2750, "3.80000"), (2000, "3.81000"), (1500, "3.82000"),
                                                 (1200, "3.83000"))]
    x = plan(SIGMA, B675, *below)["batches"]["131072"]
    assert (x["state"], x["next_k"]) == ("next", 600) and "half" in x["rule"]
    x = plan(SIGMA, B675, *below, entry(131072, 600, 1, "3.85000"))["batches"]["131072"]
    assert x["state"] == "censored_below"
    # a target hit exactly is at or below it (decimal arithmetic)
    x = plan(SIGMA, B675, entry(131072, 2750, 1, "3.89389"))["batches"]["131072"]
    assert x["l_aim"] == "3.89889"


def test_no_k_the_rules_allow_is_a_question():
    res = plan(SIGMA, B675, entry(131072, 25, 1, "3.86000"), entry(131072, 50, 1, "3.85000"))
    assert res["batches"]["131072"]["state"] == "cannot_plan"
    assert any("batch 131072: the rules give no K" in c for c in res["consult"])
    assert res["extra"]["state"] == "consult" and (131072, 25) not in [(q["batch"], q["K"]) for q in res["next"]]


def test_524288_without_k_star_or_with_a_failed_run_starts_no_other_batch():
    """Revision 1 item 4 (a)."""
    res = plan(SIGMA, B675, entry(REF, 1000, 1, "3.95000"))
    assert res["batches"]["524288"]["state"] == "unfittable" and list(res["batches"]) == ["524288"]
    assert res["state"] == "consult" and res["next"] == [] and "no other batch starts" in res["consult"][0]
    res = plan(SIGMA, entry(REF, 675, 1, state="failed"))
    assert res["batches"]["524288"]["state"] == "stopped" and res["state"] == "consult" and res["next"] == []
    res = plan(entry(REF, 763, 2, state="failed"))  # a failed sigma run stops batch 524,288 as well
    assert res["batches"]["524288"]["state"] == "stopped" and res["state"] == "consult"


def test_a_running_run_makes_the_plan_wait_and_an_interrupted_one_is_planned_again():
    res = plan(SIGMA, B675, entry(65536, 5525, 1, state="running"))
    assert res["state"] == "wait" and res["next"] == [] and res["batches"]["65536"]["state"] == "wait"
    assert any("planned now, not started" in n for n in res["notes"])
    res = plan(SIGMA, B675, entry(65536, 5525, 1, state="retry"))
    assert (res["next"][0]["batch"], res["next"][0]["K"]) == (65536, 5525)


def main_runs(bc):
    """The seed 1 runs and the sigma run of a finished plan on the known curve."""
    _, _, runs = simulate(bc)
    return {r: e for r, e in runs.items() if r.seed == 1 or r.role == "sigma"}


def test_a_failed_batch_stops_alone_and_makes_the_batch_rule_a_question():
    """Revision 1 item 4 (c)."""
    res = plan(SIGMA, B675, entry(65536, 5525, 1, state="failed"))
    assert res["batches"]["65536"]["state"] == "stopped"
    assert [(q["batch"], q["K"]) for q in res["next"]] == [(131072, 2750), (262144, 1375)]
    assert any("batch 65536 stopped" in c for c in res["consult"]) and res["extra"]["state"] == "consult"
    runs = {r: e for r, e in main_runs(300000.0).items() if r.batch != 131072}
    runs.update([entry(131072, 2750, 1, state="failed")])
    res = PL.compute(BASE_PT, runs)
    assert res["state"] == "consult" and res["next"] == [] and res["extra"]["state"] == "consult"
    assert res["knee"] is None and res["seed_rule"] is None


def test_a_censored_batch_turns_off_the_batch_rule_and_the_seed_rule():
    """Revision 1 item 4 (b): the knee is not decided, nothing is added; not a question."""
    runs = {r: e for r, e in main_runs(300000.0).items() if r.batch != 262144}
    runs.update([entry(262144, 1375, 1, "3.99000"), entry(262144, 4575, 1, "3.95000")])
    res = PL.compute(BASE_PT, runs)
    assert res["batches"]["262144"]["state"] == "censored_above"
    assert (res["state"], res["next"], res["consult"]) == ("finished", [], [])
    assert res["extra"]["state"] == "not_used" and res["knee"]["decided"] is False and res["seed_rule"] is None


@pytest.mark.parametrize("bc, extra, knee, n_runs", [
    (200000.0, 32768, (65536, 131072), 17), (30000.0, 32768, (32768, 65536), 20),
    (2_000_000.0, 1048576, (524288, 1048576), 13), (300000.0, None, (131072, 262144), 13)])
def test_whole_plans_on_a_known_curve(bc, extra, knee, n_runs):
    """The sigma run, 524,288, the other three ascending, the batch rule, the added batch, the knee and the seed rule,
    in that order, to the end: finished, never a question."""
    seq, res, runs = simulate(bc)
    assert res["state"] == "finished" and res["consult"] == [] and len(seq) == n_runs
    assert seq[:2] == ["b524288_k763_s2", "b524288_k675_s1"]
    assert (res["extra"]["state"], res["extra"].get("batch")) == (("add", extra) if extra else ("none", None))
    assert (res["knee"]["low"], res["knee"]["high"]) == knee and res["seed_rule"]["state"] == "used"
    order = list(runs)  # in the order the plan gave them
    seeds = [i for i, r in enumerate(order) if r.role == "seedrep"]
    assert seeds == list(range(len(order) - len(seeds), len(order)))  # the seed runs come last
    firsts = {}
    for i, r in enumerate(order):
        firsts.setdefault(r.batch, i)
    main = [firsts[b] for b in (65536, 131072, 262144)]
    assert main == sorted(main) and firsts[REF] == 0
    if extra:
        assert firsts[extra] > max(i for i, r in enumerate(order) if r.batch in C.MAIN and r.seed == 1)
    # the seed rule's picks: in b and 2b, the runs nearest the target above and at or below it
    picks = res["seed_rule"]["picks"]
    assert sorted((p["batch"], p["side"]) for p in picks) == sorted((b, s) for b in knee for s in ("above",
                                                                                                    "at or below"))
    for p in picks:
        pts = [(r.K, Decimal(e["L_text"])) for r, e in runs.items() if r.batch == p["batch"] and r.seed == 1]
        if p["batch"] == REF:
            pts.append((763, Decimal("3.88389")))
        side = [(abs(L - Decimal("3.89389")), k) for k, L in pts if (L > Decimal("3.89389")) == (p["side"] == "above")]
        assert p["K"] == min(side)[1]
    reused = res["seed_rule"]["sigma_run_used_for"]
    assert reused == (["b524288_k763_s2"] if knee[1] == 1048576 else [])


def test_seed_2_runs_never_enter_the_k_rule():
    base = plan(SIGMA, B675, entry(131072, 2750, 1, "3.95000"))
    other = plan(SIGMA, B675, entry(131072, 2750, 1, "3.95000"), entry(131072, 2750, 2, "3.70000"),
                 entry(131072, 9000, 2, "3.99000"))
    assert other["batches"]["131072"] == base["batches"]["131072"]


def test_runs_of_a_batch_the_rule_did_not_add_stop_the_plan():
    runs = dict(main_runs(300000.0))
    runs.update([entry(32768, 3375, 1, "3.90000")])
    with pytest.raises(PL.PlanError, match="batch rule did not add it"):
        PL.compute(BASE_PT, runs)


def test_a_failed_seed_rule_run_stops_that_batch_s_seed_runs_only():
    _, res, runs = simulate(200000.0)
    s65 = [r for r in runs if r.role == "seedrep" and r.batch == 65536]
    s131 = [r for r in runs if r.role == "seedrep" and r.batch == 131072]
    view = {r: e for r, e in runs.items() if r not in s65[1:] and r not in s131}
    view.update([entry(s65[0].batch, s65[0].K, 2, state="failed")])
    res = PL.compute(BASE_PT, view)
    assert any("seed rule run of batch 65536 failed" in c for c in res["consult"])
    assert sorted((q["batch"], q["K"]) for q in res["next"]) == sorted((r.batch, r.K) for r in s131)


def test_the_same_input_gives_the_same_plan():
    _, _, runs = simulate(200000.0)
    a = PL.compute(BASE_PT, runs)
    b = PL.compute(dict(BASE_PT), copy.deepcopy(runs))
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def record(run, attempt=1, status="complete", L=None, **kw):
    """A TODO4 trial's record as the tools leave it (the fields the plan, the start and classify read)."""
    rid = C.run_id(run, attempt)
    rec = dict(run_id=rid, protocol_revision="c" * 40, role=run.role, method=C.METHOD,
               horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch // 1024,
               tokens_per_update=run.batch, seed_role="rule" if run.seed == 1 else "replicate", seed=run.seed,
               model_parameters=C.model_parameters(), planned_tokens=run.end_tokens, gpu_model="NVIDIA A100-SXM4-40GB",
               gpu_count=1, estimated_gpu_hours=0.3, hard_gpu_hour_cap=1.0, data_manifest_hash="m",
               optimizer_config_hash=C.settings_hash(run), lr_schedule_hash="c", experiment="exp04", name=run.name,
               batch_size=run.batch, K=run.K, attempt=attempt, status=status, final_val_loss_text=L,
               code_sha256="c", software=dict(torch="2.14.0+cu130"), gpu_name="NVIDIA A100-SXM4-40GB",
               start_epoch=time.time() - 5000, start_time=K.iso(), heartbeats=[], runtime_id="rt-old",
               stop_requests_accepted=[], test_mode=True, cap_s=run.cap_s(), elapsed_s=100.0,
               params_sha256="ab" * 32, reached_target=None)
    rec.update(kw)
    return rec


def put(drive, run, attempt=1, status="complete", L=None, **kw):
    rec = record(run, attempt, status, L, **kw)
    folder = Path(drive) / rec["run_id"]
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "ledger.json").write_text(K.json_text(rec))
    return rec


def trials_of(*items):
    """trials_by_run's view: items (run, attempt, record or None)."""
    out = {}
    for run, attempt, rec in items:
        out.setdefault(run, []).append((attempt, C.run_id(run, attempt), rec))
    return out


def test_what_read_runs_makes_of_the_trials():
    s, r = C.Run(REF, 763, 2), C.Run(REF, 675, 1)
    v = PL.read_runs(trials_of((s, 1, record(s, 1, "interrupted")), (s, 2, record(s, 2, "complete", "3.88519")),
                               (r, 1, None)), allow_test=True)
    assert (v[s]["state"], v[s]["run_id"], v[s]["L_text"]) == ("complete", "exp04-todo4-b524288_k763_s2_a2", "3.88519")
    assert v[r]["state"] == "retry" and v[r]["trials"] == ["exp04-todo4-b524288_k675_s1_a1"]
    assert PL.read_runs(trials_of((r, 1, record(r, 1, "interrupted"))), True)[r]["state"] == "retry"
    assert PL.read_runs(trials_of((r, 1, record(r, 1, "running"))), True)[r]["state"] == "running"
    for st in C.STOP_BATCH:
        assert PL.read_runs(trials_of((r, 1, record(r, 1, st))), True)[r]["state"] == "failed"


@pytest.mark.parametrize("items, words", [
    ([(1, "complete", "3.88519", {}), (2, "complete", "3.88519", {})], "more than one complete trial"),
    ([(1, "finished", None, {})], "unknown status"),
    ([(1, "complete", "nan", {})], "is not a number"),
    ([(1, "complete", "3.88519", dict(test_mode=True))], "test record"),
])
def test_read_runs_stops_the_plan(items, words):
    s = C.Run(REF, 763, 2)
    tr = trials_of(*[(s, a, record(s, a, st, L, **kw)) for a, st, L, kw in items])
    with pytest.raises(PL.PlanError, match=words):
        PL.read_runs(tr, allow_test=words != "test record")


@pytest.mark.parametrize("key, value", [("code_sha256", "other"), ("data_manifest_hash", "other"),
                                        ("software", dict(torch="2.13.0"))])
def test_the_complete_runs_must_share_the_code_the_data_and_torch(key, value):
    s, r = C.Run(REF, 763, 2), C.Run(REF, 675, 1)
    tr = trials_of((s, 1, record(s, 1, "complete", "3.88519")), (r, 1, record(r, 1, "complete", "3.89614",
                                                                               **{key: value})))
    with pytest.raises(PL.PlanError, match="differ in"):
        PL.read_runs(tr, allow_test=True)


def test_a_run_outside_todo4_md_s_rules_stops_the_plan():
    bad = C.Run(65536, 110, 1)
    with pytest.raises(PL.PlanError, match="is not a multiple of 25"):
        PL.read_runs(trials_of((bad, 1, record(bad, 1, "running"))), True)


BASE_RECORD = dict(run_id=C.BASE_RUN_ID, status="complete", batch_size=REF, train_steps=763, schedule_tokens=400031744,
                   final_step=763, final_val_loss_text="3.88389", target_val_loss="3.89389", test_mode=False,
                   code_sha256="todo3-code")
BASE_VALS = {0: "10.82000", 125: "4.50000", 250: "4.20000", 375: "4.05000", 500: "3.97000", 625: "3.92000",
             750: "3.89100", 763: "3.88389"}


def put_base(todo3, vals=None, rows=None, **change):
    """The base run's TODO3 folder: its record, its log (val lines) and its estimate rows (test_exp04_todo3's)."""
    folder = Path(todo3) / C.BASE_RUN_ID
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "ledger.json").write_text(K.json_text(dict(BASE_RECORD, **change)))
    vals = BASE_VALS if vals is None else vals
    (folder / "logs" / "base.txt").write_text("".join(
        f"step:{s}/763 val_loss:{v} train_time:{s * 0.5:.3f}s step_avg:500.00ms\n" for s, v in vals.items()))
    rows = [T3T.cbs_row(s) for s in T3T.POINTS] if rows is None else rows
    (folder / "cbs_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


@pytest.mark.parametrize("change", [dict(final_val_loss_text="3.88390"), dict(train_steps=762),
                                    dict(status="interrupted"), dict(target_val_loss="3.85740"),
                                    dict(batch_size=65536)])
def test_the_base_record_must_say_todo4_md_s_values(tmp_path, change):
    put_base(tmp_path)
    point, _ = C.base_point(tmp_path)
    assert point == BASE_PT
    put_base(tmp_path, **change)
    with pytest.raises(K.ToolError, match="differs from todo4.md"):
        C.base_point(tmp_path)


def test_no_base_record_or_a_test_one_in_real_mode_stops(tmp_path, monkeypatch):
    with pytest.raises(K.ToolError, match="does not exist"):
        C.base_point(tmp_path)
    put_base(tmp_path, test_mode=True)
    monkeypatch.setenv("EXP04_TEST", "1")
    assert C.base_point(tmp_path)[0] == BASE_PT
    monkeypatch.delenv("EXP04_TEST")
    with pytest.raises(K.ToolError, match="test_mode"):
        C.base_point(tmp_path)


def put_sweep(drive, bc=200000.0, upto=None, logs=False):
    """The records of a plan run to its end on the known curve (or for its first `upto` runs), as Drive holds them."""
    seq, _, runs = simulate(bc)
    out = []
    for name in seq[:upto]:
        run = next(r for r in runs if r.name == name)
        rec = put(drive, run, 1, "complete", runs[run]["L_text"])
        if logs:
            write_trial_files(Path(drive) / rec["run_id"], run, rec["final_val_loss_text"])
        out.append(rec)
    return out


def test_the_plan_from_drive_is_written_and_never_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo3 = tmp_path / "todo4", tmp_path / "todo3"
    drive.mkdir()
    put_base(todo3)
    put_sweep(drive, upto=2)
    fixed = datetime.datetime(2026, 12, 13, 12, 0, 0, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(K, "utc_now", lambda: fixed)
    res, path = PL.make(drive, todo3)
    assert path.name == "plan_20261213T120000000000Z.json" and path.with_suffix(".md").exists()
    assert [(q["batch"], q["K"]) for q in res["next"]] == [(65536, 5525), (131072, 2750), (262144, 1375)]
    assert json.loads(path.read_text())["next"] == res["next"]
    assert [r["name"] for r in res["inputs"]["runs"]] == ["b524288_k675_s1", "b524288_k763_s2"]
    first = path.read_bytes()
    with pytest.raises(K.ToolError, match="not replaced"):
        PL.make(drive, todo3)
    assert path.read_bytes() == first
    monkeypatch.setattr(K, "utc_now", lambda: fixed + datetime.timedelta(seconds=1))
    res2, path2 = PL.make(drive, todo3)
    drop = ("made_at", "made_at_compact")
    assert {k: v for k, v in res.items() if k not in drop} == {k: v for k, v in res2.items() if k not in drop}
    assert "| 524288 | identified |" in path2.with_suffix(".md").read_text()


def test_the_plan_command_says_stop_and_ask_with_exit_3(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo3 = tmp_path / "todo4", tmp_path / "todo3"
    drive.mkdir()
    put_base(todo3)
    put(drive, C.Run(REF, 763, 2), L="3.88519")
    put(drive, C.Run(REF, 675, 1), L="3.88000")
    assert PL.main(["--drive", str(drive), "--todo3-drive", str(todo3)]) == 3
    out = capsys.readouterr().out
    assert "state: **consult**" in out and "stop and ask" in out and "beta_1" in out
    assert len(list((drive / "plan").glob("plan_*.json"))) == 1
    assert PL.main(["--drive", str(drive), "--todo3-drive", str(todo3), "--no-write"]) == 3
    assert len(list((drive / "plan").glob("plan_*.json"))) == 1


# ----------------------------------------------------------------------------- 5. the tools on a stand-in Colab

FAKE_TORCHRUN4 = r'''#!{python}
import json, math, os, sys, time, uuid
conf = json.load(open(os.environ["FAKE_CONF"]))
with open(os.environ["FAKE_PIDS"], "a") as f:
    f.write(f"torchrun {{os.getpid()}}\n")
if conf.get("env_out"):
    json.dump(dict(os.environ), open(conf["env_out"], "w"))
i = next(k for k, a in enumerate(sys.argv) if a.endswith("train_small37_sweep.py"))
script, opts = sys.argv[i], dict(zip(sys.argv[i + 1::2], sys.argv[i + 2::2]))
sys.path.insert(0, os.path.dirname(script))
import todo4_common as C
B, S, seed = int(opts["--batch-size"]), int(opts["--schedule-tokens"]), int(opts["--seed"])
total = S // B
run = C.Run(B, total, seed)
assert int(opts["--microbatch"]) == run.microbatch and int(opts["--val-every-tokens"]) == 65536000
bc = conf.get("bc", 200000.0)
kstar = (763 / math.exp(0.1)) / (1 + bc / 524288) * (1 + bc / B)
final = 3.89389 - 0.1 * math.log(total / kstar) + (0.0013 if seed == 2 else 0.0)
values = conf.get("values", {{}})
def value(s):
    return float(values[str(s)]) if str(s) in values else final + 0.5 * (1 - s / total)
hp = C.expected_hparams_line(run)
hp.update(conf.get("hparams_change", {{}}))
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
out({running!r}, False)
out("=" * 100, False)
out(f"exp04_args: num_layers:{{opts['--num-layers']}} model_dim:{{opts['--model-dim']}} batch_size:{{B}} "
    f"schedule_tokens:{{S}} train_steps:{{total}} stop_step:None", False)
out(f"exp04_timing: process_start at:{{time.time():.3f}}")
out("todo4_hparams: " + json.dumps(hp, sort_keys=True))
out(f"todo4_init: seed:{{conf.get('init_seed', seed)}} params_sha256:{{'ab' * 32}}")
tt = 0.0
for s in range(total + 1):
    if s in run.val_steps():
        c = time.time()
        out(f"step:{{s}}/{{total}} val_loss:{{value(s):.5f}} train_time:{{tt:.3f}}s step_avg:100.00ms")
        out(f"exp04_timing: val step:{{s}} clock_stop:{{c:.3f}} start:{{c:.3f}} end:{{time.time():.3f}} "
            f"max_memory_allocated:2000000000")
    if s == total:
        break
    if s == conf.get("die_at"):
        print("Traceback (most recent call last):\nRuntimeError: something", flush=True)
        sys.exit(1)
    time.sleep(conf.get("step_sleep", 0))
    tt += 0.1
    print(f"step:{{s + 1}}/{{total}} train_time:{{tt:.3f}}s step_avg:100.00ms", flush=True)
    if s + 1 in (1, 50):
        out(f"exp04_timing: step_end step:{{s + 1}} at:{{time.time():.3f}} train_time:{{tt:.3f}}")
sys.exit(conf.get("exit", 0))
'''
START4 = r'''import argparse, json, sys
repo, overrides = sys.argv[1], json.loads(sys.argv[2])
sys.path.insert(0, repo + "/experiments/exp04_small_scale_colab")
import exp04_common as K
import todo4_run as R
args = argparse.Namespace(data=None, drive=None, todo3_drive=None, torchrun=None, dry_run=False)
try:
    code, rid = R.start(args, _test_overrides=overrides)
except K.ToolError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    code = 1
sys.exit(code)
'''
SESSION4 = r'''import argparse, json, sys
repo, overrides, max_runs = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
sys.path.insert(0, repo + "/experiments/exp04_small_scale_colab")
import todo4_run as R
start = R.start
R.start = lambda args: start(args, _test_overrides=overrides)
args = argparse.Namespace(data=None, drive=None, todo3_drive=None, torchrun=None, dry_run=False, max_runs=max_runs)
sys.exit(R.session(args))
'''
TOOLS4 = ("train_small37.py", "todo2_common.py", "todo2_run.py", "exp04_todo2_check.py", "todo2_upload_wandb.py",
          "train_small37_cbs.py", "exp04_cbs.py", "todo3_common.py", "todo3_run.py", "exp04_todo3_check.py",
          "todo3_upload_wandb.py") + NEW_FILES
COPIED4 = T1.COPIED + ("scripts/track3_sweep_plan.py", "scripts/track3_sweep_ledger.py") + tuple(
    f"experiments/exp04_small_scale_colab/{n}" for n in TOOLS4)
SIGMA_ID = "exp04-todo4-b524288_k763_s2_a1"
B675_ID = "exp04-todo4-b524288_k675_s1_a1"


def put_shards(data, n, tokens=100_000_000):
    """Train shards with #36's header (only the headers are read by the start's check)."""
    for i in range(1, n + 1):
        head = struct.pack("<3i", SP.MAGIC, SP.VERSION, tokens) + b"\0" * (SP.HEADER_BYTES - 12)
        (Path(data) / f"fineweb_train_{i:06d}.bin").write_bytes(head)


@pytest.fixture(scope="module")
def template4(tmp_path_factory):
    repo = tmp_path_factory.mktemp("template4") / "optim-cbs"
    names = list(COPIED4) + [str(p.relative_to(REPO)) for p in (REPO / "third_party" / "modded_nanogpt").iterdir()
                             if p.is_file()]
    for rel in names:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, repo / rel)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    T1.git(repo, "add", "-A")
    T1.git(repo, "commit", "-q", "-m", "base")
    return repo


class Colab4:
    def __init__(self, tmp, template, monkeypatch):
        self.tmp = tmp
        self.content = tmp / "content"
        self.repo = self.content / "optim-cbs"
        shutil.copytree(template, self.repo, symlinks=True)
        self.head = T1.git(self.repo, "rev-parse", "HEAD")
        exp04 = self.content / "drive" / "MyDrive" / "optim-cbs" / "exp04"
        self.drive, self.todo3 = exp04 / "todo4", exp04 / "todo3"
        self.drive.mkdir(parents=True)
        put_base(self.todo3)
        (self.content / "drive" / ".exp04_test_mounted").write_text("")
        self.data = self.content / "track3data" / "fineweb10B"
        self.data.mkdir(parents=True)
        (self.data / "fineweb_val_000000.bin").write_bytes(b"x")
        put_shards(self.data, 20)
        manifest = self.data.parent / "manifest.json"
        manifest.write_text('{"fake": true}\n')
        (tmp / "boot_id").write_text("boot-A\n")
        fakes = tmp / "fakes"
        fakes.mkdir()
        self.torchrun = T1.write_exe(fakes / "torchrun", FAKE_TORCHRUN4.format(python=PY, running=T1.RUNNING))
        smi = T1.write_exe(fakes / "nvidia-smi", T1.FAKE_SMI.format(python=PY))
        probe = T1.write_exe(fakes / "probe-python", T1.FAKE_PROBE.format(python=PY))
        (tmp / "start4.py").write_text(START4)
        (tmp / "session4.py").write_text(SESSION4)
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
            EXP04_T4_POLL_S="0.05", EXP04_T4_HEARTBEAT_S="0.3", EXP04_T4_SMI_S="0.05", EXP04_T4_DRIVE_SYNC_S="0.2",
            EXP04_T4_START_WAIT_S="30", EXP04_T4_WATCH_S="0.1", EXP04_T_KILL_GRACE_S="1",
            EXP04_T_DRIVE_TIMEOUT_S="5")
        for k, v in self.env.items():
            monkeypatch.setenv(k, v)
        for k in ("PYTORCH_CUDA_ALLOC_CONF", "EXP04_TEST_FAIL", "EXP04_T4_CAP_S"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(K, "REPO", self.repo)

    def conf(self, which, **values):
        self.confs[which].write_text(json.dumps(values))

    def start(self, extra=None):
        overrides = dict(self.env, **(extra or {}))
        cmd = [PY, str(self.tmp / "start4.py"), str(self.repo), json.dumps(overrides)]
        return subprocess.run(cmd, env=T1.base_env(), capture_output=True, text=True, timeout=180)

    def session(self, max_runs=None, extra=None):
        overrides = dict(self.env, **(extra or {}))
        cmd = [PY, str(self.tmp / "session4.py"), str(self.repo), json.dumps(overrides), json.dumps(max_runs)]
        return subprocess.run(cmd, env=T1.base_env(), capture_output=True, text=True, timeout=300)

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

    def put(self, run, **kw):
        """A trial on Drive with this machine's code, data manifest and torch (the plan's premises)."""
        kw.setdefault("code_sha256", K.sha256_file(self.repo / C.CODE_REL))
        kw.setdefault("data_manifest_hash", self.env["EXP04_TEST_MANIFEST_SHA256"])
        return put(self.drive, run, **kw)

    def plans(self):
        return sorted((self.drive / "plan").glob("plan_*.json")) if (self.drive / "plan").exists() else []

    def cleanup(self):
        pids = [int(p.read_text()) for p in (self.content / "exp04_runs").glob("*/supervisor.pid")]
        if self.pids.exists():
            pids += [int(line.split()[1]) for line in self.pids.read_text().splitlines()]
        for pid in pids:
            if K.pid_alive(pid) and str(self.tmp) in K.command_line(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.fixture
def colab4(tmp_path, template4, monkeypatch):
    c = Colab4(tmp_path, template4, monkeypatch)
    yield c
    c.cleanup()


def ns4(dry=False):
    return argparse.Namespace(data=None, drive=None, todo3_drive=None, torchrun=None, dry_run=dry)


def refused(match):
    with pytest.raises(K.ToolError, match=match):
        R4.start(ns4(), _test_overrides={})


def no_secret_values(text):
    return not any(v in text for v in T1.SECRETS.values())


def test_the_sigma_run_runs_to_complete_with_every_record(colab4):
    env_out = colab4.tmp / "torchrun_env.json"
    colab4.conf("torchrun", env_out=str(env_out))
    res = colab4.start(extra=T1.SECRETS)
    assert res.returncode == 0, res.stderr
    assert f"run id: {SIGMA_ID}" in res.stdout and "batch 524288, K 763, seed 2 (sigma)" in res.stdout
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "complete", rec["status_note"]
    assert rec["command"][1:] == ["--standalone", "--nproc_per_node=1",
                                  str(colab4.repo / "experiments/exp04_small_scale_colab/train_small37_sweep.py"),
                                  *"--num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 400031744 "
                                   "--val-every-tokens 65536000 --microbatch 64 --batch-rule todo4 --seed 2".split()]
    assert rec["code_in_log_matches"] is True and rec["torchrun_exit_code"] == 0 and rec["test_mode"] is True
    assert rec["final_step"] == 763 and rec["tokens_trained"] == 400_031_744 and rec["last_train_step"] == 763
    assert [p[0] for p in rec["val_points"]] == [0, 125, 250, 375, 500, 625, 750, 763] == rec["val_steps_planned"]
    assert rec["timing_complete"] is True and rec["exp04_args"]["stop_step"] is None
    assert (rec["role"], rec["method"], rec["experiment"], rec["wandb_group"], rec["wandb_run_name"]) == \
        ("sigma", "muonh37_l8_d384_sqrtkappa", "exp04", "exp04-todo4", SIGMA_ID)
    assert (rec["seed"], rec["seed_role"], rec["microbatch"], rec["kappa"]) == (2, "replicate", 64, "1")
    assert rec["model_parameters"] == 52_874_112 and rec["planned_tokens"] == 400_031_744
    assert rec["cap_s"] == 3600 and rec["hard_gpu_hour_cap"] == 1.0 and rec["attempt"] == 1 and rec["retry_of"] is None
    assert rec["estimate_s"] == round(C.Run(REF, 763, 2).estimate_s(), 1)
    assert all(rec[k] not in (None, "") for k in LED.REQUIRED_AT_START)
    assert rec["optimizer_config_hash"] == C.settings_hash(C.Run(REF, 763, 2)) and rec["hparams_match"] is True
    assert rec["init_line"] == dict(seed="2", params_sha256="ab" * 32) and rec["params_sha256"] == "ab" * 32
    assert rec["final_val_loss_text"] == "3.88519" and rec["reached_target"] is True and rec["diverged"] is None
    assert rec["plan"]["reason"].startswith("revision 1 item 2") and Path(rec["plan"]["file"]).exists()
    assert rec["plan"]["file"] == str(colab4.plans()[0]) and len(colab4.plans()) == 1
    drive = colab4.on_drive(SIGMA_ID)
    assert drive["status"] == "complete" and drive["drive_pending"] is False
    for name in ("torchrun.out", "gpu_memory.csv", "supervisor.out", "started.json", f"logs/{rec['track3_logs'][0]}"):
        assert (colab4.drive / SIGMA_ID / name).exists(), name
    # secrets: never in torchrun's environment, the record, the plan or the Drive files
    env = json.loads(env_out.read_text())
    assert not any(n in env for n in SECRET_NAMES)
    for path in colab4.drive.rglob("*"):
        if path.is_file():
            assert no_secret_values(path.read_text(errors="replace")), path
    assert C.current_file().read_text().strip() == SIGMA_ID
    # watch: the step and the time; never a val loss
    w = colab4.cli("todo4_run.py", "watch", "--run-id", SIGMA_ID)
    assert w.returncode == 0 and "the trial has ended" in w.stdout and "train step 763/763" in w.stdout
    assert "3.88519" not in w.stdout and "val_loss" not in w.stdout
    # the next start takes the plan's next run: batch 524,288 at K = 675
    assert colab4.start().returncode == 0
    rec = colab4.closed(B675_ID)
    assert rec["status"] == "complete" and rec["role"] == "sweep" and rec["seed_role"] == "rule"
    assert rec["final_val_loss_text"] == "3.89614" and rec["reached_target"] is False
    assert rec["plan"]["order"] == "524,288 first" and len(colab4.plans()) == 2


def test_the_session_repeats_plan_start_and_watch(colab4):
    res = colab4.session(max_runs=3)
    assert res.returncode == 0, res.stderr
    ids = [SIGMA_ID, B675_ID, "exp04-todo4-b65536_k5525_s1_a1"]
    assert re.findall(r"run id: (\S+)", res.stdout) == ids
    assert res.stdout.count("the trial has ended") == 3 and "3 runs started (--max-runs)" in res.stdout
    recs = [colab4.on_drive(rid) for rid in ids]
    assert [r["status"] for r in recs] == ["complete"] * 3 and len(colab4.plans()) == 3
    r65 = recs[2]
    assert (r65["microbatch"], r65["kappa"], r65["val_steps_planned"][:3]) == (64, "1/8", [0, 1000, 2000])
    assert r65["hparams"] == C.batch_hparams(65536) and r65["final_val_loss_text"] == "3.79351"
    assert r65["plan"]["reason"].startswith("2: no run yet")


def test_the_session_ends_when_the_plan_says_stop_and_ask(colab4):
    colab4.conf("torchrun", values={"675": "3.88000"})  # K = 675 below the base run: beta_1 > 0
    res = colab4.session()
    assert res.returncode == 3, res.stderr
    assert "nothing more to start after 2 runs" in res.stdout and "beta_1" in res.stdout
    assert [colab4.on_drive(r)["status"] for r in (SIGMA_ID, B675_ID)] == ["complete", "complete"]
    assert len(colab4.plans()) == 3


def test_a_finished_plan_starts_nothing(colab4, monkeypatch):
    done = dict(target=C.TARGET_TEXT, base={}, batches={}, beta1=None, extra=None, knee=None, seed_rule=None,
                consult=[], running=[], notes=[], sigma=dict(name="b524288_k763_s2", state="complete"))
    monkeypatch.setattr(PL, "compute", lambda base, runs: PL.finish(dict(done), [], []))
    assert R4.start(ns4(), _test_overrides={}) == (0, None)
    assert not (colab4.content / "exp04_runs").exists()


def test_a_jump_of_the_val_loss_stops_the_run_as_diverged_and_its_batch(colab4):
    colab4.put(C.Run(REF, 763, 2), L="3.88519")
    colab4.conf("torchrun", values={"125": "4.00000", "250": "4.10000"}, step_sleep=0.01)
    assert colab4.start().returncode == 0
    rec = colab4.closed(B675_ID)
    assert rec["status"] == "diverged" and rec["stop_kind"] == "diverged", rec["status_note"]
    assert rec["diverged"]["step"] == 250 and rec["last_train_step"] < 675 and rec["final_val_loss_text"] is None
    res = colab4.start()
    assert res.returncode == 3 and "nothing started: the plan's state is consult" in res.stdout


def test_a_final_val_loss_of_exactly_the_target_reaches_it(colab4):
    colab4.conf("torchrun", values={"763": "3.89389"})
    assert colab4.start().returncode == 0
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "complete" and rec["final_val_loss_text"] == "3.89389" and rec["reached_target"] is True


def test_a_nonfinite_val_loss_stops_the_run(colab4):
    colab4.conf("torchrun", values={"125": "nan"}, step_sleep=0.01)
    assert colab4.start().returncode == 0
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "nonfinite" and rec["stop_kind"] == "nonfinite" and rec["final_step"] == 125


def test_the_cap_and_an_exception(colab4):
    colab4.conf("torchrun", step_sleep=0.05)
    assert colab4.start(extra=dict(EXP04_T4_CAP_S="1")).returncode == 0
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "stopped_cap" and rec["stop_kind"] == "cap" and rec["cap_s"] == 1.0
    shutil.rmtree(colab4.drive / SIGMA_ID)
    shutil.rmtree(colab4.work(SIGMA_ID))
    colab4.conf("torchrun", die_at=60)
    assert colab4.start().returncode == 0
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "exception" and rec["torchrun_exit_code"] == 1


@pytest.mark.parametrize("conf, words", [(dict(hparams_change=dict(seed=1)), "todo4_hparams line differs"),
                                         (dict(init_seed=1), "the todo4_init line")])
def test_a_wrong_settings_or_init_line_is_an_exception(colab4, conf, words):
    colab4.conf("torchrun", **conf)
    assert colab4.start().returncode == 0
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "exception" and words in rec["status_note"]


def test_stop_while_training_is_stopped_by_user(colab4):
    colab4.conf("torchrun", step_sleep=0.05, values={"0": 7.12345})
    assert colab4.start().returncode == 0
    st = colab4.started(SIGMA_ID)
    T1.wait_for(lambda: T2.train_lines(colab4.work(SIGMA_ID) / "torchrun.out"))
    os.kill(st["supervisor_pid"], signal.SIGINT)  # what a cell's stop button sends first: ignored
    time.sleep(0.3)
    assert K.pid_alive(st["supervisor_pid"])
    res = colab4.cli("todo4_run.py", "stop", "--run-id", SIGMA_ID)
    assert res.returncode == 0 and "stopped_by_user" in res.stdout and "its batch starts no later run" in res.stdout
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "stopped_by_user" and len(rec["stop_requests_accepted"]) == 1
    assert not K.pid_alive(st["torchrun_pid"])
    w = colab4.cli("todo4_run.py", "watch", "--run-id", SIGMA_ID)
    assert w.returncode == 0 and "stopped_by_user" in w.stdout and "7.12345" not in w.stdout
    assert colab4.cli("todo4_run.py", "stop", "--run-id", SIGMA_ID).returncode == 1
    res = colab4.start()  # a failed sigma run stops batch 524,288 (revision 1 item 4 (a))
    assert res.returncode == 3 and "consult" in res.stdout


def test_the_supervisor_s_exception_is_a_tool_error(colab4):
    colab4.conf("torchrun", step_sleep=0.05)
    assert colab4.start(extra=dict(EXP04_TEST_FAIL="supervisor_exception")).returncode == 0
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "tool_error" and "supervisor exception" in rec["status_note"]


def test_classify_from_another_runtime_and_the_next_attempt(colab4):
    rec = put(colab4.drive, C.Run(REF, 763, 2), status="running", L=None, test_mode=True,
              heartbeats=[dict(epoch=time.time() - 4000)])
    res = colab4.cli("todo4_run.py", "classify", "--run-id", SIGMA_ID)
    assert res.returncode == 0 and f"{SIGMA_ID}: interrupted" in res.stdout, res.stderr
    assert colab4.on_drive(SIGMA_ID)["status"] == "interrupted" and rec["run_id"] == SIGMA_ID
    (colab4.drive / "exp04-todo4-b524288_k763_s2_a2").mkdir()  # a start that failed before torchrun: skipped
    assert colab4.start().returncode == 0
    new = colab4.closed("exp04-todo4-b524288_k763_s2_a3")
    assert new["status"] == "complete" and new["attempt"] == 3 and new["retry_of"] == SIGMA_ID
    assert new["failed_starts_before"] == ["exp04-todo4-b524288_k763_s2_a2"]


def test_classify_refuses_a_fresh_heartbeat(colab4):
    put(colab4.drive, C.Run(REF, 763, 2), status="running", heartbeats=[dict(epoch=time.time() - 10)])
    res = colab4.cli("todo4_run.py", "classify", "--run-id", SIGMA_ID)
    assert res.returncode == 1 and "may still run in another runtime" in res.stderr
    assert colab4.on_drive(SIGMA_ID)["status"] == "running"


def test_a_running_trial_a_late_finish_or_a_test_record_refuses(colab4, monkeypatch):
    put(colab4.drive, C.Run(REF, 763, 2), status="running")
    refused("still running")
    shutil.rmtree(colab4.drive / SIGMA_ID)
    put(colab4.drive, C.Run(REF, 763, 2), L="3.88519")
    (colab4.drive / SIGMA_ID / "ledger.late_finish.json").write_text("{}")
    refused("a closed record met a newer end")


def test_another_code_data_or_torch_than_the_complete_runs_refuses(colab4):
    colab4.put(C.Run(REF, 763, 2), L="3.88519", software=dict(torch="2.13.0"))
    refused("torch: this run would have 2.14.0[+]cu130, the complete TODO4 runs have 2.13.0")
    assert len(colab4.plans()) == 1  # the plan is written before anything starts
    assert not (colab4.drive / B675_ID).exists()


def test_data_too_small_for_the_run_refuses(colab4):
    for p in colab4.data.glob("fineweb_train_*.bin"):
        p.unlink()
    put_shards(colab4.data, 3)  # 300 M tokens: fewer than 763 batches of 524,288
    refused("the data holds 763 batches of 524288")


def test_an_environment_that_is_not_todo3_s_or_a_dirty_tree_refuses(colab4):
    colab4.conf("smi", name="Tesla T4", total=15360)
    refused(re.escape("gpu: GPU 'Tesla T4'"))
    assert not any(colab4.drive.iterdir()) and not (colab4.content / "exp04_runs").exists()
    colab4.conf("smi")
    (colab4.repo / "experiments" / "exp04_small_scale_colab" / "todo4_plan.py").write_text("changed\n")
    refused("the working tree is not clean")


def test_an_80gb_a100_is_one_of_the_four(colab4):
    colab4.conf("smi", name="NVIDIA A100-SXM4-80GB", total=81920)
    assert colab4.start().returncode == 0
    rec = colab4.closed(SIGMA_ID)
    assert rec["status"] == "complete" and rec["gpu_name"] == "NVIDIA A100-SXM4-80GB"


def test_dry_run_makes_nothing_and_shows_the_plan_and_the_command(colab4, capsys):
    assert R4.start(ns4(dry=True), _test_overrides={}) == (0, None)
    out = capsys.readouterr().out
    assert "dry run: nothing is made" in out and f"run id: {SIGMA_ID}" in out and "(dry run: not written)" in out
    assert ("train_small37_sweep.py --num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 400031744 "
            "--val-every-tokens 65536000 --microbatch 64 --batch-rule todo4 --seed 2") in out
    assert "cap 3600 s (max(2 x estimate, 1 h))" in out and "(diverged)" in out and "# exp04 TODO4 plan" in out
    assert not any(colab4.drive.iterdir()) and not (colab4.content / "exp04_runs").exists()


def test_start_and_session_refuse_in_test_mode_from_the_command_line(colab4):
    for cmd in (["start"], ["session"]):
        res = colab4.cli("todo4_run.py", *cmd)
        assert res.returncode == 1 and "EXP04_TEST is set" in res.stderr
    assert not any(colab4.drive.iterdir())


def test_the_commands_refuse_other_run_ids(colab4):
    for cmd in ("watch", "stop", "classify"):
        res = colab4.cli("todo4_run.py", cmd, "--run-id", "exp04-todo3-base_a1")
        assert res.returncode == 1 and "not a TODO4 run id" in res.stderr


def test_the_plan_command_on_colab(colab4):
    res = colab4.cli("todo4_run.py", "plan")
    assert res.returncode == 0, res.stderr
    assert "state: **next**" in res.stdout and "1. b524288_k763_s2 (sigma)" in res.stdout and len(colab4.plans()) == 1


# ----------------------------------------------------------------------------- 6. the check

def log4(run, final_text, code=b"code\n"):
    """A log in train_small37_sweep.py's form: the code, the header, the todo4 lines, a val at each val step (the last
    one the final val loss) and its timing line."""
    lines = [code.decode(), "=" * 100, T1.RUNNING, "=" * 100,
             f"exp04_args: num_layers:8 model_dim:384 batch_size:{run.batch} schedule_tokens:{run.schedule_tokens} "
             f"train_steps:{run.K} stop_step:None", "exp04_timing: process_start at:1000.000",
             "todo4_hparams: " + json.dumps(C.expected_hparams_line(run), sort_keys=True),
             f"todo4_init: seed:{run.seed} params_sha256:{'ab' * 32}"]
    for s in run.val_steps():
        v = final_text if s == run.K else f"{float(final_text) + 0.5 * (1 - s / run.K):.5f}"
        lines += [f"step:{s}/{run.K} val_loss:{v} train_time:{s * 0.1:.3f}s step_avg:100.00ms",
                  f"exp04_timing: val step:{s} clock_stop:{1100 + s:.3f} start:{1100 + s:.3f} end:{1101 + s:.3f} "
                  "max_memory_allocated:2000000000"]
    return ("\n".join(lines) + "\n").encode()


def write_trial_files(folder, run, final_text):
    folder = Path(folder)
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "logs" / "a.txt").write_bytes(log4(run, final_text))
    (folder / "torchrun.out").write_text("".join(f"step:{s}/{run.K} train_time:{s * 0.1:.3f}s step_avg:100.00ms\n"
                                                 for s in range(1, run.K + 1)))
    (folder / "gpu_memory.csv").write_text(T1.smi_line(datetime.datetime(2026, 12, 13, 12, 0, 0), 5000) + "\n")
    (folder / "pip_freeze.txt").write_text("torch==2.14.0+cu130\n")


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """A Drive copy with the plan run to its end on the known curve (bc 200,000) and the base run's TODO3 folder."""
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo3 = tmp_path / "todo4", tmp_path / "todo3"
    drive.mkdir()
    put_base(todo3)
    recs = put_sweep(drive)
    return SimpleNamespace(drive=drive, todo3=todo3, recs={r["run_id"]: r for r in recs}, tmp=tmp_path)


def ols(points):
    x = np.log([k for k, _ in points])
    y = np.array([float(L) for _, L in points])
    beta = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    alpha = y.mean() - beta * x.mean()
    return alpha, beta, math.exp((TARGET - alpha) / beta)


def test_the_values_of_a_finished_sweep(sweep):
    res = CHK.check(sweep.drive, sweep.todo3)
    assert res["plan_state"] == "finished" and res["batches_in_knee"] == [65536, 131072, 262144, 524288, 32768]
    # sigma-hat: each seed 2 run and the run it repeats (the base run for the sigma run)
    pairs = res["sigma_pairs"]
    assert ("exp04-todo4-b524288_k763_s2_a1", C.BASE_RUN_ID) in [(p["seed2"], p["other"]) for p in pairs]
    assert len(pairs) == 5
    d = [float(p["d"]) for p in pairs]
    assert res["sigma_hat"] == pytest.approx(math.sqrt(sum(x * x for x in d) / len(d)) / math.sqrt(2), rel=1e-12)
    assert res["sigma_hat"] == pytest.approx(0.0013 / math.sqrt(2), abs=1e-5)
    by_batch = {}
    for rid, rec in sweep.recs.items():
        run = C.parse_run_id(rid)[0]
        by_batch.setdefault(run.batch, []).append((run.K, rec["final_val_loss_text"], run.seed))
    by_batch[REF].append((763, "3.88389", 1))
    for b, x in res["batches"].items():
        seed1 = [(k, L) for k, L, s in by_batch[int(b)] if s == 1]
        every = [(k, L) for k, L, _ in by_batch[int(b)] if int(b) != REF or (k, L) != (763, "3.88519")] \
            + ([(763, "3.88519")] if int(b) == REF else [])
        for name, pts in (("before_seed2", seed1), ("with_seed2", every)):
            f = x[name]
            alpha, beta, kstar = ols(pts)
            assert f["state"] == "identified" and f["n"] == len(pts)
            assert f["kstar"] == pytest.approx(kstar, rel=1e-9) and f["beta"] == pytest.approx(beta, rel=1e-9)
            assert f["tokens"] == pytest.approx(kstar * int(b), rel=1e-9)
            lo, hi = f["interval_0013"]
            slo, shi = f["interval_sigma_hat"]
            assert lo < f["kstar"] < hi and lo < slo < f["kstar"] < shi < hi  # sigma-hat < 0.0013: narrower
            assert (lo, hi) == pytest.approx(SP.Fit([k for k, _ in pts], [float(L) for _, L in pts]).fieller(
                target=TARGET, sigma=0.0013, z=1.96), rel=1e-12)
    assert res["knee"]["decided"] and (res["knee"]["low"], res["knee"]["high"]) == (65536, 131072)
    r = {x["b"]: x["r"] for x in res["knee"]["ratios"]}
    k = {int(b): x["with_seed2"]["kstar"] for b, x in res["batches"].items()}
    assert r[65536] == pytest.approx(k[131072] / k[65536]) and r[32768] <= 0.6 < r[65536]
    assert res["knee_before_seed2"]["low"] == 65536
    # the base run's estimates: s_hit 750, the 7 points at or before it, B_core = (100 + step) x 1024 for up
    assert res["base_run"]["s_hit"] == 750 and res["base_run"]["s_hit_tokens"] == 750 * REF
    est = res["estimates"]
    assert est["used_steps"] == [95, 190, 286, 381, 476, 572, 667] and est["excluded_lr"] == [] and not est["invalid"]
    mean = sum(100 + s for s in est["used_steps"]) / 7
    assert est["means"]["core_up"]["mean"] == pytest.approx(mean * 1024)
    assert est["means"]["core_lo"]["mean"] == pytest.approx((mean + 100) * 1024)
    assert est["means"]["muonh_up"]["mean"] == pytest.approx(mean * 512)
    assert res["gpus"] == ["NVIDIA A100-SXM4-40GB"]


TODO3_BASE_VALS = {0: "10.99261", 125: "4.96337", 250: "4.36972", 375: "4.15123", 500: "4.02284", 625: "3.93785",
                   750: "3.88523", 763: "3.88389"}


def test_the_base_run_s_val_losses_give_s_hit_750_and_seven_points(tmp_path, monkeypatch):
    """TODO3's base run, with its val losses: s_hit = 750 (the first val at or below 3.89389); the interval takes the
    7 points 95 ... 667, and the point at 762 lies after s_hit, outside the interval, so the LR floor does not
    concern it (it is not among the points left out)."""
    monkeypatch.setenv("EXP04_TEST", "1")
    folder = put_base(tmp_path, vals=TODO3_BASE_VALS)
    hit, texts = CHK.s_hit(folder)
    assert hit == 750 and texts == [[s, v] for s, v in TODO3_BASE_VALS.items()]
    est = CHK.estimate_means(folder, hit)
    assert est["used_steps"] == [95, 190, 286, 381, 476, 572, 667]
    assert est["excluded_lr"] == [] and not est["invalid"]
    assert [p["step"] for p in est["points"]] == list(T3T.POINTS) and est["points"][-1]["lr_mult"] < C.LR_FLOOR
    assert all(m["n"] == 7 and not m["unbounded"] for m in est["means"].values())
    assert est["means_without_lr_exclusion"] == est["means"]


def test_s_hit_counts_a_val_loss_equal_to_the_target(tmp_path, monkeypatch):
    """todo4.md: the first val with a val loss at or below L_T, as the log prints it."""
    monkeypatch.setenv("EXP04_TEST", "1")
    folder = put_base(tmp_path, vals={**TODO3_BASE_VALS, 625: "3.89389"})
    assert CHK.s_hit(folder)[0] == 625
    assert CHK.estimate_means(folder, 625)["used_steps"] == [95, 190, 286, 381, 476, 572]


def test_the_lr_floor_leaves_points_out_of_the_means(tmp_path, monkeypatch):
    """Revision 1 item 5: s_hit at 763 takes in the point at 762, whose LR multiplier is 1 - 762/763 < 0.1; it is
    listed and left out, and the mean without the exclusion is given too."""
    monkeypatch.setenv("EXP04_TEST", "1")
    folder = put_base(tmp_path, vals={**BASE_VALS, 750: "3.89500"})
    hit, _ = CHK.s_hit(folder)
    assert hit == 763
    est = CHK.estimate_means(folder, hit)
    assert est["excluded_lr"] == [762] and 762 not in est["used_steps"] and len(est["used_steps"]) == 7
    assert est["means_without_lr_exclusion"]["core_up"]["mean"] == pytest.approx(
        sum(100 + s for s in T3T.POINTS) / 8 * 1024)
    assert est["means"]["core_up"]["n"] == 7


def test_a_null_estimate_makes_its_mean_unbounded(tmp_path, monkeypatch):
    """Decision 70: a point whose denominator is <= 0 (null) makes that mean unbounded; the mean without it and the
    number left out are listed."""
    monkeypatch.setenv("EXP04_TEST", "1")
    rows = [T3T.cbs_row(s, null=("up",) if s == 190 else ()) for s in T3T.POINTS]
    folder = put_base(tmp_path, rows=rows)
    est = CHK.estimate_means(folder, 750)
    m = est["means"]["core_up"]
    assert m["mean"] is None and m["unbounded"] and m["n_null"] == 1 and m["n"] == 7
    assert m["mean_without_null"] == pytest.approx(sum(100 + s for s in (95, 286, 381, 476, 572, 667)) / 6 * 1024)
    assert est["means"]["core_lo"]["unbounded"] is False


def test_the_check_before_the_plan_ends_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo3 = tmp_path / "todo4", tmp_path / "todo3"
    drive.mkdir()
    put_base(todo3)
    put_sweep(drive, upto=4)
    res = CHK.check(drive, todo3)
    assert res["plan_state"] == "next" and res["knee"]["decided"] is False
    assert res["batches"]["524288"]["with_seed2"]["state"] == "identified"
    assert res["batches"]["65536"]["before_seed2"]["kstar"] is None  # one side only so far


def test_the_check_writes_json_and_markdown_and_never_replaces_them(sweep, monkeypatch, capsys):
    out = sweep.tmp / "check"
    monkeypatch.setattr(CHK2, "stamp", lambda: "20261213T120000Z")
    args = ["--drive", str(sweep.drive), "--todo3-drive", str(sweep.todo3), "--out", str(out)]
    assert CHK.main(args) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == [f"todo4_sweep_20261213T120000Z{x}" for x in (".json", ".md")]
    res = json.loads((out / names[0]).read_text())
    assert res["knee"]["low"] == 65536 and res["base_run"]["s_hit"] == 750
    assert res["estimates"]["used_steps"] == [95, 190, 286, 381, 476, 572, 667]
    md = (out / names[1]).read_text()
    assert "knee (with seed 2, main): **[65,536, 131,072]**" in md and "| 524288 | identified | with seed 2 |" in md
    assert "- s_hit = 750 (393,216,000 tokens); points used [95, 190, 286, 381, 476, 572, 667]" in md
    assert [ln.split(" | ")[0] for ln in md.splitlines() if ln.startswith(("| core_", "| muonh_"))] == [
        "| core_up", "| core_lo", "| muonh_up", "| muonh_lo"]
    # the synthetic base rows are not revision 2's window: stop and ask, no comparison and no figure (revision 2
    # item 2; the comparison and the figure are tested in test_exp04_todo4_analysis.py)
    assert res["window_check"]["ok"] is False and res["comparison"] is None and res["figure"] is None
    assert md.splitlines()[2] == "## 報告の材料（todo4.mdの改定2の9）" and "**止めて相談**" in md
    assert res["bstar"]["main"]["point"]["knee_pair"] == [65536, 131072]
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    assert CHK.main(args) == 1
    assert "not replaced" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


# ----------------------------------------------------------------------------- 7. W&B

def test_upload_one_trial(sweep, monkeypatch):
    monkeypatch.delenv("WANDB_DIR", raising=False)
    monkeypatch.setenv("EXP04_CONTENT", str(sweep.tmp / "content"))
    fake = T1.FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    rid = SIGMA_ID
    path = sweep.drive / rid / "ledger.json"
    rec = K.read_json(path)
    rec.update(env=dict(values=dict(PATH="/bin"), other_names=["WANDB_API_KEY", "GITHUB_PAT"]),
               env_probe=dict(gpu_name="NVIDIA A100-SXM4-40GB", env=dict(values=dict(PATH="/bin"),
                                                                        other_names=["MY_TOKEN"])))
    path.write_text(K.json_text(rec))
    write_trial_files(sweep.drive / rid, C.Run(REF, 763, 2), rec["final_val_loss_text"])
    assert CHK.main(["--drive", str(sweep.drive), "--todo3-drive", str(sweep.todo3)]) == 0
    check = UP.latest_check(sweep.drive / "check")
    assert UP.upload(path, check) == 0
    kw = fake.inits[0]
    assert (kw["entity"], kw["project"], kw["group"], kw["id"], kw["name"], kw["job_type"], kw["resume"]) == \
        ("hasegawa01-allegheny-college", "soap-cbs", "exp04-todo4", rid, rid, "sigma", "allow")
    cfg = json.dumps(kw["config"])
    assert kw["config"]["env"] == dict(PATH="/bin") and not any(n in cfg for n in SECRET_NAMES)
    steps = [s for s, _ in fake.logged]
    assert steps == sorted(steps) == list(range(764))
    rows = dict(fake.logged)
    assert rows[763]["val_loss"] == pytest.approx(3.88519) and "val_loss" in rows[125] and "val_loss" not in rows[124]
    s = fake.summary
    res = json.loads(check.read_text())
    assert (s["status"], s["final_val_loss"], s["reached_target"], s["target_val_loss"]) == \
        ("complete", "3.88519", True if rec["reached_target"] else rec["reached_target"], "3.89389")
    assert s["kstar_with_seed2"] == res["batches"]["524288"]["with_seed2"]["kstar"]
    assert s["kstar_before_seed2"] == res["batches"]["524288"]["before_seed2"]["kstar"]
    assert (s["knee_low"], s["knee_high"], s["sigma_hat"]) == (65536, 131072, res["sigma_hat"])
    assert s["params_sha256"] == "ab" * 32
    names = sorted(Path(f).name for f in fake.artifacts[0].files)
    assert names == sorted(["a.txt", "torchrun.out", "gpu_memory.csv", "pip_freeze.txt"])
    assert K.read_json(path)["wandb_status"] == "ok" and os.environ["WANDB_DIR"] == str(K.wandb_dir())
    assert UP.upload(path) == 2 and len(fake.inits) == 1


def test_upload_refuses_other_ids_a_running_trial_and_test_records_in_real_mode(sweep, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", T1.FakeWandb())
    path = sweep.drive / SIGMA_ID / "ledger.json"
    put(sweep.drive, C.Run(65536, 25, 1), status="running")
    assert UP.upload(path) == 2
    shutil.rmtree(sweep.drive / "exp04-todo4-b65536_k25_s1_a1")
    monkeypatch.delenv("EXP04_TEST")
    assert UP.upload(path) == 2  # a test record
    other = sweep.drive / "exp04-todo3-base_a1"
    other.mkdir()
    (other / "ledger.json").write_text(json.dumps(dict(run_id="exp04-todo3-base_a1")))
    assert UP.upload(other / "ledger.json") == 2


# ----------------------------------------------------------------------------- 8. notebook, secrets

def test_the_notebook():
    path = EXP / "notebooks" / "todo4_colab.ipynb"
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
    # the plan decides the run: no batch, K or seed is given on any command line
    assert not re.search(r"--(batch-size|batch|seed|k|run)(?![\w-])", joined)
    order = ["drive.mount", "GITHUB_TOKEN_OPTIMCBS", "pip install torch==2.14.0",
             "todo4_run.py probe --out /content/exp04_tmp/env_probe_todo4.json", "fetch_data.py", "todo4_run.py plan",
             "todo4_run.py session", "todo4_run.py start", "todo4_run.py watch", "exp04_todo4_check.py",
             "todo4_upload_wandb.py", "todo4_run.py stop", "todo4_run.py classify", "flush_and_unmount"]
    pos = [text.index(x) for x in order]
    assert pos == sorted(pos)
    assert "exp04/todo4/exp04-todo4-*/ledger.json" in joined and "/content/exp04_tmp/todo4_current_run_id" in joined
    assert "todo3_run" not in joined and "todo2_run" not in joined
    intro = "".join(nb["cells"][0]["source"])
    assert all(w in intro for w in ("diverged", "todo4.md", "改定1"))
    probe_at = next(i for i, c in enumerate(nb["cells"]) if "todo4_run.py probe" in "".join(c["source"]))
    for note in (intro, "".join(nb["cells"][probe_at - 1]["source"])):
        assert all(n in note for n in ("A100-SXM4-40GB", "A100-SXM4-80GB", "A100-PCIE-40GB", "A100 80GB PCIe"))
    assert nb["metadata"] == json.loads((EXP / "notebooks" / "todo2_colab.ipynb").read_text())["metadata"]
    # the note before a group of code cells says what they do and what normal output looks like
    assert nb["cells"][0]["cell_type"] == "markdown"
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and nb["cells"][i - 1]["cell_type"] == "markdown":
            assert "正常なら" in "".join(nb["cells"][i - 1]["source"]) or "STOP_RUN_ID" in "".join(c["source"]) \
                or "CLASSIFY_RUN_ID" in "".join(c["source"])


def test_no_new_text_holds_an_em_dash_or_a_secret():
    """The new files, and of train_small37_sweep.py the lines it adds (#37's own text is kept as it is)."""
    added = [line for _, _, new in hunks(SMALL.read_text().splitlines(), COPY.read_text().splitlines()) for line in new]
    texts = ["\n".join(added), Path(__file__).read_text()] + [(EXP / n).read_text() for n in NEW_FILES[1:]]
    for text in texts:
        assert chr(0x2014) not in text and no_secret_values(text)


def test_records_and_plans_never_hold_secrets_and_the_child_environment_drops_them(monkeypatch):
    for k, v in T1.SECRETS.items():
        monkeypatch.setenv(k, v)
    env = K.child_env()
    assert not any(n in env for n in SECRET_NAMES)
    rec = K.env_record()
    assert not any(v in json.dumps(rec) for v in T1.SECRETS.values())
    assert set(T1.SECRETS) <= set(rec["other_names"])
