"""exp04 TODO5 stage 1 (todo/todo5.md, the LR search): train_small37_mulr.py's difference from train_small37_sweep.py
and its arguments; its training on the CPU (TODO4's training bit for bit by default, at batch 524,288 and at kappa != 1;
mu and LR_ref change MuonH only, the aux rule ref the three AdamW LRs only; mu = 0 is Newton-Schulz and the Hyperball
step on the current gradient; the estimate record changes nothing of the training); the runs and their names; the
stage 1 plan (todo5_lr.py: every rule of todo5.md "学習率の決め方" 1-5 and 8 and "段階1の細かい規則", with the user's
answers of 2026-12-18); the tools on a stand-in Colab (todo5_run.py); the summary and its figure; the W&B upload; the
notebook and the secrets; the TODO1 to TODO4 files and the pre-registrations, unchanged. CPU only, no GPU, no network.

The training parts are taken from the files as tests/test_exp04_todo4.py takes them (its stand-ins are used:
torch.distributed at world size 1, the @torch.compile line above muon_update dropped, CPU batches, torch.cuda noting
each synchronize()). The Colab machine is a temporary folder (EXP04_TEST=1, EXP04_CONTENT) as in the TODO1 to TODO4
tests; torchrun is a stand-in that writes a log and a console in train_small37_mulr.py's form, with final val losses
from a known curve of the LR.
"""
import argparse
import copy
import datetime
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
from decimal import Decimal, localcontext
from fractions import Fraction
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
import exp04_todo5_lr_check as CHK  # noqa: E402
import test_exp04_todo1 as T1  # noqa: E402  (its stand-ins and helpers; none of its tests or fixtures)
import test_exp04_todo2 as T2T  # noqa: E402  (its stand-ins for the CPU training; none of its tests or fixtures)
import test_exp04_todo3 as T3T  # noqa: E402  (the record's points at K = 60; none of its tests or fixtures)
import test_exp04_todo4 as T4T  # noqa: E402  (its stand-ins and pins; none of its tests or fixtures)
import todo1_ledger as LED  # noqa: E402
import todo2_common as T2  # noqa: E402
import todo4_common as C4  # noqa: E402
import todo5_common as C  # noqa: E402
import todo5_lr as PL  # noqa: E402
import todo5_run as R5  # noqa: E402
import todo5_upload_wandb as UP  # noqa: E402

PY = sys.executable
SWEEP = EXP / "train_small37_sweep.py"
MULR = EXP / "train_small37_mulr.py"
REF = 524288
SECRET_NAMES = T2T.SECRET_NAMES
FAKE_DIST = T2T.FAKE_DIST
V, DIM, LAYERS, SEQ, MBS, B_TINY = T2T.V, T2T.DIM, T2T.LAYERS, T2T.SEQ, T2T.MBS, T2T.B_TINY
NEW_FILES = ("train_small37_mulr.py", "todo5_common.py", "todo5_lr.py", "todo5_run.py", "exp04_todo5_lr_check.py",
             "todo5_upload_wandb.py", "notebooks/todo5_colab.ipynb")
# TODO4's record of batch 524,288, K 763, seed 2 (beta 0.95's 1x point): its initial parameters' SHA-256 and GPU
SHA_REF = "ece85afd25c97cafc0e22ee4f735f28097b39468420b2e01919de97439c17d7c"
GPU40 = "NVIDIA A100-SXM4-40GB"
TORCH = "2.14.0+cu130"


# ----------------------------------------------------------------------------- 0. files kept as they are

KEPT_SHA = dict(T4T.KEPT_SHA, **{
    # TODO4: its tools, notebook, tests and pre-registration (the request: they are not changed)
    "experiments/exp04_small_scale_colab/train_small37_sweep.py":
        "376c919a0bc08f775a39b870f9ad2e8e7bc508e86ada69bde39b2d92a4ff9c7c",
    "experiments/exp04_small_scale_colab/todo4_common.py":
        "085d510cb24c95eb16f02838c4c710693c7214dc1789803b863329cb7cbfecd7",
    "experiments/exp04_small_scale_colab/todo4_plan.py":
        "eabfd44026ba5dd4a018cc022697d8e705058b5db0ad4a7cd6eca8d32178db5c",
    "experiments/exp04_small_scale_colab/todo4_run.py":
        "bf67bf2e7acc5ea6a23185e8d4861d1e251d1300f138efc9e7ac3232e7303d3a",
    "experiments/exp04_small_scale_colab/exp04_todo4_check.py":
        "3653d7b5da9758e796cd294a483fa9a72226359c02b7759822507f86a2c6f14b",
    "experiments/exp04_small_scale_colab/todo4_upload_wandb.py":
        "a61d677258a2ef7d35e70f3862b7944cb5ebbba9090c544f82659db021bc849b",
    "experiments/exp04_small_scale_colab/todo4_bstar.py":
        "dc66e9a3aba03b3c451256534728a3c3d40b720a6368ff5c564ce429718f9738",
    "experiments/exp04_small_scale_colab/todo4_figure.py":
        "c1b1586a31751ca66f3953cfe39fa00389c334931c5e4d53a433cbf970ab9f72",
    "experiments/exp04_small_scale_colab/notebooks/todo4_colab.ipynb":
        "b81b8946e08c09a70d770c617ec03872a32ef1ecdee8aa08e6984cbfe074d583",
    "experiments/exp04_small_scale_colab/todo/todo4.md":
        "eecce3df7f8e5bc34608350ec8ec13745b965be56cf671e48763576f52018902",
    "tests/test_exp04_todo4.py": "0eeb4cb47f685a9f702781dec7a92d9039480d0d1114a94c9526c0918bcd9e14",
    # TODO5's pre-registration, as the user approved it (copied byte for byte; todo5.md is not changed)
    "experiments/exp04_small_scale_colab/todo/todo5.md":
        "54c3e99856c313ba52d33175e952e3423c444a2f143efaa61cff44bb70701013",
    # the record's production modules (exp04_cbs.py imports them; scripts/: not changed)
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "scripts/track3_sweep37_cbs.py": "0eb59aa2ade88ad720efbfd07b7548fde7fea85fe5dd16a4e50de212a9136003",
})


@pytest.mark.parametrize("rel", sorted(KEPT_SHA))
def test_the_earlier_files_and_the_pre_registrations_are_unchanged(rel):
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == KEPT_SHA[rel]


def test_the_tools_use_todo4_s_values():
    """todo5.md "固定する条件": TODO4's target, val interval, batch of LR_ref and step of K."""
    assert (C.TARGET_TEXT, C.VAL_EVERY_TOKENS, C.REF_BATCH, C.STEP) == ("3.89389", 65_536_000, REF, 25)
    assert (C.SCAN_BATCH, C.SCAN_K, C.SCAN_SEED, C.SCAN_AUX, C.ROLE_SCAN) == (REF, 763, 2, "sqrt", "lrscan")
    assert (C.TODO4_REF_ID, C.TODO4_REF_L_TEXT) == ("exp04-todo4-b524288_k763_s2_a1", "3.88474")
    assert (C.GROUP, C.EXPERIMENT, C.METHOD) == ("exp04-todo5", "exp04", "muonh37_l8_d384_mulr")
    assert C.CODE_REL == "experiments/exp04_small_scale_colab/train_small37_mulr.py"


# ----------------------------------------------------------------------------- 1. train_small37_mulr.py

# (train_small37_sweep.py line the added lines follow, or the lines replaced; removed; added)
DIFF5 = [
    ((25, None),
     [],
     ['import re']),
    ((43, 43),
     ['    kept (exp04 todo4.md)."""'],
     ["    kept (exp04 todo4.md). exp04 todo5.md adds MuonH's momentum mu (0 allowed), MuonH's LR at batch 524,288 ("
      'LR_ref)',
      "    and the rule of the auxiliary AdamW's LRs (sqrt: moved by sqrt(kappa) as TODO4; ref: #37's at every batch"
      '), which',
      "    change MuonH or the AdamW LRs only; their defaults give TODO4's run. --cbs-steps and --cbs-out turn on",
      '    exp04_cbs.py\'s record at those steps (exp04 todo3.md); without them nothing of it is imported or run."""']),
    ((52, None),
     [],
     ['    ap.add_argument("--muon-mu", type=float, default=0.95, help="MuonH\'s momentum, 0 <= mu < 1")',
      '    ap.add_argument("--muon-lr-ref", type=float, default=0.018, help="MuonH\'s LR at batch 524,288")',
      '    ap.add_argument("--aux-lr-rule", choices=("sqrt", "ref"), default="sqrt", help="the auxiliary AdamW\'s LR'
      's")',
      '    ap.add_argument("--cbs-steps", default=None, help="comma-separated, ascending, each before the last step"'
      ')',
      '    ap.add_argument("--cbs-out", default=None, help="the folder of the estimate records")']),
    ((61, None),
     [],
     ['    if not 0 <= args.muon_mu < 1:',
      '        ap.error(f"--muon-mu {args.muon_mu} is not in [0, 1)")',
      '    if not (math.isfinite(args.muon_lr_ref) and args.muon_lr_ref > 0):',
      '        ap.error(f"--muon-lr-ref {args.muon_lr_ref} is not a positive number")',
      "    # rule none keeps #37's AdamW LRs at every batch already, so ref would change nothing there",
      '    if args.aux_lr_rule == "ref" and args.batch_rule != "todo4":',
      '        ap.error("--aux-lr-rule ref needs --batch-rule todo4")']),
    ((67, None),
     [],
     ['    if args.cbs_steps is None:',
      '        if args.cbs_out is not None:',
      '            ap.error("--cbs-out is given without --cbs-steps")',
      '        args.cbs_steps = ()',
      '    else:',
      '        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", args.cbs_steps):',
      '            ap.error(f"--cbs-steps must be comma-separated positive integers, not {args.cbs_steps!r}")',
      '        steps = tuple(int(x) for x in args.cbs_steps.split(","))',
      '        if list(steps) != sorted(set(steps)):',
      '            ap.error(f"--cbs-steps {args.cbs_steps} is not ascending without repeats")',
      "        # stream M's rule (1..K-1): the step s that trains, its estimate taken before its update",
      '        if steps[-1] > args.train_steps - 1:',
      '            ap.error(f"--cbs-steps {args.cbs_steps}: a step after {args.train_steps - 1}, the last step that '
      'trains")',
      '        if args.cbs_out is None:',
      '            ap.error("--cbs-steps needs --cbs-out")',
      '        # the records are made once per run and never replaced, so a second trial would have nowhere to write',
      '        if args.num_trials is not None:',
      '            ap.error("--cbs-steps runs one trial: num_trials is refused")',
      '        args.cbs_steps = steps']),
    ((83, 87),
     ['def batch_hparams(batch_size, rule):',
      '    """The optimizers\' settings: #37\'s (rule none), or exp04 todo4.md\'s rule from #37\'s at kappa = batch '
      '/ 524,288',
      "    (rule todo4): MuonH lr 0.018 sqrt(kappa), the AdamW lrs #37's x sqrt(kappa), AdamW beta2 0.95^kappa; beta"
      "1, MuonH's",
      "    mu and the rest stay #37's. At kappa = 1 the rule gives #37's values exactly (sqrt(1) and x^1 are exact)."
      '"""',
      '    hp = dict(muon_lr=0.018, adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195, adam_beta1=0.8,'],
     ['def batch_hparams(batch_size, rule, muon_lr_ref=0.018, aux_lr_rule="sqrt"):',
      '    """The optimizers\' settings: #37\'s with MuonH lr muon_lr_ref (rule none), or exp04 todo4.md\'s rule fro'
      "m #37's at",
      "    kappa = batch / 524,288 (rule todo4): MuonH lr muon_lr_ref sqrt(kappa), the AdamW lrs #37's x sqrt(kappa)"
      ' (aux',
      '    rule sqrt) or #37\'s (aux rule ref, exp04 todo5.md "学習率の決め方" 7 (b)), AdamW beta2 0.95^kappa under both au'
      'x',
      "    rules; beta1 and the rest stay #37's. The defaults give TODO4's values exactly (the same expressions); at"
      ' kappa = 1',
      '    the rule gives #37\'s values exactly (sqrt(1) and x^1 are exact)."""',
      '    hp = dict(muon_lr=muon_lr_ref, adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195, adam_beta'
      '1=0.8,']),
    ((92, 93),
     ['        hp.update(muon_lr=0.018 * root, adam_lr_embed=0.910 * root, adam_lr_head=0.0064 * root,',
      '                  adam_lr_scalar=0.0195 * root, adam_beta2=0.95 ** kappa)'],
     ['        hp.update(muon_lr=muon_lr_ref * root, adam_beta2=0.95 ** kappa)',
      '        if aux_lr_rule == "sqrt":',
      '            hp.update(adam_lr_embed=0.910 * root, adam_lr_head=0.0064 * root, adam_lr_scalar=0.0195 * root)']),
    ((107, None),
     [],
     ['if args.cbs_steps:',
      '    sys.path.append(str(Path(__file__).resolve().parent))',
      '    import exp04_cbs']),
    ((355, 355),
     ['hp = batch_hparams(batch_size, args.batch_rule)'],
     ['hp = batch_hparams(batch_size, args.batch_rule, args.muon_lr_ref, args.aux_lr_rule)']),
    ((415, 415),
     ['    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp["muon_lr"])'],
     ['    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp["muon_lr"], mu=args.muon_'
      'mu)']),
    ((426, 427),
     ['    # exp04 TODO4: the settings the optimizers hold (todo4.md "batchごとの設定")',
      '    print0("todo4_hparams: " + json.dumps(dict('],
     ['    # exp04 TODO5: the settings the optimizers hold (todo4.md "batchごとの設定", todo5.md "変える条件")',
      '    print0("todo5_hparams: " + json.dumps(dict(']),
    ((429, 429),
     ['        val_microbatch=mbs, val_every_tokens=args.val_every_tokens, seed=args.seed,'],
     ['        val_microbatch=mbs, val_every_tokens=args.val_every_tokens, seed=args.seed, muon_lr_ref=args.muon_lr_'
      'ref,',
      '        aux_lr_rule=args.aux_lr_rule, cbs_steps=list(args.cbs_steps),']),
    ((448, None),
     [],
     ["    # exp04 TODO3's record of the training's microbatches at the steps of --cbs-steps (exp04_cbs.py), in the "
      "training's",
      '    # microbatch (todo5.md "ついでに記録するもの")',
      '    cbs = None',
      '    if args.cbs_steps:',
      '        cbs = exp04_cbs.Hooks(model, optimizers, batch_size=batch_size, train_steps=train_steps, steps=args.c'
      'bs_steps,',
      '                              out=args.cbs_out, print0=print0, ns_fn=zeropower_via_newtonschulz5, mb_seq=trai'
      'n_mbs)']),
    ((457, 458),
     ['    # exp04 TODO4: the initial parameters (todo4.md "seed"), before the clock starts',
      '    print0(f"todo4_init: seed:{args.seed} params_sha256:{params_sha256(model)}", console=True)'],
     ['    # exp04 TODO5: the initial parameters (todo4.md "seed"), before the clock starts',
      '    print0(f"todo5_init: seed:{args.seed} params_sha256:{params_sha256(model)}", console=True)']),
    ((502, None),
     [],
     ['        if cbs is not None:',
      '            cbs.begin_microbatches(step, len(inputs) // train_mbs, inputs, targets)']),
    ((504, None),
     [],
     ['            if cbs is not None:',
      '                cbs.after_microbatch(i)']),
    ((507, None),
     [],
     ['        # exp04 TODO3: before opt.step(), since muon_update overwrites p.grad',
      '        if cbs is not None:',
      '            cbs.before_opt_step(step)']),
    ((520, None),
     [],
     ['    if cbs is not None:',
      '        cbs.finish()']),
]


def test_the_copy_differs_from_train_small37_sweep_only_by_todo5_s_changes():
    """The arguments (mu, LR_ref, the aux rule, the record's steps and folder) and their checks, the settings rule with
    LR_ref and the aux rule, the record's import and hooks (at train_small37_cbs.py's places, in the training's
    microbatch), MuonH's mu, the two todo5 lines; nothing else."""
    got = T4T.hunks(SWEEP.read_text().splitlines(), MULR.read_text().splitlines())
    assert got == DIFF5


def test_the_hooks_are_where_train_small37_cbs_calls_them():
    """The record's calls, in the loop, in the order and places of train_small37_cbs.py (exp04 TODO3)."""
    def calls(path):
        return [ln.strip() for ln in path.read_text().splitlines() if re.search(r"\bcbs\.\w+\(", ln)]
    cbs = calls(EXP / "train_small37_cbs.py")
    mulr = calls(MULR)
    assert [c.replace("// mbs", "// train_mbs") for c in cbs] == mulr
    text = MULR.read_text()
    order = ["cbs.begin_microbatches(", ").backward()", "cbs.after_microbatch(i)", "dist.all_reduce(p.grad",
             "cbs.before_opt_step(step)", "set_hparams(step)\n        for opt in optimizers:", "cbs.finish()"]
    pos = [text.index(x, text.index("train_loader = distributed_data_generator(")) for x in order]
    assert pos == sorted(pos)


def copy_functions(path):
    """parse_args, val_step, REF_BATCH, batch_hparams and params_sha256 of a copy."""
    ns = dict(argparse=argparse, hashlib=hashlib, math=math, torch=torch, re=re)
    exec(T2T.between(path, "def parse_args(argv):", "\nargs = parse_args(sys.argv[1:])"), ns)
    return ns


FN4, FN5 = T4T.FN, copy_functions(MULR)


def test_parse_args_defaults_are_todo4_s():
    a, b = FN5["parse_args"]([]), FN4["parse_args"]([])
    assert {k: v for k, v in vars(a).items() if k not in ("muon_mu", "muon_lr_ref", "aux_lr_rule", "cbs_steps",
                                                          "cbs_out")} == vars(b)
    assert (a.muon_mu, a.muon_lr_ref, a.aux_lr_rule, a.cbs_steps, a.cbs_out) == (0.95, 0.018, "sqrt", (), None)


@pytest.mark.parametrize("run", [C.scan_run(950, "0.036"), C.scan_run(0, "0.06957"), C.Run(950, "0.01800", 65536, 5525,
                                                                                          1, "ref"),
                                 C.Run(0, "0.1135", 2097152, 750, 2)])
def test_parse_args_of_a_todo5_run(run):
    a = FN5["parse_args"](run.train_args())
    assert (a.num_layers, a.model_dim, a.batch_size, a.schedule_tokens, a.train_steps, a.val_every_tokens,
            a.microbatch, a.batch_rule, a.seed, a.muon_mu, a.muon_lr_ref, a.aux_lr_rule, a.cbs_steps) == \
        (8, 384, run.batch, run.K * run.batch, run.K, 65_536_000, 64, "todo4", run.seed, run.mu, float(run.lr),
         run.aux, ())


@pytest.mark.parametrize("argv", [
    ["--muon-mu", "1"], ["--muon-mu", "1.5"], ["--muon-mu", "-0.1"], ["--muon-mu", "nan"],
    ["--muon-lr-ref", "0"], ["--muon-lr-ref", "-0.01"], ["--muon-lr-ref", "inf"], ["--muon-lr-ref", "nan"],
    ["--aux-lr-rule", "ref"], ["--aux-lr-rule", "half", "--batch-rule", "todo4"],
    ["--cbs-steps", "0", "--cbs-out", "/x"], ["--cbs-steps", "3,2", "--cbs-out", "/x"],
    ["--cbs-steps", "2,2", "--cbs-out", "/x"], ["--cbs-steps", "a", "--cbs-out", "/x"],
    ["--cbs-steps", "1,", "--cbs-out", "/x"], ["--cbs-steps", "3250", "--cbs-out", "/x"],
    ["--cbs-steps", "5"], ["--cbs-out", "/x"], ["--cbs-steps", "5", "--cbs-out", "/x", "3"]])
def test_parse_args_stops_on_a_wrong_argument(argv, capsys):
    with pytest.raises(SystemExit):
        FN5["parse_args"](argv)
    capsys.readouterr()


def test_parse_args_of_the_record():
    a = FN5["parse_args"](["--schedule-tokens", "400031744", "--cbs-steps", "95,190,762", "--cbs-out", "/x"])
    assert (a.cbs_steps, a.cbs_out, a.train_steps) == ((95, 190, 762), "/x", 763)
    assert FN5["parse_args"](["--muon-mu", "0"]).muon_mu == 0.0
    assert FN5["parse_args"](["--muon-mu", "0.000"]).muon_mu == 0.0
    assert FN5["parse_args"](["--muon-mu", "0.950"]).muon_mu == 0.95


@pytest.mark.parametrize("argv, imported", [([], False), (["--cbs-steps", "95", "--cbs-out", "/x"], True)])
def test_exp04_cbs_is_imported_only_with_the_record(argv, imported):
    lines = T2T.between(MULR, "args = parse_args(sys.argv[1:])", "\n\n\n")
    fake_sys = SimpleNamespace(argv=["train_small37_mulr.py", *argv], path=[])
    ns = dict(parse_args=FN5["parse_args"], sys=fake_sys, Path=Path, __file__=str(MULR))
    exec(lines, ns)
    assert ("exp04_cbs" in ns) is imported and fake_sys.path == ([str(EXP)] if imported else [])


ALL_BATCHES = (32768,) + C.BATCHES


def test_the_settings_rule_by_default_is_todo4_s_exactly():
    """mulr's batch_hparams with its defaults (LR_ref 0.018, aux sqrt) gives sweep's values, == on every float, under
    both rules and at every batch."""
    for b in ALL_BATCHES:
        for rule in ("none", "todo4"):
            assert FN5["batch_hparams"](b, rule) == FN4["batch_hparams"](b, rule)
            assert FN5["batch_hparams"](b, rule, 0.018, "sqrt") == FN4["batch_hparams"](b, rule)
            assert FN5["batch_hparams"](b, rule, float("0.01800"), "sqrt") == FN4["batch_hparams"](b, rule)


@pytest.mark.parametrize("lr", ["0.009000", "0.01800", "0.03600", "0.05091", "0.06957", "0.1135", "1.728"])
def test_lr_ref_changes_muonh_s_lr_only_and_the_tools_compute_it_as_the_training(lr):
    for b in ALL_BATCHES:
        base, hp = FN5["batch_hparams"](b, "todo4"), FN5["batch_hparams"](b, "todo4", float(lr), "sqrt")
        assert {k for k in hp if hp[k] != base[k]} <= {"muon_lr"}
        assert hp["muon_lr"] == float(lr) * math.sqrt(b / REF)
        if b in C.BATCHES:
            for aux in C.AUX_RULES:
                assert C.batch_hparams(b, Decimal(lr), aux) == FN5["batch_hparams"](b, "todo4", float(lr), aux)
    # rule none: MuonH's LR is LR_ref itself (no batch moves it)
    assert FN5["batch_hparams"](65536, "none", float(lr))["muon_lr"] == float(lr)


def test_the_aux_rule_ref_changes_the_three_adamw_lrs_only():
    literal = dict(adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195)
    for b in ALL_BATCHES:
        sq, rf = FN5["batch_hparams"](b, "todo4", 0.018, "sqrt"), FN5["batch_hparams"](b, "todo4", 0.018, "ref")
        changed = {k for k in sq if sq[k] != rf[k]}
        assert changed == (set() if b == REF else set(literal))
        assert {k: rf[k] for k in literal} == literal
        assert rf["adam_beta2"] == sq["adam_beta2"] == 0.95 ** (b / REF) and rf["muon_lr"] == sq["muon_lr"]
    assert FN5["batch_hparams"](65536, "none", 0.018, "ref") == FN5["batch_hparams"](65536, "none")


# ----------------------------------------------------------------------------- 2. training on the CPU

def run5(path, K_steps=0, *, argv=(), rule_batch=REF, batch_size=B_TINY, train_mbs=MBS, val_mbs=MBS, torch_seed=0,
         sections=("seed", "init", "opt", "sched", "loop")):
    """A copy's seed, init, optimizers, schedule (with the record's hooks in mulr) and training loop for a 2-layer
    model on the CPU, with the args the copy's own parse_args makes of argv (as test_exp04_todo4.run4)."""
    fn = FN5 if path == MULR else FN4
    args = fn["parse_args"](list(argv))
    torch.manual_seed(torch_seed)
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
    if path == MULR:
        hp = fn["batch_hparams"](rule_batch, args.batch_rule, args.muon_lr_ref, args.aux_lr_rule)
    else:
        hp = fn["batch_hparams"](rule_batch, args.batch_rule)
    ns = dict(model=model, torch=T4T.Torch4(events), time=time, dist=FAKE_DIST, AdamW=AdamW, MuonH=optim["MuonH"],
              zeropower_via_newtonschulz5=optim["zeropower_via_newtonschulz5"], train_steps=K_steps,
              batch_size=batch_size, mbs=val_mbs, train_mbs=train_mbs, val_tokens=4 * SEQ, print0=print0,
              val_inputs=val[:-1].to(torch.int32).view(-1, SEQ), val_targets=val[1:].view(-1, SEQ),
              distributed_data_generator=lambda pattern, bs: T2T.batches(), args=args, hp=hp, json=json,
              Fraction=Fraction, REF_BATCH=fn["REF_BATCH"], params_sha256=fn["params_sha256"],
              val_step=fn["val_step"], exp04_cbs=X)
    for name in sections:
        exec(compile(T2T.between(path, *T4T.SECTIONS4[name]), str(path), "exec"), ns)
    final = ([p.detach().clone() for p in model.parameters()],
             [copy.deepcopy(o.state_dict()) for o in ns.get("optimizers", [])])
    return SimpleNamespace(events=events, snaps=snaps, final=final, rng=torch.get_rng_state(), model=model, ns=ns,
                           text="".join(s + "\n" for k, s in events if k == "print").encode())


NEW_KEYS = ("muon_lr_ref", "aux_lr_rule", "cbs_steps")


def same_training(a, b):
    """Parameters, optimizer state, every val loss and the snapshots at the vals, and the random state: bit for bit."""
    assert T2T.same(a.final, b.final) and torch.equal(a.rng, b.rng)
    assert T2T.val_losses(a.events) == T2T.val_losses(b.events)
    assert sorted(a.snaps) == sorted(b.snaps)
    for s in a.snaps:
        assert T2T.same(a.snaps[s], b.snaps[s])


@pytest.mark.parametrize("rule_batch", [REF, 65536, 2097152])
def test_the_defaults_train_as_train_small37_sweep_bit_for_bit(rule_batch):
    """mu 0.95, LR_ref 0.018 and aux sqrt by default: TODO4's parameters, optimizer state, val losses and random
    state, at batch 524,288 (kappa = 1) and at kappa = 1/8 and 4 (the request's 1.6: one kappa != 1 at least); the
    settings line is TODO4's with the three new keys; the initial parameters are TODO4's."""
    argv = ["--batch-rule", "todo4", "--seed", "2", "--val-every-tokens", str(20 * B_TINY)]
    old, new = run5(SWEEP, 60, argv=argv, rule_batch=rule_batch), run5(MULR, 60, argv=argv, rule_batch=rule_batch)
    same_training(old, new)
    assert [s for s, _, _ in T2T.val_losses(new.events)] == ["0", "20", "40", "60"]
    hp4, hp5 = C4.hparams_line(old.text), C.hparams_line(new.text)
    assert {k: v for k, v in hp5.items() if k not in NEW_KEYS} == hp4
    assert (hp5["muon_lr_ref"], hp5["aux_lr_rule"], hp5["cbs_steps"]) == (0.018, "sqrt", [])
    assert C.init_line(new.text) == C4.init_line(old.text) and C.init_line(new.text)["seed"] == "2"
    assert hp5["muonh"][0]["lr"] == 0.018 * math.sqrt(rule_batch / REF) and hp5["muonh"][0]["mu"] == 0.95


def test_the_explicit_defaults_of_a_todo5_run_train_as_todo4_bit_for_bit():
    """The arguments the run tool gives beta 0.95's 1x run (--muon-mu 0.950 --muon-lr-ref 0.01800 --aux-lr-rule
    sqrt) are TODO4's run."""
    argv = ["--batch-rule", "todo4", "--seed", "2"]
    run = C.scan_run(950, "0.018")
    extra = run.train_args()[run.train_args().index("--muon-mu"):]
    assert extra == ["--muon-mu", "0.950", "--muon-lr-ref", "0.01800", "--aux-lr-rule", "sqrt"]
    same_training(run5(SWEEP, 30, argv=argv), run5(MULR, 30, argv=argv + extra))


def groups(r):
    o1, o2 = r.ns["optimizers"]
    strip = lambda g: {k: v for k, v in g.items() if k != "params"}  # noqa: E731
    return [strip(g) for g in o1.param_groups], [strip(g) for g in o2.param_groups]


OPT = ("seed", "init", "opt")


@pytest.mark.parametrize("rule_batch", [REF, 65536])
@pytest.mark.parametrize("extra", [["--muon-mu", "0"], ["--muon-lr-ref", "0.05"],
                                   ["--muon-mu", "0", "--muon-lr-ref", "0.05"]])
def test_mu_and_lr_ref_leave_the_adamw_unchanged(rule_batch, extra):
    """The AdamW's groups (LRs, betas, eps, weight decay, cooldown, flags) are the defaults' exactly; MuonH's group has
    the new mu and LR_ref x sqrt(kappa)."""
    argv = ["--batch-rule", "todo4", "--seed", "2"]
    base, new = run5(MULR, argv=argv, rule_batch=rule_batch, sections=OPT), \
        run5(MULR, argv=argv + extra, rule_batch=rule_batch, sections=OPT)
    assert groups(new)[0] == groups(base)[0]
    (m_base,), (m_new,) = groups(base)[1], groups(new)[1]
    assert m_new["mu"] == (0.0 if "--muon-mu" in extra else 0.95)
    lr = 0.05 if "--muon-lr-ref" in extra else 0.018
    assert m_new["lr"] == m_new["initial_lr"] == lr * math.sqrt(rule_batch / REF)
    assert {k for k in m_new if m_new[k] != m_base[k]} <= {"mu", "lr", "initial_lr"}


def test_after_one_step_the_adamw_s_parameters_do_not_see_mu_or_lr_ref():
    """One training step from the same initial parameters: the parameters the AdamW trains (the embedding, the head,
    the scalars) are the same bit for bit with mu 0 and LR_ref 0.05; the matrices MuonH trains are not."""
    argv = ["--batch-rule", "todo4", "--seed", "2"]
    base, new = run5(MULR, 1, argv=argv), run5(MULR, 1, argv=argv + ["--muon-mu", "0", "--muon-lr-ref", "0.05"])
    names = [n for n, _ in base.model.named_parameters()]
    muonh = {n for n, p in base.model.named_parameters() if n.startswith("blocks.") and p.ndim == 2}
    assert muonh and len(muonh) < len(names)
    for n, a, b in zip(names, base.final[0], new.final[0]):
        assert torch.equal(a, b) is (n not in muonh), n


@pytest.mark.parametrize("rule_batch", [REF, 65536])
def test_the_aux_rule_ref_changes_the_three_adamw_lrs_only_in_the_optimizers(rule_batch):
    argv = ["--batch-rule", "todo4", "--seed", "2"]
    sq, rf = run5(MULR, argv=argv, rule_batch=rule_batch, sections=OPT), \
        run5(MULR, argv=argv + ["--aux-lr-rule", "ref"], rule_batch=rule_batch, sections=OPT)
    assert groups(rf)[1] == groups(sq)[1]
    for g_sq, g_rf, lit in zip(groups(sq)[0], groups(rf)[0], (0.910, 0.0064, 0.0195)):
        assert g_rf["lr"] == g_rf["initial_lr"] == lit
        assert {k for k in g_rf if g_rf[k] != g_sq[k]} == (set() if rule_batch == REF else {"lr", "initial_lr"})
        assert g_rf["betas"] == g_sq["betas"] == (0.8, 0.95 ** (rule_batch / REF))


def optimizer_namespace(path=MULR):
    ns = dict(torch=torch, Tensor=Tensor, dist=FAKE_DIST)
    src = T2T.between(path, "def zeropower_via_newtonschulz5",
                      "########################################\n#                Setup")
    exec(src.replace("@torch.compile\n", ""), ns)
    return ns


def hyperball(p, u, lr, eps=1e-10):
    """#37's Hyperball step, written out: p - lr u |p| / |u|, put back on the sphere of radius |p|."""
    p_norm, u_norm = p.norm(), u.norm()
    new = p - lr * u * p_norm / torch.clamp(u_norm, min=eps)
    return new / torch.clamp(new.norm(), min=eps) * p_norm


def test_mu_0_is_newton_schulz_and_the_hyperball_on_the_current_gradient():
    """MuonH with mu = 0, four steps with a new gradient each: the Newton-Schulz input is the step's gradient itself
    (torch.equal), and the parameters are the Hyperball step of NS(gradient) x max(1, rows / cols)^0.5, bit for bit
    (no tolerance: with weight 1 lerp_ gives its end exactly, and with weight 0 its start). With mu = 0.95 the input
    is not the gradient from the second step on (the test can tell the two apart)."""
    for mu, plain in ((0.0, True), (0.95, False)):
        ns = optimizer_namespace()
        ns_fn = ns["zeropower_via_newtonschulz5"]
        seen = []

        def recording(G, ns_fn=ns_fn, seen=seen):
            seen.append(G.clone())
            return ns_fn(G)
        ns["zeropower_via_newtonschulz5"] = recording
        gen = torch.Generator().manual_seed(7)
        params = [torch.nn.Parameter(torch.randn(shape, generator=gen)) for shape in ((12, 6), (6, 12), (8, 8))]
        opt = ns["MuonH"](list(params), lr=0.03, mu=mu)
        for step in range(4):
            grads = [torch.randn(p.shape, generator=gen) for p in params]
            want = []
            for p, g in zip(params, grads):
                p.grad = g.clone()
                u = ns_fn(g.clone()) * max(1, g.size(-2) / g.size(-1)) ** 0.5
                want.append(hyperball(p.detach().clone(), u, 0.03))
            seen.clear()
            opt.step()
            # MuonH sorts its parameters by size (largest first): match the inputs by shape and value
            by_input = {i: any(torch.equal(s, g) for s in seen) for i, g in enumerate(grads)}
            if plain:
                assert all(by_input.values()) and len(seen) == 3
                for p, w in zip(params, want):
                    assert torch.equal(p.detach(), w)
            elif step > 0:
                assert not any(by_input.values())


@pytest.fixture(scope="module")
def tiny5(tmp_path_factory):
    """mulr at mu 0.95 and at mu 0, without and with the record at todo3.md's points of K = 60 (run once)."""
    out = tmp_path_factory.mktemp("cbs5")
    pts = ",".join(map(str, T3T.TINY_POINTS))
    argv = ["--batch-rule", "todo4", "--seed", "2"]
    res = {}
    for mu in ("0.95", "0"):
        a = argv + ["--muon-mu", mu]
        res[mu] = (run5(MULR, 60, argv=a), run5(MULR, 60, argv=a + ["--cbs-steps", pts, "--cbs-out",
                                                                       str(out / f"mu{mu}")]))
    return SimpleNamespace(res=res, out=out)


def own_lines(r):
    """The training's own lines and synchronizes (numbers masked), without the record's lines and the settings line
    (whose cbs_steps differs by design)."""
    out = []
    for k, s in r.events:
        s = "" if s is None else str(s)  # the CUDA seed's event holds the seed (an int)
        if not s.startswith(("muonh_cbs", "todo5_hparams")):
            out.append((k, re.sub(r"[0-9.]+", "#", s)))
    return out


@pytest.mark.parametrize("mu", ["0.95", "0"])
def test_the_record_changes_nothing_of_the_training(tiny5, mu):
    """Parameters, optimizer state, every val loss, the snapshots and the random state: the same bit for bit with and
    without the record (todo5.md "ついでに記録するもの"; todo3.md "記録が学習を変えないこと"), at mu 0.95 and at 0."""
    plain, rec = tiny5.res[mu]
    same_training(plain, rec)
    assert own_lines(plain) == own_lines(rec)
    hp_plain, hp_rec = C.hparams_line(plain.text), C.hparams_line(rec.text)
    assert {k: v for k, v in hp_rec.items() if k != "cbs_steps"} == {k: v for k, v in hp_plain.items()
                                                                     if k != "cbs_steps"}
    assert hp_plain["cbs_steps"] == [] and hp_rec["cbs_steps"] == list(T3T.TINY_POINTS)
    rows = T3T.rows_of(tiny5.out / f"mu{mu}")
    assert [r["step"] for r in rows] == list(T3T.TINY_POINTS)
    assert all(r["beta"] == float(mu) and r["mb_seq"] == MBS and r["K"] == r["step"] + 1 for r in rows)
    summary = json.loads((tiny5.out / f"mu{mu}" / "cbs_summary.json").read_text())
    assert summary["finished"] is True and summary["errors"] == []
    assert not any(s.startswith("muonh_cbs") for k, s in plain.events if k == "print")


def test_mu_0_trains_otherwise_than_mu_095(tiny5):
    assert not T2T.same(tiny5.res["0"][0].final[0], tiny5.res["0.95"][0].final[0])


@pytest.mark.parametrize("run", [C.scan_run(950, "0.018"), C.scan_run(950, "0.036"), C.scan_run(0, "0.06957"),
                                 C.scan_run(0, "0.1135"), C.Run(950, "0.01800", 65536, 5525, 1, "ref"),
                                 C.Run(0, "0.05400", 2097152, 750, 2), C.Run(0, "0.05400", 131072, 100, 1, "ref")])
def test_the_settings_line_of_a_run_is_the_tools_expectation(run):
    """The copy's todo5_hparams line for a run's arguments is what todo5_common expects of that run (the record's
    check compares the two): mu, LR_ref, the aux rule, the batch."""
    assert run.problems() == []
    r = run5(MULR, argv=run.train_args(), rule_batch=run.batch, batch_size=run.batch, train_mbs=run.microbatch,
             val_mbs=64, sections=OPT)
    assert C.hparams_line(r.text) == C.expected_hparams_line(run)
    assert C.settings_hash(run) == K.sha256_bytes(json.dumps(C.hparams_line(r.text), sort_keys=True).encode())


def test_the_todo5_lines_are_read_by_the_tools_and_the_init_is_todo4_s():
    """todo5_hparams then todo5_init, once each, not malformed exp04 lines for TODO2's reader; mu 0 starts from TODO4's
    initial parameters at the same seed (the same SHA-256 as train_small37_sweep.py's)."""
    r = run5(MULR, 3, argv=["--batch-rule", "todo4", "--seed", "2", "--muon-mu", "0"])
    text = r.text.decode()
    assert text.count("todo5_init: ") == 1 and text.count("todo5_hparams: ") == 1 and "todo4_" not in text
    order = [s.split(":")[0] for k, s in r.events if k == "print" and s.startswith("todo5_")]
    assert order == ["todo5_hparams", "todo5_init"]
    timing = T2.read_timing(r.text)
    assert timing["malformed"] == [] and [v["step"] for v in timing["vals"]] == [0, 3]
    init4 = run5(SWEEP, argv=["--seed", "2"], sections=("seed", "init"), torch_seed=5)
    assert C.init_line(r.text)["params_sha256"] == FN4["params_sha256"](init4.model)


# ----------------------------------------------------------------------------- 3. LR_ref, runs and names

@pytest.mark.parametrize("value, text", [
    ("0.018", "0.01800"), (0.018, "0.01800"), (Decimal("0.018"), "0.01800"), ("0.0360", "0.03600"),
    ("0.0123450", "0.01235"), ("0.0123449", "0.01234"), ("0.0509116882454314", "0.05091"), ("0.099995", "0.1000"),
    ("0.0099995", "0.01000"), ("9.9995", "10.00"), ("1.728", "1.728"), ("0.00001234567", "0.00001235"),
    ("999.94", "999.9")])
def test_lr_text_rounds_half_up_to_4_significant_digits(value, text):
    """The user's answer of 2026-12-18: decimal ROUND_HALF_UP to 4 significant digits, trailing zeros kept."""
    assert C.lr_text(value) == text and Decimal(text) == C.lr4(value)


@pytest.mark.parametrize("value", ["0", "-0.01", "nan", "inf", "999.95", "1000", 0.0])
def test_lr_text_refuses_what_has_no_spelling(value):
    with pytest.raises((K.ToolError, ValueError, ArithmeticError)):
        C.lr_text(value)


def test_the_multiples():
    """Q2: a multiple of a rounded LR_ref, rounded again; sqrt(2) to 50 digits."""
    assert C.lr_times("0.03600", C.sqrt2()) == Decimal("0.05091")
    assert C.lr_times("0.02000", "0.375") == Decimal("0.007500") and format(C.lr_times("0.02000", "0.375"), "f") == \
        "0.007500"
    assert C.lr_times("0.02319", 3) == Decimal("0.06957") and C.lr_times("0.02319", "1.5") == Decimal("0.03479")
    assert C.lr_times("0.02319", 6) == Decimal("0.1391") and C.lr_times("0.01800", "0.5") == Decimal("0.009000")
    assert C.lr_times("0.08028", C.sqrt2()) == Decimal("0.1135")
    with localcontext() as ctx:
        ctx.prec = 60
        assert abs(C.sqrt2() ** 2 - 2) < Decimal("1e-48")


def test_names_roles_and_arguments():
    r = C.scan_run(950, "0.036")
    assert (r.role, r.name, C.run_id(r, 1)) == ("lrscan", "mu0950_lr0p03600_b524288_k763_s2",
                                                "exp04-todo5-mu0950_lr0p03600_b524288_k763_s2_a1")
    assert C.run_id(C.scan_run(0, "0.06957"), 2) == "exp04-todo5-mu0000_lr0p06957_b524288_k763_s2_a2"
    assert C.run_id(C.scan_run(950, "0.009"), 1) == "exp04-todo5-mu0950_lr0p009000_b524288_k763_s2_a1"
    assert C.run_id(C.scan_run(0, "1.728"), 1) == "exp04-todo5-mu0000_lr1p728_b524288_k763_s2_a1"
    ref = C.Run(950, "0.01800", 65536, 5525, 1, "ref")
    assert C.run_id(ref, 1) == "exp04-todo5-mu0950_lr0p01800_b65536_auxref_k5525_s1_a1" and ref.role is None
    assert C.Run(950, "0.03600", REF, 763, 2, "ref").role is None and C.Run(950, "0.03600", REF, 763, 1).role is None
    assert r.train_args() == [
        "--num-layers", "8", "--model-dim", "384", "--batch-size", "524288", "--schedule-tokens", str(763 * REF),
        "--val-every-tokens", "65536000", "--microbatch", "64", "--batch-rule", "todo4", "--seed", "2",
        "--muon-mu", "0.950", "--muon-lr-ref", "0.03600", "--aux-lr-rule", "sqrt"]
    assert C.scan_run(0, "0.1").train_args()[-6:] == ["--muon-mu", "0.000", "--muon-lr-ref", "0.1000",
                                                      "--aux-lr-rule", "sqrt"]
    assert (C.mu_text(950), C.mu_text(0), C.mu_value(950), C.mu_value(0)) == ("0.950", "0.000", 0.95, 0.0)


def test_parse_run_id_round_trip_and_one_spelling():
    for run in (C.scan_run(950, "0.036"), C.scan_run(0, "0.1135"), C.Run(950, "0.01800", 65536, 5525, 1, "ref"),
                C.Run(0, "12.34", 2097152, 750, 2), C.scan_run(950, "0.00001235")):
        for a in (1, 7, 99):
            assert C.parse_run_id(C.run_id(run, a)) == (run, a)
    for bad in ("exp04-todo5-mu0950_lr0p0360_b524288_k763_s2_a1", "exp04-todo5-mu0950_lr0p036000_b524288_k763_s2_a1",
                "exp04-todo5-mu0950_lr0.03600_b524288_k763_s2_a1", "exp04-todo5-mu950_lr0p03600_b524288_k763_s2_a1",
                "exp04-todo5-mu0950_lr00p03600_b524288_k763_s2_a1", "exp04-todo5-mu0950_lr0p03600_b0524288_k763_s2_a1",
                "exp04-todo5-mu0950_lr0p03600_b524288_k763_s2_a0", "exp04-todo5-mu0950_lr0p03600_b524288_k763_s2",
                "exp04-todo5-mu0950_lr0p03600_b524288_auxsqrt_k763_s2_a1",
                "exp04-todo5-mu0950_lr0p03600_b524288_k763_s2_auxref_a1", "exp04-todo4-b524288_k763_s2_a1",
                "exp04-todo5-mu0950_lr1000_b524288_k763_s2_a1", "", None):
        assert C.parse_run_id(bad) is None, bad


def test_runs_that_differ_only_in_lr_never_share_a_name():
    """Every 4-digit LR_ref from 1e-5 to 1000 (36,000 values): one name each, and the name gives the value back."""
    seen = {}
    for k in range(-5, 3):
        for m in range(1000, 10000, 2):
            lr = C.lr_text(Decimal(m).scaleb(k - 3))
            name = C.scan_run(950, lr).name
            assert name not in seen, (lr, seen.get(name))
            seen[name] = lr
            assert C.parse_run_id(f"exp04-todo5-{name}_a1")[0].lr == lr
    assert len(seen) == 8 * 4500


def test_the_problems_of_a_run():
    assert C.scan_run(950, "0.036").problems() == [] and C.scan_run(0, "300.0").problems() == []
    assert C.Run(500, "0.03600", REF, 763, 2).problems()  # mu 0.5 is not todo5.md's
    assert C.Run(950, "0.036", REF, 763, 2).problems()  # not the one spelling
    assert C.Run(950, "0.03600", 32768, 100, 1).problems()  # not a TODO5 batch
    assert C.Run(950, "0.03600", REF, 763, 3).problems() and C.Run(950, "0.03600", REF, 763, 2, "half").problems()
    assert C.Run(950, "0.03600", 65536, 110, 1).problems() and C.Run(950, "0.03600", REF, 2300, 1).problems()
    assert C.Run(0, "0.03600", REF, 3050, 1).problems() == [] and C.Run(0, "0.03600", REF, 3075, 1).problems()
    assert C.Run(950, "0.00001235", 2097152, 550, 2, "ref").problems() == []  # the longest id fits W&B's 64


def test_k_max_by_mu():
    """todo5.md "Kの決め方": 1.2e9 tokens for beta 0.95, 1.6e9 for beta 0, cut to a multiple of 25."""
    assert {b: C.k_max(950, b) for b in C.BATCHES} == {b: C4.k_max(b) for b in C.BATCHES}
    assert {b: C.k_max(0, b) for b in C.BATCHES} == {65536: 24400, 131072: 12200, 262144: 6100, 524288: 3050,
                                                     1048576: 1525, 2097152: 750}


def test_the_time_estimate_and_the_cap_are_todo4_s():
    for run in (C.scan_run(950, "0.036"), C.scan_run(0, "0.06957"), C.Run(0, "0.05400", 65536, 24400, 1)):
        t4 = C4.Run(run.batch, run.K, run.seed)
        assert run.estimate_s() == t4.estimate_s() and run.cap_s() == t4.cap_s() and run.val_steps() == \
            t4.val_steps()
    assert C.scan_run(950, "0.036").cap_s() == 3600
    assert C.scan_run(950, "0.036").val_steps() == [0, 125, 250, 375, 500, 625, 750, 763]


# ----------------------------------------------------------------------------- 4. the plan (todo5_lr.py)

REF_PT = dict(run_id=C.TODO4_REF_ID, mu1000=950, lr="0.01800", L_text="3.88474", state="complete", status="complete",
              params_sha256=SHA_REF, gpu_name=GPU40, elapsed_s=898.9, source="todo4")


def entry(mu, lr, L=None, state="complete", status=None, attempt=1):
    """(Run, read_runs' entry) of one stage 1 run."""
    run = C.scan_run(mu, lr)
    rid = C.run_id(run, attempt)
    status = status or dict(complete="complete", diverged="diverged", running="running", retry="interrupted",
                            failed="oom")[state]
    rec = dict(gpu_name=GPU40, elapsed_s=905.0, params_sha256=SHA_REF)
    return run, dict(run=run, run_id=rid, status=status, L_text=L if state == "complete" else None, record=rec,
                     state=state, trials=[rid])


def plan(*entries, ref=REF_PT):
    return PL.compute(ref, dict(entries))


def nxt(res):
    assert res["state"] == "next", res
    q = res["next"][0]
    return q["mu"], q["lr"], q["kind"]


def bowl(best, c, w=0.012, div=None):
    """A known curve of the LR: c + w (log2 LR - log2 best)^2 as the log prints it; diverged above div."""
    return lambda lr: "div" if div is not None and lr > div else f"{c + w * (math.log2(lr) - math.log2(best)) ** 2:.5f}"


def simulate(f95, f0, ref=REF_PT, limit=40):
    """The plan run to its end: f(LR) gives each run's end (a loss text, "div" or "nan")."""
    runs, seq = {}, []
    for _ in range(limit):
        res = PL.compute(ref, runs)
        if res["state"] != "next":
            return seq, res, runs
        q = res["next"][0]
        v = (f95 if q["mu1000"] == 950 else f0)(float(q["lr"]))
        if v == "div":
            run, e = entry(q["mu1000"], q["lr"], state="diverged")
        elif v == "nan":
            run, e = entry(q["mu1000"], q["lr"], state="diverged", status="nonfinite")
        else:
            run, e = entry(q["mu1000"], q["lr"], v)
        runs[run] = e
        seq.append((q["mu"], q["lr"], q["kind"]))
    raise AssertionError("the plan did not end")


B95, B0 = "0.950", "0.000"


def test_the_first_run_is_beta_095_at_2x_and_beta_0_waits():
    res = plan()
    assert nxt(res) == (B95, "0.03600", "2x") and res["betas"][B0]["state"] == "not_started"
    assert res["betas"][B95]["points"][0]["kind"] == "1x" and res["betas"][B95]["points"][0]["source"] == "todo4"
    q = res["next"][0]
    assert (q["batch"], q["K"], q["seed"], q["aux"], q["role"]) == (REF, 763, 2, "sqrt", "lrscan")


def test_a_2x_better_than_1x_gives_4x():  # (a)
    assert nxt(plan(entry(950, "0.036", "3.88400"))) == (B95, "0.07200", "4x")


@pytest.mark.parametrize("two", [entry(950, "0.036", "3.89000"), entry(950, "0.036", "3.88474"),
                                 entry(950, "0.036", state="diverged"),
                                 entry(950, "0.036", state="diverged", status="nonfinite")])
def test_a_2x_not_better_than_1x_gives_half(two):  # (b), and an equal 2x is not better
    assert nxt(plan(two)) == (B95, "0.009000", "0.5x")


def test_an_edge_above_adds_two_doublings_and_then_is_marked_edge():  # (c), (d)
    f = lambda lr: f"{3.88 - 0.004 * math.log2(lr / 0.036):.5f}"  # noqa: E731  (better at every larger LR)
    seq, res, _ = simulate(f, bowl(0.5, 3.89))
    assert seq[:4] == [(B95, "0.03600", "2x"), (B95, "0.07200", "4x"), (B95, "0.1440", "double"),
                       (B95, "0.2880", "double")]
    b = res["betas"][B95]
    assert (b["optimum"], b["marks"], b["method"]) == ("0.2880", ["edge"], "edge_high")
    assert seq[4:7] == [(B0, "0.8640", "3x"), (B0, "0.4320", "1.5x"), (B0, "1.728", "6x")]


def test_an_edge_below_adds_two_halvings_and_then_is_marked_edge():
    f = lambda lr: f"{3.88 + 0.004 * math.log2(lr / 0.009):.5f}"  # noqa: E731  (better at every smaller LR)
    seq, res, _ = simulate(f, bowl(0.01, 3.89))
    assert seq[:4] == [(B95, "0.03600", "2x"), (B95, "0.009000", "0.5x"), (B95, "0.004500", "half"),
                       (B95, "0.002250", "half")]
    b = res["betas"][B95]
    assert (b["optimum"], b["marks"], b["method"]) == ("0.002250", ["edge"], "edge_low")
    assert res["reuse"]["decision"] == "remeasure"


def test_one_doubling_that_is_worse_gives_the_parabola():
    seq, res, _ = simulate(lambda lr: {0.036: "3.88000", 0.072: "3.87500", 0.144: "3.88200"}[lr], bowl(0.05, 3.89))
    assert seq[:3] == [(B95, "0.03600", "2x"), (B95, "0.07200", "4x"), (B95, "0.1440", "double")]
    b = res["betas"][B95]
    assert b["method"] == "parabola" and b["parabola"]["points"] == ["0.03600", "0.07200", "0.1440"]


def test_an_upper_neighbour_that_diverged_gives_sqrt2_once():  # (e)
    res = plan(entry(950, "0.036", "3.88400"), entry(950, "0.072", state="diverged"))
    assert nxt(res) == (B95, "0.05091", "sqrt2")
    assert "rule 3" in res["next"][0]["reason"]


def test_sqrt2_diverged_too_fixes_the_best_marked_upper_diverged():  # (f)
    res = plan(entry(950, "0.036", "3.88400"), entry(950, "0.072", state="diverged"),
               entry(950, "0.05091", state="diverged"), )
    b = res["betas"][B95]
    assert (b["state"], b["optimum"], b["marks"], b["method"]) == ("fixed", "0.03600", ["upper_diverged"],
                                                                   "upper_diverged")
    assert nxt(res) == (B0, "0.1080", "3x")


def test_sqrt2_the_best_fixes_it_marked_upper_diverged():  # (g)
    res = plan(entry(950, "0.036", "3.88400"), entry(950, "0.072", state="diverged"), entry(950, "0.05091", "3.88000"))
    b = res["betas"][B95]
    assert (b["optimum"], b["marks"], b["method"]) == ("0.05091", ["upper_diverged"], "upper_diverged")


def test_sqrt2_complete_and_not_the_best_gives_the_parabola():
    res = plan(entry(950, "0.036", "3.88400"), entry(950, "0.072", state="diverged"), entry(950, "0.05091", "3.88900"))
    b = res["betas"][B95]
    assert b["method"] == "parabola" and b["parabola"]["points"] == ["0.01800", "0.03600", "0.05091"]
    assert b["marks"] == []


B0_95 = (entry(950, "0.036", "3.89000"), entry(950, "0.009", "3.89500"))  # beta 0.95: the 1x is the best


def opt95_of(*entries):
    return plan(*entries)["betas"][B95]["optimum"]


@pytest.mark.parametrize("pts, words", [
    # (h) the neighbour below the best diverged: stop and ask, also when rule 2 or 3 would apply (rule 4 first)
    ([("1.5x", None), ("3x", "3.88000"), ("6x", "3.89000")], "rule 4"),
    ([("1.5x", None), ("3x", "3.88000"), ("6x", None)], "rule 4"),
    ([("1.5x", "3.89000"), ("3x", None), ("6x", "3.88000")], "rule 4"),
])
def test_a_lower_neighbour_that_diverged_stops_and_asks_first(pts, words):  # (h)
    opt95 = Decimal(opt95_of(*B0_95))
    factor = {"1.5x": "1.5", "3x": "3", "6x": "6"}
    entries = [entry(0, C.lr_times(opt95, factor[k]), L, state="complete" if L else "diverged") for k, L in pts]
    res = plan(*B0_95, *entries)
    assert res["state"] == "consult" and res["next"] == []
    assert words in res["consult"][0] and "stop and ask" in res["consult"][0]


def test_all_three_beta_0_points_diverged_gives_0_75x_then_0_375x():  # (i)
    opt95 = opt95_of(*B0_95)
    assert opt95 == "0.02013"
    base = [entry(0, lr, state="diverged") for lr in ("0.06039", "0.03020", "0.1208")]  # 3x, 1.5x (0.030195), 6x
    assert plan(*B0_95, *base[:2])["next"][0]["lr"] == "0.1208"
    res = plan(*B0_95, *base)
    assert nxt(res) == (B0, "0.01510", "0.75x")  # 0.0150975, half up
    # the 0.375x also when the 0.75x completed (the user's answer of 2026-12-18)
    res = plan(*B0_95, *base, entry(0, "0.01510", "3.89000"))
    assert nxt(res) == (B0, "0.007549", "0.375x")  # 0.00754875, half up
    # both diverged: no complete point, stop and ask
    res = plan(*B0_95, *base, entry(0, "0.01510", state="diverged"), entry(0, "0.007549", state="diverged"))
    assert res["state"] == "consult" and "no complete point" in res["consult"][0]
    # they are rule 2's two runs: no halving after them, the edge
    res = plan(*B0_95, *base, entry(0, "0.01510", "3.89000"), entry(0, "0.007549", "3.88500"))
    b = res["betas"][B0]
    assert (b["optimum"], b["marks"], b["method"]) == ("0.007549", ["edge"], "edge_low")
    # the sqrt(2) run is counted apart from them: the 0.75x best, its upper neighbour (the 1.5x) diverged
    res = plan(*B0_95, *base, entry(0, "0.01510", "3.88500"), entry(0, "0.007549", "3.89000"))
    assert nxt(res) == (B0, "0.02135", "sqrt2")


def test_equal_losses_take_the_lower_lr():  # (j)
    res = plan(entry(950, "0.036", "3.88474"), entry(950, "0.009", "3.89000"))
    b = res["betas"][B95]
    assert b["best"] == "0.01800" and b["method"] == "parabola"
    # the parabola through (0.009, 3.89), (0.018, 3.88474), (0.036, 3.88474): its bottom halfway, at 0.018 sqrt(2)
    assert b["optimum"] == "0.02546" and Decimal(b["parabola"]["x_bottom"]) - Decimal(b["parabola"]["x"][1]) == \
        Decimal("0.5")
    # a tie of the best and its upper neighbour after the doublings: the lower LR is the best
    res = plan(entry(950, "0.036", "3.88000"), entry(950, "0.072", "3.88000"))
    assert PL.best_of(res["betas"][B95]["points"])["lr"] == "0.03600" and res["betas"][B95]["method"] == "parabola"


@pytest.mark.parametrize("opt, decision", [("0.01260", "reuse"), ("0.02520", "reuse"), ("0.01800", "reuse"),
                                           ("0.01259", "remeasure"), ("0.02521", "remeasure"),
                                           ("0.009000", "remeasure")])
def test_todo4_s_points_are_used_again_inside_0_0126_to_0_0252_both_ends_included(opt, decision):  # (k)
    r = PL.reuse_of(opt)
    assert r["decision"] == decision and (r["low"], r["high"]) == ("0.0126", "0.0252")
    assert opt in r["reason"] and r["reason"].count(".") >= 1 and r["reason"].endswith(".")


def test_an_edge_optimum_at_exactly_0_0252_is_used_again():
    """Through the plan: an edge value of exactly 0.0252 (marked edge) still uses TODO4's points."""
    ref = dict(REF_PT, lr="0.02520")  # a stand-in 1x point at 0.0252, for the decision only
    res = PL.compute(ref, {})
    assert nxt(res)[1] == "0.03600"  # the 2x is of 0.018 always (todo5.md 2), whatever the 1x point says
    r = PL.reuse_of("0.02520")
    assert r["decision"] == "reuse"


def test_the_parabola_bottom_on_a_known_parabola():
    """y = 3.88 + 0.008 (x - x2 - 0.25)^2 at x = log2 of 0.009, 0.018, 0.036: the bottom is at x2 + 0.25 exactly,
    LR 0.018 x 2^0.25 = 0.0214057... -> 0.02141, curvature 0.008."""
    pts = [dict(lr="0.009000", L_text="3.89250"), dict(lr="0.01800", L_text="3.88050"),
           dict(lr="0.03600", L_text="3.88450")]
    par = PL.parabola(*pts)
    with localcontext() as ctx:
        ctx.prec = 50
        x2 = Decimal("0.018").ln() / Decimal(2).ln()
        assert abs(Decimal(par["x_bottom"]) - (x2 + Decimal("0.25"))) < Decimal("1e-40")
        assert abs(Decimal(par["curvature_a"]) - Decimal("0.008")) < Decimal("1e-40")
    assert par["lr_bottom"] == "0.02141" and abs(float(par["lr_bottom_raw"]) - 0.018 * 2 ** 0.25) < 1e-15
    # the same through the plan: the 1x in the middle, the 2x and the 0.5x on both sides
    res = PL.compute(dict(REF_PT, L_text="3.88050"), dict([entry(950, "0.036", "3.88450"),
                                                           entry(950, "0.009", "3.89250")]))
    assert res["betas"][B95]["optimum"] == "0.02141" and res["betas"][B95]["method"] == "parabola"
    # an independent fit (numpy, in float) gives the same rounded bottom
    import numpy as np
    xs = [math.log2(float(p["lr"])) for p in pts]
    a, b, _ = np.polyfit(xs, [float(p["L_text"]) for p in pts], 2)
    assert C.lr_text(float(2 ** (-b / (2 * a)))) == "0.02141"


def test_a_parabola_that_does_not_open_upwards_is_none():
    assert PL.parabola(dict(lr="0.009000", L_text="3.88"), dict(lr="0.01800", L_text="3.89"),
                       dict(lr="0.03600", L_text="3.88")) is None


def test_the_two_made_up_curves_of_the_report():
    """The report's two examples (made-up values): a normal one (5 runs) and one with a divergence per beta (7)."""
    seq, res, _ = simulate(bowl(0.024, 3.8843), bowl(0.06, 3.8869))
    assert seq == [(B95, "0.03600", "2x"), (B95, "0.009000", "0.5x"), (B0, "0.06957", "3x"),
                   (B0, "0.03479", "1.5x"), (B0, "0.1391", "6x")]
    assert (res["state"], res["betas"][B95]["optimum"], res["betas"][B0]["optimum"], res["ratio"]) == \
        ("finished", "0.02319", "0.06000", "2.587")
    assert res["reuse"]["decision"] == "reuse"
    seq, res, _ = simulate(bowl(0.03, 3.8826, div=0.06), bowl(0.09, 3.8851, div=0.12))
    assert seq == [(B95, "0.03600", "2x"), (B95, "0.07200", "4x"), (B95, "0.05091", "sqrt2"),
                   (B0, "0.08028", "3x"), (B0, "0.04014", "1.5x"), (B0, "0.1606", "6x"), (B0, "0.1135", "sqrt2")]
    assert (res["betas"][B95]["optimum"], res["betas"][B0]["optimum"], res["ratio"]) == ("0.02676", "0.09003", "3.364")
    assert res["reuse"]["decision"] == "remeasure" and res["betas"][B95]["marks"] == []


@pytest.mark.parametrize("c95, w95, c0, w0", [(c95, w95, c0, w0) for c95 in (0.006, 0.012, 0.018, 0.03, 0.05, 0.1)
                                              for w95 in (0.004, 0.03) for c0 in (0.5, 2, 4, 8)
                                              for w0 in (0.004, 0.03)])
def test_without_a_divergence_stage_1_has_5_to_9_runs(c95, w95, c0, w0):
    """Q1's count: the base runs are not counted, so without a divergence stage 1 has 5 to 9 runs (todo5.md). beta
    0.95's curve passes through the 1x point (0.018, 3.8847); beta 0's lowest point is c0 x 0.024."""
    seq, res, _ = simulate(bowl(c95, 3.8847 - w95 * (math.log2(0.018 / c95)) ** 2, w95), bowl(c0 * 0.024, 3.887, w0))
    assert res["state"] == "finished" and 5 <= len(seq) <= 9, seq


def test_more_than_9_runs_only_with_divergences():
    """Two doublings and a sqrt(2) in each beta: 5 + 6 = 11 runs (Q1: the sqrt(2) run is counted apart)."""
    f95 = lambda lr: "div" if lr > 0.15 else f"{3.89 - 0.01 * math.log2(lr / 0.018):.5f}"  # noqa: E731
    f0 = lambda lr: "div" if lr > 2 else f"{3.9 - 0.01 * math.log2(lr):.5f}"  # noqa: E731
    seq, res, _ = simulate(f95, f0)
    assert seq == [(B95, "0.03600", "2x"), (B95, "0.07200", "4x"), (B95, "0.1440", "double"),
                   (B95, "0.2880", "double"), (B95, "0.2036", "sqrt2"), (B0, "0.4320", "3x"), (B0, "0.2160", "1.5x"),
                   (B0, "0.8640", "6x"), (B0, "1.728", "double"), (B0, "3.456", "double"), (B0, "2.444", "sqrt2")]
    assert [(b["optimum"], b["marks"]) for b in res["betas"].values()] == [("0.1440", ["upper_diverged"]),
                                                                           ("1.728", ["upper_diverged"])]


def test_beta_0_uses_the_rounded_optimum_of_beta_095():
    """Q2: beta 0's multiples are of beta 0.95's optimum as rounded (0.02319, not 0.0231878...)."""
    _, res, _ = simulate(bowl(0.024, 3.8843), bowl(0.06, 3.8869))
    assert res["betas"][B0]["opt95_used"] == "0.02319"
    assert [p["lr"] for p in res["betas"][B0]["points"]] == ["0.03479", "0.06957", "0.1391"]


def test_a_running_run_waits_an_interrupted_one_is_planned_again_and_another_end_stops():
    res = plan(entry(950, "0.036", state="running"))
    assert res["state"] == "wait" and res["running"] == ["exp04-todo5-mu0950_lr0p03600_b524288_k763_s2_a1"]
    res = plan(entry(950, "0.036", state="retry"))
    assert nxt(res) == (B95, "0.03600", "2x") and "again after" in res["next"][0]["reason"]
    for st in C.STOP_ASK:
        res = plan(entry(950, "0.036", state="failed", status=st))
        assert res["state"] == "consult" and f"ended {st}" in res["consult"][0] and "not a divergence" in \
            res["consult"][0]


def test_runs_the_rules_did_not_give_stop_the_plan():
    with pytest.raises(PL.PlanError, match="did not give"):
        plan(entry(950, "0.05", "3.88"))
    with pytest.raises(PL.PlanError, match="did not give"):  # beta 0 before beta 0.95 is fixed
        plan(entry(950, "0.036", "3.88400"), entry(0, "0.06", "3.88"))


def test_an_lr_the_rules_give_again_stops_and_asks():
    one = dict(REF_PT, kind="1x")
    dup = dict(REF_PT, lr="0.03600", kind="extra", run_id="x")
    res = PL.scan_beta(950, {}, set(), [one, dup], None)
    assert res["state"] == "consult" and "has run already" in res["reason"]


def test_the_same_input_gives_the_same_plan():
    _, _, runs = simulate(bowl(0.03, 3.8826, div=0.06), bowl(0.09, 3.8851, div=0.12))
    a, b = PL.compute(REF_PT, runs), PL.compute(REF_PT, dict(reversed(list(runs.items()))))
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


# ----------------------------------------------------------------------------- 4b. the plan's inputs on Drive

def todo4_record(**change):
    """TODO4's record of beta 0.95's 1x point as the TODO4 tools leave it (the fields todo4_ref reads)."""
    rec = dict(run_id=C.TODO4_REF_ID, status="complete", batch_size=REF, K=763, train_steps=763, final_step=763, seed=2,
               final_val_loss_text="3.88474", hparams_match=True,
               hparams_logged=C4.expected_hparams_line(C4.Run(REF, 763, 2)), hparams=C4.batch_hparams(REF),
               params_sha256=SHA_REF, gpu_name=GPU40, test_mode=False, data_manifest_hash="m" * 64,
               software=dict(torch=TORCH), code_sha256="todo4-code", elapsed_s=898.9)
    rec.update(change)
    return rec


def put_todo4(folder, **change):
    d = Path(folder) / C.TODO4_REF_ID
    d.mkdir(parents=True, exist_ok=True)
    (d / "ledger.json").write_text(K.json_text(todo4_record(**change)))
    return d


def record5(run, attempt=1, status="complete", L=None, **kw):
    """A TODO5 trial's record as the tools leave it (the fields the plan, the start, the check and classify read)."""
    rid = C.run_id(run, attempt)
    rec = dict(run_id=rid, protocol_revision="c" * 40, role=run.role, method=C.METHOD,
               horizon_ot=f"schedule_{run.schedule_tokens}_tokens", global_sequences=run.batch // 1024,
               tokens_per_update=run.batch, seed_role=run.role, seed=run.seed, model_parameters=C.model_parameters(),
               planned_tokens=run.end_tokens, gpu_model=GPU40, gpu_count=1, estimated_gpu_hours=0.26,
               hard_gpu_hour_cap=1.0, data_manifest_hash="m" * 64, optimizer_config_hash=C.settings_hash(run),
               lr_schedule_hash="c", experiment="exp04", name=run.name, mu=run.mu, mu_text=C.mu_text(run.mu1000),
               lr_ref=run.lr, aux_lr_rule=run.aux, batch_size=run.batch, K=run.K, attempt=attempt, status=status,
               final_val_loss_text=L, code_sha256="todo5-code", software=dict(torch=TORCH), gpu_name=GPU40,
               start_epoch=time.time() - 5000, start_time=K.iso(), heartbeats=[], runtime_id="rt-old",
               stop_requests_accepted=[], test_mode=True, cap_s=run.cap_s(), elapsed_s=905.0, params_sha256=SHA_REF,
               hparams_match=True if status in ("complete", "diverged", "nonfinite") else None,
               reached_target=None if L is None or not Decimal(L).is_finite() else Decimal(L) <= Decimal("3.89389"),
               diverged=None)
    rec.update(kw)
    return rec


def put5(drive, run, attempt=1, status="complete", L=None, **kw):
    rec = record5(run, attempt, status, L, **kw)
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


def test_the_todo4_record_gives_the_1x_point(tmp_path):
    put_todo4(tmp_path)
    point, rec = C.todo4_ref(tmp_path)
    assert point == REF_PT and rec["params_sha256"] == SHA_REF


@pytest.mark.parametrize("change", [
    dict(final_val_loss_text="3.88475"), dict(status="interrupted"), dict(K=762), dict(train_steps=762),
    dict(final_step=750), dict(seed=1), dict(batch_size=65536), dict(run_id="exp04-todo4-b524288_k763_s2_a2"),
    dict(hparams_match=False), dict(hparams=dict(muon_lr=0.0180001)), dict(params_sha256=None),
    dict(params_sha256="xyz"), dict(hparams_logged=dict(muonh=[dict(lr=0.018, mu=0.9)])),
    dict(hparams_logged=dict(muonh=[dict(lr=0.036, mu=0.95)]))])
def test_a_todo4_record_with_other_values_stops(tmp_path, change):  # (l)
    put_todo4(tmp_path, **change)
    with pytest.raises(K.ToolError, match="differs from todo5.md"):
        C.todo4_ref(tmp_path)


def test_no_todo4_record_or_a_test_one_in_real_mode_stops(tmp_path, monkeypatch):
    with pytest.raises(K.ToolError, match="does not exist"):
        C.todo4_ref(tmp_path)
    put_todo4(tmp_path, test_mode=True)
    monkeypatch.setenv("EXP04_TEST", "1")
    assert C.todo4_ref(tmp_path)[0] == REF_PT
    monkeypatch.delenv("EXP04_TEST")
    with pytest.raises(K.ToolError, match="test_mode"):
        C.todo4_ref(tmp_path)


def test_what_read_runs_makes_of_the_trials():
    s, d, n, i, r = (C.scan_run(950, x) for x in ("0.036", "0.072", "0.05091", "0.009", "0.1440"))
    later = C.Run(950, "0.02000", 65536, 5525, 1)
    runs, others = PL.read_runs(trials_of(
        (s, 1, record5(s, 1, "interrupted")), (s, 2, record5(s, 2, "complete", "3.88400")),
        (d, 1, record5(d, 1, "diverged")), (n, 1, record5(n, 1, "nonfinite")), (i, 1, None),
        (r, 1, record5(r, 1, "running")), (later, 1, record5(later, 1, "complete", "3.80000"))), allow_test=True)
    assert (runs[s]["state"], runs[s]["run_id"], runs[s]["L_text"]) == ("complete", C.run_id(s, 2), "3.88400")
    assert (runs[d]["state"], runs[d]["status"]) == ("diverged", "diverged")
    assert (runs[n]["state"], runs[n]["status"]) == ("diverged", "nonfinite")
    assert runs[i]["state"] == "retry" and runs[r]["state"] == "running" and later not in runs
    assert others == [C.run_id(later, 1)]
    for st in C.STOP_ASK:
        assert PL.read_runs(trials_of((s, 1, record5(s, 1, st))), True)[0][s]["state"] == "failed"


@pytest.mark.parametrize("items, words", [
    ([(1, "complete", "3.88400", {}), (2, "complete", "3.88400", {})], "more than one complete"),
    ([(1, "complete", "3.88400", {}), (2, "diverged", None, {})], "more than one complete"),
    ([(1, "finished", None, {})], "unknown status"),
    ([(1, "complete", "nan", {})], "is not a number"),
    ([(1, "complete", "3.88400", dict(test_mode=True))], "test record"),
    ([(1, "complete", "3.88400", dict(hparams_match=False))], "hparams_match"),
    ([(1, "diverged", None, dict(hparams_match=None))], "hparams_match"),
])
def test_read_runs_stops_the_plan(items, words):
    s = C.scan_run(950, "0.036")
    tr = trials_of(*[(s, a, record5(s, a, st, L, **kw)) for a, st, L, kw in items])
    with pytest.raises(PL.PlanError, match=words):
        PL.read_runs(tr, allow_test=words != "test record")


@pytest.mark.parametrize("status", ["complete", "diverged", "nonfinite"])
def test_another_initial_parameters_than_todo4_s_stops_the_plan_and_names_both(status):
    """Q4: complete, diverged and nonfinite runs alike; the message has both SHA-256s' first 12 characters and both
    GPUs."""
    s = C.scan_run(950, "0.036")
    runs, _ = PL.read_runs(trials_of((s, 1, record5(s, 1, status, "3.88400" if status == "complete" else None,
                                                    params_sha256="cd" * 32, gpu_name="NVIDIA A100 80GB PCIe"))),
                           True)
    problems = PL.premise_problems(runs, todo4_record())
    assert len(problems) == 1
    p = problems[0]
    assert "cdcdcdcdcdcd" in p and SHA_REF[:12] in p and "NVIDIA A100 80GB PCIe" in p and GPU40 in p
    assert "cd" * 32 not in p and SHA_REF not in p


@pytest.mark.parametrize("key, value, words", [("data_manifest_hash", "x" * 64, "data_manifest_hash"),
                                               ("software", dict(torch="2.13.0"), "torch 2.13.0")])
def test_another_data_or_torch_than_todo4_s_stops_the_plan(key, value, words):
    s = C.scan_run(950, "0.036")
    runs, _ = PL.read_runs(trials_of((s, 1, record5(s, 1, "diverged", **{key: value}))), True)
    problems = PL.premise_problems(runs, todo4_record())
    assert len(problems) == 1 and words in problems[0]


def test_the_points_must_share_the_training_code():
    s, d = C.scan_run(950, "0.036"), C.scan_run(950, "0.072")
    runs, _ = PL.read_runs(trials_of((s, 1, record5(s, 1, "complete", "3.88400")),
                                     (d, 1, record5(d, 1, "diverged", code_sha256="other"))), True)
    assert PL.premise_problems(runs, todo4_record()) == [
        "the stage 1 points differ in code_sha256: ['other', 'todo5-code']"]
    runs, _ = PL.read_runs(trials_of((s, 1, record5(s, 1, "complete", "3.88400"))), True)
    assert PL.premises(runs, todo4_record()) == dict(data_manifest_hash="m" * 64, torch=TORCH,
                                                     code_sha256="todo5-code")
    assert PL.premises({}, todo4_record()) == dict(data_manifest_hash="m" * 64, torch=TORCH)


def tree(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


def test_the_plan_from_drive_is_written_never_replaced_and_todo4_s_folder_is_only_read(tmp_path, monkeypatch):
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo4 = tmp_path / "todo5", tmp_path / "todo4"
    drive.mkdir()
    put_todo4(todo4)
    before = tree(todo4)
    put5(drive, C.scan_run(950, "0.036"), L="3.88841")
    fixed = datetime.datetime(2026, 12, 18, 12, 0, 0, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(K, "utc_now", lambda: fixed)
    res, path = PL.make(drive, todo4)
    assert path.name == "lrplan_20261218T120000000000Z.json" and path.with_suffix(".md").exists()
    assert nxt(res) == (B95, "0.009000", "0.5x") and json.loads(path.read_text())["next"] == res["next"]
    assert res["inputs"]["todo4"]["params_sha256"] == SHA_REF and res["inputs"]["premises"]["torch"] == TORCH
    first = path.read_bytes()
    with pytest.raises(K.ToolError, match="not replaced"):
        PL.make(drive, todo4)
    assert path.read_bytes() == first and tree(todo4) == before
    md = path.with_suffix(".md").read_text()
    assert "state: **next**" in md and "| 0.03600 | 2.000 | 3.88841 | complete | 2x |" in md
    assert "1. mu0950_lr0p009000_b524288_k763_s2 (beta 0.950, LR_ref 0.009000 = 0.5000 x 0.018)" in md


def test_the_plan_command_s_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo4 = tmp_path / "todo5", tmp_path / "todo4"
    drive.mkdir()
    args = ["--drive", str(drive), "--todo4-drive", str(todo4), "--no-write"]
    assert PL.main(args) == 1 and "does not exist" in capsys.readouterr().err
    put_todo4(todo4)
    assert PL.main(args) == 0 and "state: **next**" in capsys.readouterr().out
    put5(drive, C.scan_run(950, "0.036"), status="oom")
    assert PL.main(args) == 3
    out = capsys.readouterr().out
    assert "state: **consult**" in out and "stop and ask" in out and not (drive / "plan").exists()


# ----------------------------------------------------------------------------- 5. the tools on a stand-in Colab

FAKE_TORCHRUN5 = r'''#!{python}
import json, math, os, sys, time, uuid
from decimal import Decimal
conf = json.load(open(os.environ["FAKE_CONF"]))
with open(os.environ["FAKE_PIDS"], "a") as f:
    f.write(f"torchrun {{os.getpid()}}\n")
if conf.get("env_out"):
    json.dump(dict(os.environ), open(conf["env_out"], "w"))
i = next(k for k, a in enumerate(sys.argv) if a.endswith("train_small37_mulr.py"))
script, rest = sys.argv[i], sys.argv[i + 1:]
opts = dict(zip(rest[::2], rest[1::2]))
sys.path.insert(0, os.path.dirname(script))
import todo5_common as C
B, S = int(opts["--batch-size"]), int(opts["--schedule-tokens"])
total = S // B
mu1000 = int(Decimal(opts["--muon-mu"]) * 1000)
run = C.Run(mu1000, opts["--muon-lr-ref"], B, total, int(opts["--seed"]), opts["--aux-lr-rule"])
assert rest == run.train_args(), rest
curve = conf.get("curve", {{}}).get(str(mu1000), {{}})
best = curve.get("best", 0.024 if mu1000 == 950 else 0.06)
c = curve.get("c", 3.8843 if mu1000 == 950 else 3.8869)
lr = float(run.lr)
final = c + curve.get("w", 0.012) * (math.log2(lr) - math.log2(best)) ** 2
values = dict(conf.get("values", {{}}))
if curve.get("div_above") is not None and lr > curve["div_above"]:
    values["250"] = "9.00000"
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
out("todo5_hparams: " + json.dumps(hp, sort_keys=True))
out(f"todo5_init: seed:{{conf.get('init_seed', run.seed)}} params_sha256:{{conf.get('init_sha', {sha!r})}}")
tt = 0.0
for s in range(total + 1):
    if s in run.val_steps():
        c0 = time.time()
        out(f"step:{{s}}/{{total}} val_loss:{{value(s):.5f}} train_time:{{tt:.3f}}s step_avg:100.00ms")
        out(f"exp04_timing: val step:{{s}} clock_stop:{{c0:.3f}} start:{{c0:.3f}} end:{{time.time():.3f}} "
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
START5 = r'''import argparse, json, sys
repo, overrides = sys.argv[1], json.loads(sys.argv[2])
sys.path.insert(0, repo + "/experiments/exp04_small_scale_colab")
import exp04_common as K
import todo5_run as R
args = argparse.Namespace(data=None, drive=None, todo4_drive=None, torchrun=None, dry_run=False)
try:
    code, rid = R.start(args, _test_overrides=overrides)
except K.ToolError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    code = 1
sys.exit(code)
'''
SESSION5 = r'''import argparse, json, sys
repo, overrides, max_runs = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
sys.path.insert(0, repo + "/experiments/exp04_small_scale_colab")
import todo5_run as R
start = R.start
R.start = lambda args: start(args, _test_overrides=overrides)
args = argparse.Namespace(data=None, drive=None, todo4_drive=None, torchrun=None, dry_run=False, max_runs=max_runs)
sys.exit(R.session(args))
'''
COPIED5 = T4T.COPIED4 + tuple(f"experiments/exp04_small_scale_colab/{n}" for n in NEW_FILES)
ID_2X = "exp04-todo5-mu0950_lr0p03600_b524288_k763_s2_a1"
ID_HALF = "exp04-todo5-mu0950_lr0p009000_b524288_k763_s2_a1"


@pytest.fixture(scope="module")
def template5(tmp_path_factory):
    repo = tmp_path_factory.mktemp("template5") / "optim-cbs"
    names = list(COPIED5) + [str(p.relative_to(REPO)) for p in (REPO / "third_party" / "modded_nanogpt").iterdir()
                             if p.is_file()]
    for rel in names:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, repo / rel)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    T1.git(repo, "add", "-A")
    T1.git(repo, "commit", "-q", "-m", "base")
    return repo


class Colab5:
    def __init__(self, tmp, template, monkeypatch):
        self.tmp = tmp
        self.content = tmp / "content"
        self.repo = self.content / "optim-cbs"
        shutil.copytree(template, self.repo, symlinks=True)
        exp04 = self.content / "drive" / "MyDrive" / "optim-cbs" / "exp04"
        self.drive, self.todo4 = exp04 / "todo5", exp04 / "todo4"
        self.drive.mkdir(parents=True)
        (self.content / "drive" / ".exp04_test_mounted").write_text("")
        self.data = self.content / "track3data" / "fineweb10B"
        self.data.mkdir(parents=True)
        (self.data / "fineweb_val_000000.bin").write_bytes(b"x")
        T4T.put_shards(self.data, 20)
        manifest = self.data.parent / "manifest.json"
        manifest.write_text('{"fake": true}\n')
        self.manifest_sha = K.sha256_file(manifest)
        put_todo4(self.todo4, data_manifest_hash=self.manifest_sha, test_mode=True)
        (tmp / "boot_id").write_text("boot-A\n")
        fakes = tmp / "fakes"
        fakes.mkdir()
        self.torchrun = T1.write_exe(fakes / "torchrun", FAKE_TORCHRUN5.format(python=PY, running=T1.RUNNING,
                                                                                sha=SHA_REF))
        smi = T1.write_exe(fakes / "nvidia-smi", T1.FAKE_SMI.format(python=PY))
        probe = T1.write_exe(fakes / "probe-python", T1.FAKE_PROBE.format(python=PY))
        (tmp / "start5.py").write_text(START5)
        (tmp / "session5.py").write_text(SESSION5)
        self.pids = tmp / "pids.txt"
        self.confs = {n: tmp / f"{n}.json" for n in ("torchrun", "smi", "probe")}
        for p in self.confs.values():
            p.write_text("{}")
        self.env = dict(
            EXP04_TEST="1", EXP04_CONTENT=str(self.content), EXP04_BOOT_ID_FILE=str(tmp / "boot_id"),
            EXP04_TEST_MANIFEST_SHA256=self.manifest_sha, EXP04_NVIDIA_SMI=str(smi),
            EXP04_PYTHON_FOR_PROBE=str(probe), EXP04_TORCHRUN=str(self.torchrun),
            FAKE_CONF=str(self.confs["torchrun"]), FAKE_SMI_CONF=str(self.confs["smi"]),
            FAKE_PROBE_CONF=str(self.confs["probe"]), FAKE_PIDS=str(self.pids),
            EXP04_T5_POLL_S="0.05", EXP04_T5_HEARTBEAT_S="0.3", EXP04_T5_SMI_S="0.05", EXP04_T5_DRIVE_SYNC_S="0.2",
            EXP04_T5_START_WAIT_S="30", EXP04_T5_WATCH_S="0.1", EXP04_T_KILL_GRACE_S="1",
            EXP04_T_DRIVE_TIMEOUT_S="5")
        for k, v in self.env.items():
            monkeypatch.setenv(k, v)
        for k in ("PYTORCH_CUDA_ALLOC_CONF", "EXP04_TEST_FAIL", "EXP04_T5_CAP_S"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(K, "REPO", self.repo)

    def conf(self, which, **values):
        self.confs[which].write_text(json.dumps(values))

    def start(self, extra=None):
        overrides = dict(self.env, **(extra or {}))
        cmd = [PY, str(self.tmp / "start5.py"), str(self.repo), json.dumps(overrides)]
        return subprocess.run(cmd, env=T1.base_env(), capture_output=True, text=True, timeout=180)

    def session(self, max_runs=None, extra=None):
        overrides = dict(self.env, **(extra or {}))
        cmd = [PY, str(self.tmp / "session5.py"), str(self.repo), json.dumps(overrides), json.dumps(max_runs)]
        return subprocess.run(cmd, env=T1.base_env(), capture_output=True, text=True, timeout=600)

    def cli(self, tool, *args, extra=None):
        env = T1.base_env(dict(self.env, **(extra or {})))
        return subprocess.run([PY, str(self.repo / "experiments" / "exp04_small_scale_colab" / tool), *args],
                              env=env, capture_output=True, text=True, timeout=180)

    def work(self, rid):
        return self.content / "exp04_runs" / rid

    def on_drive(self, rid):
        return K.read_json(self.drive / rid / "ledger.json")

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
        kw.setdefault("data_manifest_hash", self.manifest_sha)
        return put5(self.drive, run, **kw)

    def plans(self):
        return sorted((self.drive / "plan").glob("lrplan_*.json")) if (self.drive / "plan").exists() else []

    def trial_dirs(self):
        return sorted(p.name for p in self.drive.iterdir() if p.name.startswith("exp04-todo5-"))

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
def colab5(tmp_path, template5, monkeypatch):
    c = Colab5(tmp_path, template5, monkeypatch)
    yield c
    c.cleanup()


def ns5(dry=False):
    return argparse.Namespace(data=None, drive=None, todo4_drive=None, torchrun=None, dry_run=dry)


def refused(match):
    with pytest.raises(K.ToolError, match=match):
        R5.start(ns5(), _test_overrides={})


def no_secret_values(text):
    return not any(v in text for v in T1.SECRETS.values())


def test_the_first_run_is_beta_095_at_2x_with_every_record(colab5):
    env_out = colab5.tmp / "torchrun_env.json"
    colab5.conf("torchrun", env_out=str(env_out))
    res = colab5.start(extra=T1.SECRETS)
    assert res.returncode == 0, res.stderr
    assert f"run id: {ID_2X}" in res.stdout
    assert "run: beta 0.950, LR_ref 0.03600, batch 524288, K 763, seed 2, aux rule sqrt (lrscan)" in res.stdout
    rec = colab5.closed(ID_2X)
    assert rec["status"] == "complete", rec["status_note"]
    assert rec["command"][1:] == ["--standalone", "--nproc_per_node=1",
                                  str(colab5.repo / "experiments/exp04_small_scale_colab/train_small37_mulr.py"),
                                  *C.scan_run(950, "0.036").train_args()]
    assert "--muon-mu 0.950 --muon-lr-ref 0.03600 --aux-lr-rule sqrt" in " ".join(rec["command"])
    assert rec["code_in_log_matches"] is True and rec["torchrun_exit_code"] == 0 and rec["test_mode"] is True
    assert rec["final_step"] == 763 and rec["tokens_trained"] == 763 * REF and rec["last_train_step"] == 763
    assert [p[0] for p in rec["val_points"]] == [0, 125, 250, 375, 500, 625, 750, 763] == rec["val_steps_planned"]
    assert rec["timing_complete"] is True
    assert (rec["role"], rec["seed_role"], rec["method"], rec["experiment"], rec["wandb_group"],
            rec["wandb_run_name"]) == ("lrscan", "lrscan", "muonh37_l8_d384_mulr", "exp04", "exp04-todo5", ID_2X)
    assert (rec["mu"], rec["mu_text"], rec["lr_ref"], rec["aux_lr_rule"], rec["seed"], rec["kappa"]) == \
        (0.95, "0.950", "0.03600", "sqrt", 2, "1")
    assert rec["hparams"] == C.batch_hparams(REF, Decimal("0.036"), "sqrt") and rec["hparams"]["muon_lr"] == 0.036
    assert all(rec[k] not in (None, "") for k in LED.REQUIRED_AT_START)
    assert rec["optimizer_config_hash"] == C.settings_hash(C.scan_run(950, "0.036")) and rec["hparams_match"] is True
    assert rec["hparams_logged"]["muonh"] == [dict(lr=0.036, mu=0.95, cooldown_frac=1.0)]
    assert rec["init_line"] == dict(seed="2", params_sha256=SHA_REF) and rec["params_sha256"] == SHA_REF
    assert rec["final_val_loss_text"] == "3.88841" and rec["cap_s"] == 3600 and rec["attempt"] == 1
    assert rec["plan"]["reason"].startswith("todo5.md 学習率の決め方 2") and Path(rec["plan"]["file"]).exists()
    assert rec["plan"]["file"] == str(colab5.plans()[0]) and len(colab5.plans()) == 1
    assert colab5.on_drive(ID_2X)["status"] == "complete"
    for name in ("torchrun.out", "gpu_memory.csv", "supervisor.out", "started.json", f"logs/{rec['track3_logs'][0]}"):
        assert (colab5.drive / ID_2X / name).exists(), name
    env = json.loads(env_out.read_text())
    assert not any(n in env for n in SECRET_NAMES)
    for path in list(colab5.drive.rglob("*")) + list(colab5.work(ID_2X).rglob("*")):
        if path.is_file():
            assert no_secret_values(path.read_text(errors="replace")), path
    assert C.current_file().read_text().strip() == ID_2X
    w = colab5.cli("todo5_run.py", "watch", "--run-id", ID_2X)
    assert w.returncode == 0 and "the trial has ended" in w.stdout and "train step 763/763" in w.stdout
    assert "3.88841" not in w.stdout and "val_loss" not in w.stdout


def test_the_session_runs_stage_1_to_its_end_and_then_nothing_starts(colab5):
    res = colab5.session()
    assert res.returncode == 0, res.stderr
    ids = re.findall(r"run id: (\S+)", res.stdout)
    assert ids == [ID_2X, ID_HALF] + [f"exp04-todo5-mu0000_lr{x}_b524288_k763_s2_a1"
                                      for x in ("0p06957", "0p03479", "0p1391")]
    assert "nothing more to start after 5 runs" in res.stdout and "the plan's state is finished" in res.stdout
    assert [colab5.on_drive(r)["status"] for r in ids] == ["complete"] * 5
    rec0 = colab5.on_drive(ids[2])
    assert (rec0["mu"], rec0["mu_text"], rec0["lr_ref"], rec0["hparams_logged"]["muonh"][0]["mu"]) == \
        (0.0, "0.000", "0.06957", 0.0)
    assert rec0["plan"]["reason"].startswith("todo5.md 学習率の決め方 3: beta 0's 3x of beta 0.95's optimum 0.02319")
    n_plans = len(colab5.plans())
    again = colab5.start()
    assert again.returncode == 0 and "nothing started: the plan's state is finished" in again.stdout
    assert colab5.trial_dirs() == sorted(ids) and len(colab5.plans()) == n_plans + 1
    assert json.loads(colab5.plans()[-1].read_text())["ratio"] == "2.587"


def test_a_diverged_run_is_a_point_and_the_plan_goes_on(colab5):
    colab5.conf("torchrun", curve={"950": dict(best=0.03, c=3.8826, div_above=0.06)}, step_sleep=0.002)
    res = colab5.session(max_runs=3)
    assert res.returncode == 0, res.stderr
    ids = re.findall(r"run id: (\S+)", res.stdout)
    assert ids == [ID_2X, "exp04-todo5-mu0950_lr0p07200_b524288_k763_s2_a1",
                   "exp04-todo5-mu0950_lr0p05091_b524288_k763_s2_a1"]
    div = colab5.on_drive(ids[1])
    assert (div["status"], div["stop_kind"], div["diverged"]["step"], div["final_val_loss_text"]) == \
        ("diverged", "diverged", 250, None)
    assert div["hparams_match"] is True and div["params_sha256"] == SHA_REF
    third = colab5.on_drive(ids[2])
    assert third["status"] == "complete" and third["plan"]["reason"].startswith("rule 3")


def test_another_end_than_a_divergence_stops_and_asks(colab5):
    colab5.conf("torchrun", die_at=60)
    assert colab5.start().returncode == 0
    assert colab5.closed(ID_2X)["status"] == "exception"
    res = colab5.start()
    assert res.returncode == 3 and "nothing started: the plan's state is consult" in res.stdout
    assert "not a divergence" in res.stdout and colab5.trial_dirs() == [ID_2X]


def test_an_interrupted_run_is_run_again_with_the_next_attempt(colab5):
    colab5.put(C.scan_run(950, "0.036"), status="running", heartbeats=[dict(epoch=time.time() - 4000)])
    res = colab5.cli("todo5_run.py", "classify", "--run-id", ID_2X)
    assert res.returncode == 0 and f"{ID_2X}: interrupted" in res.stdout, res.stderr
    assert colab5.start().returncode == 0
    new = colab5.closed("exp04-todo5-mu0950_lr0p03600_b524288_k763_s2_a2")
    assert new["status"] == "complete" and new["attempt"] == 2 and new["retry_of"] == ID_2X


def test_a_running_trial_refuses_any_start(colab5):
    colab5.put(C.scan_run(950, "0.036"), status="running")
    refused("still running")


def test_initial_parameters_other_than_todo4_s_stop_the_next_start(colab5):
    colab5.conf("torchrun", init_sha="cd" * 32)
    assert colab5.start().returncode == 0
    assert colab5.closed(ID_2X)["status"] == "complete"
    with pytest.raises(K.ToolError) as e:
        R5.start(ns5(), _test_overrides={})
    msg = str(e.value)
    assert "cdcdcdcdcdcd" in msg and SHA_REF[:12] in msg and msg.count(GPU40) == 2 and "stop and ask" in msg
    assert colab5.trial_dirs() == [ID_2X]


def test_torch_or_data_other_than_todo4_s_refuses_before_anything_starts(colab5):
    put_todo4(colab5.todo4, data_manifest_hash=colab5.manifest_sha, test_mode=True, software=dict(torch="2.13.0"))
    refused(re.escape(f"torch: this run would have {TORCH}, TODO4's {C.TODO4_REF_ID} has 2.13.0"))
    put_todo4(colab5.todo4, data_manifest_hash="x" * 64, test_mode=True)
    refused(f"data_manifest_hash: this run would have {colab5.manifest_sha}, TODO4's")
    assert colab5.trial_dirs() == [] and not (colab5.content / "exp04_runs").exists()


def test_code_other_than_the_points_refuses(colab5):
    colab5.put(C.scan_run(950, "0.036"), L="3.88841", code_sha256="other")
    refused("code_sha256: this run would have [0-9a-f]{64}, every stage 1 point has other")
    assert colab5.trial_dirs() == [ID_2X]


@pytest.mark.parametrize("conf, words", [(dict(hparams_change=dict(muon_lr_ref=0.018)), "todo5_hparams line differs"),
                                         (dict(hparams_change=dict(muonh=[dict(lr=0.036, mu=0.0, cooldown_frac=1.0)])),
                                          "todo5_hparams line differs"),
                                         (dict(init_seed=1), "the todo5_init line")])
def test_a_wrong_settings_or_init_line_is_an_exception(colab5, conf, words):
    colab5.conf("torchrun", **conf)
    assert colab5.start().returncode == 0
    rec = colab5.closed(ID_2X)
    assert rec["status"] == "exception" and words in rec["status_note"]


def test_a_missing_todo4_record_refuses(colab5):
    shutil.rmtree(colab5.todo4 / C.TODO4_REF_ID)
    refused("does not exist")
    assert colab5.trial_dirs() == []


def test_dry_run_shows_the_plan_s_run_and_makes_nothing(colab5, capsys):
    assert R5.start(ns5(dry=True), _test_overrides={}) == (0, None)
    out = capsys.readouterr().out
    assert "dry run: nothing is made" in out and f"run id: {ID_2X}" in out and "(dry run: not written)" in out
    assert ("train_small37_mulr.py --num-layers 8 --model-dim 384 --batch-size 524288 --schedule-tokens 400031744 "
            "--val-every-tokens 65536000 --microbatch 64 --batch-rule todo4 --seed 2 --muon-mu 0.950 --muon-lr-ref "
            "0.03600 --aux-lr-rule sqrt") in out
    assert "# exp04 TODO5 stage 1 plan" in out and "cap 3600 s" in out
    assert not any(colab5.drive.iterdir()) and not (colab5.content / "exp04_runs").exists()


def test_start_and_session_refuse_in_test_mode_from_the_command_line(colab5):
    for cmd in (["start"], ["session"]):
        res = colab5.cli("todo5_run.py", *cmd)
        assert res.returncode == 1 and "EXP04_TEST is set" in res.stderr
    assert not any(colab5.drive.iterdir())


def test_the_commands_refuse_other_run_ids_and_give_no_lr_or_beta(colab5):
    for cmd in ("watch", "stop", "classify"):
        res = colab5.cli("todo5_run.py", cmd, "--run-id", "exp04-todo4-b524288_k763_s2_a1")
        assert res.returncode == 1 and "not a TODO5 run id" in res.stderr
    for opt in ("--muon-mu", "--muon-lr-ref", "--lr", "--beta", "--seed", "--batch-size"):
        res = colab5.cli("todo5_run.py", "start", "--dry-run", opt, "1")
        assert res.returncode == 2 and "unrecognized arguments" in res.stderr


def test_the_plan_command_on_colab(colab5):
    res = colab5.cli("todo5_run.py", "plan")
    assert res.returncode == 0, res.stderr
    assert "state: **next**" in res.stdout and "1. mu0950_lr0p03600_b524288_k763_s2 (beta 0.950" in res.stdout
    assert len(colab5.plans()) == 1


# ----------------------------------------------------------------------------- 6. the summary and its figure

def log5(run, final_text, diverged_at=None, code=b"code\n"):
    """A log in train_small37_mulr.py's form: the code, the header, the todo5 lines, a val at each val step (the last
    one the final val loss, or 9.0 at diverged_at, where it stops) and its timing line."""
    base = float(final_text) if final_text is not None else 3.9
    lines = [code.decode(), "=" * 100, T1.RUNNING, "=" * 100,
             f"exp04_args: num_layers:8 model_dim:384 batch_size:{run.batch} schedule_tokens:{run.schedule_tokens} "
             f"train_steps:{run.K} stop_step:None", "exp04_timing: process_start at:1000.000",
             "todo5_hparams: " + json.dumps(C.expected_hparams_line(run), sort_keys=True),
             f"todo5_init: seed:{run.seed} params_sha256:{SHA_REF}"]
    for s in run.val_steps():
        if diverged_at is not None and s > diverged_at:
            break
        v = "9.00000" if s == diverged_at else final_text if s == run.K else f"{base + 0.5 * (1 - s / run.K):.5f}"
        lines += [f"step:{s}/{run.K} val_loss:{v} train_time:{s * 0.1:.3f}s step_avg:100.00ms",
                  f"exp04_timing: val step:{s} clock_stop:{1100 + s:.3f} start:{1100 + s:.3f} end:{1101 + s:.3f} "
                  "max_memory_allocated:2000000000"]
    return ("\n".join(lines) + "\n").encode()


def write_trial_files(folder, run, final_text, diverged_at=None):
    folder = Path(folder)
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "logs" / "a.txt").write_bytes(log5(run, final_text, diverged_at))
    last = run.K if diverged_at is None else diverged_at
    (folder / "torchrun.out").write_text("".join(f"step:{s}/{run.K} train_time:{s * 0.1:.3f}s step_avg:100.00ms\n"
                                                 for s in range(1, last + 1)))
    (folder / "gpu_memory.csv").write_text(T1.smi_line(datetime.datetime(2026, 12, 18, 12, 0, 0), 5000) + "\n")
    (folder / "pip_freeze.txt").write_text(f"torch=={TORCH}\n")


def put_scan(drive, f95, f0, logs=False):
    """The records of a plan run to its end on known curves, as Drive holds them."""
    seq, _, runs = simulate(f95, f0)
    out = []
    for mu, lr, _ in seq:
        run = C.scan_run(950 if mu == B95 else 0, lr)
        e = runs[run]
        st = e["status"]
        rec = put5(drive, run, 1, st, e["L_text"],
                   diverged=dict(step=250, val_loss=9.0, previous_step=125, previous_val_loss=4.1, rise=4.9)
                   if st == "diverged" else None)
        if logs:
            write_trial_files(Path(drive) / rec["run_id"], run, e["L_text"], 250 if st == "diverged" else None)
        out.append(rec)
    return out


@pytest.fixture
def lrdrive(tmp_path, monkeypatch):
    """A Drive copy with stage 1 run to its end on the report's second curve (a divergence per beta)."""
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo4 = tmp_path / "todo5", tmp_path / "todo4"
    drive.mkdir()
    put_todo4(todo4)
    recs = put_scan(drive, bowl(0.03, 3.8826, div=0.06), bowl(0.09, 3.8851, div=0.12), logs=True)
    return SimpleNamespace(drive=drive, todo4=todo4, recs={r["run_id"]: r for r in recs}, tmp=tmp_path)


def test_the_summary_s_values(lrdrive):
    res = CHK.check(lrdrive.drive, lrdrive.todo4)
    assert res["finished"] is True and res["test_records"] is True and res["ratio"] == "3.364"
    b95, b0 = res["betas"][B95], res["betas"][B0]
    assert [(p["lr"], p["multiple"], p["final_val_loss"], p["end"]) for p in b95["points"]] == [
        ("0.01800", "1.000", "3.88474", "complete"), ("0.03600", "2.000", "3.88343", "complete"),
        ("0.05091", "2.828", "3.88959", "complete"), ("0.07200", "4.000", None, "diverged")]
    assert b95["points"][0]["source"] == "todo4" and b95["points"][0]["gpu_name"] == GPU40
    assert (b95["optimum"], b95["optimum_multiple"], b95["method"], b95["marks"]) == ("0.02676", "1.487", "parabola",
                                                                                      [])
    assert (b0["optimum"], b0["method"]) == ("0.09003", "parabola") and len(b0["points"]) == 4
    assert res["reuse"]["decision"] == "remeasure" and "0.02676" in res["reuse"]["reason"]
    # the time: the 7 TODO5 trials (905 s each); TODO4's 1x run is not counted
    assert res["time"]["total_s"] == 7 * 905.0 and len(res["time"]["trials"]) == 7 and "not counted" in \
        res["time"]["note"]


def test_the_time_counts_every_trial_how_it_ended():
    s = C.scan_run(950, "0.036")
    t = CHK.time_used(trials_of((s, 1, record5(s, 1, "interrupted", elapsed_s=None, torchrun_start_epoch=100.0,
                                                heartbeats=[dict(epoch=400.0)])),
                                (s, 2, None), (s, 3, record5(s, 3, "complete", "3.88400", elapsed_s=900.0))))
    assert t["total_s"] == 1200.0 and [r["how"] for r in t["trials"]] == ["last heartbeat", "no record", "elapsed"]


def test_the_check_writes_json_markdown_and_figure_and_never_replaces_them(lrdrive, monkeypatch, capsys):
    out = lrdrive.tmp / "check"
    monkeypatch.setattr(CHK.CHK2, "stamp", lambda: "20261218T120000Z")
    args = ["--drive", str(lrdrive.drive), "--todo4-drive", str(lrdrive.todo4), "--out", str(out)]
    assert CHK.main(args) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == [f"todo5_lr_20261218T120000Z{x}" for x in (".json", ".md", ".png")]
    res = json.loads((out / names[0]).read_text())
    assert res["figure"]["problems"] == [] and res["figure"]["file"] == names[2]
    md = (out / names[1]).read_text()
    assert "0.02676" in md and "0.09003" in md and "3.364" in md and "remeasure" in md
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    assert CHK.main(args) == 1 and "not replaced" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


@pytest.mark.parametrize("curves", ["normal", "divergence", "edge", "unfinished"])
def test_the_figure_has_no_overlapping_text_and_says_made_up_values(tmp_path, monkeypatch, curves):
    monkeypatch.setenv("EXP04_TEST", "1")
    drive, todo4 = tmp_path / "todo5", tmp_path / "todo4"
    drive.mkdir()
    put_todo4(todo4)
    f = dict(normal=(bowl(0.024, 3.8843), bowl(0.06, 3.8869)),
             divergence=(bowl(0.03, 3.8826, div=0.06), bowl(0.09, 3.8851, div=0.12)),
             edge=(lambda lr: f"{3.88 - 0.004 * math.log2(lr / 0.036):.5f}", bowl(0.5, 3.89, div=3.0)),
             unfinished=(bowl(0.024, 3.8843), bowl(0.06, 3.8869)))[curves]
    recs = put_scan(drive, *f)
    if curves == "unfinished":
        shutil.rmtree(drive / recs[-1]["run_id"])
    res = CHK.check(drive, todo4)
    drawn = CHK.draw(res, tmp_path / "f.png")
    assert drawn["problems"] == [] and (tmp_path / "f.png").stat().st_size > 10000
    assert CHK.TEST_BANNER in drawn["texts"]
    assert all(t.isascii() or "β" in t for t in drawn["texts"])  # English text (beta as a Greek letter)
    if curves == "edge":
        assert any("chosen LR 0.2880 (edge)" in t for t in drawn["texts"])


# ----------------------------------------------------------------------------- 7. W&B

def test_upload_every_trial_with_the_todo5_config(lrdrive, monkeypatch):
    monkeypatch.delenv("WANDB_DIR", raising=False)
    monkeypatch.setenv("EXP04_CONTENT", str(lrdrive.tmp / "content"))
    assert CHK.main(["--drive", str(lrdrive.drive), "--todo4-drive", str(lrdrive.todo4)]) == 0
    check = UP.latest_check(lrdrive.drive / "check")
    assert check is not None
    for rid, rec in lrdrive.recs.items():
        fake = T1.FakeWandb()
        monkeypatch.setitem(sys.modules, "wandb", fake)
        path = lrdrive.drive / rid / "ledger.json"
        r = K.read_json(path)
        r.update(env=dict(values=dict(PATH="/bin"), other_names=["WANDB_API_KEY", "GITHUB_PAT"]))
        path.write_text(K.json_text(r))
        assert UP.upload(path, check) == 0, rid
        kw = fake.inits[0]
        assert (kw["entity"], kw["project"], kw["group"], kw["id"], kw["name"], kw["job_type"], kw["resume"]) == \
            ("hasegawa01-allegheny-college", "soap-cbs", "exp04-todo5", rid, rid, "lrscan", "allow")
        run = C.parse_run_id(rid)[0]
        assert kw["config"]["todo5"] == dict(beta=run.mu, beta_text=C.mu_text(run.mu1000), lr_ref=run.lr,
                                             aux_lr_rule="sqrt", gpu=GPU40, commit="c" * 40, params_sha256=SHA_REF,
                                             batch=REF, K=763, seed=2)
        cfg = json.dumps(kw["config"])
        assert kw["config"]["env"] == dict(PATH="/bin") and not any(n in cfg for n in SECRET_NAMES)
        s = fake.summary
        assert s["status"] == rec["status"] and s["params_sha256"] == SHA_REF and s["stage1_finished"] is True
        assert s["beta_optimum"] == ("0.02676" if run.mu1000 == 950 else "0.09003")
        assert (s["todo4_points"], s["optimum_ratio"]) == ("remeasure", "3.364")
        if rec["status"] == "diverged":
            assert s["diverged"]["step"] == 250 and s["final_val_loss"] is None
            assert max(st for st, _ in fake.logged) == 250
        else:
            assert dict(fake.logged)[763]["val_loss"] == pytest.approx(float(rec["final_val_loss_text"]))
        assert K.read_json(path)["wandb_status"] == "ok"
    assert UP.upload(lrdrive.drive / next(iter(lrdrive.recs)) / "ledger.json", check) == 2  # not again


def test_upload_an_interrupted_trial_and_refuse_others(lrdrive, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", T1.FakeWandb())
    monkeypatch.setenv("EXP04_CONTENT", str(lrdrive.tmp / "content"))
    s = C.scan_run(950, "0.036")
    rec = put5(lrdrive.drive, s, 2, "interrupted", None, elapsed_s=None)
    write_trial_files(lrdrive.drive / rec["run_id"], s, None, 250)
    assert UP.upload(lrdrive.drive / rec["run_id"] / "ledger.json") == 0
    put5(lrdrive.drive, s, 3, "running")
    assert UP.upload(lrdrive.drive / ID_2X / "ledger.json") == 2  # a trial still runs
    shutil.rmtree(lrdrive.drive / "exp04-todo5-mu0950_lr0p03600_b524288_k763_s2_a3")
    monkeypatch.delenv("EXP04_TEST")
    assert UP.upload(lrdrive.drive / ID_2X / "ledger.json") == 2  # a test record in real mode
    other = lrdrive.drive / "exp04-todo4-b524288_k763_s2_a1"
    other.mkdir()
    (other / "ledger.json").write_text(json.dumps(dict(run_id="exp04-todo4-b524288_k763_s2_a1")))
    assert UP.upload(other / "ledger.json") == 2


# ----------------------------------------------------------------------------- 8. notebook, secrets

def test_the_notebook():
    path = EXP / "notebooks" / "todo5_colab.ipynb"
    nb = json.loads(path.read_text())
    text = path.read_text()
    assert text == json.dumps(nb, ensure_ascii=False, indent=1) + "\n"  # the form of TODO4's notebook file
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
    # the plan decides the run: no beta, LR, batch, K or seed is given on any command line
    assert not re.search(r"--(batch-size|batch|seed|k|run|muon-mu|muon-lr-ref|aux-lr-rule|lr|mu|beta)(?![\w-])",
                         joined)
    order = ["drive.mount", "GITHUB_TOKEN_OPTIMCBS", "pip install torch==2.14.0",
             "todo5_run.py probe --out /content/exp04_tmp/env_probe_todo5.json", "fetch_data.py", "todo5_run.py plan",
             "todo5_run.py session", "todo5_run.py start", "todo5_run.py watch", "exp04_todo5_lr_check.py",
             "todo5_upload_wandb.py", "todo5_run.py stop", "todo5_run.py classify", "flush_and_unmount"]
    pos = [text.index(x) for x in order]
    assert pos == sorted(pos)
    assert "exp04/todo5/exp04-todo5-*/ledger.json" in joined and "/content/exp04_tmp/todo5_current_run_id" in joined
    assert not re.search(r"todo[1-4]_run|todo4_plan|todo4_upload", joined)
    intro = "".join(nb["cells"][0]["source"])
    assert all(w in intro for w in ("todo5.md", "diverged", "nonfinite", "stop and ask", "finished",
                                    "exp04-todo4-b524288_k763_s2_a1"))
    probe_at = next(i for i, c in enumerate(nb["cells"]) if "todo5_run.py probe" in "".join(c["source"]))
    for note in (intro, "".join(nb["cells"][probe_at - 1]["source"])):
        assert all(n in note for n in ("A100-SXM4-40GB", "A100-SXM4-80GB", "A100-PCIE-40GB", "A100 80GB PCIe"))
    assert nb["metadata"] == json.loads((EXP / "notebooks" / "todo4_colab.ipynb").read_text())["metadata"]
    # the note before a group of code cells says what they do and what normal output looks like
    assert nb["cells"][0]["cell_type"] == "markdown"
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and nb["cells"][i - 1]["cell_type"] == "markdown":
            assert "正常なら" in "".join(nb["cells"][i - 1]["source"]) or "STOP_RUN_ID" in "".join(c["source"]) \
                or "CLASSIFY_RUN_ID" in "".join(c["source"])
    # at the end: stop after stage 1 and show the summary to the chat
    last = "".join(nb["cells"][-2]["source"])
    assert "段階1" in last and "チャットの Claude に見せる" in last and "todo5_lr_" in last


def test_no_new_text_holds_an_em_dash_or_a_secret():
    """The new files, and of train_small37_mulr.py the lines it adds (#37's and TODO4's own text is kept as it is)."""
    added = [line for _, _, new in DIFF5 for line in new]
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
