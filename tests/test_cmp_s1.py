"""Spec 14-1 sec. 11 (exp03 TODO12 stage 1): the copies' difference from their partners (A1), the settings table and
resolve() (A2), the update formulas (A3), the record of the matrices (A4), the reserved shards (A5), the imports (A6),
the log lines before step 0 (A7), the CMP_* settings, the ledger, the analysis, the job and submit scripts (DRY_RUN) and
the W&B upload; also that the files spec 14-1 sec. 2 keeps are unchanged. CPU only, no GPU, no network.

The parts of the copies run here are taken from the files themselves, with the test changes of tests/test_sweep37.py:
torch.distributed is a stand-in at world size 1 and the @torch.compile line above muon_update is dropped."""
import ast
import difflib
import hashlib
import json
import math
import os
import shlex
import shutil
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cmp_common as cmp  # noqa: E402
import track3_cmp_hparams as H  # noqa: E402
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_s1_check as A  # noqa: E402
import track3_log  # noqa: E402
import track3_probe as PR  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_tuned_hparams as HP8  # noqa: E402
import upload_track3_cmp_wandb as UW  # noqa: E402

EXP = REPO / "experiments" / "exp03_track3_baseline"
W36, W37 = REPO / "scripts" / "track3_sweep36_tuned.py", REPO / "scripts" / "track3_sweep37_tuned.py"
CW, CH = REPO / "scripts" / "track3_cmp_w.py", REPO / "scripts" / "track3_cmp_h.py"
REC36 = REPO / "third_party" / "modded_nanogpt" / "track3_36_muon.py"
REC37 = REPO / "third_party" / "modded_nanogpt" / "track3_37_muonh.py"
BATCHES = (131072, 262144, 524288, 1048576, 2097152)
FAKE_DIST = SimpleNamespace(get_world_size=lambda: 1, get_rank=lambda: 0, all_gather=lambda outs, t: None,
                            all_reduce=lambda t, op=None: None, barrier=lambda: None, is_available=lambda: False,
                            is_initialized=lambda: False, ReduceOp=SimpleNamespace(SUM="sum"))


def between(path, start, end):
    text = Path(path).read_text()
    i = text.index(start)
    return textwrap.dedent(text[i:text.index(end, i)])


# ----------------------------------------------------------------------------- 0. the files spec 14-1 sec. 2 keeps

SEC1_SHA256 = {
    "scripts/track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
    "scripts/track3_sweep37_tuned.py": "82e25267bf0fc4a1d329c8a9a28bd7eeb9d28a30be5065c1204fd099b964acc2",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "scripts/track3_probe.py": "a7559b4830dc07681fda9c1e93ae5dd12c482820637a9ca6e8e08a661f319ca0",
    "scripts/track3_probe_compare.py": "cfe97c4b249abd1d7c668888663e082ca0312602c2bf834816156739429c50b4",
    "scripts/track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2",
    "third_party/modded_nanogpt/track3_36_muon.py": "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec",
    "third_party/modded_nanogpt/track3_37_muonh.py": "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403",
}


@pytest.mark.parametrize("rel", sorted(SEC1_SHA256))
def test_sec1_files_keep_their_sha256(rel):
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == SEC1_SHA256[rel]


KEPT = ("scripts/track3_sweep36.py", "scripts/track3_muonh_hparams.py", "scripts/track3_sweep37_cbs.py",
        "scripts/track3_log.py", "third_party/modded_nanogpt/SHA256SUMS")


@pytest.mark.parametrize("rel", KEPT)
def test_sec2_files_are_not_changed_in_the_tree(rel):
    """git: no change against HEAD (the file's contents are not read here)."""
    out = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", rel], capture_output=True,
                         text=True, check=True).stdout
    assert out == ""


# ----------------------------------------------------------------------------- 1. A1: the copies' difference

DOC_W = [
    "exp03 TODO12 (spec 14-1 sec. 5): the MuonW copy of the comparison. scripts/track3_sweep36_tuned.py with the "
    "settings of",
    "scripts/track3_cmp_hparams.py and the seed, the reserved shards and the record of the 72 matrices of",
    "scripts/track3_cmp_common.py. CMP_METHOD=muonw runs MuonW; CMP_METHOD=muon1 runs the same lines with the "
    "matrices'",
    "weight decay 0, the value resolve() gives (no line here depends on the method). It differs from",
    "track3_sweep36_tuned.py only by spec 14-1 sec. 5 and these lines (tests/test_cmp_s1.py checks this).",
    "",
]
# (spec 14-1 sec. 5 item, (first, last) line replaced in 36_tuned or (line followed, None), removed, added)
DIFF_W = [
    ("5.1", (1, None), [], DOC_W),
    ("5.2", (24, 24), ["import track3_tuned_hparams"], ["import track3_cmp_hparams", "import track3_cmp_common as cmp"]),
    ("5.4", (47, 47), ["    file_iter = iter(files)"], ["    file_iter = iter(cmp.guard_train_files(files))"]),
    ("5.3", (252, 252), ["hp = track3_tuned_hparams.hparams(cfg.batch_tokens)"],
     ['ccfg = cmp.load_config("w")', 'hp, hp_src = track3_cmp_hparams.resolve("w", ccfg, cfg.batch_tokens)']),
    ("5.3", (253, None), [], ["print0(cmp.config_line(ccfg))"]),
    ("5.4", (258, None), [], ["res = cmp.reserved(plan)"]),
    ("5.5", (277, None), [], ["    cmp.seed(ccfg.seed)"]),
    ("5.5", (292, None), [], ["    init_sha = cmp.init_hash(model) if dist.get_rank() == 0 else None"]),
    ("5.8", (321, None), [], ["    mrec = cmp.MatrixRecorder(model, cfg.out, ccfg.record_matrix, train_steps)"]),
    ("5.7", (327, 328), ["                       table_file=os.path.abspath(track3_tuned_hparams.__file__),",
                         "                       table_sha256=sweep.sha256_file(track3_tuned_hparams.__file__), "
                         "groups=groups)"],
     ["                       table_file=os.path.abspath(track3_cmp_hparams.__file__),",
      "                       table_sha256=sweep.sha256_file(track3_cmp_hparams.__file__), groups=groups,",
      "                       cmp=cmp.hparams_extra(ccfg, hp, hp_src, init_sha, res, mrec, model))"]),
    ("5.8", (368, None), [], ["            mrec.flush()"]),
    ("5.8", (392, None), [], ["        mrec.before_step()"]),
    ("5.8", (394, None), [], ["        mrec.after_step(step)"]),
    ("5.8", (400, None), [], ["    mrec.finish()"]),
]
DOC_H_OLD = [
    "exp03 stream M (spec 11-1 sec. 5): record #37 (third_party/modded_nanogpt/track3_37_muonh.py) run at another "
    "batch",
    "and with the settings of scripts/track3_muonh_hparams.py, with the records of track3_sweep_common and, at the "
    "chosen",
    "steps, the estimates of scripts/track3_sweep37_cbs.py. It differs from #37 only by D1-D13 of spec 11-1 sec. 5 "
    "and these",
    "lines (tests/test_sweep37.py checks this).",
]
DOC_H = [
    "exp03 TODO12 (spec 14-1 sec. 6): the MuonH copy of the comparison, made from scripts/track3_sweep37_tuned.py, "
    "with the",
    "settings of scripts/track3_cmp_hparams.py and the seed, the reserved shards and the record of the 72 matrices of",
    "scripts/track3_cmp_common.py, and without the in-training estimates (decision S5). CMP_METHOD=muonh runs MuonH;",
    "CMP_METHOD=muon2 runs the same lines with the hyperball step off (W - lr U, the one branch in MuonH.step) and "
    "its own",
    "matrix lr, both given by resolve(). It differs from track3_sweep37_tuned.py only by spec 14-1 sec. 6 and these "
    "lines",
    "(tests/test_cmp_s1.py checks this).",
]
DIFF_H = [
    ("6.1", (2, 5), DOC_H_OLD, DOC_H),
    ("6.2", (36, 37), ["import track3_muonh_hparams", "import track3_sweep37_cbs as cbs"],
     ["import track3_cmp_hparams", "import track3_cmp_common as cmp"]),
    ("6.4", (60, 60), ["    file_iter = iter(cbs.guard_train_files(files))"],
     ["    file_iter = iter(cmp.guard_train_files(files))"]),
    ("6.6", (222, 222), ["    def __init__(self, params, lr=0.014, mu=0.95):"],
     ["    def __init__(self, params, lr=0.014, mu=0.95, hyperball=True):"]),
    ("6.6", (225, 225), ["        defaults = dict(lr=lr, mu=mu)"], ["        defaults = dict(lr=lr, mu=mu, hyperball=hyperball)"]),
    ("6.6", (242, 242), ['                    scale_invariant_update_(p, update, group["lr"])'],
     ['                    if group["hyperball"]:', '                        scale_invariant_update_(p, update, group["lr"])',
      "                    else:", '                        p.add_(update, alpha=-group["lr"])']),
    ("6.3", (278, 279), ["ccfg = cbs.load_config()", "hp = track3_muonh_hparams.hparams(ccfg.setting, cfg.batch_tokens)"],
     ['ccfg = cmp.load_config("h")', 'hp, hp_src = track3_cmp_hparams.resolve("h", ccfg, cfg.batch_tokens)']),
    ("6.3", (281, 281), ["print0(cbs.config_line(ccfg))"], ["print0(cmp.config_line(ccfg))"]),
    ("6.4", (287, 287), ["res = cbs.reserved(plan)"], ["res = cmp.reserved(plan)"]),
    ("6.5", (312, None), [], ["    cmp.seed(ccfg.seed)"]),
    ("6.5", (331, None), [], ["    init_sha = cmp.init_hash(model) if dist.get_rank() == 0 else None"]),
    ("6.6", (342, 342), ["    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp.muon_lr, "
                         "mu=hp.muon_mu)"],
     ["    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp.muon_lr, mu=hp.muon_mu,",
      "                       hyperball=hp.hyperball)"]),
    ("6.9", (369, None), [], ["    mrec = cmp.MatrixRecorder(model, cfg.out, ccfg.record_matrix, train_steps)"]),
    ("6.8", (372, 372), ['                                                   "cooldown_frac")}'],
     ['                                                   "cooldown_frac", "hyperball")}']),
    ("6.7, 6.8", (376, 379), ["                       table_file=os.path.abspath(track3_muonh_hparams.__file__),",
                              "                       table_sha256=sweep.sha256_file(track3_muonh_hparams.__file__),",
                              "                       cbs_file=os.path.abspath(cbs.__file__), "
                              "cbs_sha256=sweep.sha256_file(cbs.__file__),",
                              "                       muonh_config=ccfg._asdict(), groups=groups)"],
     ["                       table_file=os.path.abspath(track3_cmp_hparams.__file__),",
      "                       table_sha256=sweep.sha256_file(track3_cmp_hparams.__file__), groups=groups,",
      "                       cmp=cmp.hparams_extra(ccfg, hp, hp_src, init_sha, res, mrec, model))"]),
    ("6.7", (384, 385), ["    hooks = cbs.Hooks(ccfg, model, optimizers, batch_size, train_steps, eval_steps, plan, res, "
                         "out=cfg.out,",
                         "                      print0=print0, load_shard=_load_data_shard, "
                         "ns_fn=zeropower_via_newtonschulz5)"], []),
    ("6.9", (421, None), [], ["            mrec.flush()"]),
    ("6.7", (436, 436), ["        hooks.before_step(step)"], []),
    ("6.7", (441, 441), ["        hooks.begin_microbatches(step, len(inputs) // mbs, inputs, targets)"], []),
    ("6.7", (446, 446), ["            hooks.after_microbatch(i)"], []),
    ("6.7", (451, 451), ["        hooks.before_opt_step(step)"], []),
    ("6.9", (454, None), [], ["        mrec.before_step()"]),
    ("6.9", (456, None), [], ["        mrec.after_step(step)"]),
    ("6.7, 6.9", (463, 463), ["    hooks.finish()"], ["    mrec.finish()"]),
]


def diff_ops(a_path, b_path):
    a, b = Path(a_path).read_text().splitlines(), Path(b_path).read_text().splitlines()
    got = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            got.append(((i1 + 1, i2) if i2 > i1 else (i1, None), a[i1:i2], b[j1:j2]))
    return a, b, got


@pytest.mark.parametrize("orig, copy_, expected", [(W36, CW, DIFF_W), (W37, CH, DIFF_H)], ids=["w", "h"])
def test_a1_the_copy_differs_only_by_the_spec_items(orig, copy_, expected):
    a, b, got = diff_ops(orig, copy_)
    assert got == [(where, removed, added) for _, where, removed, added in expected]
    assert len(b) - len(a) == sum(len(d[3]) - len(d[2]) for d in expected)
    compile(copy_.read_text(), str(copy_), "exec")


def _method_branches(tree):
    """Every if / conditional expression / comparison that mentions a method name, .method, hyperball or restore."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            text = ast.unparse(node.test)
            if any(w in text for w in ("muonw", "muon1", "muonh", "muon2", "method", "hyperball", "restore")):
                out.append(text)
        if isinstance(node, ast.Compare):
            consts = [c.value for c in ast.walk(node) if isinstance(c, ast.Constant)]
            if any(c in ("muonw", "muon1", "muonh", "muon2") for c in consts):
                out.append(ast.unparse(node))
    return out


def test_a1_no_method_branch_in_the_w_copy():
    tree = ast.parse(CW.read_text())
    assert _method_branches(tree) == []
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "method" not in attrs and "restore" not in attrs  # the copy never reads which method it runs


def test_a1_the_h_copy_branches_once_in_muonh_step():
    tree = ast.parse(CH.read_text())
    assert _method_branches(tree) == ["group['hyperball']"]
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "MuonH")
    step = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "step")
    ifs = [n for n in ast.walk(step) if isinstance(n, ast.If) and "hyperball" in ast.unparse(n.test)]
    assert len(ifs) == 1
    assert ast.unparse(ifs[0].body[0]) == "scale_invariant_update_(p, update, group['lr'])"
    assert ast.unparse(ifs[0].orelse[0]) == "p.add_(update, alpha=-group['lr'])"
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "method" not in attrs and "restore" not in attrs


# ----------------------------------------------------------------------------- 2. A2: the settings table

W_EXPECTED = {  # spec 14-1 sec. 3.1, written out again here
    ("rec", 524288): (0.025, 0.05, 0.95, 0.7, 0.004, 0.015, 0.8, 0.95, 1e-10, 0.001, 0.7, 3250, 3.2787),
    ("dang", 131072): (0.0176777, 0.025, 0.95, 0.494974, 0.00282842, 0.0106066, 0.8, 0.993629, 1e-10, 0.001, 0.8,
                       13000, 3.2656),
    ("dang", 262144): (0.0210224, 0.05, 0.95, 0.588627, 0.00336358, 0.0126134, 0.8, 0.984992, 1e-10, 0.001, 0.8, 6500,
                       3.2678),
    ("dang", 524288): (0.025, 0.05, 0.95, 0.7, 0.004, 0.015, 0.8, 0.964645, 1e-10, 0.001, 0.7, 3250, 3.2774),
    ("dang", 1048576): (0.025, 0.1, 0.95, 0.989949, 0.00565685, 0.0212132, 0.8, 0.930539, 1e-10, 0.001, 0.8, 1625,
                        3.3108),
    ("dang", 2097152): (0.025, 0.1, 0.95, 0.7, 0.004, 0.015, 0.858579, 0.907, 1e-10, 0.001, 0.4, 813, 3.3659),
}
H_EXPECTED = {  # spec 14-1 sec. 3.2
    ("rec", 524288): (0.018, 0.95, 0.91, 0.0064, 0.0195, 0.8, 0.95, 1e-10, 0.001, 0.85, 1.0, 3250, 3.2786),
    ("dang", 131072): (0.009, 0.95, 0.3, 0.003125, 0.01, 0.8, 0.99363, 1e-10, 0, 0.4, 1.0, 13000, 3.2629),
    # spec 14-4 sec. 3 (todo12.md stage 3-1, U3)
    ("dang", 262144): (0.0127279, 0.95, 0.424264, 0.00441942, 0.0141421, 0.83182, 0.98738, 1e-10, 0, 0.4, 1.0, 6500,
                       None),
    ("dang", 524288): (0.018, 0.95, 0.6, 0.00625, 0.02, 0.85858, 0.975, 1e-10, 0, 0.4, 1.0, 3250, 3.2772),
    ("dang", 1048576): (0.025456, 0.95, 0.6, 0.00625, 0.02, 0.9, 0.95125, 1e-10, 0, 0.4, 1.0, 1625, 3.3074),
    ("dang", 2097152): (0.036, 0.95, 0.6, 0.00625, 0.02, 0.9, 0.93442, 1e-10, 0, 0.4, 1.0, 813, 3.3715),
}


def test_a2_the_table_values():
    assert {k: tuple(r)[1:] for k, r in H.TABLE_W.items()} == W_EXPECTED
    assert {k: tuple(r)[1:] for k, r in H.TABLE_H.items()} == H_EXPECTED
    assert all(r.batch_tokens == b for (_, b), r in list(H.TABLE_W.items()) + list(H.TABLE_H.items()))
    assert list(H.HparamsW._fields) == ["batch_tokens", "muon_lr", "muon_wd", "muon_mu", "adam_lr_embed",
                                        "adam_lr_head", "adam_lr_scalar", "adam_beta1", "adam_beta2", "adam_eps",
                                        "adam_wd", "cooldown_frac", "ref_steps", "ref_val_loss"]
    assert list(H.HparamsH._fields) == list(H.RowH._fields) + ["hyperball"]
    assert H.MUON2_BASE_LR == {("rec", 524288): 0.025, ("dang", 131072): 0.0125, ("dang", 262144): 0.0176777,
                               ("dang", 524288): 0.025, ("dang", 1048576): 0.0353553, ("dang", 2097152): 0.05}
    assert ("dang", 262144) in H.TABLE_H  # spec 14-4 sec. 3 (U3), which replaced proposal P6
    assert H.PAIRS == cmp.PAIRS and H.SETTINGS == cmp.SETTINGS and H.RESTORABLE == cmp.RESTORABLE


def test_a2_the_half_x_row_of_pair_h_from_its_neighbours():
    """Spec 14-4 sec. 3 (U3): the lrs are the geometric means of the two dang rows beside it, beta1 and beta2 those of
    1 - beta, rounded to 6 significant digits and 5 decimals; the rest is the same in both; ref_steps is pair w's."""
    lo, hi, row = H.TABLE_H[("dang", 131072)], H.TABLE_H[("dang", 524288)], H.TABLE_H[("dang", 262144)]
    for k in ("muon_lr", "adam_lr_embed", "adam_lr_head", "adam_lr_scalar"):
        assert getattr(row, k) == float(f"{math.sqrt(getattr(lo, k) * getattr(hi, k)):.6g}"), k
    for k in ("adam_beta1", "adam_beta2"):
        assert getattr(row, k) == round(1 - math.sqrt((1 - getattr(lo, k)) * (1 - getattr(hi, k))), 5), k
    for k in ("muon_mu", "adam_eps", "adam_wd", "aux_cooldown_frac", "matrix_cooldown_frac"):
        assert getattr(lo, k) == getattr(hi, k) == getattr(row, k), k
    assert row.ref_steps == H.TABLE_W[("dang", 262144)].ref_steps == 6500 and row.ref_val_loss is None


def test_a2_muon2s_base_lr_follows_muonhs_ratio():
    """Spec 14-4 sec. 3 (U2): 0.025 x the ratio of MuonH's matrix lr to its 1x one in Dang et al.'s rows (sqrt(2) at
    2x, not the table's rounded 0.025456 / 0.018; 1/sqrt(2) at 1/2x), to 7 decimals."""
    ratio = {131072: H.TABLE_H[("dang", 131072)].muon_lr / H.TABLE_H[("dang", 524288)].muon_lr,
             262144: 1 / math.sqrt(2), 1048576: math.sqrt(2),
             2097152: H.TABLE_H[("dang", 2097152)].muon_lr / H.TABLE_H[("dang", 524288)].muon_lr}
    assert (ratio[131072], ratio[2097152]) == (0.5, 2.0)
    for b, r in ratio.items():
        assert H.MUON2_BASE_LR[("dang", b)] == round(0.025 * r, 7), b
    assert H.MUON2_BASE_LR[("dang", 524288)] == 0.025


def test_a2_the_dang_rows_of_pair_w_are_todo8s():
    for b, row in HP8.TABLE.items():
        ours = H.TABLE_W[("dang", b)]._asdict()
        theirs = dict(row._asdict(), batch_tokens=b)
        theirs["ref_steps"], theirs["ref_val_loss"] = theirs.pop("dang_steps"), theirs.pop("dang_val_loss")
        assert ours == theirs, b
    assert sorted(b for s, b in H.TABLE_W if s == "dang") == sorted(HP8.TABLE)


class Capture:
    """Stands in for AdamW / Muon / MuonH: keeps what the record code passes."""

    def __init__(self, params, **kw):
        self.params, self.kw = params, kw
        self.param_groups = [dict(g) for g in params] if isinstance(params[0], dict) else [dict(params=params)]


def record_values(path, muon_cls):
    """The settings the record code passes to its optimizers, run on a meta-device model of the record's own classes."""
    ns = dict(torch=torch, nn=nn, F=F, Tensor=torch.Tensor)
    exec(between(path, "class RMSNorm", "########################################\n#              Optimizer"), ns)
    with torch.device("meta"):
        model = ns["GPT"](vocab_size=50304, num_layers=12, model_dim=768)
    run = dict(model=model, AdamW=Capture, **{muon_cls: Capture})
    exec(between(path, "    optimizer1 = AdamW(", "    optimizers = [optimizer1, optimizer2]"), run)
    return run["optimizer1"], run["optimizer2"]


def test_a2_the_rec_rows_are_the_record_codes():
    o1, o2 = record_values(REC36, "Muon")
    text = REC36.read_text().splitlines()
    assert text[190] == "    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):"  # line 191: mu
    assert text[300] == "    def set_hparams(step, cooldown_frac=0.7):"  # line 301
    r = H.TABLE_W[("rec", 524288)]
    assert [g["lr"] for g in o1.param_groups] == [r.adam_lr_embed, r.adam_lr_head, r.adam_lr_scalar]
    assert o1.kw == dict(betas=(r.adam_beta1, r.adam_beta2), eps=r.adam_eps, weight_decay=r.adam_wd, fused=True)
    assert o2.kw == dict(lr=r.muon_lr, weight_decay=r.muon_wd) and r.muon_mu == 0.95 and r.cooldown_frac == 0.7
    o1, o2 = record_values(REC37, "MuonH")
    text = REC37.read_text().splitlines()
    assert text[211] == "    def __init__(self, params, lr=0.014, mu=0.95):"  # line 212: mu
    assert text[332].startswith('        group["cooldown_frac"] = 0.85') and text[334] == '        group["cooldown_frac"] = 1.0'
    r = H.TABLE_H[("rec", 524288)]
    assert [g["lr"] for g in o1.param_groups] == [r.adam_lr_embed, r.adam_lr_head, r.adam_lr_scalar]
    assert o1.kw == dict(betas=(r.adam_beta1, r.adam_beta2), eps=r.adam_eps, weight_decay=r.adam_wd, fused=True)
    assert o2.kw == dict(lr=r.muon_lr) and r.muon_mu == 0.95
    assert (r.aux_cooldown_frac, r.matrix_cooldown_frac) == (0.85, 1.0)


def ccfg(method, setting="rec", mu=None, lr_mult=1.0, restore=False):
    return SimpleNamespace(method=method, setting=setting, mu=mu, lr_mult=lr_mult, restore=restore)


@pytest.mark.parametrize("pair", ["w", "h"])
@pytest.mark.parametrize("setting", ["rec", "dang"])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("restore", [False, True])
def test_a2_resolve_every_combination(pair, setting, batch, restore):
    table = H.TABLE_W if pair == "w" else H.TABLE_H
    for method in H.PAIRS[pair]:
        c = ccfg(method, setting, restore=restore)
        if restore and method in ("muonw", "muonh"):
            with pytest.raises(SystemExit, match="restore is only for"):
                H.resolve(pair, c, batch)
            continue
        if (setting, batch) not in table or (method == "muon2" and not restore
                                             and (setting, batch) not in H.MUON2_BASE_LR):
            with pytest.raises(SystemExit):
                H.resolve(pair, c, batch)
            continue
        hp, src = H.resolve(pair, c, batch)
        row = table[(setting, batch)]._asdict()
        want = dict(row)
        if pair == "w":
            if method == "muon1" and not restore:
                want["muon_wd"] = 0.0
            assert type(hp) is H.HparamsW
        else:
            want["hyperball"] = not (method == "muon2" and not restore)
            if method == "muon2" and not restore:
                want["muon_lr"] = H.MUON2_BASE_LR[(setting, batch)]
            assert type(hp) is H.HparamsH
        assert hp._asdict() == want
        assert src["row"] == row and src["method"] == method and src["setting"] == setting
        assert src["changed"] == {k: dict(row=row[k], used=want[k]) for k in row if row[k] != want[k]}


def test_a2_resolve_overrides_and_refusals():
    hp, src = H.resolve("w", ccfg("muon1", mu=0.9, lr_mult=2.0), 524288)
    assert (hp.muon_mu, hp.muon_lr, hp.muon_wd) == (0.9, 0.05, 0.0)
    assert (hp.adam_lr_embed, hp.adam_lr_head, hp.adam_lr_scalar) == (0.7, 0.004, 0.015)  # aux lrs not multiplied
    assert set(src["changed"]) == {"muon_mu", "muon_lr", "muon_wd"}
    hp, _ = H.resolve("h", ccfg("muon2", mu=0.0, lr_mult=0.5), 524288)
    assert (hp.muon_mu, hp.muon_lr, hp.hyperball) == (0.0, 0.0125, False)
    hp, _ = H.resolve("h", ccfg("muonh", lr_mult=1.0), 524288)
    assert hp.muon_lr == 0.018 and hp.hyperball is True
    for bad in (dict(mu=1.0), dict(mu=-0.1), dict(lr_mult=0.0), dict(lr_mult=-1.0), dict(mu=math.nan)):
        with pytest.raises(SystemExit):
            H.resolve("w", ccfg("muonw", **bad), 524288)
    for pair, method in (("w", "muonh"), ("h", "muon1"), ("x", "muonw")):
        with pytest.raises(SystemExit):
            H.resolve(pair, ccfg(method), 524288)
    with pytest.raises(SystemExit, match="setting"):
        H.resolve("w", ccfg("muonw", setting="rec37"), 524288)
    with pytest.raises(SystemExit, match="restore is only for"):
        H.resolve("w", ccfg("muonw", restore=True), 524288)


def test_a2_the_table_reads_no_other_table():
    tree = ast.parse((REPO / "scripts" / "track3_cmp_hparams.py").read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names | mods == {"NamedTuple", "typing"}


# ----------------------------------------------------------------------------- 3. A3: the update formulas

def optimizer_parts(path):
    src = between(path, "def zeropower_via_newtonschulz5", "########################################\n#                Setup")
    assert src.count("@torch.compile\n") == 1
    ns = dict(torch=torch, Tensor=torch.Tensor, dist=FAKE_DIST)
    exec(src.replace("@torch.compile\n", ""), ns)
    return ns


SHAPES = [(16, 8), (8, 8), (8, 16)]


def fresh(seed=0):
    g = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(s, generator=g) * 0.05) for s in SHAPES]
    grads = [torch.randn(s, generator=g) for s in SHAPES]
    return params, grads


def stepped(cls, seed=0, **kw):
    params, grads = fresh(seed)
    for p, g in zip(params, grads):
        p.grad = g.clone()
    opt = cls(params, **kw)
    opt.step()
    return params, opt


def direction(ns, seed=0, mu=0.95):
    """U of each parameter, by the copy's own muon_update, on copies of the gradient and a zero momentum."""
    params, grads = fresh(seed)
    return {tuple(p.shape): ns["muon_update"](g.clone(), torch.zeros_like(g), mu=mu) for p, g in zip(params, grads)}


def test_a3_muonw_and_muon1():
    cw, orig = optimizer_parts(CW), optimizer_parts(W36)
    a, _ = stepped(cw["Muon"], lr=0.025, weight_decay=0.05, mu=0.95)
    b, _ = stepped(orig["Muon"], lr=0.025, weight_decay=0.05, mu=0.95)
    assert all(torch.equal(x, y) for x, y in zip(a, b))  # muonw: the original function
    p1, opt = stepped(cw["Muon"], lr=0.025, weight_decay=0.0, mu=0.95)
    U = direction(cw)
    w0, _ = fresh()
    for p, w in zip(p1, w0):
        assert torch.equal(p.detach(), w.detach().add(U[tuple(p.shape)], alpha=-0.025))  # muon1: W - lr U
        assert U[tuple(p.shape)].dtype == torch.bfloat16


def test_a3_muonh_and_muon2():
    ch, orig = optimizer_parts(CH), optimizer_parts(W37)
    a, _ = stepped(ch["MuonH"], lr=0.018, mu=0.95, hyperball=True)
    b, _ = stepped(orig["MuonH"], lr=0.018, mu=0.95)
    assert all(torch.equal(x, y) for x, y in zip(a, b))  # muonh: the original function
    U = direction(ch)
    w0, _ = fresh()
    for p, w in zip(a, w0):
        ref = w.detach().clone()
        ch["scale_invariant_update_"](ref, U[tuple(p.shape)], 0.018)
        assert torch.equal(p.detach(), ref)  # the hyperball branch is scale_invariant_update_
    p2, _ = stepped(ch["MuonH"], lr=0.025, mu=0.95, hyperball=False)
    for p, w in zip(p2, w0):
        assert torch.equal(p.detach(), w.detach().add(U[tuple(p.shape)], alpha=-0.025))  # muon2: W - lr U
    assert ch["MuonH"]([nn.Parameter(torch.zeros(2, 2))]).defaults == dict(lr=0.014, mu=0.95, hyperball=True)


def test_a3_the_hyperball_step_is_computed_in_bfloat16():
    """todo12.md, note for stage 3: #37 line 214 (lr * update * p_norm / u_norm) stays in bfloat16 by PyTorch's type
    promotion, since update is bfloat16 and the norms are 0-dim; the copy keeps it."""
    ch = optimizer_parts(CH)
    w, g = fresh()
    U = ch["muon_update"](g[0].clone(), torch.zeros_like(g[0]))
    p_norm, u_norm = w[0].detach().norm(), U.norm()
    step = 0.018 * U * p_norm / torch.clamp(u_norm, min=1e-10)
    assert (U.dtype, p_norm.dtype, step.dtype) == (torch.bfloat16, torch.float32, torch.bfloat16)
    assert (w[0].detach() - step).dtype == torch.float32
    assert "new_param = param - lr * update * p_norm / torch.clamp(u_norm, min=eps)" in CH.read_text()


# ----------------------------------------------------------------------------- 4. A4: the record of the matrices

class Mats(nn.Module):
    def __init__(self, shapes, zero=()):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(i, o) for o, i in shapes])
        for k in zero:
            self.blocks[k].weight.data.zero_()


def xiao(w0, w1):
    """The formula of spec 14-1 sec. 4.4, written directly in float64."""
    a, b = w0.double(), w1.double()
    norm = torch.sqrt((a * a).sum())
    dot = (a * b).sum()
    t = b - (dot / norm ** 2) * a
    return float(norm), float(torch.atan2(torch.sqrt((t * t).sum()), dot / norm))


REAL = [(768, 768), (3072, 768), (768, 3072)]


def test_a4_values_match_the_formula(tmp_path):
    torch.manual_seed(1)
    model = Mats(REAL + [(8, 8)], zero=(3,))
    rec = cmp.MatrixRecorder(model, tmp_path, True, train_steps=3, n_expected=4)
    assert rec.names == [f"blocks.{k}.weight" for k in range(4)]
    want = []
    for step in range(3):
        before = [p.detach().clone() for p in rec.params]
        rec.before_step()
        with torch.no_grad():
            for k, p in enumerate(rec.params):
                p.add_(torch.randn_like(p) * (0.02 if k else 0.5))
        after = [p.detach().clone() for p in rec.params]
        state = torch.get_rng_state()
        rec.after_step(step)
        assert torch.equal(torch.get_rng_state(), state)  # no random number
        assert all(torch.equal(p.detach(), x) for p, x in zip(rec.params, after))  # nothing written
        want.append([xiao(x, y) if float(x.abs().sum()) else (0.0, math.nan) for x, y in zip(before, after)])
    rec.flush()
    data = (tmp_path / cmp.DATA_FILE).read_bytes()
    meta = json.loads((tmp_path / cmp.META_FILE).read_text())
    assert len(data) == 3 * 9 * 8 and meta["rows"] == 3 and meta["values_per_row"] == 9
    rows = torch.frombuffer(bytearray(data), dtype=torch.float64).reshape(3, 9)
    for t in range(3):
        assert rows[t, 0] == t
        for j in range(4):
            norm, angle = want[t][j]
            got_n, got_a = float(rows[t, 1 + j]), float(rows[t, 5 + j])
            if j == 3 and t == 0:  # the zero matrix: norm 0, angle NaN
                assert got_n == 0 and math.isnan(got_a)
                continue
            assert abs(got_n / norm - 1) <= 1e-12 and abs(got_a / angle - 1) <= 1e-12, (t, j)


def test_a4_flush_appends_and_describes(tmp_path):
    model = Mats([(4, 3), (3, 4)])
    rec = cmp.MatrixRecorder(model, tmp_path, True, train_steps=10, n_expected=2)
    for step in range(5):
        rec.before_step()
        with torch.no_grad():
            for p in rec.params:
                p.mul_(1.01)
        rec.after_step(step)
        if step in (1, 4):
            rec.flush()
    rec.finish()
    meta = json.loads((tmp_path / cmp.META_FILE).read_text())
    assert meta["rows"] == 5 and meta["first_step"] == 0 and meta["last_step"] == 4 and meta["finished"] is True
    assert meta["names"] == ["blocks.0.weight", "blocks.1.weight"] and meta["shapes"] == [[4, 3], [3, 4]]
    assert meta["columns"] == ["step", "norm blocks.0.weight", "norm blocks.1.weight", "angle blocks.0.weight",
                               "angle blocks.1.weight"]
    assert meta["units"]["angle"] == "rad" and "|W_t| = 0" in meta["nan"] and "80b4741" in meta["formula_source"]
    assert meta["record_seconds"]["total"] is None  # not on CUDA: not timed
    rows = torch.frombuffer(bytearray((tmp_path / cmp.DATA_FILE).read_bytes()), dtype=torch.float64).reshape(5, 5)
    assert rows[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert torch.allclose(rows[:, 3:], torch.zeros(5, 2, dtype=torch.float64), atol=1e-6)  # scaling: no rotation


def test_a4_record_off_does_nothing(tmp_path, monkeypatch):
    model = Mats([(4, 3), (3, 4)])
    rec = cmp.MatrixRecorder(model, tmp_path, False, train_steps=10, n_expected=2)

    def refuse(*a, **k):
        raise AssertionError("computed with the record off")
    monkeypatch.setattr(torch, "dot", refuse)
    for step in range(3):
        rec.before_step()
        rec.after_step(step)
    rec.flush()
    rec.finish()
    assert rec._snap is None and rec._a is None and list(tmp_path.iterdir()) == []
    assert rec.names == ["blocks.0.weight", "blocks.1.weight"]


def test_a4_the_real_model_has_72_matrices_in_model_order():
    ns = dict(torch=torch, nn=nn, F=F, Tensor=torch.Tensor)
    exec(between(CW, "class RMSNorm", "########################################\n#              Optimizer"), ns)
    with torch.device("meta"):
        model = ns["GPT"](vocab_size=50304, num_layers=12, model_dim=768)
    rec = cmp.MatrixRecorder(model, "/nonexistent", False, train_steps=1)
    kinds = ["attn.q", "attn.k", "attn.v", "attn.proj", "mlp.fc", "mlp.proj"]
    assert rec.names == [f"blocks.{i}.{k}.weight" for i in range(12) for k in kinds]
    with pytest.raises(SystemExit, match="72 expected"):
        cmp.MatrixRecorder(Mats([(4, 3)]), "/nonexistent", True, train_steps=1)


# ----------------------------------------------------------------------------- 5. A5: the reserved shards

def write_shards(root, tokens):
    d = root / "data" / "fineweb10B"
    d.mkdir(parents=True)
    for k, n in enumerate(tokens, start=1):
        head = struct.pack("<3i", 20240520, 1, n) + b"\0" * (256 * 4 - 12)
        (d / f"fineweb_train_{k:06d}.bin").write_bytes(head)
    return d


SMALL = dict(seqs=8, seq_len=1024)  # blocks of 8,192 tokens: 122 per 1,000,000-token shard


def test_a5_reserved_shards(tmp_path, monkeypatch):
    d = write_shards(tmp_path, [1_000_000] * 103)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cmp, "_reserved", None)
    with pytest.raises(RuntimeError, match="before reserved"):
        cmp.guard_train_files([])
    plan = S.shard_plan(cmp.TRAIN_PATTERN, 65536, 1425)  # 15 batches per shard: 95 shards
    assert plan["shards_used"] == 95
    res = cmp.reserved(plan, expected_blocks=976, **SMALL)
    assert res["first_index"] == 95 and res["n_blocks"] == 976 and len(res["shards"]) == 8
    assert [s["file"] for s in res["shards"]] == [str(Path.cwd() / Path(cmp.TRAIN_PATTERN).parent
                                                      / f"fineweb_train_{k:06d}.bin") for k in range(96, 104)]
    files = sorted(d.glob("*.bin"))
    assert list(cmp.guard_train_files(files[:95])) == files[:95]
    it = cmp.guard_train_files(files)
    assert [next(it) for _ in range(95)] == files[:95]
    with pytest.raises(ValueError, match="reserved for the probe"):
        next(it)
    with pytest.raises(SystemExit, match="reserved ones start at index 95"):
        cmp.reserved(S.shard_plan(cmp.TRAIN_PATTERN, 65536, 1426), expected_blocks=976, **SMALL)
    with pytest.raises(SystemExit, match="blocks, 975 expected"):
        cmp.reserved(plan, expected_blocks=975, **SMALL)
    with pytest.raises(SystemExit, match="shard plan is of"):
        cmp.reserved(dict(plan, pattern="data/x_*.bin"), **SMALL)
    (d / "fineweb_train_000103.bin").unlink()
    with pytest.raises(SystemExit, match="102 shards match"):
        cmp.reserved(S.shard_plan(cmp.TRAIN_PATTERN, 65536, 100), **SMALL)


def test_a5_the_constants():
    assert (cmp.TRAIN_PATTERN, cmp.EXPECTED_TRAIN_SHARDS, cmp.RESERVED_SHARDS, cmp.EXPECTED_BLOCKS) == (
        "data/fineweb10B/fineweb_train_*.bin", 103, 8, 83)
    import track3_cbs_probe as P
    assert cmp.reserved.__kwdefaults__["seqs"] == P.PROBE_SEQS == 8192 and cmp.reserved.__kwdefaults__["seq_len"] == 1024


# ----------------------------------------------------------------------------- 6. A6: no in-training estimates

@pytest.mark.parametrize("path", [CW, CH, REPO / "scripts" / "track3_cmp_common.py",
                                  REPO / "scripts" / "track3_cmp_hparams.py"], ids=lambda p: p.name)
def test_a6_no_stream_m_module_is_imported(path):
    tree = ast.parse(path.read_text())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not mods & {"track3_sweep37_cbs", "track3_muonh_hparams"}
    code = "\n".join(ast.unparse(n) for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value,
                                                                                                    ast.Constant)))
    assert "track3_sweep37_cbs" not in code and "track3_muonh_hparams" not in code and "cbs." not in code


# ----------------------------------------------------------------------------- 7. A7: the log lines before step 0

PRINTS = {  # every print0 of the copies (the first argument as written)
    "code", "'=' * 100", "f'Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}' + "
    "f' on {torch.cuda.get_device_name(device)} with world_size {dist.get_world_size()}'",
    "sweep.config_line(cfg)", "cmp.config_line(ccfg)", "'tuned_hparams: ' + json.dumps(hp_used, sort_keys=True)",
    "f'step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s' + "
    "f' step_avg:{1000 * step_avg:.2f}ms'",
    "f'step:{step + 1}/{train_steps} train_time:{approx_training_time:.3f}s' + "
    "f' step_avg:{1000 * approx_training_time / (step + 1):.2f}ms'",
}


@pytest.mark.parametrize("path", [CW, CH], ids=["w", "h"])
def test_a7_the_copies_print_only_these_lines(path):
    tree = ast.parse(path.read_text())
    got = {ast.unparse(n.args[0]) for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print0"}
    assert got == PRINTS


def test_a7_a_log_with_every_line_before_step_0_reads(tmp_path, monkeypatch):
    model = Mats([(4, 3)])
    env = dict(SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_OUT=str(tmp_path / "sweep"))
    cfg = S.load_config(env, argv=["x"])
    lines = []
    for pair, path in (("w", CW), ("h", CH)):
        method = H.PAIRS[pair][1]
        c = cmp.load_config(pair, dict(CMP_METHOD=method, CMP_SETTING="rec", CMP_SEED="0"))
        hp, src = H.resolve(pair, c, 524288)
        mrec = cmp.MatrixRecorder(model, tmp_path, False, 3250, n_expected=1)
        res = dict(shards=[], first_index=95, n_blocks=83)
        hp_used = dict(batch_tokens=524288, row=hp._asdict(), table_file="t", table_sha256="s", groups={},
                       cmp=cmp.hparams_extra(c, hp, src, "ab" * 32, res, mrec, model))
        assert "val_loss" in json.dumps(hp_used)  # ref_val_loss: the reason the line must be skipped
        text = path.read_bytes() + b"\n" + "\n".join([
            "=" * 100, "Running PyTorch 2.14.0 compiled for CUDA 13.0 on NVIDIA H100 with world_size 1", "=" * 100,
            S.config_line(cfg), cmp.config_line(c), "tuned_hparams: " + json.dumps(hp_used, sort_keys=True),
            "step:0/3250 val_loss:10.82580 train_time:0.000s step_avg:nanms",
            "step:25/3250 val_loss:7.10000 train_time:30.000s step_avg:1200.00ms"]).encode() + b"\n"
        log = track3_log.parse(text)
        assert len(log.trials) == 1 and log.trials[0].malformed == [] and len(log.trials[0].points) == 2
        assert log.code == path.read_bytes() + b"\n"
        assert "val_loss" not in cmp.config_line(c)
        lines.append(text)
    assert len(lines) == 2


# ----------------------------------------------------------------------------- 8. the CMP_* settings

def test_load_config_normal():
    c = cmp.load_config("w", dict(CMP_METHOD="muon1", CMP_SETTING="dang", CMP_SEED="3", OTHER="x"))
    assert c == cmp.CmpConfig("w", "muon1", "dang", 3, None, 1.0, True, False,
                              dict(CMP_METHOD="muon1", CMP_SETTING="dang", CMP_SEED="3"))
    c = cmp.load_config("h", dict(CMP_METHOD="muon2", CMP_SETTING="rec", CMP_SEED="0", CMP_MU="0.9",
                                  CMP_LR_MULT="1.4142", CMP_RECORD_MATRIX="0", CMP_RESTORE="1"))
    assert (c.mu, c.lr_mult, c.record_matrix, c.restore) == (0.9, 1.4142, False, True)
    c = cmp.load_config("w", dict(CMP_METHOD="muonw", CMP_SETTING="rec", CMP_SEED="18446744073709551615",
                                  CMP_MU="0", CMP_LR_MULT=".5"))
    assert (c.seed, c.mu, c.lr_mult) == (2**64 - 1, 0.0, 0.5)


BASE = dict(CMP_METHOD="muonw", CMP_SETTING="rec", CMP_SEED="0")


@pytest.mark.parametrize("pair, change, msg", [
    ("w", dict(CMP_EXTRA="1"), "unknown variables"),
    ("w", dict(CMP_METHOD="muonh"), "CMP_METHOD must be one of muonw, muon1"),
    ("h", dict(CMP_METHOD="muonw"), "CMP_METHOD must be one of muonh, muon2"),
    ("w", dict(CMP_METHOD=None), "CMP_METHOD"),
    ("w", dict(CMP_SETTING="rec36"), "CMP_SETTING"),
    ("w", dict(CMP_SETTING=None), "CMP_SETTING"),
    ("w", dict(CMP_SEED=None), "CMP_SEED is required"),
    ("w", dict(CMP_SEED="-1"), "CMP_SEED must be"),
    ("w", dict(CMP_SEED="01"), "CMP_SEED must be"),
    ("w", dict(CMP_SEED="1.0"), "CMP_SEED must be"),
    ("w", dict(CMP_SEED=str(2**64)), "CMP_SEED must be"),
    ("w", dict(CMP_MU="1"), r"CMP_MU must be in \[0, 1\)"),
    ("w", dict(CMP_MU="-0.1"), "CMP_MU must be a number"),
    ("w", dict(CMP_MU="nan"), "CMP_MU must be a number"),
    ("w", dict(CMP_MU="1e999"), "CMP_MU must be finite"),
    ("w", dict(CMP_MU=""), "CMP_MU must be a number"),
    ("w", dict(CMP_LR_MULT="0"), "CMP_LR_MULT must be positive"),
    ("w", dict(CMP_LR_MULT="inf"), "CMP_LR_MULT must be a number"),
    ("w", dict(CMP_RECORD_MATRIX="yes"), "CMP_RECORD_MATRIX must be 0 or 1"),
    ("w", dict(CMP_RESTORE="2"), "CMP_RESTORE must be 0 or 1"),
    ("w", dict(CMP_RESTORE="1"), "CMP_RESTORE=1 is only for muon1, muon2"),
    ("h", dict(CMP_METHOD="muonh", CMP_RESTORE="1"), "CMP_RESTORE=1 is only for"),
])
def test_load_config_refusals(pair, change, msg):
    env = dict(BASE, CMP_METHOD="muonw" if pair == "w" else "muonh")
    for k, v in change.items():
        if v is None:
            env.pop(k)
        else:
            env[k] = v
    with pytest.raises(SystemExit, match=msg):
        cmp.load_config(pair, env)


def test_config_line_and_seed_and_init_hash():
    c = cmp.load_config("w", BASE)
    line = cmp.config_line(c)
    assert line.startswith("cmp_config: ") and "val_loss" not in line
    body = json.loads(line[len("cmp_config: "):])
    assert body["config"]["method"] == "muonw" and body["reserved_shards"] == 8
    assert body["table_sha256"] == hashlib.sha256((REPO / "scripts" / "track3_cmp_hparams.py").read_bytes()).hexdigest()
    m1, m2 = Mats([(4, 3), (3, 4)]), Mats([(4, 3), (3, 4)])
    cmp.seed(5)
    with torch.no_grad():
        for p in m1.parameters():
            p.normal_()
    cmp.seed(5)
    with torch.no_grad():
        for p in m2.parameters():
            p.normal_()
    assert cmp.init_hash(m1) == cmp.init_hash(m2)
    with torch.no_grad():
        m2.blocks[0].bias[0] += 1
    assert cmp.init_hash(m1) != cmp.init_hash(m2)
    e = nn.Module()
    e.embed = nn.Embedding(5, 3).bfloat16()
    assert len(cmp.init_hash(e)) == 64  # bfloat16 is hashed by its bytes


# ----------------------------------------------------------------------------- 9. the ledger

def test_run_ids():
    assert len(CL.s1_run_id("shortnorec-muonw", "12345678")) == 55 <= CL.MAX_ID
    assert max(len(CL.s1_run_id(s, "12345678")) for s in CL.S1_BY_NAME) == 55  # the stage 1 longest
    assert CL.s1_run_id("det-muonw", "1") == "exp03-step6-muoncmp-s1_check_det-muonw_j1"
    assert CL.train_run_id(2, "repro", "muonh", 524288, 3250, 0, "1") == (
        "exp03-step6-muoncmp-s2_repro_muonh_B524288_K3250_s0_j1")
    with pytest.raises(CL.LedgerError, match="unknown stage 1 sub-run"):
        CL.s1_run_id("det-muon3", "1")
    with pytest.raises(CL.LedgerError, match="at most 64"):  # a 9-digit job id with the longest batch and K
        CL.train_run_id(3, "t" * 7, "muonw", 131072, 52000, 0, "123456789")
    assert CL.method_name("muon1", "rec") == "muon1_rec36" and CL.method_name("muon2", "rec") == "muon2_rec37"
    assert CL.method_name("muonh", "dang") == "muonh_dang"


def longest_train_run_ids():
    """Spec 14-1 sec. 11.9 (revision 1, R3): B131072 and B2097152, K = 4 x ref_steps, a test name of 7 characters,
    an 8-digit job id, made by train_run_id itself."""
    out = []
    for (setting, b), row in list(H.TABLE_W.items()) + list(H.TABLE_H.items()):
        if b in (131072, 2097152):
            for method in CL.PAIR_OF:
                rid = CL.train_run_id(3, "t" * 7, method, b, 4 * row.ref_steps, 0, "12345678")
                out.append((len(rid), rid))
    return max(out)


def test_the_longest_stage_2_3_run_id_fits_64():
    n, rid = longest_train_run_ids()
    assert n == CL.MAX_ID == 64, rid


def test_a_test_name_of_8_characters_stops():
    assert CL.MAX_TEST == 7
    for test in ("t" * 8, "abcdefghij"):
        with pytest.raises(CL.LedgerError, match="at most 7"):
            CL.train_run_id(2, test, "muonw", 524288, 3250, 0, "1")  # stops though the whole name is short


def test_s1_env_of_every_sub_run():
    assert [s["name"] for s in CL.S1_SUBRUNS] == [
        "det-muonw", "det2-muonw", "det-muon1", "det-muonh", "det2-muonh", "det-muon2", "rst-muon1", "rst-muon2",
        "norec-muonw", "norec-muonh", "seed1-muonw", "short-muonw", "short-muon1", "short-muonh", "short-muon2",
        "shortnorec-muonw", "shortnorec-muonh"]
    for s in CL.S1_SUBRUNS:
        env = CL.s1_env(s["name"], f"/w/{s['name']}", "77", "/p")
        det = s["mode"] == "det"
        pair = CL.PAIR_OF[s["method"]]
        assert env["PROBE_TARGET"] == str(REPO / f"scripts/track3_cmp_{pair}.py")
        assert (env["SWEEP_BATCH_TOKENS"], env["SWEEP_TRAIN_STEPS"], env["SWEEP_RECORD"], env["SWEEP_RECORD_TOKENS"],
                env["CMP_SETTING"]) == ("524288", "3250", "1", "13107200", "rec")
        assert env["PROBE_DETERMINISTIC"] == ("1" if det else "0")
        assert ("CUBLAS_WORKSPACE_CONFIG" in env) == det and ("PROBE_SEED" in env) == det
        if det:
            assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and env["PROBE_SEED"] == env["CMP_SEED"]
        assert env["SWEEP_EVAL_TOKENS"] == ("13107200" if det else "65536000")
        assert env["PROBE_STOP"] == str(max(int(x) for x in env["PROBE_STEPS"].split(",")))
        assert env["CMP_RECORD_MATRIX"] == ("1" if s["record"] else "0")
        assert env["CMP_RESTORE"] == ("1" if s["restore"] else "0")
        assert ("SWEEP_SAVE_STEPS" in env) == s["save"]
        if s["save"]:
            assert env["SWEEP_SAVE_STEPS"] == "250"
            assert env["SWEEP_SAVE_DIR"] == f"/p/checkpoints/{CL.s1_run_id(s['name'], '77')}"
        assert env["TORCHINDUCTOR_CACHE_DIR"].startswith(f"/w/{s['name']}/")
        assert env["SWEEP_OUT"] == f"/w/{s['name']}/sweep" and env["PROBE_OUT"] == f"/w/{s['name']}/probe"
    assert CL.s1_env("seed1-muonw", "/w/x", "1", "/p")["CMP_SEED"] == "1"
    assert CL.s1_env("seed1-muonw", "/w/x", "1", "/p")["PROBE_STEPS"] == "0"
    assert CL.s1_env("short-muon2", "/w/x", "1", "/p")["PROBE_STEPS"] == "250"


VERSIONS = dict(torch="2.14.0+cu130", cuda="13.0", triton="3.5.0", python="3.12.14")


def started(tmp_path, sub="det-muonw", job="77"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "manifest.json").write_text("{}\n")
    (tmp_path / "pip.txt").write_text("torch==2.14.0\n")
    work = tmp_path / f"exp03-todo12-s1-check_j{job}" / sub
    rec = CL.start_record(sub, job, "c" * 40, "NVIDIA H100", 6, tmp_path / "manifest.json", VERSIONS,
                          tmp_path / "pip.txt", work, "node1", tmp_path / "project", tree_clean=True)
    led = tmp_path / "ledger"
    return CL.start(led, rec), rec, work


def fake_run(work, rec, steps=(0, 1, 50), stop=50, rows=50, hparams=True, values=(10.8, 7.1, 6.5)):
    s = CL.S1_BY_NAME[rec["sub_run"]]
    (work / "logs").mkdir(parents=True)
    vals = [f"step:{k}/3250 val_loss:{v:.5f} train_time:{k:.3f}s step_avg:1.00ms"
            for k, v in zip((0, 25, 50), values)]
    (work / "logs" / "a.txt").write_bytes((REPO / rec["code_file"]).read_bytes() + b"\n" + (
        "=" * 100 + "\n" + "\n".join(vals) + "\n").encode())
    probe = work / "probe"
    probe.mkdir()
    for k in steps:
        (probe / f"s{k:06d}.pt").write_bytes(b"x")
    (probe / "probe_meta.json").write_text(json.dumps(dict(stopped_at=stop)))
    sweep = work / "sweep"
    sweep.mkdir()
    if hparams:
        (sweep / "hparams.json").write_text(json.dumps(dict(cmp=dict(init_sha256="ab" * 32))))
    if s["record"]:
        (sweep / "matrix_geometry.json").write_text(json.dumps(dict(rows=rows, values_per_row=145)))
        (sweep / "matrix_geometry.f64").write_bytes(b"\0" * (rows * 145 * 8))


def test_ledger_start_and_finish(tmp_path):
    path, rec, work = started(tmp_path)
    assert rec["experiment"] == "exp03" and rec["todo"] == "todo12" and rec["stage"] == 1
    assert rec["role"] == "step6_muoncmp_s1_check" and rec["method"] == "muonw_rec36"
    assert rec["wandb_group"] == "exp03-step6-muoncmp-s1" and rec["cluster"] == "bridges2"
    assert set(rec["code_sha256"]) == {"scripts/track3_cmp_w.py", *CL.CODE}
    assert rec["env"] == CL.s1_env("det-muonw", work, "77", tmp_path / "project") and rec["deterministic"] is True
    assert rec["status"] == "running" and rec["tree_clean"] is True and rec["cap_h"] == 6
    with pytest.raises(CL.LedgerError, match="exists"):
        CL.start(path.parent, rec)
    fake_run(work, rec)
    assert CL.finish(path, 0, False) == (rec["run_id"], "complete")
    done = json.loads(path.read_text())
    assert done["init_sha256"] == "ab" * 32 and done["matrix_rows"] == 50 and done["missing_outputs"] == []
    assert done["probe_saved"] == [0, 1, 50] and done["code_in_log_matches"] is True and done["stopped_cap"] is False
    with pytest.raises(CL.LedgerError, match="not running"):
        CL.finish(path, 0, False)


def test_ledger_finish_names_what_is_missing(tmp_path):
    path, rec, work = started(tmp_path, "short-muonh")
    fake_run(work, rec, steps=(250,), stop=250, rows=250, hparams=False)
    rid, status = CL.finish(path, 0, False)
    done = json.loads(path.read_text())
    assert status == "failed" and {m["field"] for m in done["missing_outputs"]} == {"hparams", "init_sha256"}
    assert "required outputs missing" in done["status_note"]
    path, rec, work = started(tmp_path / "b", "det-muonh")
    fake_run(work, rec, steps=(0, 1), stop=None)
    assert CL.finish(path, 1, True)[1] == "failed"
    done = json.loads(path.read_text())
    assert done["stopped_cap"] is True and done["torchrun_exit_code"] == 1
    path, rec, work = started(tmp_path / "c", "norec-muonw")
    fake_run(work, rec)
    assert CL.finish(path, 0, False)[1] == "complete" and json.loads(path.read_text())["matrix_rows"] == 0


def test_ledger_refusals(tmp_path):
    (tmp_path / "m.json").write_text("{}")
    (tmp_path / "p.txt").write_text("x")
    args = ("det-muonw", "1", "c" * 40, "gpu", 6, tmp_path / "m.json", VERSIONS, tmp_path / "p.txt",
            tmp_path / "det-muonw", "h", tmp_path)
    with pytest.raises(CL.LedgerError, match="not clean"):
        CL.start_record(*args, tree_clean=False)
    with pytest.raises(CL.LedgerError, match="time limit is 6 h"):
        CL.start_record(*args[:4], 3, *args[5:], tree_clean=True)
    with pytest.raises(CL.LedgerError, match="must end in /det-muonw"):
        CL.start_record(*args[:8], tmp_path / "other", *args[9:], tree_clean=True)
    with pytest.raises(CL.LedgerError, match="required ledger fields are empty"):
        CL.start_record(*args[:3], "", *args[4:], tree_clean=True)
    with pytest.raises(CL.LedgerError, match="required ledger fields are empty"):
        CL.start_record(*args[:9], "", *args[10:], tree_clean=True)
    rec = CL.start_record(*args, tree_clean=True)
    rec["hostname"] = None
    with pytest.raises(CL.LedgerError, match=r"\['hostname'\]"):
        CL.check_cmp_required(rec, CL.REQUIRED_CMP)


def test_ledger_precheck_and_invalidate(tmp_path, monkeypatch):
    monkeypatch.setattr(CL.SL, "add_wandb_tag", lambda ids: [])
    led = tmp_path / "ledger"
    assert CL.s1_precheck(led) == ["no valid stage 1 ledger"]
    path, rec, work = started(tmp_path, "det-muonw", "40")
    with pytest.raises(CL.LedgerError, match="valid stage 1 ledgers exist"):
        CL.s1_precheck(led)
    assert "retry of stage 1 job 40" in CL.s1_precheck(led, "40")[0]
    with pytest.raises(CL.LedgerError, match="not the latest"):
        CL.s1_precheck(led, "39")
    paths, warnings = CL.invalidate(led, "40", "a test")
    assert paths == [path] and warnings == []
    marked = json.loads(path.read_text())
    assert marked["invalid"] is True and marked["invalid_reason"] == "a test" and marked["status"] == "running"
    assert CL.s1_precheck(led) == ["no valid stage 1 ledger"]
    with pytest.raises(CL.LedgerError, match="already marked"):
        CL.invalidate(led, "40", "again")
    with pytest.raises(CL.LedgerError, match="no TODO12 ledger"):
        CL.invalidate(led, "41", "x")
    for s in CL.S1_BY_NAME:  # a job whose every sub-run completed is not retried
        led.mkdir(exist_ok=True)
        (led / f"{CL.s1_run_id(s, '50')}.json").write_text(json.dumps(dict(
            experiment="exp03", todo="todo12", stage=1, role=CL.ROLE1, job_id="50", sub_run=s, status="complete",
            run_id=CL.s1_run_id(s, "50"))))
    with pytest.raises(CL.LedgerError, match="completed every sub-run"):
        CL.s1_precheck(led, "50")


# ----------------------------------------------------------------------------- 10. the analysis

class TinyBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = nn.Module()
        for k in ("q", "k", "v", "proj"):
            setattr(self.attn, k, nn.Linear(d, d))
        self.mlp = nn.Module()
        self.mlp.fc, self.mlp.proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.norm1, self.norm2 = nn.Module(), nn.Module()
        self.norm1.gains, self.norm2.gains = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))


class Tiny(nn.Module):
    """The parameter names and kinds of the copies' GPT at width d: 12 blocks, 72 matrices."""

    def __init__(self, d=8, vocab=11):
        super().__init__()
        self.embed = nn.Embedding(vocab, d).bfloat16()
        self.blocks = nn.ModuleList([TinyBlock(d) for _ in range(12)])
        self.proj = nn.Linear(d, vocab)
        self.norm1, self.norm2 = nn.Module(), nn.Module()
        self.norm1.gains, self.norm2.gains = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))


def init_like(path, model, seed):
    """The copy's own init loop, on the tiny model."""
    src = between(path, "    for name, p in model.named_parameters():\n        w = p.data",
                  "    init_sha = cmp.init_hash(model)")
    torch.manual_seed(seed)
    exec(src, dict(model=model))


def build_opts(path, model, hp):
    """The copy's optimizer lines (as written) with the copy's Muon / MuonH, on the CPU."""
    ns = dict(model=model, AdamW=torch.optim.AdamW, hp=hp, **{k: v for k, v in optimizer_parts(path).items()
                                                            if k in ("Muon", "MuonH")})
    exec(between(path, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    return ns["optimizers"]


def probe_run(job, sub, path, pair, method, *, restore=False, seed=0, grads="copy", tamper0=None, tamper=None,
              after=None, record=True, steps=None, differ_at_50=False):
    """A stand-in of one det sub-run on the tiny model: the saves of the sub-run's PROBE_STEPS the way track3_probe.py
    makes them (s = 0 before the first update, s = 1 after it; the stand-in makes one update, so s = 50 is that state
    again, with differ_at_50 changed a little), probe/probe_meta.json of a run that reached PROBE_STOP,
    sweep/hparams.json with cmp.params and cmp.init_sha256, and with record the matrix record made by
    cmp.MatrixRecorder itself: row 0 of the update, then rows 1 to PROBE_STOP - 1 of the weights after it, written by
    three flushes (PROBE_STOP rows with steps 0, 1, ..., as a run's record; R21). grads "copy": the gradients of a
    copy's step 0 (pair w: 0 but the head's, since the head starts at 0; pair h: random), "random": every gradient
    random. tamper0(opts) changes the optimizers before the save at s = 0, tamper(opts) before the update, after(opts)
    just after it."""
    steps = list(CL.S1_BY_NAME[sub]["probe_steps"]) if steps is None else list(steps)
    model = Tiny()
    init_like(path, model, seed)
    init_sha = cmp.init_hash(model)  # just after the init loop, as the copies
    c = SimpleNamespace(method=method, setting="rec", mu=None, lr_mult=1.0, restore=restore)
    hp, _ = H.resolve(pair, c, 524288)
    opts = build_opts(path, model, hp)
    if tamper0:
        tamper0(opts)
    g = torch.Generator().manual_seed(123)
    rand = {n: torch.randn(p.shape, generator=g).to(p.dtype) for n, p in model.named_parameters()}
    head_only = grads == "copy" and pair == "w"
    d = Path(job) / sub
    (d / "probe").mkdir(parents=True)
    (d / "sweep").mkdir()

    def save(s):
        if s in steps:
            torch.save(dict(s=s, optimizers=PR.snapshot(opts)), d / "probe" / f"s{s:06d}.pt")

    save(0)
    if max(steps) > 0:
        for n, p in model.named_parameters():
            p.grad = rand[n].clone() if not head_only or n == "proj.weight" else torch.zeros_like(p)
        if tamper:
            tamper(opts)
        mrec = cmp.MatrixRecorder(model, d / "sweep", record, 3250)
        mrec.before_step()
        for o in opts:
            o.step()
        if after:
            after(opts)
        mrec.after_step(0)
        mrec.flush()
        for k in range(1, max(steps)):
            mrec.before_step()
            mrec.after_step(k)
            if k == 25:
                mrec.flush()
        mrec.finish()
        save(1)
        if differ_at_50:
            with torch.no_grad():
                opts[1].param_groups[0]["params"][0].add_(1e-3)
        save(50)
    (d / "probe" / "probe_meta.json").write_text(json.dumps(dict(stop=max(steps), saved=steps, stopped_at=max(steps))))
    hpj = dict(cmp=dict(init_sha256=init_sha, params=[[n, list(p.shape), str(p.dtype)]
                                                      for n, p in model.named_parameters()]))
    (d / "sweep" / "hparams.json").write_text(json.dumps(hpj))
    return model


def b2_pair(tmp_path, pair, a=None, b=None, **both):
    """B2 and B3 of a pair's two det stand-ins; a, b: extra probe_run arguments of each run, both: of the two."""
    ra, rb = A.B2_RUNS[pair]
    path = CW if pair == "w" else CH
    probe_run(tmp_path, ra, path, pair, H.PAIRS[pair][0], **both, **(a or {}))
    probe_run(tmp_path, rb, path, pair, H.PAIRS[pair][1], **both, **(b or {}))
    return A.test_b2_b3(tmp_path, pair)


AUX_KEYS = ("lr", "initial_lr", "betas", "eps", "weight_decay")
R11_KEYS = {"w": [(0, g, k) for g in range(3) for k in AUX_KEYS] + [(1, 0, k) for k in ("lr", "initial_lr", "mu",
                                                                                         "weight_decay")],
            "h": [(0, g, k) for g in range(3) for k in AUX_KEYS] + [(1, 0, k) for k in ("lr", "initial_lr", "mu",
                                                                                         "hyperball", "cooldown_frac")]}


def test_analysis_b2_b3_pass_on_correct_copies(tmp_path):
    b2, b3 = b2_pair(tmp_path / "w", "w")
    assert b2["name_problems"] == [] and b2["w0_same_in_pair"] is True
    v = b2["b2_0"]
    assert v["verdict"] == "pass" and [x["key"] for x in v["differing"]] == ["weight_decay"]
    # R11: every value of the keys of the list equals resolve()'s, in both runs
    assert v["values_equal_resolve"] is True and v["keys_differ_as_decided"] is True
    assert [(x["optimizer"], x["group"], x["key"]) for x in v["keys_compared_with_resolve"]] == R11_KEYS["w"]
    assert {r: x["compared"] for r, x in v["values_against_resolve"].items()} == {"det-muonw": 19, "det-muon1": 19}
    assert b2["b2_1"]["verdict"] == "pass"
    w = b2["b2_w"]
    assert len(w["zero_norm_matrices"]) == 24 and w["zero_norm_differing"] == []
    assert all(n.endswith((".attn.proj.weight", ".mlp.proj.weight")) for n in w["zero_norm_matrices"])
    assert w["verdict"] == "pass" and w["max_ulp"] <= A.B2W_MAX_ULP, (w["max_ulp"], w["at_max"])
    # R12: after a copy's step 0 every momentum is exactly 0 and the 24 matrices are still exactly 0
    assert w["start_ok"] is True and w["momentum_not_zero_at_s1"] == {"det-muonw": [], "det-muon1": []}
    assert w["zero_norm_matrices_not_zero_at_s1"] == {"det-muonw": [], "det-muon1": []}
    assert b3["verdict"] == "pass" and b3["tensors"] == 1 + 1 + 12 * 8 + 3 and b2["verdict"] == "pass"
    b2, b3 = b2_pair(tmp_path / "h", "h")
    v = b2["b2_0"]
    assert v["verdict"] == "pass" and v["values_equal_resolve"] is True
    assert sorted(x["key"] for x in v["differing"]) == ["hyperball", "initial_lr", "lr"]
    assert [(x["optimizer"], x["group"], x["key"]) for x in v["keys_compared_with_resolve"]] == R11_KEYS["h"]
    h = b2["b2_h"]
    assert h["verdict"] == "pass" and h["norm_max"] <= A.B2H_NORM_MAX and h["angle_rel_max"] <= A.B2H_ANGLE_REL_MAX
    assert (h["lr_muonh"], h["lr_muon2"]) == (0.018, 0.025) and b3["verdict"] == "pass" and b2["verdict"] == "pass"


def test_analysis_b2_w_correct_copy_passes_the_candidate(tmp_path):
    """Spec 14-1 sec. 11.10 with revisions 1 (R1) and 2 (R12): counted in ulps of max(|W_0|, |ref|), the copy's step 0
    (its update U is 0) gives W_1(muonw) = ref exactly, the value expected on the GPU too."""
    b2, _ = b2_pair(tmp_path, "w")
    w = b2["b2_w"]
    assert w["verdict"] == "pass" and w["max_ulp"] == 0.0 and w["ulp_ok"] is True, (w["max_ulp"], w["at_max"])
    assert w["measure"].startswith("ulps of max(|W_0|, |ref|)")


def test_analysis_b2_w_measure_on_a_nonzero_step(tmp_path):
    """R1's measure where every gradient is random (the update is not 0): the weight decay of a correct step is within
    1 ulp of max(|W_0|, |ref|) and 28 ulps of ref (reference only). R12 fails such a run: its momentum is not 0."""
    b2, _ = b2_pair(tmp_path, "w", grads="random")
    w = b2["b2_w"]
    assert w["ulp_ok"] is True and w["max_ulp"] <= 1.0, (w["max_ulp"], w["at_max"])
    r = w["reference_only"]
    assert r["max_ulp_ref_scale"] == 28.0 > A.B2W_MAX_ULP
    assert r["per_matrix"][r["max_matrix"]] == 28.0 and w["per_matrix_ulp"][r["max_matrix"]] <= 1.0
    assert w["verdict"] == "fail" and w["start_ok"] is False
    assert {k: len(v) for k, v in w["momentum_not_zero_at_s1"].items()} == {"det-muonw": 72, "det-muon1": 72}
    assert {k: len(v) for k, v in w["zero_norm_matrices_not_zero_at_s1"].items()} == {"det-muonw": 24,
                                                                                      "det-muon1": 24}


def no_wd(opts):
    opts[1].param_groups[0]["weight_decay"] = 0.0  # muonw's step made without the weight decay


def test_analysis_b2_w_fails_without_the_weight_decay(tmp_path):
    b2, _ = b2_pair(tmp_path, "w", a=dict(tamper=no_wd))
    w = b2["b2_w"]
    assert w["verdict"] == "fail" and w["max_ulp"] > 1000 and w["ulp_ok"] is False
    assert w["reference_only"]["max_ulp_ref_scale"] > 1000 and w["start_ok"] is True


def moves_a_zero_matrix(opts):
    """After the step, the first matrix of Muon's group that is still 0 moves (the same in both runs)."""
    with torch.no_grad():
        next(p for p in opts[1].param_groups[0]["params"] if not p.any()).add_(1e-3)


def test_analysis_b2_w_fails_when_a_zero_matrix_is_not_zero_at_s1(tmp_path):
    """R12: the 24 matrices that start at 0 are exactly 0 at s = 1, in both runs."""
    b2, _ = b2_pair(tmp_path, "w", after=moves_a_zero_matrix)
    w = b2["b2_w"]
    assert w["zero_norm_differing"] == [] and w["momentum_not_zero_at_s1"] == {"det-muonw": [], "det-muon1": []}
    assert w["zero_norm_matrices_not_zero_at_s1"] == {"det-muonw": ["blocks.0.mlp.proj.weight"],
                                                      "det-muon1": ["blocks.0.mlp.proj.weight"]}
    assert w["verdict"] == "fail" and w["ulp_ok"] is True and b2["verdict"] == "fail"


def nonzero_momentum(opts):
    """muon1's step 0 with a gradient on one matrix: its momentum is not 0 at s = 1."""
    p = opts[1].param_groups[0]["params"][0]
    p.grad = torch.ones_like(p)


def test_analysis_b2_w_fails_when_a_momentum_is_not_zero(tmp_path):
    b2, _ = b2_pair(tmp_path, "w", b=dict(tamper=nonzero_momentum))
    w = b2["b2_w"]
    assert w["momentum_not_zero_at_s1"] == {"det-muonw": [], "det-muon1": ["blocks.0.mlp.fc.weight"]}
    assert w["verdict"] == "fail" and w["start_ok"] is False and b2["b2_1"]["verdict"] == "fail"


def muon2_lr_018(opts):
    g = opts[1].param_groups[0]
    g["lr"] = g["initial_lr"] = 0.018  # muon2 made with muonh's matrix lr


def head_lr_up(opts):
    g = opts[0].param_groups[1]
    g["lr"] = g["initial_lr"] = g["lr"] * 1.5  # the head's lr off the table, the same in both runs


def test_analysis_b2_0_values_against_resolve(tmp_path):
    """R11: each run's settings at s = 0 equal resolve()'s values for the sub-run's CMP_* (s1-env)."""
    b2, _ = b2_pair(tmp_path / "h", "h", b=dict(tamper0=muon2_lr_018))
    v = b2["b2_0"]
    assert v["verdict"] == "fail" and v["values_equal_resolve"] is False
    assert [(x["key"], x["saved"], x["resolved"]) for x in v["values_against_resolve"]["det-muon2"]["differing"]] == [
        ("lr", "0.018", "0.025"), ("initial_lr", "0.018", "0.025")]
    assert v["values_against_resolve"]["det-muonh"]["differing"] == []
    b2, _ = b2_pair(tmp_path / "w", "w", tamper0=head_lr_up)  # the pair agrees key by key: only R11 sees it
    v = b2["b2_0"]
    assert v["keys_differ_as_decided"] is True and v["verdict"] == "fail"
    for run in A.B2_RUNS["w"]:
        assert [(x["group_name"], x["key"]) for x in v["values_against_resolve"][run]["differing"]] == [
            ("head", "lr"), ("head", "initial_lr")]


def wrong_lr(opts):
    opts[1].param_groups[0]["lr"] = 0.025  # muonh's step made with muon2's lr, while its save says 0.018


def no_renorm(opts):
    """muonh's step without the renormalization: W - lr |W| U / |U|."""
    def step():
        for p in opts[1].param_groups[0]["params"]:
            st = opts[1].state[p]
            if not st:
                st["momentum"] = torch.zeros_like(p)
            u = ns["muon_update"](p.grad, st["momentum"], mu=0.95)
            with torch.no_grad():
                p.sub_(0.018 * u * p.norm() / u.norm())
    ns = optimizer_parts(CH)
    opts[1].step = step


@pytest.mark.parametrize("tamper, field", [(wrong_lr, "angle_rel_max"), (no_renorm, "norm_max")])
def test_analysis_b2_h_fails_on_a_wrong_step(tmp_path, tamper, field):
    b2, _ = b2_pair(tmp_path, "h", a=dict(tamper=tamper))
    limit = A.B2H_ANGLE_REL_MAX if field == "angle_rel_max" else A.B2H_NORM_MAX
    assert b2["b2_h"]["verdict"] == "fail" and b2["b2_h"][field] > limit, b2["b2_h"][field]


def adam_off(opts):
    opts[0].param_groups[2]["lr"] *= 1.5


def test_analysis_b2_0_and_b3_see_a_difference(tmp_path):
    b2, b3 = b2_pair(tmp_path, "w", b=dict(tamper=adam_off))
    assert b2["b2_0"]["verdict"] == "pass"  # the save at s = 0 is made before the change
    assert b3["verdict"] == "fail" and {d["group"] for d in b3["differing"]} == {2}
    assert {d["param"] for d in b3["differing"]} <= {n for n, p in Tiny().named_parameters() if p.ndim < 2}


def test_the_names_rule_against_muon_itself():
    """matrix_order and group_names give the parameters' names in the order of the copies' own optimizers."""
    for path, cls in ((CW, "Muon"), (CH, "MuonH")):
        ns = dict(torch=torch, nn=nn, F=F, Tensor=torch.Tensor)
        exec(between(path, "class RMSNorm", "########################################\n#              Optimizer"), ns)
        with torch.device("meta"):
            model = ns["GPT"](vocab_size=50304, num_layers=12, model_dim=768)
        params = [[n, list(p.shape), str(p.dtype)] for n, p in model.named_parameters()]
        name = {id(p): n for n, p in model.named_parameters()}
        hp = H.resolve("w" if cls == "Muon" else "h", ccfg("muonw" if cls == "Muon" else "muonh"), 524288)[0]
        run = dict(model=model, AdamW=Capture, hp=hp, **{cls: optimizer_parts(path)[cls]})
        exec(between(path, "    optimizer1 = AdamW(", "    optimizers = [optimizer1, optimizer2]"), run)
        got = [[[name[id(p)] for p in g["params"]] for g in o.param_groups] for o in (run["optimizer1"],
                                                                                        run["optimizer2"])]
        assert A.group_names(params) == got
        order = got[1][0]
        assert order[:12] == [f"blocks.{i}.mlp.fc.weight" for i in range(12)]  # (3072, 768) first
        assert order[12:24] == [f"blocks.{i}.mlp.proj.weight" for i in range(12)]  # then (768, 3072)
        assert order[24:28] == ["blocks.0.attn.q.weight", "blocks.0.attn.k.weight", "blocks.0.attn.v.weight",
                                "blocks.0.attn.proj.weight"]  # the stable sort keeps the model order of equals


def geometry_rows(path, rows, n=72, zero=(), zero_rows=A.B6_ZERO_ROWS, total=2.5):
    """A matrix record: norms 1, angles 0.01; the matrices of zero have norm 0 and angle NaN in zero_rows (pair w's
    attn.proj and mlp.proj at steps 0 and 1, R9)."""
    t = torch.full((rows, 1 + 2 * n), 0.01, dtype=torch.float64)
    t[:, 0] = torch.arange(rows, dtype=torch.float64)
    t[:, 1:1 + n] = 1.0
    for r in zero_rows:
        for j in zero:
            if r < rows:
                t[r, 1 + j], t[r, 1 + n + j] = 0.0, math.nan
    path.mkdir(parents=True, exist_ok=True)
    write_rows(path, t)
    names = [f"blocks.{i}.{k}.weight" for i in range(12) for k in ("attn.q", "attn.k", "attn.v", "attn.proj",
                                                                   "mlp.fc", "mlp.proj")]
    (path / "matrix_geometry.json").write_text(json.dumps(dict(rows=rows, values_per_row=1 + 2 * n, names=names,
                                                               record_seconds=dict(total=total))))
    return t


def write_rows(path, t):
    (path / "matrix_geometry.f64").write_bytes(t.numpy().astype("<f8").tobytes())


def metrics(path, rows):
    path.mkdir(parents=True, exist_ok=True)
    (path / "metrics.jsonl").write_text("".join(json.dumps(dict(kind="eval", step=s, val_loss=v, train_time_s=t))
                                                + "\n" for s, v, t in rows) + '{"kind": "eval", "step": 3')


ZERO24 = [j for j in range(72) if j % 6 in (3, 5)]  # attn.proj and mlp.proj of each block
B6_EVALS = [(0, 10.8, 0.0), (125, 5.0, 150.0), (250, 4.2, 300.0)]


def b6_runs(tmp_path):
    for sub in A.B6_RUNS:
        d = tmp_path / sub / "sweep"
        metrics(d, B6_EVALS)
        geometry_rows(d, 250, zero=ZERO24 if sub.endswith(("muonw", "muon1")) else ())


def test_analysis_b6(tmp_path):
    """R9: the 48 NaN angles of pair w (24 matrices, rows 0 and 1, norm exactly 0) are left out, and only those."""
    b6_runs(tmp_path)
    r = A.test_b6(tmp_path)
    assert r["verdict"] == "pass", r
    w = r["short-muonw"]
    assert len(w["excluded_angles"]) == 48 and sum(row == 1 for row, _ in w["excluded_angles"]) == 24
    assert all(name.endswith((".attn.proj.weight", ".mlp.proj.weight")) for _, name in w["excluded_angles"])
    assert w["zero_init_norm_not_above_0_from_row_2"] == [] and w["val_loss_drops_0_125_250"] is True
    assert r["short-muonh"]["excluded_angles"] == []
    # row 2 still 0 with NaN angles: not left out, and the norms are not above 0
    geometry_rows(tmp_path / "short-muonw" / "sweep", 250, zero=ZERO24, zero_rows=(0, 1, 2))
    t = geometry_rows(tmp_path / "short-muon1" / "sweep", 250, zero=ZERO24)
    t[3, 80] = math.nan  # a NaN that is not a zero-norm angle
    write_rows(tmp_path / "short-muon1" / "sweep", t)
    geometry_rows(tmp_path / "short-muonh" / "sweep", 249)
    metrics(tmp_path / "short-muon2" / "sweep", [(0, 10.8, 0.0), (125, float("nan"), 150.0), (250, 4.2, 300.0)])
    r = A.test_b6(tmp_path)
    w = r["short-muonw"]
    assert w["verdict"] == "fail" and w["nonfinite_entries"] == 24 and len(w["excluded_angles"]) == 48
    assert len(w["zero_init_norm_not_above_0_from_row_2"]) == 24
    assert r["short-muon1"]["verdict"] == "fail" and r["short-muon1"]["nonfinite_entries"] == 1
    assert r["short-muonh"]["verdict"] == "fail" and r["short-muonh"]["matrix_rows"] == 249
    assert r["short-muon2"]["verdict"] == "fail" and r["short-muon2"]["val_loss_all_finite"] is False
    assert r["verdict"] == "fail"


def test_analysis_b6_needs_the_order_0_125_250_and_leaves_pair_h_alone(tmp_path):
    b6_runs(tmp_path)
    metrics(tmp_path / "short-muon1" / "sweep", [(0, 10.8, 0.0), (125, 4.0, 150.0), (250, 4.2, 300.0)])
    metrics(tmp_path / "short-muonw" / "sweep", [(0, 10.8, 0.0), (250, 4.2, 300.0)])
    geometry_rows(tmp_path / "short-muon2" / "sweep", 250, zero=[0], zero_rows=(0,))  # pair h: nothing left out
    r = A.test_b6(tmp_path)
    assert r["short-muon1"]["verdict"] == "fail" and r["short-muon1"]["val_loss_drops_0_125_250"] is False
    assert r["short-muonw"]["verdict"] == "fail" and r["short-muonw"]["val_loss_drops_0_125_250"] is False
    assert r["short-muon2"]["verdict"] == "fail" and r["short-muon2"]["nonfinite_entries"] == 1
    assert r["short-muonh"]["verdict"] == "pass"


def test_analysis_b7(tmp_path):
    """R14: r = (record seconds / rows) / (seconds per step without the record, steps 125-250) <= 0.02 per pair."""
    for pair, (on, off) in A.B7_RUNS.items():
        metrics(tmp_path / on / "sweep", [(0, 10.8, 0.0), (125, 5.0, 175.0), (250, 4.2, 350.0)])
        metrics(tmp_path / off / "sweep", [(0, 10.8, 0.0), (125, 5.0, 170.0), (250, 4.2, 340.0)])
        geometry_rows(tmp_path / on / "sweep", 250)
    r = A.test_b7(tmp_path)
    assert r["limit"] == A.B7_LIMIT == 0.02
    w = r["w"]
    assert w["short-muonw"]["seconds_per_step"] == 1.4 and w["shortnorec-muonw"]["seconds_per_step"] == 1.36
    assert w["difference_s"] == pytest.approx(0.04) and w["ratio"] == pytest.approx(1.4 / 1.36)
    assert w["record_seconds_per_step"] == 0.01
    assert w["r"] == pytest.approx(0.01 / 1.36) and w["verdict"] == "pass" and r["h"]["verdict"] == "pass"
    geometry_rows(tmp_path / "short-muonh" / "sweep", 250, total=10.0)  # 0.04 s per row
    geometry_rows(tmp_path / "short-muonw" / "sweep", 250, total=None)  # not timed (not on CUDA)
    r = A.test_b7(tmp_path)
    assert r["h"]["verdict"] == "fail" and r["h"]["r"] == pytest.approx(0.04 / 1.36) and r["h"]["r"] > 0.02
    assert r["w"]["verdict"] == "missing" and r["w"]["r"] is None
    (tmp_path / "shortnorec-muonh" / "sweep" / "metrics.jsonl").unlink()
    assert A.test_b7(tmp_path)["h"]["verdict"] == "missing"


def test_analysis_math_helpers():
    w0 = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    w1 = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    assert A.stable_angle(w0, w1) == pytest.approx(math.pi / 4, rel=1e-15)
    assert math.isnan(A.stable_angle(torch.zeros(2, 2), w1))
    assert A.ulp32(torch.tensor([1.0]))[0] == 2.0 ** -23
    assert A.maximum(dict(a=1.0, b=math.nan, c=3.0)) == (pytest.approx(math.nan, nan_ok=True), "b")
    assert A.rel_error(0.0, 0.0) == 0.0 and A.rel_error(1e-30, 0.0) == math.inf
    assert A.rel_error(math.nan, 1.0) == math.inf and A.rel_error(1.5, 1.0) == 0.5
    assert A.exactly((0.8, 0.95), (0.8, 0.95)) and not A.exactly(1, True) and not A.exactly(torch.tensor(0.1), 0.1)
    assert A.is_zero(torch.zeros(2)) and not A.is_zero(torch.tensor([0.0, math.nan])) and not A.is_zero(None)


def test_the_thresholds_are_the_confirmed_values():
    """todo12.md "確定した基準" (the user, 2026-11-03 00:32 EST; spec 14-1 revision 2)."""
    assert A.THRESHOLDS_CONFIRMED is True
    assert (A.B2W_MAX_ULP, A.B2H_NORM_MAX, A.B2H_ANGLE_REL_MAX, A.B7_LIMIT, A.RECORD_REL_MAX) == (
        4, 1e-5, 2e-2, 0.02, 1e-9)
    assert "2026-11-03 00:32 EST ユーザー確認、spec 14-1 改定2" in (REPO / "scripts" / "track3_cmp_s1_check.py").read_text()
    t = A.thresholds()
    assert t["confirmed"] is True and t["b7_limit"] == 0.02 and t["record_rel_max"] == 1e-9
    assert t["b2h_angle_rel_max"] == 0.02 and t["status"].startswith("confirmed with the user (2026-11-03 00:32 EST")


def test_analysis_check_writes_once_and_marks_missing(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    assert A.check(job) == 0
    out = json.loads((job / A.OUT_NAME).read_text())
    assert out["thresholds"]["confirmed"] is True and out["verdicts"]["provisional"] is False
    assert out["verdicts"]["B1"] == "missing" and out["verdicts"]["ctl"] == dict(w="missing", h="missing")
    assert out["verdicts"]["stage1"] == "incomplete" and "ctl.w" in out["stage1"]["missing"]
    assert any("the ledgers cannot be found" in p for p in out["ctl"]["w"]["problems"])
    assert A.check(job) == 2


DET_RUNS = {  # sub-run: (copy, pair, method, restore, seed)
    "det-muonw": (CW, "w", "muonw", False, 0), "det2-muonw": (CW, "w", "muonw", False, 0),
    "det-muon1": (CW, "w", "muon1", False, 0), "rst-muon1": (CW, "w", "muon1", True, 0),
    "norec-muonw": (CW, "w", "muonw", False, 0), "seed1-muonw": (CW, "w", "muonw", False, 1),
    "det-muonh": (CH, "h", "muonh", False, 0), "det2-muonh": (CH, "h", "muonh", False, 0),
    "det-muon2": (CH, "h", "muon2", False, 0), "rst-muon2": (CH, "h", "muon2", True, 0),
    "norec-muonh": (CH, "h", "muonh", False, 0),
}
JOB_ID = "7"
SHORT_EVALS = dict(on=[(0, 10.8, 0.0), (125, 5.0, 175.0), (250, 4.2, 350.0)],
                   off=[(0, 10.8, 0.0), (125, 5.0, 170.0), (250, 4.2, 340.0)])


def job_dir(root):
    """The job's directory as the sbatch makes it: $PROJECT/runs/exp03/exp03-todo12-s1-check_j<jobid>."""
    return root / "runs" / "exp03" / f"{CL.JOB_NAME1}_j{JOB_ID}"


def ledger_record(root, sub, status="complete"):
    led = root / "ledger" / "runs"
    led.mkdir(parents=True, exist_ok=True)
    rid = CL.s1_run_id(sub, JOB_ID)
    (led / f"{rid}.json").write_text(json.dumps(dict(
        experiment="exp03", todo="todo12", stage=1, role=CL.ROLE1, job_id=JOB_ID, sub_run=sub, status=status,
        run_id=rid)))


def short_run(job, sub):
    """A stand-in of a short run (normal mode): hparams.json with the copy's initial-weight hash, the evals of steps 0,
    125 and 250, with the record 250 rows (pair w: the 24 matrices at 0 in rows 0 and 1), and the probe's meta of a run
    that reached PROBE_STOP 250 with its save there (a placeholder: only its presence is read, R13 and R21)."""
    s = CL.S1_BY_NAME[sub]
    pair = CL.PAIR_OF[s["method"]]
    model = Tiny()
    init_like(CW if pair == "w" else CH, model, s["seed"])
    probe = job / sub / "probe"
    probe.mkdir(parents=True)
    steps = list(s["probe_steps"])
    for k in steps:
        (probe / f"s{k:06d}.pt").write_bytes(b"placeholder")
    (probe / "probe_meta.json").write_text(json.dumps(dict(stop=max(steps), saved=steps, stopped_at=max(steps))))
    d = job / sub / "sweep"
    d.mkdir(parents=True)
    (d / "hparams.json").write_text(json.dumps(dict(cmp=dict(init_sha256=cmp.init_hash(model), params=[
        [n, list(p.shape), str(p.dtype)] for n, p in model.named_parameters()]))))
    metrics(d, SHORT_EVALS["on" if s["record"] else "off"])
    if s["record"]:
        geometry_rows(d, 250, zero=ZERO24 if pair == "w" else ())


def make_s1_job(root, **det_kw):
    """Every sub-run of the stage 1 job as stand-ins in the job's layout under root ($PROJECT), with complete ledgers
    and a B0 record; det_kw: {det sub-run: extra probe_run arguments}."""
    job = job_dir(root)
    for sub, (path, pair, method, restore, seed) in DET_RUNS.items():
        kw = dict(restore=restore, seed=seed, record=not sub.startswith("norec"))
        kw.update(det_kw.get(sub, {}))
        probe_run(job, sub, path, pair, method, **kw)
        (job / sub / "logs").mkdir()
        (job / sub / "logs" / "a.txt").write_bytes(path.read_bytes() + b"\n" + (
            "=" * 100 + "\nstep:0/3250 val_loss:10.82580 train_time:0.000s step_avg:nanms\n").encode())
    for sub in CL.S1_BY_NAME:
        if sub.startswith("short"):
            short_run(job, sub)
        ledger_record(root, sub)
    (job / A.B0_NAME).write_text(json.dumps(dict(test="B0", verdict="pass")))
    return job


@pytest.fixture(scope="module")
def s1_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("s1")
    make_s1_job(root)
    return root


@pytest.fixture
def s1_job(s1_root, tmp_path):
    """A fresh copy of the whole stand-in job (with its ledgers) for one test."""
    shutil.copytree(s1_root, tmp_path / "root")
    return job_dir(tmp_path / "root")


def checked(job):
    assert A.check(job) == 0
    return json.loads((job / A.OUT_NAME).read_text())


ALL_PASS = dict(
    B0="pass", ctl=dict(w="pass", h="pass"), B1="pass", B2=dict(w=dict(b2_0="pass", b2_1="pass", b2_w="pass"),
                                                                h=dict(b2_0="pass", b2_1="pass", b2_h="pass")),
    B3=dict(w="pass", h="pass"), B4=dict(w="pass", h="pass"), B5=dict(w="pass", h="pass"), B6="pass",
    B7=dict(w="pass", h="pass"), record_values={s: "pass" for s in A.RECORD_RUNS},
    record_rows={s: "pass" for s in A.RECORD_ROW_RUNS}, provisional=False, stage1="pass")


def test_analysis_check_end_to_end(s1_job):
    """Every sub-run as stand-ins (the det ones made by the copies' own code on the tiny model), then check(): ctl, B4
    and B5 through track3_probe_compare.py itself, B1, B2 and B3 from the saves, B6, B7, the record's values and
    rows, the values recorded only."""
    out = checked(s1_job)
    v = out["verdicts"]
    assert v == ALL_PASS
    assert out["stage1"] == dict(verdict="pass", not_judged=[], ctl_not_agreeing=[], failed=[], held=[], missing=[])
    for p in A.PAIRS:
        assert out["ctl"][p]["first_differing_s"] is None and out["ctl"][p]["held"] == []
        assert out["ctl"][p]["steps"] == [0, 1, 50]
    b1 = out["B1"]
    assert b1["seed1_differs"] is True and b1["seed0"]["w"]["sub_runs"] == [
        "det-muonw", "det2-muonw", "det-muon1", "rst-muon1", "norec-muonw", "short-muonw", "short-muon1",
        "shortnorec-muonw"] and len(b1["seed0"]["w"]["distinct_hashes"]) == 1
    assert len(b1["seed0"]["h"]["sub_runs"]) == 8 and b1["seed0"]["h"]["absent"] == []
    rv = out["record_values"]
    assert all(rv[s]["norm_rel_max"] <= A.RECORD_REL_MAX for s in A.RECORD_RUNS)
    assert rv["det-muonh"]["angles_compared"] is True and rv["det-muonh"]["angle_rel_max"] <= A.RECORD_REL_MAX
    assert rv["det-muonw"]["angles_compared"] is False and rv["det-muonw"]["angle_rel_max"] is None
    assert out["B5"]["w"]["record_rows_of_recorded_run"] == 50
    rr = out["record_rows"]
    assert {s: rr[s]["rows"] for s in A.RECORD_ROW_RUNS} == {s: 250 if s.startswith("short") else 50
                                                             for s in A.RECORD_ROW_RUNS}
    assert all(rr[s]["first_differing_row"] is None for s in A.RECORD_ROW_RUNS)
    # R22: outside verdicts; det-muonh's rows 1 to 49 hold |W_1|, so its largest drift is B2-h's norm value
    assert "recorded_only" not in v and not any(k.startswith("recorded_only") for k, _ in A.leaves(v))
    drift = out["recorded_only"]["hyperball_norm_drift"]
    assert list(drift) == ["det-muonh", "det2-muonh", "rst-muon2", "short-muonh"]
    assert drift["det-muonh"]["max"] == pytest.approx(out["B2"]["h"]["b2_h"]["norm_max"], rel=1e-6)
    assert 0 < drift["det-muonh"]["max"] <= A.B2H_NORM_MAX and drift["det-muonh"]["last_row"] == 49
    assert drift["short-muonh"]["max"] == 0.0 and drift["short-muonh"]["last_step"] == 249.0
    assert sorted(p.name for p in (s1_job / "analysis").iterdir()) == [
        "compare_b4_h.json", "compare_b4_w.json", "compare_b5_h.json", "compare_b5_w.json", "compare_ctl_h.json",
        "compare_ctl_w.json"]


def test_analysis_missing_when_a_run_did_not_reach_probe_stop_or_its_ledger_is_not_complete(s1_job):
    """R13: ctl, B4 and B5 compare only runs that reached PROBE_STOP and whose ledgers are complete."""
    probe = s1_job / "det-muonh" / "probe"
    (probe / "s000050.pt").unlink()
    meta = json.loads((probe / "probe_meta.json").read_text())
    (probe / "probe_meta.json").write_text(json.dumps(dict(meta, stopped_at=None, saved=[0, 1])))
    ledger_record(s1_job.parents[2], "det2-muonw", status="failed")
    out = checked(s1_job)
    v = out["verdicts"]
    assert v["ctl"] == dict(w="missing", h="missing")
    assert v["B4"] == dict(w="held", h="missing") and v["B5"] == dict(w="held", h="missing")
    problems = out["ctl"]["h"]["problems"]
    assert any("no save at s = 50" in p for p in problems) and any("stopped_at None" in p for p in problems)
    assert any("status 'failed'" in p for p in out["ctl"]["w"]["problems"])
    assert not (s1_job / "analysis" / "compare_ctl_h.json").exists()
    assert v["stage1"] == "incomplete" and {"ctl.w", "ctl.h", "B4.h", "B5.h"} <= set(out["stage1"]["missing"])


def test_analysis_ctl_first_differs_at_s50(tmp_path):
    """R10: ctl agrees at s = 0 and 1 and first differs at s = 50: B2-0, B2-1 and B3 are judged as usual, B4 and B5
    are held, and stage 1 is incomplete."""
    out = checked(make_s1_job(tmp_path, **{"det2-muonw": dict(differ_at_50=True)}))
    c = out["ctl"]["w"]
    assert c["verdict"] == "fail" and c["first_differing_s"] == 50 and c["agree_at_s0_s1"] is True
    assert c["held"] == ["B4", "B5"]
    v = out["verdicts"]
    assert v["B2"]["w"] == dict(b2_0="pass", b2_1="pass", b2_w="pass") and v["B3"]["w"] == "pass"
    assert v["B4"]["w"] == "held" and v["B5"]["w"] == "held" and out["B4"]["w"]["verdict_bitwise"] == "pass"
    assert v["ctl"]["h"] == "pass" and v["B4"]["h"] == "pass" and out["ctl"]["h"]["held"] == []
    s = out["stage1"]
    assert v["stage1"] == "incomplete" and s["ctl_not_agreeing"] == ["w"] and s["held"] == ["B4.w", "B5.w"]
    assert s["failed"] == [] and s["missing"] == []


def test_analysis_ctl_differs_at_s0(tmp_path):
    """R10: ctl differs at s = 0: every bitwise verdict of the pair is held, none counted as a pass."""
    out = checked(make_s1_job(tmp_path, **{"det2-muonw": dict(seed=5)}))
    c = out["ctl"]["w"]
    assert c["verdict"] == "fail" and c["first_differing_s"] == 0 and c["agree_at_s0_s1"] is False
    assert c["held"] == ["B2-0", "B2-1", "B3", "B4", "B5"]
    b2 = out["B2"]["w"]
    assert b2["b2_0"]["verdict"] == "held" and b2["b2_0"]["verdict_bitwise"] == "pass"
    assert b2["b2_1"]["verdict"] == "held" and b2["b2_1"]["verdict_bitwise"] == "pass" and b2["verdict"] == "held"
    assert out["B3"]["w"]["verdict"] == "held" and out["verdicts"]["B4"]["w"] == "held"
    s = out["stage1"]
    assert out["verdicts"]["stage1"] == "incomplete" and s["failed"] == ["B1"]  # det2-muonw's hash differs (seed 5)
    assert s["held"] == ["B2.w.b2_0", "B2.w.b2_1", "B3.w", "B4.w", "B5.w", "B2.w.pair"]


def swap_columns(d, i, j):
    t = torch.frombuffer(bytearray((d / "matrix_geometry.f64").read_bytes()), dtype=torch.float64).reshape(-1, 145)
    t[:, [i, j]] = t[:, [j, i]]
    write_rows(d, t)


def test_analysis_record_values(s1_job):
    """R16: row 0 of the record against the saves. Two columns swapped fail; pair w's angles of row 0 are not
    compared; the record's names must be in model.named_parameters() order."""
    n = 72
    names = json.loads((s1_job / "det-muonh" / "sweep" / "matrix_geometry.json").read_text())["names"]
    q, fc = names.index("blocks.0.attn.q.weight"), names.index("blocks.0.mlp.fc.weight")
    swap_columns(s1_job / "det-muonw" / "sweep", 1 + q, 1 + fc)  # two norms
    swap_columns(s1_job / "det-muonh" / "sweep", 1 + n + q, 1 + n + fc)  # two angles
    d = s1_job / "det-muon1" / "sweep"
    t = torch.frombuffer(bytearray((d / "matrix_geometry.f64").read_bytes()), dtype=torch.float64).reshape(-1, 145)
    t[0, 1 + n:] = 7.0  # pair w: the angles of row 0 are not compared
    write_rows(d, t)
    meta_path = s1_job / "det-muon2" / "sweep" / "matrix_geometry.json"
    meta = json.loads(meta_path.read_text())
    meta["names"][q], meta["names"][fc] = meta["names"][fc], meta["names"][q]
    meta_path.write_text(json.dumps(meta))
    r = {s: A.record_values(s1_job, s) for s in A.RECORD_RUNS}
    assert r["det-muonw"]["verdict"] == "fail" and r["det-muonw"]["norm_rel_max"] > A.RECORD_REL_MAX
    assert {k for k, x in r["det-muonw"]["per_matrix"]["norm_rel"].items() if x > A.RECORD_REL_MAX} == {
        "blocks.0.attn.q.weight", "blocks.0.mlp.fc.weight"}
    assert r["det-muonh"]["verdict"] == "fail" and r["det-muonh"]["norm_rel_max"] <= A.RECORD_REL_MAX
    assert r["det-muonh"]["angle_rel_max"] > A.RECORD_REL_MAX
    assert r["det-muon1"]["verdict"] == "pass"
    assert r["det-muon2"]["verdict"] == "fail" and r["det-muon2"]["record_names_in_model_order"] is False


def test_analysis_b1_every_seed_0_run(s1_job):
    """R17: per pair every seed 0 sub-run (det and normal mode) has the same initial-weight hash, and seed1-muonw's
    differs from det-muonw's."""
    assert A.test_b1(s1_job)["verdict"] == "pass"
    path = s1_job / "short-muon1" / "sweep" / "hparams.json"
    keep = path.read_text()
    hp = json.loads(keep)
    hp["cmp"]["init_sha256"] = "0" * 64
    path.write_text(json.dumps(hp))
    r = A.test_b1(s1_job)
    assert r["verdict"] == "fail" and len(r["seed0"]["w"]["distinct_hashes"]) == 2 and r["seed0"]["h"]["same"]
    path.write_text(keep)
    seed1 = s1_job / "seed1-muonw" / "sweep" / "hparams.json"
    hp = json.loads(seed1.read_text())
    hp["cmp"]["init_sha256"] = json.loads((s1_job / "det-muonw" / "sweep" / "hparams.json").read_text())["cmp"][
        "init_sha256"]
    seed1.write_text(json.dumps(hp))
    r = A.test_b1(s1_job)
    assert r["verdict"] == "fail" and r["seed1_differs"] is False
    (s1_job / "shortnorec-muonh" / "sweep" / "hparams.json").unlink()
    seed1.unlink()
    r = A.test_b1(s1_job)
    assert r["verdict"] == "missing" and r["seed0"]["h"]["absent"] == ["shortnorec-muonh"]
    assert r["seed1_differs"] is None


def read_record(d):
    return torch.frombuffer(bytearray((d / "matrix_geometry.f64").read_bytes()), dtype=torch.float64).reshape(-1, 145)


def rewrite_record(d, t):
    """The record's rows replaced by t, with matrix_geometry.json's rows to match."""
    write_rows(d, t)
    meta = json.loads((d / "matrix_geometry.json").read_text())
    (d / "matrix_geometry.json").write_text(json.dumps(dict(meta, rows=len(t))))


def test_analysis_record_rows_the_12_sub_runs():
    """R21: every sub-run with the record but seed1-muonw (no rows, B1 only)."""
    assert A.RECORD_ROW_RUNS == ("det-muonw", "det2-muonw", "det-muon1", "det-muonh", "det2-muonh", "det-muon2",
                                 "rst-muon1", "rst-muon2", "short-muonw", "short-muon1", "short-muonh", "short-muon2")
    assert "seed1-muonw" not in A.RECORD_ROW_RUNS and CL.S1_BY_NAME["seed1-muonw"]["record"] is True


def test_analysis_record_rows(s1_job):
    """R21: PROBE_STOP rows (50 in det mode, 250 in normal mode) with the steps 0, 1, ..., PROBE_STOP - 1 exactly. A
    row twice, a row left out, two rows swapped and a row count other than PROBE_STOP fail."""
    for sub, stop in (("det-muonw", 50), ("short-muon1", 250)):
        r = A.record_rows(s1_job, sub)
        assert r == dict(probe_stop=stop, rows=stop, rows_equal_probe_stop=True, first_differing_row=None,
                         verdict="pass"), r
    def step_9_twice(t):
        t[10, 0] = 9.0
        return t

    cases = {  # sub-run: (the change, rows, first differing row, step there, step expected there)
        "det-muonw": (step_9_twice, 50, 10, 9.0, 10),
        "det-muon1": (lambda t: torch.cat([t[:20], t[21:]]), 49, 20, 21.0, 20),  # step 20 left out
        "det-muonh": (lambda t: t[[*range(30), 31, 30, *range(32, 50)]], 50, 30, 31.0, 30),  # 30 and 31 swapped
        "det2-muonh": (lambda t: t[:49], 49, 49, None, 49),  # one row short of PROBE_STOP
        "short-muonw": (lambda t: torch.cat([t, t[-1:] + torch.eye(1, 145, dtype=t.dtype)]), 251, 250, 250.0, None),
    }
    for sub, (change, rows, first, step, expected) in cases.items():
        d = s1_job / sub / "sweep"
        rewrite_record(d, change(read_record(d)))
        r = A.record_rows(s1_job, sub)
        assert r["verdict"] == "fail" and r["rows"] == rows and r["first_differing_row"] == first, (sub, r)
        assert r["step_at_first_differing_row"] == step and r["expected_at_first_differing_row"] == expected, (sub, r)
    # the extra row's step is 250, the next number: only the row count fails there
    assert A.record_rows(s1_job, "short-muonw")["rows_equal_probe_stop"] is False
    d = s1_job / "rst-muon1" / "sweep"  # the data file and the meta disagree: no correct flush writes that
    write_rows(d, read_record(d)[:40])
    r = A.record_rows(s1_job, "rst-muon1")
    assert r["verdict"] == "fail" and "bytes" in r["problem"]


def test_analysis_record_rows_missing(s1_job):
    """R21: missing, not fail, if a file of the record is absent or the run did not reach PROBE_STOP or its ledger is
    not complete (as R13)."""
    (s1_job / "det-muon2" / "sweep" / "matrix_geometry.f64").unlink()
    (s1_job / "short-muon2" / "sweep" / "matrix_geometry.json").unlink()
    ledger_record(s1_job.parents[2], "rst-muon2", status="failed")
    probe = s1_job / "det2-muonw" / "probe"
    meta = json.loads((probe / "probe_meta.json").read_text())
    (probe / "probe_meta.json").write_text(json.dumps(dict(meta, stopped_at=None)))
    for sub, why in (("det-muon2", "no "), ("short-muon2", "no "), ("rst-muon2", "status 'failed'"),
                     ("det2-muonw", "stopped_at None")):
        r = A.record_rows(s1_job, sub)
        assert r["verdict"] == "missing" and any(why in p for p in r["problems"]), (sub, r)
    out = checked(s1_job)
    assert {s for s, x in out["verdicts"]["record_rows"].items() if x == "missing"} == {
        "det-muon2", "short-muon2", "rst-muon2", "det2-muonw"}
    assert out["verdicts"]["stage1"] == "incomplete" and "record_rows.det-muon2" in out["stage1"]["missing"]


def test_analysis_norm_drift_values(tmp_path):
    """R22: | |W_t| / |W_0| - 1 | over the rows t >= 1 of the record's norm columns; the largest with its row, step and
    matrix, and the largest of the last row."""
    d = tmp_path / "det-muonh" / "sweep"
    t = geometry_rows(d, 50)
    names = json.loads((d / "matrix_geometry.json").read_text())["names"]
    t[7, 1 + 5] = 1.003
    t[49, 1 + 60], t[49, 1 + 61] = 0.999, 1.0005
    write_rows(d, t)
    r = A.norm_drift(tmp_path, "det-muonh")
    assert r["max"] == pytest.approx(0.003, rel=1e-9) and (r["max_row"], r["max_step"]) == (7, 7.0)
    assert r["max_matrix"] == names[5] == "blocks.0.mlp.proj.weight" and r["rows"] == 50
    assert r["last_row_max"] == pytest.approx(0.001, rel=1e-9) and r["last_row_max_matrix"] == names[60]
    assert (r["last_row"], r["last_step"], r["nonfinite_values"]) == (49, 49.0, 0)
    t[0, 1 + 5] = 2.0  # |W_0| is row 0: every later row of that matrix is 1 / 2 - 1 off
    t[3, 1 + 2] = math.nan
    write_rows(d, t)
    r = A.norm_drift(tmp_path, "det-muonh")
    assert math.isnan(r["max"]) and (r["max_row"], r["max_matrix"]) == (3, names[2]) and r["nonfinite_values"] == 1
    assert r["last_row_max"] == 0.5 and r["last_row_max_matrix"] == names[5]
    assert "problem" in A.norm_drift(tmp_path, "det2-muonh")


def test_analysis_recorded_only_never_changes_stage1(s1_job, monkeypatch):
    """R22: whatever recorded_only holds, or if its values cannot be made, the verdicts and stage 1 stay the same."""
    for sub, change in (("det-muonh", lambda t: t[1:, 1:73].mul_(2.0)), ("det2-muonh", lambda t: t[5, 1:73].fill_(
            math.nan)), ("rst-muon2", lambda t: t[1:, 1:73].fill_(0.0))):
        d = s1_job / sub / "sweep"
        t = read_record(d)
        change(t)
        write_rows(d, t)
    root = s1_job.parents[2]
    shutil.copytree(root, root.parent / "again")
    out = checked(s1_job)
    assert out["verdicts"] == ALL_PASS
    drift = out["recorded_only"]["hyperball_norm_drift"]
    assert drift["det-muonh"]["max"] == pytest.approx(1.0) and drift["det2-muonh"]["max"] == "nan"
    assert drift["rst-muon2"]["max"] == 1.0

    def cannot(job, sub):
        raise RuntimeError("no value")

    monkeypatch.setattr(A, "norm_drift", cannot)
    out = checked(job_dir(root.parent / "again"))
    assert out["verdicts"] == ALL_PASS and out["stage1"]["verdict"] == "pass"
    assert all(x == dict(problem="RuntimeError: no value")
               for x in out["recorded_only"]["hyperball_norm_drift"].values())


def test_b0_on_shards_with_the_real_sizes(tmp_path, monkeypatch):
    write_shards(tmp_path, [100_000_000] * 102 + [55_324_043])
    monkeypatch.chdir(tmp_path)
    r = A.b0(tmp_path / "b0.json")
    n = sum(len(H.PAIRS[p]) * 3 * len(t) for p, t in (("w", H.TABLE_W), ("h", H.TABLE_H)))
    # 72 (spec 14-4 sec. 3): pair h's table has one row more, 2 methods x 3 Ks = 6 conditions more than stage 1's 66
    assert r["verdict"] == "pass" and r["conditions"] == n == 72 and r["failed"] == 0
    assert all(x["first_reserved_index"] == 95 and x["n_blocks"] == 83 for x in r["rows"])
    assert r["max_shards_used"] < 95
    with pytest.raises(FileExistsError):
        A.b0(tmp_path / "b0.json")


# ----------------------------------------------------------------------------- 11. the job and submit scripts

FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130", "triton": "3.5.0"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_SQUEUE = """#!/bin/sh
case " $* " in
    *" -j "*) echo "${FAKE_LIMIT:-6:00:00}" ;;
    *" -t RUNNING "*) [ -n "$FAKE_RUNNING" ] && printf '%s\\n' "$FAKE_RUNNING" ;;
    *) [ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE" ;;
esac
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
echo "Submitted batch job 9001"
"""
FAKE_SACCT = """#!/bin/sh
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
FAKE_DF = """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted"
echo "ocean 999999999999 1 ${FAKE_DF_KB:-200000000} 1% /ocean"
"""
SCRIPTS = ["todo12_s1_check.sbatch", "todo12_s1_submit.sh"]
COPIED = ["track3_cmp_ledger.py", "track3_sweep_ledger.py", "track3_ledger.py", "track3_log.py", "track3_cmp_s1_check.py",
          "track3_cmp_hparams.py", "track3_probe_compare.py", "track3_cmp_common.py", "track3_cbs_probe.py",
          "track3_cbs_estimators.py", "track3_sweep_common.py", "track3_probe.py", "track3_cmp_w.py",
          "track3_cmp_h.py", "upload_track3_cmp_wandb.py"]


class Tree:
    """$HOME/soap-cbs-muoncmp as a git repository with the TODO12 files, a $PROJECT and stand-ins for Slurm."""

    def __init__(self, tmp):
        self.tmp, self.home = tmp, tmp / "home"
        self.repo, self.bin, self.project = self.home / "soap-cbs-muoncmp", tmp / "bin", tmp / "project"
        for rel in [f"scripts/{n}" for n in COPIED] + [f"experiments/exp03_track3_baseline/{n}" for n in SCRIPTS]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        (self.project / "data" / "track3" / "fineweb10B").mkdir(parents=True)
        (self.project / "data" / "track3" / "manifest_103.json").write_text("{}\n")
        self.bin.mkdir()
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", "#!/bin/sh\nexit 0\n"),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sbatch", FAKE_SBATCH),
                           (self.bin / "sacct", FAKE_SACCT), (self.bin / "df", FAKE_DF)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)

    def run(self, script, *args, dry=True, stdin="", **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "FAKE_", "CMP_", "SWEEP_", "PROBE_",
                                                                         "CUBLAS_"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID="4321", PROJECT=str(self.project), USER="u",
                   HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        env = {k: v for k, v in env.items() if v is not None}
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=env, cwd=self.repo, timeout=300)

    def ledger_file(self, sub, job, status="complete"):
        self.ledger.mkdir(parents=True, exist_ok=True)
        rid = CL.s1_run_id(sub, job)
        (self.ledger / f"{rid}.json").write_text(json.dumps(dict(
            experiment="exp03", todo="todo12", stage=1, role=CL.ROLE1, job_id=job, sub_run=sub, status=status,
            run_id=rid)))

    def set_constant(self, name, value, script="track3_cmp_s1_check.py"):
        """<name> = <value> in the tree's copy of scripts/<script> (the whole line), committed (the tree stays
        clean)."""
        path = self.repo / "scripts" / script
        lines = path.read_text().split("\n")
        at = [i for i, line in enumerate(lines) if line.startswith(f"{name} = ")]
        assert len(at) == 1, (name, at)
        lines[at[0]] = f"{name} = {value}"
        path.write_text("\n".join(lines))
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["commit", "-q", "-am", f"{name} = {value}"], check=True)


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_header():
    text = (EXP / "todo12_s1_check.sbatch").read_text().splitlines()
    for line in ["#SBATCH --job-name=exp03-todo12-s1-check", "#SBATCH --partition=GPU-shared",
                 "#SBATCH --gpus=h100-80:1", "#SBATCH --time=06:00:00", "#SBATCH --no-requeue",
                 "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
        assert line in text, line
    assert CL.CAP_H == 6  # spec 14-1 revision 3, R19


def submit_env_lines(out):
    """{sub-run: {K: V}} of the submit script's display of the 17 sub-runs."""
    got = {}
    for line in out.splitlines():
        if line.startswith("  ") and ": " in line and line.split(":")[0].strip() in CL.S1_BY_NAME:
            name, rest = line.strip().split(": ", 1)
            got[name] = dict(w.split("=", 1) for w in rest.split())
    return got


def test_submit_dry_run(tree):
    res = tree.run("todo12_s1_submit.sh", FAKE_SACCT="7|exp03-todo12-s1-check|01:00:00|gres/gpu:h100-80=1")
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display (pytest -s)
    want = ("DRY_RUN: sbatch --job-name=exp03-todo12-s1-check --time=06:00:00 --export=ALL,CAP_H=6,RETRY_OF= "
            "experiments/exp03_track3_baseline/todo12_s1_check.sbatch")
    lines = res.stdout.splitlines()
    assert want in lines and "spent: 2.00 SU" in res.stdout
    # spec 14-1 revision 3: CAP_H 6 (R19); the cap of the cost line from CAP_H, the old reminder gone (R28)
    assert "CAP_H 6 h (spec 14-1 sec. 8; expected about 2.3-3 h, sec. 14)" in lines
    assert "cap of the job to submit now: 12 SU (H100, 6 h)" in lines
    assert ("cost (spec 14-1 sec. 14, todo12.md) [guess]: about 2.3-3 h, about 5 SU; cap 6 h, 12 SU; Ocean about 57 GB "
            "of saves") in lines
    assert "confirm the thresholds" not in res.stdout and "cap 4 h" not in res.stdout
    envs = submit_env_lines(res.stdout)
    assert list(envs) == [s["name"] for s in CL.S1_SUBRUNS]
    for s in CL.S1_SUBRUNS:
        env = envs[s["name"]]
        want = CL.s1_env(s["name"], f"<jobdir>/{s['name']}", "<jobid>", tree.project)
        want["PROBE_TARGET"] = str(tree.repo / Path(want["PROBE_TARGET"]).relative_to(REPO))  # the copied tree's
        assert env == want
        if s["mode"] == "det":
            assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and env["PROBE_DETERMINISTIC"] == "1"
        else:
            assert "CUBLAS_WORKSPACE_CONFIG" not in env and env["PROBE_DETERMINISTIC"] == "0"
    assert '"confirmed": true' in res.stdout and '"b7_limit": 0.02' in res.stdout
    assert "no valid stage 1 ledger" in res.stdout
    assert "THRESHOLDS_CONFIRMED is False" not in res.stdout and "B7_LIMIT is not a number" not in res.stdout
    assert ("REMINDER: before submitting, check the Ocean allocation left with projects (the job checks only df's "
            "free space)") in res.stdout.splitlines()
    assert not (tree.tmp / "calls.txt").exists() and not (tree.project / "runs").exists()


def test_submit_cost_line_follows_cap_h(tree):
    """Spec 14-1 revision 3, R28: the cap of the cost line (hours and SU at 2 SU per H100 hour) comes from CAP_H."""
    tree.set_constant("CAP_H", "5", script="track3_cmp_ledger.py")
    res = tree.run("todo12_s1_submit.sh")
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert ("cost (spec 14-1 sec. 14, todo12.md) [guess]: about 2.3-3 h, about 5 SU; cap 5 h, 10 SU; Ocean about 57 GB "
            "of saves") in lines
    assert "CAP_H 5 h (spec 14-1 sec. 8; expected about 2.3-3 h, sec. 14)" in lines
    assert any(x.startswith("DRY_RUN: sbatch --job-name=exp03-todo12-s1-check --time=05:00:00 --export=ALL,CAP_H=5,")
               for x in lines)


def test_submit_refuses_while_the_thresholds_are_not_confirmed(tree):
    """Spec 14-1 revision 1, R6: without DRY_RUN nothing is submitted, before the question; with it, the rest of the
    display is as before. Revision 2, R14: once confirmed, B7_LIMIT must be a number."""
    tree.set_constant("THRESHOLDS_CONFIRMED", "False")
    res = tree.run("todo12_s1_submit.sh", dry=False, stdin="yes\n")
    assert res.returncode == 1 and "the thresholds of the analysis are not confirmed" in res.stderr
    assert "submit 1 job?" not in res.stdout and not (tree.tmp / "calls.txt").exists()
    res = tree.run("todo12_s1_submit.sh")
    assert res.returncode == 0 and '"confirmed": false' in res.stdout
    assert ("DRY_RUN: THRESHOLDS_CONFIRMED is False in scripts/track3_cmp_s1_check.py; without DRY_RUN this would "
            "refuse to submit (spec 14-1 R6)") in res.stdout.splitlines()
    tree.set_constant("THRESHOLDS_CONFIRMED", "True")
    for value in ("None", "float('nan')", "True"):
        tree.set_constant("B7_LIMIT", value)
        res = tree.run("todo12_s1_submit.sh", dry=False, stdin="yes\n")
        assert res.returncode == 1 and "B7_LIMIT is not a number" in res.stderr, value
        assert "submit 1 job?" not in res.stdout and not (tree.tmp / "calls.txt").exists()
        res = tree.run("todo12_s1_submit.sh")
        want = ("DRY_RUN: B7_LIMIT is not a number in scripts/track3_cmp_s1_check.py; without DRY_RUN this would "
                "refuse to submit (spec 14-1 R14)")
        assert res.returncode == 0 and want in res.stdout.splitlines(), value
    tree.set_constant("B7_LIMIT", "0.02")
    res = tree.run("todo12_s1_submit.sh")
    assert res.returncode == 0 and '"confirmed": true' in res.stdout and "would refuse" not in res.stdout


def test_submit_refusals_and_retry(tree):
    tree.ledger_file("det-muonw", "40", status="failed")
    res = tree.run("todo12_s1_submit.sh")
    assert res.returncode == 1 and "valid stage 1 ledgers exist" in res.stderr
    res = tree.run("todo12_s1_submit.sh", "retry", "40")
    assert res.returncode == 0, res.stderr
    assert "RETRY_OF=40 experiments/exp03_track3_baseline/todo12_s1_check.sbatch" in res.stdout
    assert "never because of its" in res.stdout
    for s in CL.S1_BY_NAME:
        tree.ledger_file(s, "41")
    res = tree.run("todo12_s1_submit.sh", "retry", "41")
    assert res.returncode == 1 and "completed every sub-run" in res.stderr
    res = tree.run("todo12_s1_submit.sh", "retry", "40")
    assert res.returncode == 1 and "not the latest" in res.stderr
    res = tree.run("todo12_s1_submit.sh", FAKE_QUEUE="9 exp03-todo12-s1-check PENDING 0:00 4:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    res = tree.run("todo12_s1_submit.sh", HOME=str(tree.home / "elsewhere"))
    assert res.returncode == 1 and "not $HOME/soap-cbs-muoncmp" in res.stderr
    for args in (("retry",), ("retry", "x"), ("run",), ("retry", "1", "2")):
        res = tree.run("todo12_s1_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args


def test_submit_asks_for_yes(tree):
    res = tree.run("todo12_s1_submit.sh", dry=False, stdin="no\n")
    assert res.returncode == 1 and "nothing was submitted" in res.stdout and not (tree.tmp / "calls.txt").exists()
    res = tree.run("todo12_s1_submit.sh", dry=False, stdin="yes\n")
    assert res.returncode == 0 and "exp03-todo12-s1-check 9001" in res.stdout
    assert (tree.tmp / "calls.txt").read_text().split() == [
        "--job-name=exp03-todo12-s1-check", "--time=06:00:00", "--export=ALL,CAP_H=6,RETRY_OF=",
        "experiments/exp03_track3_baseline/todo12_s1_check.sbatch"]


def run_lines(out):
    """{sub-run: (dir, {K: V}, argv)} of 'DRY_RUN: run <s>: cd <dir> && env K=V ... argv...'."""
    got = {}
    for line in out.splitlines():
        if line.startswith("DRY_RUN: run "):
            head, cmd = line.split(" && env ", 1)
            name = head.split(":")[1].split()[1]
            words = shlex.split(cmd)
            k = next(i for i, w in enumerate(words) if "=" not in w)
            got[name] = (shlex.split(head.split(": cd ", 1)[1])[0], dict(w.split("=", 1) for w in words[:k]),
                         words[k:])
    return got


def test_sbatch_dry_run(tree):
    res = tree.run("todo12_s1_check.sbatch", CAP_H="6", CMP_METHOD="muon2", SWEEP_TRAIN_STEPS="1", PROBE_SEED="9",
                   CUBLAS_WORKSPACE_CONFIG=":16:8")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / "exp03-todo12-s1-check_j4321"
    runs = run_lines(res.stdout)
    assert list(runs) == [s["name"] for s in CL.S1_SUBRUNS]
    for s in CL.S1_SUBRUNS:
        d, env, argv = runs[s["name"]]
        assert d == str(work / s["name"])
        # the copied ledger computes PROBE_TARGET in the copied tree
        want = CL.s1_env(s["name"], d, "4321", tree.project)
        want["PROBE_TARGET"] = str(tree.repo / Path(want["PROBE_TARGET"]).relative_to(REPO))
        assert env == want
        assert argv == [str(tree.project / "envs/soap/bin/torchrun"), "--standalone", "--nproc_per_node=1",
                        str(tree.repo / "scripts/track3_probe.py")]
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set (only the det runs get it)" in res.stdout
    assert any(x.startswith("DRY_RUN: B0: cd ") and x.endswith("b0 --out " + str(work / "b0_shards.json"))
               for x in res.stdout.splitlines())
    assert f"DRY_RUN: analysis: {tree.project}/envs/soap/bin/python scripts/track3_cmp_s1_check.py check {work}" \
        in res.stdout
    assert not work.exists() and not tree.ledger.exists()


@pytest.mark.parametrize("kw, err", [
    (dict(CAP_H="3"), "spec 14-1 sec. 8 gives 6"), (dict(FAKE_LIMIT="2:00:00"), "time limit is '2:00:00'"),
    (dict(RETRY_OF="x"), "RETRY_OF must be"), (dict(FAKE_DF_KB=str(57 * 1024 * 1024)), "at most the 57 GB"),
    (dict(FAKE_RUNNING="77 REPO"), "are running from"), (dict(SLURM_JOB_NAME="other"), "job name is 'other'"),
])
def test_sbatch_refusals(tree, kw, err):
    args = dict(CAP_H="6")
    args.update({k: v.replace("REPO", str(tree.repo)) for k, v in kw.items()})
    res = tree.run("todo12_s1_check.sbatch", **args)
    assert res.returncode == 1 and err in res.stderr, res.stderr


def test_sbatch_refuses_a_dirty_tree_and_an_existing_ledger(tree):
    tree.ledger_file("det-muonw", "40", status="failed")
    res = tree.run("todo12_s1_check.sbatch", CAP_H="6")
    assert res.returncode == 1 and "valid stage 1 ledgers exist" in res.stderr
    (tree.repo / "scripts" / "track3_cmp_w.py").write_text("changed\n")
    res = tree.run("todo12_s1_check.sbatch", CAP_H="6")
    assert res.returncode == 1 and "working tree is not clean" in res.stderr


# ----------------------------------------------------------------------------- 12. W&B

class FakeRun:
    def __init__(self, **kw):
        self.kw, self.logged, self.summary, self.artifacts, self.url = kw, [], {}, [], "https://wandb.ai/x"

    def log(self, values, step=None):
        self.logged.append((step, values))

    def log_artifact(self, a):
        self.artifacts.append(a)

    def finish(self):
        pass


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, f):
        self.files.append(f)


def test_wandb_upload(tmp_path, monkeypatch):
    path, rec, work = started(tmp_path, "det-muonw", "60")
    fake_run(work, rec, rows=3)
    geometry_rows(work / "sweep", 3, zero=ZERO24)
    metrics(work / "sweep", [(0, 10.8, 0.0), (25, 7.1, 30.0)])
    CL.finish(path, 0, False)
    runs = []

    def init(**kw):
        runs.append(FakeRun(**kw))
        return runs[-1]
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Artifact=FakeArtifact))
    assert UW.upload(path, [str(tmp_path / "missing.json")]) == 0
    kw = runs[0].kw
    assert (kw["group"], kw["name"], kw["id"], kw["job_type"]) == ("exp03-step6-muoncmp-s1", rec["run_id"],
                                                                   rec["run_id"], "step6_muoncmp_s1_check")
    assert (kw["entity"], kw["project"], kw["resume"]) == ("hasegawa01-allegheny-college", "soap-cbs", "allow")
    logged = dict(runs[0].logged)
    assert logged[0]["val_loss"] == 10.8 and logged[0]["matrix/angle_count"] == 48
    assert logged[1]["matrix/angle_count"] == 48 and logged[1]["matrix/norm_mean"] == pytest.approx(48 / 72)
    assert logged[2]["matrix/angle_count"] == 72 and logged[2]["matrix/norm_mean"] == 1.0
    assert "train_time_s" in logged[25] and "matrix/norm_mean" not in logged[25]
    names = [Path(f).name for f in runs[0].artifacts[0].files]
    assert names == ["hparams.json", "matrix_geometry.json", "pip.txt"]  # never the .f64 array
    assert json.loads(path.read_text())["wandb_status"] == "ok"
    assert UW.upload(path) == 2  # not uploaded again
