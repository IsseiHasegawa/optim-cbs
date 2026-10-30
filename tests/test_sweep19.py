"""Spec 12-1 sec. 9 (exp03 stream K, KL-SOAP-H): the settings table, the training copy's difference from #19, its
optimizers, lr schedule, eval and save steps, the points of the in-training records, the reserved shards, the training
batch's SHA-256, the state copies, a few training steps of #19's code with and without the hooks (bit for bit), u_norm,
decision 8's composite, the radial terms, the per-block sums, the smallest save, the val loss at the save steps, the
closed quantities and the allow-lists of the open outputs, the clock around a save, the KLSOAPH_* settings, the failure
paths, the deterministic switch, the code's SHA-256 read when the hooks are built and the SHA-256 of the files that
must not change. CPU only, no GPU, no network.

The parts of #19 and of the copy run here are taken from the files themselves. Two changes are made to them, in the
tests only: torch.distributed is a stand-in at world size 1, and the loader's device "cuda" and pin_memory are replaced
for the CPU."""
import ast
import copy
import difflib
import hashlib
import inspect
import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import textwrap
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_klsoap_composite as KC  # noqa: E402
import track3_klsoap_hparams as HP  # noqa: E402
import track3_log  # noqa: E402
import track3_sweep19_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_tuned_hparams as HP8  # noqa: E402

ORIG = REPO / "third_party" / "modded_nanogpt" / "track3_19_klsoap_h.py"
COPY = REPO / "scripts" / "track3_sweep19_tuned.py"
B1 = 524288
DANG = (131072, 524288, 1048576, 2097152)
I = P.EVAL_INTERVAL_TOKENS
FAKE_DIST = SimpleNamespace(get_world_size=lambda: 1, get_rank=lambda: 0, all_gather=lambda outs, t: None,
                            all_reduce=lambda t, op=None: None, barrier=lambda: None,
                            ReduceOp=SimpleNamespace(SUM="sum"))


def between(path, start, end):
    """The source of path from `start` up to (not including) `end`, dedented."""
    text = Path(path).read_text()
    i = text.index(start)
    return textwrap.dedent(text[i:text.index(end, i)])


def through(path, start, last):
    """The source of path from `start` up to and including `last`, dedented."""
    text = Path(path).read_text()
    i = text.index(start)
    return textwrap.dedent(text[i:text.index(last, i) + len(last)])


def print_to(lines):
    def print0(s, console=False, log=True):
        lines.append(s)
    return print0


def row_of(setting, B):
    return HP.hparams(setting, B)


@pytest.fixture(autouse=True)
def unarmed():
    """UNORM is one object of the module: no test leaves it armed or holding another test's tensors."""
    C.UNORM.armed, C.UNORM._got = False, []
    yield
    C.UNORM.armed, C.UNORM._got = False, []


# ----------------------------------------------------------------------------- 1. the table (sec. 3)

BETA1 = 0.9292893218813453
# spec 12-1 sec. 3, in the order of HP.Hparams
EXPECTED = {
    ("dang", 131072): (0.009, BETA1, 0.974, 0.94801, 1e-8, 0.3, 0.003125, 0.01, 0.43431, 0.99363, 1e-10, 0.0, 0.4,
                       1.0, 13000, 3.2585, 3.25728),
    ("dang", 524288): (0.018, BETA1, 0.85858, 0.9, 1e-8, 0.6, 0.00625, 0.02, 0.8, 0.975, 1e-10, 0.0, 0.8, 1.0, 3250,
                       3.2707, 3.26964),
    ("dang", 1048576): (0.0254558, BETA1, 0.86565, 0.86565, 1e-8, 0.6, 0.00625, 0.02, 0.8, 0.95125, 1e-10, 0.0, 0.6,
                        1.0, 1625, 3.2962, 3.29536),
    ("dang", 2097152): (0.036, BETA1, 0.6561, 0.87841, 1e-8, 0.6, 0.00625, 0.02, 0.8, 0.90725, 1e-10, 0.0, 0.6, 1.0,
                        813, 3.3505, 3.35062),
    ("rec19", 524288): (0.018, 0.95, 0.9, 0.9, 1e-8, 0.3, 0.003125, 0.01, 0.8, 0.95, 1e-10, 0.0, 0.4, 1.0, 3125,
                        3.2780033, None),
}
INTERP_EXPECTED = {
    ("dang_interp", 262144): (0.0127279, BETA1, 0.939362, 0.927896, 1e-8, 0.424264, 0.00441942, 0.0141421, 0.663640,
                              0.987381, 1e-10, 0.0, 0.6, 1.0, 6500, None, None),
}
SETTINGS = sorted(EXPECTED) + sorted(INTERP_EXPECTED)


def test_table_is_spec_12_1s():
    assert HP.Hparams._fields == (
        "matrix_lr", "matrix_beta1", "matrix_beta2", "shampoo_beta", "matrix_eps", "adam_lr_embed", "adam_lr_head",
        "adam_lr_scalar", "adam_beta1", "adam_beta2", "adam_eps", "adam_wd", "aux_cooldown_frac",
        "matrix_cooldown_frac", "ref_steps", "ref_val_loss", "ref_val_loss_alt")
    assert {(s, b): tuple(r) for s, rows in HP.TABLE.items() for b, r in rows.items()} == EXPECTED
    assert {(s, b): tuple(r) for s, rows in HP.INTERP.items() for b, r in rows.items()} == INTERP_EXPECTED
    assert list(HP.TABLE) == ["dang", "rec19"] and list(HP.TABLE["dang"]) == list(DANG)
    assert 262144 not in HP.TABLE["dang"] and list(HP.TABLE["rec19"]) == [B1]
    for rows in [*HP.TABLE.values(), *HP.INTERP.values()]:
        for r in rows.values():
            assert type(r.ref_steps) is int
            assert all(type(v) is float for k, v in r._asdict().items()
                       if k not in ("ref_steps", "ref_val_loss", "ref_val_loss_alt"))
    for b, r in [*HP.TABLE["dang"].items(), *HP.INTERP["dang_interp"].items()]:
        assert r.ref_steps == -(-1_703_936_000 // b)  # Dang et al.'s ceil(1,703,936,000 / B)
        assert abs(r.matrix_beta1 - (1 - 0.05 * math.sqrt(2))) <= 1e-15  # stream K decision 3
    assert HP.TABLE["dang"][2097152].matrix_lr == 0.018 * 2
    assert abs(HP.TABLE["dang"][1048576].matrix_lr - 0.018 * math.sqrt(2)) < 5e-8  # 7 digits of 0.018 sqrt(2)
    assert HP.hparams("rec19", B1) is HP.TABLE["rec19"][B1]
    assert HP.hparams("dang_interp", 262144) is HP.INTERP["dang_interp"][262144]
    for s, b in [("dang", 262144), ("dang", 65536), ("rec19", 131072), ("rec19", 2097152), ("dang_interp", B1),
                 ("klsoap", B1), ("DANG", B1), (None, B1), ("dang", None), ("dang", "524288")]:
        with pytest.raises(SystemExit, match="not in the table"):
            HP.hparams(s, b)


def test_dang_interp_is_decision_2s():
    lo, hi, row = HP.TABLE["dang"][131072], HP.TABLE["dang"][524288], HP.INTERP["dang_interp"][262144]

    def log_mid(a, b):
        return math.sqrt(a * b)

    def beta_mid(a, b):
        return 1 - math.sqrt((1 - a) * (1 - b))
    want = dict(matrix_lr=log_mid(lo.matrix_lr, hi.matrix_lr), matrix_beta1=beta_mid(lo.matrix_beta1, hi.matrix_beta1),
                matrix_beta2=beta_mid(lo.matrix_beta2, hi.matrix_beta2),
                shampoo_beta=beta_mid(lo.shampoo_beta, hi.shampoo_beta),
                matrix_eps=log_mid(lo.matrix_eps, hi.matrix_eps),
                adam_lr_embed=log_mid(lo.adam_lr_embed, hi.adam_lr_embed),
                adam_lr_head=log_mid(lo.adam_lr_head, hi.adam_lr_head),
                adam_lr_scalar=log_mid(lo.adam_lr_scalar, hi.adam_lr_scalar),
                adam_beta1=beta_mid(lo.adam_beta1, hi.adam_beta1), adam_beta2=beta_mid(lo.adam_beta2, hi.adam_beta2),
                adam_eps=log_mid(lo.adam_eps, hi.adam_eps),
                aux_cooldown_frac=(lo.aux_cooldown_frac + hi.aux_cooldown_frac) / 2,
                matrix_cooldown_frac=(lo.matrix_cooldown_frac + hi.matrix_cooldown_frac) / 2)
    for k, v in want.items():
        assert abs(getattr(row, k) - v) <= 5e-6 * abs(v), k
    assert abs(row.matrix_lr - 0.018 * math.sqrt(0.5)) <= 5e-6 * row.matrix_lr  # the LR x sqrt(1/2)
    assert row.adam_wd == lo.adam_wd == hi.adam_wd == 0.0
    assert (row.ref_val_loss, row.ref_val_loss_alt) == (None, None)


def test_table_reads_no_torch():
    code = "import sys; sys.path.insert(0, 'scripts'); import track3_klsoap_hparams; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def test_save_steps_are_todo8s():
    for K in [1, 2, 7, 8, 9, 25, 813, 1625, 3125, 3250, 6500, 9999, 13000, 20000]:
        assert HP.save_steps(K) == HP8.save_steps(K)
    assert HP.save_steps(3250) == [407, 813, 1219, 1625, 2032, 2438, 2844, 3250]
    for bad in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            HP.save_steps(bad)


# ----------------------------------------------------------------------------- 2. the copy's difference from #19

DOC = [
    "exp03 stream K (spec 12-1 sec. 4): record #19 (third_party/modded_nanogpt/track3_19_klsoap_h.py) run at another",
    "batch and with the settings of scripts/track3_klsoap_hparams.py, with the records of track3_sweep_common and, at",
    "the chosen steps, the probe, the record of the microbatches, u_norm, the composite and the smallest saves of",
    "scripts/track3_sweep19_cbs.py. It differs from #19 only by D1-D14 of spec 12-1 sec. 4 and these lines",
    "(tests/test_sweep19.py checks this).",
    "",
]
D7 = ["    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=hp.adam_lr_embed),",
      "                        dict(params=[model.proj.weight], lr=hp.adam_lr_head),",
      "                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=hp.adam_lr_scalar)],",
      "                       betas=(hp.adam_beta1, hp.adam_beta2), eps=hp.adam_eps, weight_decay=hp.adam_wd, "
      "fused=True)",
      "    optimizer2 = KLSOAPH(qkv_params, lr=hp.matrix_lr, beta1=hp.matrix_beta1, beta2=hp.matrix_beta2,",
      "                         shampoo_beta=hp.shampoo_beta, eps=hp.matrix_eps)",
      "    optimizer3 = KLSOAPH(mlp_fc_params, lr=hp.matrix_lr, beta1=hp.matrix_beta1, beta2=hp.matrix_beta2,",
      "                         shampoo_beta=hp.shampoo_beta, eps=hp.matrix_eps)",
      "    optimizer4 = KLSOAPH(attn_proj_params, lr=hp.matrix_lr, beta1=hp.matrix_beta1, beta2=hp.matrix_beta2,",
      "                         shampoo_beta=hp.shampoo_beta, eps=hp.matrix_eps)",
      "    optimizer5 = KLSOAPH(mlp_proj_params, lr=hp.matrix_lr, beta1=hp.matrix_beta1, beta2=hp.matrix_beta2,",
      "                         shampoo_beta=hp.shampoo_beta, eps=hp.matrix_eps)"]
D9 = [
    "    eval_steps = sweep.eval_steps(batch_size, train_steps, cfg.eval_tokens)",
    "    record_steps = sweep.record_steps(batch_size, train_steps, cfg.record_tokens)",
    "    rec = sweep.Recorder(cfg, optimizers, batch_size, train_steps, plan, eval_steps, record_steps, print0)",
    "    save_steps = sweep.save_steps(cfg, train_steps)",
    "    val_steps = sorted(set(eval_steps) | save_steps)",
    "    if dist.get_rank() == 0:",
    '        groups = {name: {k: group.get(k) for k in ("lr", "initial_lr", "weight_decay", "betas", "eps", "beta1",',
    '                                                   "beta2", "shampoo_beta", "precondition_frequency",',
    '                                                   "cooldown_frac")}',
    "                  for names, opt in zip(sweep.group_names(optimizers), optimizers)",
    "                  for name, group in zip(names, opt.param_groups)}",
    "        hp_used = dict(setting=kcfg.setting, batch_tokens=cfg.batch_tokens, row=hp._asdict(),",
    "                       table_file=os.path.abspath(track3_klsoap_hparams.__file__),",
    "                       table_sha256=sweep.sha256_file(track3_klsoap_hparams.__file__),",
    "                       cbs_file=os.path.abspath(cbs.__file__), cbs_sha256=sweep.sha256_file(cbs.__file__),",
    "                       composite_file=os.path.abspath(cbs.KC.__file__),",
    "                       composite_sha256=sweep.sha256_file(cbs.KC.__file__),",
    "                       klsoaph_config=kcfg._asdict(), groups=groups)",
    '        with open(os.path.join(cfg.out, "hparams.json"), "x") as f:',
    '            f.write(json.dumps(hp_used, indent=1) + "\\n")',
    "    hooks = cbs.Hooks(kcfg, model, optimizers, batch_size, train_steps, eval_steps, save_steps, plan, res,",
    "                      out=cfg.out, save_dir=cfg.save_dir, print0=print0, load_shard=_load_data_shard)",
]
# (label, #19 lines removed (first, last) or the #19 line the lines follow, removed lines, added lines)
DIFF = [
    ("doc", (1, None), [], DOC),
    ("D1", (13, None), [], ["import json"]),
    ("D1", (20, None), [], ["sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))",
                            "import track3_sweep_common as sweep", "import track3_klsoap_hparams",
                            "import track3_sweep19_cbs as cbs"]),
    ("D2", (43, 43), ["    file_iter = iter(files)"], ["    file_iter = iter(cbs.guard_train_files(files))"]),
    ("D3", (166, None), [], ["    cbs.UNORM.add(param, p_norm, u_norm)"]),
    ("D4", (341, None), [], ["cfg = sweep.load_config()", "kcfg = cbs.load_config()",
                             "hp = track3_klsoap_hparams.hparams(kcfg.setting, cfg.batch_tokens)",
                             "print0(sweep.config_line(cfg))", "print0(cbs.config_line(kcfg))"]),
    ("D5", (344, 344), ["batch_size = 8 * 64 * 1024"], ["batch_size = cfg.batch_tokens"]),
    ("D5", (345, None), [], ['plan = sweep.shard_plan("data/fineweb10B/fineweb_train_*.bin", batch_size, '
                             'cfg.train_steps)', "res = cbs.reserved(plan)"]),
    ("D6", (362, 363), [
        "    train_steps = 3125",
        '    print0("KL-SOAP-H config: train_steps=3125 beta1=0.95 beta2=0.9 shampoo_beta=0.9 lr=0.018 '
        'precondition_frequency=1", console=True)'], [
        "    train_steps = cfg.train_steps",
        '    print0("tuned_hparams: " + json.dumps(dict(setting=kcfg.setting, batch_tokens=batch_size, '
        'train_steps=train_steps,',
        "                                               **hp._asdict()), sort_keys=True), console=True)"]),
    ("D7", (392, 399), [
        "    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.3),",
        "                        dict(params=[model.proj.weight], lr=1/320),",
        "                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.01)],",
        "                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0, fused=True)",
        "    optimizer2 = KLSOAPH(qkv_params, lr=0.018)", "    optimizer3 = KLSOAPH(mlp_fc_params, lr=0.018)",
        "    optimizer4 = KLSOAPH(attn_proj_params, lr=0.018)", "    optimizer5 = KLSOAPH(mlp_proj_params, lr=0.018)"],
     D7),
    ("D8", (410, 410), ['            group["cooldown_frac"] = 1.0'],
     ['            group["cooldown_frac"] = hp.matrix_cooldown_frac']),
    ("D8", (412, 412), ['        group["cooldown_frac"] = 0.4'], ['        group["cooldown_frac"] = hp.aux_cooldown_frac']),
    ("D9", (424, None), [], D9),
    ("D10", (442, 443), ["        val_step_freq = 125 if step / train_steps < 0.9 else 25",
                         "        if step == train_steps or step % val_step_freq == 0:"], ["        if step in val_steps:"]),
    ("D10", (459, None), [], ["            rec.eval(step, val_loss, training_time)"]),
    ("D11", (463, None), [], ["        if step in save_steps:", "            torch.cuda.synchronize()",
                              "            ts = time.perf_counter()", "            hooks.save(step, rec)",
                              "            torch.cuda.synchronize()", "            t0 += time.perf_counter() - ts"]),
    ("D12", (468, None), [], ["        hooks.before_step(step)"]),
    ("D13", (471, None), [], ["        log_this = step in record_steps",
                              "        hooks.begin_microbatches(step, len(inputs) // mbs, inputs, targets)"]),
    ("D13", (473, 473), ["            model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()"],
     ["            loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])", "            loss.backward()",
      "            if log_this: rec.microbatch(i, loss)", "            hooks.after_microbatch(i)"]),
    ("D13", (476, None), [], ["        if log_this: rec.full_batch(step)", "        hooks.before_opt_step(step)"]),
    ("D13", (478, None), [], ["        rec.lr(step)"]),
    ("D13", (480, None), [], ["        hooks.after_opt_step(step)", "        if log_this: rec.after_step(step)"]),
    ("D14", (484, None), [], ["    rec.finish()", "    hooks.finish()"]),
]


def test_the_copy_differs_from_19_only_by_d1_to_d14():
    a, b = ORIG.read_text().splitlines(), COPY.read_text().splitlines()
    got = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            where = (i1 + 1, i2) if i2 > i1 else (i1, None)  # replaced lines, or the line they follow
            got.append((where, a[i1:i2], b[j1:j2]))
    assert got == [(where, removed, added) for _, where, removed, added in DIFF]
    assert len(a) == 487 and len(b) - len(a) == sum(len(d[3]) - len(d[2]) for d in DIFF) == 65
    compile(COPY.read_text(), str(COPY), "exec")


def top_level(path, start_banner, end_banner):
    """{name: source, decorators included} of the functions and classes of path between two banners (the code starts
    after the banner's middle line, its closing line and one blank line)."""
    text = Path(path).read_text()
    part = text[text.index(start_banner):text.index(end_banner)].split("\n", 3)[3]
    lines = part.splitlines(keepends=True)
    return {n.name: "".join(lines[n.lineno - 1 - len(n.decorator_list):n.end_lineno]) for n in ast.parse(part).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


OPT_BANNER = "#              Optimizer               #"
SETUP_BANNER = "########################################\n#                Setup"
ARCH_BANNER = "#             Architecture             #"


def test_the_optimizer_and_model_code_are_19s_but_d3():
    orig = top_level(ORIG, OPT_BANNER, SETUP_BANNER)
    new = top_level(COPY, OPT_BANNER, SETUP_BANNER)
    assert sorted(orig) == sorted(new) == sorted([
        "scale_invariant_update_", "_symmetrize", "_initial_orthogonal_matrix", "project_to_klsoap_basis",
        "project_from_klsoap_basis", "init_2d_klsoap_state_", "_update_eigen_sqrt_inv_",
        "update_2d_klsoap_preconditioner_", "refresh_klsoap_basis_", "klsoap_direction", "KLSOAPH"])
    for name in orig:
        if name == "scale_invariant_update_":
            assert new[name] == orig[name].replace(
                "    u_norm = update.norm()\n", "    u_norm = update.norm()\n    cbs.UNORM.add(param, p_norm, u_norm)\n")
        else:
            assert new[name] == orig[name], name
    model_orig = top_level(ORIG, ARCH_BANNER, OPT_BANNER)
    assert top_level(COPY, ARCH_BANNER, OPT_BANNER) == model_orig and sorted(model_orig) == [
        "Block", "CausalSelfAttention", "GPT", "Linear", "MLP", "RMSNorm", "Rotary"]


# sec. 2: the parts of #19 that the copy keeps as they are
SAME = [
    ("def _load_data_shard", "def distributed_data_generator"),
    ("    assert batch_size % dist.get_world_size() == 0", "    file_iter = "),
    ("    tokens, pos = _load_data_shard(next(file_iter)), 0\n    while True:", "\n\n######"),
    ("class RMSNorm", "########################################\n#              Optimizer"),  # the model, 59-156
    ("def _symmetrize", "########################################\n#                Setup"),  # 171-303
    ("# torchrun sets these env variables", "\nval_tokens"),  # 310-341, the seed included
    ("val_inputs, val_targets = next(", "    # we want to minimize"),
    ("    # initialize model parameters", "    # create the optimizer(s)"),  # 365-381
    ("    # create the optimizer(s)", "    optimizer1 = AdamW("),
    ("    optimizers = [optimizer1, optimizer2, optimizer3, optimizer4, optimizer5]",
     '            group["cooldown_frac"] = 1.0'),
    ("    def set_hparams(step):", 'group["lr"] = group["initial_lr"] * eta\n'),
    ("    train_loader = distributed_data_generator", "        # --------------- VALIDATION SECTION"),
    ("            # stop the clock", "            model.train()"),
    ("        if step == train_steps:\n            break", "        # --------------- TRAINING SECTION"),
    ("        for name, p in model.named_parameters():\n            assert p.grad", "\n        # set optimization"),
    ("        model.zero_grad(set_to_none=True)", "\n\ndist.destroy_process_group()"),
]


@pytest.mark.parametrize("start, end", SAME)
def test_kept_parts_are_19s(start, end):
    orig, copy_ = ORIG.read_text(), COPY.read_text()
    i, j = orig.index(start), copy_.index(start)
    assert orig.count(start) == copy_.count(start) == 1
    part = orig[i:orig.index(end, i)]
    assert len(part) > 40 and copy_[j:j + len(part)] == part


def test_the_copys_order():
    text = COPY.read_text()
    order = ['train_seed = int(os.environ.get("KL_SOAP_SEED", "1"))', "cfg = sweep.load_config()",
             "kcfg = cbs.load_config()", "hp = track3_klsoap_hparams.hparams(", "plan = sweep.shard_plan(",
             "res = cbs.reserved(plan)", "val_inputs, val_targets = next(", "model = GPT(",
             "    optimizers = [optimizer1, optimizer2, optimizer3, optimizer4, optimizer5]",
             "    def set_hparams(step):", "    rec = sweep.Recorder(", "    save_steps = sweep.save_steps(",
             "    val_steps = sorted(", '    with open(os.path.join(cfg.out, "hparams.json"), "x")',
             "    hooks = cbs.Hooks(", "    train_loader = distributed_data_generator(", "        if step in val_steps:",
             "            rec.eval(step, val_loss, training_time)", "        if step in save_steps:",
             "            hooks.save(step, rec)", "        if step == train_steps:\n            break",
             "        hooks.before_step(step)", "        inputs, targets = next(train_loader)",
             "        log_this = step in record_steps", "        hooks.begin_microbatches(", "            loss = model(",
             "            loss.backward()", "            if log_this: rec.microbatch(i, loss)",
             "            hooks.after_microbatch(i)", "            dist.all_reduce(p.grad",
             "        if log_this: rec.full_batch(step)", "        hooks.before_opt_step(step)",
             "        set_hparams(step)", "        rec.lr(step)", "            opt.step()",
             "        hooks.after_opt_step(step)", "        if log_this: rec.after_step(step)",
             "        model.zero_grad(set_to_none=True)", "    rec.finish()", "    hooks.finish()",
             "dist.destroy_process_group()"]
    pos = [text.index(x) for x in order]
    assert pos == sorted(pos) and all(text.count(x) == 1 for x in order)


def test_the_copys_calls_exist_with_their_arguments():
    """Every sweep.f(...), cbs.f(...), track3_klsoap_hparams.f(...), rec.f(...) and hooks.f(...) of the copy exists with
    that many positional arguments (and the keyword arguments it is given)."""
    tree = ast.parse(COPY.read_text())
    owners = dict(sweep=S, cbs=C, track3_klsoap_hparams=HP, rec=S.Recorder, hooks=C.Hooks)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id in owners]
    seen = set()
    for n in calls:
        f = getattr(owners[n.func.value.id], n.func.attr)
        sig = inspect.signature(f)
        params = [p for p in sig.parameters.values() if p.name != "self"]
        required = [p for p in params if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD]
        required_kw = {p.name for p in params if p.default is p.empty and p.kind == p.KEYWORD_ONLY}
        kws = {k.arg for k in n.keywords}
        assert len(n.args) == len(required) and kws >= required_kw and kws <= {p.name for p in params}, n.func.attr
        seen.add((n.func.value.id, n.func.attr))
    assert {("hooks", h) for h in ("save", "before_step", "begin_microbatches", "after_microbatch", "before_opt_step",
                                   "after_opt_step", "finish")} <= seen
    assert {("cbs", f) for f in ("guard_train_files", "load_config", "config_line", "reserved", "Hooks")} <= seen
    # D3: the one line in scale_invariant_update_ (cbs.UNORM.add, a method of the module's UNorm)
    assert inspect.signature(C.UNORM.add).parameters.keys() == {"param", "p_norm", "u_norm"}


def test_the_copys_settings_line_is_skipped_by_the_log_reader():
    """D6's line holds the whole row (ref_val_loss included); it starts with track3_log's skipped prefix, so a log with
    it reads as before (a line that mentions val_loss before step 0 is otherwise an error)."""
    lines = []
    row = row_of("dang", B1)
    ns = dict(print0=print_to(lines), json=json, kcfg=C.Config("dang", "off", "off", (), "keep", "min"), hp=row,
              batch_size=B1, train_steps=3250)
    exec(between(COPY, '    print0("tuned_hparams: "', "\n\n    # initialize model parameters"), ns)
    assert len(lines) == 1 and lines[0].startswith(track3_log.SKIPPED_PREFIXES)
    got = json.loads(lines[0].split(": ", 1)[1])
    assert got == dict(setting="dang", batch_tokens=B1, train_steps=3250, **row._asdict())
    log = (b"code\n" + b"=" * 100 + b"\n" + lines[0].encode() + b"\n"
           + b"step:0/3250 val_loss:10.82584 train_time:0.000s step_avg:nanms\n")
    trial, = track3_log.parse(log).trials
    assert [p.step for p in trial.points] == [0] and trial.malformed == []


# ----------------------------------------------------------------------------- 3-5. optimizers, schedule, eval steps

def optimizer_parts(path):
    """#19's optimizer functions and KLSOAPH of a file (the copy's with D3), with the stand-in for torch.distributed and
    this module's cbs."""
    src = between(path, "@torch.no_grad()\ndef scale_invariant_update_", SETUP_BANNER)
    ns = dict(torch=torch, Tensor=torch.Tensor, dist=FAKE_DIST, cbs=C)
    exec(src, ns)
    return ns


def build(path, model, hp=None):
    """The optimizers of path's code ("create the optimizer(s)", initial_lr and the cooldown_frac lines)."""
    ns = dict(model=model, AdamW=AdamW, KLSOAPH=optimizer_parts(path)["KLSOAPH"], hp=hp)
    exec(between(path, "    # create the optimizer(s)", "    def set_hparams(step):"), ns)
    return ns["optimizers"]


def set_hparams_of(path, optimizers, K):
    ns = dict(optimizers=optimizers, train_steps=K)
    exec(through(path, "    def set_hparams(step):", 'group["lr"] = group["initial_lr"] * eta\n'), ns)
    return ns["set_hparams"]


def groups(optimizers):
    return [[(type(o).__name__, [id(p) for p in g["params"]], {k: v for k, v in g.items() if k != "params"})
             for g in o.param_groups] for o in optimizers]


V, SEQ_LEN, MB_SEQ, N_MB = 11, 6, 2, 4  # vocabulary, tokens per sequence, sequences per microbatch, microbatches
B_TINY = N_MB * MB_SEQ * SEQ_LEN  # 48 tokens a batch
PROBE_SEQS, PROBE_MB = 8, 2  # the probe in the tests: 4 groups of 2 sequences
TRAIN_TOKENS, RESERVED_TOKENS = 200, (120,) * 7 + (60,)  # 4 batches a training shard; 2 blocks a reserved one, then 1
SMALL_BLOCKS = 15


class Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v, self.proj = (nn.Linear(d, d) for _ in range(4))


class Mlp(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc, self.proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)


class Block72(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn, self.mlp, self.gains = Attn(d), Mlp(d), nn.Parameter(torch.ones(d))


class Tiny72(nn.Module):
    """#19's parameter names: blocks.<i>.attn.{q,k,v,proj} and blocks.<i>.mlp.{fc,proj} (72 matrices, mlp.fc 4d x d and
    mlp.proj d x 4d as in #19), an embedding, a head (proj) and vectors; model(inputs, targets) returns the summed
    cross entropy, as #19's GPT."""

    def __init__(self, d=4, layers=12):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([Block72(d) for _ in range(layers)])
        self.proj = nn.Linear(d, V)

    def forward(self, inputs, targets):
        x = self.embed(inputs)
        for b in self.blocks:
            a, m = b.attn, b.mlp
            x = x + a.proj(torch.tanh(a.q(x)) * torch.tanh(a.k(x)) + a.v(x))
            x = (x + m.proj(torch.tanh(m.fc(x)))) * b.gains
        logits = self.proj(x)
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


def test_rec19_1x_builds_19s_optimizers_and_schedule():
    torch.manual_seed(0)
    model = Tiny72()
    orig, new = build(ORIG, model), build(COPY, model, row_of("rec19", B1))
    assert groups(new) == groups(orig)
    assert [type(o).__name__ for o in new] == ["AdamW"] + ["KLSOAPH"] * 4
    assert [len(o.param_groups[0]["params"]) for o in new[1:]] == [36, 12, 12, 12]
    K = 3125
    lrs = {}
    for name, opts, path in (("orig", orig, ORIG), ("new", new, COPY)):
        set_hparams = set_hparams_of(path, opts, K)
        lrs[name] = []
        for step in range(K):
            set_hparams(step)
            lrs[name].append([g["lr"] for o in opts for g in o.param_groups])
    assert lrs["orig"] == lrs["new"]  # == on every float of every step


def exact_eta(step, K, cooldown):
    progress = Fraction(step, K)
    c = Fraction(cooldown)
    return Fraction(1) if progress < 1 - c else (1 - progress) / c


@pytest.mark.parametrize("setting, B", [s for s in SETTINGS if s[0] != "rec19"])
def test_dang_rows_build_the_tables_groups_and_schedule(setting, B):
    row = row_of(setting, B)
    adam, *kl = build(COPY, Tiny72(layers=1), row)
    assert [g["lr"] for g in adam.param_groups] == [row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar]
    for g in adam.param_groups:
        assert (g["betas"], g["eps"], g["weight_decay"], g["cooldown_frac"], g["fused"]) == (
            (row.adam_beta1, row.adam_beta2), row.adam_eps, row.adam_wd, row.aux_cooldown_frac, True)
    assert [type(o).__name__ for o in kl] == ["KLSOAPH"] * 4
    for o in kl:
        assert [(g["lr"], g["beta1"], g["beta2"], g["shampoo_beta"], g["eps"], g["precondition_frequency"],
                 g["cooldown_frac"]) for g in o.param_groups] == [
            (row.matrix_lr, row.matrix_beta1, row.matrix_beta2, row.shampoo_beta, row.matrix_eps, 1,
             row.matrix_cooldown_frac)]
    K = row.ref_steps
    set_hparams = set_hparams_of(COPY, [adam, *kl], K)
    cut = math.ceil(K * (1 - row.aux_cooldown_frac))
    for step in sorted({0, 1, cut - 1, cut, cut + 1, K // 2, K - 2, K - 1}):
        set_hparams(step)
        for g in adam.param_groups + [o.param_groups[0] for o in kl]:
            progress = step / K
            eta = 1.0 if progress < 1 - g["cooldown_frac"] else (1 - progress) / g["cooldown_frac"]
            assert g["lr"] == g["initial_lr"] * eta
            assert abs(Fraction(g["lr"]) - Fraction(g["initial_lr"]) * exact_eta(step, K, g["cooldown_frac"])) \
                <= Fraction(1, 10 ** 12) * Fraction(g["initial_lr"])
    assert kl[0].param_groups[0]["lr"] == row.matrix_lr * (1 - (K - 1) / K)  # KLSOAPH: linear over the whole run


def copy_hparams_json(out, setting, B, kcfg=None, model=None, optimizers=None):
    """hparams.json as the copy's rank-0 block writes it."""
    hp = row_of(setting, B)
    optimizers = optimizers or build(COPY, model or Tiny72(layers=1), hp)
    out.mkdir(parents=True, exist_ok=True)
    kcfg = kcfg or C.Config(setting, "grid", "off", (), "keep", "min")
    ns = dict(dist=FAKE_DIST, cfg=SimpleNamespace(batch_tokens=B, out=str(out)), kcfg=kcfg, hp=hp,
              track3_klsoap_hparams=HP, sweep=S, cbs=C, optimizers=optimizers, os=os, json=json)
    exec(between(COPY, "    if dist.get_rank() == 0:\n        groups", "    hooks = cbs.Hooks("), ns)
    return json.loads((out / "hparams.json").read_text())


@pytest.mark.parametrize("setting, B", SETTINGS)
def test_the_copys_hparams_json(tmp_path, setting, B):
    used = copy_hparams_json(tmp_path, setting, B)
    row = row_of(setting, B)
    assert used["setting"] == setting and used["batch_tokens"] == B and used["row"] == row._asdict()
    assert used["table_sha256"] == S.sha256_file(REPO / "scripts" / "track3_klsoap_hparams.py")
    assert used["cbs_sha256"] == S.sha256_file(REPO / "scripts" / "track3_sweep19_cbs.py")
    assert used["composite_sha256"] == S.sha256_file(REPO / "scripts" / "track3_klsoap_composite.py")
    assert used["klsoaph_config"] == dict(setting=setting, probe="grid", train_cbs="off", cbs_steps=[],
                                          determinism="keep", save="min")
    g = used["groups"]
    assert sorted(g) == ["adamw0_g0", "adamw0_g1", "adamw0_g2"] + [f"klsoaph{k}_g0" for k in range(1, 5)]
    assert [g[f"adamw0_g{k}"]["lr"] for k in range(3)] == [row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar]
    assert all(g[f"adamw0_g{k}"]["betas"] == [row.adam_beta1, row.adam_beta2] and
               g[f"adamw0_g{k}"]["cooldown_frac"] == row.aux_cooldown_frac for k in range(3))
    for k in range(1, 5):
        assert g[f"klsoaph{k}_g0"] == dict(lr=row.matrix_lr, initial_lr=row.matrix_lr, weight_decay=None, betas=None,
                                           eps=row.matrix_eps, beta1=row.matrix_beta1, beta2=row.matrix_beta2,
                                           shampoo_beta=row.shampoo_beta, precondition_frequency=1,
                                           cooldown_frac=row.matrix_cooldown_frac)


def test_1x_eval_steps_and_the_val_steps():
    assert S.eval_steps(B1, 3125, S.DEFAULT_EVAL_TOKENS) == list(range(0, 3126, 125))
    line = "    val_steps = sorted(set(eval_steps) | save_steps)\n"
    assert COPY.read_text().count(line) == 1
    K = 3250
    ns = dict(eval_steps=S.eval_steps(B1, K, I), save_steps=set(HP.save_steps(K)))
    exec(line.strip(), ns)
    assert ns["val_steps"] == sorted(set(range(0, K, 125)) | {K} | {407, 813, 1219, 1625, 2032, 2438, 2844})


# ----------------------------------------------------------------------------- 6. the points (sec. 6.3)

def fake_res(n=83, seqs=P.PROBE_SEQS, seq_len=E.SEQ):
    return dict(shards=[dict(index=95 + i, file=f"s{i}", tokens=1) for i in range(8)], first_index=95,
                blocks=[dict(index=i) for i in range(n)], seqs=seqs, seq_len=seq_len)


def config(probe="off", train_cbs="off", steps=(), det="keep", setting="dang", save="min"):
    return C.Config(setting, probe, train_cbs, tuple(steps), det, save)


def hooks_for(tmp, model, optimizers, kcfg, B, K, plan=None, res=None, lines=None, save_steps=(), save_dir=None,
              **kw):
    out = tmp / "out"
    out.mkdir(parents=True, exist_ok=True)
    return C.Hooks(kcfg, model, optimizers, B, K, S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS), set(save_steps),
                   plan or {}, res or fake_res(), out=out, save_dir=save_dir,
                   print0=print_to([] if lines is None else lines), load_shard=kw.pop("load_shard", None), **kw)


def events(tmp):
    return [json.loads(x) for x in (tmp / "out" / "cbs_events.jsonl").read_text().splitlines()]


def jsonl(tmp, name):
    path = tmp / "out" / f"{name}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else None


LENGTHS = [(131072, 13000), (262144, 6500), (524288, 3250), (1048576, 1625), (2097152, 813)]  # Dang et al.'s lengths
CASES = LENGTHS + [(B, round(1.3 * K)) for B, K in LENGTHS]


@pytest.mark.parametrize("B, K", CASES)
def test_grid_points_are_the_eval_steps(B, K):
    ev = S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS)
    grid = C.plan_points(config(probe="grid", train_cbs="grid"), B, K, ev)
    assert grid["probe"] == grid["train"]
    pts = grid["probe"]
    assert sorted(pts) == [s for s in ev if s not in (0, K)]
    assert sorted(pts.values()) == list(range(1, len(pts) + 1))
    for s, m in pts.items():
        assert (s - 1) * B < m * I <= s * B  # step s is where the m-th multiple of 65,536,000 tokens is crossed
    if (B, K) == (B1, 3250):
        assert pts == {125 * j: j for j in range(1, 26)}


@pytest.mark.parametrize("B, K", LENGTHS)
def test_probe_points_give_m_block_and_the_lr(tmp_path, monkeypatch, B, K):
    torch.manual_seed(0)
    setting = "dang_interp" if B == 262144 else "dang"
    model, row = Tiny72(), row_of(setting, B)
    optimizers = build(COPY, model, row)
    set_hparams = set_hparams_of(COPY, optimizers, K)
    reads = []
    monkeypatch.setattr(P, "probe_data", lambda load, blocks, m, seqs, seq_len: reads.append((m, blocks[m - 1]))
                        or dict(block=dict(blocks[m - 1]), error="not read in this test", seconds=0.0))
    hooks = hooks_for(tmp_path, model, optimizers, config(probe="grid", setting=setting), B, K)
    for s, m in sorted(hooks.points["probe"].items()):
        hooks.before_step(s)
        set_hparams(s)
        assert reads[-1] == (m, dict(index=m - 1))  # block m - 1
        r = jsonl(tmp_path, "cbs_probe")[-1]
        assert (r["step"], r["m"], r["tokens"], r["R"], r["b"], r["k"]) == (s, m, s * B, 1024, 8, 1)
        for o in optimizers[1:]:
            g = o.param_groups[0]
            assert g["initial_lr"] * r["lr_mult"] == g["lr"]
        assert r["lr_mult"] == C.lr_mult(s, K, row.matrix_cooldown_frac)
        hooks.after_opt_step(s)
    hooks.finish()
    rows = [r for r in events(tmp_path) if r["kind"] == "probe_step"]
    assert [(r["m"], r["block"]) for r in rows] == [(m, m - 1) for _, m in sorted(hooks.points["probe"].items())]
    composite = jsonl(tmp_path, "cbs_composite")
    assert [(r["step"], r["source"], r["status"]) for r in composite] == [
        (s, "probe", "invalid") for s in sorted(hooks.points["probe"])]


def test_steps_points_count_m_from_1_and_the_unorm_points():
    pts = C.plan_points(config(probe="steps", train_cbs="steps", steps=(5, 17, 400)), B1, 401,
                        S.eval_steps(B1, 401, I))
    assert pts == dict(probe={5: 1, 17: 2, 400: 3}, train={5: 1, 17: 2, 400: 3})
    for bad in ((5, 401), (0, 5)):
        with pytest.raises(SystemExit, match="not in 1..400"):
            C.plan_points(config(probe="steps", steps=bad), B1, 401, S.eval_steps(B1, 401, I))
    with pytest.raises(SystemExit, match="eval steps"):  # a grid needs the eval steps of 65,536,000 tokens
        C.plan_points(config(train_cbs="grid"), B1, 3250, S.eval_steps(B1, 3250, 13_107_200))
    # sec. 6.3: the probe's, the microbatch record's and the save steps below K
    assert C.unorm_points(dict(probe={5: 1, 17: 2}, train={17: 1, 30: 2}), {3, 17, 400, 401}, 401) == [
        3, 5, 17, 30, 400]
    assert C.unorm_points({}, set(), 401) == [] and C.unorm_points({}, {401}, 401) == []


@pytest.mark.parametrize("text, message", [
    ("3,2", "not ascending"), ("2,2", "duplicates"), ("0,1", "positive integers"), ("1,,2", "positive integers"),
    ("a", "positive integers"), ("1, 2", "positive integers"), ("", "positive integers")])
def test_cbs_steps_errors(text, message):
    with pytest.raises(SystemExit, match=message):
        C.load_config(dict(KLSOAPH_SETTING="dang", KLSOAPH_PROBE="steps", KLSOAPH_CBS_STEPS=text))


def test_the_hooks_refuse_a_wrong_setup(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, row_of("dang", 2097152))
    steps = tuple(range(1, 85))  # 84 probe points, 83 blocks
    with pytest.raises(SystemExit, match="needs block 83, there are 83"):
        hooks_for(tmp_path, model, optimizers, config(probe="steps", steps=steps), 2097152, 100)
    with pytest.raises(SystemExit, match="needs block 88, there are 83"):  # 89 grid points at 4x, K = 2,800
        hooks_for(tmp_path, model, optimizers, config(probe="grid"), 2097152, 2800)
    hooks_for(tmp_path, model, optimizers, config(train_cbs="grid"), 2097152, 2800).finish()  # no probe: no limit
    for f in (tmp_path / "out").iterdir():
        f.unlink()
    with pytest.raises(SystemExit, match="at least 2 microbatches of 65536 tokens"):  # 13-1's R >= 2
        hooks_for(tmp_path, model, optimizers, config(train_cbs="steps", steps=(3,)), 65536, 100)
    monkeypatch.setattr(C, "_rank_world", lambda: (0, 2))
    for kcfg, saves in ((config(probe="grid"), ()), (config(train_cbs="grid"), ()), (config(), (5,))):
        with pytest.raises(SystemExit, match="world size 1, not 2"):
            hooks_for(tmp_path, model, optimizers, kcfg, 2097152, 813, save_steps=saves)
    hooks_for(tmp_path, model, optimizers, config(), 2097152, 813, save_steps=(813,))  # nothing below K: any world
    monkeypatch.setattr(C, "_rank_world", lambda: (0, 1))
    with pytest.raises(SystemExit, match="66 matrices"):
        small = Tiny72(layers=11)
        hooks_for(tmp_path, small, build(COPY, small, row_of("dang", B1)), config(), B1, 3250)
    with pytest.raises(SystemExit, match="4 KLSOAPH optimizers"):
        hooks_for(tmp_path, model, optimizers[:4], config(), B1, 3250)
    optimizers[2].param_groups[0]["cooldown_frac"] = 0.5
    with pytest.raises(SystemExit, match="different cooldown_frac"):
        hooks_for(tmp_path, model, optimizers, config(), B1, 3250)


# ----------------------------------------------------------------------------- 7. the reserved shards (sec. 6.2)

REAL_COUNTS = [100_000_000] * 102 + [55_324_043]  # fineweb_train_000001 .. 000103


@pytest.fixture
def sparse_data(tmp_path, monkeypatch):
    """103 shards whose headers say the real token counts; each is written as its header and extended to its full
    length as a hole (a sparse file), so no token is written. Removed at the end."""
    d = tmp_path / "data" / "fineweb10B"
    d.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    def write(k, n):
        path = d / f"fineweb_train_{k:06d}.bin"
        with open(path, "wb") as f:
            f.write(struct.pack("<3i", S.MAGIC, S.VERSION, n) + bytes(S.HEADER_BYTES - 12))
            f.truncate(S.HEADER_BYTES + 2 * n)
        return path

    first = write(1, REAL_COUNTS[0])
    if os.stat(first).st_blocks * 512 > 1 << 20:  # the file system filled the hole: do not write 20 GB
        first.unlink()
        pytest.skip("the file system does not keep sparse files")
    for k, n in enumerate(REAL_COUNTS[1:], 2):
        write(k, n)
    yield SimpleNamespace(dir=d, write=write)
    for p in d.iterdir():
        p.unlink()


def test_reserved_are_the_last_8_with_83_blocks(sparse_data):
    plan = S.shard_plan(C.TRAIN_PATTERN, B1, 3250)
    res = C.reserved(plan)
    assert [s["index"] for s in res["shards"]] == list(range(95, 103)) and res["first_index"] == 95
    assert [Path(s["file"]).name for s in res["shards"]] == [f"fineweb_train_{k:06d}.bin" for k in range(96, 104)]
    assert [s["tokens"] for s in res["shards"]] == [100_000_000] * 7 + [55_324_043]
    assert len(res["blocks"]) == 83 == C.EXPECTED_BLOCKS and (res["seqs"], res["seq_len"]) == (8192, 1024)
    per = [sum(1 for b in res["blocks"] if b["shard"] == i) for i in range(95, 103)]
    assert per == [11] * 7 + [6]
    assert [b["index"] for b in res["blocks"]] == list(range(83))
    assert all(b["pos"] + 8192 * 1024 + 1 <= REAL_COUNTS[b["shard"]] for b in res["blocks"])
    assert [(i, Path(path).name) for i, path in C._reserved] == [(i, f"fineweb_train_{i + 1:06d}.bin")
                                                                  for i in range(95, 103)]
    assert (C.RESERVED_SHARDS, C.EXPECTED_TRAIN_SHARDS, C.EXPECTED_BLOCKS) == (8, 103, 83)
    assert os.stat(sparse_data.dir / "fineweb_train_000050.bin").st_blocks * 512 < 1 << 20  # nothing but the header


def test_reserved_is_stream_ms(sparse_data):
    import track3_sweep37_cbs as C37  # imported here only: the cbs module never imports stream M's files
    for B, K in [(B1, 3250), (131072, 13000), (2097152, 813)]:
        plan = S.shard_plan(C.TRAIN_PATTERN, B, K)
        assert C.reserved(plan) == C37.reserved(plan)
        assert C._reserved == C37._reserved


# the largest K whose plan stays below shard 95, and the next K
K_MAX = {131072: 72390, 262144: 36195, 524288: 18050, 1048576: 9025, 2097152: 4465}


@pytest.mark.parametrize("B", sorted(K_MAX))
def test_k_max_after_the_reservation(sparse_data, B):
    assert S.shard_plan(C.TRAIN_PATTERN, B, K_MAX[B])["shards_used"] == 95
    C.reserved(S.shard_plan(C.TRAIN_PATTERN, B, K_MAX[B]))
    with pytest.raises(SystemExit, match="the training uses 96 shards, the reserved ones start at index 95"):
        C.reserved(S.shard_plan(C.TRAIN_PATTERN, B, K_MAX[B] + 1))


def test_reserved_stops_on_another_shard_count_or_header(sparse_data):
    plan = S.shard_plan(C.TRAIN_PATTERN, B1, 3250)
    last = sparse_data.dir / "fineweb_train_000103.bin"
    last.rename(last.with_suffix(".off"))
    with pytest.raises(SystemExit, match="102 shards match"):
        C.reserved(plan)
    last.with_suffix(".off").rename(last)
    extra = sparse_data.write(104, 1000)
    with pytest.raises(SystemExit, match="104 shards match"):
        C.reserved(plan)
    extra.unlink()
    sparse_data.write(103, 50_000_000)  # 5 blocks: 82
    with pytest.raises(SystemExit, match="82 blocks, 83 expected"):
        C.reserved(plan)
    with pytest.raises(SystemExit, match="shard plan is of"):
        C.reserved(dict(plan, pattern="data/fineweb10B/fineweb_val_*.bin"))


def test_guard_stops_at_the_first_reserved_shard_only(sparse_data, monkeypatch):
    files = sorted(Path.cwd().glob(C.TRAIN_PATTERN))
    monkeypatch.setattr(C, "_reserved", None)
    with pytest.raises(RuntimeError, match="before reserved"):
        next(C.guard_train_files(files))
    C.reserved(S.shard_plan(C.TRAIN_PATTERN, B1, 3250))
    it = C.guard_train_files(files)
    assert list(itertools.islice(it, 95)) == files[:95]
    with pytest.raises(ValueError, match=r"reserved for the probe \(shard 95\)"):
        next(it)
    val = sparse_data.dir / "fineweb_val_000000.bin"
    val.write_bytes(struct.pack("<3i", S.MAGIC, S.VERSION, 10) + bytes(S.HEADER_BYTES - 12 + 20))
    assert list(C.guard_train_files([val])) == [val]
    with pytest.raises(ValueError, match="reserved"):  # also by a relative path
        list(C.guard_train_files([Path("data/fineweb10B/fineweb_train_000100.bin")]))


# ----------------------------------------------------------------------------- small real shards and the loader

def write_small_shards(root, seed=0):
    d = root / "data" / "fineweb10B"
    d.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    paths = []
    for k, n in enumerate([TRAIN_TOKENS] * 95 + list(RESERVED_TOKENS), 1):
        path = d / f"fineweb_train_{k:06d}.bin"
        toks = torch.randint(0, V, (n,), generator=gen, dtype=torch.int32).to(torch.uint16)
        path.write_bytes(struct.pack("<256i", S.MAGIC, S.VERSION, n, *([0] * 253)) + toks.numpy().tobytes())
        paths.append(path)
    return paths


def load_shard_of_copy():
    """The copy's _load_data_shard without pin_memory (no CUDA here)."""
    src = between(COPY, "def _load_data_shard", "def distributed_data_generator")
    assert src.count("pin_memory=True") == 1
    ns = dict(torch=torch, Path=Path)
    exec(src.replace("pin_memory=True", "pin_memory=False"), ns)
    return ns["_load_data_shard"]


def loader_of_copy():
    """The copy's distributed_data_generator, guard included, on the CPU."""
    src = between(COPY, "def distributed_data_generator", "########################################\n#             Arch")
    assert src.count('device="cuda"') == 2
    ns = dict(Path=Path, dist=FAKE_DIST, torch=torch, cbs=C, _load_data_shard=load_shard_of_copy())
    exec(src.replace('device="cuda"', 'device="cpu"'), ns)
    return ns["distributed_data_generator"]


@pytest.fixture
def small_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return write_small_shards(tmp_path)


def test_the_copys_loader_never_opens_a_reserved_shard(small_data):
    C.reserved(S.shard_plan(C.TRAIN_PATTERN, B_TINY, 10), seqs=PROBE_SEQS, seq_len=SEQ_LEN,
               expected_blocks=SMALL_BLOCKS)
    loader = loader_of_copy()(C.TRAIN_PATTERN, B_TINY, seq_len=SEQ_LEN)
    n = 95 * ((TRAIN_TOKENS - 2) // B_TINY)  # every batch of the 95 training shards
    for _ in range(n):
        inputs, targets = next(loader)
        assert inputs.shape == (B_TINY // SEQ_LEN, SEQ_LEN)
    with pytest.raises(ValueError, match=r"reserved for the probe \(shard 95\)"):
        next(loader)
    val = small_data[0].parent / "fineweb_val_000000.bin"
    val.write_bytes(small_data[0].read_bytes())
    next(loader_of_copy()("data/fineweb10B/fineweb_val_*.bin", B_TINY, seq_len=SEQ_LEN))  # the val file passes


# ----------------------------------------------------------------------------- 8. the training batch's SHA-256

def test_train_batch_sha256_is_read_blocks_rule(small_data, tmp_path):
    K = 9
    plan = S.shard_plan(C.TRAIN_PATTERN, B_TINY, K)
    res = C.reserved(plan, seqs=PROBE_SEQS, seq_len=SEQ_LEN, expected_blocks=SMALL_BLOCKS)
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, row_of("rec19", B1))
    points = (1, 4, 8)  # 4: the loader drops the rest of shard 0 (192 + 49 > 200) and starts shard 1
    hooks = hooks_for(tmp_path, model, optimizers, config(train_cbs="steps", steps=points, setting="rec19"), B_TINY,
                      K, plan=plan, res=res, train_mb_seq=MB_SEQ, seq_len=SEQ_LEN, probe_seqs=PROBE_SEQS)
    loader = loader_of_copy()(C.TRAIN_PATTERN, B_TINY, seq_len=SEQ_LEN)
    for step in range(K):
        inputs, targets = next(loader)
        hooks.begin_microbatches(step, len(inputs) // MB_SEQ, inputs, targets)
        hooks.collector = None
    hooks.finish()
    rows = [r for r in events(tmp_path) if r["kind"] == "train_batch"]
    assert [r["step"] for r in rows] == list(points)
    for r in rows:
        where = S.data_position(plan, r["step"])
        assert r["data_position"] == where and r["tokens"] == B_TINY + 1
        shard, pos = where["shard"], where["pos"]
        if pos + B_TINY + 1 >= TRAIN_TOKENS:  # the loader's switch (#19 line 46)
            shard, pos = shard + 1, 0
        raw = small_data[shard].read_bytes()[1024 + 2 * pos:1024 + 2 * (pos + B_TINY + 1)]
        assert r["sha256"] == hashlib.sha256(raw).hexdigest()
        block = dict(index=0, file=str(small_data[shard]), shard=shard, pos=pos, tokens=B_TINY)
        assert P.read_block(load_shard_of_copy(), block, B_TINY // SEQ_LEN, SEQ_LEN)[2]["sha256"] == r["sha256"]
    assert rows[1]["data_position"]["pos"] == 192 and rows[1]["data_position"]["shard"] == 0


# ----------------------------------------------------------------------------- 9. the state copies (sec. 6.5)

def probe_block(m, seqs=PROBE_SEQS, seq_len=SEQ_LEN, seed=5):
    gen = torch.Generator().manual_seed(seed + m)
    buf = torch.randint(0, V, (seqs * seq_len + 1,), generator=gen)
    return dict(inputs=buf[:-1].to(torch.int32).view(seqs, seq_len), targets=buf[1:].view(seqs, seq_len),
                block=dict(index=m - 1), error=None, seconds=0.0, seqs=seqs, seq_len=seq_len)


def test_the_state_is_read_with_get_and_an_empty_state_is_invalid(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, row_of("dang", B1))
    monkeypatch.setattr(P, "probe_data", lambda load, blocks, m, seqs, seq_len: probe_block(m, seqs, seq_len))
    hooks = hooks_for(tmp_path, model, optimizers, config(probe="steps", train_cbs="steps", steps=(1,)), B_TINY, 5,
                      res=fake_res(seqs=PROBE_SEQS, seq_len=SEQ_LEN), probe_seqs=PROBE_SEQS, probe_mb_seq=PROBE_MB,
                      train_mb_seq=MB_SEQ, seq_len=SEQ_LEN)
    assert hooks._state_copies() == [None] * 72
    assert [len(o.state) for o in optimizers[1:]] == [0] * 4  # opt.state[p] would have made 72 empty entries
    x, y = next(batches(1))
    hooks.before_step(1)  # the state is still empty: invalid, not raised
    hooks.begin_microbatches(1, N_MB, x, y)
    for i in range(N_MB):
        model(x[i * MB_SEQ:(i + 1) * MB_SEQ], y[i * MB_SEQ:(i + 1) * MB_SEQ]).backward()
        hooks.after_microbatch(i)
    hooks.before_opt_step(1)
    hooks.after_opt_step(1)
    hooks.finish()
    assert [len(o.state) for o in optimizers[1:]] == [0] * 4
    for name in ("cbs_probe", "cbs_train"):
        r, = jsonl(tmp_path, name)
        assert (r["status"], r["reason"], r["K"]) == ("invalid", C.EMPTY_STATE, None) and "matrices" not in r
    unorm, = jsonl(tmp_path, "cbs_unorm")  # armed, but no opt.step() ran here
    assert unorm["status"] == "invalid" and unorm["reason"].startswith("72 of 72 matrices not recorded")
    assert [(r["source"], r["status"]) for r in jsonl(tmp_path, "cbs_composite")] == [
        ("probe", "invalid"), ("train", "invalid")]
    assert all(r["reason"] == C.EMPTY_STATE for r in jsonl(tmp_path, "cbs_composite"))


# ----------------------------------------------------------------------------- 10, 15. training with the hooks

TRAIN_START, TRAIN_END = "        # --------------- TRAINING SECTION -----------------\n", "        approx_training_time"


def batches(K, seed=1):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(K):
        buf = torch.randint(0, V, (B_TINY + 1,), generator=gen)
        yield buf[:-1].to(torch.int32).view(-1, SEQ_LEN), buf[1:].view(-1, SEQ_LEN)


class Spy:
    """The hooks, with len(opt.state) of the four KLSOAPH noted right after each before_opt_step, the parameters that
    hold a p.grad right after each before_step, and a snapshot of the model and the state at each save."""

    def __init__(self, hooks, kl, lens):
        self.hooks, self.kl, self.lens = hooks, kl, lens
        self.snapshots, self.held = {}, []

    def __getattr__(self, name):
        return getattr(self.hooks, name)

    def before_step(self, step):
        self.hooks.before_step(step)
        self.held.append((step, [n for n, p in self.hooks.model.named_parameters() if p.grad is not None]))

    def before_opt_step(self, step):
        self.hooks.before_opt_step(step)
        self.lens.append([len(o.state) for o in self.kl])

    def save(self, step, rec):
        self.snapshots[step] = (copy.deepcopy(self.hooks.model.state_dict()),
                                [copy.deepcopy(o.state_dict()) for o in self.kl])
        self.hooks.save(step, rec)


def run_training(tmp, path, kcfg=None, K=6, save_at=(), hparams_json=False, train_at_step0=False):
    """K updates of Tiny72 by the training section of path (#19 or the copy) with path's optimizer code, set_hparams
    and KLSOAPH; for the copy, rec19's row, the real Recorder and the hooks of kcfg, and the save (D11's call) at the
    steps of save_at. train_at_step0 adds a point of the microbatch record at step 0, where KLSOAPH has no state yet
    (KLSOAPH_CBS_STEPS cannot hold 0). The current directory holds the small shards."""
    torch.manual_seed(0)
    model = Tiny72()
    is_copy = path == COPY
    optimizers = build(path, model, row_of("rec19", B1) if is_copy else None)
    run = SimpleNamespace(lines=[], lens=[], hooks=None, model=model, optimizers=optimizers, spy=None)
    ns = dict(model=model, optimizers=optimizers, train_loader=batches(K), mbs=MB_SEQ, dist=FAKE_DIST,
              set_hparams=set_hparams_of(path, optimizers, K))
    if is_copy:
        plan = S.shard_plan(C.TRAIN_PATTERN, B_TINY, K)
        res = C.reserved(plan, seqs=PROBE_SEQS, seq_len=SEQ_LEN, expected_blocks=SMALL_BLOCKS)
        save_dir = str(tmp / "saves") if save_at else None
        cfg = S.Config(B_TINY, K, S.DEFAULT_EVAL_TOKENS, S.DEFAULT_RECORD_TOKENS, True, str(tmp / "out"),
                       tuple(save_at), save_dir)
        eval_steps = S.eval_steps(B_TINY, K, I)
        rec = S.Recorder(cfg, optimizers, B_TINY, K, plan, eval_steps, list(range(K)), print_to(run.lines))
        if hparams_json:
            copy_hparams_json(tmp / "out", "rec19", B1, kcfg=kcfg, optimizers=optimizers)
        run.hooks = C.Hooks(kcfg, model, optimizers, B_TINY, K, eval_steps, set(save_at), plan, res,
                            out=cfg.out, save_dir=save_dir, print0=print_to(run.lines),
                            load_shard=load_shard_of_copy(), seq_len=SEQ_LEN, probe_seqs=PROBE_SEQS,
                            probe_mb_seq=PROBE_MB, train_mb_seq=MB_SEQ)
        if train_at_step0:
            run.hooks.points["train"] = {0: 0, **run.hooks.points["train"]}
        run.spy = Spy(run.hooks, optimizers[1:], run.lens)
        ns.update(rec=rec, record_steps=set(range(K)), hooks=run.spy)
        run.rec = rec
    code = compile(between(path, TRAIN_START, TRAIN_END), str(path), "exec")
    for step in range(K):
        if is_copy and step in save_at:
            run.spy.save(step, rec)  # D11, after the eval and before the training of the step
        ns["step"] = step
        exec(code, ns)
    if is_copy:
        rec.finish()
        run.hooks.finish()
    run.params = [p.detach().clone() for p in model.parameters()]
    run.state = [copy.deepcopy(o.state_dict()) for o in optimizers]
    run.rng = torch.get_rng_state()
    return run


def same_state(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


STATE_KEYS = {"step", "GG", "Q", "eigen_sqrt_inv", "exp_avg", "exp_avg_sq", "shampoo_beta"}


def test_hooks_do_not_change_training(small_data, tmp_path, monkeypatch):
    steps, saves = (1, 3, 4), (2, 4)
    held = []
    probe_grads = P.probe_grads

    def checked(model, *a, **kw):
        held.append([n for n, p in model.named_parameters() if p.grad is not None])
        return probe_grads(model, *a, **kw)
    monkeypatch.setattr(P, "probe_grads", checked)
    orig = run_training(tmp_path / "orig", ORIG)
    off = run_training(tmp_path / "off", COPY, config(setting="rec19"))
    kcfg = config(probe="steps", train_cbs="steps", steps=steps, setting="rec19", save="both")
    on = run_training(tmp_path / "on", COPY, kcfg, save_at=saves, train_at_step0=True)
    for other in (off, on):
        assert all(torch.equal(a, b) for a, b in zip(orig.params, other.params))
        assert same_state(orig.state, other.state)
        assert torch.equal(orig.rng, other.rng)  # no random numbers drawn
    assert all(set(st) == STATE_KEYS for o in orig.state[1:] for st in o["state"].values())
    assert sum(len(o["state"]) for o in orig.state[1:]) == 72
    assert on.lens == off.lens == [[0] * 4] + [[36, 12, 12, 12]] * 5  # no entry made by the hooks' reads at step 0
    assert held == [[]] * 3  # every p.grad None when the probe starts
    probe = jsonl(tmp_path / "on", "cbs_probe")
    # K = the state's step + 1 = s at loop step s
    assert [(r["step"], r["m"], r["K"], r["state_step"], r["block"]["index"], r["status"], r["R"], r["b"])
            for r in probe] == [(1, 1, 1, 0, 0, "ok", 4, 2), (3, 2, 3, 2, 1, "ok", 4, 2), (4, 3, 4, 3, 2, "ok", 4, 2)]
    assert [r["first_call"] for r in probe] == [True, False, False]
    assert all(len(r["matrices"]) == 72 and len(r["radial"]) == 72 for r in probe)
    assert all(r["beta1"] == 0.95 and r["estimates"]["K"] == r["step"] for r in probe)
    train = jsonl(tmp_path / "on", "cbs_train")
    assert [(r["step"], r["status"], r["R"], r["b"], r["K"]) for r in train] == [(0, "invalid", N_MB, MB_SEQ, None)] + [
        (s, "ok", N_MB, MB_SEQ, s) for s in steps]
    assert train[0]["reason"] == C.EMPTY_STATE  # step 0: the state is made by this step's opt.step()
    unorm = jsonl(tmp_path / "on", "cbs_unorm")
    assert [(r["step"], r["status"]) for r in unorm] == [(s, "ok") for s in (1, 2, 3, 4)]
    for r in unorm:
        assert [x["name"] for x in r["matrices"]] == on.hooks.names
        assert all(x["c"] == x["p_norm"] / max(x["u_norm"], 1e-10) and x["u_norm"] > 0 for x in r["matrices"])
    composite = jsonl(tmp_path / "on", "cbs_composite")
    assert [(r["step"], r["source"], r["status"], r["reason"]) for r in composite[:1]] == [
        (0, "train", "invalid", C.EMPTY_STATE)]
    composite = composite[1:]
    assert [(r["step"], r["source"]) for r in composite] == [(s, src) for s in steps for src in ("probe", "train")]
    assert all(r["status"] in ("ok", "no_estimate") and r["reason"] is None for r in composite)
    assert all(r["main"]["weights"] == [x["c"] * x["c"] for x in u["matrices"]]
               for r in composite for u in unorm if u["step"] == r["step"])
    ev = events(tmp_path / "on")
    assert ev[0]["kind"] == "radius" and len(ev[0]["w_frob"]) == 72 and ev[0]["names"] == on.hooks.names
    points = [r for r in ev if r["kind"] in ("probe_step", "train_step")]
    assert len(points) == 7 and all(len(r["w_frob"]) == 72 for r in points)
    for r in points:  # HyperBall keeps every |W_l|_F
        assert max(abs(b - a) / a for a, b in zip(ev[0]["w_frob"], r["w_frob"])) <= 1e-6
    assert [(r["step"], Path(r["path"]).name) for r in ev if r["kind"] == "save_min"] == [
        (2, "step000002_min.pt"), (4, "step000004_min.pt")]
    summary = json.loads((tmp_path / "on" / "out" / "cbs_summary.json").read_text())
    assert summary["finished"] and summary["w_frob_rel_diff_max"] <= 1e-6 and summary["errors"] == []
    assert summary["counts"]["cbs_probe"] == {"ok": 3} and summary["probe_seconds_first"] > 0
    assert summary["counts"]["cbs_composite"] == {"invalid": 1, "done": 6}  # ok and no_estimate show as done
    assert [(r["step"], r["source"], r["status"]) for r in ev if r["kind"] == "composite_step"] == [
        (0, "train", "invalid")] + [(s, src, "done") for s in steps for src in ("probe", "train")]
    assert summary["points"]["probe"] == [[s, m] for m, s in enumerate(steps, 1)]
    assert summary["unorm_points"] == [1, 2, 3, 4] and summary["save_steps"] == [2, 4]
    assert [(s["step"], s["type"]) for s in summary["saves"]] == [(2, "full"), (2, "min"), (4, "full"), (4, "min")]
    assert [s["step"] for s in on.rec.saves] == [2, 4]
    # the log and the console: status, point, block and seconds only (none for a composite)
    cbs_lines = [x for x in on.lines if x.startswith("klsoaph_cbs")]
    assert len(cbs_lines) == 1 + 7 + 7 + 2 + 1  # points, probe and train steps, composites, saves, wrote
    assert all(OPEN_LOG.fullmatch(x) for x in cbs_lines), cbs_lines


def test_the_smallest_save_holds_the_state_and_gives_the_same_estimates(small_data, tmp_path):
    kcfg = config(setting="rec19", save="both")
    run = run_training(tmp_path, COPY, kcfg, K=4, save_at=(2,))
    model_then, states_then = run.spy.snapshots[2]
    small = torch.load(tmp_path / "saves" / "step000002_min.pt")
    full = torch.load(tmp_path / "saves" / "step000002.pt")
    assert set(small) == {"kind", "step", "model", "matrices", "data_position", "batch_tokens", "train_steps",
                          "setting", "row", "copy_sha256", "common_sha256", "cbs_sha256", "table_sha256",
                          "composite_sha256", "torch", "saved_at"}
    assert (small["kind"], small["step"], small["batch_tokens"], small["train_steps"], small["setting"]) == (
        "klsoaph_min", 2, B_TINY, 4, "rec19")
    assert small["data_position"] == S.data_position(S.shard_plan(C.TRAIN_PATTERN, B_TINY, 4), 2)
    assert small["cbs_sha256"] == S.sha256_file(REPO / "scripts" / "track3_sweep19_cbs.py")
    assert same_state(small["model"], model_then) and same_state(full["model"], model_then)
    # the smallest set per matrix against the whole state at that step
    where = {}
    for k, o in enumerate(run.optimizers[1:]):
        for idx, p in enumerate(o.param_groups[0]["params"]):
            where[id(p)] = (k, idx)
    names = run.hooks.names
    assert [m["name"] for m in small["matrices"]] == names
    full_states = []
    for m, p in zip(small["matrices"], run.hooks.params):
        k, idx = where[id(p)]
        st = states_then[k]["state"][idx]
        assert torch.equal(m["Q"][0], st["Q"][0]) and torch.equal(m["Q"][1], st["Q"][1])
        assert torch.equal(m["exp_avg_sq"], st["exp_avg_sq"]) and m["step"] == st["step"] == 1
        assert (m["eps"], m["beta1"]) == (1e-8, 0.95)
        g = full["optimizers"][k + 1]["param_groups"][0]
        fs = full["optimizers"][k + 1]["state"][idx]
        full_states.append(dict(Q=fs["Q"], exp_avg_sq=fs["exp_avg_sq"], step=int(fs["step"]), eps=float(g["eps"]),
                                beta1=float(g["beta1"])))
    small_states = [{k: v for k, v in m.items() if k != "name"} for m in small["matrices"]]
    # the same probe data on the saved weights: the estimates from the smallest set and from the whole state
    data = probe_block(1)
    out = []
    for states, weights in ((small_states, small["model"]), (full_states, full["model"])):
        model = Tiny72()
        model.load_state_dict(weights)
        params = [p for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        sums = E.KLSums(states, PROBE_SEQS // PROBE_MB, PROBE_MB)
        P.feed(sums, P.probe_grads(model, params, data["inputs"], data["targets"], PROBE_MB), k=1, mb_seq=PROBE_MB)
        out.append(E.klsoap_estimates(sums, states, names=names))
    assert out[0] == out[1]
    assert out[0]["K"] == 2 and len(out[0]["matrices"]) == 72


def test_the_code_sha256_are_read_when_the_hooks_are_built(tmp_path, monkeypatch):
    """Spec 12-1 revision 2 (d): the copy (sys.argv[0]), track3_sweep_common, this module, the table and the composite
    are hashed once, when Hooks is built; a file changed later changes neither the smallest save nor the summary."""
    code = tmp_path / "code"
    code.mkdir()
    files = {name: code / f"{name}.py" for name in ("copy", "common", "cbs", "table", "composite")}
    for name, path in files.items():
        path.write_text(f"# {name}\n")
    monkeypatch.setattr(sys, "argv", [str(files["copy"])])
    monkeypatch.setattr(S, "__file__", str(files["common"]))
    monkeypatch.setattr(C, "__file__", str(files["cbs"]))
    monkeypatch.setattr(C, "TABLE_FILE", files["table"])
    monkeypatch.setattr(KC, "__file__", str(files["composite"]))
    built = {name: S.sha256_file(path) for name, path in files.items()}
    torch.manual_seed(0)
    model = Tiny72()
    saves = tmp_path / "saves"
    saves.mkdir()
    plan = dict(train_steps=10, batch_tokens=B1, shards=[dict(batches=10, file="s0")])
    hooks = hooks_for(tmp_path, model, build(COPY, model, row_of("dang", B1)), config(), B1, 10, plan=plan,
                      save_steps=(4,), save_dir=saves)
    for name, path in files.items():
        path.write_text(f"# {name}, changed after the hooks were built\n")
    hooks.save(4, None)
    hooks.finish()
    small = torch.load(saves / "step000004_min.pt")
    summary = json.loads((tmp_path / "out" / "cbs_summary.json").read_text())
    for name, path in files.items():
        assert small[f"{name}_sha256"] == summary[f"{name}_sha256"] == built[name] != S.sha256_file(path), name
        assert Path(summary[f"{name}_file"]).resolve() == path.resolve(), name


# ----------------------------------------------------------------------------- 11. u_norm (sec. 6.6)

def one_step_grads(model, seed):
    x, y = next(batches(1, seed=seed))
    model.zero_grad(set_to_none=True)
    model(x, y).backward()


def test_unorm_is_the_updates_own_norm(tmp_path):
    torch.manual_seed(0)
    model = Tiny72()
    parts = optimizer_parts(COPY)
    ns = dict(model=model, AdamW=AdamW, KLSOAPH=parts["KLSOAPH"], hp=row_of("dang", B1))
    exec(between(COPY, "    # create the optimizer(s)", "    def set_hparams(step):"), ns)
    kl = ns["optimizers"][1:]
    hooks = hooks_for(tmp_path, model, ns["optimizers"], config(), B1, 10)
    params, names = hooks.params, hooks.names
    where = {id(p): (o, o.param_groups[0]) for o in kl for p in o.param_groups[0]["params"]}
    for step in range(4):
        one_step_grads(model, step)
        before = {id(p): (copy.deepcopy(where[id(p)][0].state.get(p)), p.detach().clone()) for p in params}
        armed = step in (1, 3)
        if armed:
            C.UNORM.arm(step, params, names)
        for o in kl:
            o.step()
        if not armed:
            assert C.UNORM._got == [] and not C.UNORM.armed  # unarmed: nothing kept
            continue
        got, problems = C.UNORM.collect()
        assert problems == [] and [n for n, _, _ in got] == names and not C.UNORM.armed
        for (_, p_norm, u_norm), p in zip(got, params):
            state, w = before[id(p)]
            group = where[id(p)][1]
            update = parts["klsoap_direction"](state, p.grad, group["beta1"], group["beta2"], group["eps"])
            assert u_norm == float(update.norm()) and p_norm == float(w.norm())
    # armed for a step whose opt.step() is not run, or twice for one matrix, or for a parameter outside the 72
    C.UNORM.arm(9, params, names)
    C.UNORM.add(params[0], torch.tensor(1.0), torch.tensor(2.0))
    C.UNORM.add(params[0], torch.tensor(1.0), torch.tensor(2.0))
    C.UNORM.add(model.embed.weight, torch.tensor(1.0), torch.tensor(2.0))
    got, problems = C.UNORM.collect()
    assert len(got) == 1 and problems[0] == f"{names[0]} recorded twice"
    assert problems[1].startswith("a parameter of shape (11, 4)") and problems[2].startswith("71 of 72 matrices")
    hooks.finish()


# ----------------------------------------------------------------------------- 12. the composite (sec. 5.2)

def made_up_mats(n, seed=0, step=41, beta1=0.93):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for l in range(n):
        v = (torch.rand(6, generator=gen, dtype=torch.float64) + 0.1).tolist()
        out.append(dict(name=f"blocks.{l}.attn.q.weight", step=step, beta1=beta1, eps=1e-8, num=v[0], sig=v[1] * 5,
                        num_I=v[2], sig_I=v[3] * 5, num_E=v[4], sig_E=v[5] * 5))
    return out


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def test_weighted_composite_by_hand():
    mats, R, b = made_up_mats(3), 64, 8
    B = R * b
    p, u = [1.7, 2.2, 0.9], [0.31, 0.05, 1.4]
    c = KC.c_values(p, u)
    assert c == [p[l] / u[l] for l in range(3)] and KC.c_values([1.0], [0.0]) == [1.0 / 1e-10]
    w = KC.weights_c2(c)
    est = KC.weighted_composite(mats, w, R, b, n_matrices=3)
    assert est["invalid"] is False and est["invalid_reason"] is None and est["K"] == 42
    kappa = E.kappa_ema(0.93, 42)
    for v, (kn, ks) in KC.VARIANTS.items():
        num = sum(w[l] * mats[l][kn] for l in range(3))
        sig = sum(w[l] * mats[l][ks] for l in range(3))
        got = est["variants"][v]
        assert rel(got["num"], num) <= 1e-12 and rel(got["sig"], sig) <= 1e-12
        assert rel(got["m"], sig - num / B) <= 1e-12
        assert rel(got["b_ph_seq"], num / (sig - num / B)) <= 1e-12
        assert got["b_ph_tokens"] == got["b_ph_seq"] * 1024
        assert rel(got["k1_seq"], kappa * got["b_ph_seq"]) <= 1e-12  # finite K
        assert rel(got["k1_stationary_seq"], 0.07 / 1.93 * got["b_ph_seq"]) <= 1e-12  # (1 - beta1) / (1 + beta1)
        assert got["k1_tokens"] == got["k1_seq"] * 1024 and got["note"] is None
    # Algorithm 1's terms with 13-1's alg1_terms
    P_ = est["variants"]["P"]
    assert E.alg1_terms("klsoap_h", est) == dict(klsoap_K1=(est["kappa_1"] * P_["num"], P_["m"], None),
                                                 klsoap_PP=(P_["num"], P_["m"], None))
    # R_l / |U_l|_F^2
    w2 = KC.weights_r_over_u2(p, u)
    assert w2 == [p[l] / u[l] ** 2 for l in range(3)]
    est2 = KC.weighted_composite(mats, w2, R, b, n_matrices=3)
    assert rel(est2["variants"]["I"]["num"], sum(w2[l] * mats[l]["num_I"] for l in range(3))) <= 1e-12


def test_equal_c_is_13_1s_unweighted_composite():
    mats, R, b = made_up_mats(3, seed=1), 1024, 8
    plain = E.klsoap_composite(mats, R, b)
    ones = KC.weighted_composite(mats, [1.0] * 3, R, b, n_matrices=3)
    assert ones["variants"]["P"]["num"] == plain["variants"]["P"]["num"]  # all 1: the same sums
    same = KC.weighted_composite(mats, KC.weights_c2([3.7] * 3), R, b, n_matrices=3)
    for v in KC.VARIANTS:
        for key in ("b_ph_seq", "k1_seq"):
            assert rel(same["variants"][v][key], plain["variants"][v][key]) <= 1e-12
            assert rel(ones["variants"][v][key], plain["variants"][v][key]) <= 1e-12
    assert (same["kappa_1"], same["kappa_1_stationary"]) == (plain["kappa_1"], plain["kappa_1_stationary"])


def test_the_composite_of_klsoap_estimates_and_its_invalid_cases():
    states, groups_ = made_up_states(3, R=6)
    sums = E.KLSums.from_groups(groups_, 4, states)
    est = E.klsoap_estimates(sums, states)
    again = KC.weighted_composite(est["matrices"], [1.0] * 3, sums.R, sums.b, n_matrices=3)
    assert again["variants"] == {v: dict(x, **E.seq_tok("k1_stationary", None if x["b_ph_seq"] is None else
                                                         est["kappa_1_stationary"] * x["b_ph_seq"]))
                                 for v, x in est["variants"].items()}
    mats = made_up_mats(3)
    assert KC.weighted_composite(mats, [1.0] * 3, 8, 8)["invalid_reason"] == "3 matrices, 72 expected"
    assert KC.weighted_composite(mats, [1.0] * 2, 8, 8, n_matrices=3)["invalid_reason"] == "2 weights for 3 matrices"
    assert KC.weighted_composite(mats, [1.0, math.inf, 1.0], 8, 8, n_matrices=3)["invalid"]
    mixed = [dict(m) for m in mats]
    mixed[1]["step"] += 1
    assert KC.weighted_composite(mixed, [1.0] * 3, 8, 8, n_matrices=3)["invalid_reason"] == \
        "beta1 or step differs across matrices"
    # a signal at or below num / B: no B, and the mark of decision 70
    low = [dict(m, sig=m["num"] / 64 / 2) for m in mats]
    v = KC.weighted_composite(low, [1.0] * 3, 8, 8, n_matrices=3)["variants"]["P"]
    assert v["b_ph_seq"] is None and v["k1_seq"] is None and v["k1_stationary_seq"] is None and v["m"] < 0
    assert v["note"].startswith(E.SIGNAL_NOTE)
    terms = E.alg1_terms("klsoap_h", KC.weighted_composite(low, [1.0] * 3, 8, 8, n_matrices=3))
    tracker = E.Alg1Tracker(E.KLSOAP_KEYS)
    assert all(a["status"] == "no_estimate" for a in tracker.update(terms, 1.0).values())


def test_describe_weights():
    names = [f"blocks.{i}.{k}.weight" for i in range(2) for k in KC.KINDS]
    c = [float(x) for x in range(1, 13)]
    d = KC.describe_weights(names, c)
    assert (d["n"], d["c_min"], d["c_max"], d["c_max_over_min"]) == (12, 1.0, 12.0, 12.0)
    assert d["c_median_by_kind"] == {k: (j + 1 + j + 7) / 2 for j, k in enumerate(KC.KINDS)}
    assert KC.matrix_kind("blocks.11.mlp.fc.weight") == "mlp.fc" and KC.matrix_kind("embed.weight") is None


# ----------------------------------------------------------------------------- 13. the radial terms (sec. 5.3)

def made_up_states(n, R=8, seed=3, shapes=((4, 6), (6, 4), (5, 5))):
    gen = torch.Generator().manual_seed(seed)
    states, groups_ = [], [[] for _ in range(R)]
    for l in range(n):
        rows, cols = shapes[l % len(shapes)]
        q_left = torch.linalg.qr(torch.randn(rows, rows, generator=gen))[0]
        q_right = torch.linalg.qr(torch.randn(cols, cols, generator=gen))[0]
        states.append(dict(Q=[q_left, q_right], exp_avg_sq=torch.rand(rows, cols, generator=gen) * 1e-3 + 1e-6,
                           step=7, eps=1e-8, beta1=0.93))
        for j in range(R):
            groups_[j].append(torch.randn(rows, cols, generator=gen, dtype=torch.float64))
    return states, groups_


def test_radial_terms_in_the_rotated_basis_are_the_direct_ones():
    states, groups_ = made_up_states(3)
    sums = E.KLSums.from_groups(groups_, 4, states)
    gen = torch.Generator().manual_seed(9)
    W = [torch.randn(g.shape, generator=gen) for g in groups_[0]]
    got = KC.radial_terms(sums, states, W)
    est = E.klsoap_estimates(sums, states)
    for l, (r, st, w) in enumerate(zip(got, states, W)):
        q_left, q_right = (q.to(torch.float64) for q in st["Q"])
        hbar = sums.sum_h[l] / sums.R
        d = st["exp_avg_sq"].to(torch.float64).sqrt() + st["eps"]
        w_hat = w.to(torch.float64) / w.to(torch.float64).norm()
        g_bar = q_left @ hbar @ q_right.T  # the original coordinates
        pg_bar = q_left @ (hbar / d) @ q_right.T
        assert rel(r["ip_g"], float((w_hat * g_bar).sum())) <= 1e-12
        assert rel(r["ip_pg"], float((w_hat * pg_bar).sum())) <= 1e-12
        assert r["sig"] == est["matrices"][l]["sig"]
        assert r["ratio"] == r["ip_g"] * r["ip_pg"] / r["sig"]
    with pytest.raises(ValueError, match="no radial direction"):
        KC.radial_terms(sums, states, [torch.zeros_like(W[0])] + W[1:])


# ----------------------------------------------------------------------------- 14. the per-block sums (sec. 5.4)

def rotated(states, groups_):
    return [[st["Q"][0].to(torch.float64).T @ g @ st["Q"][1].to(torch.float64) for st, g in zip(states, grads)]
            for grads in groups_]


@pytest.mark.parametrize("R, n_blocks", [(16, 4), (32, 16)])
def test_block_sums_are_the_whole_and_its_leave_one_out(R, n_blocks):
    states, groups_ = made_up_states(3, R=R)
    b = 8
    # the probe's feed fills it as it fills KLSums (each group divided by its b sequences)
    fed, fed_whole = KC.KLBlockSums(states, R, b, n_blocks), E.KLSums(states, R, b)
    assert P.feed(fed, iter(groups_), k=1, mb_seq=b) == P.feed(fed_whole, iter(groups_), k=1, mb_seq=b) == R
    assert all((x - y).abs().max() <= 1e-12 * y.abs().max() for x, y in zip(fed.merged().sum_h, fed_whole.sum_h))
    blocks = KC.KLBlockSums(states, R, b, n_blocks)
    for grads in groups_:
        blocks.add_group(grads)
    whole = E.KLSums.from_groups(groups_, b, states)
    merged = blocks.merged()
    assert merged.count == merged.R == R and merged.b == b
    for l in range(3):
        assert torch.equal(merged.shift[l], whole.shift[l])
        assert (merged.sum_h[l] - whole.sum_h[l]).abs().max() <= 1e-12 * whole.sum_h[l].abs().max()
        assert (merged.sq_h[l] - whole.sq_h[l]).abs().max() <= 1e-12 * whole.sq_h[l].abs().max()
    a, w = E.klsoap_estimates(merged, states), E.klsoap_estimates(whole, states)
    for ma, mw in zip(a["matrices"], w["matrices"]):
        assert all(rel(ma[k], mw[k]) <= 1e-12 for k in ("num", "sig", "num_I", "sig_I", "num_E", "sig_E"))
    h = rotated(states, groups_)
    per = R // n_blocks
    for k in (0, n_blocks // 2, n_blocks - 1):
        out = blocks.leave_out(k)
        keep = [j for j in range(R) if j // per != k]
        assert out.R == out.count == R - per and out.b == b
        for l in range(3):
            s0 = h[0][l]  # the same shift: the first group of all
            sum_h = sum(h[j][l] for j in keep)
            sq_h = sum((h[j][l] - s0) ** 2 for j in keep)
            assert torch.equal(out.shift[l], merged.shift[l])
            assert (out.sum_h[l] - sum_h).abs().max() <= 1e-12 * sum_h.abs().max()
            assert (out.sq_h[l] - sq_h).abs().max() <= 1e-12 * sq_h.abs().max()
        # a KLSums of the same groups has another shift: the estimates agree
        other = E.klsoap_estimates(E.KLSums.from_groups([groups_[j] for j in keep], b, states), states)
        mine = E.klsoap_estimates(out, states)
        for mo, mm in zip(other["matrices"], mine["matrices"]):
            assert all(rel(mm[x], mo[x]) <= 1e-10 for x in ("num", "sig", "num_I", "sig_I", "num_E", "sig_E"))


def test_block_sums_refuse():
    states, groups_ = made_up_states(2, R=6)
    with pytest.raises(ValueError, match="do not make 4 equal blocks"):
        KC.KLBlockSums(states, 6, 8, 4)
    blocks = KC.KLBlockSums(states, 6, 8, 3)
    blocks.add_group(groups_[0])
    with pytest.raises(ValueError, match="1 of R = 6 groups"):
        blocks.merged()
    for g in groups_[1:]:
        blocks.add_group(g)
    with pytest.raises(ValueError, match="more than R"):
        blocks.add_group(groups_[0])
    with pytest.raises(ValueError, match="block 3 of 3"):
        blocks.leave_out(3)


# ----------------------------------------------------------------------------- 16. the val loss at the save steps

class ValModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, inputs, targets):
        self.calls += 1
        return torch.tensor(float(inputs.numel()) * 3.5)

    def eval(self):
        pass

    def train(self):
        pass


def test_the_save_steps_get_a_val_loss(tmp_path):
    B, K = 2097152, 813
    save = tuple(HP.save_steps(K))
    cfg = S.Config(B, K, I, S.DEFAULT_RECORD_TOKENS, True, str(tmp_path / "out"), save, str(tmp_path / "saves"))
    eval_steps = S.eval_steps(B, K, I)
    rec = S.Recorder(cfg, [], B, K, {}, eval_steps, [], print_to([]))
    val_steps = sorted(set(eval_steps) | set(save))
    src = between(COPY, "        # --------------- VALIDATION SECTION -----------------\n", "        if step in save_steps:\n")
    ns = dict(val_steps=val_steps, train_steps=K, dist=FAKE_DIST, time=time, model=ValModel(), torch=torch,
              val_inputs=torch.zeros(4, 3), val_targets=torch.zeros(4, 3), mbs=2, val_tokens=12, print0=print_to([]),
              rec=rec, training_time=0, last_val_step=0, t0=time.perf_counter())
    for step in range(K + 1):
        ns["step"] = step
        exec(src, ns)
    rec.finish()
    rows = [json.loads(x) for x in (tmp_path / "out" / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if r["kind"] == "eval"] == val_steps
    assert set(save) <= {r["step"] for r in rows} and all(r["val_loss"] == 3.5 for r in rows)
    assert not set(save) <= set(eval_steps)  # the save steps are not all eval steps: they were added


# ----------------------------------------------------------------------------- 17. the closed quantities

# Spec 12-1 revision 2 (b): the allow-lists of the open outputs, written here. A dict admits exactly its keys (one ending
# in "?" may be missing), Each(pattern, form) a dict of keys matching pattern, [form] a list, OneOf(...) any of its
# forms, a set one of its strings, None the value None, a type or a tuple of types an instance (bool only where named).

class Each:
    def __init__(self, keys, form):
        self.keys, self.form = keys, form


class OneOf:
    def __init__(self, *forms):
        self.forms = forms


def misfits(x, form, at="$"):
    """Where x departs from form ([] if nowhere)."""
    if isinstance(form, OneOf):
        return [] if any(not misfits(x, f, at) for f in form.forms) else [f"{at}: {x!r:.60} fits no form"]
    if isinstance(form, Each):
        if not isinstance(x, dict):
            return [f"{at}: not a dict"]
        return [p for k, v in x.items() for p in (misfits(v, form.form, f"{at}.{k}") if re.fullmatch(form.keys, k)
                                                   else [f"{at}: key {k!r} not allowed"])]
    if isinstance(form, dict):
        if not isinstance(x, dict):
            return [f"{at}: not a dict"]
        keys = {k.rstrip("?"): k for k in form}
        out = [f"{at}: key {k!r} not allowed" for k in x if k not in keys]
        out += [f"{at}: key {k!r} missing" for k, full in keys.items() if k == full and k not in x]
        return out + [p for k, v in x.items() if k in keys for p in misfits(v, form[keys[k]], f"{at}.{k}")]
    if isinstance(form, list):
        if not isinstance(x, list):
            return [f"{at}: not a list"]
        return [p for i, v in enumerate(x) for p in misfits(v, form[0], f"{at}[{i}]")]
    if isinstance(form, (set, frozenset)):
        return [] if isinstance(x, str) and x in form else [f"{at}: {x!r:.60} not one of {sorted(form)}"]
    if form is None:
        return [] if x is None else [f"{at}: {x!r:.60} is not None"]
    types = form if isinstance(form, tuple) else (form,)
    if isinstance(x, bool) and bool not in types:
        return [f"{at}: a bool"]
    return [] if isinstance(x, types) else [f"{at}: {type(x).__name__}, not {'/'.join(t.__name__ for t in types)}"]


NUM = (int, float)
MEMORY = OneOf(None, dict(allocated=int, max_allocated=int))
DET = dict(enabled=bool, warn_only=bool)
DETERMINISM = dict(mode={"keep", "off_during_cbs"}, before=DET, during=DET, after=DET)
W_FROB = OneOf(None, [float])
POINT = {"ok", "invalid", "error"}  # the probe's and the microbatch record's: not of the estimates' values
OPEN_EVENTS = {
    "radius": dict(kind={"radius"}, step=int, when=str, names=[str], shapes=[[int]], w_frob=[float]),
    "probe_step": {"kind": {"probe_step"}, "step": int, "m": int, "block": int, "gpu_memory_before": MEMORY,
                   "determinism?": DETERMINISM, "status": POINT, "first_call?": OneOf(None, bool), "error?": str,
                   "gpu_memory_after": MEMORY, "w_frob": W_FROB, "w_frob_error?": str, "seconds": float},
    "train_batch": {"kind": {"train_batch"}, "step": int, "m": int, "collector_error?": str, "sha256?": str,
                    "tokens?": int, "data_position?": dict(shard=int, file=str, pos=int), "error?": str,
                    "seconds": float},
    "train_step": {"kind": {"train_step"}, "step": int, "m": int, "gpu_memory_before": MEMORY,
                   "determinism?": DETERMINISM, "status": POINT, "error?": str, "sync_seconds": float,
                   "gpu_memory_after": MEMORY, "w_frob": W_FROB, "w_frob_error?": str, "seconds": float},
    "unorm_step": dict(kind={"unorm_step"}, step=int, status={"ok", "invalid"}, seconds=float),
    # revision 2 (a) and 8: open_status only, and no seconds
    "composite_step": dict(kind={"composite_step"}, step=int, source={"probe", "train"},
                           status={"done", "invalid", "error"}),
    "save_min": dict(kind={"save_min"}, step=int, path=str, bytes=int, sha256=str, seconds=float),
}
CONFIG = dict(setting=str, probe={"off", "grid", "steps"}, train_cbs={"off", "grid", "steps"}, cbs_steps=[int],
              determinism={"keep", "off_during_cbs"}, save={"min", "full", "both"})
OPEN_SUMMARY = dict(
    finished=bool, config=CONFIG,
    **{f"{name}_{what}": str for name in ("copy", "common", "cbs", "table", "composite") for what in ("file", "sha256")},
    batch_tokens=int, train_steps=int,
    reserved=dict(shards=[dict(index=int, file=str, tokens=int)], first_index=int, n_blocks=int, seqs=int, seq_len=int),
    points={"probe?": [[int]], "train?": [[int]]}, unorm_points=[int], save_steps=[int],
    counts=dict(cbs_probe=Each("ok|invalid", int), cbs_train=Each("ok|invalid", int),
                cbs_unorm=Each("ok|invalid", int), cbs_composite=Each("done|invalid|error", int)),
    probe_seconds_median=OneOf(None, float), probe_seconds_first=OneOf(None, float),
    train_seconds_median=OneOf(None, float), gpu_memory_max=OneOf(None, int), w_frob_rel_diff_max=OneOf(None, float),
    saves=[dict(step=int, type={"full", "min"}, path=str, bytes=int, sha256=str, seconds=float)], errors=[str],
    torch=str, hostname=str, start_time=str, end_time=str)
OPEN_HPARAMS = dict(
    setting=str, batch_tokens=int, row={k: OneOf(None, NUM) for k in HP.Hparams._fields}, table_file=str,
    table_sha256=str, cbs_file=str, cbs_sha256=str, composite_file=str, composite_sha256=str, klsoaph_config=CONFIG,
    groups=Each(r"adamw0_g[012]|klsoaph[1-4]_g0",
                {k: OneOf(None, NUM, [NUM]) for k in ("lr", "initial_lr", "weight_decay", "betas", "eps", "beta1",
                                                      "beta2", "shampoo_beta", "precondition_frequency",
                                                      "cooldown_frac")}))
OPEN_LOG = re.compile(r"klsoaph_cbs: (points: probe \d+, train \d+, unorm \d+; reserved shards \d+\.\.\d+, \d+ blocks"
                      r"|probe step \d+ m \d+ block \d+ (ok|invalid|error) \d+\.\d{3}s"
                      r"|train step \d+ m \d+ (ok|invalid|error) \d+\.\d{3}s"
                      r"|composite (probe|train) step \d+ (done|invalid|error)"
                      r"|save_min step \d+ \d+\.\d{3}s"
                      r"|wrote .+"
                      r"|cbs_summary\.json not written at exit: .+)")
OPEN_STATUSES = {"ok", "done", "invalid", "error"}

# One marker per closed quantity: 0.<ten digits> ending in 5, so that its first nine digits survive a change of the last
# place; the nine digits are searched for. u_norm is p_norm / the marker of c_l, and its own values are searched for.
MARKS = dict(num=0.1029384755, sig=0.2817364505, c=0.3692581475, main_num=0.4826159375, main_sig=0.5938271645,
             main_b=0.6172839505, main_k1=0.7051627385, ip_g=0.8264019735, ip_pg=0.9375108465, alg1_N=0.1483726955,
             alg1_M=0.2594837065, sqsum=0.3605948175)
MARKED_IN = dict(num=("cbs_probe", "cbs_train"), sig=("cbs_probe", "cbs_train"), c=("cbs_unorm", "cbs_composite"),
                 main_num=("cbs_composite",), main_sig=("cbs_composite",), main_b=("cbs_composite",),
                 main_k1=("cbs_composite",), ip_g=("cbs_probe", "cbs_train"), ip_pg=("cbs_probe", "cbs_train"),
                 alg1_N=("cbs_composite",), alg1_M=("cbs_composite",), sqsum=("metrics",))


def digits(mark):
    return repr(mark)[2:11]


def test_closed_quantities_appear_only_in_the_closed_files(small_data, tmp_path, monkeypatch, capsys):
    assert all(len(repr(v)) == 12 and repr(v).endswith("5") for v in MARKS.values())
    assert all(digits(a) not in repr(b) for a, b in itertools.permutations(MARKS.values(), 2))
    estimates, collect, composite = E.klsoap_estimates, C.UNORM.collect, KC.weighted_composite
    radial, update = KC.radial_terms, E.Alg1Tracker.update

    def marked_estimates(sums, states, names=None, timer=None):
        out = estimates(sums, states, names=names)
        for m in out["matrices"]:
            m.update(num=MARKS["num"], sig=MARKS["sig"])
        return out

    def marked_collect():  # c_l = p_norm / u_norm is the marker
        got, problems = collect()
        return [(n, p, p / MARKS["c"]) for n, p, _ in got], problems

    def marked_composite(mats, weights, R, b, **kw):  # the signal term m > 0 at step 1 (ok), < 0 at step 3
        out = composite(mats, weights, R, b, **kw)
        if "variants" in out:
            out["variants"]["P"].update(num=MARKS["main_num"], sig=MARKS["main_sig"], b_ph_seq=MARKS["main_b"],
                                        k1_seq=MARKS["main_k1"], m=0.5 if out["K"] == 1 else -0.5)
        return out

    def marked_radial(sums, states, weights_W):
        out = radial(sums, states, weights_W)
        for r in out:
            r.update(ip_g=MARKS["ip_g"], ip_pg=MARKS["ip_pg"])
        return out

    def marked_update(self, terms, lr_mult, invalid=None):
        out = update(self, terms, lr_mult, invalid=invalid)
        for a in out.values():
            a.update(N=MARKS["alg1_N"], M=MARKS["alg1_M"])
        return out

    def marked_sqsum(self):
        return {name: torch.tensor(MARKS["sqsum"], dtype=torch.float64) for name, _ in self.groups}
    monkeypatch.setattr(E, "klsoap_estimates", marked_estimates)
    monkeypatch.setattr(C.UNORM, "collect", marked_collect)
    monkeypatch.setattr(KC, "weighted_composite", marked_composite)
    monkeypatch.setattr(KC, "radial_terms", marked_radial)
    monkeypatch.setattr(E.Alg1Tracker, "update", marked_update)
    monkeypatch.setattr(S.Recorder, "_sqsum", marked_sqsum)
    kcfg = config(probe="steps", train_cbs="steps", steps=(1, 3), setting="rec19", save="both")
    run = run_training(tmp_path, COPY, kcfg, K=4, save_at=(2,), hparams_json=True)
    out = tmp_path / "out"
    printed = capsys.readouterr()
    closed = {name: (out / f"{name}.jsonl").read_text()
              for name in ("cbs_probe", "cbs_train", "cbs_unorm", "cbs_composite", "metrics")}
    opened = {name: (out / name).read_text() for name in ("cbs_events.jsonl", "cbs_summary.json", "hparams.json",
                                                          "summary.json")}
    opened.update(log="\n".join(run.lines), console=printed.out + printed.err)
    # the allow-lists
    ev = events(tmp_path)
    assert {r["kind"] for r in ev} == set(OPEN_EVENTS)
    for r in ev:
        assert misfits(r, OPEN_EVENTS[r["kind"]]) == [], r
    summary = json.loads(opened["cbs_summary.json"])
    assert misfits(summary, OPEN_SUMMARY) == []
    assert misfits(json.loads(opened["hparams.json"]), OPEN_HPARAMS) == []
    lines = [x for text in (opened["log"], opened["console"]) for x in text.splitlines() if "klsoaph_cbs" in x]
    assert lines and all(OPEN_LOG.fullmatch(x) for x in lines), lines
    assert lines[-1] == f"klsoaph_cbs: wrote {out}"
    # the statuses: the composite's are open_status (the closed rows keep ok and no_estimate)
    assert [(r["step"], r["source"], r["status"]) for r in jsonl(tmp_path, "cbs_composite")] == [
        (1, "probe", "ok"), (1, "train", "ok"), (3, "probe", "no_estimate"), (3, "train", "no_estimate")]
    shown = [r["status"] for r in ev if r["kind"] == "composite_step"]
    shown += [x.split()[-1] for x in lines if x.startswith("klsoaph_cbs: composite ")]
    assert shown == ["done"] * 8 and summary["counts"]["cbs_composite"] == {"done": 4}
    assert {r["status"] for r in ev if "status" in r} | {s for c in summary["counts"].values() for s in c} \
        <= OPEN_STATUSES
    # the markers: in their closed files, nowhere in the open outputs
    for key, mark in MARKS.items():
        for name in MARKED_IN[key]:
            assert digits(mark) in closed[name], (key, name)
        for name, text in opened.items():
            assert digits(mark) not in text, (key, name)
    unorm = jsonl(tmp_path, "cbs_unorm")
    assert [r["step"] for r in unorm] == [1, 2, 3]
    assert all(abs(x["c"] - MARKS["c"]) <= 2e-16 for r in unorm for x in r["matrices"])
    u_text = {json.dumps(x["u_norm"]) for r in unorm for x in r["matrices"]}
    assert len(u_text) >= 72 and all(len(u) >= 12 for u in u_text)
    for u in u_text:
        assert u in closed["cbs_unorm"] and not any(u in text for text in opened.values()), u


# ----------------------------------------------------------------------------- 18. the clock around a save (D11)

def test_a_save_moves_t0_by_its_seconds():
    src = between(COPY, "        if step in save_steps:\n", "\n        if step == train_steps:")
    calls = []

    def slow_save(step, rec):
        calls.append(("save", step, rec))
        time.sleep(0.3)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: calls.append("sync")))
    t0 = time.perf_counter()
    ns = dict(step=7, save_steps={7}, torch=fake_torch, time=time, hooks=SimpleNamespace(save=slow_save), rec="rec",
              t0=t0)
    before = time.perf_counter()
    exec(src, ns)
    took = time.perf_counter() - before
    assert calls == ["sync", ("save", 7, "rec"), "sync"]
    assert 0.3 <= ns["t0"] - t0 <= took  # the clock skips the save
    ns.update(step=8, t0=t0)
    exec(src, ns)
    assert ns["t0"] == t0 and len(calls) == 3  # not a save step: nothing happens


# ----------------------------------------------------------------------------- 19. the settings (sec. 6.1)

def test_settings():
    assert C.load_config(dict(KLSOAPH_SETTING="dang")) == C.Config("dang", "off", "off", (), "keep", "min")
    got = C.load_config(dict(KLSOAPH_SETTING="rec19", KLSOAPH_PROBE="steps", KLSOAPH_TRAIN_CBS="grid",
                             KLSOAPH_CBS_STEPS="5,17,400", KLSOAPH_CBS_DETERMINISM="off_during_cbs",
                             KLSOAPH_SAVE="both", SWEEP_SAVE_STEPS="10", SWEEP_ANYTHING="x", KL_SOAP_SEED="3"))
    assert got == C.Config("rec19", "steps", "grid", (5, 17, 400), "off_during_cbs", "both")
    bad = [
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_PROBES="grid"), "unknown variables"),
        ({}, "KLSOAPH_SETTING is required"), (dict(KLSOAPH_SETTING=""), "KLSOAPH_SETTING is required"),
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_PROBE="on"), "KLSOAPH_PROBE must be one of"),
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_TRAIN_CBS="all"), "KLSOAPH_TRAIN_CBS must be one of"),
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_PROBE="grid", KLSOAPH_CBS_STEPS="3"), "no mode is steps"),
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_TRAIN_CBS="steps"), "KLSOAPH_CBS_STEPS is required"),
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_CBS_DETERMINISM="off"), "KLSOAPH_CBS_DETERMINISM must be one of"),
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_SAVE="min"), "SWEEP_SAVE_STEPS is not"),
        (dict(KLSOAPH_SETTING="dang", KLSOAPH_SAVE="all", SWEEP_SAVE_STEPS="5"), "KLSOAPH_SAVE must be one of"),
    ]
    for env, message in bad:
        with pytest.raises(SystemExit, match=message):
            C.load_config(env)


def test_sweep_settings_are_track3_sweep_commons(tmp_path):
    env = dict(SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_OUT=str(tmp_path / "new"),
               KLSOAPH_SETTING="dang", KLSOAPH_PROBE="grid", KLSOAPH_ANY="x")
    cfg = S.load_config(env, argv=["code"])  # KLSOAPH_* are not SWEEP_*: not read there
    assert (cfg.batch_tokens, cfg.train_steps, cfg.eval_tokens) == (B1, 3250, 65_536_000)
    with pytest.raises(SystemExit, match="unknown variables"):
        S.load_config(dict(env, SWEEP_PROBE="grid"), argv=["code"])


def test_config_line():
    line = C.config_line(C.Config("dang", "grid", "off", (), "keep", "min"))
    assert line.startswith("klsoaph_config: ") and "val_loss" not in line
    got = json.loads(line.split(": ", 1)[1])
    assert got["config"] == dict(setting="dang", probe="grid", train_cbs="off", cbs_steps=[], determinism="keep",
                                 save="min")
    assert got["cbs_sha256"] == S.sha256_file(REPO / "scripts" / "track3_sweep19_cbs.py")
    assert got["table_sha256"] == S.sha256_file(REPO / "scripts" / "track3_klsoap_hparams.py")
    assert got["composite_sha256"] == S.sha256_file(REPO / "scripts" / "track3_klsoap_composite.py")
    assert (got["reserved_shards"], got["expected_train_shards"]) == (8, 103)


def test_hooks_never_raise(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, row_of("dang", B1))
    hooks = hooks_for(tmp_path, model, optimizers, config(probe="steps", train_cbs="steps", steps=(2, 3)), B1, 10)

    def boom(*a, **kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(P, "probe_data", boom)
    hooks.before_step(2)  # the probe's data fails: recorded, not raised
    x, y = next(batches(1))
    monkeypatch.setattr(E, "GroupCollector", boom)
    hooks.begin_microbatches(2, 4, x, y)
    hooks.before_opt_step(2)
    hooks.after_opt_step(2)
    hooks.finish()
    ev = events(tmp_path)
    assert [(r["kind"], r["step"], r.get("status")) for r in ev[1:]] == [
        ("probe_step", 2, "error"), ("train_batch", 2, None), ("train_step", 2, "invalid"), ("unorm_step", 2, "invalid"),
        ("composite_step", 2, "invalid"), ("composite_step", 2, "invalid")]
    assert ev[1]["error"] == "RuntimeError: boom" and ev[2]["collector_error"] == "collector: RuntimeError: boom"
    train, = jsonl(tmp_path, "cbs_train")
    assert train["status"] == "invalid" and train["reason"] == "collector: RuntimeError: boom"
    composite = jsonl(tmp_path, "cbs_composite")
    assert [r["reason"] for r in composite] == ["probe: RuntimeError: boom", "collector: RuntimeError: boom"]
    assert all(a["status"] == "no_estimate" for r in composite for a in r["alg1"].values())


class FailsAfterBackward:
    """The model as the probe sees it: microbatch `at` (from 1) raises right after its backward, so p.grad holds that
    microbatch's gradient when the exception leaves probe_grads."""

    def __init__(self, model, at):
        self.model, self.at, self.calls = model, at, 0

    def named_parameters(self):
        return self.model.named_parameters()

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)

    def __call__(self, inputs, targets):
        loss = self.model(inputs, targets)
        self.calls += 1
        if self.calls == self.at:
            loss.backward()
            raise RuntimeError(f"microbatch {self.at} fails after its backward")
        return loss


def test_a_probe_failing_part_way_leaves_no_grad_and_the_training_is_19s(small_data, tmp_path, monkeypatch):
    """Spec 12-1 revision 2 (c)(i): probe_grads raises in the third of four microbatches."""
    probe_grads, made = P.probe_grads, []

    def failing(model, *a, **kw):
        made.append(FailsAfterBackward(model, 3))
        return probe_grads(made[-1], *a, **kw)
    monkeypatch.setattr(P, "probe_grads", failing)
    steps = (1, 3, 4)
    orig = run_training(tmp_path / "orig", ORIG)
    on = run_training(tmp_path / "on", COPY, config(probe="steps", train_cbs="steps", steps=steps, setting="rec19"))
    assert all(torch.equal(a, b) for a, b in zip(orig.params, on.params)) and same_state(orig.state, on.state)
    assert torch.equal(orig.rng, on.rng)
    assert [f.calls for f in made] == [3] * 3
    assert on.spy.held == [(s, []) for s in range(6)]  # every p.grad None after each before_step, failed probes too
    reason = "probe: RuntimeError: microbatch 3 fails after its backward"
    probe = jsonl(tmp_path / "on", "cbs_probe")
    assert [(r["step"], r["status"], r["reason"]) for r in probe] == [(s, "invalid", reason) for s in steps]
    assert all("matrices" not in r for r in probe)
    composite = jsonl(tmp_path / "on", "cbs_composite")
    assert [(r["step"], r["source"]) for r in composite] == [(s, src) for s in steps for src in ("probe", "train")]
    for r in composite:
        if r["source"] == "probe":
            assert (r["status"], r["reason"]) == ("invalid", reason)
        else:
            assert r["status"] in ("ok", "no_estimate") and r["reason"] is None
    ev = events(tmp_path / "on")
    assert [r["status"] for r in ev if r["kind"] == "probe_step"] == ["invalid"] * 3
    assert [(r["source"], r["status"]) for r in ev if r["kind"] == "composite_step"] == [
        ("probe", "invalid"), ("train", "done")] * 3


def test_memory_and_alg1_exceptions_are_recorded_and_the_training_is_19s(small_data, tmp_path, monkeypatch):
    """Spec 12-1 revision 2 (c)(ii): _gpu_memory and the Algorithm 1 update raise at every call."""
    def boom(*a, **kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(C, "_gpu_memory", boom)
    monkeypatch.setattr(E.Alg1Tracker, "update", boom)
    steps = (1, 3)
    orig = run_training(tmp_path / "orig", ORIG)
    kcfg = config(probe="steps", train_cbs="steps", steps=steps, setting="rec19", save="both")
    on = run_training(tmp_path / "on", COPY, kcfg, save_at=(2,))
    assert all(torch.equal(a, b) for a, b in zip(orig.params, on.params)) and same_state(orig.state, on.state)
    assert torch.equal(orig.rng, on.rng)
    composite = jsonl(tmp_path / "on", "cbs_composite")
    assert [(r["step"], r["source"], r["status"], r["reason"], r["alg1"], r["error"]) for r in composite] == [
        (s, src, "error", None, None, "alg1: RuntimeError: boom") for s in steps for src in ("probe", "train")]
    assert all("main" in r for r in composite)  # the composite itself was made
    ev = events(tmp_path / "on")
    points = [r for r in ev if r["kind"] in ("probe_step", "train_step")]
    assert [(r["kind"], r["step"], r["status"], r["gpu_memory_before"], r["gpu_memory_after"]) for r in points] == [
        (kind, s, "ok", None, None) for s in steps for kind in ("probe_step", "train_step")]
    assert [r["status"] for r in ev if r["kind"] == "composite_step"] == ["error"] * 4
    summary = json.loads((tmp_path / "on" / "out" / "cbs_summary.json").read_text())
    assert summary["counts"]["cbs_composite"] == {"error": 4} and summary["gpu_memory_max"] is None
    assert summary["finished"] and summary["errors"] == [
        text for s in steps for text in (
            f"probe_step step {s}: gpu_memory_before: RuntimeError: boom",
            f"probe_step step {s}: gpu_memory_after: RuntimeError: boom",
            f"train_step step {s}: gpu_memory_before: RuntimeError: boom",
            f"train_step step {s}: gpu_memory_after: RuntimeError: boom",
            f"composite probe step {s}: alg1: RuntimeError: boom",
            f"composite train step {s}: alg1: RuntimeError: boom")]


# ----------------------------------------------------------------------------- 20. the deterministic switch

@pytest.fixture
def deterministic():
    before = C.det_state()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(before["enabled"], warn_only=before["warn_only"])


class FakeCollector:
    def __init__(self, *a, **kw):
        self.klsoap_states, self.empty_state, self.sums, self.seconds = kw["klsoap_states"], False, "sums", 0.0
        self.B, self.R, self.b = 128, 2, 64

    def check_complete(self):
        return None

    def after_microbatch(self, i):
        pass


@pytest.mark.parametrize("mode, inside", [("off_during_cbs", False), ("keep", True)])
def test_determinism_switch(tmp_path, monkeypatch, deterministic, mode, inside):
    seen = []
    state = dict(Q=[torch.eye(2), torch.eye(2)], exp_avg_sq=torch.ones(2, 2), step=4, eps=1e-8, beta1=0.9)

    def note(*a, **kw):
        seen.append(torch.are_deterministic_algorithms_enabled())
        return dict(invalid_reason=None, matrices=[], K=5)
    monkeypatch.setattr(P, "probe_data", lambda *a, **kw: dict(block=dict(index=0), error=None, seconds=0.0,
                                                               inputs=None, targets=None))
    monkeypatch.setattr(C.Hooks, "_state_copies", lambda self: [state] * 72)
    monkeypatch.setattr(E, "KLSums", lambda *a: None)
    monkeypatch.setattr(P, "probe_grads", lambda *a, **kw: (g for g in ()))  # a generator: it is close()d
    monkeypatch.setattr(P, "feed", lambda *a, **kw: 0)
    monkeypatch.setattr(E, "GroupCollector", FakeCollector)
    monkeypatch.setattr(E, "klsoap_estimates", note)
    monkeypatch.setattr(KC, "radial_terms", lambda *a: [])
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, row_of("dang", B1))
    x, y = next(batches(1))
    hooks = hooks_for(tmp_path, model, optimizers, config(probe="steps", train_cbs="steps", steps=(2,), det=mode),
                      B1, 10)
    hooks.before_step(2)
    assert C.det_state() == dict(enabled=True, warn_only=True)
    hooks.begin_microbatches(2, 2, x, y)
    hooks.before_opt_step(2)
    assert C.det_state() == dict(enabled=True, warn_only=True)
    C.UNORM.collect()
    hooks.finish()
    rows = [r for r in events(tmp_path) if r["kind"] in ("probe_step", "train_step")]
    assert len(rows) == 2
    for r in rows:
        assert r["determinism"] == dict(mode=mode, before=dict(enabled=True, warn_only=True),
                                        during=dict(enabled=inside, warn_only=inside),
                                        after=dict(enabled=True, warn_only=True))
    assert seen == [inside] * 2  # the probe, the record of the microbatches


def test_determinism_switch_restores_after_an_exception_and_does_nothing_when_off():
    before = C.det_state()
    try:
        torch.use_deterministic_algorithms(True)  # warn_only False
        row = {}
        with pytest.raises(RuntimeError):
            with C.cbs_determinism("off_during_cbs", row):
                assert not torch.are_deterministic_algorithms_enabled()
                raise RuntimeError("inside")
        assert C.det_state() == dict(enabled=True, warn_only=False) == row["determinism"]["after"]
        torch.use_deterministic_algorithms(False)
        row = {}
        with C.cbs_determinism("off_during_cbs", row):
            pass
        assert row["determinism"]["during"] == row["determinism"]["after"] == dict(enabled=False, warn_only=False)
    finally:
        torch.use_deterministic_algorithms(before["enabled"], warn_only=before["warn_only"])


# ----------------------------------------------------------------------------- 21. files that must not change

SHA = {  # sec. 1.3 and sec. 2, at 456a475
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "third_party/modded_nanogpt/track3_12_muonw.py": "feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e",
    "third_party/modded_nanogpt/track3_19_klsoap_h.py":
        "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08",
    "third_party/modded_nanogpt/track3_36_muon.py": "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec",
    "third_party/modded_nanogpt/track3_37_muonh.py": "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403",
    "third_party/modded_nanogpt/cached_fineweb10B.py":
        "adcc9f7d81ed1ac115a66d08d94d8d3e5c7425cabaf856da1f1fb106af87d09b",
    "third_party/modded_nanogpt/LICENSE": "8c8d17398ecce3dd3fcb1bb77b5d268a427f8250f364ac655c9b38df5b693f6b",
}


@pytest.mark.parametrize("path", sorted(SHA))
def test_sha256_unchanged(path):
    assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == SHA[path]


def imports_of(path):
    tree = ast.parse(Path(path).read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    return names | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}


def test_the_modules_import_no_training_code():
    assert imports_of(REPO / "scripts" / "track3_sweep19_cbs.py") <= {
        "atexit", "contextlib", "hashlib", "json", "math", "os", "re", "socket", "statistics", "sys", "time",
        "collections", "pathlib", "typing", "torch", "torch.distributed", "track3_cbs_estimators", "track3_cbs_probe",
        "track3_sweep_common", "track3_klsoap_composite", "signal"}
    assert imports_of(REPO / "scripts" / "track3_klsoap_composite.py") <= {
        "math", "statistics", "torch", "track3_cbs_estimators"}
    assert imports_of(REPO / "scripts" / "track3_klsoap_hparams.py") <= {"typing"}
