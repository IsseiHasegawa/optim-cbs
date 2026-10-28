"""Spec 11-1 sec. 9 (exp03 stream M, MuonH): the extraction of #37, the settings table, the training copy's difference
from #37, its optimizers, lr schedule and eval steps, the points of the in-training estimates, the reserved shards, the
training batch's SHA-256, a few training steps of #37's code with and without the hooks (bit for bit), the clock
around a save, the MUONH_* settings, the NS record alone, the radius of the matrices, the deterministic switch and the
SHA-256 of the files that must not change. CPU only, no GPU, no network.

The parts of #37 and of the copy run here are taken from the files themselves. Three changes are made to them, in the
tests only: torch.distributed is a stand-in at world size 1, the @torch.compile line above muon_update is dropped
(Inductor's C++ compile fails on this Mac's CPU), and the loader's device "cuda" and pin_memory are replaced for the
CPU."""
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
import extract_track3_code as X  # noqa: E402
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_log  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_tuned_hparams as HP8  # noqa: E402

ORIG = REPO / "third_party" / "modded_nanogpt" / "track3_37_muonh.py"
COPY = REPO / "scripts" / "track3_sweep37_tuned.py"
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


# ----------------------------------------------------------------------------- 1. the extraction (sec. 3)

SHA_37 = "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403"
PATH_37 = ("records/track_3_optimization/results/20260611_muonh_tuned_aux_3250/"
           "train_gpt_simple_muonh_tuned_aux_3250.py")
SUMS_BEFORE = [  # SHA256SUMS at 5966575
    "feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e  third_party/modded_nanogpt/track3_12_muonw.py",
    "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08  third_party/modded_nanogpt/track3_19_klsoap_h.py",
    "adcc9f7d81ed1ac115a66d08d94d8d3e5c7425cabaf856da1f1fb106af87d09b  third_party/modded_nanogpt/cached_fineweb10B.py",
    "8c8d17398ecce3dd3fcb1bb77b5d268a427f8250f364ac655c9b38df5b693f6b  third_party/modded_nanogpt/LICENSE",
    "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec  third_party/modded_nanogpt/track3_36_muon.py",
]
SOURCE_BEFORE = (4694, "e4db0cd6c2c1b85c1a0043ac3ea4cf8beaac8070501218730ce34009ef695c3f")  # bytes, SHA-256 at 5966575


def test_37_is_taken_unchanged_and_appended():
    out = REPO / "third_party" / "modded_nanogpt"
    data = (out / "track3_37_muonh.py").read_bytes()
    assert len(data.splitlines(keepends=True)) == 410 and data.endswith(b"\n") and X.sha256(data) == SHA_37
    assert X.CODE_37 == ("track3_37_muonh.py", PATH_37, 410, SHA_37)
    assert X.LOG_CODE_37 == (411, "f612c7c32a219c95c2cf52d3d1d6bb9f063392257c96ed3010481d711c622681")
    assert X.LOG_CODE_37[1] == X.sha256(data + b"\n")
    lines = (out / "SHA256SUMS").read_text().splitlines()
    assert lines[:-1] == SUMS_BEFORE and lines[-1] == f"{SHA_37}  third_party/modded_nanogpt/track3_37_muonh.py"
    source = (out / "SOURCE.md").read_bytes()
    n, digest = SOURCE_BEFORE
    assert hashlib.sha256(source[:n]).hexdigest() == digest
    added = source[n:].decode()
    assert added.startswith("\n## track3_37_muonh.py\n\nAdded by `scripts/extract_track3_code.py --add-37`")
    assert f"`{X.COMMIT}:{PATH_37}`" in added and f"`{SHA_37}` ({len(data)} bytes)" in added
    assert "not one character was changed" in added and "lines: whole file (410 lines)" in added
    assert added.count("(SHA-256 of the whole log: `") == 10 and added.endswith(")\n")


CODE_SYN = b'"""train_gpt_simple_muonh.py"""\nprint("x")\n'


def fake_log(code):
    """A log as the code writes it: print0(code) adds one newline to the file's bytes."""
    return (code + b"\n" + b"=" * 100 + b"\n" + b"Running PyTorch 2.11.0+cu130\n" + b"=" * 100 + b"\n"
            + b"step:0/3250 val_loss:10.82584 train_time:0.000s step_avg:nanms\n")


def fake_37_repo(tmp, monkeypatch, logs=10, bad_log=None, extra=None):
    """A repository shaped like modded-nanogpt for --add-37: the code and its logs in one folder at HEAD; the
    module's commit, line counts and SHA-256 are pointed at it."""
    repo = tmp / "mng"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    path = repo / PATH_37
    path.parent.mkdir(parents=True)
    path.write_bytes(CODE_SYN)
    for k in range(logs):
        code = CODE_SYN + (b"# changed\n" if k == bad_log else b"")
        (path.parent / f"{k:02d}.txt").write_bytes(fake_log(code))
    if extra:
        (path.parent / extra).write_bytes(b"x\n")
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "head"], check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(X, "COMMIT", head)
    monkeypatch.setattr(X, "CODE_37", (X.CODE_37[0], PATH_37, 2, X.sha256(CODE_SYN)))
    monkeypatch.setattr(X, "LOG_CODE_37", (3, X.sha256(CODE_SYN + b"\n")))
    return repo


def test_collect_37_takes_the_file_and_checks_the_logs(tmp_path, monkeypatch):
    repo = fake_37_repo(tmp_path, monkeypatch)
    data, src = X.collect_37(repo)
    assert data == CODE_SYN and src["path"] == PATH_37
    assert [Path(p).name for p, _ in src["logs"]] == [f"{k:02d}.txt" for k in range(10)]


@pytest.mark.parametrize("case, message", [
    ("sha", "SHA-256 .* expected"), ("lines", "2 lines, 3 expected"), ("log", r"\(03.txt\)"),
    ("nine", "10 entries"), ("eleven", "12 entries"), ("extra", "12 entries"), ("head", "HEAD is"),
])
def test_collect_37_stops(tmp_path, monkeypatch, case, message):
    repo = fake_37_repo(tmp_path, monkeypatch, logs={"nine": 9, "eleven": 11}.get(case, 10),
                        bad_log=3 if case == "log" else None, extra="notes.md" if case == "extra" else None)
    if case == "sha":
        monkeypatch.setattr(X, "CODE_37", X.CODE_37[:3] + ("0" * 64,))
    elif case == "lines":
        monkeypatch.setattr(X, "CODE_37", X.CODE_37[:2] + (3, X.CODE_37[3]))
    elif case == "head":
        monkeypatch.setattr(X, "COMMIT", "f" * 40)
    with pytest.raises(X.ExtractError, match=message):
        X.collect_37(repo)


def third_party_dir(tmp):
    out = tmp / "tp"
    out.mkdir(parents=True)
    for name in [n for n, *_ in X.CODES] + [n for n, _ in X.WHOLE] + [X.CODE_36[0]]:
        (out / name).write_bytes(b"old\n")
    (out / "SHA256SUMS").write_text("aa  third_party/modded_nanogpt/x\n")
    (out / "SOURCE.md").write_text("# old\n")
    return out


@pytest.mark.parametrize("already", ["file", "sums", "source"])
def test_add_37_appends_and_never_replaces(tmp_path, already):
    out = third_party_dir(tmp_path)
    src = dict(path=PATH_37, logs=[(f"results/{k}.txt", str(k) * 64) for k in range(10)])
    X.add_37(b"code\n", src, out, "2026-10-28T12:00:00-04:00")
    name = X.CODE_37[0]
    assert (out / name).read_bytes() == b"code\n"
    assert (out / "SHA256SUMS").read_text() == (f"aa  third_party/modded_nanogpt/x\n"
                                                f"{X.sha256(b'code' + bytes([10]))}  third_party/modded_nanogpt/{name}\n")
    source = (out / "SOURCE.md").read_text()
    assert source.startswith("# old\n\n## track3_37_muonh.py\n") and source.count("  - `results/") == 10
    # a second time: whichever of the three shows the earlier addition, nothing is written
    (out / name).unlink()
    if already == "sums":
        (out / "SOURCE.md").write_text("# old\n")
    elif already == "source":
        (out / "SHA256SUMS").write_text("aa  third_party/modded_nanogpt/x\n")
    else:
        (out / name).write_bytes(b"code\n")
        (out / "SHA256SUMS").write_text("aa  third_party/modded_nanogpt/x\n")
        (out / "SOURCE.md").write_text("# old\n")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(X.ExtractError, match="already added"):
        X.add_37(b"other\n", src, out, "now")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_add_37_needs_the_earlier_files(tmp_path):
    out = third_party_dir(tmp_path)
    (out / X.CODE_36[0]).unlink()
    with pytest.raises(X.ExtractError, match="missing"):
        X.add_37(b"code\n", dict(path=PATH_37, logs=[]), out, "now")
    assert not (out / X.CODE_37[0]).exists()


def test_add_37_cli(tmp_path, monkeypatch, capsys):
    repo = fake_37_repo(tmp_path, monkeypatch)
    root = tmp_path / "soap"
    out = third_party_dir(root)
    monkeypatch.setattr(X, "REPO", root)
    monkeypatch.setattr(X, "OUT", out)
    assert X.main(["--repo", str(repo), "--add-37"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == f"{repo.resolve()}: HEAD {X.COMMIT}" and len(printed) == 12
    assert printed[-1] == f"{X.sha256(CODE_SYN)}  track3_37_muonh.py"
    assert (out / X.CODE_37[0]).read_bytes() == CODE_SYN
    assert X.main(["--repo", str(repo), "--add-37"]) == 1  # already added
    with pytest.raises(SystemExit):
        X.main(["--repo", str(repo), "--add-36", "--add-37"])


# ----------------------------------------------------------------------------- 2. the table (sec. 4)

# spec 11-1 sec. 4, in the order of HP.Hparams
EXPECTED = {
    ("dang", 131072): (0.009, 0.95, 0.3, 0.003125, 0.01, 0.8, 0.993629, 1e-10, 0.0, 0.4, 1.0, 13000, 3.2629, 3.26346),
    ("dang", 524288): (0.018, 0.95, 0.6, 0.00625, 0.02, 0.858579, 0.975, 1e-10, 0.0, 0.4, 1.0, 3250, 3.2772, 3.27768),
    ("dang", 1048576): (0.0254558, 0.95, 0.6, 0.00625, 0.02, 0.9, 0.95125, 1e-10, 0.0, 0.4, 1.0, 1625, 3.3074,
                        3.30679),
    ("dang", 2097152): (0.036, 0.95, 0.6, 0.00625, 0.02, 0.9, 0.934418, 1e-10, 0.0, 0.4, 1.0, 813, 3.3715, 3.37098),
    ("rec37", 524288): (0.018, 0.95, 0.910, 0.0064, 0.0195, 0.8, 0.95, 1e-10, 0.001, 0.85, 1.0, 3250, 3.278635, None),
}


def test_table_is_spec_11_1s():
    assert HP.Hparams._fields == ("muon_lr", "muon_mu", "adam_lr_embed", "adam_lr_head", "adam_lr_scalar",
                                  "adam_beta1", "adam_beta2", "adam_eps", "adam_wd", "aux_cooldown_frac",
                                  "matrix_cooldown_frac", "ref_steps", "ref_val_loss", "ref_val_loss_alt")
    assert {(s, b): tuple(r) for s, rows in HP.TABLE.items() for b, r in rows.items()} == EXPECTED
    assert list(HP.TABLE) == ["dang", "rec37"] and list(HP.TABLE["dang"]) == list(DANG)
    assert 262144 not in HP.TABLE["dang"] and list(HP.TABLE["rec37"]) == [B1]
    for rows in HP.TABLE.values():
        for r in rows.values():
            assert type(r.ref_steps) is int
            assert all(type(v) is float for k, v in r._asdict().items() if k not in ("ref_steps", "ref_val_loss_alt"))
    for b, r in HP.TABLE["dang"].items():
        assert r.ref_steps == -(-1_703_936_000 // b)  # Dang et al.'s ceil(1,703,936,000 / B)
    assert HP.hparams("rec37", B1) is HP.TABLE["rec37"][B1]
    for s, b in [("dang", 262144), ("dang", 65536), ("rec37", 131072), ("rec37", 2097152), ("muon", B1),
                 ("DANG", B1), (None, B1), ("dang", None), ("dang", "524288")]:
        with pytest.raises(SystemExit, match="not in the table"):
            HP.hparams(s, b)


def test_table_reads_no_torch():
    code = "import sys; sys.path.insert(0, 'scripts'); import track3_muonh_hparams; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def test_save_steps_are_todo8s():
    for K in [1, 2, 7, 8, 9, 25, 813, 1057, 1625, 3250, 4225, 9999, 13000, 16900, 19999, 20000]:
        assert HP.save_steps(K) == HP8.save_steps(K)
    assert HP.save_steps(3250) == [407, 813, 1219, 1625, 2032, 2438, 2844, 3250]
    for bad in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            HP.save_steps(bad)


# ----------------------------------------------------------------------------- 3. the copy's difference from #37

DOC = [
    "exp03 stream M (spec 11-1 sec. 5): record #37 (third_party/modded_nanogpt/track3_37_muonh.py) run at another batch",
    "and with the settings of scripts/track3_muonh_hparams.py, with the records of track3_sweep_common and, at the "
    "chosen",
    "steps, the estimates of scripts/track3_sweep37_cbs.py. It differs from #37 only by D1-D13 of spec 11-1 sec. 5 and "
    "these",
    "lines (tests/test_sweep37.py checks this).",
    "",
]
D8 = [
    "    eval_steps = sweep.eval_steps(batch_size, train_steps, cfg.eval_tokens)",
    "    record_steps = sweep.record_steps(batch_size, train_steps, cfg.record_tokens)",
    "    rec = sweep.Recorder(cfg, optimizers, batch_size, train_steps, plan, eval_steps, record_steps, print0)",
    "    if dist.get_rank() == 0:",
    '        groups = {name: {k: group.get(k) for k in ("lr", "initial_lr", "weight_decay", "betas", "eps", "mu",',
    '                                                   "cooldown_frac")}',
    "                  for names, opt in zip(sweep.group_names(optimizers), optimizers)",
    "                  for name, group in zip(names, opt.param_groups)}",
    "        hp_used = dict(setting=ccfg.setting, batch_tokens=cfg.batch_tokens, row=hp._asdict(),",
    "                       table_file=os.path.abspath(track3_muonh_hparams.__file__),",
    "                       table_sha256=sweep.sha256_file(track3_muonh_hparams.__file__),",
    "                       cbs_file=os.path.abspath(cbs.__file__), cbs_sha256=sweep.sha256_file(cbs.__file__),",
    "                       muonh_config=ccfg._asdict(), groups=groups)",
    '        with open(os.path.join(cfg.out, "hparams.json"), "x") as f:',
    '            f.write(json.dumps(hp_used, indent=1) + "\\n")',
    '        print0("tuned_hparams: " + json.dumps(hp_used, sort_keys=True))',
    "    save_steps = sweep.save_steps(cfg, train_steps)",
    "    hooks = cbs.Hooks(ccfg, model, optimizers, batch_size, train_steps, eval_steps, plan, res, out=cfg.out,",
    "                      print0=print0, load_shard=_load_data_shard, ns_fn=zeropower_via_newtonschulz5)",
]
# (label, #37 lines removed (first, last) or the #37 line the lines follow, removed lines, added lines)
DIFF = [
    ("doc", (1, None), [], DOC),
    ("D1", (20, None), [], ["import json"]),
    ("D1", (27, None), [], ["sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))",
                            "import track3_sweep_common as sweep", "import track3_muonh_hparams",
                            "import track3_sweep37_cbs as cbs"]),
    ("D2", (50, 50), ["    file_iter = iter(files)"], ["    file_iter = iter(cbs.guard_train_files(files))"]),
    ("D3", (266, None), [], ["cfg = sweep.load_config()", "ccfg = cbs.load_config()",
                             "hp = track3_muonh_hparams.hparams(ccfg.setting, cfg.batch_tokens)",
                             "print0(sweep.config_line(cfg))", "print0(cbs.config_line(ccfg))"]),
    ("D4", (269, 269), ["batch_size = 8 * 64 * 1024"], ["batch_size = cfg.batch_tokens"]),
    ("D4", (270, None), [], ['plan = sweep.shard_plan("data/fineweb10B/fineweb_train_*.bin", batch_size, '
                             'cfg.train_steps)', "res = cbs.reserved(plan)"]),
    ("D5", (287, 287), ["    train_steps = 3250"], ["    train_steps = cfg.train_steps"]),
    ("D6", (321, 325), [
        "    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.910),",
        "                        dict(params=[model.proj.weight], lr=0.0064),",
        "                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.0195)],",
        "                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)",
        "    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=0.018)"], [
        "    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=hp.adam_lr_embed),",
        "                        dict(params=[model.proj.weight], lr=hp.adam_lr_head),",
        "                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=hp.adam_lr_scalar)],",
        "                       betas=(hp.adam_beta1, hp.adam_beta2), eps=hp.adam_eps, weight_decay=hp.adam_wd, "
        "fused=True)",
        "    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp.muon_lr, mu=hp.muon_mu)"]),
    ("D7", (333, 333), ['        group["cooldown_frac"] = 0.85  # aux cooldown sweep (PR #323 baseline uses 0.7)'],
     ['        group["cooldown_frac"] = hp.aux_cooldown_frac']),
    ("D7", (335, 335), ['        group["cooldown_frac"] = 1.0'], ['        group["cooldown_frac"] = hp.matrix_cooldown_frac']),
    ("D8", (349, None), [], D8),
    ("D9", (367, 367), ["        if step == train_steps or step % 125 == 0:"], ["        if step in eval_steps:"]),
    ("D9", (383, None), [], ["            rec.eval(step, val_loss, training_time)"]),
    ("D10", (387, None), [], ["        if step in save_steps:", "            torch.cuda.synchronize()",
                              "            ts = time.perf_counter()", "            rec.save(step, model)",
                              "            torch.cuda.synchronize()", "            t0 += time.perf_counter() - ts"]),
    ("D11", (392, None), [], ["        hooks.before_step(step)"]),
    ("D12", (395, None), [], ["        log_this = step in record_steps",
                              "        hooks.begin_microbatches(step, len(inputs) // mbs, inputs, targets)"]),
    ("D12", (397, 397), ["            model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()"],
     ["            loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])", "            loss.backward()",
      "            if log_this: rec.microbatch(i, loss)", "            hooks.after_microbatch(i)"]),
    ("D12", (400, None), [], ["        if log_this: rec.full_batch(step)", "        hooks.before_opt_step(step)"]),
    ("D12", (402, None), [], ["        rec.lr(step)"]),
    ("D12", (404, None), [], ["        if log_this: rec.after_step(step)"]),
    ("D13", (408, None), [], ["    rec.finish()", "    hooks.finish()"]),
]


def test_the_copy_differs_from_37_only_by_d1_to_d13():
    a, b = ORIG.read_text().splitlines(), COPY.read_text().splitlines()
    got = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            where = (i1 + 1, i2) if i2 > i1 else (i1, None)  # replaced lines, or the line they follow
            got.append((where, a[i1:i2], b[j1:j2]))
    assert got == [(where, removed, added) for _, where, removed, added in DIFF]
    assert len(a) == 410 and len(b) - len(a) == sum(len(d[3]) - len(d[2]) for d in DIFF) == 55
    compile(COPY.read_text(), str(COPY), "exec")


# sec. 2: the parts of #37 that the copy keeps as they are
SAME = [
    ("def _load_data_shard", "def distributed_data_generator"),
    ("    assert batch_size % dist.get_world_size() == 0", "    file_iter = "),
    ("    tokens, pos = _load_data_shard(next(file_iter)), 0\n    while True:", "\n\n######"),
    ("class RMSNorm", "########################################\n#              Optimizer"),  # the model, 66-163
    ("def zeropower_via_newtonschulz5", "########################################\n#                Setup"),
    ("# torchrun sets these env variables", "\nval_tokens"),
    ("    # initialize model parameters.", "    # create the optimizer(s)"),
    ("    for opt in optimizers:\n        for group in opt.param_groups:\n            group[\"initial_lr\"]",
     "    for group in optimizer1.param_groups:"),
    ("    # learning rate schedule", 'group["lr"] = group["initial_lr"] * eta\n'),
    ("    train_loader = distributed_data_generator", "        # --------------- VALIDATION SECTION"),
    ("            # stop the clock", "            model.train()"),
]


@pytest.mark.parametrize("start, end", SAME)
def test_kept_parts_are_37s(start, end):
    orig, copy_ = ORIG.read_text(), COPY.read_text()
    i, j = orig.index(start), copy_.index(start)
    assert orig.count(start) == copy_.count(start) == 1
    part = orig[i:orig.index(end, i)]
    assert len(part) > 40 and copy_[j:j + len(part)] == part


def test_the_copys_order():
    text = COPY.read_text()
    order = ["cfg = sweep.load_config()", "ccfg = cbs.load_config()", "hp = track3_muonh_hparams.hparams(",
             "plan = sweep.shard_plan(", "res = cbs.reserved(plan)", "val_inputs, val_targets = next(",
             "model = GPT(", "    optimizers = [optimizer1, optimizer2]", "    def set_hparams(step):",
             "    rec = sweep.Recorder(", "    save_steps = sweep.save_steps(", "    hooks = cbs.Hooks(",
             "    train_loader = distributed_data_generator(", "        if step in eval_steps:",
             "            rec.eval(step, val_loss, training_time)", "        if step in save_steps:",
             "        if step == train_steps:\n            break", "        hooks.before_step(step)",
             "        inputs, targets = next(train_loader)", "        log_this = step in record_steps",
             "        hooks.begin_microbatches(", "            loss = model(", "            loss.backward()",
             "            if log_this: rec.microbatch(i, loss)", "            hooks.after_microbatch(i)",
             "            dist.all_reduce(p.grad", "        if log_this: rec.full_batch(step)",
             "        hooks.before_opt_step(step)", "        set_hparams(step)", "        rec.lr(step)",
             "            opt.step()", "        if log_this: rec.after_step(step)",
             "        model.zero_grad(set_to_none=True)", "    rec.finish()", "    hooks.finish()",
             "dist.destroy_process_group()"]
    pos = [text.index(x) for x in order]
    assert pos == sorted(pos) and all(text.count(x) == 1 for x in order)


def test_the_copys_calls_exist_with_their_arguments():
    """Every sweep.f(...), cbs.f(...), track3_muonh_hparams.f(...), rec.f(...) and hooks.f(...) of the copy exists with
    that many positional arguments (and the keyword arguments it is given)."""
    tree = ast.parse(COPY.read_text())
    owners = dict(sweep=S, cbs=C, track3_muonh_hparams=HP, rec=S.Recorder, hooks=C.Hooks)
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
    assert {("hooks", h) for h in ("before_step", "begin_microbatches", "after_microbatch", "before_opt_step",
                                   "finish")} <= seen
    assert {("cbs", f) for f in ("guard_train_files", "load_config", "config_line", "reserved", "Hooks")} <= seen


# ----------------------------------------------------------------------------- 4-6. optimizers, schedule, eval steps

def optimizer_parts(path):
    """zeropower_via_newtonschulz5, muon_update, scale_invariant_update_ and MuonH of a file, with the stand-in for
    torch.distributed and without the @torch.compile line (module docstring)."""
    src = between(path, "def zeropower_via_newtonschulz5", "########################################\n#                Setup")
    assert src.count("@torch.compile\n") == 1
    ns = dict(torch=torch, Tensor=torch.Tensor, dist=FAKE_DIST)
    exec(src.replace("@torch.compile\n", ""), ns)
    return ns


class Tiny(nn.Module):
    """The parameter kinds #37's optimizer code sorts: embed, blocks (matrices and biases), proj (head and bias)."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 6)
        self.blocks = nn.ModuleList([nn.Linear(6, 6), nn.Linear(6, 12), nn.Linear(12, 6)])
        self.proj = nn.Linear(6, 11)
        self.gains = nn.Parameter(torch.ones(6))


def build(path, model, hp=None):
    ns = dict(model=model, AdamW=AdamW, MuonH=optimizer_parts(path)["MuonH"], hp=hp)
    exec(between(path, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    return ns["optimizers"]


def set_hparams_of(path, optimizers, K):
    ns = dict(optimizers=optimizers, train_steps=K)
    exec(through(path, "    def set_hparams(step):", 'group["lr"] = group["initial_lr"] * eta\n'), ns)
    return ns["set_hparams"]


def groups(optimizers):
    return [[(type(o).__name__, [id(p) for p in g["params"]], {k: v for k, v in g.items() if k != "params"})
             for g in o.param_groups] for o in optimizers]


def test_rec37_1x_builds_37s_optimizers_and_schedule():
    model = Tiny()
    orig, new = build(ORIG, model), build(COPY, model, HP.TABLE["rec37"][B1])
    assert groups(new) == groups(orig)
    assert [type(o).__name__ for o in new] == ["AdamW", "MuonH"]
    K = 3250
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


@pytest.mark.parametrize("B", DANG)
def test_dang_rows_build_the_tables_groups_and_schedule(B):
    row = HP.TABLE["dang"][B]
    adam, muonh = build(COPY, Tiny(), row)
    assert [g["lr"] for g in adam.param_groups] == [row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar]
    for g in adam.param_groups:
        assert (g["betas"], g["eps"], g["weight_decay"], g["cooldown_frac"], g["fused"]) == (
            (row.adam_beta1, row.adam_beta2), row.adam_eps, row.adam_wd, row.aux_cooldown_frac, True)
    assert [(g["lr"], g["mu"], g["cooldown_frac"]) for g in muonh.param_groups] == [
        (row.muon_lr, row.muon_mu, row.matrix_cooldown_frac)]
    K = row.ref_steps
    set_hparams = set_hparams_of(COPY, [adam, muonh], K)
    cut = math.ceil(K * (1 - row.aux_cooldown_frac))
    for step in sorted({0, 1, cut - 1, cut, cut + 1, K // 2, K - 2, K - 1}):
        set_hparams(step)
        for g in adam.param_groups + muonh.param_groups:
            progress = step / K
            eta = 1.0 if progress < 1 - g["cooldown_frac"] else (1 - progress) / g["cooldown_frac"]
            assert g["lr"] == g["initial_lr"] * eta
            assert abs(Fraction(g["lr"]) - Fraction(g["initial_lr"]) * exact_eta(step, K, g["cooldown_frac"])) \
                <= Fraction(1, 10 ** 12) * Fraction(g["initial_lr"])
    assert muonh.param_groups[0]["lr"] == row.muon_lr * (1 - (K - 1) / K)  # MuonH: linear over the whole run


def copy_hparams_json(out, setting, B, ccfg=None):
    """hparams.json as the copy's rank-0 block writes it (run here on Tiny's optimizers)."""
    hp = HP.TABLE[setting][B]
    optimizers = build(COPY, Tiny(), hp)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    ccfg = ccfg or C.Config(setting, "grid", "off", "grid", (), "keep")
    ns = dict(dist=FAKE_DIST, cfg=SimpleNamespace(batch_tokens=B, out=str(out)), ccfg=ccfg, hp=hp,
              track3_muonh_hparams=HP, sweep=S, cbs=C, optimizers=optimizers, os=os, json=json, print0=lines.append)
    exec(between(COPY, "    if dist.get_rank() == 0:\n        groups", "    save_steps = sweep.save_steps"), ns)
    return json.loads((out / "hparams.json").read_text()), lines


@pytest.mark.parametrize("setting, B", sorted(EXPECTED))
def test_the_copys_hparams_json(tmp_path, setting, B):
    used, lines = copy_hparams_json(tmp_path, setting, B)
    row = HP.TABLE[setting][B]
    assert used["setting"] == setting and used["batch_tokens"] == B and used["row"] == row._asdict()
    assert used["table_sha256"] == S.sha256_file(REPO / "scripts" / "track3_muonh_hparams.py")
    assert used["cbs_sha256"] == S.sha256_file(REPO / "scripts" / "track3_sweep37_cbs.py")
    assert used["muonh_config"] == dict(setting=setting, probe="grid", train_cbs="off", ns="grid", cbs_steps=[],
                                        determinism="keep")
    g = used["groups"]
    assert sorted(g) == ["adamw_g0", "adamw_g1", "adamw_g2", "muonh_g0"]
    assert [g[f"adamw_g{k}"]["lr"] for k in range(3)] == [row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar]
    assert all(g[f"adamw_g{k}"]["betas"] == [row.adam_beta1, row.adam_beta2] and
               g[f"adamw_g{k}"]["cooldown_frac"] == row.aux_cooldown_frac for k in range(3))
    assert (g["muonh_g0"]["lr"], g["muonh_g0"]["mu"], g["muonh_g0"]["cooldown_frac"], g["muonh_g0"]["weight_decay"]) \
        == (row.muon_lr, row.muon_mu, row.matrix_cooldown_frac, None)
    # the line holds ref_val_loss; the log reader skips it by its prefix, as TODO8's (spec 10-5 revision 2)
    assert len(lines) == 1 and lines[0].startswith(track3_log.SKIPPED_PREFIXES) and "val_loss" in lines[0]
    assert json.loads(lines[0].split(": ", 1)[1]) == used


def test_1x_eval_steps_are_37s():
    K = 3250
    assert S.eval_steps(B1, K, S.DEFAULT_EVAL_TOKENS) == [s for s in range(K + 1) if s == K or s % 125 == 0]


# ----------------------------------------------------------------------------- a model with #37's 72 matrices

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
    """#37's parameter names: blocks.<i>.attn.{q,k,v,proj} and blocks.<i>.mlp.{fc,proj} (72 matrices, mlp.fc 4d x d
    and mlp.proj d x 4d as in #37), an embedding, a head (proj) and vectors; model(inputs, targets) returns the summed
    cross entropy, as #37's GPT."""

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


def fake_res(n=83, seqs=P.PROBE_SEQS, seq_len=E.SEQ):
    return dict(shards=[dict(index=95 + i, file=f"s{i}", tokens=1) for i in range(8)], first_index=95,
                blocks=[dict(index=i) for i in range(n)], seqs=seqs, seq_len=seq_len)


def config(probe="off", train_cbs="off", ns="off", steps=(), det="keep", setting="dang"):
    return C.Config(setting, probe, train_cbs, ns, tuple(steps), det)


def hooks_for(tmp, model, optimizers, ccfg, B, K, plan=None, res=None, lines=None, **kw):
    out = tmp / "out"
    out.mkdir(parents=True, exist_ok=True)
    return C.Hooks(ccfg, model, optimizers, B, K, S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS), plan or {},
                   res or fake_res(), out=out, print0=print_to([] if lines is None else lines),
                   load_shard=kw.pop("load_shard", None), ns_fn=optimizer_parts(COPY)["zeropower_via_newtonschulz5"],
                   **kw)


def events(tmp):
    return [json.loads(x) for x in (tmp / "out" / "cbs_events.jsonl").read_text().splitlines()]


# ----------------------------------------------------------------------------- 7. the points (sec. 6.3)

CASES = [(B, K) for B in DANG for K in (HP.TABLE["dang"][B].ref_steps, round(1.3 * HP.TABLE["dang"][B].ref_steps))]


@pytest.mark.parametrize("B, K", CASES)
def test_grid_points_are_the_eval_steps(B, K):
    ev = S.eval_steps(B, K, S.DEFAULT_EVAL_TOKENS)
    grid = C.plan_points(config(probe="grid", train_cbs="grid"), B, K, ev)
    assert grid["probe"] == grid["train"] and "ns" not in grid
    pts = grid["probe"]
    assert sorted(pts) == [s for s in ev if s not in (0, K)]
    assert sorted(pts.values()) == list(range(1, len(pts) + 1))
    for s, m in pts.items():
        assert (s - 1) * B < m * I <= s * B  # step s is where the m-th multiple of 65,536,000 tokens is crossed
    if (B, K) == (B1, 3250):
        assert pts == {125 * j: j for j in range(1, 26)}


@pytest.mark.parametrize("B, K", CASES)
def test_probe_points_give_m_block_K_and_the_lr(tmp_path, monkeypatch, B, K):
    torch.manual_seed(0)
    model, row = Tiny72(), HP.TABLE["dang"][B]
    optimizers = build(COPY, model, row)
    set_hparams = set_hparams_of(COPY, optimizers, K)
    reads, calls = [], []
    monkeypatch.setattr(P, "probe_data", lambda load, blocks, m, seqs, seq_len: reads.append((m, blocks[m - 1]))
                        or dict(block=blocks[m - 1], error=None, seconds=0.0, seqs=seqs))
    monkeypatch.setattr(P.ProbeRecorder, "record_probe", lambda self, *a, **kw: calls.append(kw) or dict(
        status="ok", first_call=False, step=kw["step"], seconds=dict(total=0.0)))
    hooks = hooks_for(tmp_path, model, optimizers, config(probe="grid"), B, K)
    group = optimizers[1].param_groups[0]
    for s, m in sorted(hooks.points["probe"].items()):
        hooks.before_step(s)
        set_hparams(s)
        kw = calls[-1]
        assert (kw["step"], kw["m"], kw["K"], kw["tokens"], kw["beta"], kw["mb_seq"], kw["k"]) == (
            s, m, s + 1, s * B, row.muon_mu, 8, 1)
        assert reads[-1] == (m, dict(index=m - 1))  # block m - 1
        assert group["initial_lr"] * kw["lr_mult"] == group["lr"]
        assert kw["lr_mult"] == C.lr_mult(s, K, row.matrix_cooldown_frac)
    hooks.finish()
    rows = [r for r in events(tmp_path) if r["kind"] == "probe_step"]
    assert [(r["m"], r["block"]) for r in rows] == [(m, m - 1) for _, m in sorted(hooks.points["probe"].items())]


def test_steps_points_count_m_from_1():
    pts = C.plan_points(config(probe="steps", ns="steps", steps=(5, 17, 400)), B1, 401, S.eval_steps(B1, 401, I))
    assert pts == dict(probe={5: 1, 17: 2, 400: 3}, ns={5: 1, 17: 2, 400: 3})
    for bad in ((5, 401), (0, 5)):
        with pytest.raises(SystemExit, match="not in 1..400"):
            C.plan_points(config(probe="steps", steps=bad), B1, 401, S.eval_steps(B1, 401, I))
    # a grid needs the eval steps of 65,536,000 tokens
    with pytest.raises(SystemExit, match="eval steps"):
        C.plan_points(config(ns="grid"), B1, 3250, S.eval_steps(B1, 3250, 13_107_200))


@pytest.mark.parametrize("text, message", [
    ("3,2", "not ascending"), ("2,2", "duplicates"), ("0,1", "positive integers"), ("1,,2", "positive integers"),
    ("a", "positive integers"), ("1, 2", "positive integers"), ("", "positive integers")])
def test_cbs_steps_errors(text, message):
    with pytest.raises(SystemExit, match=message):
        C.load_config(dict(MUONH_SETTING="dang", MUONH_PROBE="steps", MUONH_CBS_STEPS=text))


# ----------------------------------------------------------------------------- 8. the reserved shards (sec. 6.2)

REAL_COUNTS = [100_000_000] * 102 + [55_324_043]  # sec. 1.3: fineweb_train_000001 .. 000103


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
    assert os.stat(sparse_data.dir / "fineweb_train_000050.bin").st_blocks * 512 < 1 << 20  # nothing but the header


# sec. 6.2: the largest K whose plan stays below shard 95, and the next K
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


def test_more_points_than_blocks_and_world_size_stop(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, HP.TABLE["dang"][2097152])
    steps = tuple(range(1, 85))  # 84 probe points, 83 blocks
    with pytest.raises(SystemExit, match="needs block 83, there are 83"):
        hooks_for(tmp_path, model, optimizers, config(probe="steps", steps=steps), 2097152, 100)
    with pytest.raises(SystemExit, match="needs block 88, there are 83"):  # 89 grid points at 4x, K = 2,800
        hooks_for(tmp_path, model, optimizers, config(probe="grid"), 2097152, 2800)
    hooks_for(tmp_path, model, optimizers, config(train_cbs="grid"), 2097152, 2800).finish()  # no probe: no limit
    (tmp_path / "out" / "cbs_events.jsonl").unlink()
    monkeypatch.setattr(C, "_rank_world", lambda: (0, 2))
    for ccfg in (config(probe="grid"), config(train_cbs="grid"), config(ns="steps", steps=(3,))):
        with pytest.raises(SystemExit, match="world size 1, not 2"):
            hooks_for(tmp_path, model, optimizers, ccfg, 2097152, 813)
    hooks_for(tmp_path, model, optimizers, config(), 2097152, 813).finish()  # all off: any world size


def test_the_model_must_have_72_matrices_in_muonh(tmp_path):
    torch.manual_seed(0)
    model = Tiny72(layers=11)
    with pytest.raises(SystemExit, match="66 matrices"):
        hooks_for(tmp_path, model, build(COPY, model, HP.TABLE["dang"][B1]), config(), B1, 3250)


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


# ----------------------------------------------------------------------------- 9. the training batch's SHA-256

def test_train_batch_sha256_is_read_blocks_rule(small_data, tmp_path):
    K = 9
    plan = S.shard_plan(C.TRAIN_PATTERN, B_TINY, K)
    res = C.reserved(plan, seqs=PROBE_SEQS, seq_len=SEQ_LEN, expected_blocks=SMALL_BLOCKS)
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, HP.TABLE["rec37"][B1])
    points = (1, 4, 8)  # 4: the loader drops the rest of shard 0 (192 + 49 > 200) and starts shard 1
    hooks = hooks_for(tmp_path, model, optimizers, config(train_cbs="steps", steps=points, setting="rec37"), B_TINY,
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
        if pos + B_TINY + 1 >= TRAIN_TOKENS:  # the loader's switch (#37 line 53)
            shard, pos = shard + 1, 0
        raw = small_data[shard].read_bytes()[1024 + 2 * pos:1024 + 2 * (pos + B_TINY + 1)]
        assert r["sha256"] == hashlib.sha256(raw).hexdigest()
        # the same rule as read_block's
        block = dict(index=0, file=str(small_data[shard]), shard=shard, pos=pos, tokens=B_TINY)
        assert P.read_block(load_shard_of_copy(), block, B_TINY // SEQ_LEN, SEQ_LEN)[2]["sha256"] == r["sha256"]
    assert rows[1]["data_position"]["pos"] == 192 and rows[1]["data_position"]["shard"] == 0


# ----------------------------------------------------------------------------- 10, 13, 14. training with the hooks

TRAIN_START, TRAIN_END = "        # --------------- TRAINING SECTION -----------------\n", "        approx_training_time"


def batches(K, seed=1):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(K):
        buf = torch.randint(0, V, (B_TINY + 1,), generator=gen)
        yield buf[:-1].to(torch.int32).view(-1, SEQ_LEN), buf[1:].view(-1, SEQ_LEN)


class Spy:
    """The hooks, with len(MuonH's state) noted right after each before_opt_step."""

    def __init__(self, hooks, opt, lens):
        self.hooks, self.opt, self.lens = hooks, opt, lens

    def __getattr__(self, name):
        return getattr(self.hooks, name)

    def before_opt_step(self, step):
        self.hooks.before_opt_step(step)
        self.lens.append(len(self.opt.state))


def run_training(tmp, path, ccfg=None, K=6, hooks_B=B_TINY, ns_at_step0=False):
    """K updates of Tiny72 by the training section of path (#37 or the copy) with path's optimizer code, set_hparams
    and MuonH; for the copy, rec37's row, the real Recorder and the hooks of ccfg. The current directory holds the
    small shards."""
    torch.manual_seed(0)
    model = Tiny72()
    is_copy = path == COPY
    optimizers = build(path, model, HP.TABLE["rec37"][B1] if is_copy else None)
    run = SimpleNamespace(lines=[], lens=[], hooks=None, model=model, optimizers=optimizers)
    ns = dict(model=model, optimizers=optimizers, train_loader=batches(K), mbs=MB_SEQ, dist=FAKE_DIST,
              set_hparams=set_hparams_of(path, optimizers, K))
    if is_copy:
        plan = S.shard_plan(C.TRAIN_PATTERN, B_TINY, K)
        res = C.reserved(plan, seqs=PROBE_SEQS, seq_len=SEQ_LEN, expected_blocks=SMALL_BLOCKS)
        cfg = S.Config(B_TINY, K, S.DEFAULT_EVAL_TOKENS, S.DEFAULT_RECORD_TOKENS, True, str(tmp / "out"))
        rec = S.Recorder(cfg, optimizers, B_TINY, K, plan, S.eval_steps(B_TINY, K, I), list(range(K)),
                         print_to(run.lines))
        run.hooks = hooks_for(tmp, model, optimizers, ccfg, hooks_B, K, plan=plan, res=res, lines=run.lines,
                              load_shard=load_shard_of_copy(), seq_len=SEQ_LEN, probe_seqs=PROBE_SEQS,
                              probe_mb_seq=PROBE_MB, train_mb_seq=MB_SEQ)
        if ns_at_step0:  # a record at step 0, where MuonH has no state yet (MUONH_CBS_STEPS cannot hold 0)
            run.hooks.points["ns"] = {0: 0, **run.hooks.points["ns"]}
        ns.update(rec=rec, record_steps=set(range(K)), hooks=Spy(run.hooks, optimizers[1], run.lens))
    code = compile(between(path, TRAIN_START, TRAIN_END), str(path), "exec")
    for step in range(K):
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


def jsonl(tmp, name):
    path = tmp / "out" / f"{name}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else None


LOG_LINE = re.compile(r"muonh_cbs: (points: probe \d+, train \d+, ns \d+; reserved shards \d+\.\.\d+, \d+ blocks"
                      r"|probe step \d+ m \d+ block \d+ (ok|invalid|no_estimate|error) \d+\.\d{3}s"
                      r"|cbs_(train|ns) step \d+ m \d+ (ok|invalid|no_estimate|error) \d+\.\d{3}s"
                      r"|wrote .*)")


@pytest.mark.parametrize("kind", ["train", "ns"])
def test_hooks_do_not_change_training(small_data, tmp_path, monkeypatch, kind):
    steps = (1, 3, 4)
    held = []
    record_probe = P.ProbeRecorder.record_probe

    def checked(self, model, *a, **kw):
        held.append([n for n, p in model.named_parameters() if p.grad is not None])
        return record_probe(self, model, *a, **kw)
    monkeypatch.setattr(P.ProbeRecorder, "record_probe", checked)
    orig = run_training(tmp_path / "orig", ORIG)
    off = run_training(tmp_path / "off", COPY, config(setting="rec37"))
    ccfg = config(probe="steps", steps=steps, setting="rec37",
                  **(dict(train_cbs="steps") if kind == "train" else dict(ns="steps")))
    on = run_training(tmp_path / "on", COPY, ccfg, ns_at_step0=kind == "ns")
    for other in (off, on):
        assert all(torch.equal(a, b) for a, b in zip(orig.params, other.params))
        assert same_state(orig.state, other.state)
        assert torch.equal(orig.rng, other.rng)  # no random numbers drawn
    assert on.lens == off.lens == [0] + [72] * 5  # MuonH's state: no entry made by the hooks' reads at step 0
    assert held == [[]] * 3  # every p.grad None when the probe starts
    probe = jsonl(tmp_path / "on", "cbs_probe")
    assert [(r["step"], r["m"], r["K"], r["block"]["index"], r["status"]) for r in probe] == [
        (1, 1, 2, 0, "ok"), (3, 2, 4, 1, "ok"), (4, 3, 5, 2, "ok")]
    assert [r["first_call"] for r in probe] == [True, False, False]
    if kind == "train":
        train = jsonl(tmp_path / "on", "cbs_train")
        assert [(r["step"], r["status"], r["R"], r["b"]) for r in train] == [(s, "ok", N_MB, MB_SEQ) for s in steps]
        assert all(len(r["ns"]) == 72 and len(r["matrices"]) == 72 for r in train)
        assert jsonl(tmp_path / "on", "cbs_ns") is None
    else:
        ns = jsonl(tmp_path / "on", "cbs_ns")
        assert [(r["step"], r["status"], r["K"]) for r in ns] == [(0, "ok", 1)] + [(s, "ok", s + 1) for s in steps]
        assert all([x["name"] for x in r["ns"]] == on.hooks.names and len(r["ns"]) == 72 for r in ns)
        assert jsonl(tmp_path / "on", "cbs_train") is None
    ev = events(tmp_path / "on")
    assert ev[0]["kind"] == "radius" and len(ev[0]["w_frob"]) == 72 and ev[0]["names"] == on.hooks.names
    points = [r for r in ev if r["kind"] in ("probe_step", "train_step")]
    assert len(points) == 6 + (kind == "ns") and all(len(r["w_frob"]) == 72 for r in points)
    # 14: HyperBall keeps every |W_l|_F
    for r in points:
        assert max(abs(b - a) / a for a, b in zip(ev[0]["w_frob"], r["w_frob"])) <= 1e-6
    summary = json.loads((tmp_path / "on" / "out" / "cbs_summary.json").read_text())
    assert summary["finished"] and summary["w_frob_rel_diff_max"] <= 1e-6 and summary["errors"] == []
    assert summary["counts"]["cbs_probe"] == {"ok": 3} and summary["probe_seconds_first"] > 0
    assert summary["points"]["probe"] == [[s, m] for m, s in enumerate(steps, 1)]
    assert [s["index"] for s in summary["reserved"]["shards"]] == list(range(95, 103))
    # the log and the console: status, point, block and seconds only
    cbs_lines = [x for x in on.lines if x.startswith("muonh_cbs")]
    assert len(cbs_lines) == 1 + 6 + (kind == "ns") + 1
    assert all(LOG_LINE.fullmatch(x) for x in cbs_lines), cbs_lines
    assert not any("val_loss" in x or "b_muonh" in x or "estimates" in x for x in on.lines)


def test_ns_grid_records_each_point_and_builds_no_collector(small_data, tmp_path, monkeypatch):
    built = []
    collector_v2 = P.collector_v2
    monkeypatch.setattr(P, "collector_v2", lambda *a, **kw: built.append(1) or collector_v2(*a, **kw))
    B, K = 2097152, 100  # the grid of 4x: 32, 63, 94
    run = run_training(tmp_path, COPY, config(ns="grid", setting="rec37"), K=K, hooks_B=B)
    assert built == [] and jsonl(tmp_path, "cbs_train") is None
    ns = jsonl(tmp_path, "cbs_ns")
    assert [(r["step"], r["status"], r["tokens"], r["K"]) for r in ns] == [(s, "ok", s * B, s + 1) for s in (32, 63, 94)]
    assert sorted(run.hooks.points["ns"]) == [32, 63, 94] == [s for s in S.eval_steps(B, K, I) if s not in (0, K)]
    for r in ns:
        assert [x["name"] for x in r["ns"]] == run.hooks.names and len(r["ns"]) == 72
        assert r["lr_mult"] == C.lr_mult(r["step"], K, 1.0) and r["beta"] == 0.95
        assert all(x["s_min"] > 0 and x["a"] is not None for x in r["ns"])
    rows = [r for r in events(tmp_path) if r["kind"] == "train_step"]
    assert [(r["step"], r["record"], r["status"]) for r in rows] == [(s, "cbs_ns", "ok") for s in (32, 63, 94)]
    assert all(len(r["w_frob"]) == 72 for r in rows)


def test_hooks_never_raise(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, HP.TABLE["dang"][B1])
    hooks = hooks_for(tmp_path, model, optimizers, config(probe="steps", train_cbs="steps", steps=(2, 3)), B1, 10)

    def boom(*a, **kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(P, "probe_data", boom)
    hooks.before_step(2)  # the probe's data fails: recorded, not raised
    x, y = next(batches(1))
    hooks.begin_microbatches(2, 1, x, y)  # one microbatch: collector_v2 itself refuses R = 1
    hooks.before_opt_step(2)
    monkeypatch.setattr(P.ProbeRecorder, "record_train", boom)
    hooks.begin_microbatches(3, 4, x, y)
    hooks.before_opt_step(3)
    hooks.finish()
    ev = events(tmp_path)
    assert [(r["kind"], r["step"], r.get("status")) for r in ev[1:]] == [
        ("probe_step", 2, "error"), ("train_batch", 2, None), ("train_step", 2, "invalid"), ("train_batch", 3, None),
        ("train_step", 3, "error")]
    assert ev[1]["error"] == "RuntimeError: boom" and ev[5]["error"] == "RuntimeError: boom"
    train = jsonl(tmp_path, "cbs_train")
    assert len(train) == 1 and train[0]["status"] == "invalid" and train[0]["reason"].startswith(
        "collector: ValueError: R = 1")
    assert all(a["status"] == "no_estimate" for a in train[0]["alg1"].values())


def test_ns_exception_is_an_invalid_row(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, HP.TABLE["dang"][B1])
    hooks = hooks_for(tmp_path, model, optimizers, config(ns="steps", steps=(2,)), B1, 10)

    def no_room(*a, **kw):
        raise MemoryError("no room")
    monkeypatch.setattr(E, "ns_stats_all", no_room)
    hooks.before_opt_step(2)
    hooks.finish()
    row = jsonl(tmp_path, "cbs_ns")[0]
    assert row["status"] == "invalid" and row["reason"] == "ns: MemoryError: no room" and "ns" not in row


def test_ns_sources_add_no_state(tmp_path):
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, HP.TABLE["dang"][B1])
    hooks = hooks_for(tmp_path, model, optimizers, config(), B1, 10)
    for p in hooks.params:
        p.grad = torch.ones_like(p)
    sources = hooks._ns_sources()
    assert len(optimizers[1].state) == 0  # opt.state[p] would have made 72 empty entries
    assert all(g is p.grad and torch.equal(m, torch.zeros_like(p)) for (g, m), p in zip(sources, hooks.params))
    hooks.finish()


# ----------------------------------------------------------------------------- 11. the clock around a save (D10)

def test_a_save_moves_t0_by_its_seconds():
    src = between(COPY, "        if step in save_steps:\n", "\n        if step == train_steps:")
    calls = []

    def slow_save(step, model):
        calls.append("save")
        time.sleep(0.3)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: calls.append("sync")))
    t0 = time.perf_counter()
    ns = dict(step=7, save_steps={7}, torch=fake_torch, time=time, rec=SimpleNamespace(save=slow_save), model=None,
              t0=t0)
    before = time.perf_counter()
    exec(src, ns)
    took = time.perf_counter() - before
    assert calls == ["sync", "save", "sync"]
    assert 0.3 <= ns["t0"] - t0 <= took  # the clock skips the save
    ns.update(step=8, t0=t0)
    exec(src, ns)
    assert ns["t0"] == t0 and calls == ["sync", "save", "sync"]  # not a save step: nothing happens


# ----------------------------------------------------------------------------- 12. the settings (sec. 6.1)

def test_settings():
    assert C.load_config(dict(MUONH_SETTING="dang")) == C.Config("dang", "off", "off", "off", (), "keep")
    got = C.load_config(dict(MUONH_SETTING="rec37", MUONH_PROBE="steps", MUONH_NS="grid", MUONH_CBS_STEPS="5,17,400",
                             MUONH_CBS_DETERMINISM="off_during_cbs", SWEEP_ANYTHING="x"))
    assert got == C.Config("rec37", "steps", "off", "grid", (5, 17, 400), "off_during_cbs")
    bad = [
        (dict(MUONH_SETTING="dang", MUONH_PROBES="grid"), "unknown variables"),
        ({}, "MUONH_SETTING is required"), (dict(MUONH_SETTING=""), "MUONH_SETTING is required"),
        (dict(MUONH_SETTING="dang", MUONH_PROBE="on"), "MUONH_PROBE must be one of"),
        (dict(MUONH_SETTING="dang", MUONH_TRAIN_CBS="grid", MUONH_NS="grid"), "MUONH_NS must be off"),
        (dict(MUONH_SETTING="dang", MUONH_TRAIN_CBS="steps", MUONH_NS="steps", MUONH_CBS_STEPS="3"),
         "MUONH_NS must be off"),
        (dict(MUONH_SETTING="dang", MUONH_PROBE="grid", MUONH_CBS_STEPS="3"), "no mode is steps"),
        (dict(MUONH_SETTING="dang", MUONH_NS="steps"), "MUONH_CBS_STEPS is required"),
        (dict(MUONH_SETTING="dang", MUONH_CBS_DETERMINISM="off"), "MUONH_CBS_DETERMINISM must be one of"),
    ]
    for env, message in bad:
        with pytest.raises(SystemExit, match=message):
            C.load_config(env)


def test_sweep_settings_are_track3_sweep_commons(tmp_path):
    env = dict(SWEEP_BATCH_TOKENS="524288", SWEEP_TRAIN_STEPS="3250", SWEEP_OUT=str(tmp_path / "new"),
               MUONH_SETTING="dang", MUONH_PROBE="grid", MUONH_ANY="x")
    cfg = S.load_config(env, argv=["code"])  # MUONH_* are not SWEEP_*: not read there
    assert (cfg.batch_tokens, cfg.train_steps, cfg.eval_tokens) == (B1, 3250, 65_536_000)
    with pytest.raises(SystemExit, match="unknown variables"):
        S.load_config(dict(env, SWEEP_PROBE="grid"), argv=["code"])


def test_config_lines():
    line = C.config_line(C.Config("dang", "grid", "off", "grid", (), "keep"))
    assert line.startswith("muonh_config: ") and "val_loss" not in line
    got = json.loads(line.split(": ", 1)[1])
    assert got["config"] == dict(setting="dang", probe="grid", train_cbs="off", ns="grid", cbs_steps=[],
                                 determinism="keep")
    assert got["cbs_sha256"] == S.sha256_file(REPO / "scripts" / "track3_sweep37_cbs.py")
    assert got["table_sha256"] == S.sha256_file(REPO / "scripts" / "track3_muonh_hparams.py")
    assert (got["reserved_shards"], got["expected_train_shards"]) == (8, 103)


# ----------------------------------------------------------------------------- 15. the deterministic switch

@pytest.fixture
def deterministic():
    before = C.det_state()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(before["enabled"], warn_only=before["warn_only"])


@pytest.mark.parametrize("mode, inside", [("off_during_cbs", False), ("keep", True)])
def test_determinism_switch(tmp_path, monkeypatch, deterministic, mode, inside):
    seen = []

    def note(result):
        def f(*a, **kw):
            seen.append(torch.are_deterministic_algorithms_enabled())
            return result(kw)
        return f
    monkeypatch.setattr(P, "probe_data", lambda *a, **kw: dict(block=dict(index=0), error=None, seconds=0.0))
    monkeypatch.setattr(P.ProbeRecorder, "record_probe", note(lambda kw: dict(status="ok", first_call=True,
                                                                              seconds=dict(total=0.0))))
    monkeypatch.setattr(P.ProbeRecorder, "record_train", note(lambda kw: dict(status="ok", seconds=dict(total=0.0))))
    monkeypatch.setattr(E, "ns_stats_all", note(lambda kw: []))
    torch.manual_seed(0)
    model = Tiny72()
    optimizers = build(COPY, model, HP.TABLE["dang"][B1])
    x, y = next(batches(1))
    for i, ccfg in enumerate((config(probe="steps", train_cbs="steps", steps=(2,), det=mode),
                              config(ns="steps", steps=(2,), det=mode))):
        tmp = tmp_path / str(i)
        hooks = hooks_for(tmp, model, optimizers, ccfg, B1, 10)
        hooks.before_step(2)
        assert C.det_state() == dict(enabled=True, warn_only=True)
        hooks.begin_microbatches(2, 2, x, y)
        hooks.before_opt_step(2)
        assert C.det_state() == dict(enabled=True, warn_only=True)
        hooks.finish()
        for r in events(tmp)[1:]:
            if r["kind"] in ("probe_step", "train_step"):
                assert r["determinism"] == dict(mode=mode, before=dict(enabled=True, warn_only=True),
                                                during=dict(enabled=inside, warn_only=inside),
                                                after=dict(enabled=True, warn_only=True))
    assert seen == [inside] * 3  # the probe, record_train, the NS record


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


# ----------------------------------------------------------------------------- 16. files that must not change

SHA = {  # sec. 2, at 5966575
    "scripts/track3_sweep36.py": "53c7dc987b14045c42088d7fa2c1fc2fc23f1da1801cc3e319e9aed9d7ff0e59",
    "scripts/track3_sweep36_tuned.py": "4276e1a6d9a325157d9afb27be25ee704eb5db3920e29b678d8a278f6c2b79bf",
    "scripts/track3_sweep_common.py": "a2b14edab38b23c20e01cf93d2598eaad27bf9a63e153cf9f4e7f9cf8b531a3a",
    "scripts/track3_tuned_hparams.py": "47c8b04b1c17e5ecc7908d9f115f39bc8917dbfc5981cb1f35d21e2a279d24c2",
    "scripts/track3_gns_probe.py": "bb4983e0b1a0668952889927abb312de75158029d9187a3e456e01fcadae4215",
    "scripts/track3_cbs_estimators.py": "ca8270a9005133c328791791cd803d5a6bc7b55e2f50f1b4eb6609bf0a698551",
    "scripts/track3_cbs_probe.py": "70503978f486d5286e4ff9b2c1cf641d767c39f13aa8fe4f6ea7071b0f161881",
    "scripts/track3_cbs_check42.py": "45696b67d4f566fc93846644a39d57c2d4a4eb002f9f17535783c9a7e56e7bdc",
    "scripts/track3_probe.py": "a7559b4830dc07681fda9c1e93ae5dd12c482820637a9ca6e8e08a661f319ca0",
    "scripts/track3_probe_compare.py": "cfe97c4b249abd1d7c668888663e082ca0312602c2bf834816156739429c50b4",
    "tests/test_cbs_estimators.py": "4856028f5c843e0bf39081bea8164ee3fdac2440741fc6ff41ead06eebb2dc85",
    "tests/test_cbs_probe.py": "0b1b9ee5454776312fdf216b4250b968c66c920eb07314be11e11edd0fe19bf0",
    "third_party/modded_nanogpt/track3_12_muonw.py": "feeeadea9082448f26303bdc34a8c8c76dfece06a79720dd15be05a31baf649e",
    "third_party/modded_nanogpt/track3_19_klsoap_h.py":
        "a3128b821d31f2ec22151ecd6312523f88a2bb4df35f6c18457cd546126f4d08",
    "third_party/modded_nanogpt/track3_36_muon.py": "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec",
    "third_party/modded_nanogpt/cached_fineweb10B.py":
        "adcc9f7d81ed1ac115a66d08d94d8d3e5c7425cabaf856da1f1fb106af87d09b",
    "third_party/modded_nanogpt/LICENSE": "8c8d17398ecce3dd3fcb1bb77b5d268a427f8250f364ac655c9b38df5b693f6b",
    "third_party/modded_nanogpt/track3_37_muonh.py": SHA_37,
}


@pytest.mark.parametrize("path", sorted(SHA))
def test_sha256_unchanged(path):
    assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == SHA[path]


def test_cbs_module_imports_no_training_code():
    tree = ast.parse((REPO / "scripts" / "track3_sweep37_cbs.py").read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names <= {"atexit", "contextlib", "hashlib", "json", "os", "re", "socket", "statistics", "sys", "time",
                     "collections", "pathlib", "typing", "torch", "torch.distributed", "track3_cbs_estimators",
                     "track3_cbs_probe", "track3_sweep_common"}
