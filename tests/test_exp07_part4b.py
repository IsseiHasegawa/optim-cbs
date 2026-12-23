"""exp07 part 4b (the request of 2026-12-22, secs. 3 and 5, tests 9 to 17): todo1's item 4 (momtest, esttime, ns5gpu
real tied to the same dump), the summary, the W&B upload and the notebook's section A4. CPU only, compile off, no
network; W&B runs offline.

momtest and esttime run their torch processes as on Colab, through EXP07_TORCH_PYTHON: a wrapper that calls
todo1_gputests.main or figb_estimate.main with the CPU, compile off and seq_len 64 (the keywords those mains keep for
tests). The gpucheck run they read is a small train_exp07 run of line 3 (B = 512 tokens = 8 sequences, 4 steps, the
dump at step 3), named as gpucheck seed 1 (A100), with I.DUMP_STEP and I.GPUCHECK_STEPS moved to 3 and 4. Tests that
train or estimate are SLOW (skipped with EXP07_QUICK=1).
"""
import importlib.util
import json
import math
import os
import re
import shutil
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")
CPU = torch.device("cpu")


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("todo1_run", "exp07_todo1_run_tool")
TC, C, I, FP = R.TC, R.C, R.I, R.FP
K = _load("exp07_todo1_check", "exp07_todo1_check_tool")
U = _load("todo1_upload_wandb", "exp07_todo1_upload_tool")
GT = _load("todo1_gputests", "exp07_todo1_gputests_tool")
FE, T = GT.FE, GT.T
SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
RESERVED = "fineweb_train_000018.bin"
A100 = "NVIDIA A100-SXM4-40GB"
B_TEST = 8 * SEQ  # b_B = 8: esttime's b_mb 8 divides it and 8 blocks fill N = 64
PROBE_N = 64
DUMP_K, LAST = 3, 4
UNIT = I.unit_name("gpucheck", 3, I.B_BIG, 1, "a100")
RID = I.run_id(UNIT, 1)
BLOCK_MBS = "4,8"


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_inputs(root):
    """train/ (2 training files and the val file), reserved/ (the first reserved file, PROBE_N + 6 sequences) and
    reserved_files.json, the same bytes every time (fixed seeds)."""
    rng = np.random.default_rng(3)
    data = root / "train"
    data.mkdir(parents=True)
    names = ["fineweb_train_000001.bin", "fineweb_train_000002.bin"]
    for n in names:
        write_shard(data / n, rng.integers(0, T.VOCAB_SIZE, size=2600))
    write_shard(data / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    res = root / "reserved"
    res.mkdir()
    write_shard(res / RESERVED, np.random.default_rng(5).integers(0, T.VOCAB_SIZE, size=SEQ * (PROBE_N + 6) + 9))
    js = root / "reserved_files.json"
    js.write_text(json.dumps({"train_files": names, "reserved": [
        {"name": RESERVED, "sha256": C.sha256_file(res / RESERVED)},
        {"name": "fineweb_train_000019.bin", "sha256": "0" * 64}]}))
    return SimpleNamespace(dir=data, reserved=res, json=js)


@pytest.fixture(scope="module")
def gc_run(tmp_path_factory):
    """gpucheck seed 1's shape at small size: line 3 (ns5, beta 0.95), B = 512 tokens, training microbatch 1,
    checkpoints at steps 1, 2 and 4, the dump of step 3."""
    root = tmp_path_factory.mktemp("gc_run")
    inputs = make_inputs(root / "inputs")
    run = dict(run_id=RID, polar="ns5", mu=0.95, batch_tokens=B_TEST, lr_ref=0.018, aux_mult=1.0, warmup_steps=0,
               seed=1, microbatch_seqs=1, max_steps=LAST, data_dir=str(inputs.dir), reserved_files=str(inputs.json),
               ewa_taus=[0.9], ewa_radius=["keep"], val_subset_m=8, val_microbatch_seqs=1, val_grid="ends",
               target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
               ckpt_grid=4, dump_step=DUMP_K)
    out = root / "out"
    old = T.GRID_T0
    T.GRID_T0 = 64
    try:
        res = T.run_all([T.validate_run(run, SEQ, VCS)], out, device=CPU, compile_on=False, process=dict(test=True),
                        code="", on_nonfinite="stop_process", resume_every="none", seq_len=SEQ, val_class_seqs=VCS,
                        restore_check="always")
    finally:
        T.GRID_T0 = old
    assert res.exit_code == 0 and all(r["status"] == "complete" for r in res), res
    folder = out / RID
    for rel in (f"ckpt/step{DUMP_K - 1:07d}.pt", f"ckpt/step{LAST:07d}.pt", f"dump_step{DUMP_K}.pt", "config.json"):
        assert (folder / rel).exists(), rel
    yield SimpleNamespace(root=root, inputs=inputs, folder=folder)
    for f in list(root.rglob("*.pt")):
        f.unlink()


def fake_env(monkeypatch, tmp_path, boot="boot-a100"):
    """EXP07_TEST mode under tmp_path/content, a mounted Drive, a boot id, short Drive limits, the torch wrapper and
    the test's probe size; probe() answers an A100 with no failures (its own checks are part 3b's tests)."""
    content = tmp_path / "content"
    (content / "drive").mkdir(parents=True, exist_ok=True)
    (content / "drive" / ".exp07_test_mounted").write_text("")
    bootf = tmp_path / "boot_id"
    bootf.write_text(boot + "\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    wrapper = bin_ / "torch_python"
    wrapper.write_text(f"#!{sys.executable}\n" + f'''import importlib.util, os, sys
import torch
def load(path, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod
args = [a for a in sys.argv[1:] if a != "-u"]
script, rest = args[0], args[1:]
load("{EXP / 'train_exp07.py'}", "exp07_train")
cpu = torch.device("cpu")
if script.endswith("todo1_gputests.py"):
    GT = load(script, "exp07_todo1_gputests_main")
    mbs = tuple(int(x) for x in os.environ["EXP07_TEST_BLOCK_MBS"].split(","))
    sys.exit(GT.main(rest, device=cpu, compile_on=False, seq_len={SEQ}, block_mbs=mbs))
FE = load(script, "exp07_figb_estimate")
sys.exit(FE.main(rest, n=int(os.environ["EXP07_TEST_PROBE_N"]), seq_len={SEQ}, compile_on=False, device=cpu))
''')
    wrapper.chmod(0o755)
    env = dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf),
               EXP07_TORCH_PYTHON=str(wrapper), EXP07_TEST_PROBE_N=str(PROBE_N), EXP07_TEST_PROBE_SEQ_LEN=str(SEQ),
               EXP07_TEST_BLOCK_MBS=BLOCK_MBS, EXP07_TEST_DRIVE_TIMEOUT_S="30")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    probes = []

    def probe():
        probes.append(1)
        return dict(failures=[], gpu_kind="a100", gpu_name=A100, test_mode=True)
    monkeypatch.setattr(R, "probe", probe)
    monkeypatch.setattr(I, "DUMP_STEP", DUMP_K)
    monkeypatch.setattr(I, "GPUCHECK_STEPS", LAST)
    return SimpleNamespace(content=content, drive=TC.default_drive(), boot=boot, probes=probes)


def session(env, units="25"):
    return R.session_begin(env.drive, units, "2026-12-23T09:00:00-05:00")


def install_inputs(env, inputs, *, setup_record=True):
    """setup's output in this runtime: the data and reserved folders, reserved_files.json here and on Drive, and a
    complete setup record of this machine with test 4 passed (the part 5 request, sec. 1.5: the checks before
    momtest and esttime read it)."""
    shutil.copytree(inputs.dir, TC.data_dir())
    shutil.copytree(inputs.reserved, TC.reserved_dir())
    shutil.copyfile(inputs.json, TC.reserved_json_local())
    TC.drive_write(TC.data_drive() / "reserved_files.json", inputs.json.read_text())
    if setup_record:
        folder, _ = TC.new_record_folder(env.drive, "setup", "a100")
        TC.drive_write(folder / "record.json", C.json_text(dict(
            record_id=folder.name, role="setup", gpu="a100", status="complete", boot_id=env.boot, test_mode=True,
            test4=dict(passed=True, tests=dict(a=dict(passed=True), b=dict(passed=True), c=dict(passed=True))))))


def mirror_rows(drive, rid, rows, name="mirror_log_20261223T000000Z.jsonl"):
    sup = Path(drive) / rid / "supervisor"
    sup.mkdir(parents=True, exist_ok=True)
    (sup / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def ok_row(rel, sha, step=1):
    return dict(file=rel, step=step, size=1, sha256=sha, seconds=0.1, result="ok")


def close_run(drive, rid, status="complete"):
    TC.drive_write(TC.ledger_path(drive, rid), C.json_text(dict(run_id=rid, status=status, segments=[],
                                                                heartbeats=[], batch_tokens=B_TEST)))


def install_run(env, gc, *, local=True):
    """The trained run as gpucheck seed 1 (A100): its folder local (or on Drive), its ledger complete, and the last ok
    copies of the four files in its supervisor's mirror log."""
    dst = (C.runs_root() if local else Path(env.drive)) / RID
    shutil.copytree(gc.folder, dst, dirs_exist_ok=True)
    rels = R.gpucheck_rels()
    mirror_rows(env.drive, RID, [ok_row(rel, C.sha256_file(dst / rel)) for rel in rels.values()])
    close_run(env.drive, RID)
    return dst


def walk_keys(x, out=None):
    out = set() if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(k)
            walk_keys(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            walk_keys(v, out)
    return out


# the names of materials and composites (figb_estimate): none may be a key of an esttime record
VALUE_KEYS = {"matrices", "eig", "tr_sqrt", "min_over_max", "clipped", "R_P", "row", "col", "chosen", "nu", "tr_row",
              "D0", "Di", "W_fro", "w_s1", "X", "Y", "Z", "sv_G", "sv_GA", "sv_GB", "E", "G_fro2", "GA_dot_GB",
              "sigma", "F", "a", "b", "ell", "s_min", "s_quantiles", "n_below", "ell_svd", "versions", "A", "A2",
              "B", "naganuma", "ceiling", "numerator_check", "euclid", "per_matrix", "kappa_w", "tr_Sigma",
              "bnd_factors", "rank_below_r"}


# ----------------------------------------------------------------------------- test 9: gpucheck seed 1's files

def fake_gpucheck(env, *, ckpt_index=True):
    """A gpucheck seed 1 (A100) folder on Drive with small files: their bytes are not checkpoints, only the hashes
    are tried here."""
    folder = Path(env.drive) / RID
    rels = R.gpucheck_rels()
    shas = {}
    for key, rel in rels.items():
        p = folder / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"{key} bytes".encode())
        shas[key] = C.sha256_file(p)
    if ckpt_index:
        (folder / "ckpt_index.jsonl").write_text("".join(json.dumps(dict(step=s, tokens=s * B_TEST, file=rels[k],
                                                                           size=1, sha256=shas[k], seconds=0.1)) + "\n"
                                                         for k, s in (("ckpt_prev", DUMP_K - 1), ("ckpt_last", LAST))))
    mirror_rows(env.drive, RID, [ok_row(rels[k], shas[k]) for k in rels])
    close_run(env.drive, RID)
    return folder, rels, shas


def test_09_gpucheck_files_returns_the_four_files_when_the_hashes_agree(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    folder, rels, shas = fake_gpucheck(env)
    got = R.gpucheck_files(env.drive)
    assert got["unit"] == UNIT and got["run_id"] == RID and tuple(got["files"]) == R.GPUCHECK_KEYS
    assert rels == dict(dump="dump_step3.pt", ckpt_prev="ckpt/step0000002.pt", ckpt_last="ckpt/step0000004.pt",
                        config="config.json")
    for key, f in got["files"].items():
        assert f["rel"] == rels[key] and f["path"] == str(folder / rels[key]) and f["sha256"] == shas[key]
        assert f["mirror_row"]["sha256"] == shas[key]
        assert ("index_row" in f) == key.startswith("ckpt")
    assert got["files"]["ckpt_last"]["index_row"]["step"] == LAST
    # a local copy is used first (the folder of the run on this machine)
    local = C.runs_root() / RID / rels["dump"]
    local.parent.mkdir(parents=True)
    shutil.copyfile(folder / rels["dump"], local)
    assert R.gpucheck_files(env.drive, ("dump",))["files"]["dump"]["path"] == str(local)


def test_09_gpucheck_files_refuses(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    folder, rels, shas = fake_gpucheck(env)
    # the file is not the last ok copy
    (folder / rels["config"]).write_bytes(b"changed")
    with pytest.raises(C.Refused, match=r"config\.json: SHA-256 .*, mirror_log has"):
        R.gpucheck_files(env.drive)
    (folder / rels["config"]).write_bytes(b"config bytes")
    R.gpucheck_files(env.drive)
    # a checkpoint whose ckpt_index.jsonl row has another SHA-256, or no row
    idx = folder / "ckpt_index.jsonl"
    rows = C.read_jsonl(idx)
    rows[1]["sha256"] = "f" * 64
    idx.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(C.Refused, match=r"step0000004\.pt: SHA-256 .*, ckpt_index\.jsonl has f{64}"):
        R.gpucheck_files(env.drive)
    idx.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(C.Refused, match=r"ckpt_index\.jsonl has no row of ckpt/step0000004\.pt"):
        R.gpucheck_files(env.drive)
    assert R.gpucheck_files(env.drive, ("dump", "config", "ckpt_prev"))["files"]["ckpt_prev"]["sha256"] == \
        shas["ckpt_prev"]
    idx.write_text("".join(json.dumps(dict(step=st, file=rels[k], sha256=shas[k])) + "\n"
                           for k, st in (("ckpt_prev", DUMP_K - 1), ("ckpt_last", LAST))))
    R.gpucheck_files(env.drive)
    # no ok copy in the mirror logs
    mirror_rows(env.drive, RID, [ok_row(rels[k], shas[k]) for k in rels if k != "ckpt_last"]
                + [dict(ok_row(rels["ckpt_last"], shas["ckpt_last"]), result="failed")])
    with pytest.raises(C.Refused, match=r"no ok copy of ckpt/step0000004\.pt"):
        R.gpucheck_files(env.drive)
    mirror_rows(env.drive, RID, [ok_row(rels[k], shas[k]) for k in rels])
    # the file is neither local nor on Drive
    (folder / rels["dump"]).unlink()
    with pytest.raises(C.Refused, match=r"dump_step3\.pt is neither local nor on Drive"):
        R.gpucheck_files(env.drive)
    (folder / rels["dump"]).write_bytes(b"dump bytes")
    # the last attempt is not complete
    close_run(env.drive, RID, "running")
    with pytest.raises(C.Refused, match=r"its last attempt is running, not complete"):
        R.gpucheck_files(env.drive)
    close_run(env.drive, RID)
    rid2 = I.run_id(UNIT, 2)
    close_run(env.drive, rid2, "interrupted")
    with pytest.raises(C.Refused, match=r"its last attempt is interrupted, not complete"):
        R.gpucheck_files(env.drive)


def test_09_ns5gpu_real_is_unchanged(tmp_path, monkeypatch):
    """real_dump keeps part 3's form (path, sha256, run_id, mirror_row), and ns5gpu real passes that dump to its
    child and records it as before; the child is replaced by a function that writes its out file."""
    env = fake_env(monkeypatch, tmp_path)
    folder, rels, shas = fake_gpucheck(env, ckpt_index=False)  # real reads only the dump
    rd = R.real_dump(env.drive)
    assert rd == dict(path=str(folder / rels["dump"]), sha256=shas["dump"], run_id=RID,
                      mirror_row=ok_row(rels["dump"], shas["dump"]))
    calls = []
    real_run = R.subprocess.run

    def fake_run(cmd, **kw):
        if str(R.GPUTESTS) not in cmd:  # git and the rest: the real subprocess.run (one module for all the tools)
            return real_run(cmd, **kw)
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(json.dumps(dict(part=cmd[cmd.index("--part") + 1], passed=True, worst={})))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(R.subprocess, "run", fake_run)
    C.runtime_id(create=True)
    assert R.ns5gpu("random", env.drive) == 0
    assert R.ns5gpu("real", env.drive) == 0
    assert calls[0][:2] == [sys.executable, "-u"] and "--dump" not in calls[0]
    assert calls[1][calls[1].index("--dump") + 1] == rd["path"] and calls[1][3:6] == ["ns5", "--part", "real"]
    rec = TC.latest_record(env.drive, "ns5gpu")
    assert set(rec["parts"]) == {"random", "real"} and rec["status"] == "complete"
    assert rec["parts"]["real"]["dump"] == rd and rec["parts"]["random"]["dump"] is None
    # a changed dump is refused, as before
    (folder / rels["dump"]).write_bytes(b"other")
    with pytest.raises(C.Refused, match=r"mirror_log has"):
        R.real_dump(env.drive)


# ----------------------------------------------------------------------------- test 10: momtest's judges

def test_10_momtest_judges():
    # (a): e11 = 0 asks e_a <= 1e-6; else e_a <= 10 e11
    assert GT.judge_a(0.0, 0.0) and GT.judge_a(1e-6, 0.0) and not GT.judge_a(1.0000001e-6, 0.0)
    assert GT.judge_a(1e-3, 1e-4) and not GT.judge_a(1.0000001e-3, 1e-4) and GT.judge_a(0.0, 1e-9)
    assert not GT.judge_a(1e-6, 1e-8)  # the factor 10, not the 1e-6 floor, when e11 > 0
    # (b): both within 1e-6, the bound included
    assert GT.judge_b(1e-6, 1e-6) and GT.judge_b(0.0, 0.0)
    assert not GT.judge_b(1.0000001e-6, 0.0) and not GT.judge_b(0.0, 1.0000001e-6)
    # (c): e_c >= 10 e_a, the bound included
    assert GT.judge_c(1e-2, 1e-3) and not GT.judge_c(0.99999e-2, 1e-3) and GT.judge_c(1e-9, 0.0)
    assert (GT.MOMTEST_TOL, GT.MOMTEST_FACTOR, GT.MOMTEST_BLOCK_MBS) == (1e-6, 10, (8, 32))
    # the relative difference of the 48 matrices joined: Frobenius in float64
    a = {"x": torch.ones(2, 2), "y": torch.zeros(3)}
    b = {"x": torch.full((2, 2), 2.0), "y": torch.ones(3)}
    assert GT.rel_diff(a, b) == pytest.approx(math.sqrt(4 + 3) / math.sqrt(16 + 3), rel=1e-15)


# ----------------------------------------------------------------------------- test 11: momtest end to end

MOMTEST_LINES = [r"^units used by stage 1's sessions: [0-9.]+$", r"^rows of todo1\.md's cost table not finished: .+$",
                 r"^used \+ not finished = [0-9.]+ \(cap 30\)$", r"^momtest: complete, passed True; record .+$",
                 r"^\(a\) e_a 0\.000e\+00, e11 0\.000e\+00: passed$",
                 r"^\(b\) M [0-9.]+e[-+][0-9]+, C [0-9.]+e[-+][0-9]+: passed$",
                 r"^\(c\) step 4 [0-9.]+e[-+][0-9]+: passed$",
                 r"^\(d\) b_mb 4 [0-9.]+e[-+][0-9]+, b_mb 8 [0-9.]+e[-+][0-9]+$",
                 r"^\(e\) params bit-equal True, momentum bit-equal True$"]


@SLOW
def test_11_momtest_passes_on_a_small_gpucheck_run(gc_run, tmp_path, monkeypatch, capsys):
    env = fake_env(monkeypatch, tmp_path)
    install_inputs(env, gc_run.inputs)
    install_run(env, gc_run)
    session(env)
    capsys.readouterr()
    assert R.momtest(env.drive, "25") == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == len(MOMTEST_LINES) and all(re.match(p, x) for p, x in zip(MOMTEST_LINES, lines)), lines
    rec = TC.latest_record(env.drive, "momtest")
    assert rec["record_id"] == "exp07-todo1-momtest_a1" and rec["role"] == "momtest" and rec["attempt"] == 1
    assert rec["status"] == "complete" and rec["passed"] is True and rec["exit_code"] == 0
    files = R.gpucheck_files(env.drive, ("config", "ckpt_prev", "dump"))["files"]
    assert rec["inputs"] == {k: dict(run_id=RID, file=f["rel"], sha256=f["sha256"]) for k, f in files.items()}
    r = rec["result"]
    with capsys.disabled():
        measured("test 11 momtest (a) (b) (c) (d) (e)", {k: r[k] for k in "abcde"})
    assert r["step"] == DUMP_K and r["run_id"] == RID and r["batch_tokens"] == B_TEST and r["beta"] == 0.95
    assert r["compiled"] is False and r["device"] == "cpu"
    assert r["precision"]["float32_matmul_precision"] == "highest"
    assert r["a"]["e11"] == 0.0 and r["a"]["e_a"] == 0.0 and r["a"]["passed"]  # the CPU is deterministic
    assert r["b"]["rel_M"] <= 1e-6 and r["b"]["rel_C"] <= 1e-6 and r["b"]["passed"]
    assert r["c"]["e_c"] > 0.01 and r["c"]["passed"]
    assert set(r["d"]) == {"4", "8"} and r["e"] == dict(params_equal=True, momentum_equal=True, params_unequal=[],
                                                         momentum_unequal=[])
    # the torch process hashed the same three files (its keys: config, ckpt, dump)
    assert {k: v["sha256"] for k, v in r["inputs"].items()} == dict(
        config=files["config"]["sha256"], ckpt=files["ckpt_prev"]["sha256"], dump=files["dump"]["sha256"])
    assert env.probes == [1]
    # the summary reads it as test 2 and finds test 1 real's dump is not there yet
    t2 = K.test2(env.drive)
    assert t2["passed"] is True and t2["dump"] == dict(run_id=RID, sha256=files["dump"]["sha256"])
    assert K.dump_link(K.test1(env.drive), t2) == K.NOT_YET


@SLOW
def test_11_momtest_fails_when_the_dump_is_not_the_training_step(gc_run, tmp_path):
    """momtest's function on changed dumps: M x (1 + 1e-3) fails (b); G_raw replaced by step 4's gradient at the same
    weights fails (a)."""
    dump = torch.load(gc_run.folder / f"dump_step{DUMP_K}.pt", map_location="cpu", weights_only=True)
    cfg = gc_run.folder / "config.json"
    ckpt = gc_run.folder / f"ckpt/step{DUMP_K - 1:07d}.pt"
    kw = dict(device=CPU, compile_on=False, seq_len=SEQ, block_mbs=())

    def run_with(d, name):
        path = tmp_path / name
        torch.save(d, path)
        return GT.momtest(cfg, ckpt, path, gc_run.inputs.dir, gc_run.inputs.json, DUMP_K, **kw)
    base = run_with(dump, "same.pt")
    assert base["passed"] and base["d"] == {}
    m = dict(dump, M={n: v * (1 + 1e-3) for n, v in dump["M"].items()})
    got = run_with(m, "m_scaled.pt")
    measured("test 11 M x (1 + 1e-3): (b)", got["b"])
    assert got["a"]["passed"] and not got["b"]["passed"] and got["passed"] is False
    assert got["b"]["rel_M"] == pytest.approx(1e-3, rel=1e-3)
    # step 4's batch at the checkpoint's weights: another step's gradient in place of G_raw
    model = T.build_model(CPU, False)
    named = FE.muonh_named(model)
    FE.put_params(model, FE.load_ckpt(ckpt)["params"])
    train = T.check_data(gc_run.inputs.dir, gc_run.inputs.json)
    files = [gc_run.inputs.dir / n for n in T.data_order(train, 1)]
    x, y = T.TokenStream(files, B_TEST, SEQ, CPU, start=DUMP_K * B_TEST).next_batch()
    other = FE.gradients(model, named, x, y, 1)
    g = dict(dump, G_raw={n: other[n].detach().cpu() for n in dump["G_raw"]})
    got = run_with(g, "g_other.pt")
    measured("test 11 G_raw of step 4: (a)", got["a"])
    assert not got["a"]["passed"] and got["a"]["e_a"] > 1e-2 and got["passed"] is False


# ----------------------------------------------------------------------------- test 12: esttime end to end

ESTTIME_LINE = re.compile(r"^(esttime p(8|32): (complete|failed|tool_error)|seconds_total: ([0-9]+\.[0-9]{3}|-)|"
                          r"seconds_first_microbatch: ([0-9]+\.[0-9]{3}|-)|"
                          r"max_gpu_memory_allocated_bytes: ([0-9]+|-))$")


def test_12_esttime_keys_are_the_time_modes():
    assert R.ESTTIME_TIME_KEYS == FE.TIME_KEYS
    assert set(R.ESTTIME_KEYS) >= {"time", "ckpt_sha256", "probe_seqs_sha256", "reserved_file_sha256", "probe",
                                   "exit_code", "exception_type", "exception_text"}
    assert not set(R.ESTTIME_KEYS) & VALUE_KEYS


@SLOW
def test_12_esttime_keeps_no_values_and_checks_probe_seqs(gc_run, tmp_path, monkeypatch, capsys):
    env = fake_env(monkeypatch, tmp_path)
    install_inputs(env, gc_run.inputs)
    install_run(env, gc_run)
    session(env)
    capsys.readouterr()
    shared, local = TC.data_drive() / "probe_seqs.json", TC.data_root() / "probe_seqs.json"
    assert not shared.exists() and not local.exists()
    assert R.esttime(env.drive, 8, "25") == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4 and all(ESTTIME_LINE.match(x) for x in lines) and lines[0] == "esttime p8: complete", lines
    assert lines[3] == "max_gpu_memory_allocated_bytes: -"  # the CPU
    rec = TC.latest_record(env.drive, "esttime", "p8")
    assert tuple(rec) == R.ESTTIME_KEYS and rec["record_id"] == "exp07-todo1-esttime_p8_a1"
    assert rec["status"] == "complete" and rec["exit_code"] == 0 and rec["exception_type"] is None
    assert not walk_keys(rec) & VALUE_KEYS
    assert tuple(rec["time"]) == FE.TIME_KEYS and set(rec["time"]["stages"]) == set(FE.STAGES)
    assert rec["time"]["settings"] == dict(n=PROBE_N, b_mb=8, R=PROBE_N // 8, b_B=8, n_blocks=8, n_matrices=48,
                                           compiled=False)
    with capsys.disabled():
        measured("test 12 esttime p8 (CPU) stages s, total s", (rec["time"]["stages"], rec["time"]["seconds_total"]))
        measured("test 12 material_bytes (48 matrices of #37's shapes)", rec["time"]["material_bytes"])
    ck = R.gpucheck_files(env.drive, ("ckpt_last",))["files"]["ckpt_last"]
    assert rec["ckpt"] == dict(run_id=RID, file="ckpt/step0000004.pt") and rec["ckpt_sha256"] == ck["sha256"]
    assert rec["reserved_file"] == RESERVED and rec["reserved_file_sha256"] == C.sha256_file(TC.reserved_dir() /
                                                                                              RESERVED)
    # probe_seqs.json made by figb_probe's rule, on Drive and here, the same bytes
    want = FP.record_text(FP.make_record(TC.reserved_dir(), TC.reserved_json_local(), n=PROBE_N, seq_len=SEQ))
    assert shared.read_text() == local.read_text() == want and rec["probe_seqs_sha256"] == C.sha256_file(local)
    # nothing the child wrote is left in the temp folder
    assert not list(C.tmp_dir().glob("esttime_*"))
    # the second time Drive's file is checked against the bytes made here (p32 fails in the child: N 64 gives R 2)
    before = shared.stat().st_mtime_ns
    local.unlink()
    assert R.esttime(env.drive, 32, "25") == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4 and all(ESTTIME_LINE.match(x) for x in lines) and lines[0] == "esttime p32: failed", lines
    rec32 = TC.latest_record(env.drive, "esttime", "p32")
    assert tuple(rec32) == R.ESTTIME_KEYS and rec32["record_id"] == "exp07-todo1-esttime_p32_a1"
    assert rec32["exit_code"] == 1 and rec32["exception_type"] == "ValueError"
    assert rec32["exception_text"] == "N 64 with b_mb 32: R must be a multiple of 4 and at least 8 (P = N/4, N/2, N)"
    assert shared.stat().st_mtime_ns == before and local.read_text() == want
    # Drive's bytes differ: tool_error, nothing is started
    shared.write_text(want + " ")
    assert R.esttime(env.drive, 8, "25") == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["esttime p8: tool_error", "seconds_total: -", "seconds_first_microbatch: -",
                     "max_gpu_memory_allocated_bytes: -"]
    bad = TC.latest_record(env.drive, "esttime", "p8")
    assert bad["record_id"] == "exp07-todo1-esttime_p8_a2" and tuple(bad) == R.ESTTIME_KEYS
    assert bad["exception_type"] == "ToolError" and "differs from the probe_seqs.json rebuilt" in bad[
        "exception_text"] and bad["exit_code"] is None and bad["time"] is None
    # the summary's 測ること 7 reads the latest of each
    est = K.esttime(env.drive)
    assert est["p8"]["status"] == "tool_error" and est["p32"]["status"] == "failed"


# ----------------------------------------------------------------------------- test 13: the checks before

def sessions_with(env, used):
    session(env, "25")
    R.session_end(env.drive, str(Decimal(25) - Decimal(used)))
    return session(env, str(Decimal(25) - Decimal(used)))


def no_records(drive):
    return not list(Path(drive).glob("exp07-todo1-momtest_*")) and not list(Path(drive).glob("exp07-todo1-esttime_*"))


def test_13_neither_starts_above_30_units(tmp_path, monkeypatch, capsys):
    """11.5 used before + the 6 rows not finished (18.5) = 30.0: both go on to the probe (momtest shows start's
    lines, esttime keeps to its four); 0.1 more used in this session, 30.1 > 30: neither starts and start's lines are
    shown (esttime's too)."""
    env = fake_env(monkeypatch, tmp_path)
    sessions_with(env, "11.5")
    capsys.readouterr()

    def stop_at_probe():
        env.probes.append(1)
        raise C.Refused("stop here")
    monkeypatch.setattr(R, "probe", stop_at_probe)
    for call in (lambda: R.momtest(env.drive, "13.5"), lambda: R.esttime(env.drive, 8, "13.5")):
        with pytest.raises(C.Refused, match="stop here"):
            call()
    out = capsys.readouterr().out
    assert out.count("used + not finished = 30.0 (cap 30)") == 1 and "nothing starts" not in out
    assert env.probes == [1, 1] and no_records(env.drive)
    for call in (lambda: R.momtest(env.drive, "13.4"), lambda: R.esttime(env.drive, 8, "13.4"),
                 lambda: R.esttime(env.drive, 32, "13.4")):
        assert call() == 3
        out = capsys.readouterr().out
        assert "used + not finished = 30.1 (cap 30)" in out and "timing_l4 -> timing65k_line2 -> gpucheck_l4" in out
    assert env.probes == [1, 1] and no_records(env.drive)


def test_13_a_process_here_an_l4_or_no_setup_stops_both(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    session(env)
    calls = (lambda: R.momtest(env.drive, "25"), lambda: R.esttime(env.drive, 8, "25"))
    monkeypatch.setattr(R, "processes_here", lambda: ["20261223T000000Z"])
    for call in calls:
        with pytest.raises(C.Refused, match="a todo1 process still runs here"):
            call()
    monkeypatch.setattr(R, "processes_here", lambda: [])
    monkeypatch.setattr(R, "probe", lambda: dict(failures=[], gpu_kind="l4", gpu_name="NVIDIA L4"))
    for call in calls:
        with pytest.raises(C.Refused, match="runs on an A100, this GPU is NVIDIA L4"):
            call()
    monkeypatch.setattr(R, "probe", lambda: dict(failures=[], gpu_kind="a100", gpu_name=A100))
    for call in calls:
        with pytest.raises(C.Refused, match="setup: .*run setup in this runtime"):
            call()
    # setup's files without a complete setup record of this machine
    inputs = make_inputs(tmp_path / "inputs")
    install_inputs(env, inputs, setup_record=False)
    for call in calls:
        with pytest.raises(C.Refused, match="setup: no complete setup record of this machine"):
            call()
    assert no_records(env.drive)
    # a run that stops stage 1 for a talk
    close_run(env.drive, I.run_id(I.unit_name("timing", 1, 65536, 1, "a100"), 1), "nonfinite")
    for call in calls:
        with pytest.raises(C.Refused, match="stage 1 stops for a talk"):
            call()
    assert no_records(env.drive)


# ----------------------------------------------------------------------------- test 14: the summary

def fake_records(env, *, real_sha="d" * 64, mom_sha="d" * 64, probes=("p8",)):
    ns, _ = TC.new_record_folder(env.drive, "ns5gpu")
    dump = dict(path="/x/dump_step109.pt", sha256=real_sha, run_id=RID, mirror_row={})
    TC.drive_write(ns / "record.json", C.json_text(dict(record_id=ns.name, role="ns5gpu", status="complete", parts=dict(
        random=dict(status="complete", passed=True, result=dict(worst={"ns5": 1e-7})),
        real=dict(status="complete", passed=True, dump=dump, result=dict(worst={"ns5": 2e-7}, gains=dict(
            matrices=[], max=dict(a_rel=1e-7, b_rel=2e-7, ell_rel=3e-7))))))))
    mt, _ = TC.new_record_folder(env.drive, "momtest")
    TC.drive_write(mt / "record.json", C.json_text(dict(
        record_id=mt.name, role="momtest", status="complete", passed=True,
        inputs=dict(dump=dict(run_id=RID, file="dump_step109.pt", sha256=mom_sha)),
        result=dict(a=dict(e_a=1e-8, e11=1e-8, passed=True), b=dict(rel_M=0.0, rel_C=1e-9, passed=True),
                    c=dict(e_c=0.5, passed=True), d={"8": 1e-7, "32": 1e-7},
                    e=dict(params_equal=True, momentum_equal=True), passed=True))))
    for p in probes:
        et, _ = TC.new_record_folder(env.drive, "esttime", p)
        rec = dict.fromkeys(R.ESTTIME_KEYS)
        rec.update(record_id=et.name, role="esttime", gpu=p, status="complete", time=dict(
            stages={s: 1.0 for s in FE.STAGES}, seconds_total=10.0 * int(p[1:]),
            gpu_memory=dict(max_allocated=2 ** 30, max_reserved=2 ** 31)))
        TC.drive_write(et / "record.json", C.json_text(rec))


def measures_6_8_9(env):
    """The part 5 request, sec. 1.2: 測ること 6, 8 and 9 recorded, so that criterion 1's not_yet here is 測ること 7's
    alone: a closed session of each GPU kind (start and end readings) with its complete setup record (the 21 token
    counts, test 4 passed), and the notebook's three drive --when records."""
    for gpu, sid, whens in (("a100", "20261223T140000Z", ("gpucheck_before", "gpucheck_after")),
                            ("l4", "20261224T020000Z", ("l4_start",))):
        TC.drive_write(TC.session_path(env.drive, sid), C.json_text(dict(
            session_id=sid, closed=True, purchases=[], drops=[], readings=[
                dict(kind="start", units="50", at="2026-12-23T14:00:00Z", epoch=1.0),
                dict(kind="end", units="45", at="2026-12-23T16:00:00Z", epoch=2.0)])))
        folder, _ = TC.new_record_folder(env.drive, "setup", gpu)
        TC.drive_write(folder / "record.json", C.json_text(dict(
            record_id=folder.name, role="setup", gpu=gpu, status="complete", session_id=sid, probe=dict(gpu_kind=gpu),
            tokens={n: 10 ** 8 for n in TC.DATA_FILES}, train_tokens=17 * 10 ** 8, train_tokens_ok=True,
            reserved=dict(train_files=[], reserved=[dict(name=n, sha256="0" * 64) for n in TC.RESERVED]),
            test4=dict(passed=True, tests={}))))
        folder, _ = TC.new_record_folder(env.drive, "drivecheck", gpu)
        TC.drive_write(folder / "record.json", C.json_text(dict(
            record_id=folder.name, role="drivecheck", gpu=gpu, parts={}, drive_usage=[
                dict(when=w, at="2026-12-23T14:10:00Z", storage_quota={}, trashed=dict(count=0, bytes=0, files=[]))
                for w in whens])))


def test_14_the_summary_shows_test_2_measure_7_and_the_dump_mark(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(K, "safe_commit", lambda: "test")
    fake_records(env)
    measures_6_8_9(env)
    res = K.summarize(env.drive)
    t2 = res["tests"]["test2"]
    assert t2["passed"] is True and t2["a"]["e_a"] == 1e-8 and t2["d"] == {"8": 1e-7, "32": 1e-7}
    assert t2["e"]["params_equal"] is True and t2["record"] == "exp07-todo1-momtest_a1"
    assert res["esttime"]["p8"]["seconds_total"] == 80.0 and res["esttime"]["p32"] == K.NOT_YET
    assert res["dump_link"]["same"] is True
    assert res["tests"]["test1"]["real"]["gains"] == dict(a_rel=1e-7, b_rel=2e-7, ell_rel=3e-7)
    c1 = res["criteria"]["1 測ること1〜9"]
    assert c1["passed"] is False and c1["not_yet"] == ["測ること7 (esttime_p32)"]
    md = K.markdown(res)
    assert "- p8: complete, 合計 80 s, 最大allocated 1024 MiB" in md and "- p32: まだない" in md
    assert "テスト1の実際の入力とテスト2のdump: 同じ" in md
    # both esttime records complete: 測ること 7 no longer keeps criterion 1 open
    fake_records(env, probes=("p32",))
    res = K.summarize(env.drive)
    c1 = res["criteria"]["1 測ること1〜9"]
    assert c1["not_yet"] == [] and c1["passed"] is (not c1["missing_runs"])
    # a momtest on another dump: marked, not judged
    fake_records(env, mom_sha="e" * 64, probes=())
    res = K.summarize(env.drive)
    assert res["dump_link"]["same"] is False and res["dump_link"]["test2"]["sha256"] == "e" * 64
    assert "テスト1の実際の入力とテスト2のdump: **違う**" in K.markdown(res)
    # no momtest record: test 2 is not there yet
    for f in Path(env.drive).glob("exp07-todo1-momtest_*"):
        shutil.rmtree(f)
    res = K.summarize(env.drive)
    assert res["tests"]["test2"] == K.NOT_YET and res["dump_link"] == K.NOT_YET
    assert res["criteria"]["2 テスト1〜5"]["passed"] is False


# ----------------------------------------------------------------------------- test 15: W&B

def test_15_wandb_offline_momtest_and_esttime(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    for k in list(os.environ):
        if k.startswith("WANDB_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "unused"))
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    for k in ("WANDB_CACHE_DIR", "WANDB_CONFIG_DIR", "WANDB_DATA_DIR", "WANDB_ARTIFACT_DIR"):
        monkeypatch.setenv(k, str(tmp_path / k.lower()))
    fake_records(env, probes=("p8", "p32"))
    for f in Path(env.drive).glob("exp07-todo1-*/record.json"):
        rec = C.read_json(f)
        rec["test_mode"] = True
        TC.drive_write(f, C.json_text(rec))
    seen = []
    real = U.wandb_init

    def spy(**kw):
        run = real(**kw)
        seen.append(dict(kw=kw, name=run.name, id=run.id, group=run.group, job_type=run.job_type,
                         config=dict(run.config)))
        return run
    monkeypatch.setattr(U, "wandb_init", spy)
    assert U.upload_all(env.drive) == 0
    assert [(s["name"], s["id"], s["group"], s["job_type"]) for s in seen] == [
        ("exp07-todo1-ns5gpu_a1", "exp07-todo1-ns5gpu_a1", "exp07-todo1", "ns5gpu"),
        ("exp07-todo1-momtest_a1", "exp07-todo1-momtest_a1", "exp07-todo1", "momtest"),
        ("exp07-todo1-esttime_p8_a1", "exp07-todo1-esttime_p8_a1", "exp07-todo1", "esttime"),
        ("exp07-todo1-esttime_p32_a1", "exp07-todo1-esttime_p32_a1", "exp07-todo1", "esttime")]
    mom = C.read_json(Path(env.drive) / "exp07-todo1-momtest_a1" / "record.json")
    assert seen[1]["config"]["result"]["a"] == mom["result"]["a"] and seen[1]["config"]["passed"] is True
    est = C.read_json(Path(env.drive) / "exp07-todo1-esttime_p32_a1" / "record.json")
    assert seen[3]["config"]["time"]["seconds_total"] == 320.0 and seen[3]["config"]["gpu"] == "p32"
    assert seen[3]["config"]["record_id"] == "exp07-todo1-esttime_p32_a1" and seen[3]["config"]["role"] == "esttime"
    assert set(seen[3]["config"]) <= set(est) - {"wandb_status", "wandb_url", "wandb_error"}
    assert mom["wandb_status"] == "ok" and est["wandb_status"] == "ok"
    seen.clear()
    assert U.upload_all(env.drive) == 0 and seen == []


# ----------------------------------------------------------------------------- test 16: the notebook

def test_16_the_notebook_has_a4_in_order_and_a3_without_test_1():
    path = EXP / "notebooks" / "todo1_colab.ipynb"
    nb = json.loads(path.read_text())
    assert json.dumps(nb, indent=1, ensure_ascii=False) + "\n" == path.read_text()
    src = ["".join(c["source"]) for c in nb["cells"]]
    kinds = [c["cell_type"] for c in nb["cells"]]
    a3 = src.index("## A3. 時間のrun（65,536）、detprobe、中断と再開")
    head = "## A4. 推定のテストと時間（momtest、テスト1の実際の入力、esttime）"
    a4 = next(i for i, s in enumerate(src) if s.startswith(head))
    a5 = next(i for i, s in enumerate(src) if s.startswith("## A5."))
    assert a3 < a4 < a5 and not any("部分4で足す" in s for s in src)
    run = "!python -u /content/optim-cbs/experiments/exp07_colab_abcd/todo1_run.py"
    want = [f'UNITS_NOW = ""\n{run} momtest --units-now {{UNITS_NOW}}', f"{run} ns5gpu --part real",
            f'UNITS_NOW = ""\n{run} esttime --probe 8 --units-now {{UNITS_NOW}}',
            f'UNITS_NOW = ""\n{run} esttime --probe 32 --units-now {{UNITS_NOW}}']
    code = [i for i in range(a4, a5) if kinds[i] == "code"]
    assert [src[i] for i in code] == want
    heads = ["### A4-1. テスト2（`momtest`）", "### A4-2. テスト1のうち実際の入力（`ns5gpu --part real`）",
             "### A4-3. 推定1回の時間（`esttime --probe 8`：測ること7）",
             "### A4-4. 推定1回の時間（`esttime --probe 32`：測ること7）"]
    for i, h in zip(code, heads):
        assert kinds[i - 1] == "markdown" and src[i - 1].startswith(h) and "正常なら" in src[i - 1]
    for i in code[2:]:
        assert "推定の値は表示も記録もしない（`todo1.md`）" in src[i - 1]
    # nothing of test 1's real input left in A3
    assert not any("ns5gpu" in s or "テスト1" in s for s in src[a3:a4])
    assert sum(s == f"{run} ns5gpu --part real" for s in src) == 1


# ----------------------------------------------------------------------------- test 17: ns5gpu real's gains

def test_17_ns5gpu_gains_are_records_of_differences_only():
    g = torch.Generator().manual_seed(11)
    mats = [(f"m{k}", torch.randn(*shape, generator=g) * scale)
            for k, (shape, scale) in enumerate((((384, 384), 1.0), ((1536, 384), 0.02), ((384, 1536), 30.0)))]
    res = GT.gains_check(mats)
    measured("test 17 gains max relative differences", res["max"])
    assert set(res) == {"matrices", "max"} and [r["name"] for r in res["matrices"]] == ["m0", "m1", "m2"]
    assert all(set(r) == {"name", "a_rel", "b_rel", "ell_rel"} for r in res["matrices"])
    assert all(0 <= v <= 1e-5 for v in res["max"].values())
    # no a, b or l itself in the record
    text = json.dumps(res)
    for _, c in mats:
        k = FE.block_constants(c, "ns5")
        for x in ("a", "b", "ell"):
            for form in (repr(k[x]), f"{k[x]:.6g}", f"{k[x]:.4g}"):
                assert form not in text, (x, form)
