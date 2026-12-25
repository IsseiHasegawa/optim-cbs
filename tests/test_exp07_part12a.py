"""exp07 part 12, commit 22 (the request of 2026-12-24, sec. 2.8, with the answers of the same day to its 2.5 and 2.6):
train_exp07.py's two resume slots. CPU only, no GPU, no network, compile off.

The runs are small, as in test_exp07_part2.py: seq_len 64, one sequence a step, a val of 16 sequences (2 per class),
and GRID_T0 64 tokens where a run is on the token grid. A resume state of #37's full-size model is about 0.7 GB, so
the fixtures delete their .pt files when they end. Test 1 reads train_exp07.py of e791d43 with git show (nothing is
written in the tree). This file imports no other part's test file: the helpers it shares with part 2 are copied.
Tests that train are marked SLOW and skipped with EXP07_QUICK=1. Tolerances are the request's and are not loosened.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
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
TRAIN = EXP / "train_exp07.py"
BASE_COMMIT = "e791d43"
TRAIN_BEFORE_SHA256 = "45281f6904603867ad231862107547a21ca46189839b025c40441570f604a7e2"  # train_exp07.py at e791d43
CPU = torch.device("cpu")
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")


def _load_train():
    # an explicit path and a name used nowhere else, so no other copy can be imported in its place
    spec = importlib.util.spec_from_file_location("exp07_part12a_train_exp07", TRAIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load_train()
R1 = _load("todo1_run", "exp07_todo1_run_tool")  # its mirror_ok_rows is what drivecheck reads
SEQ = 64
VCS = 2
B = SEQ
T0 = 64
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30


def measured(label, value):
    print(f"MEASURED {label}: {value}")


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_data(root, sizes, *, seed=0):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(root / names[-1], rng.integers(0, M.VOCAB_SIZE, size=n))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, M.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names,
                              "reserved": [{"name": "fineweb_train_000099.bin", "sha256": "0" * 64}]}))
    return SimpleNamespace(dir=root, json=js, names=names)


BASE = dict(polar="ns5", mu=0.95, batch_tokens=B, lr_ref=0.018, aux_mult=1.0, warmup_steps=0, seed=1, microbatch_seqs=1,
            max_steps=2, ewa_taus=[0.9], ewa_radius=["keep"], val_subset_m=8, val_microbatch_seqs=1, val_grid="ends",
            target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
            ckpt_grid=None)


def raw_spec(rid, data, **kw):
    r = dict(BASE, run_id=rid, data_dir=str(data.dir), reserved_files=str(data.json))
    r.update(kw)
    return r


def spec(rid, data, **kw):
    return M.validate_run(raw_spec(rid, data, **kw), SEQ, VCS)


def run_all(runs, out, **kw):
    kw.setdefault("on_nonfinite", "stop_process")
    kw.setdefault("resume_every", "none")
    return M.run_all(runs, out, device=CPU, compile_on=False, process=dict(test=True), code="", seq_len=SEQ,
                     val_class_seqs=VCS, restore_check="always", **kw)


def rows(path):
    return M.read_jsonl(path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files_of(d):
    d = Path(d)
    return sorted(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file()) if d.is_dir() else []


def listing(d):
    """Every file under d with its SHA-256: a folder that nothing changed has the same listing."""
    return {rel: file_sha(Path(d) / rel) for rel in files_of(d)}


def no_seconds(rs):
    out = []
    for r in rs:
        r = {k: v for k, v in r.items() if k not in ("seconds", "train_time_s")}
        r["versions"] = {name: None if e is None else {k: v for k, v in e.items() if k != "seconds"}
                         for name, e in r["versions"].items()}
        out.append(r)
    return out


MIN = 60.0  # _state_clock counts seconds, as time.monotonic does


def stop_at(event, step):
    def hook(e, s):
        if (e, s) == (event, step):
            raise KeyboardInterrupt
    return hook


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


def state_rows(path):
    """state_index.jsonl's rows of the slots, as (step, slot, trigger)."""
    return [(r["step"], r["slot"], r["trigger"]) for r in rows(path) if r.get("kind") != "blank" and "slot" in r]


def last_val(path):
    """The losses of every version in the run's last val row (not extra_val's)."""
    main = [r for r in rows(path) if "extra" not in r["kinds"]]
    return main[-1]["step"], {v: (None if e is None else e["loss"]) for v, e in main[-1]["versions"].items()}


def flip_a_byte(path):
    """A slot whose bytes changed (in the middle, among the tensors' bytes): load_resume_state must refuse it."""
    with open(path, "r+b") as f:
        f.seek(Path(path).stat().st_size // 2)
        b = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([b[0] ^ 0xFF]))


# ----------------------------------------------------------------------------- test 1: no new argument, as before

@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """train_exp07.py of e791d43 as a module of its own (git show, nothing written in the tree). todo3.md's test 1
    names b835095, whose train_exp07.py is the same file (e791d43 changed only todo3.md)."""
    src = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "show",
                          f"{BASE_COMMIT}:experiments/exp07_colab_abcd/train_exp07.py"],
                         capture_output=True, check=True).stdout
    assert hashlib.sha256(src).hexdigest() == TRAIN_BEFORE_SHA256
    path = tmp_path_factory.mktemp("train_e791d43") / "train_exp07.py"
    path.write_bytes(src)
    spec_ = importlib.util.spec_from_file_location("exp07_part12a_train_e791d43", path)
    mod = importlib.util.module_from_spec(spec_)
    sys.modules[spec_.name] = mod
    spec_.loader.exec_module(mod)
    return mod


# line 3 on the grid with the fine grid, checkpoints, an extra_val, and a resume state after every checkpoint but the
# last; line 1 with checkpoints and no resume state
LINE3 = dict(polar="ns5", mu=0.95, max_steps=6, warmup_steps=2, val_grid="grid", ckpt_grid=8, target_loss=10.9,
             fine_margin=0.1, ewa_taus=[0.9], extra_val=[dict(step=3, subset_m=1, versions=["raw"])])
LINE1 = dict(polar="svd", mu=0.0, max_steps=4, warmup_steps=0, val_grid="ends", ckpt_grid=8, ewa_taus=[0.9, 0.99])
PROCESSES = (("L3", LINE3, "ckpt"), ("L1", LINE1, "none"))
# what is not the run's result: times, seconds, the environment, the code's record and the process (the request's
# 2.7); a checkpoint's config_sha256 and code_sha256 are the config's and the code's (which hold those), and a file's
# SHA-256 is compared through its content where the content holds them
CONFIG_OUT = ("process", "env", "code", "started_at")
END_OUT = ("ended_at", "wall_s", "train_time_s", "first_step_s", "first_step_since_process_start_s")


def digest(x):
    """A value with every tensor replaced by its dtype, shape and SHA-256 of its bytes: two digests are equal when the
    values are, bit for bit."""
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu().contiguous().reshape(-1)
        sha = hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
        return ("tensor", str(x.dtype), tuple(x.shape), sha)
    if isinstance(x, dict):
        return {k: digest(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, [digest(v) for v in x])
    return x


def clean_rows(name, rs):
    if name.startswith("val.jsonl"):
        return no_seconds(rs)
    if name.startswith("ckpt_index.jsonl"):
        return [{k: v for k, v in r.items() if k not in ("seconds", "sha256")} for r in rs]
    if name.startswith("state_index.jsonl"):
        return [dict({k: v for k, v in r.items() if k not in ("seconds", "sha256", "sha256_seconds", "parts_sha256")},
                     parts_sha256={k: v for k, v in r["parts_sha256"].items() if k not in ("meta", "stop")})
                for r in rs]
    if name.startswith("mirror_log.jsonl"):  # the order of the copies, and the bytes of the file with no time in it
        return [dict(file=r["file"], step=r["step"], result=r["result"], keys=sorted(r),
                     **({k: r[k] for k in ("size", "sha256")} if r["file"] == "train_loss.jsonl" else {}))
                for r in rs]
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rs]


def clean_pt(rel, obj):
    if rel.startswith("ckpt/"):
        obj["meta"] = {k: v for k, v in obj["meta"].items() if k not in ("config_sha256", "code_sha256")}
    else:
        obj["meta"] = {k: v for k, v in obj["meta"].items() if k != "written_at"}
        obj["stop"] = {k: v for k, v in obj["stop"].items() if k != "training_time"}
        obj["sha256"] = {k: v for k, v in obj["sha256"].items() if k not in ("meta", "stop")}
    return digest(obj)


def snapshot(out, mir, rid):
    d, m = Path(out) / rid, Path(mir) / rid
    snap = dict(local_files=files_of(d), mirror_files=files_of(m))
    for side, root in (("local", d), ("mirror", m)):
        for f in sorted(root.glob("*.jsonl*")):
            snap[f"{side}:{f.name}"] = clean_rows(f.name, rows(f))
    snap["config"] = {k: v for k, v in json.loads((d / "config.json").read_text()).items() if k not in CONFIG_OUT}
    snap["end"] = {k: v for k, v in json.loads((d / "end.json").read_text()).items() if k not in END_OUT}
    pts = [rel for rel in snap["local_files"] if rel.endswith(".pt")]
    for rel in pts:
        snap[f"pt:{rel}"] = clean_pt(rel, torch.load(d / rel, weights_only=True))
    snap["mirror_pt_are_the_local_bytes"] = all(file_sha(m / rel) == file_sha(d / rel) for rel in pts)
    return snap


@pytest.fixture(scope="module")
def same_as_before(old, tmp_path_factory):
    """The processes of PROCESSES with the module of today and with e791d43's, from the command line (main) with no
    part 12 argument and a mirror. Their records are read into snapshots and the .pt files deleted at once."""
    if os.environ.get("EXP07_QUICK") == "1":
        pytest.skip("EXP07_QUICK=1 skips the slow tests")
    root = tmp_path_factory.mktemp("exp07p12same")
    data = make_data(root / "data", [300, 300])
    snaps, configs, seconds = {}, {}, {}
    try:
        for label, mod in (("new", M), ("old", old)):
            for rid, kw, every in PROCESSES:
                base = root / label / rid
                base.mkdir(parents=True)
                js = base / "runs.json"
                js.write_text(json.dumps([raw_spec(rid, data, **kw)]))
                argv = ["--runs", str(js), "--out-dir", str(base / "out"), "--no-compile", "--on-nonfinite",
                        "stop_process", "--resume-every", every, "--mirror-dir", str(base / "mir")]
                with pytest.MonkeyPatch.context() as mp:
                    mp.setattr(mod, "GRID_T0", T0)
                    t = time.time()
                    res = mod.main(argv, seq_len=SEQ, val_class_seqs=VCS, restore_check="always")
                    seconds[(label, rid)] = round(time.time() - t, 1)
                assert res.exit_code == 0 and res[0]["status"] == "complete", (label, rid)
                snaps[(label, rid)] = snapshot(base / "out", base / "mir", rid)
                configs[(label, rid)] = json.loads((base / "out" / rid / "config.json").read_text())
                drop_pt(base)
        yield SimpleNamespace(snaps=snaps, configs=configs, seconds=seconds)
    finally:
        drop_pt(root)


@SLOW
def test_01_a_process_with_no_new_argument_runs_as_at_e791d43(same_as_before):
    s = same_as_before
    ckpts = dict(L3=[1, 2, 4, 6], L1=[1, 2, 4])  # ckpt_grid 8 at GRID_T0 64 and batch 64
    for rid, _, every in PROCESSES:
        new, before = s.snaps[("new", rid)], s.snaps[("old", rid)]
        assert sorted(new) == sorted(before), rid
        for key in before:  # every version's val loss, the training losses, the files, the rows, the .pt contents
            assert new[key] == before[key], (rid, key)
        assert new["end"]["final_params_sha256"] == before["end"]["final_params_sha256"] is not None
        assert new["mirror_pt_are_the_local_bytes"] is True
        # what was compared is there: the checkpoints, line 3's resume states and their rows, and no slot
        assert ([f for f in new["local_files"] if f.startswith("ckpt/")]
                == [f"ckpt/{M.ckpt_name(k)}" for k in ckpts[rid]])
        if every == "ckpt":
            assert "resume/state.pt" in new["local_files"] and len(new["local:state_index.jsonl"]) == 3
            assert "pt:resume/state.pt" in new
        else:
            assert "local:state_index.jsonl" not in new and not [f for f in new["local_files"] if "resume" in f]
        assert not [f for f in new["local_files"] + new["mirror_files"] if "state_a" in f or "state_b" in f]
        # the process record: part 12's keys, null when not given (the request's 2.7)
        proc = s.configs[("new", rid)]["process"]
        assert {k: proc[k] for k in ("state_every_minutes", "state_at_steps", "resume_from_slots")} == dict(
            state_every_minutes=None, state_at_steps=None, resume_from_slots=None)
        assert not {"state_every_minutes", "state_at_steps", "resume_from_slots"} & set(
            s.configs[("old", rid)]["process"])
    measured("test 1 seconds", s.seconds)


# ----------------------------------------------------------------------------- tests 2, 3 and 9: the slots of one run

@pytest.fixture(scope="module")
def slots(tmp_path_factory):
    """A run of 6 steps with a mirror and --state-at-steps 2,3,5 (no val at any of them): every copyfile and os.replace
    (the mirror's copies) and every write of SLOT_BLANK is collected in order; at each state, the training losses in
    the local and the mirror's train_loss.jsonl (after the copy asked for before the state)."""
    if os.environ.get("EXP07_QUICK") == "1":
        pytest.skip("EXP07_QUICK=1 skips the slow tests")
    root = tmp_path_factory.mktemp("exp07p12slots")
    data = make_data(root / "data", [300, 300])
    out, mir = root / "out", root / "mir"
    events, seen = [], {}
    real_copyfile, real_replace, real_blank = shutil.copyfile, os.replace, M._write_blank

    def copyfile(src, dst, *a, **kw):
        events.append(("copy", str(dst)))
        return real_copyfile(src, dst, *a, **kw)

    def replace(src, dst, *a, **kw):
        events.append(("replace", str(dst)))
        return real_replace(src, dst, *a, **kw)

    def blank(path):
        events.append(("blank", str(path)))
        return real_blank(path)

    def hook(event, step):
        if event == "state":
            M._mirror.wait_for("train_loss.jsonl")
            seen[step] = dict(local=[r["step"] for r in rows(out / "S/train_loss.jsonl")],
                              mirror=[r["step"] for r in rows(mir / "S/train_loss.jsonl")])

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "GRID_T0", T0)
            mp.setattr(shutil, "copyfile", copyfile)
            mp.setattr(os, "replace", replace)
            mp.setattr(M, "_write_blank", blank)
            res = run_all([spec("S", data, max_steps=6, warmup_steps=1)], out, mirror_dir=mir, state_at_steps=[2, 3, 5],
                          hook=hook)
        ns = SimpleNamespace(root=root, out=out / "S", mir=mir / "S", res=res, events=events, seen=seen)
        ns.state_index = rows(out / "S/state_index.jsonl")
        ns.mirror_log = rows(out / "S/mirror_log.jsonl")
        ns.local_resume = sorted(f.name for f in (out / "S/resume").iterdir())
        ns.mirror_resume = sorted(f.name for f in (mir / "S/resume").iterdir())
        ns.slot_bytes = {(side, f): (d / "resume" / f).read_bytes()
                         for side, d in (("local", out / "S"), ("mirror", mir / "S"))
                         for f in ("state_a.pt", "state_b.pt")}
        yield ns
    finally:
        drop_pt(root)


@SLOW
def test_02_the_slots_are_written_a_b_a_in_place_on_the_mirror(slots):
    s = slots
    assert s.res.exit_code == 0 and s.res[0]["status"] == "complete"
    assert state_rows(s.out / "state_index.jsonl") == [(2, "a", "steps"), (3, "b", "steps"), (5, "a", "steps")]
    keys = {"step", "tokens", "file", "bytes", "seconds", "sha256", "sha256_seconds", "parts_sha256"}
    for r in s.state_index[:3]:  # today's row with slot and trigger added
        assert set(r) == keys | {"slot", "trigger"} and r["file"] == f"resume/state_{r['slot']}.pt"
        assert set(r["parts_sha256"]) == set(M.STATE_PARTS)
    # no temp file was ever made in the mirror's resume/, and nothing was renamed into it
    resume_dir = str(s.mir / "resume") + os.sep
    made = [p for kind, p in s.events if kind == "copy" and p.startswith(resume_dir)]
    assert made == [resume_dir + f for f in ("state_a.pt", "state_b.pt", "state_a.pt")]
    assert not [p for kind, p in s.events if kind == "replace" and p.startswith(resume_dir)]
    assert not [p for kind, p in s.events if p.endswith(".tmp") and p.startswith(resume_dir)]
    copies = [r for r in s.mirror_log if r["file"].startswith("resume/") and r.get("mode") != "blank"]
    assert [(r["file"], r["step"], r["mode"], r["result"]) for r in copies] == [
        ("resume/state_a.pt", 2, "inplace", "ok"), ("resume/state_b.pt", 3, "inplace", "ok"),
        ("resume/state_a.pt", 5, "inplace", "ok")]
    # the third write went over a full state: the mirror held step 5's state, as state_index.jsonl says
    by_step = {r["step"]: r for r in s.state_index[:3]}
    for r in copies:
        assert r["sha256"] == by_step[r["step"]]["sha256"] and r["size"] == by_step[r["step"]]["bytes"]
    # the other copies are today's: a temp file, then renamed
    assert not [r for r in s.mirror_log if not r["file"].startswith("resume/") and "mode" in r]
    assert s.local_resume == s.mirror_resume == ["state_a.pt", "state_b.pt"]


@SLOW
def test_03_the_records_go_to_the_mirror_before_the_state(slots):
    s = slots
    for step in (2, 3, 5):  # no val and no checkpoint at these steps
        assert s.seen[step] == dict(local=list(range(1, step + 1)), mirror=list(range(1, step + 1))), step
        at = [(i, r["file"]) for i, r in enumerate(s.mirror_log) if r["step"] == step]
        files = [f for _, f in at]
        slot = f"resume/state_{'b' if step == 3 else 'a'}.pt"
        i_slot = next(i for i, f in at if f == slot)
        i_index = max(i for i, f in at if f == "state_index.jsonl")
        for record in ("config.json", "train_loss.jsonl", "val.jsonl", "log.txt"):
            assert record in files, (step, record)
            assert max(i for i, f in at if f == record) < i_index < i_slot, (step, record, files)
        assert [f for _, f in at if f.startswith("resume/")] == [slot]


@SLOW
def test_03_b_a_non_finite_loss_before_a_state_stops_the_run_without_it(tmp_path):
    data = make_data(tmp_path / "d", [600, 600])

    def nan_lr(model, optimizers):  # the parameters are NaN after step 1, so step 2's loss is not finite
        for g in optimizers[0].param_groups:
            g["initial_lr"] = float("nan")

    try:
        res = run_all([spec("N", data, max_steps=3)], tmp_path / "out", mirror_dir=tmp_path / "mir",
                      state_at_steps=[2], on_start=nan_lr)
        end = res[0]
        assert end["status"] == "nonfinite" and end["error"] == "training loss at step 2 is not finite"
        assert res.exit_code == M.EXIT_CODES["nonfinite"]
        for d in (tmp_path / "out/N", tmp_path / "mir/N"):
            assert not (d / "resume").exists() and not (d / "state_index.jsonl").exists(), d
        assert not [r for r in rows(tmp_path / "out/N/mirror_log.jsonl") if r["file"].startswith("resume/")]
    finally:
        drop_pt(tmp_path)


# ----------------------------------------------------------------------------- tests 4 and 6: the clock, a break

KW6 = dict(max_steps=9, warmup_steps=1, ewa_taus=[0.9], val_grid="ends",
           extra_val=[dict(step=6, subset_m=1, versions="all")])
STEPS6 = [2, 4, 6, 8]  # statecheck's 15, 30 and 45 scaled to the test's run, with one more for the state after a resume
STOP6 = 7  # statecheck's step 50: after the third state
WAIT = 0.5  # seconds of each part_sha256 call while (u) writes a state: 7 a state, 14 s in all

RESUME_MAIN = """import importlib.util, sys
spec = importlib.util.spec_from_file_location("exp07_part12a_cli", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.GRID_T0 = int(sys.argv[2])
M.main(sys.argv[4:], **eval(sys.argv[3]))
"""


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    """statecheck's shape (todo3.md): none, the run with no state; (u), the run with --state-at-steps 2,4,6,8 to its
    end, a wait put into every state's writing; (r), the same with a mirror, stopped after step 7 (a KeyboardInterrupt
    from hook: the real SIGKILL is statecheck's on the GPU), its local run folder moved away, and resumed in a new
    process from the mirror's resume/ with --resume-from-slots. The mirror's run folder at the break is kept for test 7
    (pristine). The .pt files are deleted at the end."""
    if os.environ.get("EXP07_QUICK") == "1":
        pytest.skip("EXP07_QUICK=1 skips the slow tests")
    root = tmp_path_factory.mktemp("exp07p12paired")
    try:
        data = make_data(root / "data", [300, 300])
        js = root / "runs.json"
        js.write_text(json.dumps([raw_spec("P", data, **KW6)]))
        ns = SimpleNamespace(root=root, data=data, js=js, seconds={}, calls=[])
        real_part = M.part_sha256

        def slow_part(obj):
            ns.calls.append(1)
            time.sleep(WAIT)
            return real_part(obj)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "GRID_T0", T0)
            t = time.time()
            ns.none = run_all([spec("P", data, **KW6)], root / "n")
            ns.seconds["none"] = time.time() - t
            with pytest.MonkeyPatch.context() as mp2:
                mp2.setattr(M, "part_sha256", slow_part)
                t = time.time()
                ns.u = run_all([spec("P", data, **KW6)], root / "u", state_at_steps=STEPS6)
                ns.seconds["u"] = time.time() - t
            t = time.time()
            ns.r = run_all([spec("P", data, **KW6)], root / "r", mirror_dir=root / "mr", state_at_steps=STEPS6,
                           hook=stop_at("step", STOP6))
            ns.seconds["r until the break"] = time.time() - t
        mr = root / "mr/P"
        ns.at_break = {f: torch.load(mr / "resume" / f, weights_only=True)["meta"]["step"]
                       for f in ("state_a.pt", "state_b.pt")}
        ns.break_index = rows(mr / "state_index.jsonl")
        shutil.copytree(mr, root / "pristine/P")
        (root / "moved").mkdir()
        shutil.move(str(root / "r/P"), str(root / "moved/P"))
        args = ["--runs", str(js), "--out-dir", str(root / "r"), "--no-compile", "--on-nonfinite", "stop_process",
                "--resume-every", "none", "--mirror-dir", str(root / "mr"), "--state-at-steps",
                ",".join(map(str, STEPS6)), "--resume-from-slots", str(mr / "resume")]
        t = time.time()
        ns.p = subprocess.run([sys.executable, "-c", RESUME_MAIN, str(TRAIN), str(T0),
                               f"dict(seq_len={SEQ}, val_class_seqs={VCS}, restore_check='always')", *args],
                              cwd=root, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True,
                              text=True, timeout=1200)
        ns.seconds["r resumed"] = time.time() - t
        yield ns
    finally:
        drop_pt(root)


@SLOW
def test_04_writing_a_state_is_not_in_train_time_s(paired):
    p = paired
    assert p.u.exit_code == 0 and p.none.exit_code == 0
    assert len(p.calls) == 7 * len(STEPS6)
    waited = len(p.calls) * WAIT
    u_end, n_end = (json.loads((p.root / d / "P/end.json").read_text()) for d in ("u", "n"))
    u_val, n_val = rows(p.root / "u/P/val.jsonl"), rows(p.root / "n/P/val.jsonl")
    assert [r["step"] for r in u_val] == [r["step"] for r in n_val] == [0, 6, 9]
    diffs = [u_end["train_time_s"] - n_end["train_time_s"]] + [a["train_time_s"] - b["train_time_s"]
                                                             for a, b in zip(u_val, n_val)]
    measured("test 4 train_time_s of (u) less none's (end.json, then the val rows)", [round(d, 3) for d in diffs])
    measured("test 4 seconds waited in (u)'s writing", waited)
    for d in diffs:  # had the writing been counted, (u)'s would be larger by the wait (14 s)
        assert abs(d) < waited / 3, diffs
    assert p.seconds["u"] - p.seconds["none"] > waited * 0.9  # the wait did happen, outside the clock


@SLOW
def test_06_a_break_and_a_resume_from_the_slots_are_the_run_without_a_break(paired):
    p = paired
    # (u) to its end is the run with no state, bit for bit
    for d in ("u",):
        assert (p.root / d / "P/train_loss.jsonl").read_text() == (p.root / "n/P/train_loss.jsonl").read_text()
        assert no_seconds(rows(p.root / d / "P/val.jsonl")) == no_seconds(rows(p.root / "n/P/val.jsonl"))
        assert last_val(p.root / d / "P/val.jsonl") == last_val(p.root / "n/P/val.jsonl")
        assert (json.loads((p.root / d / "P/end.json").read_text())["final_params_sha256"]
                == json.loads((p.root / "n/P/end.json").read_text())["final_params_sha256"])
    assert state_rows(p.root / "u/P/state_index.jsonl") == [(2, "a", "steps"), (4, "b", "steps"), (6, "a", "steps"),
                                                          (8, "b", "steps")]
    # (r): stopped by the user after step 7, the slots kept (a: step 6, b: step 4), then resumed in a new process
    assert p.r.exit_code == 130 and p.r[0]["status"] == "stopped_by_user" and p.r[0]["steps"] == STOP6
    assert p.at_break == {"state_a.pt": 6, "state_b.pt": 4}
    assert p.p.returncode == 0, p.p.stderr[-3000:]
    r, mr = p.root / "r/P", p.root / "mr/P"
    resume = json.loads((r / "config.resume1.json").read_text())["resume"]
    assert resume["slot"] == "a" and resume["step"] == 6 and resume["n"] == 1
    assert resume["records_from"] == dict(kind="mirror", path=str(mr.resolve()))
    assert resume["slots"] == [dict(slot="a", step=6, ok=True, reason=None, index="match"),
                               dict(slot="b", step=4, ok=True, reason=None, index="match")]
    assert resume["state"] == str((mr / "resume/state_a.pt").resolve())
    assert {k: resume["process"][k] for k in ("state_every_minutes", "state_at_steps", "resume_from_slots")} == dict(
        state_every_minutes=None, state_at_steps=STEPS6, resume_from_slots=str(mr / "resume"))
    select = [json.loads(line.split(": ", 1)[1]) for line in p.p.stdout.splitlines()
              if line.startswith("exp07_resume_select: ")]
    assert len(select) == 1 and select[0]["chosen"] == "a" and select[0]["slots"] == resume["slots"]
    # the first state after the resume went to b, the slot not used
    assert state_rows(r / "state_index.jsonl") == [(2, "a", "steps"), (4, "b", "steps"), (6, "a", "steps"),
                                                 (8, "b", "steps")]
    end_r, end_u = (json.loads((d / "end.json").read_text()) for d in (r, p.root / "u/P"))
    assert end_r["status"] == "complete" and end_r["resume"] == dict(n=1, step=6)
    assert end_r["final_params_sha256"] == end_u["final_params_sha256"]
    assert last_val(r / "val.jsonl") == last_val(p.root / "u/P/val.jsonl")
    assert no_seconds(rows(r / "val.jsonl")) == no_seconds(rows(p.root / "u/P/val.jsonl"))
    assert (r / "train_loss.jsonl").read_text() == (p.root / "u/P/train_loss.jsonl").read_text()
    measured("test 6 seconds", {k: round(v, 1) for k, v in p.seconds.items()})


@SLOW
def test_09_a_complete_runs_slots_are_blanked_after_its_last_copies(paired, slots):
    # (r): the mirror's two slots (a written by the process before the break) and the local one (b only: a was never
    # written in the new run folder, and is not made)
    p = paired
    r, mr = p.root / "r/P", p.root / "mr/P"
    assert sorted(f.name for f in (mr / "resume").iterdir()) == ["state_a.pt", "state_b.pt"]
    assert sorted(f.name for f in (r / "resume").iterdir()) == ["state_b.pt"]
    for f in (mr / "resume/state_a.pt", mr / "resume/state_b.pt", r / "resume/state_b.pt"):
        assert f.read_bytes() == M.SLOT_BLANK, f
    blank = rows(r / "state_index.jsonl")[-1]
    assert blank["kind"] == "blank" and blank["step"] == KW6["max_steps"]
    assert blank["files"] == [dict(where="mirror", file="resume/state_a.pt", result="ok"),
                              dict(where="mirror", file="resume/state_b.pt", result="ok"),
                              dict(where="local", file="resume/state_b.pt", result="ok")]
    assert (mr / "state_index.jsonl").read_text() == (r / "state_index.jsonl").read_text()
    # the moved folder of the process before the break is no run folder any more: its slots stay as they were
    assert torch.load(p.root / "moved/P/resume/state_a.pt", weights_only=True)["meta"]["step"] == 6
    # the order (the slots fixture): the end.json copy and every record copy, then the mirror's slots, then the local
    # ones, then state_index.jsonl's copy
    s = slots
    kinds = [(k, path) for k, path in s.events]
    first_blank = next(i for i, (k, _) in enumerate(kinds) if k == "blank")
    last_end = max(i for i, (k, path) in enumerate(kinds) if k == "replace" and path == str(s.mir / "end.json"))
    assert last_end < first_blank
    after = kinds[first_blank:]
    assert [path for k, path in after if k == "blank"] == [str(s.mir / "resume/state_a.pt"),
                                                         str(s.mir / "resume/state_b.pt"),
                                                         str(s.out / "resume/state_a.pt"),
                                                         str(s.out / "resume/state_b.pt")]
    others = [path for k, path in after if k != "blank" and path.startswith(str(s.mir))]
    assert others == [str(s.mir / "state_index.jsonl.tmp"), str(s.mir / "state_index.jsonl")]
    assert all(v == M.SLOT_BLANK for v in s.slot_bytes.values())
    assert len(M.SLOT_BLANK) == 26


@SLOW
def test_09_b_the_last_ok_copy_of_each_file_is_what_the_mirror_holds(slots, tmp_path):
    """The answer of 2026-12-24 to 2.6: read as drivecheck reads them (todo1_run.mirror_ok_rows, the supervisor's copy
    of the local mirror_log.jsonl first), the last ok rows of both mirror slots and of state_index.jsonl, and of every
    other file, have the SHA-256 of the mirror's file."""
    s = slots
    drive = tmp_path / "drive"
    sup = drive / "S" / "supervisor"
    sup.mkdir(parents=True)
    shutil.copyfile(s.out / "mirror_log.jsonl", sup / "mirror_log_p1.jsonl")
    ok = R1.mirror_ok_rows(drive, "S", s.out.parent)
    blanks = [r for r in s.mirror_log if r.get("mode") == "blank"]
    assert [(r["file"], r["step"], r["size"], r["sha256"], r["result"]) for r in blanks] == [
        (f"resume/state_{x}.pt", 6, 26, hashlib.sha256(M.SLOT_BLANK).hexdigest(), "ok") for x in "ab"]
    assert set(blanks[0]) == {"file", "step", "mode", "size", "sha256", "seconds", "result"}
    assert s.mirror_log[-1]["file"] == "state_index.jsonl" and s.mirror_log[-1]["result"] == "ok"
    assert set(s.mirror_log[-1]) == {"file", "step", "size", "sha256", "seconds", "result"}
    for f in ("resume/state_a.pt", "resume/state_b.pt", "state_index.jsonl"):
        assert ok[f]["sha256"] == file_sha(s.mir / f), f
    for f, row in ok.items():
        if f != "mirror_log.jsonl":  # drivecheck skips it: the mirror's copy is older than the local log
            assert row["sha256"] == file_sha(s.mir / f), f
    # no row for the local slots: they are not the mirror's
    assert len(blanks) == 2


@SLOW
def test_09_c_a_failed_blank_on_the_mirror_leaves_the_run_complete(tmp_path, monkeypatch, capsys):
    """One step given: no state_b.pt anywhere. The write of the mirror's slot fails: end.json stays complete, the
    blank row and the mirror_log row have the error, and the mirror's last ok row is still the state it holds."""
    data = make_data(tmp_path / "d", [600, 600])
    out, mir = tmp_path / "out", tmp_path / "mir"
    real = M._write_blank

    def fail_on_the_mirror(path):
        if str(path).startswith(str(mir)):
            raise OSError("the mount refused the write")
        return real(path)

    monkeypatch.setattr(M, "_write_blank", fail_on_the_mirror)
    try:
        res = run_all([spec("F", data, max_steps=3)], out, mirror_dir=mir, state_at_steps=[2])
        assert res.exit_code == 0 and res[0]["status"] == "complete"
        for d in (out / "F", mir / "F"):
            assert json.loads((d / "end.json").read_text())["status"] == "complete"
            assert sorted(f.name for f in (d / "resume").iterdir()) == ["state_a.pt"]
        assert (out / "F/resume/state_a.pt").read_bytes() == M.SLOT_BLANK
        assert M.load_resume_state(mir / "F/resume/state_a.pt")["meta"]["step"] == 2  # still the state
        blank = rows(out / "F/state_index.jsonl")[-1]
        assert blank["kind"] == "blank" and [f["where"] for f in blank["files"]] == ["mirror", "local"]
        assert blank["files"][0]["result"].startswith("error: ") and "the mount refused" in blank["files"][0]["result"]
        assert blank["files"][1]["result"] == "ok"
        log = rows(out / "F/mirror_log.jsonl")
        failed = [r for r in log if r.get("mode") == "blank"]
        assert len(failed) == 1 and failed[0]["file"] == "resume/state_a.pt" and failed[0]["result"] != "ok"
        assert "the mount refused" in failed[0]["result"]
        assert log[-1]["file"] == "state_index.jsonl" and log[-1]["result"] == "ok"
        last_ok = [r for r in log if r["file"] == "resume/state_a.pt" and r["result"] == "ok"][-1]
        assert last_ok["mode"] == "inplace" and last_ok["sha256"] == file_sha(mir / "F/resume/state_a.pt")
        assert "exp07_slot_blank: " in capsys.readouterr().out
    finally:
        drop_pt(tmp_path)


@SLOW
def test_09_d_a_run_that_is_not_complete_keeps_its_slots(tmp_path):
    """The parameters made NaN right after the state of step 2: the run ends nonfinite at step 3 (before its second
    state), and the slot of step 2 stays a state on both sides."""
    data = make_data(tmp_path / "d", [600, 600])
    out, mir = tmp_path / "out", tmp_path / "mir"
    held = {}

    def on_start(model, optimizers):
        held["model"] = model

    def hook(event, step):
        if (event, step) == ("state", 2):
            with torch.no_grad():
                held["model"].blocks[0].attn.v.weight[0, 0] = float("nan")

    try:
        res = run_all([spec("X", data, max_steps=5)], out, mirror_dir=mir, state_at_steps=[2, 3], on_start=on_start,
                      hook=hook)
        assert res[0]["status"] == "nonfinite" and res[0]["error"] == "training loss at step 3 is not finite"
        for d in (out / "X", mir / "X"):
            assert sorted(f.name for f in (d / "resume").iterdir()) == ["state_a.pt"]
            assert M.load_resume_state(d / "resume/state_a.pt")["meta"]["step"] == 2
        assert file_sha(out / "X/resume/state_a.pt") == file_sha(mir / "X/resume/state_a.pt")
        assert [r.get("kind") for r in rows(out / "X/state_index.jsonl")] == [None]
    finally:
        drop_pt(tmp_path)


@SLOW
def test_09_e_a_run_with_no_state_makes_no_state_index(paired):
    for d in ("n/P", "u/P"):
        assert (paired.root / d / "end.json").exists()
    assert not (paired.root / "n/P/state_index.jsonl").exists() and not (paired.root / "n/P/resume").exists()


# ----------------------------------------------------------------------------- test 5: the minutes

@SLOW
def test_05_a_the_minutes_count_from_after_step_0s_val_and_from_the_last_state(tmp_path, monkeypatch):
    """The clock: 7 minutes in on_start, 5 in step 0's val (the print of its loss), 1 a training step, 0.1 in each
    part_sha256 of a state's writing (0.7 a state). M = 1.5 and --state-at-steps 4: states after steps 2 (a), 4 (b,
    both triggers, one state) and 6 (a); none after step 8, the last, though 2 minutes have passed. The reference
    taken before step 0's val would give a state after step 1; taken before a state's writing, after step 3."""
    data = make_data(tmp_path / "d", [600, 600])
    clock = [0.0]
    real_print0, real_part = M.print0, M.part_sha256

    def print0(s, *a, **kw):
        if s.startswith("step:0/") and "val_loss" in s:
            clock[0] += 5 * MIN
        return real_print0(s, *a, **kw)

    def part(obj):
        clock[0] += 0.1 * MIN
        return real_part(obj)

    def on_start(model, optimizers):
        clock[0] += 7 * MIN

    def hook(event, step):
        if event == "step":
            clock[0] += 1 * MIN

    monkeypatch.setattr(M, "_state_clock", lambda: clock[0])
    monkeypatch.setattr(M, "print0", print0)
    monkeypatch.setattr(M, "part_sha256", part)
    try:
        res = run_all([spec("C", data, max_steps=8)], tmp_path / "out", state_every_minutes=1.5, state_at_steps=[4],
                      on_start=on_start, hook=hook)
        assert res[0]["status"] == "complete"
        assert state_rows(tmp_path / "out/C/state_index.jsonl") == [(2, "a", "minutes"), (4, "b", ["minutes", "steps"]),
                                                                   (6, "a", "minutes")]
    finally:
        drop_pt(tmp_path)


@SLOW
def test_05_b_a_resumed_run_counts_from_its_first_pass_and_writes_nothing_at_the_resumed_step(tmp_path, monkeypatch):
    """A run stopped after step 5 with slot a of step 3, resumed from the slots with --state-at-steps 3 and M = 1.5,
    its clock at 100 and 50 more in on_start: no state at step 3 (the resumed step, though it is in the list), the
    next after step 5 (b, minutes). A reference before the first pass would give a state after step 4."""
    data = make_data(tmp_path / "d", [600, 600])
    out = tmp_path / "out"
    try:
        first = run_all([spec("D", data, max_steps=6)], out, state_at_steps=[3], hook=stop_at("step", 5))
        assert first[0]["status"] == "stopped_by_user"
        assert state_rows(out / "D/state_index.jsonl") == [(3, "a", "steps")]
        clock = [100 * MIN]
        real_part = M.part_sha256

        def part(obj):
            clock[0] += 0.1 * MIN
            return real_part(obj)

        def on_start(model, optimizers):
            clock[0] += 50 * MIN

        def hook(event, step):
            if event == "step":
                clock[0] += 1 * MIN

        monkeypatch.setattr(M, "_state_clock", lambda: clock[0])
        monkeypatch.setattr(M, "part_sha256", part)
        res = run_all([spec("D", data, max_steps=6)], out, resume_from_slots=out / "D/resume", state_every_minutes=1.5,
                      state_at_steps=[3], on_start=on_start, hook=hook)
        assert res[0]["status"] == "complete"
        assert json.loads((out / "D/config.resume1.json").read_text())["resume"]["slot"] == "a"
        assert state_rows(out / "D/state_index.jsonl") == [(3, "a", "steps"), (5, "b", "minutes")]
    finally:
        drop_pt(tmp_path)


# ----------------------------------------------------------------------------- test 7: which slot is resumed

def _case(paired, name, *, parent="P"):
    """A copy of the mirror's run folder at (r)'s break (records, a of step 6, b of step 4), as the mirror of a case;
    no local run folder."""
    base = paired.root / "cases" / name
    shutil.copytree(paired.root / "pristine/P", base / "mir" / parent)
    return base, base / "mir" / parent


def _select(paired, base, slots_dir, run_id="P"):
    return M.select_slot(spec(run_id, paired.data, **KW6), base / "out", slots_dir)


@SLOW
def test_07_a_two_good_slots_the_larger_step_and_index_match(paired, capsys):
    base, mr = _case(paired, "good")
    try:
        chosen, results, states = _select(paired, base, mr / "resume")
        assert chosen == "a" and list(states) == ["a"] and states["a"]["meta"]["step"] == 6
        assert results == [dict(slot="a", step=6, ok=True, reason=None, index="match"),
                           dict(slot="b", step=4, ok=True, reason=None, index="match")]
        line = [json.loads(x.split(": ", 1)[1]) for x in capsys.readouterr().out.splitlines()
                if x.startswith("exp07_resume_select: ")]
        assert len(line) == 1 and line[0]["chosen"] == "a" and line[0]["slots"] == results
        assert listing(base / "mir") == listing(paired.root / "pristine")  # nothing changed: same files, same bytes
    finally:
        shutil.rmtree(base)


@SLOW
def test_07_b_a_broken_newer_slot_resumes_the_older(paired, capsys):
    base, mr = _case(paired, "newer_broken")
    flip_a_byte(mr / "resume/state_a.pt")
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "GRID_T0", T0)
            res = run_all([spec("P", paired.data, **KW6)], base / "out", mirror_dir=base / "mir", state_at_steps=STEPS6,
                          resume_from_slots=mr / "resume", hook=stop_at("step", 5))
        assert res[0]["status"] == "stopped_by_user" and res[0]["resume"] == dict(n=1, step=4)
        resume = json.loads((base / "out/P/config.resume1.json").read_text())["resume"]
        assert resume["slot"] == "b" and resume["step"] == 4  # a state with no val at its step resumes
        a, b = resume["slots"]
        assert a["slot"] == "a" and a["ok"] is False and a["reason"] and a["step"] is None
        assert a["index"] == "not_compared"
        assert b == dict(slot="b", step=4, ok=True, reason=None, index="match")
        out = capsys.readouterr().out
        assert '"chosen": "b"' in out and "exp07_resume_select: " in out
    finally:
        drop_pt(base)
        shutil.rmtree(base)


@SLOW
def test_07_c_no_usable_slot_stops_with_exit_code_2_and_changes_nothing(paired, capsys):
    base, mr = _case(paired, "both_broken")
    flip_a_byte(mr / "resume/state_a.pt")
    flip_a_byte(mr / "resume/state_b.pt")
    before = listing(base)
    try:
        with pytest.raises(SystemExit) as e:
            M.main(["--runs", str(paired.js), "--out-dir", str(base / "out"), "--no-compile", "--on-nonfinite",
                    "stop_process", "--resume-every", "none", "--mirror-dir", str(base / "mir"),
                    "--state-at-steps", "2,4,6,8", "--resume-from-slots", str(mr / "resume")],
                   seq_len=SEQ, val_class_seqs=VCS, restore_check="always")
        assert e.value.code == 2
        err, out = (lambda c: (c.err, c.out))(capsys.readouterr())
        assert "no_usable_slot" in err and '"chosen": null' in out
        assert listing(base) == before and not (base / "out/P").exists()
    finally:
        shutil.rmtree(base)


@SLOW
def test_07_d_a_blank_slot_and_short_records_are_not_used(paired):
    base, mr = _case(paired, "blank")
    try:
        (mr / "resume/state_a.pt").write_bytes(M.SLOT_BLANK)
        chosen, results, _ = _select(paired, base, mr / "resume")
        assert chosen == "b"
        assert results[0] == dict(slot="a", step=None, ok=False, reason="空にした置き場", index="not_compared")
        assert results[1] == dict(slot="b", step=4, ok=True, reason=None, index="match")
    finally:
        shutil.rmtree(base)
    base, mr = _case(paired, "short_losses")
    try:  # the mirror's train_loss.jsonl up to step 5 only: a (step 6) lacks a loss, b (step 4) has them all
        text = (mr / "train_loss.jsonl").read_text().splitlines(keepends=True)
        (mr / "train_loss.jsonl").write_text("".join(text[:5]))
        chosen, results, _ = _select(paired, base, mr / "resume")
        assert chosen == "b" and results[0]["ok"] is False and results[0]["step"] == 6
        assert "training loss of steps [6]" in results[0]["reason"] and results[0]["index"] == "match"
        assert results[1]["ok"] is True
    finally:
        shutil.rmtree(base)


@SLOW
def test_07_e_index_records_state_index_against_the_slot_and_never_chooses(paired):
    """The answer of 2026-12-24 to 2.5: differs (with the row's step) when the slot's last row is not its state, no_row
    when it has none; the choice is the same."""
    base, mr = _case(paired, "differs")
    try:
        rs = rows(mr / "state_index.jsonl")
        assert [(r["step"], r["slot"]) for r in rs] == [(2, "a"), (4, "b"), (6, "a")]
        rs[2]["step"] = 8  # a's last row says step 8: a VM cut while the slot's copy ran would leave it so
        (mr / "state_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        chosen, results, _ = _select(paired, base, mr / "resume")
        assert chosen == "a"
        assert results[0] == dict(slot="a", step=6, ok=True, reason=None, index="differs", index_step=8)
        assert results[1]["index"] == "match"
    finally:
        shutil.rmtree(base)
    base, mr = _case(paired, "no_row")
    try:
        rs = [r for r in rows(mr / "state_index.jsonl") if r["slot"] != "b"]
        (mr / "state_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        chosen, results, _ = _select(paired, base, mr / "resume")
        assert chosen == "a" and results[0]["index"] == "match"
        assert results[1] == dict(slot="b", step=4, ok=True, reason=None, index="no_row")
    finally:
        shutil.rmtree(base)


@SLOW
def test_07_f_a_folder_of_another_run_is_invalid_resume(paired):
    base, mr = _case(paired, "other", parent="Q")
    try:
        before = listing(base)
        res = run_all([spec("P", paired.data, **KW6)], base / "out", mirror_dir=base / "mir",
                      resume_from_slots=mr / "resume")
        assert res.stopped == "invalid_resume" and res.exit_code == 2 and "not the list's first run 'P'" in res.error
        assert listing(base) == before and not (base / "out/P").exists()
    finally:
        shutil.rmtree(base)


# ----------------------------------------------------------------------------- test 8: prepare_resume's val rows

def _fake_folder(d, steps, val):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(dict(run_id=d.name)))
    (d / "train_loss.jsonl").write_text("".join(json.dumps(dict(step=s, train_loss=10.0)) + "\n"
                                                for s in range(1, steps + 1)))
    (d / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val))
    (d / "resume").mkdir()
    (d / "resume/state.pt").write_bytes(b"state")


def _fake_state(monkeypatch, run, step, fine_after=None):
    meta = dict(format=M.RESUME_FORMAT, run_id=run["run_id"], step=step, tokens=step * B,
                settings_sha256=M.run_settings_sha256(run), data_position=step * B)
    stop = dict(fine_after=fine_after, training_time=1.0, last_val_step=step)
    monkeypatch.setattr(M, "load_resume_state", lambda path: dict(meta=meta, sha256={}, stop=stop))


G8 = dict(max_steps=10, val_grid="grid", target_loss=10.9, fine_margin=0.1,
          extra_val=[dict(step=5, subset_m=1, versions=["raw"])])


def test_08_the_val_rows_are_asked_for_only_where_the_run_measures(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "GRID_T0", T0)
    data = make_data(tmp_path / "d", [600, 600])
    run = spec("G", data, **G8)
    coarse, fine = M.grid_steps(B, 10, 4), M.grid_steps(B, 10, 1)
    assert 6 in coarse and 7 not in coarse and 7 in fine and 5 not in coarse
    full = [dict(step=s, kinds=["coarse"], subset_m=8) for s in (0, 6)] + [dict(step=5, kinds=["extra"], subset_m=1)]

    def case(name, step, val, fine_after=None):
        _fake_state(monkeypatch, run, step, fine_after)
        out, mir = tmp_path / name / "out", tmp_path / name / "mir"
        _fake_folder(mir / "G", step, val)
        before = listing(tmp_path / name)
        try:
            return M.prepare_resume(run, out, mir / "G/resume/state.pt", mir, {})[1]
        except M.ToolError:
            after = listing(tmp_path / name)  # stopped before anything was set aside on the mirror's side
            assert {k: v for k, v in after.items() if k.startswith("mir/")} == before
            raise

    # a step where the run measures nothing: no val row is asked for
    assert case("no_val", 7, full)["step"] == 7
    # a point of the coarse grid, and an extra_val step: their rows are asked for, as today
    assert case("coarse_ok", 6, full)["step"] == 6
    with pytest.raises(M.ToolError, match="lack the val at the state's step 6"):
        case("coarse_missing", 6, [r for r in full if r["step"] != 6])
    assert case("extra_ok", 5, full)["step"] == 5
    with pytest.raises(M.ToolError, match="extra val rows of subset 1 at the state's step 5, not 1"):
        case("extra_missing", 5, [r for r in full if r["step"] != 5])
    with pytest.raises(M.ToolError, match="extra val rows of subset 1 at the state's step 5, not 1"):  # subset_m 8's
        case("extra_other_subset", 5, [r for r in full if r["step"] != 5] + [dict(step=5, kinds=["extra"], subset_m=8)])
    # the fine grid after fine_after: step 7's row is asked for
    with pytest.raises(M.ToolError, match="lack the val at the state's step 7"):
        case("fine_missing", 7, full, fine_after=2)
    # a checkpoint's step (ckpt_grid 8: 1, 2, 4, 6, 8 and 10 at this batch), with no grid val
    run_c = spec("G", data, max_steps=10, ckpt_grid=8)
    assert 4 in M.grid_steps(B, 10, 8)
    assert M.val_rows_needed(run_c, 4, None) == (True, {}) and M.val_rows_needed(run_c, 3, None) == (False, {})
    assert M.val_rows_needed(run, 5, None) == (False, {1: 1}) and M.val_rows_needed(run, 0, None) == (True, {})


@SLOW
def test_08_b_val_rows_needed_is_the_loops_own_rule(same_as_before, slots):
    """Against the rows the loop wrote: line 3 of test 1 (the grids, the fine grid after fine_after, the checkpoints,
    an extra_val) and the slots' run (val_grid ends)."""
    for snap, raw in ((same_as_before.snaps[("new", "L3")], LINE3), (None, dict(max_steps=6, warmup_steps=1))):
        if snap is None:
            vals, fine_after = rows(slots.out / "val.jsonl"), None
        else:
            vals, fine_after = snap["local:val.jsonl"], snap["end"]["fine_after_step"]
        run = dict(BASE, extra_val=[])
        run.update(raw)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "GRID_T0", T0)
            for s in range(run["max_steps"] + 1):
                main = any(r["step"] == s and "extra" not in r["kinds"] for r in vals)
                extra = {}
                for r in vals:
                    if r["step"] == s and r["kinds"] == ["extra"]:
                        extra[r["subset_m"]] = extra.get(r["subset_m"], 0) + 1
                assert M.val_rows_needed(run, s, fine_after) == (main, extra), s


# ----------------------------------------------------------------------------- test 10: the arguments

def argv(*extra, every="none"):
    return ["--runs", "runs.json", "--out-dir", "out", "--on-nonfinite", "stop_process", "--resume-every", every,
            *extra]


def test_10_the_combinations_and_values_of_the_new_arguments(capsys):
    _, a = M.parse_args(argv())
    assert (a.state_every_minutes, a.state_at_steps, a.resume_from_slots) == (None, None, None)
    _, a = M.parse_args(argv("--state-every-minutes", "30", "--state-at-steps", "15,30,45"))
    assert a.state_every_minutes == 30.0 and a.state_at_steps == [15, 30, 45]
    _, a = M.parse_args(argv("--state-every-minutes", "0.5", "--resume-from-slots", "x/R/resume"))
    assert a.state_every_minutes == 0.5 and a.resume_from_slots == "x/R/resume"
    bad = [
        (argv("--state-every-minutes", "30", every="ckpt"), "need --resume-every none"),
        (argv("--state-at-steps", "15", every="ckpt"), "need --resume-every none"),
        (argv("--resume-from", "s.pt", "--resume-from-slots", "x/R/resume"), "cannot be used together"),
        (argv("--resume-from", "s.pt", "--state-every-minutes", "30"), "--resume-from cannot be used with"),
        (argv("--resume-from", "s.pt", "--state-at-steps", "15"), "--resume-from cannot be used with"),
    ]
    for text in ("30,15", "15,15", "0,15", "0", "-1", "1.5", "a", "", "15,,30", "15, 30"):
        bad.append((argv("--state-at-steps", text), "--state-at-steps"))
    for text in ("0", "-5", "nan", "inf", "-inf", "x", ""):
        bad.append((argv("--state-every-minutes", text), "--state-every-minutes"))
    for args, message in bad:
        with pytest.raises(SystemExit) as e:
            M.parse_args(args)
        assert e.value.code == 2, args
        assert message in capsys.readouterr().err, args
    # the same rules for a caller of run_all (ValueError)
    for kw, message in ((dict(resume_every="ckpt", state_every_minutes=30), "need --resume-every none"),
                        (dict(resume_every="ckpt", state_at_steps=[15]), "need --resume-every none"),
                        (dict(resume_from="s.pt", resume_from_slots="x"), "cannot be used together"),
                        (dict(resume_from="s.pt", state_at_steps=[15]), "--resume-from cannot be used with"),
                        (dict(state_at_steps=[3, 2]), "strictly increasing"),
                        (dict(state_at_steps=[0]), "strictly increasing"),
                        (dict(state_at_steps=[True]), "strictly increasing"),
                        (dict(state_every_minutes=0), "not a positive number"),
                        (dict(state_every_minutes=float("inf")), "not a positive number")):
        kw.setdefault("resume_every", "none")
        with pytest.raises(ValueError, match=message):
            M.check_state_options(kw.pop("resume_every"), kw.pop("resume_from", None),
                                  kw.pop("state_every_minutes", None), kw.pop("state_at_steps", None),
                                  kw.pop("resume_from_slots", None))


def test_10_b_state_steps_below_every_runs_max_steps_and_a_first_run_for_the_slots(tmp_path, capsys):
    data = make_data(tmp_path / "d", [600, 600])
    js = tmp_path / "runs.json"
    js.write_text(json.dumps([raw_spec("A", data, max_steps=6), raw_spec("Z", data, max_steps=4)]))
    for steps in ("4", "2,6", "7"):  # not below the max_steps of every run (Z's 4)
        with pytest.raises(SystemExit) as e:
            M.main(["--runs", str(js), "--out-dir", str(tmp_path / "out"), "--no-compile", "--on-nonfinite",
                    "stop_process", "--resume-every", "none", "--state-at-steps", steps], seq_len=SEQ,
                   val_class_seqs=VCS)
        assert e.value.code == 2 and "below its max_steps" in capsys.readouterr().err, steps
    with pytest.raises(ValueError, match="below its max_steps 4"):
        M.precheck([spec("A", data, max_steps=6), spec("Z", data, max_steps=4)], tmp_path / "out", SEQ, VCS,
                   state_at_steps=[3, 4])
    M.precheck([spec("A", data, max_steps=6), spec("Z", data, max_steps=4)], tmp_path / "out", SEQ, VCS,
               state_at_steps=[1, 3])
    # --resume-from-slots needs the list's first run, as --resume-from does
    (tmp_path / "empty.json").write_text("[]")
    with pytest.raises(SystemExit) as e:
        M.main(["--runs", str(tmp_path / "empty.json"), "--out-dir", str(tmp_path / "out"), "--no-compile",
                "--on-nonfinite", "stop_process", "--resume-every", "none", "--resume-from-slots",
                str(tmp_path / "out/A/resume")], seq_len=SEQ, val_class_seqs=VCS, next_run=lambda ends: None)
    assert e.value.code == 2 and "--resume-from-slots needs its run" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@SLOW
def test_10_c_a_planners_run_with_a_state_step_not_below_its_max_steps_is_invalid(tmp_path, capsys):
    data = make_data(tmp_path / "d", [600, 600])
    (tmp_path / "empty.json").write_text("[]")
    asked = []

    def next_run(ends):
        asked.append(len(ends))
        return raw_spec("P1", data, max_steps=3) if not ends else None

    with pytest.raises(SystemExit) as e:
        M.main(["--runs", str(tmp_path / "empty.json"), "--out-dir", str(tmp_path / "out"), "--no-compile",
                "--on-nonfinite", "stop_process", "--resume-every", "none", "--state-at-steps", "3"],
               seq_len=SEQ, val_class_seqs=VCS, next_run=next_run)
    assert e.value.code == 2 and asked == [0]
    err = capsys.readouterr().err
    assert "invalid_next_run" in err and "below its max_steps 3" in err
    assert not (tmp_path / "out/P1").exists()
