"""exp07 part 3b (the request of 2026-12-22, sec. 3.6 and 5, and the answers of the same day): TODO1's Colab tool
(todo1_items, todo1_run, todo1_resume_entry, todo1_gputests), its summary (exp07_todo1_check) and its W&B upload
(todo1_upload_wandb). Tests 8 to 13, the supervisor's folders (answers 1 and 8) and the cost check (answer 5). CPU
only, no GPU, no network, compile off; W&B runs offline.

The supervisor runs here as on Colab, as its own process, with a fake torchrun (which runs train_exp07.py or
todo1_resume_entry.py in-process at seq_len 64), a fake nvidia-smi and a fake torch probe, on runs of B = 64 tokens;
the real items' batches (65,536 and 524,288 tokens) are too large for the Mac's CPU. Tests that train are SLOW
(skipped with EXP07_QUICK=1). The modules are loaded by their paths under names used nowhere else in the repo.
"""
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: earlier tests in the same process leave TF32, CUBLAS_WORKSPACE_CONFIG and deterministic
# algorithms on; full float32 and those off for this module and each test, and the state found put back after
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
TC, C, I = R.TC, R.C, R.I
K = _load("exp07_todo1_check", "exp07_todo1_check_tool")
U = _load("todo1_upload_wandb", "exp07_todo1_upload_tool")
E = _load("todo1_resume_entry", "exp07_todo1_resume_entry_tool")
GT = _load("todo1_gputests", "exp07_todo1_gputests_tool")
T = GT.T  # train_exp07, as the tools load it ("exp07_train")
SEQ, VCS = 64, 2
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
A100 = "NVIDIA A100-SXM4-40GB"


def measured(label, value):
    print(f"MEASURED {label}: {value}")


# ----------------------------------------------------------------------------- the environment of a test

def fake_env(monkeypatch, tmp_path, gpu=A100, boot="boot-a100"):
    """EXP07_TEST mode under tmp_path/content, a mounted Drive, a boot id, fast intervals, and fake nvidia-smi,
    torch probe and torchrun (the torchrun's shebang is this Python)."""
    content = tmp_path / "content"
    (content / "drive").mkdir(parents=True, exist_ok=True)
    (content / "drive" / ".exp07_test_mounted").write_text("")
    bootf = tmp_path / "boot_id"
    bootf.write_text(boot + "\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    smi = bin_ / "nvidia-smi"
    smi.write_text(f"#!{sys.executable}\n" + '''import os, sys, datetime
a = " ".join(sys.argv[1:])
if "--query-gpu=name" in a:
    print(os.environ.get("EXP07_FAKE_GPU", "") + ", 40960, 550.54.15, 0")
elif "--query-compute-apps" in a:
    pass
elif "--query-gpu=timestamp" in a:
    used = int(open(os.environ["EXP07_FAKE_USED"]).read()) if os.environ.get("EXP07_FAKE_USED") else 1234
    print(datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.000") + f", {used}, 40960, 50")
else:
    print("| NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 13.0 |")
''')
    probe = bin_ / "probe_python"
    probe.write_text(f"#!{sys.executable}\n" + '''import json
print(json.dumps(dict(python="3.12.0", torch="2.14.0+cu130", cuda="13.0", cudnn=91000, cuda_available=True,
                      float32_matmul_precision="highest", cuda_matmul_allow_tf32=False, cudnn_allow_tf32=True,
                      triton="3.6.0", numpy="2.5.3", wandb="0.30.0")))
''')
    torchrun = bin_ / "torchrun"
    torchrun.write_text(f"#!{sys.executable}\n" + f'''import importlib.util, os, sys
args = [a for a in sys.argv[1:] if a not in ("--standalone", "--nproc_per_node=1")]
script, rest = args[0], args[1:]
def load(path, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod
T = load("{EXP / 'train_exp07.py'}", "exp07_train")
T.GRID_T0 = int(os.environ["EXP07_TEST_GRID_T0"])
kw = dict(seq_len={SEQ}, val_class_seqs={VCS}, restore_check="always")
if script.endswith("train_exp07.py"):
    T.main(rest, **kw)
    sys.exit(0)
entry = load(script, "exp07_resume_entry_main")
sys.exit(entry.main(rest, **kw))
''')
    for f in (smi, probe, torchrun):
        f.chmod(0o755)
    (content / "track3data").mkdir(parents=True, exist_ok=True)
    (content / "track3data" / "manifest.json").write_text("{}\n")  # setup's, for the ledgers' manifest hash
    env = dict(EXP07_TEST="1", EXP07_CONTENT=str(content), EXP07_BOOT_ID_FILE=str(bootf), EXP07_NVIDIA_SMI=str(smi),
               EXP07_PYTHON_FOR_PROBE=str(probe), EXP07_TORCHRUN=str(torchrun), EXP07_FAKE_GPU=gpu,
               EXP07_TEST_NO_COMPILE="1", EXP07_TEST_GRID_T0="64", EXP07_TEST_SMI_S="0.2",
               EXP07_TEST_HEARTBEAT_S="0.5", EXP07_TEST_POLL_S="0.1", EXP07_TEST_WATCH_S="0.3",
               EXP07_TEST_START_WAIT_S="90", EXP07_TEST_KILL_GRACE_S="5", EXP07_TEST_DRIVE_TIMEOUT_S="30")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return SimpleNamespace(content=content, drive=TC.default_drive(), boot=bootf, bin=bin_)


def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def make_data(root, sizes, *, seed=0, reserved=()):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    names = []
    for i, n in enumerate(sizes, start=1):
        names.append(f"fineweb_train_{i:06d}.bin")
        write_shard(root / names[-1], rng.integers(0, T.VOCAB_SIZE, size=n))
    write_shard(root / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    js = root.parent / f"{root.name}_reserved_files.json"
    js.write_text(json.dumps({"train_files": names, "reserved": [
        {"name": n, "sha256": "0" * 64} for n in (reserved or ["fineweb_train_000099.bin"])]}))
    return SimpleNamespace(dir=root, json=js, names=names)


def small(unit, data, *, attempt=1, max_steps=6, **kw):
    """A run of the unit (todo1_items' keys) at B = 64 tokens and seq_len 64."""
    line = 3 if "_ns5_mu0950_" in unit else 2 if "_ns5_" in unit else 1
    run = I.run_keys(unit, line=line, batch=SEQ, seed=1, mbs=1, max_steps=max_steps, data_dir=data.dir,
                     reserved_files=data.json, val_grid="grid", ckpt_grid=8)["run"]
    run.update(ewa_taus=[0.9], val_microbatch_seqs=1)
    run.update(kw)
    return dict(run, run_id=I.run_id(unit, attempt), unit=unit, attempt=attempt, retry_of=None)


def warmup_batch_from_run_id(monkeypatch, tmp_path):
    """Part 7 (todo1.md revision 5): the small runs here train at B = SEQ under stage 1's run ids (_b524288_,
    _b65536_), so their config.json on Drive differs from the run id by design, and todo1_items.run_batch refuses them
    (each test checks that first). After that, for the checks that follow, the warmup check takes the run id's batch,
    read by the tool itself, once this has asserted that config.json's run.batch_tokens is SEQ."""
    real = I.run_batch
    nowhere = tmp_path / "no_config_here"

    def run_batch(drive, rid):
        cfg = Path(drive) / rid / "config.json"
        if cfg.exists():
            assert json.loads(cfg.read_text())["run"]["batch_tokens"] == SEQ, rid
        return real(nowhere, rid)
    monkeypatch.setattr(I, "run_batch", run_batch)


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


def session(env, units="25"):
    return R.session_begin(env.drive, units, "2026-12-23T09:00:00-05:00")


def wait_ended(pid, drive, timeout=600):
    """watch until the process ends (watch is also what a person runs)."""
    t0 = time.time()
    code = R.watch(pid, drive)
    assert code == 0 and time.time() - t0 < timeout
    return C.read_json(C.supervisor_root() / f"process_{pid}" / "process.json")


def ledger(drive, rid, status, **kw):
    led = dict(run_id=rid, status=status, segments=[], heartbeats=[], batch_tokens=SEQ)
    led.update(kw)
    TC.drive_write(TC.ledger_path(drive, rid), C.json_text(led))
    return led


def end_json(drive, rid, status, **kw):
    (Path(drive) / rid).mkdir(parents=True, exist_ok=True)
    (Path(drive) / rid / "end.json").write_text(json.dumps(dict(run_id=rid, status=status, steps=1, **kw)))


# ----------------------------------------------------------------------------- test 8: the items' runs

RUN_ID = r"^exp07-todo1-(gpucheck|timing|resume|mbfit|detprobe)_(svd_mu0000|ns5_mu0000|ns5_mu0950)_b(524288|65536)" \
         r"_s[12]_(a100|l4)(_(u1|u2|r|m64|m32|m16))?_a[1-9][0-9]*$"


def all_processes(l4_mbs=32, dropped=(), det=True):
    out = {}
    for item in I.ITEMS:
        out[item] = I.item_processes(item, data_dir="/content/track3data/fineweb10B",
                                     reserved="/content/track3data/reserved_files.json", l4_mbs=l4_mbs,
                                     dropped=dropped, deterministic=det)
    return out


def test_08_run_ids_steps_dump_and_extra_val():
    import re
    procs = all_processes()
    assert I.run_id(I.unit_name("gpucheck", 3, 524288, 1, "a100"), 1) == "exp07-todo1-gpucheck_ns5_mu0950_b524288_s1_a100_a1"
    for item, ps in procs.items():
        for p in ps:
            for u in p["units"]:
                rid = I.run_id(u["unit"], 12)
                assert re.match(RUN_ID, rid), rid
                assert len(rid) <= U.MAX_ID and I.parse_run_id(rid) == (u["unit"], 12)
                run = dict(u["run"], run_id=rid)
                checked = T.validate_run(run)  # every key the training checks; none from the command line
                assert R.settings_sha256(run) == T.run_settings_sha256(checked)
                assert (run["lr_ref"], run["aux_mult"], run["warmup_steps"]) == (0.018, 1.0, 0)
                assert run["ewa_taus"] == [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]
                assert run["ewa_radius"] == ["restore"] and run["val_microbatch_seqs"] == 64
                assert run["val_subset_m"] == 8
                assert (run["target_loss"], run["fine_margin"], run["stop_versions"]) == (None, None, None)
                assert run["fine_from_start"] is False and run["stop_at_target"] is False
                assert run["data_dir"] == "/content/track3data/fineweb10B"
                assert run["reserved_files"] == "/content/track3data/reserved_files.json"
    # the checkpoint steps: ckpt_grid 4 of train_exp07, and the last step
    for b, want in ((524288, [10, 14, 20, 27, 39, 54, 77, 108, 153, 200]), (65536, [77, 108, 153, 200])):
        assert I.coarse_steps(b, 200) == want == T.grid_steps(b, 200, 4) + [200]
    # gpucheck: grid val with subset 8, ckpt_grid 4, the dump at 109 for the A100's s1 only, the extra vals
    g = procs["gpucheck_a100"][0]
    assert [u["unit"].split("-")[-1] for u in g["units"]] == [
        "gpucheck_ns5_mu0950_b524288_s1_a100", "gpucheck_ns5_mu0950_b524288_s2_a100",
        "timing_svd_mu0000_b524288_s1_a100", "timing_ns5_mu0000_b524288_s1_a100"]
    assert g["resume_every"] == "ckpt" and len(procs["gpucheck_a100"]) == 1
    s1, s2 = g["units"][0]["run"], g["units"][1]["run"]
    assert s1["dump_step"] == 109 and s2["dump_step"] is None and s1["max_steps"] == 200 and s1["ckpt_grid"] == 4
    assert s1["val_grid"] == "grid" and s1["microbatch_seqs"] == 64 and s1["seed"] == 1 and s2["seed"] == 2
    extra = [(e["step"], e["subset_m"], e["versions"]) for e in s1["extra_val"]]
    # (a) of the answer of 2026-12-22: 108 and 153 added to the whole val's raw rows
    assert extra == [(100, 1, ["raw"]), (108, 1, ["raw"]), (120, 1, ["raw"]), (140, 1, ["raw"]), (153, 1, ["raw"]),
                     (160, 1, ["raw"]), (180, 1, ["raw"]), (200, 1, "all"), (200, 2, "all"), (200, 4, "all")]
    for t in g["units"][2:]:
        r = t["run"]
        assert (r["max_steps"], r["val_grid"], r["ckpt_grid"], r["timing"], r["dump_step"]) == (60, "ends", None, True,
                                                                                            None)
    # timing65k, detprobe, resume, mbfit
    t65 = procs["timing65k"][0]["units"]
    assert [(u["run"]["polar"], u["run"]["mu"], u["run"]["batch_tokens"]) for u in t65] == [
        ("svd", 0.0, 65536), ("ns5", 0.0, 65536), ("ns5", 0.95, 65536)]
    d = procs["detprobe"][0]
    assert d["deterministic"] is True and d["units"][0]["run"]["max_steps"] == 3 and d["units"][0]["run"]["val_grid"] \
        == "ends"
    r1 = procs["resume1"][0]
    assert r1["entry"] == "resume1" and r1["resume_every"] == "ckpt" and r1["deterministic"] is True
    assert [u["unit"].rsplit("_", 1)[1] for u in r1["units"]] == ["u1", "u2", "r"]
    assert all(u["run"]["max_steps"] == 200 and u["run"]["ckpt_grid"] == 4 for u in r1["units"])
    assert I.coarse_steps(65536, 200)[1] == I.KILL_STATE_STEP == I.KILL_AFTER_STEP - 1 == I.DUMP_STEP - 1
    assert all_processes(det=False)["resume1"][0]["deterministic"] is False
    mb = procs["mbfit"]
    assert [p["units"][0]["run"]["microbatch_seqs"] for p in mb] == [64, 32, 16]
    assert all(p["units"][0]["run"]["max_steps"] == 5 and len(p["units"]) == 1 for p in mb)


def test_08_the_l4_process_and_the_drops():
    """(b) and (c) of the answer of 2026-12-22: timing_l4 with mbfit's microbatch, after gpucheck_l4 in one process;
    dropped, gpucheck_l4 runs alone."""
    procs = all_processes(l4_mbs=16)
    p = procs["gpucheck_l4"]
    assert len(p) == 1 and p[0]["resume_every"] == "ckpt"
    assert [u["unit"].split("-")[-1] for u in p[0]["units"]] == ["gpucheck_ns5_mu0950_b524288_s1_l4",
                                                                 "timing_svd_mu0000_b524288_s1_l4"]
    assert [u["run"]["microbatch_seqs"] for u in p[0]["units"]] == [16, 16]
    assert procs["timing_l4"][0]["units"][0]["run"]["microbatch_seqs"] == 16
    assert p[0]["units"][0]["run"]["dump_step"] is None
    alone = all_processes(l4_mbs=16, dropped=("timing_l4",))["gpucheck_l4"][0]["units"]
    assert [u["unit"].split("-")[-1] for u in alone] == ["gpucheck_ns5_mu0950_b524288_s1_l4"]
    assert [u["run"]["batch_tokens"] for u in all_processes(dropped=("timing_l4", "timing65k_line2"))["timing65k"][0][
        "units"]] == [65536, 65536]
    with pytest.raises(ValueError, match="mbfit"):
        I.item_processes("gpucheck_l4", data_dir="d", reserved="r")


def test_08_the_command_line_has_no_lr_batch_seed_or_steps():
    for extra in (["--lr-ref", "0.1"], ["--batch-tokens", "65536"], ["--seed", "3"], ["--max-steps", "10"],
                  ["--microbatch-seqs", "8"], ["--runs", "x.json"]):
        with pytest.raises(SystemExit) as e:
            R.parse(["start", "--item", "gpucheck_a100", "--units-now", "20"] + extra)
        assert e.value.code == 2
    with pytest.raises(SystemExit):
        R.parse(["start", "--item", "gpucheck_g4", "--units-now", "20"])
    with pytest.raises(SystemExit):
        R.parse(["start", "--units-now", "20"])  # neither --item nor --drop
    a = R.parse(["start", "--item", "resume2", "--units-now", "20.5"])
    assert (a.item, a.units_now) == ("resume2", "20.5")


def sessions_with(env, used):
    """A closed session that used `used` units (25 - (25 - used)), then a new open one of this runtime."""
    s = session(env, "25")
    R.session_end(env.drive, str(Decimal(25) - Decimal(used)))
    return session(env, str(Decimal(25) - Decimal(used)))


def start_args(item=None, units="20", drop=None):
    return SimpleNamespace(drive=None, item=item, units_now=units, drop=drop)


def test_08_the_cost_check_starts_at_30_and_stops_above(tmp_path, monkeypatch, capsys):
    """The answer of 2026-12-22 (cost): used + the rows not finished; <= 30 goes on, > 30 starts nothing and shows
    the drop order. 11.5 used + the 6 rows (18.5) = 30 exactly."""
    env = fake_env(monkeypatch, tmp_path)
    sessions_with(env, "11.5")
    reached = []

    def probe_reached():
        reached.append(True)
        raise C.Refused("stop here")
    monkeypatch.setattr(R, "probe", probe_reached)
    # 11.5 + 18.5 = 30: the check passes and start goes on (to the probe)
    with pytest.raises(C.Refused, match="stop here"):
        R.start(start_args("gpucheck_a100", units="13.5"))
    assert reached == [True]
    out = capsys.readouterr().out
    assert "used + not finished = 30.0 (cap 30)" in out and "nothing starts" not in out
    # 0.1 more used: 30.1 > 30, nothing starts, the order is shown
    code, pid = R.start(start_args("gpucheck_a100", units="13.4"))
    assert (code, pid) == (3, None) and reached == [True]
    out = capsys.readouterr().out
    assert "used + not finished = 30.1 (cap 30)" in out
    assert "timing_l4 -> timing65k_line2 -> gpucheck_l4" in out and "start --drop timing_l4" in out
    assert not C.supervisor_root().exists()


def test_08_a_row_stays_until_all_its_items_are_complete(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    det, u1, u2, r = (I.unit_name("detprobe", 3, 65536, 1, "a100"),) + tuple(
        I.unit_name("resume", 3, 65536, 1, "a100", t) for t in ("u1", "u2", "r"))
    for unit, st in ((det, "complete"), (u1, "complete"), (u2, "complete")):
        end_json(env.drive, I.run_id(unit, 1), st)
    ledger(env.drive, I.run_id(r, 1), I.KILLED)
    done = R.done_items(env.drive)
    assert {"detprobe", "resume1"} <= done and "resume2" not in done
    assert "3 中断と再開とdetprobe" in [n for n, _ in I.pending_rows(done)]
    end_json(env.drive, I.run_id(r, 1), "complete")
    assert "3 中断と再開とdetprobe" not in [n for n, _ in I.pending_rows(R.done_items(env.drive))]
    # detprobe's exception is a result and ends its item; row 4 (part 4's) always stays in part 3
    end_json(env.drive, I.run_id(det, 1), "exception")
    assert "detprobe" in R.done_items(env.drive)
    assert "4 推定のテストと時間" in [n for n, _ in I.pending_rows(R.done_items(env.drive))]


def test_08_drops_only_the_head_and_never_lower_the_estimate(tmp_path, monkeypatch, capsys):
    env = fake_env(monkeypatch, tmp_path)
    sessions_with(env, "12")
    with pytest.raises(C.Refused, match="only the head of the drop order may be dropped now: timing_l4"):
        R.start(start_args(drop="timing65k_line2", units="13"))
    assert not (env.drive / "drops.jsonl").exists()
    code, _ = R.start(start_args(drop="timing_l4", units="13"))
    out = capsys.readouterr().out
    assert code == 3 and "dropped timing_l4" in out and "used + not finished = 30.5 (cap 30)" in out
    rows = C.read_jsonl(env.drive / "drops.jsonl")
    assert [d["name"] for d in rows] == ["timing_l4"] and rows[0]["unit"] == I.drop_unit("timing_l4")
    assert rows[0]["at"].endswith("Z") and rows[0]["session_id"] == TC.current_session(env.drive)["session_id"]
    assert [d["name"] for d in TC.current_session(env.drive)["drops"]] == ["timing_l4"]
    with pytest.raises(C.Refused, match="was dropped already"):
        R.start(start_args(drop="timing_l4", units="13"))
    # the next head; a unit that has run cannot be dropped
    end_json(env.drive, I.run_id(I.drop_unit("timing65k_line2"), 1), "complete")
    with pytest.raises(C.Refused, match="has run already"):
        R.start(start_args(drop="timing65k_line2", units="13"))
    used, total, rows_left = R.cost_report(env.drive)
    assert total == Decimal("30.5")  # the drop took nothing off


# ----------------------------------------------------------------------------- start's other checks, plans, sessions

def test_08_plans_skip_complete_runs_and_restart_interrupted_ones(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    kw = dict(data_dir="/d", reserved="/r.json")
    s1, s2 = (I.unit_name("gpucheck", 3, 524288, s, "a100") for s in (1, 2))
    end_json(env.drive, I.run_id(s1, 1), "complete")
    ledger(env.drive, I.run_id(s2, 1), "interrupted")
    cmds = R.plan_item("gpucheck_a100", env.drive, **kw)
    assert [r["run_id"] for r in cmds[0]["runs"]] == [I.run_id(s2, 2)] + [
        I.run_id(I.unit_name("timing", k, 524288, 1, "a100"), 1) for k in (1, 2)]
    assert cmds[0]["runs"][0]["retry_of"] == I.run_id(s2, 1)
    (env.drive / I.run_id(s2, 2)).mkdir()  # a start that failed before its ledger: counted
    assert R.plan_item("gpucheck_a100", env.drive, **kw)[0]["runs"][0]["run_id"] == I.run_id(s2, 3)
    ledger(env.drive, I.run_id(s2, 3), "tool_error")
    with pytest.raises(C.Refused, match="only an interrupted run is run again"):
        R.plan_item("gpucheck_a100", env.drive, **kw)
    # resume waits for detprobe; its mode follows it; u1 again alone is a plain process
    with pytest.raises(C.Refused, match="waits for detprobe"):
        R.plan_item("resume1", env.drive, **kw)
    det = I.unit_name("detprobe", 3, 65536, 1, "a100")
    end_json(env.drive, I.run_id(det, 1), "exception")
    p = R.plan_item("resume1", env.drive, **kw)[0]
    assert p["deterministic"] is False and p["entry"] == "resume1" and len(p["runs"]) == 3
    u1, u2, r = (I.unit_name("resume", 3, 65536, 1, "a100", t) for t in ("u1", "u2", "r"))
    ledger(env.drive, I.run_id(u1, 1), "interrupted")
    end_json(env.drive, I.run_id(u2, 1), "complete")
    ledger(env.drive, I.run_id(r, 1), I.KILLED)
    p = R.plan_item("resume1", env.drive, **kw)[0]
    assert [x["run_id"] for x in p["runs"]] == [I.run_id(u1, 2)] and p["entry"] == "train"
    # resume2 needs r killed with the state of step 108 on the mirror
    with pytest.raises(C.Refused, match="resume2: .*state.pt does not exist"):
        R.plan_item("resume2", env.drive, **kw)
    # mbfit: 64 oom in training -> 32; oom in a val -> refused
    m64, m32 = (I.unit_name("mbfit", 3, 524288, 1, "l4", f"m{m}") for m in (64, 32))
    end_json(env.drive, I.run_id(m64, 1), "oom")
    ledger(env.drive, I.run_id(m64, 1), "oom", mbfit_oom_phase="train")
    end_json(env.drive, I.run_id(m64, 1), "oom")
    p = R.plan_item("mbfit", env.drive, **kw)
    assert [x["runs"][0]["unit"] for x in p] == [m32, I.unit_name("mbfit", 3, 524288, 1, "l4", "m16")]
    ledger(env.drive, I.run_id(m64, 1), "oom", mbfit_oom_phase="val")
    with pytest.raises(C.Refused, match="mbfit: .* ended oom"):
        R.plan_item("mbfit", env.drive, **kw)
    with pytest.raises(C.Refused, match="needs mbfit's result"):
        R.plan_item("gpucheck_l4", env.drive, **kw)


def test_08_ask_statuses_and_the_warmup_check_stop_stage_1(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    m64 = I.unit_name("mbfit", 3, 524288, 1, "l4", "m64")
    end_json(env.drive, I.run_id(m64, 1), "oom")
    ledger(env.drive, I.run_id(m64, 1), "oom", mbfit_oom_phase="train")
    det = I.unit_name("detprobe", 3, 65536, 1, "a100")
    end_json(env.drive, I.run_id(det, 1), "exception")
    assert R.ask_problems(env.drive) == []
    t = I.unit_name("timing", 1, 65536, 1, "a100")
    ledger(env.drive, I.run_id(t, 1), "running")
    assert R.ask_problems(env.drive) == [f"{I.run_id(t, 1)} is still running (classify it first if it is not)"]
    end_json(env.drive, I.run_id(t, 1), "nonfinite")
    assert R.ask_problems(env.drive) == [f"{I.run_id(t, 1)} ended nonfinite"]
    end_json(env.drive, I.run_id(t, 1), "complete")
    rows = [dict(step=k, train_loss=10.0 - 0.01 * k) for k in range(1, 51)]
    rows[29]["train_loss"] = 10.0 - 0.01 * 30 + 1.0  # the 5-step average of 26-30 is 0.19 above that of 25-29
    (env.drive / I.run_id(t, 1) / "train_loss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    # part 7 (todo1.md revision 5): t is a 65,536 run, whose average is over 40 steps from step 40 on (every window
    # holds step 30), so the rise stops nothing there; in a 524,288 run (5 steps up to step 50, revision 4's) it does
    assert R.ask_problems(env.drive) == []
    big = I.unit_name("timing", 1, I.B_BIG, 1, "a100")
    end_json(env.drive, I.run_id(big, 1), "complete")
    (env.drive / I.run_id(big, 1) / "train_loss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    probs = R.ask_problems(env.drive)
    assert len(probs) == 1 and "the warmup check fails at step 30" in probs[0]
    assert probs[0].startswith(f"{I.run_id(big, 1)}: the warmup check fails at step 30 (5-step average ")


def test_08_sessions_and_the_units_used(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    s = session(env, "100")
    with pytest.raises(C.ToolError, match="sessions still open"):
        session(env, "99")
    R.session_add(env.drive, "units", "97.5")
    R.session_purchase(env.drive, "50")
    R.session_end(env.drive, "140")
    # used: 100 - 140 + 50 bought = 10
    assert TC.used_so_far(TC.sessions(env.drive)) == Decimal(10)
    s2 = session(env, "140")
    env.boot.write_text("boot-other\n")
    with pytest.raises(C.ToolError, match="this runtime's id is that of session"):
        R.session_end(env.drive, "139", s2["session_id"], other=True)
    shutil.rmtree(C.tmp_dir())  # a new VM: a new runtime id
    R.session_end(env.drive, "138", s2["session_id"], other=True)
    assert TC.used_so_far(TC.sessions(env.drive)) == Decimal(12)
    with pytest.raises(SystemExit):
        R.parse(["session", "begin", "--units", "x", "--read-at", "2026-12-23T09:00:00"])


def test_08_classify_uses_the_mirrors_end_and_refuses_a_closed_ledger(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    rid = I.run_id(I.unit_name("timing", 1, 65536, 1, "a100"), 1)
    led = ledger(env.drive, rid, "running", runtime_id="old", heartbeats=[dict(epoch=1000.0)], supervisor_pid=None,
                 torchrun_pid=None, **{k: "x" for k in TC.REQUIRED_AT_START if k not in ("run_id",)})
    assert R.classify(rid, env.drive, now=1000.0 + 601) == "interrupted"
    with pytest.raises(C.ToolError, match="not running"):
        R.classify(rid, env.drive)
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(led))
    end_json(env.drive, rid, "complete")
    assert R.classify(rid, env.drive, now=1000.0 + 10) == "complete"


# ----------------------------------------------------------------------------- test 9: the summary's rules

def test_09_the_constants_are_train_exp07s():
    assert (K.SEQ_LEN, K.VAL_CLASS_SEQS, K.VAL_CLASSES) == (T.SEQ_LEN, T.VAL_CLASS_SEQS, T.VAL_CLASSES)
    assert I.GPU_POINTS == (100, 120, 140, 160, 180, 200) and I.DELTA_STEPS == (108, 153)
    assert K.TRAIN_LOG_EVERY == T.TRAIN_LOG_EVERY
    # 決めること 3's interval: 5,657万 -> 8,000万 tokens at 524,288
    assert [-(-T.grid_tokens(k) // 524288) for k in (28, 32)] == [108, 153]


def test_09_gpu_mixing_at_the_boundary():
    def rows(loss):
        return [dict(step=k, subset_m=1, kinds=["extra"], versions=dict(raw=dict(loss=loss(k), class_sums=[0] * 8)))
                for k in I.GPU_POINTS]
    base = lambda k: 4.0 - k / 1024  # noqa: E731  (every value exact in binary)
    same = K.decide1(dict(a100_s1=rows(base), a100_s2=rows(lambda k: base(k) + 0.25),
                          l4_s1=rows(lambda k: base(k) - 0.25)))
    assert Decimal(same["d_seed"]) == Decimal(same["d_gpu"]) == Decimal("0.25") and same["mix_allowed"] is True
    more = K.decide1(dict(a100_s1=rows(base), a100_s2=rows(lambda k: base(k) + 0.25),
                          l4_s1=rows(lambda k: base(k) - 0.25 - (1e-12 if k == 100 else 0))))
    assert more["mix_allowed"] is False
    assert K.decide1(dict(a100_s1=rows(base), a100_s2=rows(base), l4_s1=None))["status"] == K.NOT_YET


def test_09_the_val_part_rule_and_its_sd():
    assert abs(K.sd([Decimal(1), Decimal(2), Decimal(3), Decimal(4)]) - (Decimal(5) / 3).sqrt()) < Decimal("1e-25")
    # Delta_m from the class sums: whole = mean of the 8 classes; 1/8 = class 0; 1/4 = classes 0, 4; 1/2 = 0, 2, 4, 6
    per = T.VAL_CLASS_SEQS * T.SEQ_LEN
    sums = [per * x for x in (3.0, 3.5, 3.25, 3.5, 3.25, 3.5, 3.25, 3.5)]  # whole 3.34375
    assert K.part_loss(sums, 1) == Decimal("3.34375") and K.part_loss(sums, 8) == Decimal(3)
    assert K.part_loss(sums, 4) == Decimal("3.125") and K.part_loss(sums, 2) == Decimal("3.1875")

    def run_rows(shift):
        out = []
        for i, k in enumerate(I.GPU_POINTS):
            s = list(sums)
            s[0] += per * shift(i)  # only 1/8, 1/4 and 1/2 move with class 0
            out.append(dict(step=k, subset_m=1, kinds=["extra"], versions=dict(raw=dict(loss=0.0, class_sums=s))))
        return out
    flat = K.decide2(dict(a100_s1=run_rows(lambda i: 0), a100_s2=run_rows(lambda i: 0), l4_s1=run_rows(lambda i: 0)))
    assert flat["chosen"] == "1/8" and flat["sd"]["1/8"] == "0" and flat["points"] == 18
    # class 0 moving by +-0.008 (alternating, 9 and 9): sd(Delta_8) = 0.007 x sqrt(18/17), Delta_4 half and
    # Delta_2 a quarter of it (the class's weight in each part)
    wide = K.decide2(dict(a100_s1=run_rows(lambda i: 0.008 * (-1) ** i), a100_s2=run_rows(lambda i: 0.008 * (-1) ** i),
                          l4_s1=run_rows(lambda i: 0.008 * (-1) ** i)))
    sd8, sd4, sd2 = (Decimal(wide["sd"][p]) for p in ("1/8", "1/4", "1/2"))
    assert sd8 > Decimal("0.001") and sd4 > Decimal("0.001") and sd2 > Decimal("0.001") and wide["chosen"] == "whole"
    # class 0 moves Delta_8 by 7/8, Delta_4 by 3/8 and Delta_2 by 1/8 of its change
    assert abs(sd8 / sd4 - Decimal(7) / 3) < Decimal("1e-9") and abs(sd8 / sd2 - 7) < Decimal("1e-9")
    assert K.decide2(dict(a100_s1=None, a100_s2=None, l4_s1=None))["status"] == K.NOT_YET


def record_drops(drive, names, *, in_log=True, in_session=True):
    """start --drop's two records: drops.jsonl (todo1's) and a session's drops."""
    Path(drive).mkdir(parents=True, exist_ok=True)
    rows = [dict(name=n, unit=I.drop_unit(n), at="2026-12-23T10:00:00Z") for n in names]
    if in_log:
        (Path(drive) / "drops.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if in_session:
        TC.drive_write(TC.session_path(drive, "s1"), C.json_text(dict(session_id="s1", closed=True, drops=rows)))


N_CLASS = T.VAL_CLASS_SEQS * T.SEQ_LEN
UNIT = Decimal("0.0005")  # Delta_8 moves by e x UNIT when class 0 gains e x UNIT x N and class 1 loses as much


def gc_rows(es, delta_pairs):
    """A gpucheck run's whole-val raw rows: at the 6 points, class sums with Delta_8 = e x 0.0005 exactly (Delta_4 and
    Delta_2 a half and a quarter of it, the whole val 3); at 108 and 153, the losses of the pair (決めること 3)."""
    rows = []
    for k, e in zip(I.GPU_POINTS, es):
        shift = Decimal(e) * UNIT * N_CLASS
        sums = [3 * N_CLASS] * 8
        sums = [Decimal(x) for x in sums]
        sums[0] += shift
        sums[1] -= shift
        rows.append(dict(step=k, subset_m=1, kinds=["extra"], versions=dict(raw=dict(
            loss=3.0, class_sums=[float(str(x)) for x in sums]))))
    for k, loss in zip(I.DELTA_STEPS, delta_pairs):
        rows.append(dict(step=k, subset_m=1, kinds=["extra"], versions=dict(raw=dict(loss=loss, class_sums=[0.0] * 8))))
    return rows


def test_09_revision_3_dropped_l4_uses_the_a100s_12_points_and_2_deltas(tmp_path):
    """todo1.md revision 3: dropped (in both records), 2 is the A100's 12 points with n - 1 = 11 and 3 the A100's two
    deltas; the L4's rows, even when there, are not used. Boundaries: sd exactly 0.001 keeps 1/8; a sum of squares
    whose sd is over 0.001 with 11 but not with 12 takes 1/4; a delta of exactly 0.1 keeps 0.1, 0.1001 gives 0.25."""
    record_drops(tmp_path, ["timing_l4", "timing65k_line2", "gpucheck_l4"])
    wild = gc_rows([40] * 6, (4.2, 3.0))
    exact = [4, -4, 2, -2, 1, -1, 1, -1, 0, 0, 0, 0]  # sum of e^2 44: sd = 0.0005 x sqrt(44 / 11) = 0.001
    gc = dict(a100_s1=gc_rows(exact[:6], (4.2, 4.1)), a100_s2=gc_rows(exact[6:], (4.3, 4.25)), l4_s1=wild)
    d = K.decide_gpu(tmp_path, gc)
    assert d["d1"]["mix_allowed"] is False and d["d1"]["status"] == "gpucheck_l4 dropped"
    assert d["d2"]["runs"] == ["a100_s1", "a100_s2"] and (d["d2"]["points"], d["d2"]["sd_divisor"]) == (12, 11)
    assert Decimal(d["d2"]["sd"]["1/8"]) == Decimal("0.001") and d["d2"]["chosen"] == "1/8"
    assert Decimal(d["d2"]["sd"]["1/4"]) == Decimal("0.0005") and Decimal(d["d2"]["sd"]["1/2"]) == Decimal("0.00025")
    assert d["d3"]["runs"] == ["a100_s1", "a100_s2"] and Decimal(d["d3"]["delta_max"]) == Decimal("0.1")
    assert d["d3"]["margin"] == "0.1"
    over = [4, -4, 2, -2, 1, -1, 1, -1, 1, -1, 0, 0]  # 46: 0.0005 x sqrt(46 / 11) > 0.001 >= 0.0005 x sqrt(46 / 12)
    assert UNIT * (Decimal(46) / 12).sqrt() <= Decimal("0.001") < UNIT * (Decimal(46) / 11).sqrt()
    gc = dict(a100_s1=gc_rows(over[:6], (4.2, 4.0999)), a100_s2=gc_rows(over[6:], (4.3, 4.25)), l4_s1=wild)
    d = K.decide_gpu(tmp_path, gc)
    assert Decimal(d["d2"]["sd"]["1/8"]) > Decimal("0.001") and d["d2"]["chosen"] == "1/4"
    assert d["d3"]["margin"] == "0.25"
    gc["l4_s1"] = None
    assert K.decide_gpu(tmp_path, gc)["d2"]["chosen"] == "1/4"  # the L4's record is not needed


def test_09_revision_3_not_dropped_uses_the_three_runs_18_points(tmp_path):
    exact = [4, -4, 4, -4, 1, -1, 1, -1] + [0] * 10  # 68: sd = 0.0005 x sqrt(68 / 17) = 0.001
    pairs = [(4.2, 4.1), (4.3, 4.25), (4.2, 3.9)]
    gc = {n: gc_rows(exact[6 * i:6 * i + 6], pairs[i]) for i, n in enumerate(K.ALL_THREE)}
    d = K.decide_gpu(tmp_path, gc)
    assert d["d2"]["runs"] == list(K.ALL_THREE) and (d["d2"]["points"], d["d2"]["sd_divisor"]) == (18, 17)
    assert Decimal(d["d2"]["sd"]["1/8"]) == Decimal("0.001") and d["d2"]["chosen"] == "1/8"
    assert Decimal(d["d3"]["delta_max"]) == Decimal("0.3") and d["d3"]["margin"] == "0.60"
    assert "mix_allowed" in d["d1"]
    over = [4, -4, 4, -4, 1, -1, 1, -1, 1, -1] + [0] * 8  # 70: over 0.001 with 17, not with 18
    assert UNIT * (Decimal(70) / 18).sqrt() <= Decimal("0.001") < UNIT * (Decimal(70) / 17).sqrt()
    gc = {n: gc_rows(over[6 * i:6 * i + 6], pairs[i]) for i, n in enumerate(K.ALL_THREE)}
    assert K.decide_gpu(tmp_path, gc)["d2"]["chosen"] == "1/4"
    # not dropped and no L4 gpucheck: 1 to 3 are not yet, with the reason
    gc["l4_s1"] = None
    for k, v in K.decide_gpu(tmp_path, gc).items():
        assert v["status"] == K.NOT_YET and v["missing"] == ["l4_s1"] and v["reason"], k
    # only timing_l4 dropped: still the three runs
    record_drops(tmp_path, ["timing_l4"])
    assert K.decide_gpu(tmp_path, gc)["d2"]["missing"] == ["l4_s1"]


def test_09_revision_3_drop_records_that_disagree_decide_nothing(tmp_path):
    exact = [4, -4, 2, -2, 1, -1, 1, -1, 0, 0, 0, 0]
    gc = dict(a100_s1=gc_rows(exact[:6], (4.2, 4.1)), a100_s2=gc_rows(exact[6:], (4.3, 4.25)), l4_s1=None)
    for log, sess in ((True, False), (False, True)):
        shutil.rmtree(tmp_path)
        record_drops(tmp_path, ["timing_l4", "timing65k_line2", "gpucheck_l4"], in_log=log, in_session=sess)
        for k, v in K.decide_gpu(tmp_path, gc).items():
            assert v["status"] == K.NOT_YET and "disagree" in v["reason"], (k, log)


def test_09_decisions_1_to_3_when_gpucheck_l4_was_dropped(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    record_drops(env.drive, ["timing_l4", "timing65k_line2", "gpucheck_l4"])
    monkeypatch.setattr(K, "safe_commit", lambda: "test")
    res = K.summarize(env.drive)
    d = res["decisions"]
    assert d["d1"]["mix_allowed"] is False and d["d1"]["status"] == "gpucheck_l4 dropped"
    assert d["d2"]["status"] == d["d3"]["status"] == K.NOT_YET and d["d2"]["missing"] == ["a100_s1", "a100_s2"]
    assert I.drop_unit("gpucheck_l4") in res["dropped"] and I.drop_unit("gpucheck_l4") not in res["planned_units"]
    md = K.markdown(res)
    assert "まだない" in md and "| compiles |" in md


def test_09_the_choice_of_the_part_at_exactly_0_001(monkeypatch):
    def fake_sd(values):
        return fake_sd.sds.pop(0)
    monkeypatch.setattr(K, "sd", fake_sd)
    rows = [dict(step=k, subset_m=1, kinds=[], versions=dict(raw=dict(loss=0.0, class_sums=[1.0] * 8)))
            for k in I.GPU_POINTS]
    case = dict(a100_s1=rows, a100_s2=rows, l4_s1=rows)
    for sds, want in (([Decimal("0.001"), Decimal(1), Decimal(1)], "1/8"),
                      ([Decimal("0.0010000000001"), Decimal("0.001"), Decimal(1)], "1/4"),
                      ([Decimal(1), Decimal(1), Decimal("0.001")], "1/2"),
                      ([Decimal(1), Decimal(1), Decimal("0.0010000000001")], "whole")):
        fake_sd.sds = list(sds)
        assert K.decide2(case)["chosen"] == want


def test_09_the_margin_rule():
    assert K.margin(Decimal("0.1")) == Decimal("0.1")
    assert K.margin(Decimal("0.05")) == Decimal("0.1")
    assert K.margin(Decimal("0.1000001")) == Decimal("0.25")  # 2 x 0.1000001 = 0.2000002 -> 0.25
    assert K.margin(Decimal("0.125")) == Decimal("0.25")
    assert K.margin(Decimal("0.13")) == Decimal("0.30")

    def rows(a, b):
        return [dict(step=108, subset_m=1, kinds=["extra"], versions=dict(raw=dict(loss=a, class_sums=[0] * 8))),
                dict(step=153, subset_m=1, kinds=["extra"], versions=dict(raw=dict(loss=b, class_sums=[0] * 8)))]
    d = K.decide3(dict(a100_s1=rows(4.2, 4.1), a100_s2=rows(4.3, 4.25), l4_s1=rows(4.2, 4.14)))
    assert d["delta_max"] == str(Decimal("4.2") - Decimal("4.1")) and d["margin"] == "0.1"
    d = K.decide3(dict(a100_s1=rows(4.2, 4.0625), a100_s2=rows(4.3, 4.25), l4_s1=rows(4.2, 4.14)))
    assert d["margin"] == "0.30"  # 2 x 0.1375 = 0.275 -> 0.30


def test_09_the_warmup_check_at_0_1():
    base = {k: 5.0 for k in range(1, 51)}
    assert I.ma5_violation(base) is None
    up = dict(base)
    up[20] = 5.5  # the 5-step average of steps 16-20 is 5.1: 0.1 above the least (5.0)
    v = I.ma5_violation(up)
    assert v[0] == 20 and v[1] - v[2] == Decimal("0.1")
    up[20] = 5.4999999
    assert I.ma5_violation(up) is None


def test_09_test_3s_normal_mode_formula(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    units = {t: I.unit_name("resume", 3, 65536, 1, "a100", t) for t in ("u1", "u2", "r")}
    det = I.unit_name("detprobe", 3, 65536, 1, "a100")
    runs = {det: dict(status="exception")}

    def put(t, losses):
        rid = I.run_id(units[t], 1)
        (env.drive / rid).mkdir(parents=True, exist_ok=True)
        (env.drive / rid / "val.jsonl").write_text("".join(json.dumps(dict(step=s, subset_m=8, kinds=["coarse"],
                                                                           versions=dict(raw=dict(loss=x, class_sums=[
                                                                               0] * 8)))) + "\n"
                                                           for s, x in losses.items()))
        (env.drive / rid / "end.json").write_text(json.dumps(dict(status="complete", final_params_sha256="f")))
        runs[units[t]] = dict(run_id=rid, status="complete")
    put("u1", {77: 4.0, 200: 3.5})
    put("u2", {77: 4.0005, 200: 3.5})
    put("r", {77: 4.0, 200: 3.5015})  # 0.0015 = 3 x 0.0005: allowed exactly
    monkeypatch.setattr(K, "state_check", lambda drive, rid: dict(passed=True))
    res = K.test3(env.drive, runs)
    assert res["mode"] == "normal" and res["max_u2_u1"] == "0.0005" and res["allowed"] == "0.0015"
    assert res["max_r_u1"] == "0.0015" and res["passed"] is True
    put("r", {77: 4.0, 200: 3.5016})
    assert K.test3(env.drive, runs)["passed"] is False
    put("u2", {77: 4.0, 200: 3.5})
    put("r", {77: 4.0, 200: 3.501})  # u1 = u2: the floor 0.001
    res = K.test3(env.drive, runs)
    assert res["allowed"] == "0.001" and res["passed"] is True


def test_09_step_times_leave_out_the_first_11_steps(tmp_path):
    rid = "exp07-todo1-timing_svd_mu0000_b65536_s1_a100_a1"
    (tmp_path / rid).mkdir()
    rows = [dict(step=k, step_s=100.0 if k <= 11 else 1.0 + k / 1000, data_s=0.0, fwd_bwd_s=0.5, adamw_s=0.01,
                 muonh_s=0.4, ewa_s=0.0) for k in range(1, 61)]
    (tmp_path / rid / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = K.step_times(tmp_path, None, rid, None)
    assert st["steps"] == 49 and st["step_s"] == pytest.approx(1.0 + 36 / 1000) and st["muonh_s"] == 0.4


def console_run(tmp_path, rid, times):
    pdir = tmp_path / "p"
    pdir.mkdir(exist_ok=True)
    (pdir / "process.json").write_text(json.dumps(dict(commands=[dict(index=0, run_ids=[rid])])))
    (pdir / "torchrun_0.out").write_text("".join(f"step:{k}/{len(times)} train_time:{t:.3f}s step_avg:1.00ms\n"
                                                 for k, t in enumerate(times, start=1)))
    return dict(segments=[dict(drive_process_dir=str(pdir))])


def test_09_console_step_times_leave_out_the_loss_writes_and_sit_beside_the_synchronized_mean(tmp_path):
    """The answer of 2026-12-22: the vals, checkpoints and their copies are off the clock already; the training-loss
    writes (steps 100 and 200) are on it and left out; the val rows' synchronized train_time_s over the same steps is
    recorded beside the median, and a difference over 1 % is marked."""
    for extra, over in ((29.0, True), (0.5, False)):
        rid = f"R{int(extra)}"
        t, times = 0.0, []
        for k in range(1, 201):
            t += 50.0 if k == 1 else 1.0 + (extra if k % 100 == 0 else 0.0)
            times.append(t)
        led = console_run(tmp_path, rid, times)
        (tmp_path / rid).mkdir()
        (tmp_path / rid / "val.jsonl").write_text("".join(
            json.dumps(dict(step=k, subset_m=8, kinds=["coarse"], versions={}, train_time_s=times[k - 1] if k else 0.0))
            + "\n" for k in (0, 10, 14, 100, 200)))
        st = K.step_times(tmp_path, None, rid, led)
        assert st["step_s"] == pytest.approx(1.0) and st["steps"] == 200 - 11 - 2
        assert st["left_out"] == dict(first_steps=11, log_steps=[100, 200])
        sc = st["sync_check"]
        want = (Decimal(repr(times[199])) - Decimal(repr(times[13]))) / 186
        assert (sc["from_step"], sc["to_step"]) == (14, 200) and Decimal(sc["sync_mean_s"]) == want
        assert Decimal(sc["console_mean_s"]) == want and sc["over_1pct"] is over
        assert Decimal(sc["rel_diff"]) == (Decimal("1.0") - want) / want


def test_09_console_step_times_split_by_run(tmp_path):
    pdir = tmp_path / "p"
    pdir.mkdir()
    (pdir / "process.json").write_text(json.dumps(dict(commands=[dict(index=0, run_ids=["A", "B"])])))
    lines = []
    for run, dt in (("A", 1.0), ("B", 2.0)):
        t = 0.0
        for k in range(1, 21):
            t += 50.0 if k == 1 else dt
            lines.append(f"step:{k}/20 train_time:{t:.3f}s step_avg:1.00ms")
            if k == 10:
                lines.append(f"step:{k}/20 val_loss:4.00000 train_time:{t:.3f}s step_avg:1.00ms")
    (pdir / "torchrun_0.out").write_text("\n".join(lines) + "\n")
    led = dict(segments=[dict(drive_process_dir=str(pdir))])
    assert K.step_times(tmp_path, None, "A", led)["step_s"] == pytest.approx(1.0)
    b = K.step_times(tmp_path, None, "B", led)
    assert b["step_s"] == pytest.approx(2.0) and b["steps"] == 9


def test_09_nvidia_smi_max_within_the_runs_own_times(tmp_path):
    """(c) of the answer of 2026-12-22 (the supervisor's location): the rows are cut by the run's start and end."""
    csv = tmp_path / "nvidia_smi.csv"
    rows = [R.SMI_HEADER]
    for sec, used in ((0, 9000), (10, 100), (20, 2000), (30, 3000), (40, 8000), (50, 500)):
        rows.append(f"2026-12-23T10:00:{sec:02d}.000Z,2026/12/23 10:00:{sec:02d}.000, {used}, 40960, 50")
    csv.write_text("\n".join(rows) + "\n")
    parsed = K.smi_rows(csv)
    t = TC.utc_epoch
    assert K.smi_max(parsed, [(t("2026-12-23T10:00:10Z"), t("2026-12-23T10:00:30Z"))]) == 3000
    assert K.smi_max(parsed, [(t("2026-12-23T10:00:10Z"), t("2026-12-23T10:00:20Z")),
                              (t("2026-12-23T10:00:45+00:00"), t("2026-12-23T10:00:55+00:00"))]) == 2000
    assert K.smi_max(parsed, [(t("2026-12-23T11:00:00Z"), t("2026-12-23T11:01:00Z"))]) is None
    # a run's windows: config's start to end's end; a resumed run's two parts
    drive = tmp_path / "drive"
    rid = "R"
    (drive / rid).mkdir(parents=True)
    files = dict(config=dict(started_at="2026-12-23T10:00:05+00:00"), end=dict(ended_at="2026-12-23T10:00:55+00:00"),
                 ledger=dict(kill=dict(at="2026-12-23T10:00:25Z"), segments=[dict(drive_process_dir=str(tmp_path))]))
    (drive / rid / "config.resume1.json").write_text(json.dumps(dict(resume=dict(time="2026-12-23T10:00:45+00:00"))))
    assert K.windows(drive, rid, files) == [(t("2026-12-23T10:00:05Z"), t("2026-12-23T10:00:25Z")),
                                            (t("2026-12-23T10:00:45Z"), t("2026-12-23T10:00:55Z"))]
    assert K.gpu_memory(drive, rid, files)["nvidia_smi_max_used_mib"] == 2000


# ----------------------------------------------------------------------------- the supervisor (answers 1 and 8)

def snapshot(folder):
    return {str(p.relative_to(folder)): C.sha256_file(p) for p in sorted(Path(folder).rglob("*")) if p.is_file()}


@SLOW
def test_supervisor_folder_untouched_by_the_training(tmp_path, monkeypatch):
    """Answers 1 (a)-(c) and 8 (b): the Drive's <run_id>/supervisor/ made before the run; precheck and training pass;
    a file the supervisor writes there during the run stays; a resume from the mirror with no local folder brings no
    supervisor/ to the local side; after the resumed run's checkpoints and end, the supervisor/ files are the same to
    the byte."""
    monkeypatch.setattr(T, "GRID_T0", 64)
    data = make_data(tmp_path / "data", [800, 800])
    out, mir = tmp_path / "out", tmp_path / "mir"
    rid = "S"
    sup = mir / rid / "supervisor"
    sup.mkdir(parents=True)
    (sup / "ledger.json").write_text('{"status": "running"}\n')
    (sup / "process_x").mkdir()
    (sup / "process_x" / "nvidia_smi.csv").write_text("a,b\n")
    run = small(I.unit_name("resume", 3, 65536, 1, "a100", "u1"), data, max_steps=6)
    run = {k: v for k, v in run.items() if k not in ("unit", "attempt", "retry_of")}
    run["run_id"] = rid

    def hook(event, step):
        if event == "step" and step == 2:
            (sup / "heartbeat.json").write_text('{"beat": 1}\n')  # the supervisor, during the run
        if event == "step" and step == 5:
            raise KeyboardInterrupt  # a stop after the resume state of step 4
    try:
        res = T.run_all([T.validate_run(run, SEQ, VCS)], out, device=CPU, compile_on=False, process=dict(test=True),
                        code="", on_nonfinite="stop_process", resume_every="ckpt", mirror_dir=mir, seq_len=SEQ,
                        val_class_seqs=VCS, restore_check="always", hook=hook)
        assert res.stopped == "stopped_by_user"
        assert (sup / "heartbeat.json").read_text() == '{"beat": 1}\n'  # (c)
        assert not (out / rid / "supervisor").exists()
        before = snapshot(sup)
        shutil.rmtree(out / rid)  # a new VM
        res = T.run_all([T.validate_run(run, SEQ, VCS)], out, device=CPU, compile_on=False, process=dict(test=True),
                        code="", on_nonfinite="stop_process", resume_every="ckpt", mirror_dir=mir, seq_len=SEQ,
                        val_class_seqs=VCS, restore_check="always", resume_from=mir / rid / "resume" / "state.pt")
        assert res.exit_code == 0 and res[0]["status"] == "complete"
        assert not (out / rid / "supervisor").exists()  # (a)
        assert snapshot(sup) == before  # (b)
        assert [r["file"] for r in C.read_jsonl(out / rid / "mirror_log.jsonl") if r["file"].startswith("supervisor")] \
            == []
    finally:
        drop_pt(tmp_path)


def launch_cmds(env, item, cmds, units="20"):
    sess = TC.current_session(env.drive)
    info = R.probe()
    assert info["failures"] == [], info["failures"]
    return R.launch(item, cmds, env.drive, info, sess, units)


@SLOW
def test_10_r_is_killed_moved_resumed_and_equal_to_an_uninterrupted_run(tmp_path, monkeypatch):
    """Test 3's way on a small CPU run, through the supervisor and the fake torchrun: u1, u2, r in one process, r
    killed (SIGKILL) after step 5 once step 4's resume state is on the mirror, its local folder moved to
    exp07_runs_killed/, r resumed from the mirror in a new process; r, u1 and u2 bit-identical. Also: the supervisor
    writes nothing in the runs' folder (answer 8 (a)), its files are under <run_id>/supervisor/ on Drive and outside
    exp07_runs/ locally, nvidia-smi rows lead with a UTC time, and the ledgers are complete."""
    env = fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(I, "KILL_AFTER_STEP", 5)
    monkeypatch.setattr(I, "KILL_STATE_STEP", 4)
    data = make_data(tmp_path / "data", [900, 900])
    session(env)
    units = [I.unit_name("resume", 3, 65536, 1, "a100", t) for t in ("u1", "u2", "r")]
    runs = [small(u, data) for u in units]
    try:
        pid = launch_cmds(env, "resume1", [dict(entry="resume1", runs=runs, resume_every="ckpt", deterministic=False,
                                                units=None)])
        spec = wait_ended(pid, env.drive)
        rid = {t: r["run_id"] for t, r in zip(("u1", "u2", "r"), runs)}
        assert spec["status"] == "ended" and spec["error"] is None
        assert spec["commands"][0]["exit_code"] != 0  # the SIGKILL
        led_r = TC.read_ledger(env.drive, rid["r"])
        assert led_r["status"] == I.KILLED and led_r["kill"]["after_step"] == 5 and led_r["kill"]["state_step"] == 4
        assert not (C.runs_root() / rid["r"]).exists() and (TC.killed_root() / rid["r"] / "config.json").exists()
        assert not (TC.killed_root() / rid["r"] / "end.json").exists()
        for t in ("u1", "u2"):
            assert TC.read_ledger(env.drive, rid[t])["status"] == "complete"
        # answer 8 (a): nothing of the supervisor in exp07_runs/
        names = {p.name for p in C.runs_root().rglob("*")}
        assert not names & {"supervisor", "ledger.json", "nvidia_smi.csv", "process.json", "kill_r.json",
                            "torchrun_0.out", "exit_0.json", "started.json", "supervisor.log"}
        assert {p.name for p in C.runs_root().iterdir()} == {rid["u1"], rid["u2"]}
        # the supervisor's files: locally outside exp07_runs/, on Drive under the first run's supervisor/
        pdir = C.supervisor_root() / f"process_{pid}"
        dpdir = env.drive / rid["u1"] / "supervisor" / f"process_{pid}"
        for f in ("process.json", "nvidia_smi.csv", "supervisor.log", "torchrun_0.out", "exit_0.json", "kill_r.json",
                  "runs_0.json", "started.json"):
            assert (pdir / f).exists() and (dpdir / f).read_bytes() == (pdir / f).read_bytes(), f
        smi = (dpdir / "nvidia_smi.csv").read_text().splitlines()
        assert smi[0] == R.SMI_HEADER and len(smi) > 2 and smi[1].split(",")[0].endswith("Z")
        TC.utc_epoch(smi[1].split(",")[0])
        for t in ("u1", "u2", "r"):
            led = TC.read_ledger(env.drive, rid[t])
            TC.check_required(led)
            assert led["process"]["files"] == str(dpdir) and led["process"]["index"] == ("u1", "u2", "r").index(t)
            assert led["experiment"] == "exp07" and led["method"] == "muonh_l8_d384_ns5_mu0950"
            assert led["role"] == "resume" and led["settings_sha256_matches"] is True
            assert (env.drive / rid[t] / "supervisor" / f"mirror_log_{pid}.jsonl").exists()
            assert (C.supervisor_root() / rid[t] / "ledger.json").read_bytes() == TC.ledger_path(
                env.drive, rid[t]).read_bytes()
        # resume2: r from the mirror's state of step 4, in a new process, with no local folder
        assert R.resume2_problems(env.drive, rid["r"]) == []
        r2 = dict(runs[2], resume=True)
        pid2 = launch_cmds(env, "resume2", [dict(entry="resume2", runs=[r2], resume_every="ckpt",
                                                 deterministic=False, units=None)])
        spec2 = wait_ended(pid2, env.drive)
        assert spec2["commands"][0]["exit_code"] == 0
        led_r = TC.read_ledger(env.drive, rid["r"])
        assert led_r["status"] == "complete" and len(led_r["segments"]) == 2
        assert led_r["segments"][1]["drive_process_dir"] == str(env.drive / rid["r"] / "supervisor" /
                                                                f"process_{pid2}")
        assert not (C.runs_root() / rid["r"] / "supervisor").exists()
        # bit-identical (the CPU is deterministic): every val row, every step's loss, the final parameters
        vp = {t: K.val_points(K.val_rows(env.drive, rid[t])) for t in rid}
        tl = {t: K.losses_of(env.drive, rid[t]) for t in rid}
        assert len(vp["u1"]) > 4 and sorted(tl["u1"]) == list(range(1, 7))
        assert vp["u1"] == vp["u2"] == vp["r"] and tl["u1"] == tl["u2"] == tl["r"]
        ends = {t: C.read_json(env.drive / rid[t] / "end.json") for t in rid}
        assert ends["u1"]["final_params_sha256"] == ends["u2"]["final_params_sha256"] == ends["r"][
            "final_params_sha256"] is not None
        sc = K.state_check(env.drive, rid["r"])
        assert sc == dict(step=4, parts_equal=True, whole_equal=True, passed=True)
        # the summary's test 3 in the deterministic mode reads the same
        det_rid = I.run_id(I.unit_name("detprobe", 3, 65536, 1, "a100"), 1)
        end_json(env.drive, det_rid, "complete")
        t3 = K.test3(env.drive, K.last_attempts(env.drive))
        assert t3["mode"] == "deterministic" and t3["passed"] is True
        # the whole summary reads these records, writes its two files and never writes over them
        monkeypatch.setattr(K, "safe_commit", lambda: "test")
        # part 7: u1, u2 and r trained at B = SEQ under their 65,536 run ids; decide4 refuses to take either batch
        with pytest.raises(C.ToolError, match=rf": the run id's batch is 65536, config.json's run.batch_tokens is "
                                              rf"{SEQ}$"):
            K.summarize(env.drive)
        warmup_batch_from_run_id(monkeypatch, tmp_path)
        res = K.summarize(env.drive)
        assert res["tests"]["test3"]["passed"] is True and res["tests"]["test2"] == K.NOT_YET
        assert res["stage1_done"] is False and res["criteria"]["1 測ること1〜9"]["passed"] is False
        per = res["runs"][rid["r"]]
        assert per["memory"]["nvidia_smi_max_used_mib"] == 1234 and per["memory"]["windows"] == 2
        a = K.write_outputs(env.drive, res)
        b = K.write_outputs(env.drive, res)
        assert a != b and a.with_suffix(".md").read_text() == b.with_suffix(".md").read_text()
        assert len(list((env.drive / "check").iterdir())) == 4
        measured("test 10 process exit codes", (spec["commands"][0]["exit_code"], spec2["commands"][0]["exit_code"]))
    finally:
        drop_pt(tmp_path)


@SLOW
def test_supervisor_mbfit_goes_to_the_next_size_after_an_oom_in_training(tmp_path, monkeypatch):
    """mbfit's chain: a training oom (injected by a process that fails as train_exp07 does) passes to the next size,
    which fits; the chain stops there."""
    env = fake_env(monkeypatch, tmp_path, gpu="NVIDIA L4", boot="boot-l4")
    data = make_data(tmp_path / "data", [900, 900])
    session(env)
    sizes = [I.unit_name("mbfit", 3, 524288, 1, "l4", f"m{m}") for m in (64, 32, 16)]
    runs = [small(u, data, max_steps=2, val_grid="ends", ckpt_grid=None) for u in sizes]
    # the first size's process: a fake train that writes the records of an oom in training (a val row at step 0)
    oomer = env.bin / "oom_train.py"
    oomer.write_text(f'''import json, sys
from pathlib import Path
args = sys.argv[1:]
runs = json.loads(Path(args[args.index("--runs") + 1]).read_text())
d = Path(args[args.index("--out-dir") + 1]) / runs[0]["run_id"]
d.mkdir(parents=True)
(d / "config.json").write_text(json.dumps(dict(run_id=runs[0]["run_id"], started_at="2026-12-23T10:00:00+00:00")))
(d / "val.jsonl").write_text(json.dumps(dict(step=0, subset_m=8, versions=dict())) + "\\n")
(d / "end.json").write_text(json.dumps(dict(run_id=runs[0]["run_id"], status="oom", steps=1,
                                            ended_at="2026-12-23T10:00:01+00:00")))
m = Path(args[args.index("--mirror-dir") + 1]) / runs[0]["run_id"]
m.mkdir(parents=True, exist_ok=True)
(m / "end.json").write_text((d / "end.json").read_text())
sys.exit(4)
''')
    cmds = [dict(entry="train", runs=[r], resume_every="none", deterministic=False, units=None) for r in runs]
    real = R.command_line_of

    def command_line_of(cmd, pdir, drive, torchrun):
        line = real(cmd, pdir, drive, torchrun)
        if cmd["run_ids"][0] == runs[0]["run_id"]:
            line = [sys.executable, str(oomer)] + line[line.index("--runs"):]
        return line
    monkeypatch.setattr(R, "command_line_of", command_line_of)
    try:
        pid = launch_cmds(env, "mbfit", cmds)
        spec = wait_ended(pid, env.drive)
        assert [c.get("exit_code") for c in spec["commands"]] == [4, 0, None]
        assert TC.read_ledger(env.drive, runs[0]["run_id"])["mbfit_oom_phase"] == "train"
        assert TC.read_ledger(env.drive, runs[1]["run_id"])["status"] == "complete"
        assert TC.read_ledger(env.drive, runs[2]["run_id"]) is None
        assert R.mbfit_result(env.drive) == (32, "m32 complete")
        # part 7: m32 trained at B = SEQ under its 524,288 run id; start's check refuses to take either batch
        with pytest.raises(C.ToolError, match=rf"^{runs[1]['run_id']}: the run id's batch is 524288, config.json's "
                                              rf"run.batch_tokens is {SEQ}$"):
            R.ask_problems(env.drive)
        warmup_batch_from_run_id(monkeypatch, tmp_path)
        assert R.ask_problems(env.drive) == []
    finally:
        drop_pt(tmp_path)


@SLOW
def test_supervisor_stop_request_ends_the_run_stopped_by_user(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    data = make_data(tmp_path / "data", [4000, 4000])
    session(env)
    run = small(I.unit_name("timing", 1, 65536, 1, "a100"), data, max_steps=60, val_grid="ends", ckpt_grid=None)
    try:
        pid = launch_cmds(env, "timing65k", [dict(entry="train", runs=[run], resume_every="none",
                                                  deterministic=False, units=None)])
        local = C.supervisor_root() / run["run_id"] / "ledger.json"
        t0 = time.time()
        while not (C.runs_root() / run["run_id"] / "config.json").exists() and time.time() - t0 < 120:
            time.sleep(0.1)
        assert R.stop_request(run["run_id"], env.drive) == 0
        spec = wait_ended(pid, env.drive)
        led = TC.read_ledger(env.drive, run["run_id"])
        assert led["status"] == "stopped_by_user" and len(led["stop_requests_accepted"]) == 1
        assert local.exists() and spec["stop_tree"]["signals"]
        assert list((env.drive / run["run_id"] / "supervisor" / "stop_requests").glob("*.json"))
        assert R.ask_problems(env.drive) == [f"{run['run_id']} ended stopped_by_user"]
    finally:
        drop_pt(tmp_path)


# ----------------------------------------------------------------------------- test 11: W&B offline

def test_11_wandb_offline(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    for k in list(os.environ):
        if k.startswith("WANDB_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "unused"))  # upload_all sets it; restored after the test
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    for k in ("WANDB_CACHE_DIR", "WANDB_CONFIG_DIR", "WANDB_DATA_DIR", "WANDB_ARTIFACT_DIR"):
        monkeypatch.setenv(k, str(tmp_path / k.lower()))
    rid = I.run_id(I.unit_name("gpucheck", 3, 524288, 1, "a100"), 1)
    folder = env.drive / rid
    folder.mkdir(parents=True)
    led = dict(run_id=rid, role="gpucheck", status="complete", experiment="exp07", method="muonh_l8_d384_ns5_mu0950",
               lr_ref=0.018, probe=dict(gpu_name=A100, env=dict(values={"SECRET_X": "1"})), test_mode=True,
               heartbeats=[dict(epoch=1.0)])
    TC.drive_write(TC.ledger_path(env.drive, rid), C.json_text(led))
    (folder / "config.json").write_text(json.dumps(dict(run=dict(seed=1, batch_tokens=524288), settings_sha256="s")))
    (folder / "train_loss.jsonl").write_text("".join(json.dumps(dict(step=k, tokens=k, train_loss=5.0 - k / 10,
                                                                     lr_mult=1.0)) + "\n" for k in (1, 2, 3)))
    (folder / "val.jsonl").write_text(json.dumps(dict(step=2, subset_m=8, kinds=["coarse"], seconds=1.5,
                                                      train_time_s=0.2, versions={
                                                          "raw": dict(loss=4.5, class_sums=[0] * 8, seconds=1.0),
                                                          "ewa0.99:restore": dict(loss=4.6, class_sums=[0] * 8,
                                                                                  seconds=0.5)})) + "\n")
    (folder / "end.json").write_text(json.dumps(dict(status="complete", steps=3)))
    setup, _ = TC.new_record_folder(env.drive, "setup", "a100")
    TC.drive_write(setup / "record.json", C.json_text(dict(record_id=setup.name, role="setup", status="complete",
                                                           test_mode=True, probe=dict(env=dict(values={})),
                                                           gpu="a100")))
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
        (rid, rid, "exp07-todo1", "gpucheck"), (setup.name, setup.name, "exp07-todo1", "setup")]
    assert seen[0]["kw"]["entity"] == "hasegawa01-allegheny-college" and seen[0]["kw"]["project"] == "soap-cbs"
    cfg = seen[0]["config"]
    assert cfg["ledger"]["lr_ref"] == 0.018 and cfg["run"]["settings_sha256"] == "s" and "env" not in cfg["probe"]
    assert "heartbeats" not in cfg["ledger"]
    assert TC.read_ledger(env.drive, rid)["wandb_status"] == "ok"
    h = U.history(folder)
    assert h[2]["val/m8/raw"] == 4.5 and h[2]["val/m8/ewa0p99_restore"] == 4.6
    assert h[3]["train_loss"] == pytest.approx(4.7)
    assert h[2]["val_seconds/m8_grid"] == 1.5 and h[2]["train_time_s"] == 0.2
    seen.clear()
    assert U.upload_all(env.drive) == 0 and seen == []  # registered: skipped
    ledger(env.drive, I.run_id(I.unit_name("timing", 1, 65536, 1, "a100"), 1), "running")
    assert U.upload_all(env.drive) == 2 and seen == []
    assert str(tmp_path) in os.environ["WANDB_DIR"]


# ----------------------------------------------------------------------------- test 12: ns5gpu's judges (CPU)

def test_12_the_ns5_and_svd_judges():
    g = torch.Generator().manual_seed(1)
    for m, n in GT.RANDOM_SHAPES:
        Cm = torch.randn(m, n, generator=g)
        ok = GT.ns5_judge(Cm, T.zeropower_via_newtonschulz5(Cm))
        assert ok["passed"] and ok["max_abs_diff"] <= GT.TOL
        assert not GT.ns5_judge(Cm, Cm)["passed"]  # the output is the input
        path = GT.ns5_judge(Cm, GT.compiled_ns5(Cm, compiled=False))
        assert path["passed"], path
        sv = GT.svd_judge(Cm, T.polar_via_svd(Cm))
        assert sv["passed"] and sv["max_abs_sv_minus_1"] <= GT.TOL and sv["rel_diff"] <= GT.TOL
        assert not GT.svd_judge(Cm, Cm)["passed"]
        measured(f"test 12 {m}x{n}", (ok["max_abs_diff"], path["max_abs_diff"], sv["max_abs_sv_minus_1"],
                                     sv["rel_diff"]))
    assert GT.precision_record()["passed"] is True
    assert GT.f_ns5(torch.tensor([1.0], dtype=torch.float64)).item() == pytest.approx(
        _phi5(1.0), rel=1e-15)


def _phi5(x):
    a, b, c = T.NS5_COEFFS
    for _ in range(5):
        x = a * x + b * x ** 3 + c * x ** 5
    return x


def test_12_the_ns5_part_on_the_cpu_and_its_record():
    res = GT.ns5_part("random", CPU, compiled=False)
    assert res["passed"] and [r["shape"] for r in res["matrices"]] == [[384, 384], [1536, 384], [384, 1536]]
    assert set(res["worst"]) == {"ns5", "ns5_compiled", "svd_sv", "svd_rel"}
    json.dumps(res, allow_nan=False)


def test_12_test_4s_data_checks(tmp_path):
    data = make_data(tmp_path / "data", [120000] * 9, reserved=["fineweb_train_000018.bin"])
    res = GT.data_test(data.dir, data.json)
    assert res["passed"] and res["tests"]["a"]["tokens"] == 1048576
    assert res["tests"]["b"]["first_file"] == "fineweb_train_000009.bin"
    write_shard(data.dir / "fineweb_train_000018.bin", [1, 2, 3])
    bad = GT.data_test(data.dir, data.json)
    assert bad["passed"] is False and "reserved files are in the training folder" in bad["tests"]["c"]["error"]


# ----------------------------------------------------------------------------- test 13: drivecheck

def a100_run(drive, rid, files, boot="boot-a100", logs=None):
    folder = drive / rid
    (folder / "supervisor").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, content in files.items():
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        rows.append(dict(file=name, step=1, size=len(content), sha256=C.sha256_bytes(content), seconds=0.1,
                         result="ok"))
    rows.append(dict(file="mirror_log.jsonl", step=1, size=1, sha256="0" * 64, seconds=0.1, result="ok"))
    for k, part in enumerate(logs or [rows]):
        (folder / "supervisor" / f"mirror_log_2026122{k}T000000Z.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in part))
    TC.drive_write(TC.ledger_path(drive, rid), C.json_text(dict(run_id=rid, status="complete", boot_id=boot,
                                                                 segments=[dict(boot_id=boot)])))


def test_13_drivecheck_match_mismatch_missing_and_the_boot_id(tmp_path, monkeypatch, capsys):
    env = fake_env(monkeypatch, tmp_path, gpu="NVIDIA L4", boot="boot-a100")
    a = I.run_id(I.unit_name("gpucheck", 3, 524288, 1, "a100"), 1)
    b = I.run_id(I.unit_name("timing", 1, 524288, 1, "a100"), 1)
    a100_run(env.drive, a, {"ckpt/step10.pt": b"x" * 10, "val.jsonl": b"{}\n", "resume/state.pt": b"s1"})
    a100_run(env.drive, b, {"config.json": b"{}"})
    # a run whose file was written again in a later process: the last ok row counts
    c = I.run_id(I.unit_name("resume", 3, 65536, 1, "a100", "r"), 1)
    old = dict(file="resume/state.pt", step=1, size=2, sha256=C.sha256_bytes(b"s1"), seconds=0.1, result="ok")
    new = dict(file="resume/state.pt", step=2, size=2, sha256=C.sha256_bytes(b"s2"), seconds=0.1, result="ok")
    bad = dict(file="resume/state.pt", step=3, size=2, sha256="f" * 64, seconds=0.1, result="error: x")
    a100_run(env.drive, c, {"resume/state.pt": b"s2"}, logs=[[old], [new, bad]])
    with pytest.raises(C.Refused, match="is an A100 session's"):
        R.drivecheck(env.drive)
    env.boot.write_text("boot-l4\n")
    assert R.drivecheck(env.drive) == 0
    rec = TC.latest_record(env.drive, "drivecheck", "l4")
    p = rec["parts"]["drivecheck"]
    assert p["counts"] == dict(match=5, mismatch=0, missing=0) and p["passed"] is True
    assert sorted(p["runs"]) == sorted([a, b, c]) and "boot-a100" in p["a100_boot_ids"]
    assert not any(f["file"] == "mirror_log.jsonl" for f in p["files"])
    (env.drive / a / "val.jsonl").write_bytes(b"{}\n\n")
    (env.drive / b / "config.json").unlink()
    assert R.drivecheck(env.drive) == 1
    p = TC.latest_record(env.drive, "drivecheck", "l4")["parts"]["drivecheck"]
    assert p["counts"] == dict(match=3, mismatch=1, missing=1) and p["passed"] is False
    assert {(f["run_id"], f["result"]) for f in p["files"] if f["result"] != "match"} == {(a, "mismatch"),
                                                                                         (b, "missing")}
    # the summary reads it as test 5
    t5 = K.test5(env.drive)
    assert t5["passed"] is False and t5["counts"] == dict(match=3, mismatch=1, missing=1)
    # a session of the A100's boot id refuses too
    TC.drive_write(TC.session_path(env.drive, "s"), C.json_text(dict(session_id="s", boot_id="boot-l4", items=[
        dict(run_ids=[a])], closed=True)))
    with pytest.raises(C.Refused, match="is an A100 session's"):
        R.drivecheck(env.drive)


# ----------------------------------------------------------------------------- the full float32 fixtures

FF32_SCRIPT = """import importlib.util, json, sys
import torch
spec = importlib.util.spec_from_file_location("exp07_full_float32", sys.argv[1])
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
b = torch.backends
start = sys.argv[2]
if start == "tf32_on":
    b.cuda.matmul.allow_tf32 = True
elif start == "train_py":  # scripts/train.py without --deterministic
    b.cuda.matmul.allow_tf32 = True
    b.cudnn.allow_tf32 = True
elif start in ("high", "medium", "highest"):
    torch.set_float32_matmul_precision(start)
elif start == "cudnn_off":
    b.cudnn.allow_tf32 = False
before, before_tree = F.read(), F.tree()
with F.full_float32():  # the module's fixture
    with F.full_float32():  # the test's
        inside = F.read()
    between = F.read()
print(json.dumps(dict(before=before, before_tree=before_tree, inside=inside, between=between, after=F.read(),
                      after_tree=F.tree())))
"""


@pytest.mark.parametrize("start", ["fresh", "tf32_on", "train_py", "high", "medium", "highest", "cudnn_off"])
def test_the_full_float32_fixtures_put_back_what_they_found(start, tmp_path):
    """The answer of 2026-12-22: inside, full float32; afterwards every value the check reads, and the whole
    fp32_precision tree, as before, also from TF32 on. Each start in a new process (a fresh one has "none" leaves)."""
    script = tmp_path / "ff32.py"
    script.write_text(FF32_SCRIPT)
    out = subprocess.run([sys.executable, str(script), str(Path(__file__).with_name("exp07_full_float32.py")), start],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    for k in ("inside", "between"):
        assert res[k]["float32_matmul_precision"] == "highest" and res[k]["cuda_matmul_allow_tf32"] is False, k
    assert res["after"] == res["before"] and res["after_tree"] == res["before_tree"]
    assert res["before"]["cuda_matmul_allow_tf32"] is (start in ("tf32_on", "train_py", "high", "medium"))
    if start == "fresh":
        assert res["before"]["cuda_matmul_fp32_precision"] == "none" and res["inside"]["cuda_matmul_fp32_precision"] \
            == "ieee"
    measured(f"full float32 from {start}", (res["before"], res["inside"]))


def test_the_full_float32_fixtures_apply_to_this_module():
    import exp07_full_float32 as FF
    now = FF.read()
    assert now["float32_matmul_precision"] == "highest" and now["cuda_matmul_allow_tf32"] is False
    assert T.check_float32_precision()["float32_matmul_precision"] == "highest"


PS_SCRIPT = """import hashlib, importlib.util, json, os, sys
import torch
spec = importlib.util.spec_from_file_location("exp07_full_float32", sys.argv[1])
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
start = sys.argv[2]
if start in ("det_on", "det_and_cublas"):  # det_and_cublas: what --deterministic leaves in the process
    torch.use_deterministic_algorithms(True)
if start == "det_warn_only":
    torch.use_deterministic_algorithms(True, warn_only=True)
if start == "cublas_other":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
if start == "det_and_cublas":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.manual_seed(int(sys.argv[3]))


def now():
    r = F.read_process()
    return dict(r, cpu_rng=hashlib.sha256(r["cpu_rng"]).hexdigest())


before = now()
with F.process_state():  # the module's fixture
    with F.process_state():  # the test's
        inside = now()
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # what train_exp07 --deterministic does
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(12345)
        torch.randn(3)
        changed = now()
    between = now()
print(json.dumps(dict(before=before, inside=inside, changed=changed, between=between, after=now())))
"""


@pytest.mark.parametrize("start", ["fresh", "det_on", "det_warn_only", "cublas_other", "det_and_cublas"])
def test_the_process_state_fixtures_put_back_what_they_found(start, tmp_path):
    """The second answer of 2026-12-22: inside, CUBLAS_WORKSPACE_CONFIG unset and deterministic algorithms off;
    afterwards the variable, deterministic algorithms with warn_only and torch's CPU random state as found, also
    from deterministic algorithms on and from another value of the variable, after the test set all three."""
    script = tmp_path / "ps.py"
    script.write_text(PS_SCRIPT)
    out = subprocess.run([sys.executable, str(script), str(Path(__file__).with_name("exp07_full_float32.py")), start,
                          "7"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    found = dict(fresh=(None, False, False), det_on=(None, True, False), det_warn_only=(None, True, True),
                 cublas_other=(":16:8", False, False), det_and_cublas=(":4096:8", True, False))[start]
    b = res["before"]
    assert (b["env"]["CUBLAS_WORKSPACE_CONFIG"], b["deterministic"], b["deterministic_warn_only"]) == found
    for k in ("inside", "between"):
        assert res[k]["env"] == dict(CUBLAS_WORKSPACE_CONFIG=None) and res[k]["deterministic"] is False, k
    c = res["changed"]
    assert c["env"] == dict(CUBLAS_WORKSPACE_CONFIG=":4096:8") and c["deterministic"] and c["cpu_rng"] != b["cpu_rng"]
    assert res["between"]["cpu_rng"] == res["inside"]["cpu_rng"] == b["cpu_rng"]
    assert res["after"] == b
    measured(f"process state from {start}", (b["env"], b["deterministic"], b["deterministic_warn_only"]))


def test_the_process_state_fixtures_apply_to_this_module():
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None
    assert not torch.are_deterministic_algorithms_enabled()


# ----------------------------------------------------------------------------- the probe and the resume entry

def test_probe_refuses_g4_and_t4_and_records_the_versions(tmp_path, monkeypatch):
    env = fake_env(monkeypatch, tmp_path)
    info = R.probe()
    assert info["failures"] == [] and info["gpu_kind"] == "a100" and info["smi_cuda_version"] == "13.0"
    for k in ("torch", "cuda", "cudnn", "triton", "numpy", "wandb", "float32_matmul_precision",
              "cuda_matmul_allow_tf32", "mem_total_kib", "gpu_driver", "gpu_memory_total_mib"):
        assert k in info
    assert Path(info["file"]).exists() and json.loads(Path(info["file"]).read_text())["gpu_name"] == A100
    for name in ("NVIDIA G4", "Tesla T4", "NVIDIA RTX PRO 6000 Blackwell Server Edition"):
        monkeypatch.setenv("EXP07_FAKE_GPU", name)
        info = R.probe()
        assert info["gpu_kind"] is None and any("is not one of the four A100s or the L4" in f for f in info["failures"])
    monkeypatch.setenv("EXP07_FAKE_GPU", "NVIDIA L4")
    assert R.probe()["gpu_kind"] == "l4"


def test_the_resume_entrys_hook_stops_only_r_after_its_state_is_copied(tmp_path):
    killed = []
    marker = tmp_path / "kill.json"
    fake_T = SimpleNamespace(_logfile=None, ToolError=RuntimeError)
    hook = E.make_hook(fake_T, "R", marker, 5, 4, wait_s=0.5, kill=lambda: killed.append(True))
    run_dir = tmp_path / "R"
    run_dir.mkdir()
    fake_T._logfile = tmp_path / "U" / "log.txt"
    hook("step", 5)
    assert killed == [] and not marker.exists()  # u1 or u2 is never stopped
    fake_T._logfile = run_dir / "log.txt"
    hook("step", 4)
    hook("ckpt", 5)
    assert killed == []
    with pytest.raises(RuntimeError, match="no copy of the resume state of step 4"):
        hook("step", 5)
    (run_dir / "mirror_log.jsonl").write_text(json.dumps(dict(file="resume/state.pt", step=4, result="error: x"))
                                              + "\n")
    hook("step", 5)
    assert killed == [] and not marker.exists()  # a failed copy: the mirror's error ends the run
    (run_dir / "mirror_log.jsonl").write_text(json.dumps(dict(file="resume/state.pt", step=4, result="ok",
                                                              sha256="a")) + "\n")
    hook("step", 5)
    assert killed == [True] and json.loads(marker.read_text())["mirror_row"]["sha256"] == "a"
    assert E.main(["--stop-run", "R", "--marker", str(marker), "--stop-after", "5", "--state-step", "4", "--",
                   "--runs", "x"]) == 2  # the marker exists
