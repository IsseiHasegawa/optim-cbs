"""Spec 16-2 sec. 9 (exp03 TODO14, Figure C): the plain launcher, the check tool, the DeltaAI check job and its submit
script. CPU only, no GPU, no Slurm, no network, nothing outside tmp_path is written: Slurm, nvidia-smi and uname are the
stand-ins of tests/test_e1_deltaai.py, the copies run at the reduced size of tests/test_sweep37_adapt.py, and every
loss value, estimate and plan hash in a closed file is a marker that must not be shown."""
import builtins
import copy
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cmp_s2 as T2  # noqa: E402  (the Tree and its Slurm stand-ins)
import test_e1_deltaai as TE  # noqa: E402  (the DeltaAI stand-ins and E1's job)
import test_sweep37 as T37  # noqa: E402
import test_sweep37_adapt as TA  # noqa: E402
from test_sweep37_adapt import scaled  # noqa: E402,F401 - the fixture
import track3_figc_common as F  # noqa: E402
import track3_figc_dcheck as D  # noqa: E402
import track3_figc_plain as P  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402

EXP = "experiments/exp03_track3_baseline"
JOB_REL = f"{EXP}/todo14_deltaai_check.sbatch"
SUBMIT_REL = f"{EXP}/todo14_deltaai_check_submit.sh"
PLAN_REL = f"{EXP}/todo14_dcheck_plan.json"
JOB_BLOCK = ("# --- expected values (spec 16-2 sec. 6: the values of todo13_deltaai_train.sbatch) ---",
             "# --- end of expected values ---")
SUBMIT_BLOCK = ("# --- the DeltaAI table (spec 16-2 sec. 7; the job holds the same Python and arch) ---",
                "# --- end of the DeltaAI table ---")
T_CHK = 301_465_600
JOB_ID = "5001"
NAMES = {"main": "exp03-todo14-dcheck", "rerun_a": "exp03-todo14-dcheck-r1"}
VAL_MARK, EST_MARK = 3.14159265, 2.71828182
PLAN_SHA_MARK = "5eed" * 16
MARKS = ("3.14159", "2.71828", PLAN_SHA_MARK)
CLOSED = ("summary.json", "metrics.jsonl", "s3_alg1.jsonl", "cbs_probe.jsonl", "s3_plan_ref.json", "figc_closed.json",
          "console.txt")
ENV_DET = {"WORLD_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
LP, PP = D.LAUNCH, D.PLAIN

# 3-2 written out again here (not read from the tool): the launcher's rows, name -> (phase, cond, tokens, steps,
# stop_at, save_at, patches_off, start_shard)
LT = {
    "a_300": (1, "adapt", T_CHK, None, 300, [300], [], 0),
    "ramp_300": (1, "ramp", T_CHK, 664, 300, [300], [], 0),
    "q_300": (1, "q", 52_428_800, 400, 300, [300], [], 0),
    "bbar_n0": (1, "bbar", T_CHK, 1150, 300, [], [], 0),
    "bbar_n0_off": (1, "bbar", T_CHK, 1150, 300, [], ["lr"], 0),
    "x1_300": (1, "x1", 209_715_200, 400, 300, [300], [], 0),
    "shift_k": (1, "adapt", T_CHK, None, 800, [800], [], 25),
    "a_full": (1, "adapt", T_CHK, None, None, [], [], 0),
    "big2_s2": (3, "big2", 314_572_800, 300, None, [1, 250, 299], [], 0),
    "big4_s2": (3, "big4", 629_145_600, 300, None, [1, 250, 299], [], 0),
}
# plain's rows, name -> (phase, stage, partner, stop_at, save_at, (B, T) of mode fixed)
PT = {
    "a_300_plain": (1, 3, "a_300", 300, [300], None),
    "ramp_300_plain": (1, 3, "ramp_300", 300, [300], None),
    "q_300_plain": (1, 2, "q_300", 300, [300], None),
    "x1_300_plain": (1, 2, "x1_300", 300, [300], None),
    "shift_rot_plain": (1, 3, "shift_k", 800, [800], None),
    "big2_s2_plain": (3, 2, "big2_s2", None, [299], None),
    "big2_s3": (3, 3, None, None, [1, 250], (1_048_576, 314_572_800)),
    "big4_s2_plain": (3, 2, "big4_s2", None, [299], None),
    "big4_s3": (3, 3, None, None, [1, 250], (2_097_152, 629_145_600)),
}
ORDER = {1: ["a_300", "a_300_plain", "ramp_300", "ramp_300_plain", "q_300", "q_300_plain", "bbar_n0", "bbar_n0_off",
             "x1_300", "x1_300_plain", "shift_k", "shift_rot_plain", "a_full"],
         3: ["big2_s2", "big2_s2_plain", "big2_s3", "big4_s2", "big4_s2_plain", "big4_s3"]}
# 1-1's computed values of 3-6: the step A changes at -> (S_A, s4, points, (b_lo, n_hi, bbar_int) of bbar_full)
SECOND = {1000: (1082, 1050, "0:131072,131072000:2097152", (262144, 272, 278619)),
          2000: (2019, 2018, "0:131072,262144000:2097152", (131072, 562, 149314)),
          None: (2300, None, "0:131072", (131072, 0, 131072))}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def fake_data(tmp, n_train=103, n_val=2):
    d = tmp / "data" / "fineweb10B"
    d.mkdir(parents=True)
    for i in range(1, n_train + 1):
        (d / f"fineweb_train_{i:06d}.bin").write_bytes(b"train %d" % i)
    for i in range(n_val):
        (d / f"fineweb_val_{i:06d}.bin").write_bytes(b"val %d" % i)
    return d


def new_job(tmp, set_="main"):
    job = tmp / "runs" / f"{NAMES[set_]}_j{JOB_ID}"
    job.mkdir(parents=True)
    return job


def dc(capsys, *argv):
    code = D.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def make_args(job, data, set_, part, seed=None):
    return ("make-runs", "--job-dir", job, "--set", set_, "--seed", D.SETS[set_] if seed is None else seed, "--part",
            part, "--data", data)


def subruns(job):
    return json.loads((Path(job) / "subruns.json").read_text())


def a_rows(change, T=T_CHK, small=131072, big=2097152):
    """A's s3_steps.jsonl rows with the batch 1/4x until `change`, then 4x (the fields of track3_muonh_s3's rows)."""
    rows, read, s = [], 0, 0
    while read < T:
        B = small if change is None or s < change else big
        Ba = min(B, T - read)
        rows.append(dict(step=s, read=read, B_sched=B, B_actual=Ba, eta=1.0, betas=[0.9, 0.95], grad_scale=1.0,
                         bias_ratio=1.0, clock_s=0.3 * s, wall=1.8e9 + s))
        read += Ba
        s += 1
    return rows


def closed_files(run_dir, adapt=True):
    """The closed files a sub-run leaves, each holding a marker."""
    d = Path(run_dir)
    write_json(d / "sweep" / "summary.json", dict(final_val_loss=VAL_MARK, val_loss_all_finite=True))
    if not (d / "sweep" / "metrics.jsonl").exists():
        write_jsonl(d / "sweep" / "metrics.jsonl", [dict(kind="eval", step=0, tokens=0, val_loss=VAL_MARK,
                                                         train_time_s=0.0)])
    write_jsonl(d / "sweep" / "s3_alg1.jsonl", [dict(k=1, n=EST_MARK, m=EST_MARK, B_next=2097152)])
    write_jsonl(d / "sweep" / "cbs_probe.jsonl", [dict(status="ok", estimate=EST_MARK)])
    (d / "console.txt").write_text(f"step:0 val_loss:{VAL_MARK} estimate {EST_MARK}\n")
    (d / "logs").mkdir(exist_ok=True)
    (d / "logs" / "x.txt").write_text(f"val_loss:{VAL_MARK}\n")
    if adapt:
        write_json(d / "sweep" / "s3_plan_ref.json", dict(plan_sha256=PLAN_SHA_MARK))
        write_json(d / "figc_closed.json", dict(schema=F.CLOSED_SCHEMA, plan_sha256=PLAN_SHA_MARK))


def write_a_full(job, change, rows=None, status="finished", listed=None, record=True):
    """a_full's open files as make-runs --part second reads them, and its closed files with markers."""
    d = Path(job) / "a_full"
    rows = a_rows(change) if rows is None else rows
    write_jsonl(d / "sweep" / S3.STEPS_FILE, rows)
    changes = [b["step"] for a, b in zip(rows, rows[1:]) if b["B_sched"] != a["B_sched"]]
    ok = 2 if change is not None else 0
    write_json(d / "sweep" / S3.SUMMARY_FILE, dict(
        n_probes=2, probe_status=dict(ok=ok, invalid=0, no_estimate=2 - ok, error=0), n_usable=ok,
        n_batch_changes=len(changes), batch_change_steps=changes if listed is None else listed,
        estimates=[EST_MARK], probe_seconds_first=1.0))
    if record:
        write_json(d / "figc_launch.json", dict(schema=F.LAUNCH_SCHEMA, status=status, exit_code=0))
    closed_files(d)
    return rows


class Guard:
    def __init__(self):
        self.on, self.opened = False, []


@pytest.fixture
def no_closed(monkeypatch):
    """Once armed (.on), every open of a closed file (or of logs/) fails and is listed."""
    g = Guard()

    def guard(orig):
        def guarded_open(file, *args, **kwargs):
            if g.on and isinstance(file, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(file))
                if path.name in CLOSED or "logs" in path.parts:
                    g.opened.append(str(path))
                    raise PermissionError("a closed file was opened")
            return orig(file, *args, **kwargs)
        return guarded_open

    monkeypatch.setattr(builtins, "open", guard(builtins.open))
    monkeypatch.setattr(io, "open", guard(io.open))
    monkeypatch.setattr(os, "open", guard(os.open))
    return g


def no_marks(*texts):
    for text in texts:
        for m in MARKS:
            assert m not in text, m


# ----------------------------------------------------------------------------- 1. make-runs --part first

def test_1_main_first_makes_the_table_of_3_2(tmp_path, capsys):
    data = fake_data(tmp_path)
    job = new_job(tmp_path)
    code, out, err = dc(capsys, *make_args(job, data, "main", "first"))
    assert code == 0, err
    rec = subruns(job)
    assert (rec["schema"], rec["set"], rec["seed"], rec["job_id"], rec["second"]) == (D.SUBRUNS_SCHEMA, "main", 0,
                                                                                      JOB_ID, None)
    assert [(e["name"], e["phase"], e["order"]) for e in rec["subruns"]] == \
        [(n, p, i + 1) for p in (1, 3) for i, n in enumerate(ORDER[p])]
    assert [e["tool"] for e in rec["subruns"]] == [LP if e["name"] in LT else PP for e in rec["subruns"]]
    assert rec["plan_path"] == str(REPO / PLAN_REL)
    runs = {}
    for e in rec["subruns"]:
        name, path, rd = e["name"], Path(e["run_file"]), job / e["name"]
        assert path == job / "runs" / f"{name}.json" and e["run_file_sha256"] == sha256(path)
        assert Path(e["run_dir"]) == rd and (rd / "data" / "fineweb10B").is_dir()
        assert sorted(os.listdir(rd)) == (["data", "rot_map.json"] if name == "shift_rot_plain" else ["data"])
        if name in LT:
            run = F.load_run(path)
            phase, cond, T, steps, stop, save, off, k = LT[name]
            assert (e["phase"], run.cond, run.tokens, run.steps, run.start_shard) == (phase, cond, T, steps, k)
            assert (run.seed, run.purpose, run.level, run.mult, run.run_id) == (0, "check", "0929", "1000",
                                                                                f"{name}_j{JOB_ID}")
            assert run.check == dict(stop_at=stop, state_hash=stop is not None, save_at=save, patches_off=off,
                                     deterministic=True)
            assert (run.plan_path, run.plan_key) == (
                (str(REPO / PLAN_REL), {"adapt": "theta_muonh_up", "ramp": "t0"}[cond]) if cond in ("adapt", "ramp")
                else (None, None))
            assert run.batch_tokens == F.STAGE2_BATCH.get(cond) and run.replay_points is None
            if cond in F.STAGE2_BATCH:  # tokens = steps x batch, a multiple of 13,107,200
                assert T == steps * run.batch_tokens and T % 13_107_200 == 0
            assert (rd / "data" / "fineweb10B").resolve() == data.resolve()
            runs[name] = run
        else:
            plain = P.load_plain(path)
            phase, stage, partner, stop, save, fixed = PT[name]
            assert (e["phase"], plain.stage, plain.seed, plain.deterministic) == (phase, stage, 0, True)
            assert (plain.stop_at, plain.state_hash, list(plain.save_at)) == (stop, stop is not None, save)
            paths = dict(SWEEP_OUT=str(rd / "sweep"), TORCHINDUCTOR_CACHE_DIR=str(rd / "inductor_cache"),
                         TRITON_CACHE_DIR=str(rd / "triton_cache"))
            if fixed is None:
                prt = runs[partner]
                want = dict(F.copy_env(prt))
                assert {k: v for k, v in plain.env.items() if k not in paths} == \
                    {k: v for k, v in want.items() if k not in paths}
                assert {k: plain.env[k] for k in paths} == paths and stage == prt.stage
                assert plain.made_from == dict(run_file=prt.path, sha256=prt.sha256)
            else:
                B, T = fixed
                assert plain.made_from is None and T == 300 * B
                assert plain.env == dict(MUONH_S3_MODE="fixed", MUONH_S3_LEVEL="0929", MUONH_S3_MULT="1000",
                                         MUONH_S3_TOKENS=str(T), MUONH_S3_B=str(B), MUONH_S3_PROBE="off",
                                         SWEEP_RECORD="1", **paths)
                cfg = S3.load_config(plain.env, argv=["track3_sweep37_adapt.py"])
                assert (cfg.mode, cfg.batch, cfg.tokens, cfg.probe, cfg.level, cfg.mult) == ("fixed", B, T, False,
                                                                                              "0929", "1000")
    # ramp_300: 664 steps by simple_schedule and simple_next, doubling at 230, 451, 562 and 617 (1-1)
    Bs, _ = TA.simulate_simple("0.1", T_CHK)
    assert len(Bs) == runs["ramp_300"].steps == 664
    assert [i for i in range(1, len(Bs)) if Bs[i] != Bs[i - 1]] == [230, 451, 562, 617]
    # bbar_n0: n_hi 0, every batch b_lo
    info = runs["bbar_n0"].bbar_info
    assert (info["b_lo"], info["n_hi"], info["bbar_int"]) == (262144, 0, 262144)
    lines = out.splitlines()
    assert len(lines) == 20 and lines[-1].endswith("a_after replay_tied bbar_full replay_full (3-6)")
    assert lines[0].startswith("subrun phase 1  1 a_300 track3_figc_launch.py checks 1,3,6 run file ")


def test_1_rerun_a_first_is_a_full_with_seed_1(tmp_path, capsys):
    data = fake_data(tmp_path)
    job = new_job(tmp_path, "rerun_a")
    code, out, err = dc(capsys, *make_args(job, data, "rerun_a", "first"))
    assert code == 0, err
    rec = subruns(job)
    assert [(e["name"], e["phase"], e["tool"]) for e in rec["subruns"]] == [("a_full", 1, LP)]
    run = F.load_run(rec["subruns"][0]["run_file"])
    assert (run.seed, run.cond, run.tokens, run.steps, run.stop_at, run.check["deterministic"]) == (
        1, "adapt", T_CHK, None, None, True)
    assert out.splitlines()[-1].endswith("a_after replay_tied (3-6)")


@pytest.mark.parametrize("set_, seed", [("main", 1), ("rerun_a", 0), ("rerun_a", 2)])
def test_1_the_set_and_the_seed(tmp_path, capsys, set_, seed):
    data = fake_data(tmp_path)
    job = new_job(tmp_path, set_)
    code, out, err = dc(capsys, *make_args(job, data, set_, "first", seed=seed))
    assert code == 2 and f"set {set_} runs with seed {D.SETS[set_]}, not {seed}" in err
    assert os.listdir(job) == []


def test_1_the_plan_file_must_be_the_line_of_3_4(tmp_path, capsys, monkeypatch):
    assert (REPO / PLAN_REL).read_bytes() == b'{"theta_muonh_up": "0.001", "t0": "0.1"}\n'
    other = tmp_path / "repo"
    (other / EXP).mkdir(parents=True)
    for text in ('{"theta_muonh_up": "0.002", "t0": "0.1"}\n', '{"theta_muonh_up": "0.001", "t0": "0.1"}'):
        (other / PLAN_REL).write_text(text)
        monkeypatch.setattr(F, "REPO", other)
        data = tmp_path / "data" / "fineweb10B"
        if not data.exists():
            fake_data(tmp_path)
        job = tmp_path / "runs" / f"x{len(text)}_j{JOB_ID}"
        job.mkdir(parents=True)
        code, out, err = dc(capsys, *make_args(job, data, "main", "first"))
        assert code == 2 and "is not the one line of 3-4" in err and os.listdir(job) == []


def test_1_other_stops(tmp_path, capsys):
    data = fake_data(tmp_path)
    job = tmp_path / "runs" / "exp03-todo14-dcheck"  # no _j<job id>
    job.mkdir(parents=True)
    code, out, err = dc(capsys, *make_args(job, data, "main", "first"))
    assert code == 2 and "_j<job id>" in err
    job = new_job(tmp_path)
    assert dc(capsys, *make_args(job, data, "main", "first"))[0] == 0
    code, out, err = dc(capsys, *make_args(job, data, "main", "first"))  # made already
    assert code == 2 and "subruns.json exists" in err
    few = tmp_path / "few"
    few.mkdir()
    fake_data(few, n_train=102)
    job2 = tmp_path / "runs2" / f"x_j{JOB_ID}"
    job2.mkdir(parents=True)
    code, out, err = dc(capsys, *make_args(job2, few / "data" / "fineweb10B", "main", "first"))
    assert code == 2 and "102 training shards, 103 expected" in err and not (job2 / "subruns.json").exists()


# ----------------------------------------------------------------------------- 2. make-runs --part second (3-6)

def first(tmp, capsys, set_="main"):
    data = fake_data(tmp)
    job = new_job(tmp, set_)
    code, out, err = dc(capsys, *make_args(job, data, set_, "first"))
    assert code == 0, err
    return job, data


@pytest.mark.parametrize("set_", ["main", "rerun_a"])
@pytest.mark.parametrize("change", [1000, 2000, None])
def test_2_second_from_a_full(tmp_path, capsys, no_closed, set_, change):
    job, data = first(tmp_path, capsys, set_)
    rows = write_a_full(job, change)
    S_A, s4, points, (b_lo, n_hi, bbar_int) = SECOND[change]
    assert len(rows) == S_A and rows[-1]["read"] + rows[-1]["B_actual"] == T_CHK
    if change == 1000:
        assert rows[-1]["B_actual"] == 524288
    no_closed.on = True
    code, out, err = dc(capsys, *make_args(job, data, set_, "second"))
    no_closed.on = False
    assert code == 0, err
    made = (["a_after", "replay_tied"] if change else []) + (["bbar_full", "replay_full"] if set_ == "main" else [])
    assert out.splitlines() == [
        f"a_full: S_A {S_A}, changed step {'none' if change is None else change}, s4 {'none' if s4 is None else s4}, "
        f"points {points}", f"made {' '.join(made) or 'nothing'}"]
    rec = subruns(job)
    second = rec["second"]
    assert (second["S_A"], second["change_step"], second["s4"], second["points"], second["made"]) == (
        S_A, change, s4, points, made)
    assert second["cause"] == dict(probe_status=dict(ok=2 if change else 0, invalid=0, no_estimate=0 if change else 2,
                                                     error=0), n_usable=2 if change else 0,
                                   n_batch_changes=1 if change else 0)
    new = [e for e in rec["subruns"] if e["phase"] == 2]
    assert [(e["name"], e["order"], e["tool"]) for e in new] == [(n, i + 1, LP) for i, n in enumerate(made)]
    tied = [3, 4] if set_ == "main" else [1, 3, 4]  # rerun_a: check 1 is the eval steps of its runs (3-6)
    uses = dict(a_after=tied, replay_tied=tied, bbar_full=[3, 5], replay_full=[3, 5])
    assert [e["checks"] for e in new] == [uses[n] for n in made]
    for e in new:
        run = F.load_run(e["run_file"])
        assert e["run_file_sha256"] == run.sha256 and run.seed == D.SETS[set_] and run.tokens == T_CHK
        name = e["name"]
        stop = s4 if name in ("a_after", "replay_tied") else None
        assert run.check == dict(stop_at=stop, state_hash=stop is not None, save_at=[],
                                 patches_off=["lr"] if name == "replay_tied" else [], deterministic=True)
        assert run.cond == {"a_after": "adapt", "replay_tied": "replay", "bbar_full": "bbar",
                            "replay_full": "replay"}[name]
        assert run.steps == (None if name == "a_after" else S_A)
        assert run.replay_points == (points if run.cond == "replay" else None)
        if run.cond in ("bbar", "replay"):
            assert (run.bbar_info["b_lo"], run.bbar_info["n_hi"], run.bbar_info["bbar_int"]) == (b_lo, n_hi,
                                                                                                 bbar_int)
    if change == 1000:
        assert F.load_run(new[-1]["run_file"]).bbar_info["b_hi"] == 327680
    assert no_closed.opened == []
    no_marks(out, err, (job / "subruns.json").read_text())


@pytest.mark.parametrize("case, code, err", [
    ("stopped", 3, "a_full status stopped_at"),
    ("no_record", 3, "no figc_launch.json"),
    ("gap", 3, "not one row per step from 0"),
    ("short", 3, "read + B_actual is not 301465600"),
    ("listed", 2, "not the first of batch_change_steps"),
])
def test_2_second_does_not_make_phase_2(tmp_path, capsys, no_closed, case, code, err):
    job, data = first(tmp_path, capsys)
    rows = a_rows(1000)
    if case == "gap":
        del rows[5]
    elif case == "short":
        rows = rows[:-1]
    write_a_full(job, 1000, rows=rows, status="stopped_at" if case == "stopped" else "finished",
                 listed=[1001] if case == "listed" else None, record=case != "no_record")
    before = (job / "subruns.json").read_bytes()
    no_closed.on = True
    got, out, errt = dc(capsys, *make_args(job, data, "main", "second"))
    no_closed.on = False
    assert got == code and err in out + errt
    assert (job / "subruns.json").read_bytes() == before
    assert not any((job / n).exists() for n in ("a_after", "replay_tied", "bbar_full", "replay_full"))
    assert no_closed.opened == []
    no_marks(out, errt)


# ----------------------------------------------------------------------------- 3. the rotated data (3-5)

def test_3_rotated_names(tmp_path):
    data = fake_data(tmp_path)
    rd = tmp_path / "shift_rot_plain"
    rd.mkdir()
    D.make_rotated(rd, str(data), 25)
    train = sorted(p.name for p in data.glob("fineweb_train_*.bin"))
    vals = sorted(p.name for p in data.glob("fineweb_val_*.bin"))
    folder = rd / "data" / "fineweb10B"
    assert folder.is_dir() and not folder.is_symlink() and sorted(os.listdir(folder)) == sorted(os.listdir(data))
    for i, n in enumerate(train):
        want = train[(i + 25) % 95] if i < 95 else n
        assert (folder / n).is_symlink() and (folder / n).resolve() == (data / want).resolve()
        assert (folder / n).read_bytes() == (data / want).read_bytes()
    for n in vals:
        assert (folder / n).resolve() == (data / n).resolve()
    m = json.loads((rd / "rot_map.json").read_text())
    assert (m["schema"], m["data"], m["k"]) == (D.ROT_SCHEMA, str(data), 25)
    links = m["links"]
    assert links[train[0]] == train[25] and links[train[69]] == train[94] and links[train[70]] == train[0]
    assert links[train[94]] == train[24] and all(links[train[i]] == train[i] for i in range(95, 103))
    assert all(links[n] == n for n in vals) and len(links) == 105
    # the reserved shards and val resolve as in the original folder: cbs.reserved's resolve() sees the same files
    assert [(folder / n).resolve() for n in train[95:]] == [(data / n).resolve() for n in train[95:]]
    assert D.rot_problems(rd) == []


@pytest.mark.parametrize("n", [102, 104])
def test_3_not_103_training_shards(tmp_path, n):
    data = fake_data(tmp_path, n_train=n)
    rd = tmp_path / "shift_rot_plain"
    rd.mkdir()
    with pytest.raises(D.Stop, match=f"{n} training shards, 103 expected"):
        D.make_rotated(rd, str(data), 25)
    assert os.listdir(rd) == []


# ----------------------------------------------------------------------------- 4. plain

def plain_dict(tmp, stage=3, **change):
    rd = tmp / f"plain_{len(list(tmp.glob('plain_*')))}"
    rd.mkdir()
    if stage == 3:
        env = dict(MUONH_S3_MODE="fixed", MUONH_S3_LEVEL="0929", MUONH_S3_MULT="1000", MUONH_S3_TOKENS="314572800",
                   MUONH_S3_B="1048576", MUONH_S3_PROBE="off", SWEEP_RECORD="1")
    else:
        env = dict(SWEEP_BATCH_TOKENS="1048576", SWEEP_TRAIN_STEPS="300", SWEEP_RECORD="1",
                   MUONH_SETTING="s2_mu0929_x1000", MUONH_PROBE="off", MUONH_TRAIN_CBS="off", MUONH_NS="off",
                   MUONH_CBS_DETERMINISM="keep")
    env.update(SWEEP_OUT=str(rd / "sweep"), TORCHINDUCTOR_CACHE_DIR=str(rd / "inductor_cache"),
               TRITON_CACHE_DIR=str(rd / "triton_cache"))
    d = dict(schema="figc-plain/1", stage=stage, env=env, seed=0, run_dir=str(rd), stop_at=10, state_hash=True,
             save_at=[3, 10], deterministic=True, made_from=None)
    d.update(change)
    return d


def write_plain(tmp, d):
    path = tmp / f"plain_run_{len(list(tmp.glob('plain_run_*')))}.json"
    path.write_text(json.dumps(d))
    return path


def test_4_a_plain_run_file_passes(tmp_path):
    for stage in (2, 3):
        d = plain_dict(tmp_path, stage)
        path = write_plain(tmp_path, d)
        got = P.load_plain(path)
        assert (got.stage, got.copy, got.sha256, got.data) == (stage, F.COPIES[stage], sha256(path), d)
    d = plain_dict(tmp_path, made_from=dict(run_file="/x/a_300.json", sha256="a" * 64), stop_at=None,
                   state_hash=False, save_at=[1, 250])
    assert P.load_plain(write_plain(tmp_path, d)).made_from["sha256"] == "a" * 64


def _set(key, value):
    def f(d):
        d[key] = value
    return f


def _env(key, value=None, drop=False):
    def f(d):
        if drop:
            del d["env"][key]
        else:
            d["env"][key] = value
    return f


def _dir(name):
    def f(d):
        (Path(d["run_dir"]) / name).mkdir()
    return f


REFUSED = [
    (_set("extra", 1), "unknown fields: extra"),
    (lambda d: d.pop("made_from"), "fields missing: made_from"),
    (_set("schema", "figc-run/1"), "schema"),
    (_set("stage", 4), "stage"),
    (_set("stage", True), "stage"),
    (_env("FOO", "1"), "keys other than"),
    (_env("SWEEP_SAVE_STEPS", "3"), "must not hold SWEEP_SAVE_STEPS"),
    (_env("SWEEP_SAVE_DIR", "/x"), "must not hold SWEEP_SAVE_DIR"),
    (_env("MUONH_S3_TRACE", "1"), "must not hold MUONH_S3_TRACE"),
    (_env("MUONH_S3_NORMALIZE", "off"), "must not hold MUONH_S3_NORMALIZE"),
    (_env("SWEEP_OUT", "/elsewhere/sweep"), "SWEEP_OUT must be <run_dir>/sweep"),
    (_env("TRITON_CACHE_DIR", drop=True), "TRITON_CACHE_DIR must be"),
    (_env("SWEEP_RECORD", 1), "object of strings"),
    (_set("seed", -1), "seed"),
    (_set("seed", 2 ** 63), "seed"),
    (_set("seed", False), "seed"),
    (_set("run_dir", "relative/dir"), "absolute"),
    (_set("run_dir", "/nonexistent/figc/plain"), "existing folder"),
    (_dir("sweep"), "must hold none of"),
    (_dir("figc_saves"), "must hold none of"),
    (_dir("figc_plain.json"), "must hold none of"),
    (_set("stop_at", 0), "stop_at"),
    (_set("stop_at", "10"), "stop_at"),
    (lambda d: d.update(stop_at=None), "state_hash: true needs stop_at"),
    (_set("save_at", [10, 3]), "ascending"),
    (_set("save_at", [3, 3]), "ascending"),
    (_set("save_at", [0, 3]), "at least 1"),
    (_set("save_at", [3, 11]), "at most stop_at"),
    (_set("save_at", "3"), "save_at"),
    (_set("deterministic", "yes"), "deterministic"),
    (_set("state_hash", 1), "state_hash"),
    (_set("made_from", dict(run_file="rel.json", sha256="a" * 64)), "made_from.run_file"),
    (_set("made_from", dict(run_file="/a.json", sha256="A" * 64)), "made_from.sha256"),
    (_set("made_from", dict(run_file="/a.json", sha256="a" * 64, x=1)), "made_from"),
]


@pytest.mark.parametrize("change, err", REFUSED)
def test_4_refused_run_files(tmp_path, change, err):
    d = plain_dict(tmp_path)
    change(d)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(d))
    with pytest.raises(P.PlainFileError, match=re.escape(err)):
        P.load_plain(path)


def test_4_not_json_and_not_an_object(tmp_path):
    for text in ("{", "[1]"):
        path = tmp_path / "bad.json"
        path.write_text(text)
        with pytest.raises(P.PlainFileError):
            P.load_plain(path)
    with pytest.raises(P.PlainFileError, match="cannot be read"):
        P.load_plain(tmp_path / "missing.json")


@pytest.mark.parametrize("det, env, ok", [
    (True, ENV_DET, True),
    (True, {"WORLD_SIZE": "1"}, False),
    (True, {"WORLD_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8"}, False),
    (False, {"WORLD_SIZE": "1"}, True),
    (False, ENV_DET, False),
    (True, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, False),
    (True, {**ENV_DET, "WORLD_SIZE": "2"}, False),
    (True, {**ENV_DET, "MUONH_S3_MODE": "fixed"}, False),
    (True, {**ENV_DET, "SWEEP_OUT": "/x"}, False),
    (True, {**ENV_DET, "TORCHINDUCTOR_CACHE_DIR": "/x"}, False),
    (True, {**ENV_DET, "TRITON_CACHE_DIR": "/x"}, False),
])
def test_4_environment(tmp_path, capsys, det, env, ok):
    path = write_plain(tmp_path, plain_dict(tmp_path, deterministic=det))
    plain = P.load_plain(path)
    if ok:
        P.check_env(plain, env)
        return
    with pytest.raises(P.Refused):
        P.check_env(plain, env)
    assert P.main(["--run-file", str(path)], env) == 2  # nothing written
    assert not (Path(plain.run_dir) / P.PLAIN_FILE).exists() and "refused, nothing written" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["--run-file"], ["--run", "x"], ["--run-file", "a", "b"]])
def test_4_the_only_argument(argv, capsys):
    assert P.main(argv, ENV_DET) == 2 and "the only argument is --run-file" in capsys.readouterr().err


def test_4_no_torch_before_the_copys_variables(tmp_path):
    path = write_plain(tmp_path, plain_dict(tmp_path))
    code = (f"import sys; sys.path.insert(0, {str(REPO / 'scripts')!r}); import track3_figc_plain as P; "
            f"P.prepare(['--run-file', {str(path)!r}], {ENV_DET!r}); print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.splitlines()[-1] == "False"
    rec = json.loads((Path(json.loads(path.read_text())["run_dir"]) / P.PLAIN_FILE).read_text())
    assert rec["status"] == "running" and rec["schema"] == P.RECORD_SCHEMA


def test_4_steps_4_to_8_in_order(tmp_path, monkeypatch):
    d = plain_dict(tmp_path, stage=2)
    st = P.prepare(["--run-file", str(write_plain(tmp_path, d))], ENV_DET)
    calls = []
    monkeypatch.setattr(os, "environ", {"WORLD_SIZE": "1"})
    monkeypatch.setattr(sys, "argv", ["pytest"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda on, warn_only: calls.append(("det", on,
                                                                                                    warn_only)))
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    monkeypatch.setattr(torch, "manual_seed", lambda s: calls.append(("seed", s)))
    monkeypatch.setattr(torch, "initial_seed", lambda: 0)
    monkeypatch.setattr(P, "install", lambda st: calls.append(("install", dict(os.environ))))
    monkeypatch.setattr(P.runpy, "run_path", lambda path, run_name: calls.append(("run", path, run_name,
                                                                                  list(sys.argv))))
    P.launch(st)
    copy_path = str(REPO / "scripts" / "track3_sweep37_tuned.py")
    assert calls == [("det", True, False), ("seed", 0), ("install", {"WORLD_SIZE": "1", **d["env"]}),
                     ("run", copy_path, "__main__", [copy_path])]
    assert st.record["deterministic_algorithms"] is True and st.record["torch_initial_seed"] == 0


def snapshot():
    S3._torch_parts()
    return {name: dict(vars(obj)) for name, obj in (("S3", S3), ("cbs", C), ("sweep", S),
                                                    ("ProbeDriver", S3.ProbeDriver), ("Hooks", C.Hooks))}


def changed(a, b):
    missing = object()
    return sorted(f"{n}.{k}" for n in a for k in set(a[n]) | set(b[n]) if a[n].get(k, missing) is not
                  b[n].get(k, missing))


@pytest.mark.parametrize("stage, stop, save, want", [
    (3, None, [], []),
    (2, None, [], []),
    (3, 10, [], ["ProbeDriver.before_step"]),
    (3, None, [3], ["ProbeDriver.before_step"]),
    (2, 10, [3, 10], ["Hooks.__init__", "Hooks.before_step"]),
    (2, None, [299], ["Hooks.__init__", "Hooks.before_step"]),
])
def test_4_wrappers_only_with_a_stop_or_a_save(tmp_path, monkeypatch, stage, stop, save, want):
    st = P.State(P.load_plain(write_plain(tmp_path, plain_dict(tmp_path, stage, stop_at=stop, state_hash=False,
                                                               save_at=save))))
    before = snapshot()
    names = P.install(st, monkeypatch.setattr)
    assert names == want and st.record["patches"] == want
    assert changed(before, snapshot()) == sorted(want)


def test_4_stage_3_saves_then_stops_at_the_copys_state(scaled, monkeypatch, tmp_path):
    """At the reduced size: the saves at steps 3 and 10 and the stop at 10 hold the weights and optimizer states a run
    without wrappers has at the start of those steps (read by a spy there)."""
    env = scaled

    def cfg(name):
        return TA.s3_config(env.work / name / "sweep", "forced", TA.JUMP_T, forced=TA.JUMP)

    seen, orig = {}, S3.ProbeDriver.before_step

    def spy(self, step, read):
        if step in (3, 10):
            seen[step] = copy.deepcopy((self.model.state_dict(), [o.state_dict() for o in self.optimizers]))
        return orig(self, step, read)

    monkeypatch.setattr(S3.ProbeDriver, "before_step", spy)
    TA.run_new(env, "plain", cfg("plain"))
    monkeypatch.setattr(S3.ProbeDriver, "before_step", orig)
    st = P.State(P.load_plain(write_plain(tmp_path, plain_dict(tmp_path, 3, stop_at=10, save_at=[3, 10]))))
    st.create_record()
    P.install(st, monkeypatch.setattr)
    with pytest.raises(P.PlainStop) as e:
        TA.run_new(env, "sub", cfg("sub"))
    assert e.value.step == 10 and isinstance(e.value, BaseException) and not isinstance(e.value, Exception)
    assert [s["step"] for s in st.record["saves"]] == [3, 10]
    for s in st.record["saves"]:
        assert Path(s["path"]) == Path(st.plain.run_dir) / "figc_saves" / f"step{s['step']:06d}.pt"
        assert s["sha256"] == sha256(s["path"])
        got = torch.load(s["path"], weights_only=True)
        assert got["step"] == s["step"]
        assert T37.same_state(got["model"], seen[s["step"]][0])
        assert T37.same_state(got["optimizers"], seen[s["step"]][1])
    assert st.record["state_sha256"] == F.state_sha256(st.model, st.optimizers)
    assert st.finish(e.value) == (0, False)
    rec = json.loads((Path(st.plain.run_dir) / P.PLAIN_FILE).read_text())
    assert (rec["status"], rec["stop_step"], rec["exit_code"], rec["patches"]) == ("stopped_at", 10, 0,
                                                                                  ["ProbeDriver.before_step"])
    assert F.loss_keys(rec) == [] and F.closed_keys(rec) == []


def test_4_stage_2_hooks_init_only_takes_the_optimizers(scaled, monkeypatch, tmp_path):
    """Stage 2's copy at the reduced size: the wrapped Hooks.__init__ keeps the model and the optimizers it is given
    (Hooks itself holds MuonH only), and the saves and the stop hold the state a run without wrappers has."""
    env = scaled
    row = HP.TABLE["dang"][524288]
    ccfg = C.Config("dang", "steps", "off", "off", (5, 10), "keep")
    seen, given = {}, {}
    init, before = C.Hooks.__init__, C.Hooks.before_step

    def init_spy(self, cfg, model, optimizers, *args, **kwargs):
        given["opts"] = optimizers
        return init(self, cfg, model, optimizers, *args, **kwargs)

    def before_spy(self, step):
        if step in (3, 10):
            seen[step] = copy.deepcopy((self.model.state_dict(), [o.state_dict() for o in given["opts"]]))
        return before(self, step)

    monkeypatch.setattr(C.Hooks, "__init__", init_spy)
    monkeypatch.setattr(C.Hooks, "before_step", before_spy)
    TA.run_old(env, "s2_plain", TA.B1S, TA.DET_K, row, ccfg)
    monkeypatch.setattr(C.Hooks, "__init__", init)
    monkeypatch.setattr(C.Hooks, "before_step", before)
    st = P.State(P.load_plain(write_plain(tmp_path, plain_dict(tmp_path, 2, stop_at=10, save_at=[3, 10]))))
    P.install(st, monkeypatch.setattr)
    with pytest.raises(P.PlainStop):
        TA.run_old(env, "s2_sub", TA.B1S, TA.DET_K, row, ccfg)
    assert [type(o).__name__ for o in st.optimizers] == [type(o).__name__ for o in given["opts"]]
    assert type(st.optimizers[0]).__name__ == "AdamW" and len(st.optimizers) == 2
    for s in st.record["saves"]:
        got = torch.load(s["path"], weights_only=True)
        assert T37.same_state(got["model"], seen[s["step"]][0])
        assert T37.same_state(got["optimizers"], seen[s["step"]][1])
    assert st.record["state_sha256"] == F.state_sha256(st.model, st.optimizers)


@pytest.mark.parametrize("exc, status, code, field, value", [
    (None, "finished", 0, "stop_step", None),
    (P.PlainStop(10), "stopped_at", 0, "stop_step", 10),
    (SystemExit(5), "copy_exit", 5, "copy_exit", dict(code=5, kind="int")),
    (SystemExit("bad setting"), "copy_exit", 1, "copy_exit", dict(code=None, kind="message")),
    (SystemExit(None), "copy_exit", 1, "copy_exit", dict(code=None, kind="none")),
])
def test_4_endings(tmp_path, monkeypatch, capsys, exc, status, code, field, value):
    path = write_plain(tmp_path, plain_dict(tmp_path))

    def launch(st):
        if exc is not None:
            raise exc
    monkeypatch.setattr(P, "launch", launch)
    assert P.main(["--run-file", str(path)], ENV_DET) == code
    rec = json.loads((Path(json.loads(path.read_text())["run_dir"]) / P.PLAIN_FILE).read_text())
    assert (rec["status"], rec["exit_code"], rec[field]) == (status, code, value)
    assert rec["schema"] == P.RECORD_SCHEMA and rec["run_file_sha256"] == sha256(path) and rec["end_time"]
    assert set(rec["code_sha256"]) == set(P.CODE_FILES) and rec["copy_file"] == str(REPO / F.COPIES[3])
    assert F.loss_keys(rec) == [] and F.closed_keys(rec) == []
    out = capsys.readouterr().out
    assert f"status {status} exit {code}" in out


def test_4_an_other_exception_is_recorded_and_raised_again(tmp_path, monkeypatch):
    path = write_plain(tmp_path, plain_dict(tmp_path))
    monkeypatch.setattr(P, "launch", lambda st: (_ for _ in ()).throw(RuntimeError("inside")))
    with pytest.raises(RuntimeError):
        P.main(["--run-file", str(path)], ENV_DET)
    rec = json.loads((Path(json.loads(path.read_text())["run_dir"]) / P.PLAIN_FILE).read_text())
    assert (rec["status"], rec["error"], rec["exit_code"]) == ("error", "RuntimeError", 1)


# ----------------------------------------------------------------------------- 5. verify (a whole job of records)

INIT = hashlib.sha256(b"initial weights").hexdigest()
TIMES = dict(start_time="2026-12-06T01:00:00-05:00", end_time="2026-12-06T01:10:00-05:00")
TAGS = {"a_300": "a", "a_300_plain": "a", "ramp_300": "r", "ramp_300_plain": "r", "q_300": "q", "q_300_plain": "q",
        "x1_300": "x", "x1_300_plain": "x", "bbar_n0": "n0", "bbar_n0_off": "n0", "shift_k": "k",
        "shift_rot_plain": "k", "a_after": "t", "replay_tied": "t"}
MUON_LR = {"big2": (0.0254558, 0.018 * math.sqrt(2)), "big4": (0.036, 0.036)}  # stage 2's and stage 3's


def hsh(tag):
    h = hashlib.sha256(tag.encode()).hexdigest()
    return dict(model=h, optimizers=[h, h], all=h)


def model_state(seed):
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g)
    return {"embed.weight": r(8, 4).to(torch.bfloat16), "blocks.0.attn.qkv.weight": r(4, 4),
            "blocks.0.attn.rotary.cos": r(3, 2), "blocks.0.mlp.fc.weight": r(4, 4), "scalars": r(3),
            "skip_weights": r(2), "proj.weight": r(8, 4)}


def opt_states(model, seed, muon_lr=0.036):
    """AdamW (embed, head, the vectors) and MuonH (the matrices) as the copies' state_dicts after step 1."""
    g = torch.Generator().manual_seed(seed + 1000)
    adam_keys = ["embed.weight", "proj.weight", "scalars", "skip_weights"]
    adam = dict(state={i: dict(step=torch.tensor(1.0), exp_avg=torch.randn(model[k].shape, generator=g),
                               exp_avg_sq=torch.rand(model[k].shape, generator=g) + 1e-3)
                       for i, k in enumerate(adam_keys)},
                param_groups=[dict(lr=lr, initial_lr=lr, betas=(0.9, 0.95125), eps=1e-10, weight_decay=0.0,
                                   cooldown_frac=0.4, params=p) for lr, p in ((0.6, [0]), (0.00625, [1]),
                                                                               (0.02, [2, 3]))])
    mats = ["blocks.0.attn.qkv.weight", "blocks.0.mlp.fc.weight"]
    muon = dict(state={i: dict(momentum=torch.randn(model[k].shape, generator=g)) for i, k in enumerate(mats)},
                param_groups=[dict(lr=muon_lr, initial_lr=muon_lr, mu=0.95, cooldown_frac=1.0, weight_decay=0.0,
                                   params=[0, 1])])
    return [adam, muon]


def write_save(run_dir, step, model, opts):
    d = Path(run_dir) / "figc_saves"
    d.mkdir(exist_ok=True)
    torch.save(dict(step=step, model=model, optimizers=opts), d / f"step{step:06d}.pt")


def stage_3_side(model, opts, c, muon_lr):
    """Stage 3's copy at step 1 against stage 2's: the moments times c (c^2), MuonH's lr its own, one head element
    off where sqrt(v hat) is far inside eps's span."""
    m = {k: v.clone() for k, v in model.items()}
    o = copy.deepcopy(opts)
    for s in o[0]["state"].values():
        s["exp_avg"] = s["exp_avg"] * c
        s["exp_avg_sq"] = s["exp_avg_sq"] * (c * c)
    for s in o[1]["state"].values():
        s["momentum"] = s["momentum"] * c
    o[1]["param_groups"][0].update(lr=muon_lr, initial_lr=muon_lr)
    m["proj.weight"][0, 0] += 1e-3
    return m, o


class Job:
    """A finished check job of records only: make-runs (both parts) on a fake data folder, then every record, row,
    save and closed file the sub-runs would leave, so that every check passes."""

    def __init__(self, tmp, capsys, set_="main", change=1000):
        self.tmp, self.set, self.capsys = tmp, set_, capsys
        self.data = fake_data(tmp)
        self.dir = new_job(tmp, set_)
        code, out, err = dc(capsys, *make_args(self.dir, self.data, set_, "first"))
        assert code == 0, err
        self.runs, self.plains = {}, {}
        self._load()
        self.full_rows = write_a_full(self.dir, change)
        code, out, err = dc(capsys, *make_args(self.dir, self.data, set_, "second"))
        assert code == 0, err
        self._load()
        self.second = subruns(self.dir)["second"]
        self._write()

    def _load(self):
        for e in subruns(self.dir)["subruns"]:
            if e["name"] in self.runs or e["name"] in self.plains:
                continue
            if e["tool"] == LP:
                self.runs[e["name"]] = F.load_run(e["run_file"])
            else:
                self.plains[e["name"]] = json.loads(Path(e["run_file"]).read_text())

    def d(self, name):
        return self.dir / name

    def _write(self):
        s4 = self.second["s4"]

        def r(n, B=131072):
            return [dict(step=s, read=s * B, B_sched=B, B_actual=B) for s in range(n)]
        rows = dict(a_300=r(300), ramp_300=r(300), bbar_n0=r(300, 262144), bbar_n0_off=r(300, 262144),
                    shift_k=r(800), a_full=self.full_rows, bbar_full=self.full_rows, replay_full=self.full_rows)
        if s4 is not None:
            rows.update(a_after=self.full_rows[:s4], replay_tied=self.full_rows[:s4])
        for name, run in self.runs.items():
            if run.stage == 3:
                write_jsonl(self.d(name) / "sweep" / S3.STEPS_FILE, rows[name])
            stop = run.stop_at
            write_json(self.d(name) / "figc_launch.json", dict(
                schema=F.LAUNCH_SCHEMA, run_file=run.path, run_file_sha256=run.sha256, run=run.data,
                copy_env=F.copy_env(run), seed=run.seed, deterministic=True, bbar=run.bbar_info,
                start_shard=run.start_shard, n_T=4 if run.start_shard else None, init_weights_sha256=INIT,
                state_sha256=hsh(TAGS[name]) if stop else None, saves=[],
                status="stopped_at" if stop else "finished", stop_step=stop, exit_code=0, **TIMES))
            closed_files(self.d(name), adapt=run.cond in ("adapt", "ramp"))
        for name, pd in self.plains.items():
            stop = pd["stop_at"]
            write_json(self.d(name) / P.PLAIN_FILE, dict(
                schema=P.RECORD_SCHEMA, env=pd["env"], seed=pd["seed"], deterministic=True,
                state_sha256=hsh(TAGS[name]) if stop else None, saves=[],
                status="stopped_at" if stop else "finished", stop_step=stop, exit_code=0, **TIMES))
            closed_files(self.d(name), adapt=False)
        for e in subruns(self.dir)["subruns"]:  # by the tool's own rule, which test 7 checks by hand
            if e["tool"] == LP:
                steps = D.want_eval_steps(D.Sub(e))
                write_json(Path(e["run_dir"]) / "figc_evals.json", dict(eval_steps=steps, n=len(steps)))
        lr = [0.6, 0.00625, 0.02, 0.036]
        if "bbar_n0" in self.runs:
            write_jsonl(self.d("bbar_n0") / "figc_lr.jsonl",
                        [dict(step=k, read_bbar=k * 262144, lr=lr, betas=[0.9, 0.95]) for k in range(300)])
        if "bbar_full" in self.runs:
            S_A = self.second["S_A"]
            rows_lr = [dict(step=k, read_bbar=k * 262144, lr=[x * (1 - k / S_A) for x in lr], betas=[0.9, 0.95])
                       for k in range(S_A)]
            for name in ("bbar_full", "replay_full"):
                write_jsonl(self.d(name) / "figc_lr.jsonl", rows_lr)
        if self.set == "main":
            for i, (lname, pname, step) in enumerate(D.PAIRS_1 + (("shift_k", "shift_rot_plain", 800),)):
                model = model_state(i)
                opts = opt_states(model, i)
                write_save(self.d(lname), step, model, opts)
                write_save(self.d(pname), step, model, opts)
            for key, c, n2, n3 in D.PAIRS_2:
                lr2, lr3 = MUON_LR[key]
                model = model_state(20 + int(1 / c))
                opts = opt_states(model, 20 + int(1 / c), lr2)
                opts[0]["state"][1]["exp_avg_sq"][0, 0] = 1e-30  # sqrt(v hat) inside eps's span
                write_save(self.d(n2), 1, model, opts)
                write_save(self.d(n3), 1, *stage_3_side(model, opts, float(c), lr3))
                later = model_state(30 + int(1 / c))
                write_save(self.d(n2), 250, later, opts_250 := opt_states(later, 30))
                off = {k: v.clone() for k, v in later.items()}
                off["blocks.0.mlp.fc.weight"][1, 1] += 1e-4
                write_save(self.d(n3), 250, off, opts_250)
            evals = [dict(kind="eval", step=s, tokens=s * 131072, val_loss=VAL_MARK - s * 1e-6, train_time_s=s * 0.1)
                     for s in range(0, 801, 125)]
            for name, slow in (("shift_k", 0.0), ("shift_rot_plain", 0.5)):  # train_time_s is not compared
                write_jsonl(self.d(name) / "sweep" / "metrics.jsonl",
                            [dict(r, train_time_s=r["train_time_s"] + slow) for r in evals]
                            + [dict(kind="train", step=1, tokens=131072)])

    def edit(self, name, fn, file=None):
        path = self.d(name) / (file or (P.PLAIN_FILE if name in self.plains else "figc_launch.json"))
        obj = json.loads(path.read_text())
        fn(obj)
        write_json(path, obj)

    def edit_save(self, name, step, fn):
        path = self.d(name) / "figc_saves" / f"step{step:06d}.pt"
        save = torch.load(path, weights_only=True)
        fn(save)
        torch.save(save, path)


def verdicts(body):
    return {n: c["verdict"] for n, c in body["checks"].items()}


@pytest.mark.parametrize("set_", ["main", "rerun_a"])
def test_5_a_whole_job_passes(tmp_path, capsys, set_):
    job = Job(tmp_path, capsys, set_)
    body, closed, code = D.verify(job.dir)
    want = ("1", "2", "3", "4", "5", "6") if set_ == "main" else ("1", "3", "4")
    assert verdicts(body) == {n: "pass" for n in want}, body["checks"]
    assert code == 0 and body["verdict"] == "pass" and body["exit_code"] == 0
    c = body["checks"]
    assert c["3"]["counts"]["values"] == 1 and c["4"]["counts"]["S_A"] == 1082 and c["4"]["counts"]["s4"] == 1050
    if set_ == "main":
        assert c["1"]["counts"]["pairs"] == 6 and c["1"]["counts"]["unequal"] == 0 and c["1"]["counts"]["tensors"]
        assert c["1"]["counts"]["eval_runs"] == 14 and c["3"]["counts"]["stage2"] == 4
        assert c["5"]["counts"]["full_lr_rows"] == 1082 and c["5"]["counts"]["full_lr_rows_unequal"] == 0
        assert c["2"]["counts"]["big4_adamw_unequal"] == 1 and c["2"]["counts"]["big4_adamw_outside_eps_span"] == 0
        assert 0 < c["2"]["counts"]["big2_muonh_lr_delta"] < 2e-6 and c["2"]["counts"]["big4_muonh_lr_delta"] == 0
        assert c["2"]["counts"]["big2_step250_unequal"]["blocks.0.mlp.fc.weight"] == 1
        assert set(closed) == {"big2", "big4"} and closed["big2"]["rel_max"]["blocks.0.mlp.fc.weight"] > 0
        assert c["6"]["counts"]["eval_rows"] == 2
    else:
        assert c["1"]["counts"]["eval_runs"] == 3 and c["3"]["counts"]["stage2"] == 0
    assert body["a_full"]["points"] == "0:131072,131072000:2097152"


def break_1(job):
    job.edit_save("q_300_plain", 300, lambda s: s["model"]["proj.weight"].view(torch.int32)[0, 0].bitwise_xor_(1))


def break_1_evals(job):
    job.edit("x1_300", lambda r: r["eval_steps"].append(300), "figc_evals.json")


def break_2(job):
    def f(s):
        t = s["optimizers"][1]["state"][0]["momentum"]
        t[0, 0] = torch.nextafter(t[0, 0], torch.tensor(math.inf))
    job.edit_save("big4_s3", 1, f)


def break_3(job):
    job.edit("q_300", lambda r: r.update(init_weights_sha256="0" * 64))


def break_4(job):
    job.edit("a_after", lambda r: r.update(state_sha256=hsh("other")))


def break_4_rows(job):
    rows = read_jsonl(job.d("a_after") / "sweep" / S3.STEPS_FILE)
    rows[40]["B_sched"] = 262144
    write_jsonl(job.d("a_after") / "sweep" / S3.STEPS_FILE, rows)


def break_5(job):
    rows = read_jsonl(job.d("replay_full") / "figc_lr.jsonl")
    rows[10]["lr"][3] *= 1.0000001
    write_jsonl(job.d("replay_full") / "figc_lr.jsonl", rows)


def break_5_n0(job):
    write_jsonl(job.d("bbar_n0_off") / "figc_lr.jsonl", [dict(step=0)])


def break_6(job):
    rows = read_jsonl(job.d("shift_rot_plain") / "sweep" / "metrics.jsonl")
    rows[4]["val_loss"] = EST_MARK  # step 500
    write_jsonl(job.d("shift_rot_plain") / "sweep" / "metrics.jsonl", rows)


def break_6_rot(job):
    link = job.d("shift_rot_plain") / "data" / "fineweb10B" / "fineweb_train_000001.bin"
    link.unlink()
    os.symlink(job.data / "fineweb_train_000002.bin", link)


@pytest.mark.parametrize("check, brk, reason", [
    ("1", break_1, "q_300 save tensors"),
    ("1", break_1_evals, "x1_300 eval steps"),
    ("2", break_2, "big4 moment scale"),
    ("3", break_3, "init_weights_sha256 differs"),
    ("4", break_4, "state hash"),
    ("4", break_4_rows, "a_after batches"),
    ("5", break_5, "lr rows differ"),
    ("5", break_5_n0, "bbar_n0_off has lr rows"),
    ("6", break_6, "eval row at step 500 differs"),
    ("6", break_6_rot, "rot link"),
])
def test_5_one_check_broken_fails_only_that_check(tmp_path, capsys, check, brk, reason):
    job = Job(tmp_path, capsys)
    brk(job)
    body, closed, code = D.verify(job.dir)
    assert verdicts(body) == {n: "fail" if n == check else "pass" for n in "123456"}, body["checks"]
    assert reason in body["checks"][check]["reasons"] and code == 1
    no_marks(json.dumps(body))


def test_5_the_endings_of_3_3_and_the_exit_code(tmp_path, capsys):
    job = Job(tmp_path, capsys)
    (job.d("big2_s3") / P.PLAIN_FILE).unlink()  # not run
    body, _, code = D.verify(job.dir)
    assert verdicts(body)["2"] == "unconfirmed" and "subrun big2_s3 not run" in body["checks"]["2"]["reasons"]
    assert {n for n, v in verdicts(body).items() if v != "pass"} == {"2"} and code == 2
    job.edit("big4_s2_plain", lambda r: r.update(status="running", exit_code=None))  # the SIGTERM at the limit
    body, _, code = D.verify(job.dir)
    assert "subrun big4_s2_plain time limit" in body["checks"]["1"]["reasons"] and code == 2
    job.edit("x1_300_plain", lambda r: r.update(status="error", exit_code=1))
    body, _, code = D.verify(job.dir)
    assert verdicts(body)["1"] == "fail" and "subrun x1_300_plain error" in body["checks"]["1"]["reasons"]
    assert verdicts(body)["2"] == "unconfirmed" and code == 1  # a failure and an unconfirmed check: 1


def test_5_an_unreadable_record_is_unconfirmed(tmp_path, capsys):
    job = Job(tmp_path, capsys)
    (job.d("q_300_plain") / P.PLAIN_FILE).write_text("{")
    (job.d("q_300") / "figc_launch.json").write_text("[")
    body, _, code = D.verify(job.dir)
    assert {n for n, v in verdicts(body).items() if v != "pass"} == {"1", "3"} and code == 2
    assert "subrun q_300_plain record unreadable" in body["checks"]["1"]["reasons"]
    assert verdicts(body)["3"] == "unconfirmed"


def test_5_every_sub_run_a_check_uses_counts(tmp_path, capsys):
    """3-3 for the sub-runs of the table's last column, also those a check does not compare (a_full: 1, 3, 4, 5)."""
    job = Job(tmp_path, capsys)
    job.edit("a_full", lambda r: r.update(status="nonfinite", exit_code=3))
    body, _, code = D.verify(job.dir)
    assert verdicts(body) == {"1": "fail", "2": "pass", "3": "fail", "4": "fail", "5": "fail", "6": "pass"}
    assert all("subrun a_full nonfinite" in body["checks"][n]["reasons"] for n in "1345") and code == 1
    job = Job(tmp_path / "r", capsys, "rerun_a")
    (job.d("replay_tied") / "figc_launch.json").unlink()
    body, _, code = D.verify(job.dir)
    assert verdicts(body) == {"1": "unconfirmed", "3": "unconfirmed", "4": "unconfirmed"} and code == 2
    assert all("subrun replay_tied not run" in body["checks"][n]["reasons"] for n in "134")


@pytest.mark.parametrize("status", ["nonfinite", "mismatch", "copy_exit", "error"])
def test_5_a_launcher_ending_that_fails(tmp_path, capsys, status):
    job = Job(tmp_path, capsys)
    job.edit("bbar_n0", lambda r: r.update(status=status, exit_code=3))
    body, _, code = D.verify(job.dir)
    assert verdicts(body)["5"] == "fail" and f"subrun bbar_n0 {status}" in body["checks"]["5"]["reasons"]
    assert code == 1


def test_5_stopped_at_another_step_fails(tmp_path, capsys):
    job = Job(tmp_path, capsys)
    job.edit("a_after", lambda r: r.update(stop_step=1049))
    body, _, code = D.verify(job.dir)
    assert verdicts(body)["4"] == "fail" and "subrun a_after stopped_at" in body["checks"]["4"]["reasons"]


def test_5_no_change_makes_check_4_unconfirmed_with_the_cause(tmp_path, capsys):
    job = Job(tmp_path, capsys, change=None)
    body, _, code = D.verify(job.dir)
    assert verdicts(body) == {"1": "pass", "2": "pass", "3": "pass", "4": "unconfirmed", "5": "pass", "6": "pass"}
    assert body["checks"]["4"]["reasons"] == [
        "no batch change: probe_status ok 0 invalid 0 no_estimate 2 error 0, n_usable 0, n_batch_changes 0"]
    assert code == 2 and body["a_full"]["change_step"] is None


def test_5_tree_changed_makes_every_check_unconfirmed(tmp_path, capsys):
    job = Job(tmp_path, capsys)
    body, _, code = D.verify(job.dir, tree_changed="HEAD x after the runs")
    assert set(verdicts(body).values()) == {"unconfirmed"} and code == 2
    assert all(c["reasons"] == ["tree changed"] for c in body["checks"].values())


def test_5_verify_writes_the_two_files_once(tmp_path, capsys):
    job = Job(tmp_path, capsys)
    out, closed = job.dir / "dcheck.json", job.dir / "dcheck_closed.json"
    argv = ("verify", "--job-dir", job.dir, "--out", out, "--closed-out", closed, "--job-id", JOB_ID, "--job-name",
            NAMES["main"], "--commit", "c" * 40, "--gpu", "NVIDIA GH200 120GB", "--versions", '{"torch": "2.14.0"}')
    code, text, err = dc(capsys, *argv)
    assert code == 0, err
    lines = text.splitlines()
    assert lines[0] == f"dcheck job {JOB_ID} {NAMES['main']} set main commit {'c' * 40}"
    assert [x.split()[:3] for x in lines[1:7]] == [["check", n, "pass"] for n in "123456"]
    assert lines[-1] == f"dcheck verdict pass exit 0 ({out})"
    rec = json.loads(out.read_text())
    assert (rec["schema"], rec["job_id"], rec["gpu"], rec["versions"], rec["verdict"]) == (
        D.OUT_SCHEMA, JOB_ID, "NVIDIA GH200 120GB", {"torch": "2.14.0"}, "pass")
    assert set(rec["code_sha256"]) == set(D.CODE_FILES) and len(rec["subruns"]) == 23
    assert all(r["status"] in ("stopped_at", "finished") for r in rec["subruns"])
    assert (closed.stat().st_mode & 0o777) == 0o600 and json.loads(closed.read_text())["schema"] == D.CLOSED_OUT_SCHEMA
    assert "rel_max" not in out.read_text()
    code, text, err = dc(capsys, *argv)  # never overwritten
    assert code == 2 and "exists; it is not overwritten" in err


# ----------------------------------------------------------------------------- 6. the parts of check 2 (D4)

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("c", [0.5, 0.25])
def test_6_moments_scaled_by_a_power_of_2(dtype, c):
    x = torch.randn(1000, generator=torch.Generator().manual_seed(3)).to(dtype)
    assert D.scaled_counts(x, x * c, c) == (1000, 0, 0, 0)
    y = x * c
    y.view(torch.int32 if dtype == torch.float32 else torch.int16)[7] += 1  # one ulp off in that dtype: unequal
    assert y[7] != x[7] * c and D.scaled_counts(x, y, c)[1] == 1
    tiny = torch.finfo(dtype).tiny
    x = torch.tensor([tiny * 1.5, 1.0, tiny * 1.25, 0.0], dtype=dtype)  # x c below the normal range: 1st and 3rd
    y = x * c
    y[0] = 0.0  # a subnormal flushed: counted apart, not a failure
    n, bad, sub, sub_bad = D.scaled_counts(x, y, c)
    assert (n, bad, sub, sub_bad) == (4, 0, 2, 1)


def test_6_the_eps_span():
    pa = torch.tensor([1.0, 2.0, 3.0, 4.0])
    pb = pa.clone()
    pb[0] += 1e-3
    pb[2] += 1e-3
    v = torch.tensor([1e-12, 1.0, 1.0, 1.0]) * (1 - 0.95)  # sqrt(v hat) 1e-6, 1, 1, 1
    assert D.eps_span_counts(pa, pb, v, 0.95, 1e-10, Fraction(1, 4)) == (4, 2, 1)
    # the thresholds of 5-3: about 1.342e-2 at 4x (c 1/4) and 6.711e-3 at 2x (c 1/2)
    assert D.EPS_SPAN * 1e-10 * 4 == pytest.approx(1.342e-2, rel=1e-3)
    assert D.EPS_SPAN * 1e-10 * 2 == pytest.approx(6.711e-3, rel=1e-3)
    for s, c, inside in ((6.7e-3, Fraction(1, 2), True), (6.72e-3, Fraction(1, 2), False),
                         (1.34e-2, Fraction(1, 4), True), (1.35e-2, Fraction(1, 4), False),
                         (3.35e-3, Fraction(4), True), (3.36e-3, Fraction(4), False)):
        got = D.eps_span_counts(torch.tensor([1.0]), torch.tensor([1.5]), torch.tensor([s * s * 0.05], dtype=torch.float64),
                                0.95, 1e-10, c)
        assert got == (1, 1, 0 if inside else 1), (s, c)


@pytest.mark.parametrize("c", [Fraction(1, 2), Fraction(1, 4), Fraction(4)])
def test_6_d4_simulation_with_fused_adamw(c):
    """D4: 2,000,000 float32 elements, gradient s m (s log-uniform from 1e-6 to 10^-0.5, m normal); fused AdamW's step
    1 with the gradient g (stage 2) and c g (stage 3): every element that differs has sqrt(v hat) inside the span."""
    gen = torch.Generator().manual_seed(11)
    n = 2_000_000
    s = 10 ** (torch.rand(n, generator=gen, dtype=torch.float64) * 5.5 - 6)
    g = (s * torch.randn(n, generator=gen, dtype=torch.float64)).to(torch.float32)
    p0 = torch.randn(n, generator=gen) * 0.02

    def step(grad):
        p = torch.nn.Parameter(p0.clone())
        opt = torch.optim.AdamW([p], lr=0.02, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0, fused=True)
        p.grad = grad.clone()
        opt.step()
        return p.detach(), opt.state[p]["exp_avg_sq"]

    pa, va = step(g)
    pb, vb = step(g * float(c))
    assert torch.equal(vb, va * float(c) ** 2)  # the moments: a power of 2 apart, no rounding
    elems, bad, outside = D.eps_span_counts(pa, pb, va, 0.95, 1e-10, c)
    assert elems == n and bad > 0 and outside == 0, (bad, outside)


# ----------------------------------------------------------------------------- 7. the eval steps (5-2)

def sub_of(tmp, name, cond, tokens, steps, stop_at, batch=None, rows=None):
    rd = tmp / name
    (rd / "sweep").mkdir(parents=True)
    rf = tmp / f"{name}.json"
    write_json(rf, dict(cond=cond, tokens=tokens, steps=steps, batch_tokens=batch, check=dict(stop_at=stop_at)))
    if rows is not None:
        write_jsonl(rd / "sweep" / S3.STEPS_FILE, rows)
    return D.Sub(dict(name=name, tool=LP, phase=1, run_file=str(rf), run_file_sha256="0" * 64, run_dir=str(rd)))


def test_7_stage_2_eval_steps(tmp_path):
    assert D.want_eval_steps(sub_of(tmp_path, "q", "q", 52_428_800, 400, 300, 131072)) == [0, 125, 250]
    assert D.want_eval_steps(sub_of(tmp_path, "x1", "x1", 209_715_200, 400, 300, 524288)) == [0, 125, 250]
    assert D.want_eval_steps(sub_of(tmp_path, "b2", "big2", 314_572_800, 300, None, 1048576)) == \
        [0, 63, 125, 188, 250, 300]
    assert D.want_eval_steps(sub_of(tmp_path, "b4", "big4", 629_145_600, 300, None, 2097152)) == \
        [0, 32, 63, 94, 125, 157, 188, 219, 250, 282, 300]
    # 1-1's original points of the stage-2 copy
    assert S.eval_steps(131072, 400, 65_536_000) == [0, 400]
    assert S.eval_steps(524288, 400, 65_536_000) == [0, 125, 250, 375, 400]


def test_7_stage_3_eval_steps(tmp_path):
    full = a_rows(1000)
    assert D.want_eval_steps(sub_of(tmp_path, "a_full", "adapt", T_CHK, None, None, rows=full)) == \
        [0, 125, 250, 375, 500, 625, 750, 875, 1000, 1032, 1063, 1082]
    flat = [dict(step=s, read=s * 131072, B_sched=131072, B_actual=131072) for s in range(800)]
    assert D.want_eval_steps(sub_of(tmp_path, "a_300", "adapt", T_CHK, None, 300, rows=flat[:300])) == [0, 125, 250]
    assert D.want_eval_steps(sub_of(tmp_path, "shift_k", "adapt", T_CHK, None, 800, rows=flat)) == \
        [0, 125, 250, 375, 500, 625, 750]
    none = a_rows(None)
    assert D.want_eval_steps(sub_of(tmp_path, "none", "adapt", T_CHK, None, None, rows=none)) == \
        list(range(0, 2251, 125)) + [2300]
    with pytest.raises(D.Missing):
        D.want_eval_steps(sub_of(tmp_path, "short", "adapt", T_CHK, None, 300, rows=flat[:299]))


# ----------------------------------------------------------------------------- 8. the markers

def test_8_no_marker_on_any_screen_or_open_file(tmp_path, capsys):
    job = Job(tmp_path, capsys)
    texts = []
    for phase in (1, 2, 3):
        code, out, err = dc(capsys, "list", "--job-dir", job.dir, "--phase", phase)
        assert code == 0
        texts += [out, err]
    for e in subruns(job.dir)["subruns"]:
        code, out, err = dc(capsys, "status", "--run-dir", e["run_dir"])
        assert code == 0 and out == "status " + ("stopped_at" if "300" in e["name"] or e["name"] in (
            "bbar_n0", "bbar_n0_off", "shift_k", "shift_rot_plain", "a_after", "replay_tied") else "finished") + \
            " exit 0\n"
        texts += [out, err]
    break_6(job)  # check 6 (3) fails on a val_loss: the reason holds no value
    out_path = job.dir / "dcheck.json"
    code, out, err = dc(capsys, "verify", "--job-dir", job.dir, "--out", out_path, "--closed-out",
                        job.dir / "dcheck_closed.json", "--job-id", JOB_ID, "--job-name", NAMES["main"], "--commit",
                        "c" * 40, "--gpu", "GPU", "--versions", "{}")
    assert code == 1 and "eval row at step 500 differs" in out
    texts += [out, err, out_path.read_text(), (job.dir / "subruns.json").read_text()]
    # make-runs' stops: the text names the rule only
    job2 = new_job(tmp_path / "b")
    data2 = fake_data(tmp_path / "b")
    assert dc(capsys, *make_args(job2, data2, "main", "first"))[0] == 0
    write_a_full(job2, 1000, listed=[999])
    code, out, err = dc(capsys, *make_args(job2, data2, "main", "second"))
    assert code == 2
    texts += [out, err]
    no_marks(*texts)
    assert "3.14159" in (job.d("a_300") / "console.txt").read_text()  # the markers are there, closed


def test_8_status_of_a_folder_without_a_record(tmp_path, capsys):
    assert dc(capsys, "status", "--run-dir", tmp_path)[1] == "status none\n"
    (tmp_path / "figc_plain.json").write_text("{")
    assert dc(capsys, "status", "--run-dir", tmp_path)[1] == "status unreadable exit none\n"


# ----------------------------------------------------------------------------- 9. the job script

def block_values(path):
    lines = Path(path).read_text().splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith("# --- expected values"))
    j = lines.index("# --- end of expected values ---")
    out = {}
    for x in lines[i + 1:j]:
        m = re.fullmatch(r'([A-Z_]+)=(?:"([^"]*)"|(\S*))', x)
        if m:
            out[m[1]] = m[2] if m[2] is not None else m[3]
    return out


def test_9_the_block_and_the_header_are_e1s():
    assert block_values(REPO / JOB_REL) == block_values(REPO / TE.E1_JOB) and len(block_values(REPO / JOB_REL)) == 13
    sb = lambda p: [x for x in (REPO / p).read_text().splitlines() if x.startswith("#SBATCH")]  # noqa: E731
    assert [x for x in sb(JOB_REL) if not x.startswith("#SBATCH --signal")] == \
        [x for x in sb(TE.E1_JOB) if not x.startswith("#SBATCH --signal")]
    assert "#SBATCH --signal=B:USR1@1500" in sb(JOB_REL)
    for rel in (JOB_REL, SUBMIT_REL):
        assert subprocess.run(["/bin/bash", "-n", str(REPO / rel)]).returncode == 0
        assert TE.terminal_size_uses((REPO / rel).read_text()) == []


class FigcTree(T2.Tree):
    """T2's tree moved to $HOME/soap-cbs-figc with this repository's scripts and the files of spec 16-2; the block
    of expected values and the submit script's table rewritten for this $PROJECT and these stand-ins."""

    def __init__(self, tmp, **want):
        super().__init__(tmp, stage3=True)
        repo = self.home / "soap-cbs-figc"
        self.repo.rename(repo)
        self.repo = repo
        shutil.rmtree(self.repo / "scripts")
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        for rel in (JOB_REL, SUBMIT_REL, PLAN_REL):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        self.py = self.project / "envs" / "soap" / "bin" / "python"
        self.py.write_text(TE.FAKE_PYTHON)
        for name, body in (("nvidia-smi", TE.FAKE_NVIDIA_SMI), ("uname", TE.FAKE_UNAME)):
            (self.bin / name).write_text(body)
            (self.bin / name).chmod(0o755)
        values = dict(WANT_PROJECT=str(self.project), WANT_PY=str(self.py),
                      WANT_PIP_SHA=hashlib.sha256(b"torch==2.14.0\n").hexdigest(),
                      WANT_MANIFEST_SHA=hashlib.sha256(b"{}\n").hexdigest())
        values.update(want)
        TE.Tree.rewrite(self, JOB_REL, JOB_BLOCK, values)
        TE.Tree.rewrite(self, SUBMIT_REL, SUBMIT_BLOCK, dict(WANT_PY=str(self.py)))
        self.commit("figc")
        TE.git(self.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
        self.tmpdir = tmp / "tmpdir"
        self.tmpdir.mkdir()

    def job(self, dry=True, **kw):
        env = {k: None for k in os.environ if k.startswith(("CONDA_", "PIP_", "MUONH_", "DCHECK_"))
               or k in ("VIRTUAL_ENV", "TRITON_CACHE_DIR")}
        env.update(DCHECK_SET="main", DCHECK_SEED="0", CAP_MIN="765", SUBMIT_COMMIT=self.head,
                   SLURM_CLUSTER_NAME="delta-gh", SLURM_CPUS_ON_NODE="16", FAKE_LIMIT="12:45:00",
                   TMPDIR=str(self.tmpdir), LD_LIBRARY_PATH="/sw/lib", CC="cc1", CXX="cxx1", CONDA_PREFIX="/c",
                   PIP_INDEX_URL="u", VIRTUAL_ENV="/v")
        env.update(kw)
        return self.run(JOB_REL.split("/")[-1], dry=dry, **env)


RUN_LINE = re.compile(r"DRY_RUN: run (\S+): \(cd (\S+) && exec (.*)\) > (\S+) 2>&1")


def run_lines(out):
    return [RUN_LINE.fullmatch(x) for x in out.splitlines() if x.startswith("DRY_RUN: run ")]


@pytest.mark.parametrize("set_, seed, name, n", [("main", "0", "exp03-todo14-dcheck", 19),
                                                 ("rerun_a", "1", "exp03-todo14-dcheck-r1", 1)])
def test_9_dry_run_on_a_compute_node(tmp_path, set_, seed, name, n):
    t = FigcTree(tmp_path)
    res = t.job(DCHECK_SET=set_, DCHECK_SEED=seed, CAP_MIN="765" if set_ == "main" else "195",
                FAKE_LIMIT="12:45:00" if set_ == "main" else "3:15:00")
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert out.rstrip().splitlines()[-1] == "DRY_RUN: nothing was run"
    assert "LD_LIBRARY_PATH=/sw/lib CC=cc1 CXX=cxx1 (unset now)" in out and "PYTHONNOUSERSITE=1" in out
    unset_line = next(x for x in out.splitlines() if x.startswith("environment: unset "))
    assert sorted(unset_line.split()[2:]) == ["CONDA_PREFIX", "PIP_INDEX_URL", "VIRTUAL_ENV"]
    assert "cluster: uname -m aarch64, SLURM_CLUSTER_NAME delta-gh" in out and "CPUs 16 (SLURM_CPUS_ON_NODE) = 16" in out
    assert "versions = the expected values" in out and "pip freeze sha256" in out
    assert f"job 4321 ({name}) on" in out and f"set {set_}, seed {seed}" in out
    work = t.project / "runs" / "exp03" / "figc" / f"{name}_j4321"
    assert f"DRY_RUN: job dir: {work} " in out and not (t.project / "runs").exists()
    lines = run_lines(out)
    assert len(lines) == n and all(lines)
    for m in lines:
        sub, rd, cmd, console = m[1], m[2], shlex.split(m[3]), m[4]
        assert console == f"{rd}/console.txt" and rd.endswith(f"/{name}_j4321/{sub}")
        assert cmd[:5] == ["env", "CUBLAS_WORKSPACE_CONFIG=:4096:8", str(t.project / "envs" / "soap" / "bin" / "torchrun"),
                           "--standalone", "--nproc_per_node=1"]
        tool = PP if sub in PT else LP
        assert cmd[5:] == [str(t.repo.resolve() / "scripts" / tool), "--run-file", f"{rd.rsplit('/', 1)[0]}/runs/{sub}.json"]
    assert [m[1] for m in lines] == (ORDER[1] + ORDER[3] if set_ == "main" else ["a_full"])
    assert os.listdir(t.tmpdir) == []  # the temporary folder is removed
    first = "a_300" if set_ == "main" else "a_full"
    assert f"DRY_RUN: the first sub-run {first} must end with" in out
    assert "--part second" in out and "verify --job-dir" in out


def test_9_dry_run_on_a_login_node(tmp_path):
    t = FigcTree(tmp_path)
    res = t.job(SLURM_JOB_ID=None, SLURM_CPUS_ON_NODE=None, SLURM_CLUSTER_NAME=None)
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "the cluster's name is not checked (uname -m aarch64)" in out
    assert "the number of CPUs is not checked" in out and "the time limit is not checked" in out
    assert out.rstrip().splitlines()[-1] == "DRY_RUN: nothing was run" and len(run_lines(out)) == 19
    assert "exp03-todo14-dcheck_j<jobid>" in out


@pytest.mark.parametrize("kw, err", [
    (dict(FAKE_ARCH="x86_64"), "uname -m is 'x86_64', not aarch64"),
    (dict(SLURM_CLUSTER_NAME="anvil"), "SLURM_CLUSTER_NAME is anvil, not delta-gh"),
    (dict(SLURM_CLUSTER_NAME=None), "SLURM_CLUSTER_NAME is not set"),
    (dict(PROJECT="/elsewhere"), "PROJECT is '/elsewhere', not "),
    (dict(SLURM_CPUS_ON_NODE="12"), "SLURM_CPUS_ON_NODE is 12, not 16"),
    (dict(FAKE_VERSIONS='{"cuda": "13.0", "cudnn": 92400, "nccl": "2.30.7", "torch": "2.14.0+cu128", '
                        '"triton": "3.8.0"}'), "torch '2.14.0+cu128' (str), not '2.14.0+cu130' (str)"),
    (dict(SLURM_JOB_NAME="exp03-todo14-dcheck", DCHECK_SET="rerun_a", DCHECK_SEED="1"),
     "the job name is 'exp03-todo14-dcheck'; the set rerun_a runs as exp03-todo14-dcheck-r1"),
    (dict(SLURM_JOB_NAME="exp03-todo14-dcheck-r1"), "the set main runs as exp03-todo14-dcheck"),
    (dict(DCHECK_SEED="1"), "DCHECK_SEED is '1'; the set main runs with seed 0"),
    (dict(DCHECK_SET="rerun_a", DCHECK_SEED="0"), "the set rerun_a runs with seed 1"),
    (dict(DCHECK_SET="other"), "DCHECK_SET must be main or rerun_a"),
    (dict(CAP_MIN="760"), "the job's time limit is '12:45:00', CAP_MIN is 760 minutes"),
    (dict(SUBMIT_COMMIT="0" * 40), "is not SUBMIT_COMMIT"),
    (dict(TORCHINDUCTOR_CACHE_DIR="/x"), "the job's environment has TORCHINDUCTOR_CACHE_DIR"),
    (dict(FAKE_DF_KB="50000000"), "the set main needs more than 60000000000"),
])
def test_9_refusals(tmp_path, kw, err):
    t = FigcTree(tmp_path)
    res = t.job(**kw)
    assert res.returncode == 1 and err in res.stderr, res.stderr
    assert "DRY_RUN: run " not in res.stdout and os.listdir(t.tmpdir) == []


def test_9_the_manifest_the_job_dir_and_the_plan(tmp_path):
    t = FigcTree(tmp_path)
    (t.project / "data" / "track3" / "manifest_103.json").write_text("{ }\n")
    res = t.job()
    assert res.returncode == 1 and "the SHA-256 of" in res.stderr
    (t.project / "data" / "track3" / "manifest_103.json").write_text("{}\n")
    work = t.project / "runs" / "exp03" / "figc" / "exp03-todo14-dcheck_j4321"
    work.mkdir(parents=True)
    res = t.job()
    assert res.returncode == 1 and f"{work} exists; refusing to run" in res.stderr
    work.rmdir()
    (t.repo / PLAN_REL).write_text('{"theta_muonh_up": "0.002", "t0": "0.1"}\n')
    t.commit("another plan")
    res = t.job(SUBMIT_COMMIT=t.head)
    assert res.returncode == 1 and "make-runs --part first (exit 2)" in res.stderr and "3-4" in res.stderr
    assert os.listdir(t.tmpdir) == []
    (t.repo / "x.txt").write_text("x\n")
    res = t.job(SUBMIT_COMMIT=t.head)
    assert res.returncode == 1 and "working tree is not clean" in res.stderr


R1_LINE = "environment: TRITON_CACHE_DIR={} unset (spec 16-2 revision 1)"


@pytest.mark.parametrize("value", ["/inherited/triton cache", ""])
def test_9_r1_an_inherited_triton_cache_dir_is_dropped_in_dry_run(tmp_path, value):
    """Revision 1: TRITON_CACHE_DIR in the job's environment is written with its value in one line and unset; DRY_RUN
    goes on, and no sub-run's command carries it."""
    t = FigcTree(tmp_path)
    res = t.job(TRITON_CACHE_DIR=value)
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert lines.count(R1_LINE.format(value)) == 1 and lines[-1] == "DRY_RUN: nothing was run"
    assert len(run_lines(res.stdout)) == 19 and all("TRITON" not in m[3] for m in run_lines(res.stdout))
    if value:
        assert res.stdout.count(value) == 1
    res = t.job()  # not set: no line
    assert res.returncode == 0 and "environment: TRITON_CACHE_DIR" not in res.stdout


# nvidia-smi as on the node: a query of the name alone gives the name alone
FAKE_NVIDIA_SMI_NAME = """#!/bin/sh
case "$*" in
    -L) echo "GPU 0: NVIDIA GH200 120GB (UUID: GPU-x)" ;;
    *"-l "*) exec sleep 60 ;;
    *"--query-gpu=name --format=csv,noheader"*) echo "NVIDIA GH200 120GB" ;;
    *noheader*) echo "NVIDIA GH200 120GB, 97871 MiB, 595.71.05" ;;
    *) echo "name, memory.total [MiB], driver_version"; echo "NVIDIA GH200 120GB, 97871 MiB, 595.71.05" ;;
esac
"""
# torchrun that only writes the two variables of its environment (to <run dir>/console.txt) and trains nothing
FAKE_TORCHRUN_ENV = """#!/bin/sh
echo "TRITON_CACHE_DIR=${TRITON_CACHE_DIR-<unset>} CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG-<unset>}"
exit 0
"""


def test_9_r1_the_sub_runs_do_not_inherit_it(tmp_path):
    """Revision 1, the job without DRY_RUN: the first sub-run's torchrun has no TRITON_CACHE_DIR (the stand-in writes
    no record, so by E6 the others are not run and verify finds nothing confirmed: exit 2)."""
    t = FigcTree(tmp_path)
    for path, body in ((t.bin / "nvidia-smi", FAKE_NVIDIA_SMI_NAME),
                       (t.project / "envs" / "soap" / "bin" / "torchrun", FAKE_TORCHRUN_ENV)):
        path.write_text(body)
        path.chmod(0o755)
    res = t.job(dry=False, TRITON_CACHE_DIR="/inherited/triton")
    assert res.returncode == 2, res.stderr
    assert R1_LINE.format("/inherited/triton") in res.stdout.splitlines()
    work = t.project / "runs" / "exp03" / "figc" / "exp03-todo14-dcheck_j4321"
    assert (work / "a_300" / "console.txt").read_text() == \
        "TRITON_CACHE_DIR=<unset> CUBLAS_WORKSPACE_CONFIG=:4096:8\n"
    assert re.search(r"^subrun a_300 start .* torchrun exit 0 status none$", res.stdout, re.M)
    assert "subrun a_300_plain not run (the first sub-run a_300 did not end as planned)" in res.stdout
    assert not (work / "a_300_plain" / "console.txt").exists() and (work / "dcheck.json").exists()


def test_9_another_tree_is_refused(tmp_path):
    t = FigcTree(tmp_path)
    other = t.home / "soap-cbs-e1"
    t.repo.rename(other)
    t.repo = other
    res = t.job()
    assert res.returncode == 1 and "not $HOME/soap-cbs-figc" in res.stderr


# ----------------------------------------------------------------------------- 10. the submit script

SACCT_ROWS = ("exp03-todo13-chkrec|3600\nexp03-todo13-djobcheck|900\nexp03-todo14-dcheck|1800\nq2_muonh_95_s1|7200\n"
              "exp03-todo12-s3-x|1800")


class Submit(FigcTree):
    def __init__(self, tmp, **want):
        super().__init__(tmp, **want)
        self.sbin = tmp / "sbin"
        self.sbin.mkdir()
        for name, body in (("squeue", TE.FAKE_SQUEUE), ("sacct", TE.FAKE_SACCT), ("accounts", TE.FAKE_ACCOUNTS),
                           ("uname", TE.FAKE_UNAME)):
            (self.sbin / name).write_text(body)
            (self.sbin / name).chmod(0o755)

    def submit(self, *args, dry=True, stdin="", **extra):
        env = {k: None for k in os.environ if k.startswith(("MUONH_", "DCHECK_")) or k == "TRITON_CACHE_DIR"}
        env.update(SLURM_SUBMIT_DIR=None, SLURM_JOB_ID=None, SLURM_CLUSTER_NAME=None, FAKE_SACCT=SACCT_ROWS,
                   PATH=f"{self.sbin}:{self.bin}:{os.environ['PATH']}")
        env.update(extra)
        return self.run(SUBMIT_REL.split("/")[-1], *args, dry=dry, stdin=stdin, **env)


def sbatch_lines(out):
    return [x for x in out.splitlines() if x.startswith(("DRY_RUN: sbatch ", "sbatch "))]


@pytest.mark.parametrize("set_, name, time, cap, seed, total", [
    ("main", "exp03-todo14-dcheck", "12:45:00", 765, 0, "313.00"),
    ("rerun_a", "exp03-todo14-dcheck-r1", "03:15:00", 195, 1, "303.50"),
])
def test_10_dry_run_shows_d6_and_one_line(tmp_path, set_, name, time, cap, seed, total):
    s = Submit(tmp_path)
    res = s.submit(set_, FAKE_QUEUE="exp03-todo14-other 1:00:00\nq2_x 5:00:00")
    assert res.returncode == 0, res.stderr
    out, head = res.stdout, s.head
    lines = sbatch_lines(out)
    assert len(lines) == 1 and out.rstrip().splitlines()[-1] == "DRY_RUN: nothing was submitted" and not s.calls()
    assert shlex.split(lines[0][len("DRY_RUN: sbatch "):]) == [
        f"--job-name={name}", f"--time={time}", f"--comment={head} figc dcheck {set_}", "--output=logs/%x-%j.out",
        f"--export=ALL,SUBMIT_COMMIT={head},CAP_MIN={cap},DCHECK_SET={set_},DCHECK_SEED={seed}", JOB_REL]
    assert f"HEAD {head}" in out and "squeue --me:" in out and "bjyc-dtai-gh  1000         609   391" in out
    assert "other-acct" not in out
    assert "E1 used (sacct from 2026-12-01, jobs named exp03-todo13-*): 2 jobs, 1.25 GPU hours" in out
    assert "Figure C used on DeltaAI (sacct from 2026-12-05, jobs named exp03-todo14-*): 1 jobs, 0.50 GPU hours" in out
    assert "Figure C's running and waiting jobs (squeue --me, exp03-todo14-*): 1 jobs, time limits 1.00 GPU hours" in out
    hours = {"main": "12.75", "rerun_a": "3.25"}[set_]
    assert f"this job: --time={time}, {hours} GPU hours" in out
    assert f"D6: L = max(0, 300 - 1.25) + 0.50 + 1.00 + {hours} = {total} GPU hours" in out


@pytest.mark.parametrize("case, err", [
    ("dirty", "the working tree is not clean"),
    ("not_in_main", "is not in origin/main"),
    ("arch", "uname -m is 'x86_64', not aarch64"),
    ("r7", "TORCHINDUCTOR_CACHE_DIR"),
    ("muonh", "MUONH_S3_MODE"),
    ("dcheck", "DCHECK_SET"),
    ("cap", "CAP_MIN"),
    ("commit", "SUBMIT_COMMIT"),
    ("other_tree", "not the root of $HOME/soap-cbs-figc"),
    ("mode", "usage"),
    ("no_mode", "usage"),
    ("queued", "a job named exp03-todo14-dcheck is in the queue"),
    ("project", "PROJECT is not set"),
    ("python", "does not run"),
])
def test_10_refused(tmp_path, case, err):
    s = Submit(tmp_path)
    extra, args = {}, ["main"]
    if case == "dirty":
        (s.repo / "x.txt").write_text("x\n")
    elif case == "not_in_main":
        (s.repo / "x.txt").write_text("x\n")
        s.commit("ahead of origin/main")
    elif case == "arch":
        extra["FAKE_ARCH"] = "x86_64"
    elif case == "r7":
        extra["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/x"
    elif case == "muonh":
        extra["MUONH_S3_MODE"] = "fixed"
    elif case == "dcheck":
        extra["DCHECK_SET"] = "main"
    elif case == "cap":
        extra["CAP_MIN"] = "765"
    elif case == "commit":
        extra["SUBMIT_COMMIT"] = "c" * 40
    elif case == "other_tree":
        extra["HOME"] = str(tmp_path / "otherhome")
    elif case == "mode":
        args = ["run"]
    elif case == "no_mode":
        args = []
    elif case == "queued":
        extra["FAKE_QUEUE"] = "exp03-todo14-dcheck 12:45:00"
    elif case == "project":
        extra["PROJECT"] = None
    elif case == "python":
        TE.Tree.rewrite(s, SUBMIT_REL, SUBMIT_BLOCK, dict(WANT_PY=str(tmp_path / "nopython")))
        s.commit("no python")
        TE.git(s.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    res = s.submit(*args, **extra)
    assert res.returncode == 2 and err in res.stderr and not sbatch_lines(res.stdout), res.stderr
    assert not s.calls()


@pytest.mark.parametrize("dry", [True, False])
def test_10_r1_triton_cache_dir_in_the_shell_is_refused(tmp_path, dry):
    s = Submit(tmp_path)
    res = s.submit("main", dry=dry, stdin="yes\n", TRITON_CACHE_DIR="/x/triton")
    assert res.returncode == 2 and not sbatch_lines(res.stdout) and not s.calls()
    assert "this shell has TRITON_CACHE_DIR, which --export=ALL would pass on to the job; unset it" in res.stderr
    assert "D6:" not in res.stdout


def test_10_only_yes_submits(tmp_path):
    s = Submit(tmp_path)
    for answer in ("no\n", "YES\n", ""):
        res = s.submit("main", dry=False, stdin=answer)
        assert res.returncode == 0 and "not submitted" in res.stdout and not s.calls()
    res = s.submit("rerun_a", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    assert s.calls() == [["--job-name=exp03-todo14-dcheck-r1", "--time=03:15:00",
                          f"--comment={s.head} figc dcheck rerun_a", "--output=logs/%x-%j.out",
                          f"--export=ALL,SUBMIT_COMMIT={s.head},CAP_MIN=195,DCHECK_SET=rerun_a,DCHECK_SEED=1",
                          JOB_REL]]
