"""Spec 16-3 sec. 12 (exp03 TODO14, Figure C): the ledger and status tool (scripts/track3_figc_ledger.py) and the
Anvil production job (experiments/exp03_track3_baseline/todo14_anvil_run.sbatch). CPU only, no GPU, no Slurm, nothing
outside tmp_path is written: the job runs in the tree of tests/test_cmp_s2.py with its Slurm stand-ins, a torchrun
stand-in writes the records of the launcher and plain, and every loss value, estimate and plan hash in a closed file is
a marker that must not be shown."""
import builtins
import datetime
import getpass
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cmp_s2 as T2  # noqa: E402  (the Tree and its Slurm stand-ins)
import test_e1_deltaai as TE  # noqa: E402  (the Python stand-in, rewrite, terminal_size_uses)
import track3_figc_common as F  # noqa: E402
import track3_figc_ledger as L  # noqa: E402
import track3_figc_plain as P  # noqa: E402
import track3_ledger as TL  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402

EXP = "experiments/exp03_track3_baseline"
JOB_REL = f"{EXP}/todo14_anvil_run.sbatch"
S3_JOB_REL = f"{EXP}/todo9_s3_anvil.sbatch"
BLOCK = ("# --- expected values (spec 16-3 sec. 11: those of todo9_s3_anvil.sbatch) ---",
         "# --- end of expected values ---")
T = 1_703_936_000
JOB_ID = "5001"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
PLAN = "/anvil/projects/x-cis261753/runs/exp03/figc/plan.json"  # an absolute path; never opened
REPLAY = "0:131072,131072000:2097152"  # 1,000 steps of 131,072 then 750 of 2,097,152: S_A 1,750
VAL_MARK, EST_MARK = 3.14159265, 2.71828182
PLAN_SHA_MARK = "5eed" * 16
MARKS = ("3.14159", "2.71828", PLAN_SHA_MARK)
H1, H2, W1, W2 = "a1" * 32, "b2" * 32, "c3" * 32, "d4" * 32
DEFAULT_S = dict(ramp=4450, bbar=4450, replay=1750, q=4450, x1=4450, big2=9025, big4=4450)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def no_marks(*texts):
    for text in texts:
        for m in MARKS:
            assert m not in text, m


def keys(obj):
    """Every key of obj, nested ones included."""
    if isinstance(obj, dict):
        return [k for k in obj] + [x for v in obj.values() for x in keys(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in keys(v)]
    return []


def make_run(cond, level="0929", mult="1000", seed=211, S=None, k=0, tokens=T):
    return dict(schema=F.RUN_SCHEMA, purpose="production", run_id=None, cond=cond, level=level, mult=mult, seed=seed,
                tokens=tokens, steps=None if cond == "adapt" else (S or DEFAULT_S[cond]),
                batch_tokens=F.STAGE2_BATCH.get(cond), plan_path=PLAN if cond in ("adapt", "ramp") else None,
                plan_key={"adapt": F.ADAPT_PLAN_KEY, "ramp": "ramp_muonh_up"}.get(cond),
                replay_points=REPLAY if cond == "replay" else None, start_shard=k, run_dir=None, check=None)


def job_obj(run, rerun=0, retry_of=None, retry_reason=None, commit=COMMIT):
    N, partner = L.short_check_rule(run)
    return dict(schema="figc-job/1", unit=L.names(run, rerun)["unit"], rerun=rerun, retry_of=retry_of,
                retry_reason=retry_reason, run=run, short_check=dict(steps=N, partner=partner), time=L.times(run, N),
                submission=dict(commit=commit, submitted_at="2026-12-07T00:00:00-0500"))


def write_job(jobs_dir, obj):
    path = Path(jobs_dir) / f"{obj['unit']}.json"
    write_json(path, obj)
    return path, sha256(path)


def lg(capsys, *argv):
    code = L.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


class Ctx:
    """One job of a run in tmp/project: its job file, job dir and (after start) its ledger."""

    def __init__(self, tmp, run, rerun=0, retry_of=None, retry_reason=None, job_id=JOB_ID):
        self.tmp, self.run, self.job_id = Path(tmp), run, job_id
        self.project = self.tmp / "project"
        self.jobs = self.project / "runs" / "exp03" / "figc" / "jobs"
        self.ledger = self.project / "ledger" / "runs"
        self.closed = self.project / "ledger" / "figc_closed"
        self.data = self.tmp / "data" / "fineweb10B"
        self.data.mkdir(parents=True, exist_ok=True)
        self.ledger.mkdir(parents=True, exist_ok=True)
        self.manifest = self.tmp / "manifest_103.json"
        self.manifest.write_text("{}\n")
        self.d = job_obj(run, rerun, retry_of, retry_reason)
        self.job_path, self.job_sha = write_job(self.jobs, self.d)
        nm = L.names(run, rerun, job_id)
        self.unit, self.job_name, self.rid = nm["unit"], nm["job_name"], nm["run_id"]
        self.jd = self.project / "runs" / "exp03" / "figc" / f"{self.job_name}_j{job_id}"
        self.N, self.partner = self.d["short_check"]["steps"], self.d["short_check"]["partner"]

    @property
    def stage3(self):
        return self.run["cond"] in F.STAGE3_CONDS

    def make(self, capsys):
        self.jd.mkdir(parents=True)
        (self.jd / "pip_freeze.txt").write_text("torch==2.14.0\n")
        return lg(capsys, "make-runs", "--job-file", self.job_path, "--job-dir", self.jd, "--job-id", self.job_id,
                  "--data", self.data)

    def start_args(self):
        return ("run-start", "--job-file", self.job_path, "--job-dir", self.jd, "--job-id", self.job_id,
                "--ledger-dir", self.ledger, "--closed-dir", self.closed, "--manifest", self.manifest,
                "--pip-freeze", self.jd / "pip_freeze.txt", "--gpu", "NVIDIA H100 80GB HBM3", "--gpu-driver",
                "570.00", "--gpu-memory-total", "81559 MiB", "--versions", '{"torch": "2.14.0+cu130"}', "--host",
                "a001", "--job-start-epoch", "1800000000")

    def start(self, capsys):
        code, out, err = self.make(capsys)
        assert code == 0, err
        code, out, err = lg(capsys, *self.start_args())
        assert code == 0, err
        return out

    @property
    def rec(self):
        return json.loads((self.ledger / f"{self.rid}.json").read_text())

    def compare(self, capsys, launch_exit=0, partner_exit=0):
        args = ["check-compare", "--job-dir", self.jd, "--ledger-dir", self.ledger, "--run-id", self.rid,
                "--launch-exit", launch_exit]
        if partner_exit is not None:
            args += ["--partner-exit", partner_exit]
        return lg(capsys, *args)

    def finish(self, capsys, *extra):
        return lg(capsys, "run-finish", "--ledger-dir", self.ledger, "--run-id", self.rid, "--job-dir", self.jd,
                  "--closed-dir", self.closed, *extra)

    def phase(self, capsys, remaining=99999):
        return lg(capsys, "run-phase", "--ledger-dir", self.ledger, "--run-id", self.rid, "--phase", "production",
                  "--remaining-s", remaining)


# ----------------------------------------------------------------------------- the records the runs leave

def launch_rec(status, exit_code=0, **over):
    rec = dict(schema=F.LAUNCH_SCHEMA, status=status, exit_code=exit_code, stop_step=None, nonfinite_step=None,
               mismatch=None, copy_exit=None, error=None, init_weights_sha256=W1, state_sha256=None,
               start_time="2026-12-07T01:00:00-0500", end_time="2026-12-07T01:05:00-0500")
    rec.update(over)
    return rec


def s3_rows(n, b=131072, reads=None):
    rows = [dict(step=s, read=s * b, B_sched=b, B_actual=b, eta=1.0, betas=[0.9, 0.95], grad_scale=1.0,
                 bias_ratio=1.0, clock_s=0.3 * s, wall=1.8e9 + s) for s in range(n)]
    for s, read in (reads or {}).items():
        rows[s]["read"] = read
    return rows


def write_checks(ctx, launch_evals=None, partner_evals=None, launch_state=H1, partner_state=H1, partner_init=W1,
                 rows=None, launch=True, partner=True, stop=None):
    """The open records of a short check that passes unless a value is changed."""
    N = ctx.N
    stop = N if stop is None else stop
    lc, pc = ctx.jd / "check_launch", ctx.jd / "check_partner"
    if launch:
        write_json(lc / "figc_launch.json", launch_rec("stopped_at", stop_step=stop,
                                                       state_sha256=dict(model="m", optimizers="o", all=launch_state)))
        evals = launch_evals if launch_evals is not None else ([0, 125] if N == 150 else [0])
        write_json(lc / "figc_evals.json", dict(eval_steps=evals, n=len(evals)))
        if ctx.stage3 and ctx.partner == "plain":
            write_jsonl(lc / "sweep" / S3.STEPS_FILE, s3_rows(N) if rows is None else rows)
        (lc / "console.txt").write_text(f"step:0 val_loss:{VAL_MARK}\n")
    if partner:
        if ctx.partner == "plain":
            write_json(pc / P.PLAIN_FILE, dict(schema=P.PLAIN_SCHEMA, status="stopped_at", stop_step=stop, exit_code=0,
                                              state_sha256=dict(model="m", optimizers="o", all=partner_state),
                                              start_time="2026-12-07T01:06:00-0500",
                                              end_time="2026-12-07T01:09:00-0500"))
        else:
            state = dict(model="m", optimizers="o", all=partner_state)
            write_json(pc / "figc_launch.json",
                       launch_rec("stopped_at", stop_step=stop, init_weights_sha256=partner_init, state_sha256=state))
            evals = partner_evals if partner_evals is not None else [0]
            write_json(pc / "figc_evals.json", dict(eval_steps=evals, n=len(evals)))


def closed_files(run_dir):
    """The closed files a production run leaves, each holding a marker (spec 16-3 sec. 12-7)."""
    d = Path(run_dir)
    write_jsonl(d / "sweep" / "metrics.jsonl", [dict(kind="eval", step=0, val_loss=VAL_MARK),
                                                dict(kind="train", step=1, train_loss_batch=EST_MARK)])
    write_jsonl(d / "sweep" / "s3_alg1.jsonl", [dict(k=1, n=EST_MARK, m=EST_MARK)])
    write_json(d / "figc_closed.json", dict(schema=F.CLOSED_SCHEMA, plan_sha256=PLAN_SHA_MARK))
    (d / "console.txt").write_text(f"step:0 val_loss:{VAL_MARK} train_loss_batch:{EST_MARK}\n")
    (d / "logs").mkdir(exist_ok=True)
    (d / "logs" / "x.txt").write_text(f"val_loss:{VAL_MARK}\n")
    (d / "inductor_cache").mkdir(exist_ok=True)
    (d / "inductor_cache" / "k.py").write_text("# cache\n")


T0 = "0.25"  # ramp's t0 as the copy holds it: the plan's decimal string (S3.Config.t0)
S3_GROUPS = [dict(name="hidden_matrix", params=1), dict(name="embed", params=1)]


def s3_config(ctx):
    """The copy's settings of a stage-3 run, from the variables F.copy_env gives it (spec 16-3 sec. 12-12-1:
    hparams.json is made by S3.hparams_record, which writes row_1x and beta_rows itself)."""
    run = ctx.run
    env = F.copy_env(L.load_job_run(run))  # the run read as job-check reads it (its run dir a temporary one)
    mode = env["MUONH_S3_MODE"]
    return S3.Config(mode=mode, level=run["level"], mult=run["mult"], tokens=run["tokens"],
                     estimator=env.get("MUONH_S3_ESTIMATOR"), plan=env.get("MUONH_S3_PLAN"),
                     plan_key=env.get("MUONH_S3_PLAN_KEY"), t0=T0 if mode == "simple" else None, batch=None,
                     forced=S3._forced(env["MUONH_S3_FORCED"], run["tokens"]) if mode == "forced" else (),
                     probe=mode == "adapt", normalize=True, trace=False, determinism="keep", record=True,
                     out=str(ctx.jd / "run" / "sweep"))


def write_production(ctx, status="finished", exit_code=0, n_rows=None, train_steps=None, last_eval=None,
                     finished=True, launch=True, nonfinite_step=None, summary=True, **launch_over):
    """The production's records: the launcher's, the copy's summary (and stage 3's hparams, s3_summary and rows), the
    closed files with markers. summary=False leaves out stage 2's summary.json."""
    rd = ctx.jd / "run"
    S = ctx.run["steps"]
    if launch:
        write_json(rd / "figc_launch.json", launch_rec(status, exit_code, nonfinite_step=nonfinite_step, **launch_over))
    write_json(rd / "figc_evals.json", dict(eval_steps=[0, 125, 250], n=3))
    sweep = rd / "sweep"
    if ctx.stage3:
        n = n_rows if n_rows is not None else (S if S is not None else 1200)
        write_jsonl(sweep / S3.STEPS_FILE, s3_rows(n))
        write_json(sweep / "summary.json", dict(
            finished=finished, tokens_planned=ctx.run["tokens"], train_steps=n if train_steps is None else train_steps,
            n_eval_points=3, val_loss_all_finite=True, final_val_loss=VAL_MARK, last_eval_tokens=n * 131072,
            torch="2.14.0+cu130", hostname="a001", start_time="s", end_time="e"))
        write_json(sweep / "hparams.json", dict(S3.hparams_record(s3_config(ctx), S3_GROUPS, S3.code_files()),
                                                theta=EST_MARK))
        write_json(sweep / S3.SUMMARY_FILE, dict(n_probes=2, probe_status=dict(ok=2), n_usable=2, n_batch_changes=1,
                                                 batch_change_steps=[1000], estimates=[EST_MARK]))
    elif summary:
        write_json(sweep / "summary.json", dict(
            finished=finished, b=ctx.run["batch_tokens"] // 1024, batch_tokens=ctx.run["batch_tokens"], train_steps=S,
            last_eval_step=S if last_eval is None else last_eval, n_eval_points=10, val_loss_all_finite=True,
            final_val_loss=VAL_MARK, torch="2.14.0+cu130", hostname="a001", start_time="s", end_time="e",
            config=dict(seed=ctx.run["seed"]), eval_steps=[0, S]))
    closed_files(rd)


def to_production(ctx, capsys):
    """run-start, a short check that passes, run-phase."""
    ctx.start(capsys)
    write_checks(ctx)
    code, out, err = ctx.compare(capsys)
    assert code == 0, (out, err)
    code, out, err = ctx.phase(capsys)
    assert code == 0, err


# ----------------------------------------------------------------------------- 1. the job file (sec. 3)

ALL_RUNS = [make_run(c) for c in ("adapt", "ramp", "bbar", "replay", "q", "x1", "big2", "big4")] + \
    [make_run(c, k=25) for c in ("adapt", "bbar", "replay")]


def job_check(capsys, path, sha=None, commit=COMMIT, *extra):
    return lg(capsys, "job-check", "--job-file", path, "--sha256", sha or sha256(path), "--commit", commit, *extra)


@pytest.mark.parametrize("run", ALL_RUNS, ids=lambda r: f"{r['cond']}-k{r['start_shard']}")
def test_1_a_right_job_file_of_each_cond_passes(tmp_path, capsys, monkeypatch, run):
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_root))  # where job-check's temporary run_dir goes
    jobs = tmp_path / "jobs"
    obj = job_obj(run)
    path, sha = write_job(jobs, obj)
    code, out, err = job_check(capsys, path, sha, COMMIT, "--job-name", f"exp03-todo14-{obj['unit']}", "--limit-s",
                               obj["time"]["limit_s"])
    assert code == 0, err
    t = obj["time"]
    assert out == (f"job-check unit {obj['unit']} job_name exp03-todo14-{obj['unit']} run_stem "
                   f"{L.names(run, 0)['run_stem']} N {obj['short_check']['steps']} partner "
                   f"{obj['short_check']['partner']} e_run_s {t['e_run_s']} cap_run_s {t['cap_run_s']} e_chk_s "
                   f"{t['e_chk_s']} cap_chk_s {t['cap_chk_s']} limit_s {t['limit_s']}\n")
    assert list(tmp_root.iterdir()) == []  # the temporary run_dir and run file are gone


def test_1_a_rerun_passes(tmp_path, capsys):
    obj = job_obj(make_run("x1"), rerun=1, retry_of=f"exp03-step8-figc_x1_mu0929_s211_B524288_K4450_j{JOB_ID}",
                  retry_reason="infrastructure")
    path, _ = write_job(tmp_path, obj)
    assert obj["unit"] == "x1-mu0929-s211-r1"
    assert job_check(capsys, path)[0] == 0


def _set(path, value):
    def f(d):
        *head, last = path
        for k in head:
            d = d[k]
        d[last] = value
    return f


def _del(*path):
    def f(d):
        *head, last = path
        for k in head:
            d = d[k]
        del d[last]
    return f


BAD_JOBS = [
    ("missing", _del("time"), "fields missing: time"),
    ("extra", _set(("note",), "x"), "unknown fields: note"),
    ("schema", _set(("schema",), "figc-job/2"), "schema: must be 'figc-job/1'"),
    ("rerun bool", _set(("rerun",), True), "rerun: must be an integer"),
    ("rerun negative", _set(("rerun",), -1), "rerun: must be an integer"),
    ("unit", _set(("unit",), "x1-mu0929-s212"), "unit: must be x1-mu0929-s211"),
    ("retry_of with rerun 0", _set(("retry_of",), "exp03-step8-figc_x1_j1"), "retry_of: must be null with rerun 0"),
    ("retry_reason with rerun 0", _set(("retry_reason",), "infrastructure"), "retry_reason: must be null"),
    ("purpose check", _set(("run", "purpose"), "check"), "run.purpose: must be production"),
    ("check not null", _set(("run", "check"), dict(stop_at=None, state_hash=False, save_at=[], patches_off=[],
                                                   deterministic=False)), "run.check: must be null"),
    ("run_id", _set(("run", "run_id"), "x"), "run.run_id: must be null"),
    ("run_dir", _set(("run", "run_dir"), "/tmp/x"), "run.run_dir: must be null"),
    ("run rule", _set(("run", "tokens"), T + 1), "run: tokens"),
    ("run field", _del("run", "replay_points"), "run: run file: fields missing: replay_points"),
    ("steps", _set(("short_check", "steps"), 150), "short_check.steps: must be 25"),
    ("steps bool", _set(("short_check", "steps"), True), "short_check.steps: must be 25"),
    ("partner", _set(("short_check", "partner"), "eval_off"), "short_check.partner: must be plain"),
    ("short_check extra", _set(("short_check", "x"), 1), "short_check: unknown fields: x"),
    ("time value", _set(("time", "limit_s"), 9000), "time: differs from sec. 6's formula in limit_s (sec. 6: 9900)"),
    ("time bool", _set(("time", "cap_chk_s"), True), "time: every value must be an integer"),
    ("time missing", _del("time", "e_run_s"), "time: fields missing: e_run_s"),
    ("commit form", _set(("submission", "commit"), COMMIT.upper()), "submission.commit: must be 40"),
    ("submission loss key", _set(("submission", "val_loss"), 1.0), "submission: holds a key"),
]


@pytest.mark.parametrize("name, change, err", BAD_JOBS, ids=[b[0] for b in BAD_JOBS])
def test_1_a_wrong_job_file_is_refused(tmp_path, capsys, name, change, err):
    obj = job_obj(make_run("x1"))
    change(obj)
    path = tmp_path / "j.json"
    write_json(path, obj)
    code, out, e = job_check(capsys, path)
    assert code == 1 and out == "" and err in e, e


@pytest.mark.parametrize("rerun, retry_of, reason, err", [
    (1, None, "infrastructure", "retry_of: must be a run_id"),
    (1, "exp03-step8-figc_x1_mu0929_s211_B524288_K4450", "infrastructure", "retry_of: must be a run_id"),
    (1, "exp03-step7-e1beta_x_j5", "infrastructure", "retry_of: must be a run_id"),
    (1, "exp03-step8-figc_x1_j5", None, "retry_reason: must be infrastructure or our_setting"),
    (1, "exp03-step8-figc_x1_j5", "other", "retry_reason: must be infrastructure or our_setting"),
])
def test_1_rerun_and_retry_pairs(tmp_path, capsys, rerun, retry_of, reason, err):
    obj = job_obj(make_run("x1"), rerun=rerun, retry_of=retry_of, retry_reason=reason)
    path, _ = write_job(tmp_path, obj)
    code, _, e = job_check(capsys, path)
    assert code == 1 and err in e, e


def test_1_sha256_commit_job_name_and_limit(tmp_path, capsys):
    obj = job_obj(make_run("x1"))
    path, sha = write_job(tmp_path, obj)
    code, _, e = job_check(capsys, path, "0" * 64)
    assert code == 1 and f"its SHA-256 is {sha}, not {'0' * 64}" in e
    code, _, e = job_check(capsys, path, sha, "f" * 40)
    assert code == 1 and f"submission.commit: is {COMMIT}, not {'f' * 40}" in e
    code, _, e = job_check(capsys, path, sha, COMMIT, "--job-name", "exp03-todo14-x1-mu0929-s211-r1")
    assert code == 1 and "job name: is exp03-todo14-x1-mu0929-s211-r1, not exp03-todo14-x1-mu0929-s211" in e
    code, _, e = job_check(capsys, path, sha, COMMIT, "--limit-s", 9000)
    assert code == 1 and "time limit: Slurm's is 9000 s, the job file's limit_s 9900 s" in e


# ----------------------------------------------------------------------------- 2. the names (sec. 2)

NAMES = [  # (cond, level, seed, steps, shift, rerun) -> unit, stem
    (("adapt", "0929", 211, None, 0, 0), "adapt-mu0929-s211", "exp03-step8-figc_adapt_mu0929_s211_B131072"),
    (("ramp", "0929", 701, 4450, 0, 0), "ramp-mu0929-s701", "exp03-step8-figc_ramp_mu0929_s701_B131072_K4450"),
    (("bbar", "0929", 809, 4450, 25, 1), "bbar-mu0929-s809-k25-r1",
     "exp03-step8-figc_bbar_mu0929_s809_k25_B382907_K4450"),
    (("replay", "0975", 907, 1750, 12, 0), "replay-mu0975-s907-k12",
     "exp03-step8-figc_replay_mu0975_s907_k12_B131072_K1750"),
    (("q", "0929", 419, 4450, 0, 0), "q-mu0929-s419", "exp03-step8-figc_q_mu0929_s419_B131072_K4450"),
    (("x1", "0975", 307, 4450, 0, 0), "x1-mu0975-s307", "exp03-step8-figc_x1_mu0975_s307_B524288_K4450"),
    (("big2", "0975", 503, 9025, 0, 3), "big2-mu0975-s503-r3", "exp03-step8-figc_big2_mu0975_s503_B1048576_K9025"),
    (("big4", "0929", 607, 4450, 0, 0), "big4-mu0929-s607", "exp03-step8-figc_big4_mu0929_s607_B2097152_K4450"),
    (("adapt", "0929", 1009, None, 25, 2), "adapt-mu0929-s1009-k25-r2",
     "exp03-step8-figc_adapt_mu0929_s1009_k25_B131072"),
]


@pytest.mark.parametrize("args, unit, stem", NAMES, ids=[n[1] for n in NAMES])
def test_2_names(args, unit, stem):
    cond, level, seed, steps, k, rerun = args
    run = make_run(cond, level=level, seed=seed, S=steps, k=k)
    nm = L.names(run, rerun)
    assert nm == dict(unit=unit, job_name=f"exp03-todo14-{unit}", run_stem=stem, run_id=None)
    assert L.names(run, rerun, 5001)["run_id"] == f"{stem}_j5001"  # no -r in the run name: the job id tells reruns
    assert L.role_of(run) == f"step8_figc_{cond}" + ("_shift" if k else "")


# ----------------------------------------------------------------------------- 3. make-runs (sec. 4, 5-1)

SHORT = {("q", 0): (150, "plain"), ("adapt", 0): (150, "plain"), ("ramp", 0): (150, "plain"),
         ("x1", 0): (25, "plain"), ("big2", 0): (25, "plain"), ("big4", 0): (25, "plain"),
         ("bbar", 0): (150, "eval_off"), ("replay", 0): (150, "eval_off"),
         ("adapt", 25): (150, "eval_off"), ("bbar", 25): (150, "eval_off"), ("replay", 25): (150, "eval_off")}


@pytest.mark.parametrize("run", ALL_RUNS, ids=lambda r: f"{r['cond']}-k{r['start_shard']}")
def test_3_make_runs(tmp_path, capsys, run):
    ctx = Ctx(tmp_path, run)
    N, partner = SHORT[(run["cond"], run["start_shard"])]
    assert (ctx.N, ctx.partner) == (N, partner)
    code, out, err = ctx.make(capsys)
    assert code == 0, err
    jd = ctx.jd
    lines = out.splitlines()
    assert lines[:3] == [f"make-runs {n} {jd / n} sha256 {sha256(jd / n)}"
                         for n in ("run.json", "check_launch.json", "check_partner.json")]
    assert lines[3:] == [f"make-runs short check N {N} partner {partner}"]
    prod = F.load_run(jd / "run.json")
    assert prod.purpose == "production" and prod.check is None and prod.run_id == ctx.rid
    assert prod.run_dir == str(jd / "run")
    chk = F.load_run(jd / "check_launch.json")
    assert chk.purpose == "check" and chk.run_id is None and chk.run_dir == str(jd / "check_launch")
    assert chk.check == dict(stop_at=N, state_hash=True, save_at=[], patches_off=[], deterministic=True)
    same = {k: v for k, v in run.items() if k not in ("purpose", "run_id", "run_dir", "check")}
    for r in (prod, chk):
        assert {k: r.data[k] for k in same} == same
    if partner == "plain":
        p = P.load_plain(jd / "check_partner.json")
        d = json.loads((jd / "check_partner.json").read_text())
        assert d["schema"] == "figc-plain/1" and d["stage"] == (3 if run["cond"] in F.STAGE3_CONDS else 2)
        assert (d["seed"], d["run_dir"], d["stop_at"], d["state_hash"], d["save_at"], d["deterministic"]) == \
            (run["seed"], str(jd / "check_partner"), N, True, [], True)
        assert d["made_from"] == dict(run_file=str(jd / "check_launch.json"), sha256=sha256(jd / "check_launch.json"))
        want = F.copy_env(chk)  # the same but for the paths: check_launch's folder there, check_partner's here
        paths = {"SWEEP_OUT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"}
        assert set(d["env"]) == set(want)
        assert {k: v for k, v in d["env"].items() if k not in paths} == {k: v for k, v in want.items()
                                                                         if k not in paths}
        for k in paths:
            assert d["env"][k] == want[k].replace(str(jd / "check_launch"), str(jd / "check_partner"))
            assert d["env"][k].startswith(str(jd / "check_partner") + "/")
        assert p.stop_at == N
    else:
        part = F.load_run(jd / "check_partner.json")
        assert part.purpose == "check" and part.run_dir == str(jd / "check_partner")
        assert part.check == dict(stop_at=N, state_hash=True, save_at=[], patches_off=["eval"], deterministic=True)
    for name in ("run", "check_launch", "check_partner"):
        link = jd / name / "data" / "fineweb10B"
        assert link.is_symlink() and os.readlink(link) == str(ctx.data)
    no_marks(out)


@pytest.mark.parametrize("there", ["run.json", "check_partner.json", "run", "check_launch"])
def test_3_make_runs_stops_on_what_is_there(tmp_path, capsys, there):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.jd.mkdir(parents=True)
    (ctx.jd / there).mkdir() if "." not in there else (ctx.jd / there).write_text("{}\n")
    before = sorted(p.name for p in ctx.jd.iterdir())
    code, out, err = lg(capsys, "make-runs", "--job-file", ctx.job_path, "--job-dir", ctx.jd, "--job-id", JOB_ID,
                        "--data", ctx.data)
    assert code == 1 and "nothing is made" in err and out == ""
    assert sorted(p.name for p in ctx.jd.iterdir()) == before


def test_3_make_runs_needs_the_job_dir_of_the_job(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("x1"))
    other = tmp_path / "exp03-todo14-x1-mu0929-s211_j5002"
    other.mkdir()
    code, _, err = lg(capsys, "make-runs", "--job-file", ctx.job_path, "--job-dir", other, "--job-id", JOB_ID,
                      "--data", ctx.data)
    assert code == 1 and "its name is exp03-todo14-x1-mu0929-s211_j5002, not exp03-todo14-x1-mu0929-s211_j5001" in err
    assert list(other.iterdir()) == []
    code, _, err = lg(capsys, "make-runs", "--job-file", ctx.job_path, "--job-dir", tmp_path / "none", "--job-id",
                      JOB_ID, "--data", ctx.data)
    assert code == 1 and "is not an existing folder" in err


# ----------------------------------------------------------------------------- 4. the time (sec. 6)

# Worked by hand from sec. 6 (T = 1,703,936,000 unless given): (cond, S_A, T) -> the five values and --time
TIMES = [
    (("adapt", None, T), dict(e_run_s=7798, cap_run_s=11037, e_chk_s=539, cap_chk_s=700, limit_s=12600), "3:30"),
    (("q", 4450, T), dict(e_run_s=2591, cap_run_s=4269, e_chk_s=539, cap_chk_s=700, limit_s=5400), "1:30"),
    (("x1", 4450, T), dict(e_run_s=6453, cap_run_s=9289, e_chk_s=470, cap_chk_s=611, limit_s=9900), "2:45"),
    (("big4", 4450, T), dict(e_run_s=23424, cap_run_s=31351, e_chk_s=788, cap_chk_s=1024, limit_s=32400), "9:00"),
    (("big2", 9025, T), dict(e_run_s=23982, cap_run_s=32077, e_chk_s=576, cap_chk_s=749, limit_s=33300), "9:15"),
    (("x1", 18050, 5_439_488_000), dict(e_run_s=24340, cap_run_s=32542, e_chk_s=470, cap_chk_s=611, limit_s=33300),
     "9:15"),
    # b0 = b_hi 393,216 of bbar(T, 4450): t(b0) = 0.561 + 0.535 x 1/2 = 0.8285 (the line between 262,144 and 524,288)
    (("bbar", 4450, T), dict(e_run_s=5759, cap_run_s=8386, e_chk_s=858, cap_chk_s=1115, limit_s=9900), "2:45"),
    (("replay", 1750, T), dict(e_run_s=5429, cap_run_s=7957, e_chk_s=539, cap_chk_s=700, limit_s=9000), "2:30"),
]


@pytest.mark.parametrize("args, want, hm", TIMES, ids=[f"{t[0][0]}-{t[0][1]}" for t in TIMES])
def test_4_time(args, want, hm):
    cond, S, tokens = args
    run = make_run(cond, S=S, tokens=tokens)
    got = L.times(run, L.short_check_rule(run)[0])
    assert got == want
    h, m = divmod(got["limit_s"] // 60, 60)
    assert f"{h}:{m:02d}" == hm


def test_4_t_step_is_the_table_and_the_lines_between():
    assert L.t_step(131072) == L.Fraction("0.297") and L.t_step(2097152) == L.Fraction("4.274")
    assert L.t_step(393216) == L.Fraction("0.8285")
    with pytest.raises(ValueError):
        L.t_step(65536)


def test_4_added_evals():
    assert L.added_evals(make_run("adapt")) == 103  # floor((13000 - 1) / 125)
    assert L.added_evals(make_run("ramp", S=4450)) == 35 and L.added_evals(make_run("bbar", S=4375)) == 34
    assert L.added_evals(make_run("q", S=4450)) == 27  # 35 multiples of 125 less the 8 at 500, 1000, ..., 4000
    for cond in ("x1", "big2", "big4"):  # 5-1: their own points hold every multiple of 125
        assert L.added_evals(make_run(cond, S=4450)) == 0


@pytest.mark.parametrize("B", sorted(F.STAGE2_BATCH.values()) + [262144, 65536 * 7])
@pytest.mark.parametrize("K", [1, 124, 125, 126, 500, 813, 3250, 4450, 9025])
def test_4_stage2_added_evals_against_eval_steps(B, K):
    import track3_sweep_common as S  # the copy's own points (this test may import torch)
    own = set(S.eval_steps(B, K, 65_536_000))
    assert L.stage2_added_evals(B, K) == [s for s in range(125, K, 125) if s not in own]


# ----------------------------------------------------------------------------- 5. check-compare (sec. 5-3)

def compared(ctx):
    return json.loads((ctx.jd / "short_check.json").read_text())


@pytest.mark.parametrize("run, kw, added", [
    (make_run("adapt"), {}, True),
    (make_run("ramp"), dict(rows=s3_rows(150, reads={124: 65_472_000, 125: 66_000_000})), False),
    (make_run("q"), {}, True),
    (make_run("x1"), {}, None),
    (make_run("bbar"), {}, True),
    (make_run("bbar"), dict(partner_evals=[0, 125]), False),
    (make_run("adapt", k=25), {}, True),
], ids=["adapt-plain", "ramp-plain-own-125", "q", "x1-N25", "bbar-eval_off", "bbar-own-125", "adapt-shift"])
def test_5_pass(tmp_path, capsys, run, kw, added):
    ctx = Ctx(tmp_path, run)
    ctx.start(capsys)
    write_checks(ctx, **kw)
    code, out, err = ctx.compare(capsys)
    assert code == 0, (out, err)
    assert out == f"short check pass N {ctx.N} partner {ctx.partner} reasons none\n"
    sc = compared(ctx)
    assert sc["verdict"] == "pass" and sc["reasons"] == [] and sc["added_eval_125"] is added
    assert (sc["steps"], sc["partner"], sc["run_id"]) == (ctx.N, ctx.partner, ctx.rid)
    lc, pc = sc["runs"]["check_launch"], sc["runs"]["check_partner"]
    assert (lc["status"], lc["stop_step"], lc["torchrun_exit"], lc["state_sha256"]) == ("stopped_at", ctx.N, 0, H1)
    assert (pc["status"], pc["stop_step"], pc["torchrun_exit"], pc["state_sha256"]) == ("stopped_at", ctx.N, 0, H1)
    assert lc["eval_steps"] == ([0, 125] if ctx.N == 150 else [0])
    if ctx.partner == "eval_off":
        assert pc["init_weights_sha256"] == W1 and pc["eval_steps"] == kw.get("partner_evals", [0])
    if run["cond"] in ("adapt", "ramp") and ctx.partner == "plain":
        assert sc["read_124"] == (65_472_000 if kw else 124 * 131072)
    assert ctx.rec["short_check"] == sc  # the same content in the ledger
    assert ctx.rec["status"] == "running" and ctx.rec["phase"] == "short_check"


@pytest.mark.parametrize("run, kw, reason", [
    (make_run("adapt"), dict(partner_state=H2), "1 state_sha256.all differs"),
    (make_run("bbar"), dict(partner_state=H2), "1 state_sha256.all differs"),
    (make_run("bbar"), dict(partner_init=W2), "2 init_weights_sha256 differs"),
    (make_run("q"), dict(launch_evals=[0]), "3 check_launch has no eval at step 125"),
    (make_run("bbar"), dict(launch_evals=[0, 100], partner_evals=[0, 100]), "3 check_launch has no eval at step 125"),
    (make_run("replay"), dict(partner_evals=[0, 100]),
     "4 an eval step of check_partner below N is not one of check_launch's"),
], ids=["state-plain", "state-eval_off", "init", "no-125-plain", "no-125-eval_off", "partner-point"])
def test_5_mismatch(tmp_path, capsys, run, kw, reason):
    ctx = Ctx(tmp_path, run)
    ctx.start(capsys)
    write_checks(ctx, **kw)
    code, out, err = ctx.compare(capsys)
    assert code == 1, err
    sc = compared(ctx)
    assert sc["verdict"] == "short_check_mismatch" and reason in sc["reasons"]
    assert out.startswith(f"short check short_check_mismatch N {ctx.N} partner {ctx.partner} reasons ")
    assert ctx.rec["short_check"] == sc


@pytest.mark.parametrize("run, kw, exits, reason", [
    (make_run("adapt"), dict(launch=False), (0, 0), "check_launch has no figc_launch.json"),
    (make_run("adapt"), {}, (1, 0), "check_launch torchrun exit 1"),
    (make_run("bbar"), {}, (0, 3), "check_partner torchrun exit 3"),
    (make_run("x1"), dict(stop=20), (0, 0), "check_launch stopped at step 20, not 25"),
    (make_run("x1"), dict(launch=False, partner=False), (1, None), "check_partner was not run"),
    (make_run("adapt"), dict(rows=s3_rows(124)), (0, 0), "check_launch s3_steps.jsonl has no row of step 124 or 125"),
    (make_run("x1"), dict(partner=False), (0, 0), "check_partner has no figc_plain.json"),
], ids=["no-record", "launch-exit", "partner-exit", "stop-step", "partner-not-run", "no-rows", "no-plain-record"])
def test_5_error(tmp_path, capsys, run, kw, exits, reason):
    ctx = Ctx(tmp_path, run)
    ctx.start(capsys)
    write_checks(ctx, **kw)
    code, out, err = ctx.compare(capsys, *exits)
    assert code == 2, err
    sc = compared(ctx)
    assert sc["verdict"] == "short_check_error" and reason in sc["reasons"], sc["reasons"]
    assert ctx.rec["short_check"] == sc


def test_5_error_on_status_and_state(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    write_checks(ctx)
    rec = json.loads((ctx.jd / "check_launch" / "figc_launch.json").read_text())
    rec.update(status="error", state_sha256=None)
    write_json(ctx.jd / "check_launch" / "figc_launch.json", rec)
    code, _, _ = ctx.compare(capsys)
    sc = compared(ctx)
    assert code == 2 and "check_launch status error, not stopped_at" in sc["reasons"]
    assert "check_launch has no state_sha256" in sc["reasons"]


def test_5_check_compare_runs_once(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    write_checks(ctx)
    assert ctx.compare(capsys)[0] == 0
    before = (ctx.jd / "short_check.json").read_bytes()
    code, _, err = ctx.compare(capsys)
    assert code == 2 and "has a short check already" in err
    assert (ctx.jd / "short_check.json").read_bytes() == before


# ----------------------------------------------------------------------------- 6. the ledger (sec. 8)

def test_6_run_start_fields(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("bbar", seed=809, k=25))
    out = ctx.start(capsys)
    assert out == f"ledger {ctx.rid} status running phase short_check ({ctx.ledger / (ctx.rid + '.json')})\n"
    rec = ctx.rec
    for k in TL.REQUIRED_AT_START:
        assert rec[k] is not None, k
    TL.check_required(rec)
    t = ctx.d["time"]
    assert rec["protocol_revision"] == COMMIT and rec["role"] == rec["job_type"] == "step8_figc_bbar_shift"
    assert rec["method"] == "muonh_figc" and rec["horizon_ot"] == f"figc_T{T}"
    assert rec["global_sequences"] == 382907 // 1024 and rec["tokens_per_update"] == 382907
    assert rec["seed_role"] == "shift" and rec["planned_tokens"] == T and rec["gpu_count"] == 1
    assert rec["estimated_gpu_hours"] == round((t["e_chk_s"] + t["e_run_s"]) / 3600, 3)
    assert rec["hard_gpu_hour_cap"] == round(t["limit_s"] / 3600, 3)
    assert rec["data_manifest_hash"] == sha256(ctx.manifest) and rec["experiment"] == "exp03"
    code = rec["code_sha256"]
    assert sorted(code) == sorted(["track3_figc_ledger.py", "track3_figc_launch.py", "track3_figc_common.py",
                                   "track3_figc_plain.py", "track3_sweep37_adapt.py", "track3_sweep37_tuned.py",
                                   "track3_muonh_s3.py", "track3_sweep_common.py", "track3_sweep37_cbs.py",
                                   "track3_muonh_hparams.py", "track3_muonh_composite.py", "todo14_anvil_run.sbatch"])
    assert code["todo14_anvil_run.sbatch"] == sha256(REPO / JOB_REL)
    lines = "\n".join(f"{n} {code[n]}" for n in sorted(code))
    assert rec["optimizer_config_hash"] == rec["lr_schedule_hash"] == hashlib.sha256(lines.encode()).hexdigest()
    assert (rec["todo"], rec["stage"], rec["cond"], rec["start_shard"], rec["steps"]) == ("todo14", "step8", "bbar",
                                                                                         25, 4450)
    assert rec["bbar"] == F.bbar_values(T, 4450) and rec["plan_path"] is None
    assert (rec["unit"], rec["job_name"], rec["job_id"]) == (ctx.unit, ctx.job_name, JOB_ID)
    assert (rec["wandb_group"], rec["wandb_run_name"], rec["wandb_status"]) == ("exp03-step8-figc", ctx.rid,
                                                                              "deferred")
    assert (rec["job_file"], rec["job_file_sha256"]) == (str(ctx.job_path), ctx.job_sha)
    for name in ("run", "check_launch", "check_partner"):
        key = "run_file" if name == "run" else f"{name}_file"
        assert rec[key] == str(ctx.jd / f"{name}.json")
        assert rec["run_file_sha256" if name == "run" else f"{name}_sha256"] == sha256(ctx.jd / f"{name}.json")
    assert rec["time"] == t and rec["job_start_epoch"] == 1800000000 and rec["software"] == {"torch": "2.14.0+cu130"}
    assert rec["pip_freeze_sha256"] == sha256(ctx.jd / "pip_freeze.txt")
    assert (rec["status"], rec["phase"], rec["failure_reason"], rec["failure_class"], rec["invalid"],
            rec["invalid_reason"], rec["marks"]) == ("running", "short_check", None, None, False, None, [])
    assert not any("loss" in k for k in keys(rec))


def test_6_plan_values_and_stage2_fields(tmp_path, capsys):
    a = Ctx(tmp_path / "a", make_run("adapt", seed=503))
    a.start(capsys)
    assert (a.rec["plan_path"], a.rec["plan_key"], a.rec["seed_role"]) == (PLAN, F.ADAPT_PLAN_KEY, "added")
    assert a.rec["steps"] is None and a.rec["tokens_per_update"] == 131072 and a.rec["bbar"] is None
    x = Ctx(tmp_path / "x", make_run("big2", seed=307))
    x.start(capsys)
    assert x.rec["horizon_ot"] == "figc_K9025" and x.rec["planned_tokens"] == 9025 * 1048576
    assert x.rec["global_sequences"] == 1024 and x.rec["seed_role"] == "main"


def test_6_run_start_refusals(tmp_path, capsys):
    ctx = Ctx(tmp_path / "a", make_run("x1"))
    ctx.start(capsys)
    before = (ctx.ledger / f"{ctx.rid}.json").read_bytes()
    code, _, err = lg(capsys, *ctx.start_args())
    assert code == 1 and "exists; nothing is written" in err
    assert (ctx.ledger / f"{ctx.rid}.json").read_bytes() == before
    c2 = Ctx(tmp_path / "b", make_run("x1"))
    assert c2.make(capsys)[0] == 0
    c2.closed.mkdir(parents=True)
    (c2.closed / f"{c2.rid}.json").write_text("{}\n")
    code, _, err = lg(capsys, *c2.start_args())
    assert code == 1 and "closed record" in err and not (c2.ledger / f"{c2.rid}.json").exists()
    c3 = Ctx(tmp_path / "c", make_run("x1", seed=212))  # E8: a seed of no role
    assert c3.make(capsys)[0] == 0
    code, _, err = lg(capsys, *c3.start_args())
    assert code == 1 and "run.seed: 212 is none of" in err and not (c3.ledger / f"{c3.rid}.json").exists()


def test_6_retry_of(tmp_path, capsys):
    old = f"exp03-step8-figc_x1_mu0929_s211_B524288_K4450_j{JOB_ID}"
    ctx = Ctx(tmp_path, make_run("x1"), rerun=1, retry_of=old, retry_reason="our_setting", job_id="5002")
    ctx.start(capsys)
    assert (ctx.rec["rerun"], ctx.rec["retry_of"], ctx.rec["retry_reason"]) == (1, old, "our_setting")
    assert ctx.rec["unit"] == "x1-mu0929-s211-r1" and ctx.rid == f"exp03-step8-figc_x1_mu0929_s211_B524288_K4450_j5002"


def finish_ok(ctx, capsys, *extra, code=None):
    c, out, err = ctx.finish(capsys, *extra)
    if code is not None:
        assert c == code, (out, err)
    no_marks(out, err)
    return c, out, err


# (cond, write_production kwargs, torchrun exit) -> status, failure_reason (8-3, with revision 1)
STATUS_ROWS = [
    ("bbar", {}, 0, "complete", None),
    ("x1", {}, 0, "complete", None),
    ("adapt", dict(n_rows=1210), 0, "complete", None),
    ("ramp", {}, 0, "complete", None),
    ("ramp", dict(n_rows=4453), 0, "complete", None),  # revision 1: 3 steps more than S_A is not a failure
    ("ramp", dict(n_rows=4448), 0, "complete", None),
    ("ramp", dict(n_rows=4450, train_steps=4451), 0, "failed", "record_mismatch"),
    ("adapt", dict(n_rows=1200, train_steps=1199), 0, "failed", "record_mismatch"),
    ("bbar", dict(status="nonfinite", exit_code=3, nonfinite_step=777), 3, "diverged", None),
    ("x1", dict(status="mismatch", exit_code=4, mismatch=dict(step=5)), 4, "failed", "mismatch"),
    ("x1", dict(status="copy_exit", exit_code=7, copy_exit=dict(code=7)), 7, "failed", "copy_exit"),
    ("adapt", dict(status="error", exit_code=1, error="RuntimeError"), 1, "failed", "error"),
    ("x1", dict(launch=False), 2, "failed", "refused"),
    ("x1", dict(launch=False), 1, "failed", "no_record"),
    ("bbar", dict(n_rows=4449), 0, "failed", "steps_differ"),
    ("x1", dict(last_eval=4449), 0, "failed", "steps_differ"),
    ("x1", dict(summary=False), 0, "failed", "record_mismatch"),  # finished by the launcher, no summary.json (sec. 14)
    ("x1", dict(finished=False), 0, "failed", "record_mismatch"),
    ("replay", dict(n_rows=1750), 0, "complete", None),
]


@pytest.mark.parametrize("cond, kw, texit, status, reason", STATUS_ROWS,
                         ids=[f"{r[0]}-{r[3]}-{r[4]}-{i}" for i, r in enumerate(STATUS_ROWS)])
def test_6_status_of_a_production(tmp_path, capsys, cond, kw, texit, status, reason):
    ctx = Ctx(tmp_path, make_run(cond))
    to_production(ctx, capsys)
    assert ctx.rec["phase"] == "production" and ctx.rec["remaining_before_production_s"] == 99999
    write_production(ctx, **kw)
    code, out, err = finish_ok(ctx, capsys, "--torchrun-exit", texit)
    rec = ctx.rec
    assert (rec["status"], rec["failure_reason"]) == (status, reason), (out, err)
    assert code == (0 if status in ("complete", "diverged") else 1)
    assert out.startswith(f"ledger {ctx.rid} status {status} failure_reason {reason or 'none'}")
    assert rec["torchrun_exit"] == texit and rec["closed_written"] is True
    assert rec["closed_path"] == str(ctx.closed / f"{ctx.rid}.json") and Path(rec["closed_path"]).is_file()
    if status == "diverged":
        assert rec["nonfinite_step"] == 777 and "nonfinite_step 777" in out
    if cond == "ramp" and reason is None:
        assert rec["steps_done"] == kw.get("n_rows", 4450)
        assert rec["steps_minus_target"] == kw.get("n_rows", 4450) - 4450
    elif cond != "ramp":
        assert rec["steps_minus_target"] is None
    if status == "complete":
        n = rec["steps_done"]
        assert rec["tokens_read"] == n * (131072 if ctx.stage3 else ctx.run["batch_tokens"])
        assert rec["n_evals"] == 3 and rec["launch_status"] == "finished" and rec["init_weights_sha256"] == W1
        if ctx.stage3:
            assert set(rec["copy_open"]) == {"hparams", "summary", "s3_summary"}
            assert rec["copy_open"]["summary"]["evals_all_finite"] is True
            assert "estimates" not in rec["copy_open"]["s3_summary"] and "theta" not in rec["copy_open"]["hparams"]
        else:
            assert set(rec["copy_open"]) == set(L.S2_OPEN) | {"evals_all_finite"}
    assert not any("loss" in k for k in keys(rec))
    no_marks(json.dumps(rec))


def test_6_ramp_t0_reaches_the_status(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("ramp"))
    to_production(ctx, capsys)
    write_production(ctx, n_rows=4452)
    finish_ok(ctx, capsys, "--torchrun-exit", 0, code=0)
    rows = L.status_rows(ctx.ledger, ctx.jobs, "", "")["rows"]
    assert rows[0]["t0"] == T0 and rows[0]["S_A"] == 4450 and ctx.rec["steps_minus_target"] == 2


@pytest.mark.parametrize("phase", ["short_check", "production"])
def test_6_usr1(tmp_path, capsys, phase):
    ctx = Ctx(tmp_path, make_run("adapt"))
    if phase == "production":
        to_production(ctx, capsys)
        write_production(ctx, status="running", exit_code=None)
    else:
        ctx.start(capsys)
    code, out, _ = finish_ok(ctx, capsys, "--usr1", "--torchrun-exit", 143, code=1)
    rec = ctx.rec
    assert (rec["status"], rec["failure_reason"], rec["phase"], rec["torchrun_exit"]) == ("stopped_cap", "time_limit",
                                                                                          phase, 143)
    assert rec["closed_written"] is (phase == "production")
    assert (ctx.closed / f"{ctx.rid}.json").exists() is (phase == "production")


@pytest.mark.parametrize("kw, reason", [(dict(partner_state=H2), "short_check_mismatch"),
                                        (dict(partner=False), "short_check_error"),
                                        (None, "short_check_error")])
def test_6_reason_short_check(tmp_path, capsys, kw, reason):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    if kw is not None:  # None: check-compare never wrote short_check.json
        write_checks(ctx, **kw)
        assert ctx.compare(capsys)[0] in (1, 2)
    finish_ok(ctx, capsys, "--reason", "short_check", code=1)
    assert (ctx.rec["status"], ctx.rec["failure_reason"]) == ("failed", reason)
    assert not ctx.closed.exists()  # no production, no closed record


@pytest.mark.parametrize("why", ["time_left", "job_error"])
def test_6_reason_time_left_and_job_error(tmp_path, capsys, why):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    finish_ok(ctx, capsys, "--reason", why, code=1)
    assert (ctx.rec["status"], ctx.rec["failure_reason"], ctx.rec["phase"]) == ("failed", why, "short_check")


def test_6_job_error_in_the_production_writes_the_closed_record(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("x1"))
    to_production(ctx, capsys)
    write_production(ctx, status="running", exit_code=None)
    finish_ok(ctx, capsys, "--reason", "job_error", code=1)
    assert (ctx.rec["status"], ctx.rec["failure_reason"], ctx.rec["closed_written"]) == ("failed", "job_error", True)


FAKE_SQUEUE_INVALID = """#!/bin/sh
echo "slurm_load_jobs error: Invalid job id specified" >&2
exit 1
"""
FAKE_SQUEUE_BROKEN = """#!/bin/sh
echo "slurm_load_jobs error: Unable to contact slurm controller" >&2
exit 1
"""


LISTED = f"{JOB_ID} exp03-todo14-x1-mu0929-s211 RUNNING"


@pytest.mark.parametrize("squeue, queue, ok", [(T2.FAKE_SQUEUE, "", True), (T2.FAKE_SQUEUE, LISTED, False),
                                                (T2.FAKE_SQUEUE, "5009 exp03-todo14-other RUNNING", True),
                                                (FAKE_SQUEUE_INVALID, "", True), (FAKE_SQUEUE_BROKEN, "", False)],
                         ids=["empty", "listed", "another", "invalid-id", "broken"])
def test_6_lost(tmp_path, capsys, monkeypatch, squeue, queue, ok):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "squeue").write_text(squeue)
    (bin_ / "squeue").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_QUEUE", queue)
    before = (ctx.ledger / f"{ctx.rid}.json").read_bytes()
    code, out, err = lg(capsys, "run-finish", "--ledger-dir", ctx.ledger, "--run-id", ctx.rid, "--lost")
    assert code == 1
    if ok:
        assert (ctx.rec["status"], ctx.rec["failure_reason"]) == ("failed", "lost")
        assert out == f"ledger {ctx.rid} status failed failure_reason lost\n"
    else:
        assert (ctx.ledger / f"{ctx.rid}.json").read_bytes() == before
        assert "nothing is changed" in err or "cannot be told" in err
        assert ctx.rec["status"] == "running"


def test_6_second_run_finish_changes_nothing(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("x1"))
    to_production(ctx, capsys)
    write_production(ctx)
    finish_ok(ctx, capsys, "--torchrun-exit", 0, code=0)
    before = (ctx.ledger / f"{ctx.rid}.json").read_bytes()
    closed = (ctx.closed / f"{ctx.rid}.json").read_bytes()
    for extra in (("--torchrun-exit", 1), ("--usr1",), ("--reason", "job_error")):
        code, _, err = ctx.finish(capsys, *extra)
        assert code == 1 and "not running; nothing is changed" in err
    assert (ctx.ledger / f"{ctx.rid}.json").read_bytes() == before
    assert (ctx.closed / f"{ctx.rid}.json").read_bytes() == closed


def test_6_run_phase_needs_a_passed_short_check(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    code, _, err = ctx.phase(capsys)
    assert code == 1 and "the short check has not passed" in err and ctx.rec["phase"] == "short_check"
    write_checks(ctx, partner_state=H2)
    assert ctx.compare(capsys)[0] == 1
    code, _, err = ctx.phase(capsys)
    assert code == 1 and ctx.rec["phase"] == "short_check"


def test_6_run_mark(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    code, _, err = lg(capsys, "run-mark", "--ledger-dir", ctx.ledger, "--run-id", ctx.rid, "--failure-class",
                      "infrastructure")
    assert code == 1 and "is for a failed or stopped_cap ledger, not running" in err and ctx.rec["marks"] == []
    finish_ok(ctx, capsys, "--reason", "job_error", code=1)
    before = {k: v for k, v in ctx.rec.items() if k not in ("failure_class", "marks", "invalid", "invalid_reason")}
    code, out, _ = lg(capsys, "run-mark", "--ledger-dir", ctx.ledger, "--run-id", ctx.rid, "--failure-class",
                      "infrastructure")
    assert code == 0 and out == f"ledger {ctx.rid} marked failure_class infrastructure\n"
    code, _, _ = lg(capsys, "run-mark", "--ledger-dir", ctx.ledger, "--run-id", ctx.rid, "--invalid",
                    "--invalid-reason", "node fault")
    assert code == 0
    rec = ctx.rec
    assert (rec["failure_class"], rec["invalid"], rec["invalid_reason"]) == ("infrastructure", True, "node fault")
    assert [set(m) for m in rec["marks"]] == [{"time", "failure_class"}, {"time", "invalid", "invalid_reason"}]
    assert {k: v for k, v in rec.items() if k in before} == before  # nothing else changed
    code, _, err = lg(capsys, "run-mark", "--ledger-dir", ctx.ledger, "--run-id", ctx.rid, "--invalid")
    assert code == 1 and "must say why" in err


# ----------------------------------------------------------------------------- 7. what is closed (sec. 9)

def test_7_closed_record_and_markers(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("adapt"))
    outs = [ctx.start(capsys)]
    write_checks(ctx)
    for d in ("check_launch", "check_partner"):  # the check runs' closed files too
        closed_files(ctx.jd / d)
    code, out, err = ctx.compare(capsys)
    outs += [out, err]
    code, out, err = ctx.phase(capsys)
    outs += [out, err]
    write_production(ctx, n_rows=1300)
    code, out, err = ctx.finish(capsys, "--torchrun-exit", 0)
    outs += [out, err]
    assert code == 0, err
    code, out, err = lg(capsys, "status", "--ledger-dir", ctx.ledger, "--jobs-dir", ctx.jobs, "--queue-file",
                        ctx.manifest, "--sacct-file", ctx.manifest, "--json", tmp_path / "status.json")
    outs += [out, err]
    no_marks(*outs, (ctx.ledger / f"{ctx.rid}.json").read_text(), (ctx.jd / "short_check.json").read_text(),
             (tmp_path / "status.json").read_text())
    for p in list(ctx.jd.glob("*.json")) + [ctx.jd / n / f for n in ("run", "check_launch", "check_partner")
                                            for f in ("figc_launch.json", "figc_evals.json", "figc_plain.json")]:
        if p.exists():
            no_marks(p.read_text())
    path = ctx.closed / f"{ctx.rid}.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(ctx.closed.stat().st_mode) == 0o700
    closed = json.loads(path.read_text())
    assert closed["schema"] == "figc-closed-record/1" and closed["run_id"] == ctx.rid
    assert closed["final_val_loss"] == VAL_MARK
    listed = {Path(f["path"]).relative_to(ctx.jd).as_posix(): f["sha256"] for f in closed["files"]}
    want = {f"{d}/{rel}" for d in ("run", "check_launch", "check_partner")
            for rel in ("sweep/metrics.jsonl", "sweep/s3_alg1.jsonl", "figc_closed.json", "console.txt", "logs/x.txt",
                        "inductor_cache/k.py")}
    want |= {"run/sweep/summary.json", "run/sweep/hparams.json", f"run/sweep/{S3.SUMMARY_FILE}"}
    assert set(listed) == want
    assert all(listed[r] == sha256(ctx.jd / r) for r in listed)
    assert ctx.rec["closed_path"] == str(path) and "closed_sha256" not in ctx.rec
    before = path.read_bytes()
    with pytest.raises(FileExistsError):  # a second time stops, nothing overwritten
        L._write_closed_record(ctx.closed, ctx.rid, 1.0, [])
    assert path.read_bytes() == before


def test_7_a_loss_key_in_a_copied_field_stops_before_anything_is_written(tmp_path, capsys):
    ctx = Ctx(tmp_path, make_run("ramp"))
    to_production(ctx, capsys)
    write_production(ctx)
    hp = ctx.jd / "run" / "sweep" / "hparams.json"
    write_json(hp, dict(json.loads(hp.read_text()), groups=[dict(name="g", val_loss=VAL_MARK)]))
    before = (ctx.ledger / f"{ctx.rid}.json").read_bytes()
    code, out, err = ctx.finish(capsys, "--torchrun-exit", 0)
    assert code == 1 and "loss" in err
    no_marks(out, err)
    assert (ctx.ledger / f"{ctx.rid}.json").read_bytes() == before and not (ctx.closed / f"{ctx.rid}.json").exists()


# ----------------------------------------------------------------------------- 8. the status tool (sec. 7-9)

class Guard:
    def __init__(self, roots):
        self.roots, self.on, self.opened = [Path(r).resolve() for r in roots], False, []

    def note(self, file):
        if self.on and isinstance(file, (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(file)).resolve()
            if any(p == r or r in p.parents for r in self.roots):
                self.opened.append(str(p))


@pytest.fixture
def guard(monkeypatch):
    """guard(roots): from .on, every open of a file under a root is listed (open, io.open, os.open and Path's
    read_text and read_bytes)."""
    made = []

    def make(roots):
        g = Guard(roots)

        def wrap(orig):
            def f(file, *a, **k):
                g.note(file)
                return orig(file, *a, **k)
            return f

        monkeypatch.setattr(builtins, "open", wrap(builtins.open))
        monkeypatch.setattr(io, "open", wrap(io.open))
        monkeypatch.setattr(os, "open", wrap(os.open))
        for name in ("read_text", "read_bytes"):
            orig = getattr(Path, name)

            def p(self, *a, _orig=orig, **k):
                g.note(self)
                return _orig(self, *a, **k)
            monkeypatch.setattr(Path, name, p)
        made.append(g)
        return g
    return make


def test_8_status(tmp_path, capsys, guard):
    done = Ctx(tmp_path, make_run("x1", seed=307), job_id="5001")
    to_production(done, capsys)
    write_production(done)
    assert done.finish(capsys, "--torchrun-exit", 0)[0] == 0
    run_q = Ctx(tmp_path, make_run("adapt", seed=211), job_id="5002")  # running, in squeue
    to_production(run_q, capsys)
    stale = Ctx(tmp_path, make_run("bbar", seed=809, k=25), job_id="5003")  # running, not in squeue
    stale.start(capsys)
    bad = Ctx(tmp_path, make_run("q", seed=419), job_id="5004")
    bad.start(capsys)
    write_checks(bad, partner_state=H2)
    bad.compare(capsys)
    bad.finish(capsys, "--reason", "short_check")
    lg(capsys, "run-mark", "--ledger-dir", bad.ledger, "--run-id", bad.rid, "--failure-class", "our_setting",
       "--invalid", "--invalid-reason", "wrong env")
    waiting = job_obj(make_run("big4", seed=211))  # submitted, pending, no ledger yet
    write_job(done.jobs, waiting)
    (done.jobs / "notes.json").write_text("[]\n")
    write_json(done.ledger / "exp03-step5-muonh-s3_x_j1.json", dict(experiment="exp03", todo="todo9"))
    write_json(done.ledger / "exp03-step8-figc_other_j9.json", dict(experiment="exp03", todo="todo13", stage="step8"))
    queue = tmp_path / "queue.txt"
    queue.write_text("5002 exp03-todo14-adapt-mu0929-s211 RUNNING 1:00:00 3:30:00\n"
                     "5005 exp03-todo14-big4-mu0929-s211 PENDING 0:00 9:00:00\n"
                     "6000 exp03-todo9-s3-b01 RUNNING 2:00:00 10:00:00\n")
    sacct = tmp_path / "sacct.txt"
    sacct.write_text("5001|exp03-todo14-x1-mu0975-s307|COMPLETED|0:0|02:00:00|s|e\n"
                     "5002|exp03-todo14-adapt-mu0929-s211|RUNNING|0:0|01:00:00|s|Unknown\n"
                     "5003|exp03-todo14-bbar-mu0929-s809-k25|FAILED|1:0|00:30:00|s|e\n"
                     "5004|exp03-todo14-q-mu0929-s419|COMPLETED|1:0|00:15:00|s|e\n"
                     "6000|exp03-todo9-s3-b01|RUNNING|0:0|02:00:00|s|Unknown\n")
    capsys.readouterr()
    g = guard([done.jd, run_q.jd, stale.jd, bad.jd, done.closed])
    g.on = True
    code, out, err = lg(capsys, "status", "--ledger-dir", done.ledger, "--jobs-dir", done.jobs, "--queue-file", queue,
                        "--sacct-file", sacct, "--json", tmp_path / "status.json")
    g.on = False
    assert code == 0, err
    assert g.opened == []  # no job dir, no closed record
    st = json.loads((tmp_path / "status.json").read_text())
    rows = {r["unit"]: r for r in st["rows"]}
    assert set(rows) == {done.unit, run_q.unit, stale.unit, bad.unit}
    r = rows[done.unit]
    assert (r["status"], r["phase"], r["slurm_state"], r["elapsed_s"], r["gpu_hours"], r["S_A"], r["short_check"]) \
        == ("complete", "production", "COMPLETED", 7200, 2.0, 4450, "pass")
    r = rows[run_q.unit]
    assert (r["status"], r["slurm_state"], r["S_A"], r["job_id"]) == ("running", "RUNNING", None, "5002")
    r = rows[stale.unit]
    assert (r["bbar_int"], r["start_shard"], r["slurm_state"]) == (382907, 25, "FAILED")
    r = rows[bad.unit]
    assert (r["status"], r["failure_reason"], r["failure_class"], r["invalid"], r["short_check"]) == \
        ("failed", "short_check_mismatch", "our_setting", True, "short_check_mismatch")
    s = st["summary"]
    assert s["counts"] == dict(running=2, complete=1, diverged=0, stopped_cap=0, failed=1) and s["runs"] == 4
    assert s["gpu_hours"] == round((7200 + 3600 + 1800 + 900) / 3600, 3) and s["sacct_jobs"] == 4
    assert s["queue_time_limit_hours"] == 12.5 and s["queue_jobs"] == 2
    assert s["stale"] == [stale.rid] and s["submitted_without_ledger"] == [waiting["unit"]]
    assert s["unreadable_job_files"] == ["notes.json"]
    lines = out.splitlines()
    assert sum(x.startswith("run ") for x in lines) == 4 and any(x.startswith("summary stale " + stale.rid)
                                                                 for x in lines)
    assert f"run {done.unit} {done.rid} cond x1 mu 0929 seed 307 shift 0 job 5001 slurm COMPLETED status complete" \
        in out
    no_marks(out, err, (tmp_path / "status.json").read_text())
    assert L.status_rows(done.ledger, done.jobs, queue.read_text(), sacct.read_text()) == st
    code, _, err = lg(capsys, "status", "--ledger-dir", done.ledger, "--jobs-dir", done.jobs, "--queue-file", queue,
                      "--sacct-file", sacct, "--json", tmp_path / "status.json")
    assert code == 1  # --json writes a new file only


FAKE_SACCT = """#!/bin/sh
printf '%s\\n' "$@" > "$FAKE_SACCT_ARGS"
echo "5001|exp03-todo14-x1-mu0929-s211|COMPLETED|0:0|01:00:00|s|e"
"""


def test_8_status_asks_sacct_as_7_9_says(tmp_path, capsys, monkeypatch):
    ctx = Ctx(tmp_path, make_run("x1"))
    ctx.start(capsys)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "sacct").write_text(FAKE_SACCT)
    (bin_ / "sacct").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SACCT_ARGS", str(tmp_path / "sacct_args.txt"))
    queue = tmp_path / "queue.txt"
    queue.write_text("")
    code, out, err = lg(capsys, "status", "--ledger-dir", ctx.ledger, "--jobs-dir", ctx.jobs, "--queue-file", queue)
    assert code == 0, err
    # revision 2: from 2026-12-06 (without -S sacct returns only the jobs since midnight), JobName%100
    assert (tmp_path / "sacct_args.txt").read_text().splitlines() == [
        "-X", "-n", "-P", "-S", "2026-12-06T00:00:00", "-o", "JobID,JobName%100,State,ExitCode,Elapsed,Start,End"]
    assert "summary gpu_hours 1.0 (sacct elapsed x 1 GPU, 1 Figure C jobs)" in out
    assert f"job {JOB_ID} slurm COMPLETED status running" in out


def test_8_slurm_times():
    assert [L.slurm_seconds(x) for x in ("1:00", "2:30:00", "1-02:00:00", "UNLIMITED", "")] == [60, 9000, 93600,
                                                                                               None, None]


# ----------------------------------------------------------------------------- 9. no W&B, no torch

def test_9_no_wandb_word_and_no_torch_import():
    for rel in ("scripts/track3_figc_ledger.py", JOB_REL):
        assert re.search(r"\bwandb\b", (REPO / rel).read_text(), re.IGNORECASE) is None, rel
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import track3_figc_ledger; "
            "print(json.dumps(sorted(m for m in ('torch', 'track3_sweep_common', 'wandb') if m in sys.modules)))")
    res = subprocess.run([sys.executable, "-c", code, str(REPO / "scripts")], capture_output=True, text=True,
                         check=True)
    assert json.loads(res.stdout) == []


# ----------------------------------------------------------------------------- 10. the job (sec. 11)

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


def test_10_header_and_block_are_stage_3s():
    mine, s3 = block_values(REPO / JOB_REL), block_values(REPO / S3_JOB_REL)
    assert {k: v for k, v in mine.items() if k != "WANT_FREE_GB"} == s3 and mine["WANT_FREE_GB"] == "20"
    sb = lambda p: [x for x in (REPO / p).read_text().splitlines() if x.startswith("#SBATCH")]  # noqa: E731
    assert sb(JOB_REL) == sb(S3_JOB_REL)
    assert subprocess.run(["/bin/bash", "-n", str(REPO / JOB_REL)]).returncode == 0
    assert TE.terminal_size_uses((REPO / JOB_REL).read_text()) == []


# The torchrun stand-in: writes the records the launcher or plain would leave in its run dir (cwd), prints a marker
# line (into console.txt), logs what it got; FAKE_FAIL=<stage> exits 1 with no record, FAKE_STATE_DIFF makes the
# partner's state differ, FAKE_PROD=<status> the production's end, FAKE_USR1=<stage> sends USR1 to the job and waits
# for SIGTERM, FAKE_DATE_MARK is made after check_partner
FAKE_TORCHRUN = r'''#!PYTHON
import json, os, signal, sys, time
from pathlib import Path
args = sys.argv[1:]
i = args.index("--run-file")
tool, rf = Path(args[i - 1]).name, Path(args[i + 1])
stage = {"check_launch.json": "check_launch", "check_partner.json": "check_partner", "run.json": "production"}[rf.name]
with open(os.environ["FAKE_TORCHRUN_LOG"], "a") as f:
    f.write(json.dumps(dict(stage=stage, tool=tool, cwd=os.getcwd(), argv=args,
                            env={k: v for k, v in os.environ.items() if k.startswith(("CUBLAS", "TORCHINDUCTOR",
                                 "TRITON", "SWEEP", "MUONH", "PROBE", "CMP"))})) + "\n")
print(f"TORCHRUN-OUTPUT {stage} val_loss:3.14159265 estimate 2.71828182", flush=True)
if os.environ.get("FAKE_FAIL") == stage:
    sys.exit(1)
d = json.loads(rf.read_text())
cwd = Path.cwd()
def put(name, obj):
    (cwd / name).parent.mkdir(parents=True, exist_ok=True)
    (cwd / name).write_text(json.dumps(obj) + "\n")
def rows(n, b):
    (cwd / "sweep").mkdir(exist_ok=True)
    (cwd / "sweep" / "s3_steps.jsonl").write_text("".join(json.dumps(dict(step=s, read=s * b, B_sched=b, B_actual=b))
                                                          + "\n" for s in range(n)))
state = "b2" * 32 if (os.environ.get("FAKE_STATE_DIFF") and stage == "check_partner") else "a1" * 32
base = dict(schema="figc-launch/1", exit_code=0, stop_step=None, nonfinite_step=None, mismatch=None, copy_exit=None,
            error=None, init_weights_sha256="c3" * 32, start_time="s", end_time="e")
if os.environ.get("FAKE_USR1") == stage:
    put("figc_launch.json", dict(base, status="running", exit_code=None))
    os.kill(os.getppid(), signal.SIGUSR1)
    time.sleep(60)
    sys.exit(0)
if tool == "track3_figc_plain.py":
    put("figc_plain.json", dict(schema="figc-plain/1", status="stopped_at", stop_step=d["stop_at"], exit_code=0,
                                state_sha256=dict(all=state), start_time="s", end_time="e"))
elif d["purpose"] == "check":
    N = d["check"]["stop_at"]
    put("figc_launch.json", dict(base, status="stopped_at", stop_step=N, state_sha256=dict(all=state)))
    evals = [0] if "eval" in d["check"]["patches_off"] else [0] + ([125] if N > 125 else [])
    put("figc_evals.json", dict(eval_steps=evals, n=len(evals)))
    if d["cond"] in ("adapt", "ramp", "bbar", "replay"):
        rows(N, 131072)
else:
    S = d["steps"] or 1200
    status = os.environ.get("FAKE_PROD", "finished")
    code = dict(finished=0, nonfinite=3, mismatch=4).get(status, 1)
    put("figc_launch.json", dict(base, status=status, exit_code=code, nonfinite_step=77 if status == "nonfinite"
                                 else None))
    put("figc_evals.json", dict(eval_steps=[0, 125], n=2))
    put("sweep/summary.json", dict(finished=status == "finished", train_steps=S, last_eval_step=S,
                                   final_val_loss=3.14159265, val_loss_all_finite=status == "finished"))
    put("sweep/metrics.jsonl", dict(val_loss=3.14159265, train_loss_batch=2.71828182))
    put("figc_closed.json", dict(plan_sha256="5eed" * 16))
    if d["cond"] in ("adapt", "ramp", "bbar", "replay"):
        rows(S, 131072)
        put("sweep/hparams.json", dict(mode="x", t0=0.25))
        put("sweep/s3_summary.json", dict(n_probes=2, estimates=[2.71828182]))
    sys.exit(code)
if stage == "check_partner" and os.environ.get("FAKE_DATE_MARK"):
    Path(os.environ["FAKE_DATE_MARK"]).write_text("")
'''
# date as on the node, but "date +%s" fails (or is moved by FAKE_DATE_ADD seconds) once FAKE_DATE_MARK exists
FAKE_DATE = """#!/bin/sh
if [ "$1" = "+%s" ] && [ -n "$FAKE_DATE_MARK" ] && [ -e "$FAKE_DATE_MARK" ]; then
    [ -n "$FAKE_DATE_ADD" ] || exit 1
    echo $(( $(/bin/date +%s) + FAKE_DATE_ADD ))
    exit 0
fi
exec /bin/date "$@"
"""


class JobTree(T2.Tree):
    """T2's tree moved to $HOME/soap-cbs-figc with this repository's scripts and the job; the block of expected values
    rewritten for this $PROJECT and these stand-ins; one job file of the run in $PROJECT/runs/exp03/figc/jobs/."""

    def __init__(self, tmp, run, **want):
        super().__init__(tmp, stage3=True)
        repo = self.home / "soap-cbs-figc"
        self.repo.rename(repo)
        self.repo = repo
        shutil.rmtree(self.repo / "scripts")
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(REPO / JOB_REL, self.repo / JOB_REL)
        envbin = self.project / "envs" / "soap" / "bin"
        for path, body in ((envbin / "python", TE.FAKE_PYTHON), (self.bin / "date", FAKE_DATE),
                           (envbin / "torchrun", FAKE_TORCHRUN.replace("PYTHON", sys.executable))):
            path.write_text(body)
            path.chmod(0o755)
        values = dict(ANVIL_PROJECT=str(self.project), WANT_PIP_SHA=hashlib.sha256(b"torch==2.14.0\n").hexdigest(),
                      WANT_MANIFEST_SHA=hashlib.sha256(b"{}\n").hexdigest())
        values.update(want)
        TE.Tree.rewrite(self, JOB_REL, BLOCK, values)
        self.commit("figc anvil")
        self.ledger.mkdir(parents=True)
        self.tmpdir = tmp / "tmpdir"
        self.tmpdir.mkdir()
        self.log = tmp / "torchrun_log.jsonl"
        self.obj = job_obj(run, commit=self.head)
        self.jobs = self.project / "runs" / "exp03" / "figc" / "jobs"
        self.job_path, self.job_sha = write_job(self.jobs, self.obj)
        nm = L.names(run, 0, 4321)
        self.job_name, self.rid = nm["job_name"], nm["run_id"]
        self.work = self.project / "runs" / "exp03" / "figc" / f"{self.job_name}_j4321"
        self.closed = self.project / "ledger" / "figc_closed"

    def limit(self):
        h, m = divmod(self.obj["time"]["limit_s"] // 60, 60)
        return f"{h}:{m:02d}:00"

    def job(self, dry=True, **kw):
        env = {k: None for k in os.environ if k.startswith(("CONDA_", "PIP_", "MUONH_", "FIGC_", "SWEEP_", "PROBE_",
                                                            "CMP_", "TORCHINDUCTOR_", "TRITON_"))
               or k in ("VIRTUAL_ENV", "CUBLAS_WORKSPACE_CONFIG", "PYTHONPATH")}
        env.update(FIGC_JOB_FILE=str(self.job_path), FIGC_JOB_SHA256=self.job_sha, SUBMIT_COMMIT=self.head,
                   SLURM_CPUS_ON_NODE="12", SLURM_JOB_NAME=self.job_name, FAKE_LIMIT=self.limit(),
                   TMPDIR=str(self.tmpdir), LD_LIBRARY_PATH="/sw/lib", CC="cc1", CXX="cxx1",
                   FAKE_TORCHRUN_LOG=str(self.log))
        env.update(kw)
        return self.run(JOB_REL.split("/")[-1], dry=dry, **env)

    def calls(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    @property
    def rec(self):
        return json.loads((self.ledger / f"{self.rid}.json").read_text())


STAGE_LINE = re.compile(r"\S+ stage (\S+) (start|end exit (\d+))(?: \(.*\))?")


def stages(out):
    """[(stage, None at the start or the exit code at the end)] of the job's stage lines."""
    got = []
    for x in out.splitlines():
        m = STAGE_LINE.fullmatch(x)
        if m:
            got.append((m[1], None if m[2] == "start" else int(m[3])))
    return got


def nothing_made(t):
    assert not t.work.exists() and list(t.ledger.iterdir()) == [] and not t.closed.exists()
    assert t.calls() == [] and os.listdir(t.tmpdir) == []


@pytest.mark.parametrize("cond, partner_tool", [("x1", "track3_figc_plain.py"), ("adapt", "track3_figc_plain.py"),
                                                ("bbar", "track3_figc_launch.py")])
def test_10_dry_run(tmp_path, cond, partner_tool):
    t = JobTree(tmp_path, make_run(cond))
    res = t.job(TRITON_CACHE_DIR="/x", MUONH_S3_MODE="adapt", SWEEP_OUT="/y", CUBLAS_WORKSPACE_CONFIG=":16:8",
                TORCHINDUCTOR_CACHE_DIR="/z", PROBE_X="1", CMP_Y="2")
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert out.rstrip().splitlines()[-1] == "DRY_RUN: nothing was run"
    assert "LD_LIBRARY_PATH=/sw/lib CC=cc1 CXX=cxx1 (unset now)" in out
    dropped = next(x for x in out.splitlines() if x.startswith("environment: dropped"))
    assert sorted(dropped.split()[2:]) == sorted(["CMP_Y", "CUBLAS_WORKSPACE_CONFIG", "MUONH_S3_MODE", "PROBE_X",
                                                  "SWEEP_OUT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"])
    assert "DRY_RUN: job-check without the job name and the time limit" in out
    assert f"job-check unit {t.obj['unit']} job_name {t.job_name} " in out
    assert "versions = the expected values" in out and "CPUs 12 (SLURM_CPUS_ON_NODE) = 12" in out
    assert f"DRY_RUN:   make-runs short check N {t.obj['short_check']['steps']} partner" in out
    lines = {m[1]: m for m in (re.fullmatch(r"DRY_RUN: stage ([a-z_-]+)(?: \([^)]*\))?: (.*)", x)
                               for x in out.splitlines()) if m}
    assert list(lines) == ["make-runs", "run-start", "check_launch", "check_partner", "check-compare", "run-phase",
                           "production", "run-finish"]
    torch_ = str(t.project / "envs" / "soap" / "bin" / "torchrun")
    for name, det, tool, rf in (("check_launch", True, "track3_figc_launch.py", "check_launch.json"),
                                ("check_partner", True, partner_tool, "check_partner.json"),
                                ("production", False, "track3_figc_launch.py", "run.json")):
        m = re.fullmatch(r"\(cd (\S+) && exec (.*)\) > (\S+) 2>&1", lines[name][2])
        rd = t.work / ("run" if name == "production" else name)
        assert m[1] == str(rd) and m[3] == str(rd / "console.txt")
        cmd = shlex.split(m[2])
        head = ["env", "CUBLAS_WORKSPACE_CONFIG=:4096:8"] if det else []
        assert cmd == head + [torch_, "--standalone", "--nproc_per_node=1", str(t.repo.resolve() / "scripts" / tool),
                              "--run-file", str(t.work / rf)]
    assert sum("CUBLAS_WORKSPACE_CONFIG" in v[2] for v in lines.values()) == 2
    assert "--reason short_check" in out and "--reason time_left" in out and "run-finish --usr1" in out
    assert not (t.project / "runs" / "exp03" / "figc" / f"{t.job_name}_j4321").exists()
    assert list(t.ledger.iterdir()) == [] and os.listdir(t.tmpdir) == [] and t.calls() == []


def test_10_dry_run_on_a_login_node(tmp_path):
    t = JobTree(tmp_path, make_run("x1"))
    res = t.job(SLURM_JOB_ID=None, SLURM_CPUS_ON_NODE=None, SLURM_JOB_NAME=None)
    assert res.returncode == 0, res.stderr
    assert "the number of CPUs is not checked" in res.stdout and f"{t.job_name}_j<jobid>" in res.stdout
    assert res.stdout.rstrip().splitlines()[-1] == "DRY_RUN: nothing was run"


@pytest.mark.parametrize("cond", ["x1", "adapt", "bbar"])
def test_10_the_job_runs_the_stages_in_order(tmp_path, cond):
    t = JobTree(tmp_path, make_run(cond))
    res = t.job(dry=False)
    assert res.returncode == 0, (res.stdout, res.stderr)
    out = res.stdout
    names = ["make-runs", "run-start", "check_launch", "check_partner", "check-compare", "run-phase", "production",
             "run-finish"]
    assert stages(out) == [x for n in names for x in ((n, None), (n, 0))]
    calls = t.calls()
    assert [c["stage"] for c in calls] == ["check_launch", "check_partner", "production"]
    assert [c["env"] for c in calls] == [{"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}] * 2 + [{}]
    assert [c["cwd"] for c in calls] == [str(t.work / "check_launch"), str(t.work / "check_partner"),
                                         str(t.work / "run")]
    assert calls[1]["tool"] == ("track3_figc_launch.py" if cond == "bbar" else "track3_figc_plain.py")
    rec = t.rec
    assert (rec["status"], rec["phase"], rec["short_check"]["verdict"], rec["job_id"]) == ("complete", "production",
                                                                                          "pass", "4321")
    assert rec["gpu_model"] == "NVIDIA H100 80GB HBM3" and rec["gpu_memory_total"] == "81559 MiB"
    assert rec["gpu_driver"] == "570.00" and rec["protocol_revision"] == t.head
    assert rec["remaining_before_production_s"] >= rec["time"]["cap_run_s"]
    assert (t.closed / f"{t.rid}.json").is_file() and (t.work / "gpu_memory.csv").exists()
    assert (t.work / "pip_freeze.txt").read_text() == "torch==2.14.0\n"
    assert "TORCHRUN-OUTPUT" not in out + res.stderr
    assert "TORCHRUN-OUTPUT" in (t.work / "run" / "console.txt").read_text()
    no_marks(out, res.stderr, json.dumps(rec), (t.work / "short_check.json").read_text())


@pytest.mark.parametrize("kw, code, status, reason, ran", [
    (dict(FAKE_FAIL="check_launch"), 1, "failed", "short_check_error", ["check_launch"]),
    (dict(FAKE_FAIL="check_partner"), 1, "failed", "short_check_error", ["check_launch", "check_partner"]),
    (dict(FAKE_STATE_DIFF="1"), 1, "failed", "short_check_mismatch", ["check_launch", "check_partner"]),
    (dict(FAKE_PROD="nonfinite"), 0, "diverged", None, ["check_launch", "check_partner", "production"]),
    (dict(FAKE_PROD="mismatch"), 1, "failed", "mismatch", ["check_launch", "check_partner", "production"]),
    (dict(FAKE_FAIL="production"), 1, "failed", "no_record", ["check_launch", "check_partner", "production"]),
    (dict(FAKE_DATE_ADD="100000"), 1, "failed", "time_left", ["check_launch", "check_partner"]),
    (dict(FAKE_DATE_ADD=None), 1, "failed", "job_error", ["check_launch", "check_partner"]),
    (dict(FAKE_USR1="check_launch"), 1, "stopped_cap", "time_limit", ["check_launch"]),
    (dict(FAKE_USR1="production"), 1, "stopped_cap", "time_limit", ["check_launch", "check_partner", "production"]),
], ids=["launch-fails", "partner-fails", "mismatch", "diverged", "prod-mismatch", "prod-no-record", "time-left",
        "job-error", "usr1-check", "usr1-production"])
def test_10_the_job_ends_through_run_finish(tmp_path, kw, code, status, reason, ran):
    t = JobTree(tmp_path, make_run("x1"))
    if "FAKE_DATE_ADD" in kw:
        kw = dict(kw, FAKE_DATE_MARK=str(tmp_path / "date_mark"))
    res = t.job(dry=False, **kw)
    assert res.returncode == code, (res.stdout, res.stderr)
    assert [c["stage"] for c in t.calls()] == ran
    rec = t.rec
    assert (rec["status"], rec["failure_reason"]) == (status, reason)
    got = stages(res.stdout)
    assert got[-1] == ("run-finish", code) and got.count(("run-finish", None)) == 1
    assert ("production" in [s for s, _ in got]) is ("production" in ran)
    assert (t.closed / f"{t.rid}.json").exists() is ("production" in ran)
    if reason == "job_error":
        assert "the job stopped outside its stages" in res.stderr
    if status == "stopped_cap":
        assert "USR1: torchrun" in res.stdout and rec["torchrun_exit"] != 0
    assert "TORCHRUN-OUTPUT" not in res.stdout + res.stderr
    no_marks(res.stdout, res.stderr)


def test_10_refusals_that_need_the_job(tmp_path):
    t = JobTree(tmp_path, make_run("x1"))
    for kw, err in ((dict(SLURM_JOB_NAME="exp03-todo14-x1-mu0929-s211-r1"), "job name: is exp03-todo14-x1"),
                    (dict(FAKE_LIMIT="3:00:00"), "time limit: Slurm's is 10800 s, the job file's limit_s 9900 s"),
                    (dict(SLURM_CPUS_ON_NODE="16"), "SLURM_CPUS_ON_NODE is 16, not 12"),
                    (dict(SLURM_CPUS_ON_NODE=None), "SLURM_CPUS_ON_NODE is not set"),
                    (dict(SLURM_JOB_ID=None, SLURM_CPUS_ON_NODE=None), "SLURM_CPUS_ON_NODE is not set")):
        res = t.job(dry=False, **kw)
        assert res.returncode == 1 and err in res.stderr, (kw, res.stderr)
        nothing_made(t)


@pytest.mark.parametrize("kw, err", [
    (dict(FIGC_JOB_SHA256="0" * 64), "its SHA-256 is"),
    (dict(FIGC_JOB_SHA256="x"), "FIGC_JOB_SHA256 must be the job file's SHA-256"),
    (dict(FIGC_JOB_FILE="/none.json"), "FIGC_JOB_FILE '/none.json' is not a file"),
    (dict(SUBMIT_COMMIT="0" * 40), "is not SUBMIT_COMMIT"),
    (dict(SUBMIT_COMMIT="abc"), "SUBMIT_COMMIT must be the 40-digit HEAD"),
    (dict(TORCHINDUCTOR_FX_GRAPH_CACHE="1"), "the job's environment has TORCHINDUCTOR_FX_GRAPH_CACHE"),
    (dict(TORCHDYNAMO_VERBOSE="1"), "the job's environment has TORCHDYNAMO_VERBOSE"),
    (dict(TORCH_COMPILE_DEBUG="1"), "the job's environment has TORCH_COMPILE_DEBUG"),
    (dict(NVIDIA_TF32_OVERRIDE="0"), "the job's environment has NVIDIA_TF32_OVERRIDE"),
    (dict(PYTHONPATH="/p"), "the job's environment has PYTHONPATH"),
    (dict(PROJECT="/elsewhere"), "PROJECT is '/elsewhere', not "),
    (dict(FAKE_VERSIONS='{"cuda": "13.0", "cudnn": 92400, "nccl": "2.30.7", "torch": "2.14.0+cu128", '
                        '"triton": "3.8.0"}'), "torch '2.14.0+cu128' (str), not '2.14.0+cu130' (str)"),
    (dict(FAKE_DF_KB="19000000"), "the job needs at least 20000000000"),
], ids=lambda x: x if isinstance(x, str) else "-".join(x))
@pytest.mark.parametrize("dry", [True, False], ids=["dry", "job"])
def test_10_refusals(tmp_path, kw, err, dry):
    t = JobTree(tmp_path, make_run("x1"))
    res = t.job(dry=dry, **kw)
    assert res.returncode == 1 and err in res.stderr, res.stderr
    nothing_made(t)
    assert "DRY_RUN: stage" not in res.stdout


@pytest.mark.parametrize("want, err", [(dict(WANT_GPU="NVIDIA H200"), "the GPU is 'NVIDIA H100 80GB HBM3', not "),
                                       (dict(WANT_PIP_SHA="0" * 64), "the SHA-256 of pip freeze is"),
                                       (dict(WANT_MANIFEST_SHA="0" * 64), "manifest_103.json is"),
                                       (dict(WANT_CUDNN="92300"), "cudnn 92400 (int), not 92300 (int)")])
def test_10_expected_values(tmp_path, want, err):
    t = JobTree(tmp_path, make_run("x1"), **want)
    res = t.job(dry=False)
    assert res.returncode == 1 and err in res.stderr, res.stderr
    nothing_made(t)


def test_10_the_tree_and_the_job_dir(tmp_path):
    t = JobTree(tmp_path, make_run("x1"))
    (t.repo / "x.txt").write_text("x\n")
    res = t.job(dry=False)
    assert res.returncode == 1 and "working tree is not clean" in res.stderr
    nothing_made(t)
    (t.repo / "x.txt").unlink()
    t.work.mkdir(parents=True)
    res = t.job(dry=False)
    assert res.returncode == 1 and f"{t.work} exists; refusing to run" in res.stderr
    assert list(t.work.iterdir()) == [] and list(t.ledger.iterdir()) == []
    t.work.rmdir()
    other = t.home / "elsewhere"
    shutil.copytree(t.repo, other, symlinks=True)
    res = t.run(JOB_REL.split("/")[-1], dry=True, FIGC_JOB_FILE=str(t.job_path), FIGC_JOB_SHA256=t.job_sha,
                SUBMIT_COMMIT=t.head, SLURM_CPUS_ON_NODE="12", TMPDIR=str(t.tmpdir), SLURM_SUBMIT_DIR=str(other))
    assert res.returncode == 1 and "not $HOME/soap-cbs-figc" in res.stderr


# ----------------------------------------------------------------------------- 11. the existing loaders

def test_11_existing_loaders_do_not_read_figure_c_ledgers(tmp_path, capsys):
    import track3_muonh_ledger as MH
    import track3_muonh_s3_ledger as MS3
    import track3_sweep_ledger as SL
    for cond in ("adapt", "x1", "bbar"):
        Ctx(tmp_path / cond, make_run(cond), job_id=str(5000 + len(cond))).start(capsys)
        shutil.copytree(tmp_path / cond / "project" / "ledger" / "runs", tmp_path / "ledgers", dirs_exist_ok=True)
    assert len(list((tmp_path / "ledgers").glob("exp03-step8-figc_*.json"))) == 3
    for f in (SL.load_all, SL.load_all3, MH.load_all, MS3.load_all, MS3.load_runs):
        assert f(tmp_path / "ledgers") == [], f.__qualname__


# ----------------------------------------------------------------------------- 12. revision 3 (sec. 12-12)

DROPPED = ("ref_val_loss", "ref_val_loss_alt")


def row_1x_open():
    """S3.ROW_1X._asdict() without the two reference losses, as JSON gives it back."""
    return json.loads(json.dumps({k: v for k, v in S3.ROW_1X._asdict().items() if k not in DROPPED}))


@pytest.mark.parametrize("cond", ["adapt", "ramp", "bbar", "replay"])
def test_12_1_row_1x_is_copied_without_the_reference_losses(tmp_path, capsys, cond):
    ctx = Ctx(tmp_path, make_run(cond))
    to_production(ctx, capsys)
    write_production(ctx, n_rows=1300 if cond == "adapt" else None)
    hp = json.loads((ctx.jd / "run" / "sweep" / "hparams.json").read_text())
    assert set(DROPPED) <= set(hp["row_1x"])  # the keys that stopped the first four runs are in the copy's file
    code, out, err = finish_ok(ctx, capsys, "--torchrun-exit", 0, code=0)
    rec = ctx.rec
    assert (rec["status"], rec["failure_reason"]) == ("complete", None), err
    copied = rec["copy_open"]["hparams"]
    assert not set(DROPPED) & set(copied["row_1x"]) and copied["row_1x"] == row_1x_open()
    assert copied["beta_rows"] == hp["beta_rows"] and copied["mode"] == s3_config(ctx).mode
    assert "theta" not in copied
    assert not any("loss" in k for k in keys(rec))
    no_marks(out, err, json.dumps(rec))


@pytest.mark.parametrize("where, path", [
    ("row_1x", "$.copy_open.hparams.row_1x.train_loss_ref"),
    ("beta_rows", "$.copy_open.hparams.beta_rows.val_loss"),
    ("groups", "$.copy_open.hparams.groups[0].loss_scale"),
])
def test_12_2_another_loss_key_still_stops(tmp_path, capsys, where, path):
    ctx = Ctx(tmp_path, make_run("adapt"))
    to_production(ctx, capsys)
    write_production(ctx, n_rows=1300)
    hp_path = ctx.jd / "run" / "sweep" / "hparams.json"
    hp = json.loads(hp_path.read_text())
    if where == "row_1x":
        hp["row_1x"]["train_loss_ref"] = VAL_MARK
    elif where == "beta_rows":
        hp["beta_rows"]["val_loss"] = [VAL_MARK]
    else:
        hp["groups"][0]["loss_scale"] = VAL_MARK
    write_json(hp_path, hp)
    before = (ctx.ledger / f"{ctx.rid}.json").read_bytes()
    code, out, err = ctx.finish(capsys, "--torchrun-exit", 0)
    assert code == 1 and err == f"figc_ledger: stopped: a key holding 'loss' was about to be written: ['{path}']\n"
    no_marks(out, err)
    assert (ctx.ledger / f"{ctx.rid}.json").read_bytes() == before and not (ctx.closed / f"{ctx.rid}.json").exists()


# The Slurm log of the first four runs, in its real form (the times are examples)
STOPPED = ("figc_ledger: stopped: a key holding 'loss' was about to be written: "
           "['$.copy_open.hparams.row_1x.ref_val_loss', '$.copy_open.hparams.row_1x.ref_val_loss_alt']")
PROD_END_T = "2026-12-07T12:34:30-0500"
LOG_HEAD = ["2026-12-07T10:20:00-0500 stage make-runs start", "make-runs short check N 150 partner plain",
            "2026-12-07T10:20:01-0500 stage make-runs end exit 0",
            "2026-12-07T10:29:58-0500 stage run-phase end exit 0",
            "2026-12-07T10:30:00-0500 stage production start"]
LOG_TAIL = [f"{PROD_END_T} stage production end exit 0",
            "2026-12-07T12:34:30-0500 stage run-finish start (--torchrun-exit 0)",
            STOPPED,
            "2026-12-07T12:36:23-0500 stage run-finish end exit 1"]


def epoch(text):
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z").timestamp()


START_EPOCH = int(epoch("2026-12-07T10:30:00-0500"))
END_EPOCH = epoch("2026-12-07T12:36:24-0500")
END = datetime.datetime.fromtimestamp(END_EPOCH).strftime("%Y-%m-%dT%H:%M:%S")  # sacct's End: this machine's time
FAKE_SACCT_ONE = """#!/bin/sh
printf '%s\\n' "$@" > "$FAKE_SACCT_ARGS"
[ -z "$FAKE_SACCT_OUT" ] || printf '%s\\n' "$FAKE_SACCT_OUT"
exit 0
"""


def set_mtime(jd, t):
    """Every regular file of the job dir (links not followed) to the modification time t."""
    for base, _, files in os.walk(jd):
        for n in files:
            p = Path(base) / n
            if not p.is_symlink() and p.is_file():
                os.utime(p, (t, t))


def clean_repo(path):
    """A clone of the tool, clean, with one commit: its HEAD."""
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "x.txt").write_text("x\n")
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "x"], check=True, capture_output=True)
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


class Recovery:
    """A run as the first four jobs left it (sec. 12-12-3): the production's records written and run-finish stopped
    before writing (the ledger running in production), the job out of squeue, sacct FAILED 1:0, the Slurm log's four
    lines, every file of the job dir older than End, the tool's clone clean."""

    def __init__(self, tmp, capsys, monkeypatch, cond="adapt", **prod):
        self.ctx = ctx = Ctx(tmp, make_run(cond))
        self.monkeypatch = monkeypatch
        to_production(ctx, capsys)
        write_production(ctx, **prod)
        rec = ctx.rec
        rec["production_start_epoch"] = START_EPOCH
        (ctx.ledger / f"{ctx.rid}.json").write_text(json.dumps(rec, indent=1) + "\n")
        bin_ = tmp / "bin"
        bin_.mkdir()
        for name, body in (("squeue", T2.FAKE_SQUEUE), ("sacct", FAKE_SACCT_ONE)):
            (bin_ / name).write_text(body)
            (bin_ / name).chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
        self.sacct_args = tmp / "sacct_args.txt"
        monkeypatch.setenv("FAKE_SACCT_ARGS", str(self.sacct_args))
        self.set(queue="", sacct=f"{JOB_ID}|FAILED|1:0|{END}")
        self.repo = tmp / "tool_clone"
        self.head = clean_repo(self.repo)
        monkeypatch.setattr(L, "REPO", self.repo)
        self.logs = tmp / "logs"
        self.logs.mkdir()
        self.log = self.write_log(LOG_HEAD + LOG_TAIL)
        set_mtime(ctx.jd, END_EPOCH - 600)

    def set(self, queue=None, sacct=None):
        if queue is not None:
            self.monkeypatch.setenv("FAKE_QUEUE", queue)
        if sacct is not None:
            self.monkeypatch.setenv("FAKE_SACCT_OUT", sacct)

    def write_log(self, lines, name=None):
        path = self.logs / (name or f"{self.ctx.job_name}-{JOB_ID}.out")
        path.write_text("".join(x + "\n" for x in lines))
        return path

    @property
    def ledger_bytes(self):
        return (self.ctx.ledger / f"{self.ctx.rid}.json").read_bytes()

    def recover(self, capsys, *extra, log=None):
        c = self.ctx
        return lg(capsys, "run-finish", "--ledger-dir", c.ledger, "--run-id", c.rid, "--job-dir", c.jd, "--closed-dir",
                  c.closed, "--recover", "--slurm-log", log or self.log, *extra)


def test_12_the_stop_before_revision_3_is_the_line_recover_looks_for(tmp_path, capsys, monkeypatch):
    """With row_1x copied whole, as before revision 3, run-finish stops with the line --recover looks for, word for
    word, and writes nothing."""
    ctx = Ctx(tmp_path, make_run("adapt"))
    to_production(ctx, capsys)
    write_production(ctx, n_rows=1300)
    monkeypatch.setattr(L, "ROW_1X_DROPPED", ())
    before = (ctx.ledger / f"{ctx.rid}.json").read_bytes()
    code, out, err = ctx.finish(capsys, "--torchrun-exit", 0)
    assert (code, out, err) == (1, "", STOPPED + "\n") and L.RECOVER_STOPPED == STOPPED
    assert (ctx.ledger / f"{ctx.rid}.json").read_bytes() == before and not (ctx.closed / f"{ctx.rid}.json").exists()


@pytest.mark.parametrize("cond, prod, status, reason, want", [
    ("adapt", dict(n_rows=1300), "complete", None, 0),
    ("bbar", dict(status="nonfinite", exit_code=3, nonfinite_step=777), "diverged", None, 0),
    ("adapt", dict(n_rows=1200, train_steps=1199), "failed", "record_mismatch", 1),
], ids=["complete", "diverged", "record_mismatch"])
def test_12_3_recover(tmp_path, capsys, monkeypatch, cond, prod, status, reason, want):
    r = Recovery(tmp_path, capsys, monkeypatch, cond, **prod)
    ctx = r.ctx
    os.utime(ctx.jd / "run" / "figc_launch.json", (END_EPOCH + 0.5, END_EPOCH + 0.5))  # before End + 1 s
    code, out, err = r.recover(capsys)
    assert code == want, err
    extra = " nonfinite_step 777" if status == "diverged" else ""
    assert out == f"ledger {ctx.rid} status {status} failure_reason {reason or 'none'}{extra} (recovered, spec 16-3 " \
                  "revision 3)\n" and err == ""
    assert r.sacct_args.read_text().splitlines() == ["-X", "-n", "-P", "-j", JOB_ID, "-o", "JobID,State,ExitCode,End"]
    rec = ctx.rec
    assert (rec["status"], rec["failure_reason"], rec["torchrun_exit"]) == (status, reason, 0)
    assert rec["end_time"] == "2026-12-07T12:34:30-05:00"
    assert rec["production_seconds"] == int(epoch(PROD_END_T)) - START_EPOCH == 7470
    fr = rec["finish_recovered"]
    assert set(fr) == {"commit", "time", "user", "host", "slurm_log", "sacct", "production_end", "reason"}
    assert (fr["commit"], fr["user"], fr["host"]) == (r.head, getpass.getuser(), socket.gethostname())
    assert datetime.datetime.fromisoformat(fr["time"]).tzinfo is not None
    assert fr["slurm_log"] == dict(path=str(r.log), sha256=sha256(r.log))
    assert fr["sacct"] == dict(state="FAILED", exit_code="1:0", end=END) and fr["production_end"] == PROD_END_T
    assert fr["reason"] == L.RECOVER_REASON and "ref_val_loss" in fr["reason"]  # a value, not a key: written
    assert not set(DROPPED) & set(rec["copy_open"]["hparams"]["row_1x"])
    assert rec["closed_written"] is True and rec["closed_path"] == str(ctx.closed / f"{ctx.rid}.json")
    path = ctx.closed / f"{ctx.rid}.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(ctx.closed.stat().st_mode) == 0o700
    closed = json.loads(path.read_text())
    assert closed["final_val_loss"] == VAL_MARK and closed["files"] == L.closed_files(ctx.jd)
    if status == "diverged":
        assert rec["nonfinite_step"] == 777
    assert not any("loss" in k for k in keys(rec))
    no_marks(out, err, json.dumps(rec))
    before = r.ledger_bytes  # a second --recover changes nothing
    code, out, err = r.recover(capsys)
    assert code == 1 and "not running; nothing is changed" in err and r.ledger_bytes == before


def _ledger_field(**over):
    def f(r):
        rec = r.ctx.rec
        rec.update(over)
        (r.ctx.ledger / f"{r.ctx.rid}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return f


def _log(lines):
    return lambda r: r.write_log(lines)


def _swap(i, j):
    tail = list(LOG_TAIL)
    tail[i], tail[j] = tail[j], tail[i]
    return LOG_HEAD + tail


def _without(i):
    return LOG_HEAD + [x for k, x in enumerate(LOG_TAIL) if k != i]


def _twice(i):
    return LOG_HEAD + LOG_TAIL[:i + 1] + LOG_TAIL[i:]


def _closed_there(r):
    r.ctx.closed.mkdir(parents=True)
    (r.ctx.closed / f"{r.ctx.rid}.json").write_text("{}\n")


def _late_file(r):
    os.utime(r.ctx.jd / "run" / "sweep" / "s3_steps.jsonl", (END_EPOCH + 1, END_EPOCH + 1))


REFUSALS = [
    ("status", _ledger_field(status="stopped_cap"), (), "status is stopped_cap, not running; nothing is changed"),
    ("phase", _ledger_field(phase="short_check"), (), "phase is short_check, not production"),
    ("start-epoch", _ledger_field(production_start_epoch=None), (), "production_start_epoch is not an integer"),
    ("closed-record", _closed_there, (), "exists; nothing is written"),
    ("squeue", lambda r: r.set(queue=f"{JOB_ID} exp03-todo14-adapt-mu0929-s211 RUNNING"), (), "is in squeue"),
    ("sacct-state", lambda r: r.set(sacct=f"{JOB_ID}|COMPLETED|1:0|{END}"), (), "State of job 5001 is COMPLETED"),
    ("sacct-exit", lambda r: r.set(sacct=f"{JOB_ID}|FAILED|0:0|{END}"), (), "ExitCode of job 5001 is 0:0, not 1:0"),
    ("sacct-two-lines", lambda r: r.set(sacct=f"{JOB_ID}|FAILED|1:0|{END}\n{JOB_ID}|FAILED|1:0|{END}"), (),
     "gave 2 lines, not 1"),
    ("sacct-end", lambda r: r.set(sacct=f"{JOB_ID}|FAILED|1:0|Unknown"), (), "End of job 5001 is 'Unknown'"),
    ("log-name",
     lambda r: setattr(r, "log", r.write_log(LOG_HEAD + LOG_TAIL, "exp03-todo14-adapt-mu0929-s211-5002.out")), (),
     "its name is exp03-todo14-adapt-mu0929-s211-5002.out, not exp03-todo14-adapt-mu0929-s211-5001.out"),
    ("no-production-end", _log(_without(0)), (), "has 0 lines of stage production end, not 1"),
    ("no-finish-start", _log(_without(1)), (), "has 0 lines of stage run-finish start, not 1"),
    ("no-stop", _log(_without(2)), (), "has 0 lines of 'figc_ledger: stopped:', not 1"),
    ("no-finish-end", _log(_without(3)), (), "has 0 lines of stage run-finish end, not 1"),
    ("two-production-ends", _log(_twice(0)), (), "has 2 lines of stage production end, not 1"),
    ("two-finish-starts", _log(_twice(1)), (), "has 2 lines of stage run-finish start, not 1"),
    ("two-stops", _log(_twice(2)), (), "has 2 lines of 'figc_ledger: stopped:', not 1"),
    ("two-finish-ends", _log(_twice(3)), (), "has 2 lines of stage run-finish end, not 1"),
    ("order-start-stop", _log(_swap(1, 2)), (), "are not in the order"),
    ("order-end-start", _log(_swap(0, 1)), (), "are not in the order"),
    ("another-key", _log(LOG_HEAD + LOG_TAIL[:2] + [
        "figc_ledger: stopped: a key holding 'loss' was about to be written: "
        "['$.copy_open.hparams.groups[0].val_loss']"] + LOG_TAIL[3:]), (), "is not the one of row_1x's two keys"),
    ("production-exit-3", _log(LOG_HEAD + ["2026-12-07T12:34:30-0500 stage production end exit 3"] + LOG_TAIL[1:]), (),
     "its production end line ends with '3', not '0'"),
    ("finish-start-other", _log(LOG_HEAD + [LOG_TAIL[0], "2026-12-07T12:34:30-0500 stage run-finish start "
                                            "(--torchrun-exit 3)"] + LOG_TAIL[2:]), (),
     "its run-finish start line ends with '(--torchrun-exit 3)', not '(--torchrun-exit 0)'"),
    ("bad-time", _log(LOG_HEAD + ["2026-12-07T12:34:30 stage production end exit 0"] + LOG_TAIL[1:]), (),
     "the time of its production end line is not of the form"),
    ("stage-after", _log(LOG_HEAD + LOG_TAIL + ["2026-12-07T12:36:24-0500 stage make-runs start"]),
     (), "has 1 stage lines after run-finish's end"),
    ("late-file", _late_file, (), "1 files changed at or after sacct's End + 1 s, the first "),
    ("repo-not-clean", lambda r: (r.repo / "y.txt").write_text("y\n"), (), "is not clean (git status --porcelain)"),
    ("with-torchrun-exit", None, ("--torchrun-exit", 0), "--recover: goes with none of --torchrun-exit"),
    ("with-usr1", None, ("--usr1",), "--recover: goes with none of --usr1"),
    ("with-reason", None, ("--reason", "job_error"), "--recover: goes with none of --reason"),
    ("with-lost", None, ("--lost",), "--recover: goes with none of --lost"),
]


@pytest.mark.parametrize("name, change, extra, msg", REFUSALS, ids=[x[0] for x in REFUSALS])
def test_12_4_recover_refusals(tmp_path, capsys, monkeypatch, name, change, extra, msg):
    r = Recovery(tmp_path, capsys, monkeypatch)
    if change is not None:
        change(r)
    closed_before = (r.ctx.closed / f"{r.ctx.rid}.json").read_bytes() if name == "closed-record" else None
    before = r.ledger_bytes
    code, out, err = r.recover(capsys, *extra)
    assert code == 1 and out == "" and msg in err, err
    assert r.ledger_bytes == before
    if closed_before is None:
        assert not (r.ctx.closed / f"{r.ctx.rid}.json").exists()
    else:
        assert (r.ctx.closed / f"{r.ctx.rid}.json").read_bytes() == closed_before
    assert [p.name for p in r.ctx.ledger.iterdir()] == [f"{r.ctx.rid}.json"]  # no temporary file left
    no_marks(out, err)


@pytest.mark.parametrize("extra", [("--dry-run",), ("--slurm-log", "x.out")], ids=["dry-run", "slurm-log"])
def test_12_4_recover_options_go_with_recover_only(tmp_path, capsys, extra):
    ctx = Ctx(tmp_path, make_run("adapt"))
    to_production(ctx, capsys)
    write_production(ctx, n_rows=1300)
    before = (ctx.ledger / f"{ctx.rid}.json").read_bytes()
    code, out, err = ctx.finish(capsys, "--torchrun-exit", 0, *extra)
    assert code == 1 and "--slurm-log and --dry-run go with --recover only" in err
    assert (ctx.ledger / f"{ctx.rid}.json").read_bytes() == before and not ctx.closed.exists()


def test_12_5_dry_run_writes_nothing(tmp_path, capsys, monkeypatch):
    r = Recovery(tmp_path, capsys, monkeypatch)
    ctx = r.ctx
    before = r.ledger_bytes
    n = len(L.closed_files(ctx.jd))
    code, out, err = r.recover(capsys, "--dry-run")
    assert code == 0, err
    assert out == (f"run-finish --recover --dry-run: would write ledger {ctx.rid} status complete failure_reason none "
                   f"closed record files {n}; nothing was written\n") and err == ""
    assert r.ledger_bytes == before and not ctx.closed.exists()
    assert [p.name for p in ctx.ledger.iterdir()] == [f"{ctx.rid}.json"]
    no_marks(out, err)
    code, out, err = r.recover(capsys)  # the real one after it
    assert code == 0 and ctx.rec["status"] == "complete" and "finish_recovered" in ctx.rec
    no_marks(out, err)
