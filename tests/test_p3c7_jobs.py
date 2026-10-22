"""Tests for spec 3-9 (specs/exp01/3-9_p3c7_gpu_check.md sec. 6, T2, T3 and T6, with sec. 9): the job script
p3c7.sbatch, the submission helper p3c7_submit.sh, and train.py's bit identity on the CPU.

T2 and T3: nothing is submitted or trained. The scripts run from a fake repository root (with the committed final
p5_verdict.json the submission checks) under a fake $PROJECT, with stand-ins for git (a clean tree at a fixed commit;
the code check, a dirty tree and the state of p5_verdict.json set per test; every call logged), nvidia-smi, squeue,
sacct and sbatch. The fake python runs p3c7_runs.py with this interpreter and logs every other call.
T6: train.py unchanged, in separate processes on the CPU (tiny model, generator data of tests/test_diagnostics.py,
fp32, --deterministic, --no-compile): R0-R3 of the README section are bit-identical for all four methods. A failure is
a train.py finding: stop and report (train.py is not changed).
"""
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
COMMIT = "f" * 40
JOB_ID, JOB1_ID = "4242", "4241"
PY = "<PROJECT>/envs/soap/bin/python"
METHODS = ("adamw", "soap", "muon", "klsoap")
# README "P3-C7 GPU check, with save/resume in the decay: setup", "Setting", written out.
LRS = dict(adamw="0.001", soap="0.00173205", muon="0.0109545", klsoap="0.00173205")
COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development", "--wandb-group",
          "exp01-pilot-P3C7", "--data-dir", "<PROJECT>/data/fineweb_edu_gpt2_7B", "--ckpt-dir",
          "<PROJECT>/exp01/P3C7/ckpt", "--horizon-ot", "0.04", "--warmup-steps", "20", "--decay-frac", "0.10",
          "--final-lr-frac", "0", "--eval-divisions", "20", "--eval-seqs", "256", "--eval-precision", "bf16",
          "--no-eval-compile", "--precision", "bf16", "--compile", "--deterministic", "--clip-norm",
          "19.785115694999902", "--save-final"]
# README "Jobs and runs" with sec. 9 Q2 and Q3: per tag --save-every, --diag-every, --max-steps, resume source.
TAGS = {"J0": ("0", "5", "40", None), "R0": ("0", "5", None, None), "R1": ("25", "5", None, None),
        "R2": ("0", "0", None, None), "R3": ("25", "5", None, "job"), "R4": ("25", "5", None, "job1"),
        "R5": ("0", "5", None, None)}
JOBS = {0: [(m, "J0") for m in METHODS], 1: [(m, t) for m in METHODS for t in ("R0", "R1", "R2", "R3")],
        2: [(m, t) for m in METHODS for t in ("R4", "R5")]}
# The implementation plan sec. (3): est / cap in run order.
EST_CAP = {0: [("0.16", "0.24")] + [("0.03", "0.04")] * 3,
           1: [("0.20", "0.30"), ("0.07", "0.11"), ("0.07", "0.10"), ("0.02", "0.03"), ("0.10", "0.14"),
               ("0.10", "0.15"), ("0.10", "0.14"), ("0.03", "0.04"), ("0.08", "0.12"), ("0.08", "0.12"),
               ("0.08", "0.12"), ("0.03", "0.04"), ("0.10", "0.14"), ("0.10", "0.15"), ("0.10", "0.14"),
               ("0.03", "0.04")],
           2: [("0.16", "0.24"), ("0.07", "0.10"), ("0.03", "0.04"), ("0.10", "0.14"), ("0.03", "0.04"),
               ("0.08", "0.12"), ("0.03", "0.04"), ("0.10", "0.14")]}

FAKE_GIT = """#!/bin/sh
echo "$*" >> "$GITCALLS"
args=" $* "
case "$args" in
    *" rev-parse "*) echo COMMIT; exit 0 ;;
    *" status "*) [ -n "$FAKE_DIRTY" ] && echo "?? x"; exit 0 ;;
    *" log "*) echo "COMMIT Wed Oct 21 10:00:00 2026 -0400"; exit 0 ;;
    *" diff --quiet f54abb7 "*) exit ${FAKE_CODE_DIFF:-0} ;;
    *" ls-files --error-unmatch "*) exit ${FAKE_P5_UNTRACKED:-0} ;;
    *" diff --quiet HEAD "*) exit ${FAKE_P5_CHANGED:-0} ;;
esac
exit 0
""".replace("COMMIT", COMMIT)
FAKE_PYTHON = """#!/bin/sh
case "$1" in *p3c7_runs.py) exec REALPY "$@" ;; esac
echo "$*" >> "$PROJECT/calls.txt"
case "$1" in
    scripts/train.py)
        for a in "$@"; do [ "$prev" = --run-tag ] && tag=$a; prev=$a; done
        [ -n "$FAKE_FAIL_TAG" ] && [ "$tag" = "$FAKE_FAIL_TAG" ] && exit 7
        exit 0 ;;
    *p3c7_compare.py) exit ${FAKE_COMPARE_EXIT:-0} ;;
esac
exit 0
""".replace("REALPY", sys.executable)
FAKE_SQUEUE = """#!/bin/sh
echo "     JOBID                     NAME    STATE       TIME"
[ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE"
exit 0
"""
FAKE_SACCT = """#!/bin/sh
echo "$*" >> "$SACCTCALLS"
[ -n "$FAKE_SACCT_FAIL" ] && { echo "sacct: error: slurmdbd unreachable" >&2; exit 1; }
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
[ -n "$FAKE_SBATCH_FAIL" ] && { echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1; }
echo "Submitted batch job 7001"
"""


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rid(m, job_id, tag):
    return f"exp01-pilot-P3C7_{m}_B64_ot0.04_s101_j{job_id}_{tag}"


def expected_cmd(job, i, m, tag, job_id=JOB_ID, job1_id=JOB1_ID):
    """The train.py command of a run, from the README tables above (not from p3c7_runs.py)."""
    save_every, diag, max_steps, resume = TAGS[tag]
    est, cap = EST_CAP[job][i]
    argv = [PY, "scripts/train.py", "--optimizer", m, "--lr", LRS[m], "--global-batch", "64", "--micro-batch", "32",
            "--cap-gpu-hours", cap, "--est-gpu-hours", est, "--run-tag", tag, *COMMON, "--save-every", save_every,
            "--diag-every", diag]
    if max_steps:
        argv += ["--max-steps", max_steps]
    if resume:
        src = job_id if resume == "job" else job1_id
        argv += ["--resume", f"<PROJECT>/exp01/P3C7/ckpt/{rid(m, src, 'R1')}/step_0000375.pt"]
    return argv


class Tree:
    """A repository root with the committed final P5 verdict, a $PROJECT, and a bin/ of stand-ins."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.repo, self.bin, self.project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
        jobs = self.repo / "experiments" / "exp01_pilot"
        (jobs / "results").mkdir(parents=True)
        for name in ("p3c7.sbatch", "p3c7_submit.sh", "p3c7_runs.py", "p3c7_compare.py"):
            shutil.copy(JOBS_DIR / name, jobs)
        self.verdict(stage=2, verdict="COMPLETE")
        for rel in ("scripts/train.py", "third_party/kl_opt.py"):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text("")
        (self.repo / "logs").mkdir()
        self.bin.mkdir()
        py = self.project / "envs" / "soap" / "bin" / "python"
        py.parent.mkdir(parents=True)
        for path, body in ((self.bin / "git", FAKE_GIT), (self.bin / "nvidia-smi", "#!/bin/sh\necho 'NVIDIA H100'\n"),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sacct", FAKE_SACCT),
                           (self.bin / "sbatch", FAKE_SBATCH), (py, FAKE_PYTHON)):
            path.write_text(body)
            path.chmod(0o755)

    def verdict(self, **values):
        path = self.repo / "experiments" / "exp01_pilot" / "results" / "p5_verdict.json"
        stage = values.pop("stage")
        path.write_text(json.dumps(dict(script="experiments/exp01_pilot/p5_check.py", stage=stage, commit="c" * 40,
                                        values=dict(line=f"P5: {values['verdict']}", **values))))
        return path

    def checkpoint(self, m, job_id, tag, step=375):
        d = self.project / "exp01" / "P3C7" / "ckpt" / rid(m, job_id, tag)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"step_{step:07d}.pt").write_bytes(b"x")

    def run(self, args, dry=True, **extra):
        env = dict(os.environ, SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(self.project),
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"),
                   GITCALLS=str(self.tmp / "git_calls.txt"), SACCTCALLS=str(self.tmp / "sacct_calls.txt"))
        env.update(extra)
        env = {k: v for k, v in env.items() if v is not None}  # None: the variable is not set
        env.pop("DRY_RUN", None)
        if dry:
            env["DRY_RUN"] = "1"
        return subprocess.run(["/bin/bash", *args], capture_output=True, text=True, env=env, cwd=self.repo)

    def dry_lines(self, res):
        return [shlex.split(x[len("DRY_RUN: "):].replace(str(self.project), "<PROJECT>"))
                for x in res.stdout.splitlines() if x.startswith("DRY_RUN: ")
                and not x.startswith(("DRY_RUN: nothing", "DRY_RUN: no exp01"))]

    def calls(self):
        path = self.project / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []


# ----------------------------------------------------------------------------- T2: p3c7.sbatch

@pytest.mark.parametrize("name", ["p3c7.sbatch", "p3c7_submit.sh"])
def test_t2_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(JOBS_DIR / name)]).returncode == 0


def test_t2_headers():
    lines = (JOBS_DIR / "p3c7.sbatch").read_text().splitlines()
    for line in ("#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --output=logs/%x-%j.out",
                 "#SBATCH --no-requeue", "set -euo pipefail"):
        assert line in lines, line
    head = "\n".join(lines[:12])
    assert "3526e94" in head and "spec 3-9" in head


@pytest.mark.parametrize("job", [0, 1, 2])
def test_t2_dry_run_commands(tmp_path, job):
    """The printed train.py commands equal the table written from the README section: order, method, tag, LR,
    --save-every, --diag-every, --resume with job 1's id, --max-steps, --ckpt-dir, the evaluation arguments, --clip-norm
    with all digits, --deterministic."""
    t = Tree(tmp_path)
    args = ["experiments/exp01_pilot/p3c7.sbatch", str(job)] + ([JOB1_ID] if job == 2 else [])
    res = t.run(args)
    assert res.returncode == 0, res.stderr
    first = res.stdout.splitlines()[0]
    assert first.startswith(f"job {JOB_ID} on ") and first.endswith(f", commit {COMMIT}")
    lines = t.dry_lines(res)
    want = [expected_cmd(job, i, m, tag) for i, (m, tag) in enumerate(JOBS[job])]
    if job:
        want.append([PY, "experiments/exp01_pilot/p3c7_compare.py", str(job), JOB_ID] + ([JOB1_ID] if job == 2 else []))
    assert lines == want
    assert res.stdout.splitlines()[-1] == "DRY_RUN: nothing was run"
    assert not (t.project / "exp01").exists() and not (t.project / "wandb").exists() and t.calls() == []


def test_t2_job2_placeholder(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "2"], SLURM_JOB_ID=None)
    assert res.returncode == 0, res.stderr
    lines = t.dry_lines(res)
    assert lines[0][-1] == f"<PROJECT>/exp01/P3C7/ckpt/{rid('adamw', '<job1id>', 'R1')}/step_0000375.pt"
    assert lines[0][lines[0].index("--run-tag") + 1] == "R4" and lines[-1][-2:] == ["<jobid>", "<job1id>"]


@pytest.mark.parametrize("args", [["3"], ["1", JOB1_ID], ["0", "x"], ["2", "x"], ["2", "0123"], []])
def test_t2_refuses_arguments(tmp_path, args):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", *args])
    assert res.returncode == 1 and "usage" in res.stderr and "DRY_RUN:" not in res.stdout


def test_t2_job2_needs_job1_id(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "2"], dry=False, SLURM_JOB_NAME="exp01-P3C7-j2")
    assert res.returncode == 1 and "usage" in res.stderr and t.calls() == []


@pytest.mark.parametrize("job", ["0", "1"])
def test_t2_job_name(tmp_path, job):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", job], dry=False, SLURM_JOB_NAME="p3c7.sbatch")
    assert res.returncode == 1 and f"is not exp01-P3C7-j{job}" in res.stderr and t.calls() == []


@pytest.mark.parametrize("env, code, message", [(dict(FAKE_CODE_DIFF="1"), 2, "differ from f54abb7"),
                                                (dict(FAKE_DIRTY="1"), 1, "not clean")])
def test_t2_checks(tmp_path, env, code, message):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "1"], dry=False, SLURM_JOB_NAME="exp01-P3C7-j1", **env)
    assert res.returncode == code and message in res.stderr and t.calls() == []


def test_t2_kl_opt_missing(tmp_path):
    t = Tree(tmp_path)
    (t.repo / "third_party" / "kl_opt.py").unlink()
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "0"], dry=False, SLURM_JOB_NAME="exp01-P3C7-j0")
    assert res.returncode == 1 and "kl_opt.py missing" in res.stderr and t.calls() == []


def test_t2_runs_go_on_and_lines(tmp_path):
    """A failed run does not stop the job; a missing resume source gives 'skipped'; cmd lines before the runs, run
    lines after them, the compare lines at the end; p3c7_check.py reads the cmd lines back as the run list's
    commands."""
    t = Tree(tmp_path)
    for m in ("adamw", "muon"):  # R1's step_0000375.pt exists for these two methods only
        t.checkpoint(m, JOB_ID, "R1")
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "1"], dry=False, SLURM_JOB_NAME="exp01-P3C7-j1",
                FAKE_FAIL_TAG="R1")
    assert res.returncode == 1, res.stderr
    out = res.stdout.splitlines()
    runs = [x for x in out if x.startswith("run ")]
    assert runs[:4] == ["run 1 R0 adamw exit 0", "run 2 R1 adamw exit 7", "run 3 R2 adamw exit 0",
                        "run 4 R3 adamw exit 0"]
    ckpt = t.project / "exp01" / "P3C7" / "ckpt"
    assert runs[7] == f"run 8 R3 soap skipped: no {ckpt / rid('soap', JOB_ID, 'R1') / 'step_0000375.pt'}"
    assert runs[11] == "run 12 R3 muon exit 0" and runs[15].startswith("run 16 R3 klsoap skipped: no ")
    assert len(runs) == 16 and out[-1] == "compare exit 0" and out[-2].startswith("cmd compare ")
    assert len(t.calls()) == 14 + 1  # 14 training runs (2 skipped) and the comparison
    C = load_module(JOBS_DIR / "p4_check.py", "p4_check_for_p3c7_jobs")
    R = load_module(JOBS_DIR / "p3c7_runs.py", "p3c7_runs_for_jobs")
    cmds = C.cmd_lines(res.stdout, "log")
    assert sorted(cmds) == sorted((r["n"], r["tag"]) for r in R.runs_of(1) if (r["method"], r["tag"]) not in
                                  (("soap", "R3"), ("klsoap", "R3")))
    for (n, tag), (argv,) in cmds.items():
        assert argv == R.train_argv(R.run_of(1, n), JOB_ID, None, str(t.project))
    assert [x.split(" ", 1)[1] for x in t.calls()][:1] == [" ".join(cmds[(1, "R0")][0][2:])]
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "1"], dry=False, SLURM_JOB_NAME="exp01-P3C7-j1",
                FAKE_COMPARE_EXIT="3")
    assert res.returncode == 1 and res.stdout.splitlines()[-1] == "compare exit 3"


def test_t2_job0_has_no_compare(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "0"], dry=False, SLURM_JOB_NAME="exp01-P3C7-j0")
    assert res.returncode == 0, res.stderr
    assert [x for x in res.stdout.splitlines() if x.startswith("run ")] == [
        f"run {i + 1} J0 {m} exit 0" for i, m in enumerate(METHODS)]
    assert not any(x.startswith(("cmd compare", "compare exit")) for x in res.stdout.splitlines())
    assert (t.project / "exp01" / "P3C7").is_dir() and not any("p3c7_compare.py" in x for x in t.calls())


def test_t2_job2_resumes_job1_files(tmp_path):
    t = Tree(tmp_path)
    for m in METHODS:
        t.checkpoint(m, JOB1_ID, "R1")
    res = t.run(["experiments/exp01_pilot/p3c7.sbatch", "2", JOB1_ID], dry=False, SLURM_JOB_NAME="exp01-P3C7-j2")
    assert res.returncode == 0, res.stderr
    assert [x for x in res.stdout.splitlines() if x.startswith("run ")] == [
        f"run {2 * i + j + 1} {tag} {m} exit 0" for i, m in enumerate(METHODS) for j, tag in enumerate(("R4", "R5"))]
    assert t.calls()[-1].endswith(f"p3c7_compare.py 2 {JOB_ID} {JOB1_ID}")


# ----------------------------------------------------------------------------- T3: p3c7_submit.sh

def sacct(*rows):
    return "\n".join(f"{50000000 + i}|{name}|{state}|{elapsed}" for i, (name, state, elapsed) in enumerate(rows))


USE = [("exp01-P4-jeval", "COMPLETED", "01:25:22"), ("exp01-P5-adamw-B256", "COMPLETED", "03:00:00")]


def submitted(t, res):
    return [x[1:] for x in t.dry_lines(res)]


def test_t3_job0(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "0"], FAKE_SACCT=sacct(*USE))
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert out.splitlines()[0] == f"HEAD {COMMIT} Wed Oct 21 10:00:00 2026 -0400"
    assert f"P5 final verdict: COMPLETE (experiments/exp01_pilot/results/p5_verdict.json, analysis commit {'c' * 40}): " \
           "P5: COMPLETE" in out
    assert submitted(t, res) == [["--job-name", "exp01-P3C7-j0", "--time", "00:47:00", "experiments/exp01_pilot/p3c7.sbatch",
                                  "0"]]
    assert "use: 60.43 (P1-P3) + 2 x 4.4228 GPU-h (2 sacct rows exp01-P4-, exp01-P5-, exp01-P3C7-) = 69.28 SU" in out
    assert "reserve: 0.00 SU (released: P5 has ended)" in out and "budget: PASS" in out
    assert "REMINDER: job 0 only after the user's 'P3-C7 に入る'" in out and "storage: ~2.2 GB" in out
    assert out.splitlines()[-1] == "DRY_RUN: nothing was submitted" and t.sbatch_calls() == []
    assert "-X -P -n -S 2026-10-20 -o JobID,JobName,State,Elapsed" in (tmp_path / "sacct_calls.txt").read_text()


def test_t3_job1_submits(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "1"], dry=False,
                FAKE_SACCT=sacct(*USE, ("exp01-P3C7-j0", "COMPLETED", "00:30:00")))
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[-1] == "exp01-P3C7-j1 7001"
    assert t.sbatch_calls() == ["--job-name exp01-P3C7-j1 --time 02:18:00 experiments/exp01_pilot/p3c7.sbatch 1"]
    assert "REMINDER: job 1 only after job 0's outputs have been read" in res.stdout
    for line in (tmp_path / "git_calls.txt").read_text().splitlines():
        assert not {"pull", "fetch"} & set(line.split()), line


def test_t3_job2(tmp_path):
    t = Tree(tmp_path)
    j1 = ("exp01-P3C7-j1", "COMPLETED", "02:00:00")
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2"], FAKE_SACCT=sacct(*USE, j1))
    assert res.returncode == 0, res.stderr
    assert "job 1: 50000002" in res.stdout and "REMINDER: job 2 only if job 1 passed" in res.stdout
    assert submitted(t, res) == [["--job-name", "exp01-P3C7-j2", "--time", "01:17:00",
                                  "experiments/exp01_pilot/p3c7.sbatch", "2", "50000002"]]
    # Two job-1 rows: the id must be given, and it is checked against its row.
    two = sacct(*USE, ("exp01-P3C7-j1", "CANCELLED by 1", "00:01:00"), j1)
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2"], FAKE_SACCT=two)
    assert res.returncode == 1 and "give job 1's id" in res.stderr and t.dry_lines(res) == []
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2", "50000003"], FAKE_SACCT=two)
    assert res.returncode == 0 and submitted(t, res)[0][-1] == "50000003"
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2", "50000001"], FAKE_SACCT=two)
    assert res.returncode == 1 and "is not an exp01-P3C7-j1 row" in res.stderr


def test_t3_job2_before_job1_ended(tmp_path):
    t = Tree(tmp_path)
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2"], dry=dry,
                    FAKE_SACCT=sacct(*USE, ("exp01-P3C7-j1", "RUNNING", "00:10:00")))
        assert res.returncode == 1 and "job 1 has not ended" in res.stderr and t.dry_lines(res) == []
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2"], dry=False, FAKE_SACCT=sacct(*USE))
    assert res.returncode == 1 and "no exp01-P3C7-j1 job in sacct" in res.stderr
    assert t.sbatch_calls() == []


def test_t3_job2_dry_run_with_a_long_sacct_output(tmp_path):
    """A job-1 row early in a long sacct output (over 64 KB) is found in a DRY_RUN too: no placeholder (review of
    4c56b3c: no pipe into grep -q under pipefail)."""
    t = Tree(tmp_path)
    rows = [("exp01-P3C7-j1", "RUNNING", "00:10:00")] + [("interactive", "COMPLETED", "00:00:01")] * 3000
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2"], FAKE_SACCT=sacct(*USE, *rows))
    assert res.returncode == 1 and "job 1 has not ended" in res.stderr and "<job1id>" not in res.stdout


def test_t3_job2_dry_run_placeholder(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "2"], FAKE_SACCT=sacct(*USE))
    assert res.returncode == 0, res.stderr
    assert "DRY_RUN: no exp01-P3C7-j1 job in sacct; job 1's id is shown as <job1id>" in res.stdout
    assert submitted(t, res) == [["--job-name", "exp01-P3C7-j2", "--time", "01:17:00",
                                  "experiments/exp01_pilot/p3c7.sbatch", "2", "<job1id>"]]


@pytest.mark.parametrize("env, message", [
    (dict(FAKE_DIRTY="1"), "not clean"), (dict(FAKE_CODE_DIFF="1"), "differ from f54abb7"),
    (dict(FAKE_QUEUE="  49600001        exp01-P5-U8-adamw  RUNNING      12:00"), "in the queue"),
    (dict(FAKE_QUEUE="  49600002            exp01-P3C7-j0  PENDING       0:00"), "in the queue"),
    (dict(FAKE_QUEUE="  49600003         exp01-P5-s1-soap CONFIGURING    0:01"), "in the queue"),
    (dict(FAKE_QUEUE="  49600004            exp01-P3C7-j1 COMPLETING  2:10:00"), "in the queue"),
    (dict(FAKE_P5_UNTRACKED="1"), "not tracked"), (dict(FAKE_P5_CHANGED="1"), "differs from HEAD")])
def test_t3_refuses(tmp_path, env, message):
    t = Tree(tmp_path)
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "0"], dry=dry, FAKE_SACCT=sacct(*USE), **env)
        assert res.returncode == 1 and message in res.stderr and "sbatch" not in res.stdout
    assert t.sbatch_calls() == []


@pytest.mark.parametrize("case, message", [("missing", "is missing"), ("stage1", "stage 1"),
                                           ("decide", "verdict 'DECIDE'"), ("broken", "not readable")])
def test_t3_refuses_without_final_p5_verdict(tmp_path, case, message):
    t = Tree(tmp_path)
    path = t.repo / "experiments" / "exp01_pilot" / "results" / "p5_verdict.json"
    if case == "missing":
        path.unlink()
    elif case == "stage1":
        t.verdict(stage=1, verdict="COMPLETE")
    elif case == "decide":
        t.verdict(stage=2, verdict="DECIDE")
    else:
        path.write_text("{")
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "1"], dry=False, FAKE_SACCT=sacct(*USE))
    assert res.returncode == 1 and message in res.stderr and "final P5 verdict is not committed" in res.stderr
    assert t.sbatch_calls() == [] and not (tmp_path / "sacct_calls.txt").exists()


def test_t3_budget_refuses(tmp_path):
    t = Tree(tmp_path)
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "1"], dry=dry,
                    FAKE_SACCT=sacct(*USE, ("exp01-P5-U8-adamw-B1024", "COMPLETED", "1-04:00:00")))
        assert res.returncode == 1 and "budget: REFUSED" in res.stdout and "nothing is submitted" in res.stderr
    assert t.sbatch_calls() == []


def test_t3_job2_out_of_plan(tmp_path):
    """Sec. 9 Q6 (a): job 1 fits only without job 2: submitted, job 2 printed as out of plan."""
    t = Tree(tmp_path)
    # use 60.43 + 2 x (4.4228 + 26.2667) = 121.81 SU: + job 1 (2.59) fits, + job 2 (1.25) does not.
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "1"],
                FAKE_SACCT=sacct(*USE, ("exp01-P5-U8-adamw-B1024", "COMPLETED", "1-02:16:00")))
    assert res.returncode == 0, res.stderr
    assert "job 2: out of plan (budget; spec 3-9 sec. 8 Q1 (a), sec. 9 Q6 (a))" in res.stdout
    assert "pilot rule without job 2:" in res.stdout and len(submitted(t, res)) == 1


@pytest.mark.parametrize("args", [["3"], ["0", "1"], ["2", "x"], ["2", "0123"], ["1", "--force"], []])
def test_t3_refuses_arguments(tmp_path, args):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", *args], FAKE_SACCT=sacct(*USE))
    assert res.returncode == 1 and "usage" in res.stderr and t.dry_lines(res) == []
    assert not (tmp_path / "sacct_calls.txt").exists()


def test_t3_logs_missing(tmp_path):
    t = Tree(tmp_path)
    (t.repo / "logs").rmdir()
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "0"])
    assert res.returncode == 1 and "logs/ is missing" in res.stderr


def test_t3_sacct_and_sbatch_fail(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "0"], dry=False, FAKE_SACCT_FAIL="1")
    assert res.returncode == 1 and "sacct failed; nothing is submitted" in res.stderr and t.sbatch_calls() == []
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "0"], dry=False, FAKE_SACCT=sacct(*USE),
                FAKE_SBATCH_FAIL="1")
    assert res.returncode == 1 and "sbatch failed for exp01-P3C7-j0" in res.stderr


def test_t3_other_queue_jobs_do_not_block(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p3c7_submit.sh", "0"], FAKE_SACCT=sacct(*USE),
                FAKE_QUEUE="  49600009          interactive  RUNNING       1:00")
    assert res.returncode == 0, res.stderr


# ----------------------------------------------------------------------------- T6: train.py on the CPU

SEQ_LEN = 16
N_TRAIN_SEQ = 1024  # S = 250 updates of B = 4 need 1,000 sequences; train.py refuses repeated data (lines 472-475)
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
# The tiny model has P = 18,528; B = 4, L = 16 and OT 0.0432 give S = 250, K = 25 (decay 226-250); SOAP and KL-SOAP
# refresh at 231 and 241 in the decay. R1 saves every 2 updates, so that 236 is a save; 236 lies between the refreshes
# and is not a token point (the token points skip u = 1, 6, 11, ...). The evaluation points (D = 20) after 236 are 238
# and 250.
OT_S250, RESUME = "0.0432", 236
T6_TAGS = {"R0": ("0", "5"), "R1": ("2", "5"), "R2": ("0", "0"), "R3": ("2", "5")}  # --save-every, --diag-every
TRAIN_LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")  # the P2 LRs
SLURM_PREFIX = ("SLURM_", "SLURMD_")


@pytest.fixture(scope="module")
def T():
    return load_module(REPO / "scripts" / "train.py", "train_for_p3c7")


@pytest.fixture(scope="module")
def C():
    return load_module(JOBS_DIR / "p3c7_compare.py", "p3c7_compare_for_t6")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """The generator of tests/test_diagnostics.py, with enough training sequences for S = 250 without repetition."""
    path = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rng.integers(0, 32, N_TRAIN_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, 20 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


def t6_argv(data_dir, tmp, method, tag):
    save_every, diag = T6_TAGS[tag]
    argv = [sys.executable, str(REPO / "scripts" / "train.py"), "--experiment", "exp02", "--wandb-group", "exp02-t",
            "--role", "test", "--seed", "7", "--seed-role", "test", "--horizon-ot", OT_S250, "--est-gpu-hours", "0.01",
            "--cap-gpu-hours", "1", "--global-batch", "4", "--micro-batch", "2", "--optimizer", method, "--lr",
            TRAIN_LR[method], "--eval-seqs", "4", "--eval-divisions", "20", "--warmup-steps", "2", "--decay-frac",
            "0.10", "--final-lr-frac", "0", "--clip-norm", "1.0", "--deterministic", "--save-final", "--no-wandb",
            "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"), "--ckpt-dir", str(tmp / "ckpt"),
            "--run-id", f"{method}_{tag}", "--save-every", save_every, "--diag-every", diag, *TINY_MODEL]
    if tag == "R3":
        argv += ["--resume", str(tmp / "ckpt" / f"{method}_R1" / f"step_{RESUME:07d}.pt")]
    return argv


def child_env(method):
    env = {k: v for k, v in os.environ.items() if not k.startswith(SLURM_PREFIX)}
    if method == "klsoap":
        env["TORCH_COMPILE_DISABLE"] = "1"  # eager kl_opt.py, as tests/test_klsoap.py
    return env


def assert_same(a, b):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


def points_of(path):
    return {e["step"]: e["val/loss"] for e in map(json.loads, path.read_text().splitlines()) if e["kind"] == "point"}


@pytest.mark.parametrize("method", METHODS)
def test_t6_bit_identity_on_the_cpu(data_dir, tmp_path, T, C, method):
    S, K = T.horizon_steps(18_528, 4, SEQ_LEN, float(OT_S250), 0.10)
    assert (S, K) == (250, 25)
    points = T.token_points(S * 4 * SEQ_LEN, 4 * SEQ_LEN)
    assert RESUME % int(T6_TAGS["R1"][0]) == 0 and S - K < RESUME and RESUME not in points
    assert 231 < RESUME < 241 and (231 - 1) % 10 == (241 - 1) % 10 == 0
    assert sorted(u for u in T.token_points(S * 4 * SEQ_LEN, 4 * SEQ_LEN, 20) if u > RESUME) == [238, 250]
    started = time.time()
    for tag in ("R0", "R1", "R2", "R3"):
        res = subprocess.run(t6_argv(data_dir, tmp_path, method, tag), capture_output=True, text=True, cwd=tmp_path,
                             env=child_env(method))
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    seconds = time.time() - started
    run = {}
    for tag in ("R0", "R1", "R2", "R3"):
        d = tmp_path / "ckpt" / f"{method}_{tag}"
        led = json.loads((tmp_path / "ledger" / f"{method}_{tag}.json").read_text())
        run[tag] = dict(ck=torch.load(d / "final.pt", map_location="cpu", weights_only=False), led=led,
                        norms=np.load(d / "grad_norms.npy"), points=points_of(d / "eval_curve.jsonl"))
        assert led["status"] == "complete" and led["throughput"]["steps_done"] == S
    assert run["R3"]["led"]["grad_norms_first_step"] == RESUME + 1 and run["R3"]["norms"].shape == (S - RESUME,)
    assert sorted(run["R3"]["points"]) == [238, 250] and len(run["R0"]["points"]) == 20
    assert sorted(p.name for p in (tmp_path / "ckpt" / f"{method}_R3").glob("step_*.pt")) == [
        f"step_{u:07d}.pt" for u in range(RESUME + 2, S, 2)]
    for x, y in (("R1", "R0"), ("R2", "R0"), ("R3", "R1"), ("R3", "R0")):
        a, b = run[x], run[y]
        assert_same(a["ck"]["model"], b["ck"]["model"])
        assert_same(a["ck"]["optimizer"], b["ck"]["optimizer"])
        s = C.compare_checkpoints(a["ck"], b["ck"], require_cuda=False)
        assert s["equal"] and s["bit_identical"] and s["n_different"] == 0, (x, y, s["first_difference"])
        assert s["items"] == C.independent_counts(a["ck"])
        assert {u: a["points"][u] for u in a["points"] if u in b["points"]} == {
            u: b["points"][u] for u in a["points"] if u in b["points"]}
        assert a["led"]["final_val_loss_full_fp32"] == b["led"]["final_val_loss_full_fp32"] is not None
        fa, fb = a["led"]["grad_norms_first_step"], b["led"]["grad_norms_first_step"]
        lo = max(fa, fb)
        assert np.array_equal(a["norms"][lo - fa:], b["norms"][lo - fb:])
    # The self-test of p3c7_compare.py on R0 (the torch RNG state of a CPU checkpoint in place of the CUDA one).
    st = C.self_test(run["R0"]["ck"], torch.load(tmp_path / "ckpt" / f"{method}_R0" / "final.pt", map_location="cpu",
                                                 weights_only=False), method, require_cuda=False)
    assert st["passed"] and [c["part"] for c in st["changes"]] == ["model", "optimizer", "rng"]
    key = {"adamw": "exp_avg_sq", "muon": "momentum_buffer"}.get(method, "Q")
    assert f".{key}" in st["changes"][1]["path"] and st["changes"][2]["path"] == "rng.torch"
    print(f"T6 {method}: 4 train.py processes in {seconds:.1f} s")
