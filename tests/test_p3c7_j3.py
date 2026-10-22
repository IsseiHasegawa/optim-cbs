"""Tests for spec 3-18 (specs/exp01/3-18_p3c7_job3.md sec. 6, T1-T7, with the implementation-plan review of 2026-10-22):
P3-C7 job 3 (P3C7-C2).

T1: the run list and budget (p3c7_j3_runs.py) against a table written here from spec 3-18 sec. 2 and the README section.
T2 and T3: the job script and the submission, run from a fake repository root under a fake $PROJECT with stand-ins for
git, nvidia-smi, squeue, sacct, sbatch and sha256sum, and a fake python that runs p3c7_runs.py and p3c7_j3_runs.py with
this interpreter and logs every other call (nothing is submitted, trained or compared; as tests/test_p3c7_jobs.py).
T4: p3c7_j3_compare.py on synthetic checkpoints shaped as train.py's (the builder of tests/test_p3c7_check.py).
T5: p3c7_j3_check.py on synthetic copies of jobs 1 and 3: job 1's copy from the builder of tests/test_p3c7_check.py,
job 3's compare JSON written by p3c7_j3_compare itself; the code checks are replaced by stand-ins (the real ones run
git).
T6: train.py unchanged, in separate processes on the CPU (tiny model, generator data of tests/test_diagnostics.py, fp32,
--deterministic, --no-compile, TORCH_COMPILE_DISABLE=1, KL-SOAP). A failure in (a) or (b) is a train.py finding: stop
and report (train.py is not changed).
T7: the installed torch and the one-line check of the job script.
"""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
sys.path.insert(0, str(JOBS_DIR))
import p3c7_j3_runs as J  # noqa: E402
import p3c7_j3_compare as M  # noqa: E402
import p3c7_j3_check as X  # noqa: E402

R, C = J.R, M.C
COMMIT, ANALYSIS = "f" * 40, "a" * 40
J1, J3 = "49700001", "49700003"
JOB_ID = "4243"  # job 3's id in T2 and T3
PY = "<PROJECT>/envs/soap/bin/python"
ENV_S = "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TC = load_module(REPO / "tests" / "test_p3c7_check.py", "test_p3c7_check_for_j3")  # its builders, not its tests


def rid(tag, job_id):
    method = "klsoap"
    return f"exp01-pilot-P3C7_{method}_B64_ot0.04_s101_j{job_id}_{tag}"


# ----------------------------------------------------------------------------- T1: p3c7_j3_runs.py

# Job 1's KL-SOAP R1 command (README "P3-C7 GPU check ...: setup", "Setting"; job 1's est / cap 0.10 / 0.15), written
# out here, and R3's (0.03 / 0.04, resuming R1 of job 1).
R1_ARGV = [PY, "scripts/train.py", "--optimizer", "klsoap", "--lr", "0.00173205", "--global-batch", "64",
           "--micro-batch", "32", "--cap-gpu-hours", "0.15", "--est-gpu-hours", "0.10", "--run-tag", "R1",
           "--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development", "--wandb-group",
           "exp01-pilot-P3C7", "--data-dir", "<PROJECT>/data/fineweb_edu_gpt2_7B", "--ckpt-dir",
           "<PROJECT>/exp01/P3C7/ckpt", "--horizon-ot", "0.04", "--warmup-steps", "20", "--decay-frac", "0.10",
           "--final-lr-frac", "0", "--eval-divisions", "20", "--eval-seqs", "256", "--eval-precision", "bf16",
           "--no-eval-compile", "--precision", "bf16", "--compile", "--deterministic", "--clip-norm",
           "19.785115694999902", "--save-final", "--save-every", "25", "--diag-every", "5"]


def job1_argv(tag, job1_id):
    argv = list(R1_ARGV)
    if tag == "R3":
        argv[argv.index("--cap-gpu-hours") + 1], argv[argv.index("--est-gpu-hours") + 1] = "0.04", "0.03"
        argv[argv.index("--run-tag") + 1] = "R3"
        argv += ["--resume", f"<PROJECT>/exp01/P3C7/ckpt/{rid('R1', job1_id)}/step_0000375.pt"]
    return argv


# Spec 3-18 sec. 2 and README "Runs", "Cost and budget": n, the job-1 run it starts from, est, cap, the values that
# replace (or are added to) job 1's command, and whether the S environment is set. "J1R1": job 1's R1
# step_0000375.pt; "S1": this job's S1 step_0000375.pt.
TABLE = {"Z": (1, "R1", "0.16", "0.23", {"--save-every": "0", "--max-steps": "375", "--resume": "J1R1"}, False),
         "Y0": (2, "R1", "0.09", "0.14", {"--save-every": "375", "--max-steps": "376"}, False),
         "Y1": (3, "R1", "0.09", "0.14", {"--save-every": "376", "--max-steps": "381"}, False),
         "Y3": (4, "R1", "0.02", "0.03", {"--save-every": "376", "--max-steps": "381", "--resume": "J1R1"}, False),
         "S1": (5, "R1", "0.10", "0.15", {}, True),
         "S3": (6, "R3", "0.03", "0.04", {"--resume": "S1"}, True)}
TAGS = tuple(TABLE)


def expected_cmd(tag, job_id=J3, job1_id=J1):
    n, base, est, cap, repl, env = TABLE[tag]
    argv = job1_argv(base, job1_id)
    paths = dict(J1R1=f"<PROJECT>/exp01/P3C7/ckpt/{rid('R1', job1_id)}/step_0000375.pt",
                 S1=f"<PROJECT>/exp01/P3C7/ckpt/{rid('S1', job_id)}/step_0000375.pt")
    values = {"--run-tag": tag, "--cap-gpu-hours": cap, "--est-gpu-hours": est,
              **{k: paths.get(v, v) if k == "--resume" else v for k, v in repl.items()}}
    for option, value in values.items():
        if option in argv:
            argv[argv.index(option) + 1] = value
        else:
            argv += [option, value]
    return (["env", ENV_S] if env else []) + argv


def test_t1_commands():
    for tag in TAGS:
        run = J.find(tag)
        got = J.train_argv(run, J3, J1, "<PROJECT>")
        assert got == expected_cmd(tag), tag
        options = [a for a in got if a.startswith("--")]
        assert len(options) == len(set(options)), tag
        assert (got[:2] == ["env", ENV_S]) == (tag in ("S1", "S3")) and got.count(ENV_S) == (tag in ("S1", "S3"))
        assert run["n"] == TABLE[tag][0]
    assert [r["tag"] for r in J.RUNS3] == ["Z", "Y0", "Y1", "Y3", "S1", "S3"]
    # Job 1's commands are those of p3c7_runs.train_argv (the base of every job-3 command).
    for tag in ("R1", "R3"):
        assert R.train_argv(R.find_run(1, "klsoap", tag), J1, None, "<PROJECT>") == job1_argv(tag, J1)
    assert J.train_argv(J.find("Z"), "<jobid>", "<job1id>", "<PROJECT>")[-1].endswith(
        f"{rid('R1', '<job1id>')}/step_0000375.pt")
    with pytest.raises(R.RunsError):
        J.put(["--x", "1", "--x", "2"], "--x", "3")


def test_t1_cost_formula_equals_p3c7_runs():
    """The written copy of p3c7_runs.run_seconds against it for every run of jobs 0-2 (spec: KL-SOAP R1 and R3)."""
    for job in (0, 1, 2):
        for r in R.runs_of(job):
            first, last = R.updates(r["tag"])
            assert J.cost_seconds(r["n"], r["method"], first, last, R.TAGS[r["tag"]][1]) == R.run_seconds(r), r
    for tag in ("R1", "R3"):
        r = R.find_run(1, "klsoap", tag)
        first, last = R.updates(tag)
        assert J.cost_seconds(r["n"], "klsoap", first, last, 25) == R.run_seconds(r)
    # S1 and S3 have the arguments of R1 and R3 (warm starts): the same seconds.
    assert J.run_seconds(J.find("S1")) == R.run_seconds(R.find_run(1, "klsoap", "R1"))
    assert J.run_seconds(J.find("S3")) == R.run_seconds(R.find_run(1, "klsoap", "R3"))


def test_t1_values():
    assert {r["tag"]: J.est_cap(r) for r in J.RUNS3} == {t: TABLE[t][2:4] for t in TAGS}
    assert J.time_text() == "01:09:00" and f"{J.expected_su():.2f}" == "1.09" and J.caps_centi() == 73
    assert J.n_files() == 26 and f"{J.storage_gb():.1f}" == "19.4"
    assert {r["tag"]: J.updates(r) for r in J.RUNS3} == dict(Z=(376, 375), Y0=(1, 376), Y1=(1, 381), Y3=(376, 381),
                                                             S1=(1, 408), S3=(376, 408))
    assert {r["tag"]: J.saves(r) for r in J.RUNS3 if r["tag"] != "S1"} == dict(Z=(), Y0=(375,), Y1=(376,), Y3=(376,),
                                                                              S3=(400,))
    assert J.saves(J.find("S1")) == tuple(range(25, 401, 25))
    assert J.eval_points(J.find("Z")) == () and J.eval_points(J.find("S3")) == (388, 408)
    files = J.files(J3)
    assert len(files) == 21 and len({rel for rel, _ in files}) == 21
    assert files[:3] == [("sacct.txt", "sacct -X -P -S 2026-10-20 -o JobID,JobName,State,ExitCode,Elapsed,NodeList"),
                         (f"slurm/exp01-P3C7-j3-{J3}.out", f"~/soap-cbs/logs/exp01-P3C7-j3-{J3}.out"),
                         (f"compare_{J3}.json", f"{R.PROJECT}/exp01/P3C7/compare_{J3}.json")]
    assert (f"ckpt/{rid('Z', J3)}/grad_norms.npy", f"{R.PROJECT}/exp01/P3C7/ckpt/{rid('Z', J3)}/grad_norms.npy") in files
    want = dict(Z=(375, 0, "J1R1"), Y0=(376, 375, None), Y1=(381, 376, None), Y3=(381, 376, "J1R1"), S1=(408, 25, None),
                S3=(408, 25, "S1"))
    for tag, (max_steps, every, resume) in want.items():
        path = {None: None, "J1R1": f"/P/exp01/P3C7/ckpt/{rid('R1', J1)}/step_0000375.pt",
                "S1": f"/P/exp01/P3C7/ckpt/{rid('S1', J3)}/step_0000375.pt"}[resume]
        assert J.saved_args(J.find(tag), J3, J1, "/P") == dict(run_id=rid(tag, J3), run_tag=tag, max_steps=max_steps,
                                                               save_every=every, save_final=True, diag_every=5,
                                                               resume=path)
    assert J.compare_argv(J3, J1, "/P") == ["/P/envs/soap/bin/python", "experiments/exp01_pilot/p3c7_j3_compare.py",
                                            J3, J1]


def test_t1_written_values_are_checked(monkeypatch):
    monkeypatch.setitem(J.EST_CAP, "Z", ("0.15", "0.23"))
    with pytest.raises(R.RunsError, match="spec 3-18"):
        J.check_table()


SACCT = "\n".join(["JobID|JobName|State|Elapsed", "1|exp01-P3C7-j1|COMPLETED|00:31:00",
                   "2|exp01-P3C7-diag|COMPLETED|00:02:15", "3|exp01-P3C7-diag|CANCELLED by 1|00:20:00",
                   "4|exp01-P5-x|FAILED|01:00:00", "5|exp01-P3-r1-adamw|COMPLETED|05:00:00", "6|other|COMPLETED|10:00:00"])


def test_t1_budget():
    rows = R.parse_sacct(SACCT)
    res = J.budget(rows)
    hours = (31 + 2.25 + 20 + 60) / 60  # every COUNTED row in any state; P3 rows are in the 60.43
    assert res["use"]["sacct_rows"] == 4 and res["use"]["sacct_gpu_hours"] == pytest.approx(hours)
    assert res["use"]["total"] == pytest.approx(60.43 + 2 * hours) and res["reserve"] == 0.0
    assert res["total"] == pytest.approx(60.43 + 2 * hours + J.expected_su()) and res["passes"]
    lines, passes = J.plan(rows)
    assert passes and lines[-1] == "submit exp01-P3C7-j3 01:09:00" and "budget: PASS" in lines
    assert any(x.startswith("caps of job 3: 0.73 GPU-h = 1.46 SU") for x in lines)
    assert any(x.startswith("storage: ~19.4 GB") for x in lines)
    lines, passes = J.plan(R.parse_sacct("JobID|JobName|State|Elapsed\n9|exp01-P4-x|COMPLETED|1-08:00:00"))
    assert not passes and "budget: REFUSED" in lines  # 60.43 + 64 + 1.09 > 125


def sums_file(job1_id=J1, extra=(), drop=()):
    """The checksum file of G13 as it was written (implementation-plan review Q2): per method, R0, R1 and R3 final.pt
    and R1 step_0000375.pt, as `<sha256>  <run_id>/<file>` relative to $PROJECT/exp01/P3C7/ckpt."""
    lines = []
    for i, m in enumerate(("adamw", "soap", "muon", "klsoap")):
        for tag, name in (("R0", "final.pt"), ("R1", "final.pt"), ("R3", "final.pt"), ("R1", "step_0000375.pt")):
            path = f"exp01-pilot-P3C7_{m}_B64_ot0.04_s101_j{job1_id}_{tag}/{name}"
            if path not in drop:
                lines.append(f"{hashlib.sha256(path.encode()).hexdigest()}  {path}")
    return ("\n".join(lines + list(extra)) + "\n").encode()


def test_t1_sums():
    data = sums_file()
    got = J.sums_lines(data, J1, sha256=hashlib.sha256(data).hexdigest())
    assert [x.split("  ")[1] for x in got] == [f"{rid(t, J1)}/{n}" for t, n in (
        ("R0", "final.pt"), ("R1", "final.pt"), ("R3", "final.pt"), ("R1", "step_0000375.pt"))]
    assert got == data.decode().splitlines()[-4:]  # KL-SOAP: the last four lines
    with pytest.raises(R.RunsError, match="SHA-256"):
        J.sums_lines(data, J1)  # the real file's SHA-256 (notebook 2026-10-22) is required by default
    for bad in (sums_file(drop=(f"{rid('R3', J1)}/final.pt",)),
                sums_file(extra=(data.decode().splitlines()[-1],)),
                sums_file(job1_id="49700009")):
        with pytest.raises(R.RunsError, match="once"):
            J.sums_lines(bad, J1, sha256=hashlib.sha256(bad).hexdigest())


def test_t1_command_line(tmp_path, monkeypatch, capsys):
    assert J.main(["rows"]) == 0 and "# time 01:09:00" in capsys.readouterr().out
    monkeypatch.setenv("PROJECT", "/P")
    assert J.main(["runs", J3, J1]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [x.split("\t")[1] for x in lines] == list(TAGS)
    assert [x.split("\t")[3] for x in lines] == ["-"] * 4 + [ENV_S] * 2
    assert lines[5].split("\t")[2] == f"/P/exp01/P3C7/ckpt/{rid('S1', J3)}/step_0000375.pt"
    assert J.main(["argv", "5", J3, J1]) == 0
    assert capsys.readouterr().out.splitlines()[:3] == ["env", ENV_S, "/P/envs/soap/bin/python"]
    assert J.main(["files", J3]) == 0 and len(capsys.readouterr().out.splitlines()) == 21
    path = tmp_path / "sums.txt"
    path.write_bytes(sums_file())
    assert J.main(["sums", J1, str(path)]) == 1 and "SHA-256" in capsys.readouterr().err
    assert J.main(["argv", "7", J3, J1]) == 1 and J.main(["runs", J3]) == 1 and J.main(["runs", "x", J1]) == 1


# ----------------------------------------------------------------------------- T2, T3: the job script and submission

FAKE_GIT = """#!/bin/sh
echo "$*" >> "$GITCALLS"
args=" $* "
case "$args" in
    *" rev-parse "*) echo COMMIT; exit 0 ;;
    *" status "*) [ -n "$FAKE_DIRTY" ] && echo "?? x"; exit 0 ;;
    *" log "*) echo "COMMIT Thu Oct 22 17:00:00 2026 -0400"; exit 0 ;;
    *" diff --quiet f54abb7 "*) exit ${FAKE_CODE_DIFF:-0} ;;
    *" diff --quiet 5aa8058 "*) exit ${FAKE_P3C7_DIFF:-0} ;;
    *" ls-files --error-unmatch "*) exit ${FAKE_P5_UNTRACKED:-0} ;;
    *" diff --quiet HEAD "*) exit ${FAKE_P5_CHANGED:-0} ;;
esac
exit 0
""".replace("COMMIT", COMMIT)
FAKE_PYTHON = """#!/bin/sh
# Every call is logged with "-" if TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES is not set, else "set=<value>": the run-list
# calls in list_calls.txt, every other call in calls.txt.
if [ -n "${TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES+x}" ]; then m="set=$TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES"; else m=-; fi
case "$1" in
    *p3c7_runs.py) echo "$m $*" >> "$PROJECT/list_calls.txt"; exec REALPY "$@" ;;
    *p3c7_j3_runs.py)
        if [ "$2" != sums ]; then echo "$m $*" >> "$PROJECT/list_calls.txt"; exec REALPY "$@"; fi ;;
esac
echo "$m $*" >> "$PROJECT/calls.txt"
case "$1" in
    *p3c7_j3_runs.py)
        [ -n "$FAKE_REAL_SUMS" ] && exec REALPY "$@"
        [ -n "$FAKE_SUMS_FAIL" ] && { echo "ERROR: the checksum file has SHA-256 x" >&2; exit 1; }
        grep -F _klsoap_ "$4"; exit 0 ;;
    -c) if [ "$TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES" = 0 ]; then v=False; else v=True; fi
        echo "$3: automatic_dynamic_shapes $v"; exit 0 ;;
    scripts/train.py)
        for a in "$@"; do [ "$prev" = --run-tag ] && tag=$a; prev=$a; done
        [ -n "$FAKE_FAIL_TAG" ] && [ "$tag" = "$FAKE_FAIL_TAG" ] && exit 7
        exit 0 ;;
    *p3c7_j3_compare.py) exit ${FAKE_COMPARE_EXIT:-0} ;;
esac
exit 0
""".replace("REALPY", sys.executable)
FAKE_SHA256SUM = """#!/bin/sh
echo "$(pwd -P) $*" >> "$PROJECT/sha_calls.txt"
while read -r h p; do echo "$h  $p" >> "$PROJECT/sha_stdin.txt"; echo "$p: OK"; done
[ -n "$FAKE_SHA_FAIL" ] && { echo "sha256sum: WARNING: 1 computed checksum did NOT match"; exit 1; }
exit 0
"""
FAKE_SQUEUE = """#!/bin/sh
echo "     JOBID                     NAME    STATE       TIME"
[ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE"
exit 0
"""
FAKE_SACCT = """#!/bin/sh
[ -n "$FAKE_SACCT_FAIL" ] && { echo "sacct: error: slurmdbd unreachable" >&2; exit 1; }
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
echo "Submitted batch job 7003"
"""
SACCT_J1 = f"{J1}|exp01-P3C7-j1|COMPLETED|00:31:00"


class Tree:
    """A repository root with the committed final P5 verdict, a $PROJECT with job 1's checksum file, and a bin/ of
    stand-ins."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.repo, self.bin, self.project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
        jobs = self.repo / "experiments" / "exp01_pilot"
        (jobs / "results").mkdir(parents=True)
        for name in ("p3c7_j3.sbatch", "p3c7_j3_submit.sh", "p3c7_j3_runs.py", "p3c7_runs.py"):
            shutil.copy(JOBS_DIR / name, jobs)
        (jobs / "results" / "p5_verdict.json").write_text(json.dumps(dict(
            script="experiments/exp01_pilot/p5_check.py", stage=2, commit="c" * 40,
            values=dict(line="P5: COMPLETE", verdict="COMPLETE"))))
        for rel in ("scripts/train.py", "third_party/kl_opt.py"):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text("")
        (self.repo / "logs").mkdir()
        self.bin.mkdir()
        self.out = self.project / "exp01" / "P3C7"
        (self.out / "ckpt").mkdir(parents=True)
        (self.out / J.SUMS_FILE).write_bytes(sums_file())
        py = self.project / "envs" / "soap" / "bin" / "python"
        py.parent.mkdir(parents=True)
        for path, body in ((self.bin / "git", FAKE_GIT), (self.bin / "nvidia-smi", "#!/bin/sh\necho 'NVIDIA H100'\n"),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sacct", FAKE_SACCT),
                           (self.bin / "sbatch", FAKE_SBATCH), (self.bin / "sha256sum", FAKE_SHA256SUM),
                           (py, FAKE_PYTHON)):
            path.write_text(body)
            path.chmod(0o755)

    def checkpoint(self, tag, job_id, step=375):
        d = self.out / "ckpt" / rid(tag, job_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"step_{step:07d}.pt").write_bytes(b"x")

    def run(self, args, dry=True, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TORCH", "TRITON", "SLURM"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(self.project),
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"),
                   GITCALLS=str(self.tmp / "git_calls.txt"))
        env.update(extra)
        env = {k: v for k, v in env.items() if v is not None}  # None: the variable is not set
        env.pop("DRY_RUN", None)
        if dry:
            env["DRY_RUN"] = "1"
        return subprocess.run(["/bin/bash", *args], capture_output=True, text=True, env=env, cwd=self.repo)

    def text(self, name):
        path = self.project / name
        return path.read_text().splitlines() if path.exists() else []

    def placeholder(self, text):
        return text.replace(str(self.project), "<PROJECT>")

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []


SBATCH = "experiments/exp01_pilot/p3c7_j3.sbatch"
SUBMIT = "experiments/exp01_pilot/p3c7_j3_submit.sh"
ENV_CHECK = ('import sys, torch._dynamo.config as c; print(sys.argv[1] + ": automatic_dynamic_shapes", '
             'c.automatic_dynamic_shapes)')


@pytest.mark.parametrize("name", ["p3c7_j3.sbatch", "p3c7_j3_submit.sh"])
def test_t2_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(JOBS_DIR / name)]).returncode == 0


def test_t2_headers():
    lines = (JOBS_DIR / "p3c7_j3.sbatch").read_text().splitlines()
    for line in ("#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --output=logs/%x-%j.out",
                 "#SBATCH --no-requeue", "set -euo pipefail", "export WANDB_DIR=$PROJECT/wandb  # W&B working files "
                 "outside the repository", f"ENV_CHECK='{ENV_CHECK}'"):
        assert line in lines, line
    head = "\n".join(lines[:12])
    assert "47d96d2" in head and "spec 3-18" in head


def test_t2_dry_run(tmp_path):
    """The checksum command, the two env checks, the six commands in order (the environment exactly on S1 and S3) and
    the compare command; nothing runs and nothing is created."""
    t = Tree(tmp_path)
    res = t.run([SBATCH, J1])
    assert res.returncode == 0, res.stderr
    out = [t.placeholder(x) for x in res.stdout.splitlines()]
    assert out[0].startswith(f"job {JOB_ID} on ") and out[0].endswith(f", commit {COMMIT}")
    assert out.count("environ begin") == out.count("environ end") == 1
    sums = f"<PROJECT>/exp01/P3C7/{J.SUMS_FILE}"
    assert [x for x in out if x.startswith("DRY_RUN: checksum:")] == [
        f"DRY_RUN: checksum: {PY} experiments/exp01_pilot/p3c7_j3_runs.py sums {J1} {sums} | "
        f"(cd <PROJECT>/exp01/P3C7/ckpt && sha256sum -c -)"]
    checks = [shlex.split(x[len("DRY_RUN: env check: "):]) for x in out if x.startswith("DRY_RUN: env check: ")]
    assert checks == [[PY, "-c", ENV_CHECK, "env default"], ["env", ENV_S, PY, "-c", ENV_CHECK, "env S"]]
    cmds = [shlex.split(x[len("DRY_RUN: "):]) for x in out if x.startswith("DRY_RUN: ")
            and not x.startswith(("DRY_RUN: checksum:", "DRY_RUN: env check:", "DRY_RUN: nothing"))]
    assert cmds == [expected_cmd(t_, JOB_ID) for t_ in TAGS] + [
        [PY, "experiments/exp01_pilot/p3c7_j3_compare.py", JOB_ID, J1]]
    assert [c[:2] == ["env", ENV_S] for c in cmds[:6]] == [False] * 4 + [True] * 2
    assert out[-1] == "DRY_RUN: nothing was run" and not any(x.startswith(("cmd ", "run ", "checks passed")) for x in out)
    assert t.text("calls.txt") == [] and t.text("sha_calls.txt") == []
    assert not (t.project / "wandb").exists() and sorted(p.name for p in t.out.iterdir()) == ["ckpt", J.SUMS_FILE]


def test_t2_dry_run_placeholder(tmp_path):
    t = Tree(tmp_path)
    res = t.run([SBATCH], SLURM_JOB_ID=None)
    assert res.returncode == 0, res.stderr
    out = [t.placeholder(x) for x in res.stdout.splitlines()]
    z = next(shlex.split(x[len("DRY_RUN: "):]) for x in out if "--run-tag Z" in x)
    assert z == expected_cmd("Z", "<jobid>", "<job1id>")
    assert out[0].startswith("job <jobid> on ")


@pytest.mark.parametrize("args", [["x"], ["0123"], [J1, J1]])
def test_t2_refuses_arguments(tmp_path, args):
    t = Tree(tmp_path)
    res = t.run([SBATCH, *args])
    assert res.returncode == 1 and "usage" in res.stderr and "DRY_RUN:" not in res.stdout


def test_t2_needs_job1_id_outside_dry_run(tmp_path):
    t = Tree(tmp_path)
    res = t.run([SBATCH], dry=False, SLURM_JOB_NAME="exp01-P3C7-j3")
    assert res.returncode == 1 and "usage" in res.stderr and t.text("calls.txt") == []


@pytest.mark.parametrize("env, code, message", [
    (dict(SLURM_JOB_NAME="p3c7_j3.sbatch"), 1, "is not exp01-P3C7-j3"),
    (dict(FAKE_DIRTY="1"), 1, "not clean"),
    (dict(FAKE_CODE_DIFF="1"), 2, "differ from f54abb7"),
    (dict(FAKE_P3C7_DIFF="1"), 2, "differ from 5aa8058"),
    (dict(FAKE_SUMS_FAIL="1"), 2, "cannot be taken"),
    (dict(FAKE_SHA_FAIL="1"), 2, "checkpoints differ")])
def test_t2_refusals(tmp_path, env, code, message):
    t = Tree(tmp_path)
    env = {"SLURM_JOB_NAME": "exp01-P3C7-j3", **env}
    res = t.run([SBATCH, J1], dry=False, **env)
    assert res.returncode == code and message in res.stderr, res.stderr
    assert not any(" scripts/train.py" in x for x in t.text("calls.txt")) and "checks passed" not in res.stdout


def test_t2_kl_opt_missing(tmp_path):
    t = Tree(tmp_path)
    (t.repo / "third_party" / "kl_opt.py").unlink()
    res = t.run([SBATCH, J1], dry=False, SLURM_JOB_NAME="exp01-P3C7-j3")
    assert res.returncode == 1 and "kl_opt.py missing" in res.stderr and t.text("calls.txt") == []


def call_kind(line):
    """(what, mark) of a line of the fake python's calls.txt."""
    mark, rest = line.split(" ", 1)
    if rest.startswith("-c "):
        return "check " + " ".join(rest.split(" ")[-2:]), mark
    if rest.startswith("scripts/train.py"):
        return "train " + rest.split("--run-tag ")[1].split(" ")[0], mark
    for what in ("sums", "compare"):
        if f"p3c7_j3_{'runs.py sums' if what == 'sums' else 'compare.py'}" in rest:
            return what, mark
    return rest, mark


def run_job(t, **env):
    t.checkpoint("R1", J1)
    t.checkpoint("S1", JOB_ID)
    return t.run([SBATCH, J1], dry=False, SLURM_JOB_NAME="exp01-P3C7-j3", **env)


def test_t2_job_log(tmp_path):
    """A run outside DRY_RUN with the fake python: the log lines in order, read back by p3c7_j3_check.parse_log."""
    t = Tree(tmp_path)
    res = run_job(t, TORCH_HOME="/x/torch")
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    names = [f"{rid(tag, J1)}/{n}" for tag, n in (("R0", "final.pt"), ("R1", "final.pt"), ("R3", "final.pt"),
                                                   ("R1", "step_0000375.pt"))]
    # The four KL-SOAP lines go to sha256sum -c - in $PROJECT/exp01/P3C7/ckpt.
    assert t.text("sha_calls.txt") == [f"{(t.out / 'ckpt').resolve()} -c -"]
    assert [x.split("  ")[1] for x in t.text("sha_stdin.txt")] == names
    first_cmd = next(i for i, x in enumerate(out) if x.startswith("cmd "))
    assert out.index("checks passed: tree clean, kl_opt.py present, scripts/ and third_party/ equal to f54abb7, "
                     "p3c7_runs.py p3c7_compare.py p3c7_check.py equal to 5aa8058, job 1's four KL-SOAP checkpoints "
                     "unchanged") < first_cmd
    assert out[out.index("environ begin") + 1] == "environ TORCH_HOME=/x/torch"
    assert out.index("env default: automatic_dynamic_shapes True") < out.index(
        "env S: automatic_dynamic_shapes False") < first_cmd
    runs = [x for x in out if x.startswith(("cmd ", "run "))]
    assert [x.split(" ")[:3] for x in runs] == [y for n, tag in enumerate(TAGS, 1) for y in (
        ["cmd", str(n), tag], ["run", str(n), tag])] + [["cmd", "compare", PY.replace("<PROJECT>", str(t.project))]]
    assert [x for x in out if x.startswith("run ")] == [f"run {n} {tag} klsoap exit 0" for n, tag in enumerate(TAGS, 1)]
    assert out[-1] == "compare exit 0"
    # The variable is set for S1, S3 and the "env S" check only: not for Z, Y0, Y1, Y3, the comparison, the "env
    # default" check, the checksum lines or the run list.
    calls = t.text("calls.txt")
    assert len(calls) == 10 and dict(map(call_kind, calls)) == {
        "sums": "-", "check env default": "-", "check env S": "set=0", "compare": "-", "train Z": "-", "train Y0": "-",
        "train Y1": "-", "train Y3": "-", "train S1": "set=0", "train S3": "set=0"}
    assert t.text("list_calls.txt") and all(x.startswith("- ") for x in t.text("list_calls.txt"))
    log = X.parse_log(res.stdout, "log")
    assert log["cmds"] == {(n, tag): [J.train_argv(J.find(tag), JOB_ID, J1, str(t.project))]
                           for n, tag in enumerate(TAGS, 1)}
    assert log["exits"] == {(n, tag, "klsoap"): [0] for n, tag in enumerate(TAGS, 1)} and log["skipped"] == {}
    assert log["env"] == {"env default": ["automatic_dynamic_shapes True"], "env S": ["automatic_dynamic_shapes False"]}
    assert log["environ"] == {"TORCH_HOME": "/x/torch"} and len(log["checks"]) == 1
    assert log["compare_cmds"] == [J.compare_argv(JOB_ID, J1, str(t.project))] and log["compare_exits"] == [0]
    assert log["commit"][1] == JOB_ID and log["commit"][3] == COMMIT


def test_t2_checksum_with_the_real_sha256sum(tmp_path):
    """The checksum block with the system's sha256sum and the real `p3c7_j3_runs.py sums`: a checksum file of G13's
    form (16 lines relative to $OUT/ckpt; implementation-plan review Q2) whose SHA-256 replaces SUMS_SHA256 in the
    copy under test. One byte changed in a KL-SOAP checkpoint stops the job (exit 2); a change in another method's
    checkpoint does not, since only the four KL-SOAP lines are checked."""
    t = Tree(tmp_path)
    real = shutil.which("sha256sum", path=os.pathsep.join([os.environ["PATH"], "/sbin", "/usr/sbin", "/usr/bin"]))
    assert real, "no sha256sum on this machine"
    (t.bin / "sha256sum").unlink()
    (t.bin / "sha256sum").symlink_to(real)
    lines = []
    for m in ("adamw", "soap", "muon", "klsoap"):
        for tag, name in (("R0", "final.pt"), ("R1", "final.pt"), ("R3", "final.pt"), ("R1", "step_0000375.pt")):
            rel = f"exp01-pilot-P3C7_{m}_B64_ot0.04_s101_j{J1}_{tag}/{name}"
            path = t.out / "ckpt" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{m} {tag} {name}".encode())
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
    data = ("\n".join(lines) + "\n").encode()
    (t.out / J.SUMS_FILE).write_bytes(data)
    runs = t.repo / "experiments" / "exp01_pilot" / "p3c7_j3_runs.py"
    assert runs.read_text().count(J.SUMS_SHA256) == 1
    runs.write_text(runs.read_text().replace(J.SUMS_SHA256, hashlib.sha256(data).hexdigest()))
    t.checkpoint("S1", JOB_ID)

    def job():
        return t.run([SBATCH, J1], dry=False, SLURM_JOB_NAME="exp01-P3C7-j3", FAKE_REAL_SUMS="1")

    res = job()
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    assert [x for x in out if x.endswith(": OK")] == [f"{rid(tag, J1)}/{n}: OK" for tag, n in (
        ("R0", "final.pt"), ("R1", "final.pt"), ("R3", "final.pt"), ("R1", "step_0000375.pt"))]
    assert any(x.startswith("checks passed: ") for x in out)
    other = t.out / "ckpt" / f"exp01-pilot-P3C7_adamw_B64_ot0.04_s101_j{J1}_R0" / "final.pt"
    other.write_bytes(b"X" + other.read_bytes()[1:])
    assert job().returncode == 0
    step = t.out / "ckpt" / rid("R1", J1) / "step_0000375.pt"
    step.write_bytes(b"X" + step.read_bytes()[1:])
    n_train = len([x for x in t.text("calls.txt") if " scripts/train.py " in x])
    res = job()
    assert res.returncode == 2 and "job 1's KL-SOAP checkpoints differ" in res.stderr
    assert f"{rid('R1', J1)}/step_0000375.pt: FAILED" in res.stdout and "checks passed" not in res.stdout
    assert len([x for x in t.text("calls.txt") if " scripts/train.py " in x]) == n_train  # nothing more ran
    (t.out / J.SUMS_FILE).write_bytes(data + b"\n")  # the checksum file itself changed
    res = job()
    assert res.returncode == 2 and "SHA-256" in res.stderr and "cannot be taken" in res.stderr


@pytest.mark.parametrize("env, line, missing", [
    (dict(FAKE_FAIL_TAG="Y0"), "run 2 Y0 klsoap exit 7", None),
    (dict(FAKE_COMPARE_EXIT="3"), "compare exit 3", None),
    ({}, None, "S1")])
def test_t2_failures_do_not_stop_the_job(tmp_path, env, line, missing):
    t = Tree(tmp_path)
    t.checkpoint("R1", J1)
    if missing != "S1":
        t.checkpoint("S1", JOB_ID)
    res = t.run([SBATCH, J1], dry=False, SLURM_JOB_NAME="exp01-P3C7-j3", **env)
    assert res.returncode == 1
    out = res.stdout.splitlines()
    if missing:
        line = f"run 6 S3 klsoap skipped: no {t.out}/ckpt/{rid('S1', JOB_ID)}/step_0000375.pt"
    assert line in out and out[-1].startswith("compare exit")
    assert len([x for x in out if x.startswith("cmd ") and not x.startswith("cmd compare")]) == (5 if missing else 6)


def submit(t, dry=True, **env):
    env.setdefault("FAKE_SACCT", SACCT_J1)
    return t.run([SUBMIT, *env.pop("args", [])], dry=dry, **env)


def test_t3_dry_run(tmp_path):
    t = Tree(tmp_path)
    res = submit(t)
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    assert out[0] == f"HEAD {COMMIT} Thu Oct 22 17:00:00 2026 -0400" and f"job 1: {J1}" in out
    assert "budget: PASS" in out and not any(x.startswith("submit ") for x in out)
    assert "REMINDER: job 3 only after P3C7-C2 is committed and the user has allowed it" in out
    dry = [shlex.split(x[len("DRY_RUN: "):]) for x in out if x.startswith("DRY_RUN: ") and "nothing" not in x]
    assert dry == [["sbatch", "--job-name", "exp01-P3C7-j3", "--time", "01:09:00", SBATCH, J1]]
    assert out[-1] == "DRY_RUN: nothing was submitted" and t.sbatch_calls() == []


def test_t3_submits(tmp_path):
    t = Tree(tmp_path)
    res = submit(t, dry=False)
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[-1] == "exp01-P3C7-j3 7003"
    assert t.sbatch_calls() == [f"--job-name exp01-P3C7-j3 --time 01:09:00 {SBATCH} {J1}"]


def test_t3_dry_run_without_job1(tmp_path):
    t = Tree(tmp_path)
    res = submit(t, FAKE_SACCT="")
    assert res.returncode == 0, res.stderr
    assert shlex.split(res.stdout.splitlines()[-2][len("DRY_RUN: "):])[-2:] == [SBATCH, "<job1id>"]
    assert submit(t, dry=False, FAKE_SACCT="").returncode == 1 and t.sbatch_calls() == []


@pytest.mark.parametrize("env, message", [
    (dict(FAKE_DIRTY="1"), "not clean"),
    (dict(FAKE_CODE_DIFF="1"), "differ from f54abb7"),
    (dict(FAKE_P3C7_DIFF="1"), "differ from 5aa8058"),
    (dict(FAKE_QUEUE="  49700099            exp01-P3C7-j3  PENDING       0:00"), "in the queue"),
    (dict(FAKE_QUEUE="  49700099            exp01-P6-x  SUSPENDED       0:00"), "in the queue"),
    (dict(FAKE_P5_UNTRACKED="1"), "P5 verdict"),
    (dict(FAKE_SACCT=f"{J1}|exp01-P3C7-j1|RUNNING|00:01:00"), "job 1's id"),
    (dict(FAKE_SACCT=f"{SACCT_J1}\n49700011|exp01-P3C7-j1|COMPLETED|00:30:00"), "job 1's id"),
    (dict(FAKE_SACCT_FAIL="1"), "sacct failed"),
    (dict(FAKE_SACCT=f"{SACCT_J1}\n9|exp01-P5-re-x|COMPLETED|1-08:00:00"), "budget refused")])
def test_t3_refusals(tmp_path, env, message):
    t = Tree(tmp_path)
    for dry in (True, False):
        res = submit(t, dry=dry, **env)
        assert res.returncode == 1 and message in res.stderr, (dry, res.stderr)
        assert t.sbatch_calls() == [] and "DRY_RUN: sbatch" not in res.stdout


def test_t3_given_job1_id(tmp_path):
    t = Tree(tmp_path)
    sacct = f"{SACCT_J1}\n49700011|exp01-P3C7-j1|CANCELLED by 1|00:00:10"
    assert submit(t, FAKE_SACCT=sacct).returncode == 1
    res = submit(t, FAKE_SACCT=sacct, args=[J1])
    assert res.returncode == 0, res.stderr
    assert shlex.split(res.stdout.splitlines()[-2][len("DRY_RUN: "):])[-1] == J1
    assert submit(t, args=["x"]).returncode == 1


# ----------------------------------------------------------------------------- T4: p3c7_j3_compare.py

synth, ulp = TC.synth, TC.ulp


def bump_model(name="blocks.0.w1.weight"):
    def f(ck):
        t = ck["model"][name]
        t.view(-1)[0] = ulp(t.view(-1)[0])
    return f


def bump_state(idx, key, j=None, at=(0, 0)):
    """One ulp in one element of an optimizer-state tensor (j: the list element)."""
    def f(ck):
        t = ck["optimizer"]["state"][idx][key]
        t = t if j is None else t[j]
        t[at[:t.dim()]] = ulp(t[at[:t.dim()]])
    return f


def chain(*fs):
    def f(ck):
        for g in fs:
            g(ck)
    return f


CHANGES = [None, bump_model(), bump_state(1, "Q", 0, (2, 3)), bump_state(1, "GG", 1), bump_state(1, "eigen_sqrt_inv", 0),
           lambda b: b["optimizer"]["state"][0].__setitem__("exp_avg", b["optimizer"]["state"][0]["exp_avg"].double()),
           lambda b: b["model"].__setitem__("norm.weight", torch.ones(5)),
           lambda b: b["optimizer"]["state"][2].pop("exp_avg_sq"),
           lambda b: b["optimizer"]["state"][0]["GG"].append(torch.zeros(1)),
           lambda b: b["optimizer"]["state"][0].__setitem__("step", 3.0), lambda b: b.__setitem__("cursor", 1),
           lambda b: b.pop("tokens_seen"), lambda b: b["rng"]["cuda"][0].__setitem__(0, 7),
           lambda b: b["rng"].__setitem__("python", __import__("random").Random(9).getstate()),
           lambda b: b["model"]["embed.weight"].__setitem__((0, 0), math.nan)]


@pytest.mark.parametrize("i", range(len(CHANGES)))
def test_t4_full_list_has_the_rules_of_compare_checkpoints(i):
    a = synth("klsoap")
    b = copy.deepcopy(a)
    if CHANGES[i]:
        CHANGES[i](b)
    assert M.full_compare(a, b) == C.compare_checkpoints(a, b) and C.MAX_LISTED == 50


def big(n, seed=0):
    ck = synth("klsoap", seed)
    g = torch.Generator().manual_seed(seed)
    ck["model"] = OrderedDict((f"blocks.{i}.w1.weight", torch.randn(3, 2, generator=g)) for i in range(n))
    return ck


def test_t4_full_list_beyond_50():
    a = big(60)
    b = copy.deepcopy(a)
    for t in b["model"].values():
        t[0, 0] = ulp(t[0, 0])
    s, f = C.compare_checkpoints(a, b), M.full_compare(a, b)
    assert s["n_different"] == f["n_different"] == 60 and len(s["differences"]) == 50 and len(f["differences"]) == 60
    assert f["differences"][:50] == s["differences"]
    assert {k: v for k, v in f.items() if k != "differences"} == {k: v for k, v in s.items() if k != "differences"}
    assert [d["path"] for d in f["differences"]] == [f"model.blocks.{i}.w1.weight" for i in range(60)]
    assert C.MAX_LISTED == 50


def test_t4_max_listed_restored(monkeypatch):
    seen = []
    real = C.compare_checkpoints
    monkeypatch.setattr(C, "compare_checkpoints", lambda a, b, rc=True: seen.append(C.MAX_LISTED) or real(a, b, rc))
    M.full_compare(synth("klsoap"), synth("klsoap"))
    assert seen == [None] and C.MAX_LISTED == 50
    a = synth("klsoap")
    a["model"]["x"] = {1, 2}  # a type outside the rules
    with pytest.raises(C.CompareError):
        M.full_compare(a, copy.deepcopy(a))
    assert C.MAX_LISTED == 50


def test_t4_resolve():
    ck = synth("klsoap")
    assert M.resolve(ck, "model.blocks.0.w1.weight") is ck["model"]["blocks.0.w1.weight"]
    assert M.resolve(ck, "optimizer.state.1.GG.0") is ck["optimizer"]["state"][1]["GG"][0]
    assert M.resolve(ck, "optimizer.state.1.exp_avg") is ck["optimizer"]["state"][1]["exp_avg"]
    assert M.resolve(ck, "rng.cuda.0") is ck["rng"]["cuda"][0]
    assert M.resolve(ck, "optimizer.state.9.GG.0") is M.MISSING and M.resolve(ck, "model.x") is M.MISSING


def test_t4_scale():
    a = synth("klsoap")
    b = copy.deepcopy(a)
    gg = b["optimizer"]["state"][1]["GG"][0]
    gg.copy_(torch.tensor([[1.0, -4.0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2.0]]))
    a["optimizer"]["state"][1]["GG"][0] = gg.clone()
    a["optimizer"]["state"][1]["GG"][0][0, 0] = 5.0  # a (Y3) differs by 4; |Y1's tensor| has maximum 4, a's 5
    b["optimizer"]["state"][1]["eigen_sqrt_inv"][0].zero_()
    a["optimizer"]["state"][1]["eigen_sqrt_inv"][0] = torch.tensor([1e-3, 0, 0, 0])  # a zero denominator
    b["model"]["norm.weight"][0] = math.nan  # NaN against a number: no max_abs_diff
    s = M.full_compare(a, b)
    M.add_scale(s, b)
    d = {x["path"]: x for x in s["differences"]}
    assert d["optimizer.state.1.GG.0"]["scale"] == 1.0 and d["optimizer.state.1.GG.0"]["scale_denominator"] == 4
    assert d["optimizer.state.1.eigen_sqrt_inv.0"]["scale"] is None
    assert d["optimizer.state.1.eigen_sqrt_inv.0"]["scale_denominator"] == 0.0
    assert d["model.norm.weight"]["scale"] is None and d["model.norm.weight"]["max_abs_diff"] is None


def roundtrip_file(ck, path):
    torch.save(ck, path)
    return torch.load(path, map_location="cpu", weights_only=False)


def test_t4_layout(tmp_path):
    """Equal values with other strides, another storage offset or other storage sharing: the comparison is equal and
    the layout record shows the difference (the files written and loaded as train.py does)."""
    a = synth("klsoap")
    w = torch.randn(4, 8)
    a["optimizer"]["state"][1]["exp_avg"] = w[:, :4]  # a view: stride (8, 1)
    a["optimizer"]["state"][1]["exp_avg_sq"] = w[:, 4:].abs()
    base = torch.randn(20)
    a["optimizer"]["state"][2]["exp_avg"] = base[4:8]  # storage offset 4, shares base's storage with ...
    a["optimizer"]["state"][2]["exp_avg_sq"] = base[8:12]  # ... this tensor
    b = copy.deepcopy(a)
    b["optimizer"]["state"][1]["Q"][0] = b["optimizer"]["state"][1]["Q"][0].contiguous()  # other strides
    b["optimizer"]["state"][2]["exp_avg"] = b["optimizer"]["state"][2]["exp_avg"].clone()  # offset 0, not shared
    a, b = roundtrip_file(a, tmp_path / "a.pt"), roundtrip_file(b, tmp_path / "b.pt")
    assert C.compare_checkpoints(a, b)["equal"]
    rec = M.layout_record(a, b)
    got = {(d["path"], d["field"]) for d in rec["differences"]}
    assert got == {("optimizer.state.1.Q.0", "stride"), ("optimizer.state.2.exp_avg", "storage_offset"),
                   ("optimizer.state.2.exp_avg", "shares_storage_with"),
                   ("optimizer.state.2.exp_avg_sq", "shares_storage_with")}
    assert not rec["equal"] and ["optimizer.state.2.exp_avg", "optimizer.state.2.exp_avg_sq"] in rec["a"]["shared"]
    same = M.layout_record(a, roundtrip_file(a, tmp_path / "c.pt"))
    assert same["equal"] and same["differences"] == []
    rows = {r["path"]: r for r in same["a"]["tensors"]}
    assert rows["optimizer.state.1.exp_avg"]["stride"] == [8, 1] and rows["optimizer.state.2.exp_avg"][
        "storage_offset"] == 4


def write_project(root, job_id=J3, job1_id=J1, mods=None, skip=()):
    """Synthetic checkpoints of job 3 and job 1's three KL-SOAP files under a fake $PROJECT, with the saved arguments of
    the run list; mods: {file key: change}."""
    for key, (path, want) in M.job_files(job_id, job1_id, str(root)).items():
        if key in skip:
            continue
        ck = synth("klsoap")
        ck["args"] = dict(want, optimizer="klsoap")
        if mods and mods.get(key):
            mods[key](ck)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, path)


def write_job1_compare(root, job1_id=J1, **pair):
    doc = {"methods": {"klsoap": {"pairs": [dict(dict(pair="R3-R1", state="equal",
                                                       comparison=dict(n_different=0, first_difference=None)),
                                                  **pair)]}}}
    path = Path(R.compare_json(str(root), job1_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def compare_cli(root, *extra):
    return M.main([J3, J1, "--project", str(root), *extra])


def test_t4_cli(tmp_path, capsys):
    root = tmp_path / "project"
    write_project(root, mods={"Y3.376": bump_state(1, "GG", 0), "Y3.final": bump_state(1, "Q", 0)})
    write_job1_compare(root)
    assert compare_cli(root) == 0
    out = Path(R.compare_json(str(root), J3))
    doc = json.loads(out.read_text())
    assert doc["valid"] and doc["errors"] == [] and doc["job"] == 3 and (doc["job_id"], doc["job1_id"]) == (J3, J1)
    assert doc["spec"] == "specs/exp01/3-18_p3c7_job3.md" and doc["nonfinite_fields"] == []
    assert doc["self_test"]["state"] == "run" and doc["self_test"]["passed"]
    assert [c["part"] for c in doc["self_test"]["changes"]] == ["model", "optimizer", "rng"]
    assert doc["control"]["reproduced"]
    states = {n: c["state"] for n, c in doc["comparisons"].items()}
    assert states == dict(C1="equal", C2="equal", C3="equal", C4="equal", C5="different", C6="different", C7="equal",
                          C8="equal")
    assert [n for n, c in doc["comparisons"].items() if c["full_list"]] == list(M.FULL)
    c5 = doc["comparisons"]["C5"]["comparison"]
    assert [d["path"] for d in c5["differences"]] == ["optimizer.state.1.GG.0"] and c5["differences"][0]["scale"] > 0
    assert doc["comparisons"]["C2"]["layout"]["equal"] and "layout" not in doc["comparisons"]["C3"]
    assert doc["comparisons"]["C5"]["files"] == [str(root / "exp01/P3C7/ckpt" / rid("Y3", J3) / "step_0000376.pt"),
                                                 str(root / "exp01/P3C7/ckpt" / rid("Y1", J3) / "step_0000376.pt")]
    assert all(v["mismatches"] == [] for v in doc["saved_args"].values())
    text = out.read_text()
    assert compare_cli(root) == 3 and out.read_text() == text  # never overwritten
    assert "never overwritten" in capsys.readouterr().err


@pytest.mark.parametrize("key, field, value, name", [("Y1.final", "max_steps", 380, "C6"),
                                                     ("Z.final", "save_final", False, "C2"),
                                                     ("Y0.375", "save_every", 25, "C3"),
                                                     ("S3.final", "resume", None, "C7"),
                                                     ("j1.R1.375", "run_tag", "R0", "C2")])
def test_t4_saved_argument_mismatch(tmp_path, key, field, value, name):
    root = tmp_path / "project"
    write_project(root, mods={key: lambda ck: ck["args"].__setitem__(field, value)})
    write_job1_compare(root)
    assert compare_cli(root) == 0
    doc = json.loads(Path(R.compare_json(str(root), J3)).read_text())
    assert doc["comparisons"][name]["state"] == "invalid_arguments" and "comparison" not in doc["comparisons"][name]
    assert doc["saved_args"][key]["mismatches"] and doc["saved_args"][key]["mismatches"][0].startswith(field)


@pytest.mark.parametrize("pair, message", [(dict(state="different"), "not reproduced"),
                                           (dict(comparison=dict(n_different=3, first_difference=None)),
                                            "not reproduced"),
                                           (None, "cannot be read")])
def test_t4_control_failure(tmp_path, pair, message):
    root = tmp_path / "project"
    write_project(root)
    if pair is not None:
        write_job1_compare(root, **pair)
    assert compare_cli(root) == 3
    doc = json.loads(Path(R.compare_json(str(root), J3)).read_text())
    assert not doc["valid"] and any(e.startswith("C1") and message in e for e in doc["errors"])


def test_t4_self_test_failure_and_load_error(tmp_path, monkeypatch):
    root = tmp_path / "project"
    write_project(root)
    write_job1_compare(root)
    blind = lambda a, b, rc=True: dict(equal=True, n_different=0, first_difference=None, differences=[],
                                       items=C.independent_counts(a), bit_identical=True, n_both_nan=0,
                                       n_bits_differ_value_equal=0, recorded={})
    monkeypatch.setattr(C, "compare_checkpoints", blind)
    assert compare_cli(root) == 3
    doc = json.loads(Path(R.compare_json(str(root), J3)).read_text())
    assert "C0: the self-test failed" in doc["errors"]
    monkeypatch.undo()
    root = tmp_path / "project2"
    write_project(root)
    write_job1_compare(root)
    M.job_files(J3, J1, str(root))["S3.final"][0].write_bytes(b"not a checkpoint")
    assert compare_cli(root) == 3
    doc = json.loads(Path(R.compare_json(str(root), J3)).read_text())
    assert doc["comparisons"]["C7"]["state"] == "error" and any(e.startswith("C7") for e in doc["errors"])


def test_t4_missing_files(tmp_path):
    root = tmp_path / "project"
    write_project(root, skip=("Y1.final", "S3.final"))
    write_job1_compare(root)
    assert compare_cli(root) == 0
    doc = json.loads(Path(R.compare_json(str(root), J3)).read_text())
    assert doc["self_test"]["state"] == "not_run" and doc["valid"]
    assert {n: c["state"] for n, c in doc["comparisons"].items() if c["state"] != "equal"} == dict(C6="missing",
                                                                                                 C7="missing")
    assert doc["saved_args"]["Y1.final"]["present"] is False and doc["saved_args"]["Y1.final"]["mismatches"] is None
    assert doc["saved_args"]["Y3.final"]["mismatches"] == []  # its partner is missing; it is checked all the same


@pytest.mark.parametrize("args", [["x", J1], [J3, "0"], [J3], [J3, J1, "extra"]])
def test_t4_arguments(tmp_path, args):
    assert M.main([*args, "--project", str(tmp_path)]) == 3


def test_t4_project_needed(monkeypatch):
    monkeypatch.delenv("PROJECT", raising=False)
    assert M.main([J3, J1]) == 3


# ----------------------------------------------------------------------------- T5: p3c7_j3_check.py

# The default job 3: Y3 differs from Y1 at 376 in one GG of index 1, and at 381 in a Q, a GG and the exp_avg of index 1
# (both predictions hold); everything else is equal.
DEFAULT_MODS = {"Y3.376": bump_state(1, "GG", 0),
                "Y3.final": chain(bump_state(1, "Q", 0), bump_state(1, "GG", 1), bump_state(1, "exp_avg"))}
FUNCTION = "'update_2d_preconditioner' (/x/third_party/kl_opt.py:167)"
HIT_LINES = ["torch._dynamo hit config.recompile_limit (8)", f"   function: {FUNCTION}",
             "   last reason: 0/7: tensor 'grad' size mismatch at index 0. expected 384, actual 1024"]
# torch 2.14.0's default TorchLogsFormatter puts its prefix before every line of a message (_logging/_internal.py
# 1032-1046); with a compile trace id it ends in " [0/8]".
PREFIX = "W1022 10:00:00.123456 12345 torch/_dynamo/convert_frame.py:2009] [0/8]"
HIT_PREFIXED = [f"{PREFIX} {x}" for x in HIT_LINES]
# The warning of torch 2.14.0 _dynamo/convert_frame.py 2008-2019 (its format, pieces checked in T7).
HIT_FORMAT = ("torch._dynamo hit config.%s (%s)\n   function: %s\n   last reason: %s\n"
              'To log all recompilation reasons, use TORCH_LOGS="recompiles".\nTo diagnose recompilation issues, see %s')


def torch_formatted_hit():
    """The warning as torch's own default formatter writes it."""
    import logging
    from torch._logging._internal import TorchLogsFormatter
    record = logging.LogRecord("torch._dynamo.convert_frame", logging.WARNING,
                               str(Path(torch.__file__).parent / "_dynamo" / "convert_frame.py"), 2008, HIT_FORMAT,
                               ("recompile_limit", 8, FUNCTION, HIT_LINES[2].split(": ", 1)[1],
                                "https://pytorch.org/docs/main/torch.compiler_troubleshooting.html"), None)
    return TorchLogsFormatter().format(record).splitlines()


def test_t5_torch_log_prefix():
    """Every line of the formatted warning carries the prefix, so the function line does not begin with
    'function:'; parse_log takes what follows it."""
    lines = torch_formatted_hit()
    assert len(lines) == 5 and lines[0].startswith("W") and "torch/_dynamo/convert_frame.py:2008] " in lines[0]
    assert lines[0].endswith("] torch._dynamo hit config.recompile_limit (8)")
    assert not lines[1].strip().startswith("function:") and lines[1].endswith(f"]    function: {FUNCTION}")
    for hit in (HIT_LINES, HIT_PREFIXED, lines):
        text = "\n".join([f"cmd 5 S1 {shlex.join(J.train_argv(J.find('S1'), J3, J1, R.PROJECT))}", *hit,
                          "run 5 S1 klsoap exit 0"])
        assert X.parse_log(text, "log")["hits"] == {(5, "S1"): [dict(line=hit[0].strip(), function=FUNCTION)]}


class Job3:
    """Synthetic copies of jobs 1 and 3 under tmp/in (job 1's from tests/test_p3c7_check.py), with job 3's compare
    JSON written by p3c7_j3_compare.compare_job3 on synthetic checkpoints under tmp/project."""

    def __init__(self, tmp, mods=None, skip=(), led=None, norms=None, curve=None, absent=(), environ=("TORCH_HOME=/x",),
                 env_lines=None, checks=True, hits=None, cmd=None, compare_exit="compare exit 0", doc=None,
                 state="COMPLETED", job1_compare=None):
        TC.Copy(R, C, tmp, 1, J1)
        self.root = tmp / "in" / f"j{J3}"
        project = tmp / "project"
        shutil.copy(tmp / "in" / f"j{J1}" / f"compare_{J1}.json", R.compare_json(str(project), J1))
        if job1_compare:
            path = Path(R.compare_json(str(project), J1))
            d = json.loads(path.read_text())
            job1_compare(d)
            path.write_text(json.dumps(d))
        mods = {k: v for k, v in {**DEFAULT_MODS, **(mods or {})}.items() if v is not None}
        write_project(project, mods=mods, skip=skip)
        res = M.compare_job3(J3, J1, str(project))
        res = json.loads(json.dumps(C.strict(res, "", [])).replace(str(project), R.PROJECT))
        self.doc = dict(commit=COMMIT, slurm_job_id=J3, job=3, job_id=J3, job1_id=J1, project=R.PROJECT, **res)
        if doc:
            doc(self.doc)
        self.files = {}
        lines = [f"job {J3} on w001, commit {COMMIT}"]
        if checks:
            lines += [f"{rid(t, J1)}/{n}: OK" for t, n in (("R0", "final.pt"), ("R1", "final.pt"), ("R3", "final.pt"),
                                                           ("R1", "step_0000375.pt"))]
            lines.append("checks passed: tree clean, kl_opt.py present, scripts/ and third_party/ equal to f54abb7, "
                         "p3c7_runs.py p3c7_compare.py p3c7_check.py equal to 5aa8058, job 1's four KL-SOAP checkpoints "
                         "unchanged")
        lines += ["environ begin", *(f"environ {x}" for x in environ), "environ end"]
        lines += (["env default: automatic_dynamic_shapes True", "env S: automatic_dynamic_shapes False"]
                  if env_lines is None else env_lines)
        for r in J.RUNS3:
            tag = r["tag"]
            argv = J.train_argv(r, J3, J1, R.PROJECT)
            if cmd and tag in cmd:
                argv = cmd[tag](argv)
            lines += [f"cmd {r['n']} {tag} {shlex.join(argv)}", *((hits or {}).get(tag, [])),
                      f"run {r['n']} {tag} klsoap exit 0"]
            self.add_run(r, (led or {}).get(tag, {}), (norms or {}).get(tag), (curve or {}).get(tag))
        lines.append(f"cmd compare {shlex.join(J.compare_argv(J3, J1, R.PROJECT))}")
        if compare_exit:
            lines.append(compare_exit)
        self.files[f"compare_{J3}.json"] = json.dumps(self.doc).encode()
        self.files[f"slurm/exp01-P3C7-j3-{J3}.out"] = ("\n".join(lines) + "\n").encode()
        self.files["sacct.txt"] = (f"JobID|JobName|State|ExitCode|Elapsed|NodeList\n"
                                   f"{J3}|exp01-P3C7-j3|{state}|0:0|00:45:00|w001\n").encode()
        self.absent = set(absent)
        self.write()

    def add_run(self, r, led, norms, curve):
        tag, n = r["tag"], r["n"]
        first, last = J.updates(r)
        est, cap = J.est_cap(r)
        run_id = rid(tag, J3)
        if tag == "Z":  # no update (train.py 1388-1419): no speed, no gradient norm
            tp = dict(steps_done=last, tokens_seen=last * 65536, first_train_loss=None, final_train_loss=None,
                      final_val_loss=TC.loss("klsoap", last), startup_s=None, import_s=117.0, measured_steps=0,
                      tokens_per_s=None, step_time_median_s=None, step_time_p90_s=None, opt_step_median_s=None,
                      soap_refresh_opt_step_median_s=None, soap_refresh_count=0, eval_time_total_s=6.0,
                      checkpoint_time_total_s=1.0, wall_time_s=150.0, loop_time_s=8.0)
        else:
            tp = dict(steps_done=last, tokens_per_s=R.TPS["klsoap"] / 1.7, startup_s=25.0, import_s=1.2,
                      measured_steps=max(0, last - first + 1 - 20), eval_time_total_s=10.0,
                      checkpoint_time_total_s=2.0, wall_time_s=300.0)
        ledger = dict(run_id=run_id, experiment="exp01", role="pilot", method="klsoap", wandb_group=R.GROUP,
                      global_sequences=64, seed=101, seed_role="development", horizon_ot=0.04, horizon_steps=408,
                      planned_tokens=last * 65536, estimated_gpu_hours=float(est), hard_gpu_hour_cap=float(cap),
                      clip_norm=19.785115694999902, clipping=True, diag_every=5,
                      parent_checkpoint=J.resume_path(r, J3, J1, R.PROJECT), slurm_job_id=J3,
                      grad_norms_first_step=first, protocol_revision=COMMIT, status="complete", failure_reason=None,
                      final_val_loss_full_fp32=TC.loss("klsoap", 999), final_eval_error=None,
                      clip_count=0, clip_rate=None if tag == "Z" else 0.0, actual_gpu_hours=0.05,
                      gpu_model="NVIDIA H100 80GB HBM3", host="w001", throughput=tp)
        ledger.update(led)
        pts = [dict(kind="point", step=u, eval_seconds=0.3, **{"val/loss": TC.loss("klsoap", u)})
               for u in J.eval_points(r)]
        if last not in R.EVAL_POINTS:
            pts.append(dict(kind="final_subset", step=last, eval_seconds=0.3, **{"val/loss": TC.loss("klsoap", last)}))
        pts.append(dict(kind="final_dev_full_fp32", step=last, eval_seconds=5.4,
                        **{"val/loss": ledger["final_val_loss_full_fp32"]}))
        if curve:
            pts = curve(pts)
        gn = np.array([TC.norm("klsoap", u) for u in range(first, last + 1)], dtype=np.float32)
        if norms:
            gn = norms(gn)
        self.files[f"ledger/{run_id}.json"] = json.dumps(ledger).encode()
        self.files[f"ckpt/{run_id}/eval_curve.jsonl"] = "".join(json.dumps(x) + "\n" for x in pts).encode()
        self.files[f"ckpt/{run_id}/grad_norms.npy"] = gn

    def write(self):
        manifest = []
        for rel, data in self.files.items():
            if rel in self.absent:
                continue
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(data, np.ndarray):
                np.save(path, data)
            else:
                path.write_bytes(data)
            manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
        (self.root / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n")
        (self.root / "absent.txt").write_text("".join(f"{x}\n" for x in sorted(self.absent)))


@pytest.fixture
def stand_ins(monkeypatch):
    monkeypatch.setattr(X.K, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(X, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(X, "p3c7_code_check", lambda repo, commit: True)


def check(tmp):
    out = tmp / "out"
    try:
        code = X.main([J1, J3, "--commit", ANALYSIS, "--in-dir", str(tmp / "in"), "--repo", str(REPO), "--out-dir",
                       str(out)])
    except X.ScriptError as e:
        return 3, str(e), None
    except SystemExit as e:
        return e.code, None, None
    doc = json.loads((out / X.OUTPUT).read_text())
    return code, doc["values"]["line"], doc["values"]


def parts(v):
    return {k: v[k]["state"] for k in ("z", "y", "s")}


def not_read(v):
    """The parts the not-determined line must name, in the order Z, Y, S."""
    return ", ".join(k.upper() for k in ("z", "y", "s") if v[k]["state"] != "read")


def test_t5_all_read(tmp_path, stand_ins, capsys):
    """Z: values and layout equal; Y: both predictions hold; S: equal. Z's ledger has the form of a run with no update."""
    Job3(tmp_path)
    code, line, v = check(tmp_path)
    assert code == 0 and parts(v) == dict(z="read", y="read", s="read"), v and (v["z"], v["y"], v["s"])
    assert v["z"]["reading"] == X.Z_READING[(True, True)] and v["y"]["reading"] == X.Y_BOTH
    assert v["s"]["reading"] == X.S_READING["pass"] and v["combined"]["case"] == "s_equal"
    assert line == "P3-C7 job 3: " + X.COMBINED["s_equal"] + "; Y: consistent with ii-1"
    assert v["investigated"] is True and v["combined"]["investigated"] is True
    assert v["y"]["p_y1"]["holds"] and v["y"]["p_y1"]["n_different"] == 1
    assert v["y"]["p_y2"]["q_paths"] == ["optimizer.state.1.Q.0"] and v["y"]["p_y2"]["n_different"] == 3
    assert [d["path"] for d in v["y"]["differences"]["C5"]] == ["optimizer.state.1.GG.0"]
    assert v["y"]["differences"]["C5"][0]["scale"] > 0 and v["validity"]["all_parts"] == []
    assert v["y"]["validity"]["y1_r1_points"]["points"] == [u for u in R.EVAL_POINTS if u <= 368]
    assert len(v["y"]["validity"]["y1_r1_points"]["points"]) == 18
    assert v["y"]["validity"]["y1_r1_grad_norms"]["n_shared"] == 375
    assert v["y"]["validity"]["y3_y1_grad_norms"]["shared"] == [376, 381]
    assert v["s"]["pair"]["evidence"]["points"]["shared"] == [388, 408]
    assert v["s"]["pair"]["evidence"]["grad_norms"]["shared"] == [376, 408]
    z = next(r for r in v["runs"] if r["tag"] == "Z")
    assert z["state"] == "complete" and z["tokens_per_s"] is None and z["startup_s"] is None
    assert z["clip_rate"] is None and z["measured_steps"] == 0 and z["import_s"] == 117.0
    assert v["records"]["job"]["cold_start"]["cold"] == ["1 klsoap Z"]
    assert v["records"]["c8"]["state"] == "pass" and v["records"]["tokens_per_s"]["ratio_S1_to_R1"] is not None
    assert v["records"]["layout_c2"]["equal"] and v["records"]["environment"] == {"TORCH_HOME": "/x"}
    assert v["determinism_errors"] == [] and v["records"]["dynamo"]["outside_runs"] == []
    assert "Z: read" in capsys.readouterr().out


@pytest.mark.parametrize("mods, key, case", [
    ({"Z.final": lambda ck: ck["optimizer"]["state"][1]["Q"].__setitem__(0, ck["optimizer"]["state"][1]["Q"][0]
                                                                          .contiguous())}, (True, False), "s_equal"),
    ({"Z.final": bump_model()}, (False, None), "z_different")])
def test_t5_z(tmp_path, stand_ins, mods, key, case):
    Job3(tmp_path, mods=mods)
    code, line, v = check(tmp_path)
    assert code == 0 and v["z"]["state"] == "read" and v["z"]["reading"] == X.Z_READING[key]
    assert v["combined"]["case"] == case and v["investigated"] is True  # Z, Y and S all read
    if key == (True, False):
        assert [(d["path"], d["field"]) for d in v["z"]["layout_differences"]] == [("optimizer.state.1.Q.0", "stride")]
        assert line.endswith(X.LAYOUT_NOTE + "; Y: consistent with ii-1")
    else:
        assert v["z"]["comparison"]["first_difference"]["path"] == "model.blocks.0.w1.weight"
        assert line.startswith("P3-C7 job 3: " + X.COMBINED["z_different"])


@pytest.mark.parametrize("mods, p1, p2, reason", [
    ({"Y3.376": chain(bump_state(1, "GG", 0), bump_state(1, "exp_avg"))}, False, True, "outside the rule"),
    ({"Y3.376": None}, False, True, "nothing differs at 376"),
    ({"Y3.final": chain(bump_state(1, "Q", 0), bump_model())}, True, False, "outside the rule"),
    ({"Y3.final": bump_state(1, "GG", 1)}, True, False, "no Q differs at 381")])
def test_t5_y_rejected(tmp_path, stand_ins, mods, p1, p2, reason):
    Job3(tmp_path, mods=mods)
    code, line, v = check(tmp_path)
    assert code == 0 and v["y"]["state"] == "read" and v["y"]["reading"] == X.Y_REJECTED
    assert (v["y"]["p_y1"]["holds"], v["y"]["p_y2"]["holds"]) == (p1, p2)
    failed = v["y"]["p_y1"] if not p1 else v["y"]["p_y2"]
    assert reason in failed["reason"] and line.endswith("; Y: ii-1 as stated rejected")
    assert v["z"]["state"] == v["s"]["state"] == "read" and v["investigated"] is True
    assert v["combined"]["case"] == "s_equal"


def y1_norm_differs(gn):
    gn = gn.copy()
    gn[99] += 1  # update 100
    return gn


def y3_norm_differs(gn):
    gn = gn.copy()
    gn[2] += 1  # update 378
    return gn


@pytest.mark.parametrize("kw, reason", [
    (dict(mods={"Y0.375": bump_model()}), "C3"),
    (dict(mods={"Y0.final": bump_state(1, "Q", 1)}), "C4"),
    (dict(norms={"Y1": y1_norm_differs}), "Y1 against job 1's R1, gradient norms 1-375: different"),
    (dict(norms={"Y3": y3_norm_differs}), "Y3 against Y1, gradient norms 376-381: different"),
    (dict(curve={"Y1": lambda pts: [dict(p, **{"val/loss": 0.0}) if p.get("step") == 368 else p for p in pts]}),
     "the 18 point evaluations 21-368: different"),
    (dict(led={"Y1": dict(status="failed", failure_reason="RuntimeError('x')")},
          curve={"Y1": lambda pts: [p for p in pts if p.get("step") != 21]}),
     "points missing: {'Y1': [21], 'R1': []}"),
    (dict(environ=("TORCH_COMPILE_JOB_ID=abc",)), "TORCH_COMPILE_JOB_ID in the printed environment")])
def test_t5_y_not_determined(tmp_path, stand_ins, kw, reason):
    Job3(tmp_path, **kw)
    code, line, v = check(tmp_path)
    assert code == 0 and v["y"]["state"] == "not determined" and v["y"]["p_y1"] is None
    assert any(reason in x for x in v["y"]["not_determined"]), v["y"]["not_determined"]
    assert v["z"]["state"] == "read" and v["investigated"] is False and v["combined"]["case"] == "not_determined"
    assert "Y" in not_read(v) and line.startswith(f"P3-C7 job 3: not determined ({not_read(v)}): ")
    assert line.endswith("; Y: not determined")


@pytest.mark.parametrize("mods, case, read", [
    ({"Y0.375": bump_model()}, "not_determined", "Z, S"),  # Z and S read, Y not determined
    ({"Y0.375": bump_model(), "Z.final": bump_model()}, "z_different", "Z, S"),  # Z values different, Y not read
    ({}, "s_equal", "Z, Y, S"), ({"S3.final": bump_model()}, "s_different", "Z, Y, S")])
def test_t5_investigated_only_when_all_parts_are_read(tmp_path, stand_ins, mods, case, read):
    """README "Purpose" (decided 15:07): the cause counts as investigated only when Z, Y and S are all read; Z values
    different stop whatever the rest gives; otherwise a part not determined gives the not-determined line naming it."""
    Job3(tmp_path, mods=mods)
    code, line, v = check(tmp_path)
    assert code == 0 and v["combined"]["case"] == case
    assert ", ".join(k.upper() for k in ("z", "y", "s") if v[k]["state"] == "read") == read
    assert v["investigated"] is (read == "Z, Y, S")
    if case == "not_determined":
        assert line.startswith("P3-C7 job 3: not determined (Y): the cause does not count as investigated; the user "
                               "decides how P6 proceeds")
    else:
        assert line.startswith("P3-C7 job 3: " + X.COMBINED[case])


def test_t5_y1_points_must_all_be_there():
    """Review item 2: the point evaluations 21-368 are compared only when both runs hold all 18."""
    pts = {u: 1.0 for u in R.EVAL_POINTS if u <= 381}
    x, y = dict(tag="Y1", points=dict(pts)), dict(tag="R1", points={u: 1.0 for u in R.EVAL_POINTS})
    assert X.points_between(x, y, 21, 368)["equal"] is True
    del x["points"][102]
    got = X.points_between(x, y, 21, 368)
    assert got["equal"] is None and got["missing"] == dict(Y1=[102], R1=[])


@pytest.mark.parametrize("kw, state, reason", [
    (dict(mods={"S3.final": bump_model()}), "read", None),
    (dict(hits={"S1": HIT_LINES}), "not determined", f'function: ["{FUNCTION}"]'),
    (dict(hits={"S3": HIT_PREFIXED}), "not determined", f"'torch._dynamo hit config.' in the log of S3 (1 line(s); "
                                                        f'function: ["{FUNCTION}"])'),
    (dict(env_lines=["env default: automatic_dynamic_shapes True"]), "not determined", "for 'env S'"),
    (dict(env_lines=["env default: automatic_dynamic_shapes True", "env S: automatic_dynamic_shapes True"]),
     "not determined", "'env S: automatic_dynamic_shapes False' expected once"),
    (dict(env_lines=["env default: automatic_dynamic_shapes True", "env S: check failed (exit 1)"]),
     "not determined", "for 'env S'"),
    (dict(environ=("TORCH_COMPILE_STICKY_PGO_KEY=k",)), "not determined", "TORCH_COMPILE_STICKY_PGO_KEY"),
    (dict(led={"S3": dict(final_eval_error="RuntimeError('CUDA error')", final_val_loss_full_fp32=None)}),
     "not determined", "the final evaluation failed")])
def test_t5_s(tmp_path, stand_ins, kw, state, reason):
    Job3(tmp_path, **kw)
    code, line, v = check(tmp_path)
    assert code == 0 and v["s"]["state"] == state
    if state == "read":  # Z, Y and S all read
        assert v["s"]["reading"] == X.S_READING["difference"] and v["combined"]["case"] == "s_different"
        assert v["s"]["pair"]["first_difference"]["path"] == "model.blocks.0.w1.weight"
        assert v["investigated"] is True and line.startswith("P3-C7 job 3: " + X.COMBINED["s_different"])
    else:
        assert any(reason in x for x in v["s"]["not_determined"]), v["s"]["not_determined"]
        assert v["combined"]["case"] == "not_determined" and v["investigated"] is False
        assert line.startswith(f"P3-C7 job 3: not determined ({not_read(v)}): the cause does not count as investigated")
    assert v["z"]["state"] == "read"


@pytest.mark.parametrize("form", ["plain", "prefixed", "torch"])
def test_t5_dynamo_lines_recorded(tmp_path, stand_ins, form):
    hit = dict(plain=HIT_LINES, prefixed=HIT_PREFIXED, torch=None)[form] or torch_formatted_hit()
    Job3(tmp_path, hits={"Y1": hit, "S1": hit[:1]})
    code, line, v = check(tmp_path)
    assert code == 0 and v["y"]["state"] == "read" and v["s"]["state"] == "not determined"
    dyn = v["records"]["dynamo"]["runs"]
    assert dyn["3 Y1"] == [dict(line=hit[0].strip(), function=FUNCTION)]
    assert dyn["5 S1"] == [dict(line=hit[0].strip(), function=None)] and dyn["1 Z"] == []
    assert v["s"]["dynamo"]["S1"] == dyn["5 S1"]
    assert any("function: [None]" in x for x in v["s"]["not_determined"])


@pytest.mark.parametrize("kw, part", [
    (dict(led={"Y3": dict(status="failed", failure_reason="RuntimeError('x')")}), "y"),
    (dict(absent=(f"ledger/{rid('S3', J3)}.json",)), "s"),
    (dict(led={"Z": dict(final_eval_error="RuntimeError('... does not have a deterministic implementation ...')")}),
     "z")])
def test_t5_incomplete_run_or_determinism_error(tmp_path, stand_ins, kw, part):
    Job3(tmp_path, **kw)
    code, line, v = check(tmp_path)
    assert code == 0 and {k for k, s in parts(v).items() if s != "read"} == {part}


@pytest.mark.parametrize("kw, reason", [
    (dict(mods={"Y1.final": lambda ck: ck["args"].__setitem__("max_steps", 380)}), "saved arguments differ"),
    (dict(skip=("Y1.final",)), "C0 self-test not run"),
    (dict(checks=False), "'checks passed' lines"),
    (dict(job1_compare=lambda d: d["methods"]["klsoap"]["pairs"][2]["comparison"].__setitem__("n_different", 9),
          compare_exit="compare exit 3"), "C1: job 1's R3-R1 comparison is not reproduced"),
    (dict(doc=lambda d: d["comparisons"]["C1"].update(state="different")), "C1 control: job 1's KL-SOAP R3-R1"),
    (dict(absent=(f"compare_{J3}.json",)), "no compare JSON (absent on Bridges-2; the job log says 'compare exit 0')")])
def test_t5_all_parts_not_determined(tmp_path, stand_ins, kw, reason):
    Job3(tmp_path, **kw)
    code, line, v = check(tmp_path)
    assert code == 0 and parts(v) == dict(z="not determined", y="not determined", s="not determined")
    assert any(reason in x for x in v["validity"]["all_parts"]), v["validity"]["all_parts"]
    assert line.startswith("P3-C7 job 3: not determined (Z, Y, S)") and v["investigated"] is False


@pytest.mark.parametrize("kw, message", [
    (dict(compare_exit="compare exit 1"), "'compare exit' [1]"),
    (dict(compare_exit="compare exit 3"), "'compare exit 3' in the log, but valid True and errors []"),
    (dict(doc=lambda d: d.__setitem__("valid", False)), "valid False"),
    (dict(doc=lambda d: d.__setitem__("slurm_job_id", "1")), "not the comparison of this job"),
    (dict(doc=lambda d: d["comparisons"]["C5"]["comparison"]["differences"].clear()), "full list"),
    (dict(cmd={"S1": lambda a: a[2:]}), "differs from p3c7_j3_runs.train_argv"),
    (dict(led={"Y0": dict(estimated_gpu_hours=0.08)}), "ledger settings differ"),
    (dict(state="RUNNING"), "has not ended"),
    (dict(curve={"Y1": lambda pts: [p for p in pts if p.get("step") != 21]}), "point evaluations at")])
def test_t5_no_verdict(tmp_path, stand_ins, kw, message):
    Job3(tmp_path, **kw)
    code, err, _ = check(tmp_path)
    assert code == 3 and message in err, err
    assert not (tmp_path / "out" / X.OUTPUT).exists()


@pytest.mark.parametrize("damage", ["delete", "extra", "change"])
def test_t5_copy_errors(tmp_path, stand_ins, damage):
    j = Job3(tmp_path)
    rel = f"ckpt/{rid('Y1', J3)}/grad_norms.npy"
    if damage == "delete":
        (j.root / rel).unlink()
    elif damage == "extra":
        (j.root / "absent.txt").write_text("extra.txt\n")
    else:
        (j.root / rel).write_bytes(b"x")
    code, err, _ = check(tmp_path)
    assert code == 3 and "copy error" in err


def test_t5_existing_output_and_arguments(tmp_path, stand_ins):
    Job3(tmp_path)
    assert check(tmp_path)[0] == 0
    assert check(tmp_path)[0] == 3  # never overwritten
    base = ["--commit", ANALYSIS, "--in-dir", str(tmp_path / "in"), "--out-dir", str(tmp_path / "o2")]
    for args in ([J1, "x", *base], [J1, J3, "--commit", "abc", "--in-dir", str(tmp_path / "in")], [J1]):
        with pytest.raises(SystemExit) as e:
            X.main(args)
        assert e.value.code == 3


def test_t5_code_checks(tmp_path, monkeypatch):
    real = X.p3c7_code_check
    Job3(tmp_path)
    monkeypatch.setattr(X.K, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(X, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(X, "p3c7_code_check", lambda repo, commit: False)
    code, err, _ = check(tmp_path)
    assert code == 3 and "differ from 5aa8058" in err
    monkeypatch.setattr(X, "p3c7_code_check", lambda repo, commit: True)
    monkeypatch.setattr(X, "code_check", lambda repo, commits: {c: False for c in commits})
    code, err, _ = check(tmp_path)
    assert code == 3 and "differ from f54abb7" in err
    assert real(REPO, "not a commit") is False
    full = subprocess.run(["git", "-C", str(REPO), "rev-parse", "5aa8058", "f54abb7"], capture_output=True,
                          text=True).stdout.split()
    assert real(REPO, full[0]) is True and real(REPO, full[1]) is False  # f54abb7 predates the P3-C7 files


# ----------------------------------------------------------------------------- T6: train.py on the CPU

SEQ_LEN = 16
N_TRAIN_SEQ = 200
TINY_MODEL = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--d-ff", "64", "--vocab", "256",
              "--seq-len", str(SEQ_LEN), "--no-compile", "--precision", "fp32"]
# The tiny model has P = 18,528; B = 4, L = 16, OT 0.0045 and decay-frac 0.5 give S = 26 and K = 13 (decay 14-26). KL-SOAP
# refreshes at 11 and 21 ((u - 1) % 10 == 0). The resume step k = 15 lies in the decay between the refreshes, and k + 6 =
# 21 is a refresh, as 375 and 381 in job 3.
T6_OT, T6_K = "0.0045", 15
SLURM_PREFIX = ("SLURM_", "SLURMD_")


@pytest.fixture(scope="module")
def train_module():
    return load_module(REPO / "scripts" / "train.py", "train_for_p3c7_j3")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """The generator of tests/test_diagnostics.py."""
    path = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rng.integers(0, 32, N_TRAIN_SEQ * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 32, 20 * SEQ_LEN + 1, dtype=np.uint16).tofile(path / "dev.bin")
    (path / "manifest.json").write_text(json.dumps(dict(complete=True)) + "\n")
    return path


def t6_argv(data_dir, tmp, run_id, save_every, max_steps, resume=None):
    argv = [sys.executable, str(REPO / "scripts" / "train.py"), "--experiment", "exp02", "--wandb-group", "exp02-t",
            "--role", "test", "--seed", "7", "--seed-role", "test", "--horizon-ot", T6_OT, "--est-gpu-hours", "0.01",
            "--cap-gpu-hours", "1", "--global-batch", "4", "--micro-batch", "2", "--optimizer", "klsoap", "--lr",
            "3e-3", "--eval-seqs", "4", "--eval-divisions", "20", "--warmup-steps", "2", "--decay-frac", "0.5",
            "--final-lr-frac", "0", "--clip-norm", "1.0", "--deterministic", "--save-final", "--no-wandb",
            "--diag-every", "5", "--data-dir", str(data_dir), "--ledger-dir", str(tmp / "ledger"), "--ckpt-dir",
            str(tmp / "ckpt"), "--run-id", run_id, "--save-every", str(save_every), "--max-steps", str(max_steps),
            *TINY_MODEL]
    return argv + (["--resume", str(resume)] if resume else [])


def t6_env(s=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(SLURM_PREFIX + ("TORCH", "TRITON"))}
    env["TORCH_COMPILE_DISABLE"] = "1"  # eager kl_opt.py, as tests/test_klsoap.py
    if s:
        env["TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES"] = "0"
    return env


def load_ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def assert_equal_files(a, b):
    s = C.compare_checkpoints(load_ck(a), load_ck(b), require_cuda=False)
    assert s["equal"] and s["bit_identical"] and s["n_different"] == 0, (a.name, b.name, s["first_difference"])
    return s


def test_t6_resume_on_the_cpu(data_dir, tmp_path, train_module):
    S, K = train_module.horizon_steps(18_528, 4, SEQ_LEN, float(T6_OT), 0.5)
    k = T6_K
    assert (S, K) == (26, 13) and S - K < k < S and 11 < k < 21 and k + 6 == 21 and (21 - 1) % 10 == (11 - 1) % 10 == 0
    ck = tmp_path / "ckpt"
    step_k = ck / "A" / f"step_{k:07d}.pt"
    runs = [("A", k, k + 1, None, False),  # as Y0: a save at k, then update k + 1
            ("Z", 0, k, step_k, False),  # as Z: a resume with --max-steps equal to the resume step
            ("Y1", k + 1, k + 6, None, False), ("Y3", k + 1, k + 6, step_k, False),  # as Y1 and Y3
            ("Y1s", k + 1, k + 6, None, True), ("Y3s", k + 1, k + 6, step_k, True)]  # as (b), with the S environment
    started = time.time()
    for run_id, every, max_steps, resume, s in runs:
        res = subprocess.run(t6_argv(data_dir, tmp_path, run_id, every, max_steps, resume), capture_output=True,
                             text=True, cwd=tmp_path, env=t6_env(s))
        assert res.returncode == 0, run_id + res.stdout[-2000:] + res.stderr[-3000:]
    seconds = time.time() - started
    # (a) Z: no update; final.pt is the state after loading, equal to the source step file; the ledger and outputs
    # of a run with no update (implementation-plan review item 1).
    led = json.loads((tmp_path / "ledger" / "Z.json").read_text())
    tp = led["throughput"]
    assert led["status"] == "complete" and tp["steps_done"] == k and led["grad_norms_first_step"] == k + 1
    assert tp["measured_steps"] == 0 and tp["tokens_per_s"] is None and tp["startup_s"] is None
    assert all(tp[x] is None for x in ("step_time_median_s", "step_time_p90_s", "opt_step_median_s",
                                       "first_train_loss", "final_train_loss"))
    assert tp["soap_refresh_count"] == 0 and led["clip_rate"] is None and tp["import_s"] > 0
    assert led["final_val_loss_full_fp32"] is not None and led["parent_checkpoint"] == str(step_k)
    assert np.load(ck / "Z" / "grad_norms.npy").shape == (0,)
    curve = [json.loads(x) for x in (ck / "Z" / "eval_curve.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in curve] == ["final_subset", "final_dev_full_fp32"]
    assert sorted(p.name for p in (ck / "Z").glob("*.pt")) == ["final.pt"]
    assert_equal_files(ck / "Z" / "final.pt", step_k)
    assert M.full_compare(load_ck(ck / "Z" / "final.pt"), load_ck(step_k), require_cuda=False)["differences"] == []
    layout = M.layout_record(load_ck(ck / "Z" / "final.pt"), load_ck(step_k))
    # (b) Y: equal at k + 1 and k + 6, and in the gradient norms of k + 1 .. k + 6.
    for y1, y3 in (("Y1", "Y3"), ("Y1s", "Y3s")):  # (c): the pair of (b) with the S environment
        assert_equal_files(ck / y3 / f"step_{k + 1:07d}.pt", ck / y1 / f"step_{k + 1:07d}.pt")
        assert_equal_files(ck / y3 / "final.pt", ck / y1 / "final.pt")
        assert np.array_equal(np.load(ck / y3 / "grad_norms.npy"), np.load(ck / y1 / "grad_norms.npy")[k:])
        assert load_ck(ck / y3 / "final.pt")["step"] == k + 6
    assert_equal_files(ck / "A" / "final.pt", ck / "Y1" / f"step_{k + 1:07d}.pt")  # as C4
    print(f"T6: 6 train.py processes in {seconds:.1f} s; Z final.pt against A step_{k:07d}.pt layout equal: "
          f"{layout['equal']} ({len(layout['differences'])} differences)")


# ----------------------------------------------------------------------------- T7: the installed torch

def test_t7_torch_and_the_dynamo_line():
    assert torch.__version__.split("+")[0] == "2.14.0"
    source = (Path(torch.__file__).parent / "_dynamo" / "convert_frame.py").read_text()
    assert X.HIT in source and "torch._dynamo hit config.%s (%s)" in source
    # The format of T5's warning is the source's, piece by piece (convert_frame.py 2009-2013).
    pieces = [r'"torch._dynamo hit config.%s (%s)\n"', r'"   function: %s\n"', r'"   last reason: %s\n"',
              r"""'To log all recompilation reasons, use TORCH_LOGS="recompiles".\n'""",
              r'"To diagnose recompilation issues, see %s"']
    assert all(p in source for p in pieces) and "".join(map(ast.literal_eval, pieces)) == HIT_FORMAT
    internal = (Path(torch.__file__).parent / "_logging" / "_internal.py").read_text()
    assert 'return "\\n".join(f"{prefix} {l}" for l in lines)' in internal  # the prefix on every line
    line = next(x for x in (JOBS_DIR / "p3c7_j3.sbatch").read_text().splitlines() if x.startswith("ENV_CHECK="))
    code = shlex.split(line[len("ENV_CHECK="):])[0]
    env = {k: v for k, v in os.environ.items() if k != "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES"}
    for label, extra, want in (("env default", {}, "True"), ("env S", {"TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES": "0"},
                                                                      "False")):
        res = subprocess.run([sys.executable, "-c", code, label], env=dict(env, **extra), capture_output=True,
                             text=True)
        assert res.returncode == 0 and res.stdout.strip() == f"{label}: automatic_dynamic_shapes {want}", res.stderr
