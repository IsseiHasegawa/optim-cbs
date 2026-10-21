"""Tests for spec 5-1 (specs/exp01/5-1_p5_jobs_and_check.md sec. 6, T2 and T3, with sec. 10): the job script
p5_train.sbatch and the submission helper p5_submit.sh.

Nothing is submitted or trained. The scripts run from a fake repository root (with the committed p2_verdict.json and
p4_stage1.json, which p5_runs.py reads) under a fake $PROJECT, with stand-ins for git (a clean tree at a fixed commit;
the code check and a dirty tree set per test; every call logged), nvidia-smi, squeue, sacct and sbatch. The fake python
runs p5_runs.py with this interpreter and logs every other call.
"""
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
COMMIT = "f" * 40
JOB_ID = "4242"
PY = "<PROJECT>/envs/soap/bin/python"
METHODS = ("adamw", "soap", "muon", "klsoap")
COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
          "--wandb-group", "exp01-pilot-P5", "--data-dir", "<PROJECT>/data/fineweb_edu_gpt2_7B", "--horizon-ot", "8",
          "--eval-divisions", "200", "--warmup-steps", "20", "--decay-frac", "0.10", "--final-lr-frac", "0",
          "--save-final"]
TAU = "19.785115694999902"
# The first-run --time values of spec 5-1 sec. 2 (method x B = 256, 4096).
TIMES = {("adamw", 256): "02:59:00", ("adamw", 4096): "02:54:00", ("soap", 256): "03:15:00", ("soap", 4096): "02:55:00",
         ("muon", 256): "03:05:00", ("muon", 4096): "02:54:00", ("klsoap", 256): "03:16:00",
         ("klsoap", 4096): "02:54:00"}
RID_ADAMW_256 = f"exp01-pilot-P5_adamw_B256_ot8_s101_j{JOB_ID}_lr1e-3"

FAKE_GIT = """#!/bin/sh
echo "$*" >> "$GITCALLS"
args=" $* "
case "$args" in
    *" rev-parse "*) echo COMMIT; exit 0 ;;
    *" status "*) [ -n "$FAKE_DIRTY" ] && echo "?? x"; exit 0 ;;
    *" log "*) echo "COMMIT Wed Oct 21 10:00:00 2026 -0400"; exit 0 ;;
    *" diff --quiet f54abb7 "*) exit ${FAKE_CODE_DIFF:-0} ;;
esac
exit 0
""".replace("COMMIT", COMMIT)
FAKE_PYTHON = """#!/bin/sh
case "$1" in *p5_runs.py) exec REALPY "$@" ;; esac
echo "$*" >> "$PROJECT/calls.txt"
case "$1" in scripts/train.py) exit ${FAKE_TRAIN_EXIT:-0} ;; *p4_eval_ckpts.py) exit ${FAKE_EVAL_EXIT:-0} ;; esac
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
n=$(wc -l < "$CALLS" | tr -d ' ')
[ "$n" = "$FAKE_SBATCH_FAIL_AT" ] && { echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1; }
echo "Submitted batch job $((7000 + n))"
"""


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tree:
    """A repository root, a $PROJECT with checkpoints, and a bin/ of stand-ins."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.repo, self.bin, self.project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
        jobs = self.repo / "experiments" / "exp01_pilot"
        (jobs / "results").mkdir(parents=True)
        for name in ("p5_train.sbatch", "p5_submit.sh", "p5_runs.py"):
            shutil.copy(JOBS_DIR / name, jobs)
        for name in ("p2_verdict.json", "p4_stage1.json"):
            shutil.copy(JOBS_DIR / "results" / name, jobs / "results")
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
        self.env = {}

    def checkpoints(self, rid, ks=(3, 5, 10), n=1022):
        d = self.project / "checkpoints" / rid
        d.mkdir(parents=True, exist_ok=True)
        for k in ks:
            (d / f"step_{k * n:07d}.pt").write_bytes(b"x")
        return d

    def run(self, args, dry=True, **extra):
        env = dict(os.environ, SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(self.project),
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"),
                   GITCALLS=str(self.tmp / "git_calls.txt"), SACCTCALLS=str(self.tmp / "sacct_calls.txt"),
                   **self.env, **extra)
        env.pop("DRY_RUN", None)
        if dry:
            env["DRY_RUN"] = "1"
        return subprocess.run(["/bin/bash", *args], capture_output=True, text=True, env=env, cwd=self.repo)

    def dry_lines(self, res):
        return [shlex.split(x[len("DRY_RUN: "):].replace(str(self.project), "<PROJECT>"))
                for x in res.stdout.splitlines() if x.startswith("DRY_RUN: ")
                and not x.startswith(("DRY_RUN: nothing", "DRY_RUN: step-1 list"))]

    def calls(self):
        path = self.project / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []


def train_args(m, b, lr, tag, cap, est, save_every):
    return [PY, "scripts/train.py", "--optimizer", m, "--lr", lr, "--global-batch", str(b), "--micro-batch", "32",
            "--cap-gpu-hours", cap, "--est-gpu-hours", est, "--run-tag", tag, *COMMON, "--clip-norm", TAU,
            "--save-every", str(save_every), "--eval-seqs", "11791", "--eval-precision", "bf16", "--eval-compile"]


def eval_args(job=JOB_ID):
    return [PY, "experiments/exp01_pilot/p4_eval_ckpts.py", "--list", f"<PROJECT>/exp01/P5/step1_list_{job}.txt",
            "--sizes", "256", "1024", "2048", "all", "--precisions", "bf16", "fp32", "--compile", "off", "--out",
            f"<PROJECT>/exp01/P5/step1_{job}.jsonl", "--wandb-group", "exp01-pilot-P5"]


def listed(t, res):
    return [x.strip().replace(str(t.project), "<PROJECT>") for x in res.stdout.splitlines() if x.startswith("  ")]


def step1_paths(rid, n=1022):
    return [f"{k} <PROJECT>/checkpoints/{rid}/step_{k * n:07d}.pt" for k in (3, 5, 10)]


# ----------------------------------------------------------------------------- T2: p5_train.sbatch

@pytest.mark.parametrize("name", ["p5_train.sbatch", "p5_submit.sh"])
def test_t2_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(JOBS_DIR / name)]).returncode == 0


def test_t2_headers():
    lines = (JOBS_DIR / "p5_train.sbatch").read_text().splitlines()
    for line in ("#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --output=logs/%x-%j.out",
                 "#SBATCH --no-requeue", "set -euo pipefail"):
        assert line in lines, line
    head = "\n".join(lines[:12])
    assert "48d11c4" in head and "spec 5-1" in head


def test_t2_first_256_dry_run(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "adamw", "256"])
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[0].startswith(f"job {JOB_ID} on ") and res.stdout.splitlines()[0].endswith(COMMIT)
    train, ev = t.dry_lines(res)
    assert train == train_args("adamw", 256, "1e-3", "lr1e-3", "2.65", "1.77", 1022)
    assert listed(t, res) == step1_paths(RID_ADAMW_256) and ev == eval_args()
    assert not (t.project / "exp01").exists() and not (t.project / "wandb").exists() and t.calls() == []


def test_t2_first_4096_has_no_step1(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "klsoap", "4096"])
    assert res.returncode == 0, res.stderr
    assert t.dry_lines(res) == [train_args("klsoap", 4096, "1e-3", "lr1e-3", "2.64", "1.76", 64)]
    assert listed(t, res) == [] and "step-1" not in res.stdout


def test_t2_u8x_re_s1_dry_runs(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "u8x", "adamw", "1024"])
    (train,) = t.dry_lines(res)
    assert res.returncode == 0 and train[:8] == [PY, "scripts/train.py", "--optimizer", "adamw", "--lr", "0.000547723",
                                                 "--global-batch", "1024"]
    assert train[train.index("--run-tag") + 1] == "lr0.000547723" and train[train.index("--save-every") + 1] == "256"
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "re", "adamw", "256"])
    train, ev = t.dry_lines(res)
    assert res.returncode == 0 and train[train.index("--run-tag") + 1] == "lr1e-3_rerun"
    assert listed(t, res) == step1_paths(RID_ADAMW_256 + "_rerun") and ev == eval_args()
    rid = "exp01-pilot-P5_adamw_B256_ot8_s101_j51000001_lr1e-3"
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "s1", "adamw", "256", rid])
    assert res.returncode == 0 and t.dry_lines(res) == [eval_args()] and listed(t, res) == step1_paths(rid)


@pytest.mark.parametrize("args, message", [
    (["first", "adamw", "512"], "is not a P5 job"), (["u8x", "adamw", "256"], "is not a P5 job"),
    (["s1", "adamw", "4096", "x"], "is not a P5 job"), (["first", "sgd", "256"], "unknown method"),
    (["s1", "adamw", "256"], "needs the run_id"), (["first", "adamw", "256", "x"], "only kind s1"),
    (["s1", "adamw", "256", "exp01-pilot-P5_adamw_B256_ot8_s101_j1_lr3e-3"], "is not a run_id"),
    (["s1", "adamw", "256", "exp01-pilot-P5_soap_B256_ot8_s101_j1_lr1e-3"], "is not a run_id"),
    (["s1", "adamw", "256", "exp01-pilot-P5_adamw_B256_ot8_s101_jx_lr1e-3"], "is not a run_id")])
def test_t2_refuses_arguments(tmp_path, args, message):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", *args])
    assert res.returncode == 1 and message in res.stderr and "DRY_RUN:" not in res.stdout


@pytest.mark.parametrize("args, name", [(["first", "adamw", "256"], "exp01-P5-adamw-B256"),
                                        (["u8x", "soap", "2048"], "exp01-P5-U8-soap-B2048"),
                                        (["re", "muon", "4096"], "exp01-P5-re-muon-B4096"),
                                        (["s1", "klsoap", "256", "exp01-pilot-P5_klsoap_B256_ot8_s101_j1_lr3e-3"],
                                         "exp01-P5-s1-klsoap")])
def test_t2_job_name(tmp_path, args, name):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", *args], dry=False, SLURM_JOB_NAME="p5_train.sbatch")
    assert res.returncode == 1 and f"is not {name}" in res.stderr and t.calls() == []


@pytest.mark.parametrize("env, code, message", [(dict(FAKE_CODE_DIFF="1"), 2, "differ from f54abb7"),
                                                (dict(FAKE_DIRTY="1"), 1, "not clean")])
def test_t2_checks(tmp_path, env, code, message):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "adamw", "256"], dry=False,
                SLURM_JOB_NAME="exp01-P5-adamw-B256", **env)
    assert res.returncode == code and message in res.stderr and t.calls() == []


def test_t2_kl_opt_missing(tmp_path):
    t = Tree(tmp_path)
    (t.repo / "third_party" / "kl_opt.py").unlink()
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "klsoap", "4096"], dry=False,
                SLURM_JOB_NAME="exp01-P5-klsoap-B4096")
    assert res.returncode == 1 and "kl_opt.py missing" in res.stderr and t.calls() == []


def test_t2_runs_train_and_step1(tmp_path):
    """The cmd line before the run, the run line after it, then step 1; p5_check.py reads the cmd line back as the
    arguments of the run and accepts it against the row."""
    P5 = load_module(JOBS_DIR / "p5_check.py", "p5_check")
    t = Tree(tmp_path)
    t.checkpoints(RID_ADAMW_256)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "adamw", "256"], dry=False,
                SLURM_JOB_NAME="exp01-P5-adamw-B256")
    assert res.returncode == 0, res.stderr
    lines = [x for x in res.stdout.splitlines() if x.startswith(("cmd ", "run ", "step1 "))]
    assert [x.split()[:2] for x in lines] == [["cmd", "1"], ["run", "1"], ["cmd", "step1"], ["step1", "exit"]]
    assert lines[1] == "run 1 lr1e-3 adamw exit 0" and lines[3] == "step1 exit 0"
    train_call, eval_call = t.calls()
    cmds = P5.P4.cmd_lines(res.stdout, "log")
    assert list(cmds) == [(1, "lr1e-3")] and " ".join(cmds[(1, "lr1e-3")][0][1:]) == train_call
    row = P5.R.Runs(t.repo / "experiments/exp01_pilot/results/p2_verdict.json",
                    t.repo / "experiments/exp01_pilot/results/p4_stage1.json").row("adamw", 256)["row"]
    run = dict(run_id=RID_ADAMW_256, tag="lr1e-3", method="adamw", batch=256, ledger={}, row=dict(zip(P5.R.COLUMNS,
                                                                                                    row)))
    assert P5.check_cmd(run, dict(cmds=cmds))["--eval-compile"] == 1
    lst = (t.project / "exp01" / "P5" / f"step1_list_{JOB_ID}.txt").read_text().splitlines()
    assert [x.replace(str(t.project), "<PROJECT>") for x in lst] == step1_paths(RID_ADAMW_256)
    assert eval_call.split()[0] == "experiments/exp01_pilot/p4_eval_ckpts.py"


def test_t2_step1_skipped_on_a_missing_checkpoint(tmp_path):
    t = Tree(tmp_path)
    d = t.checkpoints(RID_ADAMW_256, ks=(3, 10))
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "adamw", "256"], dry=False,
                SLURM_JOB_NAME="exp01-P5-adamw-B256")
    assert res.returncode == 1 and f"step1 skipped: {d / 'step_0005110.pt'}" in res.stdout
    assert "run 1 lr1e-3 adamw exit 0" in res.stdout and len(t.calls()) == 1  # training ran, no evaluation


def test_t2_training_failure_does_not_gate_step1(tmp_path):
    t = Tree(tmp_path)
    t.checkpoints(RID_ADAMW_256)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "adamw", "256"], dry=False,
                SLURM_JOB_NAME="exp01-P5-adamw-B256", FAKE_TRAIN_EXIT="7")
    assert res.returncode == 1 and "run 1 lr1e-3 adamw exit 7" in res.stdout and "step1 exit 0" in res.stdout
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "first", "adamw", "256"], dry=False,
                SLURM_JOB_NAME="exp01-P5-adamw-B256", FAKE_EVAL_EXIT="3")
    assert res.returncode == 1 and "run 1 lr1e-3 adamw exit 0" in res.stdout and "step1 exit 3" in res.stdout


def test_t2_s1_job_runs_only_step1(tmp_path):
    t = Tree(tmp_path)
    rid = "exp01-pilot-P5_adamw_B256_ot8_s101_j51000001_lr1e-3_rerun"
    t.checkpoints(rid)
    res = t.run(["experiments/exp01_pilot/p5_train.sbatch", "s1", "adamw", "256", rid], dry=False,
                SLURM_JOB_NAME="exp01-P5-s1-adamw")
    assert res.returncode == 0 and "step1 exit 0" in res.stdout and "run 1" not in res.stdout
    assert [x.split()[0] for x in t.calls()] == ["experiments/exp01_pilot/p4_eval_ckpts.py"]


# ----------------------------------------------------------------------------- T3: p5_submit.sh

def sacct(*rows):
    return "\n".join(f"{50000000 + i}|{name}|{state}|{elapsed}" for i, (name, state, elapsed) in enumerate(rows))


P4_USE = [("exp01-P4-jeval", "COMPLETED", "01:25:22"), ("exp01-P4-reeval4096", "COMPLETED", "00:14:38")]


def submitted(t, res):
    return [x[1:] for x in t.dry_lines(res)]


def test_t3_first(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "first"], FAKE_SACCT=sacct(*P4_USE))
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[0] == f"HEAD {COMMIT} Wed Oct 21 10:00:00 2026 -0400"
    assert submitted(t, res) == [["--job-name", f"exp01-P5-{m}-B{b}", "--time", TIMES[(m, b)],
                                  "experiments/exp01_pilot/p5_train.sbatch", "first", m, str(b)]
                                 for m in METHODS for b in (256, 4096)]
    out = res.stdout
    assert "use: 60.43 (P1-P3) + 2 x 1.6667 GPU-h (2 sacct rows exp01-P4-, exp01-P5-) = 63.76 SU" in out
    assert "jobs being submitted: 8" in out and "= 29.50 SU" in out and "reserve: 3.90 SU" in out
    assert "pilot rule: 98.16 <= 125.00 SU: PASS" in out and "<= 34.00 SU: PASS" in out
    assert "caps of the jobs being submitted: 21.83 GPU-h = 43.66 SU" in out and "~85 GB" in out
    assert out.splitlines()[-1] == "DRY_RUN: nothing was submitted" and t.sbatch_calls() == []
    assert "-X -P -n -S 2026-10-20 -o JobID,JobName,State,Elapsed" in (tmp_path / "sacct_calls.txt").read_text()


@pytest.mark.parametrize("form", [["first"], ["u8x", "1024"]])
@pytest.mark.parametrize("present", ["none", "some", "all"])
def test_t3_jobs_already_in_sacct(tmp_path, form, present):
    """Sec. 10: a job whose name is already in sacct is not submitted again; the rest is, with a note; if every job is
    there, nothing is submitted (exit 1)."""
    t = Tree(tmp_path)
    names = ([f"exp01-P5-{m}-B{b}" for m in METHODS for b in (256, 4096)] if form == ["first"] else
             [f"exp01-P5-U8-{m}-B1024" for m in METHODS])
    there = {"none": [], "some": names[:3], "all": names}[present]
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", *form],
                FAKE_SACCT=sacct(*P4_USE, *((n, "CANCELLED", "00:00:00") for n in there)))
    got = [x[1] for x in submitted(t, res)]
    assert got == [n for n in names if n not in there]
    if present == "all":
        assert res.returncode == 1 and "nothing is submitted" in res.stderr
    else:
        assert res.returncode == 0 and ("not the single submission of README 1208" in res.stdout) == (present == "some")


def test_t3_pilot_rule_refuses(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "first"],
                FAKE_SACCT=sacct(*P4_USE, ("exp01-P4-upper-adamw", "COMPLETED", "15:00:00")))
    assert res.returncode == 1 and "pilot rule: 128.16 <= 125.00 SU: REFUSED" in res.stdout
    assert t.dry_lines(res) == [] and "nothing is submitted" in res.stderr


def test_t3_reserve(tmp_path):
    t = Tree(tmp_path)
    flag = ["--u8x-not-due"]
    rid = "exp01-pilot-P5_adamw_B256_ot8_s101_j51000001_lr1e-3"
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "s1", rid, *flag],
                FAKE_SACCT=sacct(*P4_USE, ("exp01-P5-re-soap-B4096", "COMPLETED", "02:00:00")))
    assert res.returncode == 0 and "reserve: 0.00 SU (released: a P5 rerun is in sacct)" in res.stdout
    assert submitted(t, res) == [["--job-name", "exp01-P5-s1-adamw", "--time", "00:36:00",
                                  "experiments/exp01_pilot/p5_train.sbatch", "s1", "adamw", "256", rid]]
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "s1", rid, *flag],
                FAKE_SACCT=sacct(*P4_USE, ("exp01-P4-rerun-soap", "COMPLETED", "02:00:00")))
    assert res.returncode == 0 and "reserve: 3.90 SU" in res.stdout  # a P4 rerun keeps the P5 reserve
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "re", "adamw", "256", *flag], FAKE_SACCT=sacct(*P4_USE))
    assert res.returncode == 0 and "reserve: 0.00 SU (released: this is the rerun)" in res.stdout
    assert submitted(t, res) == [["--job-name", "exp01-P5-re-adamw-B256", "--time", "02:59:00",
                                  "experiments/exp01_pilot/p5_train.sbatch", "re", "adamw", "256"]]


def test_t3_u8x_due(tmp_path):
    t = Tree(tmp_path)
    args = ["experiments/exp01_pilot/p5_submit.sh", "re", "soap", "4096"]
    res = t.run(args + ["--u8x-due", "1024"], FAKE_SACCT=sacct(*P4_USE))
    assert res.returncode == 0 and "U at 8x: 14.27 SU (due, U = 1024)" in res.stdout
    res = t.run(args + ["--u8x-due", "1024"],
                FAKE_SACCT=sacct(*P4_USE, ("exp01-P5-U8-adamw-B1024", "COMPLETED", "02:00:00")))
    assert res.returncode == 0 and "U at 8x: 0.00 SU (already in sacct)" in res.stdout
    res = t.run(args + ["--u8x-not-due"], FAKE_SACCT=sacct(*P4_USE))
    assert res.returncode == 0 and "U at 8x: 0.00 SU (not due)" in res.stdout


@pytest.mark.parametrize("args", [["re", "adamw", "256", "x"], ["s1", "exp01-pilot-P5_adamw_B256_ot8_s101_j1_lr1e-3"],
                                  ["re", "adamw", "256"], ["u8x", "256"], ["u8x", "300"], ["second"]])
def test_t3_refuses_forms(tmp_path, args):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", *args], FAKE_SACCT=sacct(*P4_USE))
    assert res.returncode == 1 and t.dry_lines(res) == []


def test_t3_p5_limit(tmp_path):
    """34 SU (README 1333-1335): 2 x 16 h of P5 first jobs + a B = 256 rerun (3.98 SU) is refused; a rerun at B = 1024
    is outside the limit."""
    t = Tree(tmp_path)
    use = sacct(*P4_USE, ("exp01-P5-adamw-B256", "COMPLETED", "16:00:00"), ("exp01-P5-U8-adamw-B1024", "COMPLETED",
                                                                            "02:00:00"))
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "re", "muon", "256", "--u8x-not-due"], FAKE_SACCT=use)
    assert res.returncode == 1 and "<= 34.00 SU: REFUSED" in res.stdout and t.dry_lines(res) == []
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "re", "muon", "1024", "--u8x-not-due"], FAKE_SACCT=use)
    assert res.returncode == 0 and "P5 limit: not applied" in res.stdout and len(t.dry_lines(res)) == 1


@pytest.mark.parametrize("env, message", [
    (dict(FAKE_DIRTY="1"), "not clean"), (dict(FAKE_CODE_DIFF="1"), "differ from f54abb7"),
    (dict(FAKE_QUEUE="  49543542   exp01-P4-upper-adamw  RUNNING      12:00"), "in the queue"),
    (dict(FAKE_QUEUE="  49600001     exp01-P5-adamw-B256  PENDING       0:00"), "in the queue"),
    (dict(FAKE_QUEUE="  49600002     exp01-P5-adamw-B256 CONFIGURING    0:01"), "in the queue"),
    (dict(FAKE_QUEUE="  49600003   exp01-P4-upper-klsoap COMPLETING    2:10:00"), "in the queue")])
def test_t3_refuses(tmp_path, env, message):
    t = Tree(tmp_path)
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p5_submit.sh", "first"], dry=dry, FAKE_SACCT=sacct(*P4_USE), **env)
        assert res.returncode == 1 and message in res.stderr and "sbatch" not in res.stdout
    assert t.sbatch_calls() == []


def test_t3_logs_missing(tmp_path):
    t = Tree(tmp_path)
    (t.repo / "logs").rmdir()
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "first"])
    assert res.returncode == 1 and "logs/ is missing" in res.stderr


def test_t3_submits_and_never_pulls(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "u8x", "2048"], dry=False, FAKE_SACCT=sacct(*P4_USE))
    assert res.returncode == 0, res.stderr
    assert [x for x in res.stdout.splitlines() if x.startswith("exp01-P5-U8-")] == [
        f"exp01-P5-U8-{m}-B2048 {7001 + i}" for i, m in enumerate(METHODS)]
    assert t.sbatch_calls()[0].split() == ["--job-name", "exp01-P5-U8-adamw-B2048", "--time", "02:54:00",
                                           "experiments/exp01_pilot/p5_train.sbatch", "u8x", "adamw", "2048"]
    assert "REMINDER: submit only after p5_check.py --stage 1" in res.stdout
    for line in (tmp_path / "git_calls.txt").read_text().splitlines():  # word by word (spec 5-1 sec. 11 item 14)
        assert not {"pull", "fetch"} & set(line.split()), line


def test_t3_other_queue_jobs_do_not_block(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "first"], FAKE_SACCT=sacct(*P4_USE),
                FAKE_QUEUE="  49600009          interactive  RUNNING       1:00")
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("args", [
    ["re", "adamw", "256", "--u8x-not-due", "--p2-verdict=x.json"], ["re", "adamw", "256", "--p2-verdict=x.json"],
    ["re", "adamw", "256", "--u8x-due", "1024", "--p4-stage1", "x.json"], ["re", "adamw", "256", "--u8x-due", "x"],
    ["re", "adamw", "256", "--u8x-due"], ["re", "--u8x-not-due", "256", "--u8x-not-due"],
    ["s1", "exp01-pilot-P5_adamw_B256_ot8_s101_j1_lr1e-3", "--u8x-not-due", "--p2-verdict=x.json"],
    ["s1", "--p2-verdict=x.json", "--u8x-not-due"], ["u8x", "--p2-verdict=x.json"], ["first", "--p2-verdict=x.json"],
    ["u8x", "01024"], ["re", "adamw", "0256", "--u8x-not-due"], ["re", "adamw", "256", "--u8x-due", "01024"]])
def test_t3_only_the_flags_reach_p5_runs(tmp_path, args):
    """Sec. 11 item 11: re and s1 take exactly --u8x-not-due or --u8x-due <number>; nothing else is passed on (an
    option of p5_runs.py would change the rows and --time)."""
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", *args], FAKE_SACCT=sacct(*P4_USE))
    assert res.returncode == 1 and "usage" in res.stderr and t.dry_lines(res) == []
    assert not (tmp_path / "sacct_calls.txt").exists()  # refused before the checks and sacct


def test_t3_sbatch_fails_on_the_way(tmp_path):
    """The third sbatch fails: the two jobs before it stay submitted (printed), nothing more is submitted."""
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p5_submit.sh", "first"], dry=False, FAKE_SACCT=sacct(*P4_USE),
                FAKE_SBATCH_FAIL_AT="3")
    assert res.returncode == 1 and "sbatch failed for exp01-P5-soap-B256; nothing more is submitted" in res.stderr
    assert [x for x in res.stdout.splitlines() if x.startswith("exp01-P5-")] == ["exp01-P5-adamw-B256 7001",
                                                                                "exp01-P5-adamw-B4096 7002"]
    assert len(t.sbatch_calls()) == 3


def test_t3_sacct_fails(tmp_path):
    t = Tree(tmp_path)
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p5_submit.sh", "first"], dry=dry, FAKE_SACCT_FAIL="1")
        assert res.returncode == 1 and "sacct failed; nothing is submitted" in res.stderr and t.dry_lines(res) == []
    assert t.sbatch_calls() == []


def test_t3_u8x_refused_on_budget(tmp_path):
    """U at 8x (14.27 SU at U = 1024) does not fit: refused, nothing submitted, the u8x_budget reminder printed."""
    t = Tree(tmp_path)
    use = sacct(*P4_USE, ("exp01-P4-upper-adamw", "COMPLETED", "22:00:00"))
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p5_submit.sh", "u8x", "1024"], dry=dry, FAKE_SACCT=use)
        assert res.returncode == 1 and "pilot rule: 126.93 <= 125.00 SU: REFUSED" in res.stdout  # 107.76 + 14.27 + 4.9
        assert "record u8x_budget = refused" in res.stdout and "nothing is submitted" in res.stderr
    assert t.sbatch_calls() == []
