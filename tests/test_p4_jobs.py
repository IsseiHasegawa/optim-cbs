"""Tests for spec 4-1 (specs/exp01/4-1_p4_eval_and_check.md sec. 5, T7, with the decisions of sec. 6a): the P4 job
scripts p4_jeval.sbatch, p4_reeval4096.sbatch, p4_upper.sbatch and the submission helper p4_submit.sh.

Nothing is submitted or evaluated. The scripts run from a fake repository root with a fake checkpoint tree under a
fake $PROJECT, and stand-ins for git (a clean tree at a fixed commit; the code check, tracked and changed files set per
test), nvidia-smi, squeue and sbatch. The fake python logs its arguments, except for p4_setting.py, which it runs with
this interpreter (the jobs read the evaluation setting through it).
"""
import importlib.util
import json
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
P3_R2_JOBS = dict(adamw="49499450", soap="49499451", muon="49499452", klsoap="49499453")
CENTRE = {("adamw", 16): "1e-3", ("adamw", 256): "1e-3", ("adamw", 4096): "3e-4", ("soap", 16): "1e-3",
          ("soap", 256): "3e-3", ("soap", 4096): "3e-3", ("muon", 16): "0.006", ("muon", 256): "0.02",
          ("muon", 4096): "0.06", ("klsoap", 16): "1e-3", ("klsoap", 256): "3e-3", ("klsoap", 4096): "1e-3"}
N = {16: 2043, 256: 128, 4096: 8}
EVAL = "experiments/exp01_pilot/results/p4_eval.json"
DECISIONS = "experiments/exp01_pilot/p4_user_decisions.tsv"
TSV = "experiments/exp01_pilot/p4_upper_runs.tsv"
# The 256 bf16 run list (tests/test_p4_check.py UPPER_256): method, B, LR, est, cap.
UPPER_256 = [("adamw", "2048", "0.00040536", "0.38", "0.57"), ("adamw", "1024", "0.000547723", "0.21", "0.31"),
             ("adamw", "512", "0.000740083", "0.21", "0.31"), ("soap", "2048", "0.003", "0.38", "0.57"),
             ("soap", "1024", "0.003", "0.21", "0.32"), ("soap", "512", "0.003", "0.22", "0.33"),
             ("muon", "2048", "0.0455901", "0.38", "0.57"), ("muon", "1024", "0.034641", "0.21", "0.31"),
             ("muon", "512", "0.0263215", "0.21", "0.32"), ("klsoap", "2048", "0.00131607", "0.38", "0.57"),
             ("klsoap", "1024", "0.00173205", "0.21", "0.32"), ("klsoap", "512", "0.00227951", "0.22", "0.33")]
COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
          "--wandb-group", "exp01-pilot-P4", "--data-dir", "<PROJECT>/data/fineweb_edu_gpt2_7B", "--horizon-ot", "1",
          "--eval-divisions", "200", "--warmup-steps", "20", "--decay-frac", "0.10", "--final-lr-frac", "0",
          "--save-final"]

FAKE_GIT = """#!/bin/sh
args=" $* "
case "$args" in
    *" rev-parse "*) echo COMMIT; exit 0 ;;
    *" status "*) [ -n "$FAKE_DIRTY" ] && echo "?? x"; exit 0 ;;
    *" log "*) echo "COMMIT Wed Oct 21 10:00:00 2026 -0400"; exit 0 ;;
    *" ls-files "*) for f in $FAKE_TRACKED; do case "$args" in *" $f "*) exit 0 ;; esac; done; exit 1 ;;
    *" diff --quiet f54abb7 "*) exit ${FAKE_CODE_DIFF:-0} ;;
    *" diff --quiet HEAD "*) for f in $FAKE_CHANGED; do case "$args" in *" $f "*) exit 1 ;; esac; done; exit 0 ;;
esac
exit 0
""".replace("COMMIT", COMMIT)
FAKE_PYTHON = """#!/bin/sh
case "$1" in *p4_setting.py) exec REALPY "$@" ;; esac
echo "$*" >> "$PROJECT/calls.txt"
case " $* " in *" --compile $FAKE_FAIL_COMPILE "*) exit 3 ;; esac
exit 0
""".replace("REALPY", sys.executable)
FAKE_SQUEUE = """#!/bin/sh
echo "     JOBID                     NAME    STATE       TIME"
[ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE"
exit 0
"""
FAKE_SBATCH = """#!/bin/sh
echo "$*" >> "$CALLS"
n=$(wc -l < "$CALLS" | tr -d ' ')
echo "Submitted batch job $((7000 + n))"
"""


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rid3(m, b, tag):
    return f"exp01-pilot-P3-r1_{m}_B{b}_ot1_s101_j{P3_R2_JOBS[m]}_{tag}"


class Tree:
    """A repository root, a $PROJECT with checkpoints, and a bin/ of stand-ins."""

    def __init__(self, tmp_path, checkpoints=True):
        self.tmp = tmp_path
        self.repo, self.bin, self.project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
        jobs = self.repo / "experiments" / "exp01_pilot"
        (jobs / "results").mkdir(parents=True)
        for name in ("p4_jeval.sbatch", "p4_reeval4096.sbatch", "p4_upper.sbatch", "p4_submit.sh", "p4_setting.py"):
            shutil.copy(JOBS_DIR / name, jobs)
        for rel in ("scripts/train.py", "third_party/kl_opt.py"):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text("")
        (self.repo / "logs").mkdir()
        self.bin.mkdir()
        py = self.project / "envs" / "soap" / "bin" / "python"
        py.parent.mkdir(parents=True)
        for path, body in ((self.bin / "git", FAKE_GIT), (self.bin / "nvidia-smi", "#!/bin/sh\necho 'NVIDIA H100'\n"),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "sbatch", FAKE_SBATCH), (py, FAKE_PYTHON)):
            path.write_text(body)
            path.chmod(0o755)
        self.env = dict(FAKE_TRACKED="", FAKE_CHANGED="")
        if checkpoints:
            for m in METHODS:
                for b, ks in ((16, range(1, 11)), (256, range(1, 11)), (4096, range(1, 19))):
                    d = self.project / "checkpoints" / rid3(m, b, f"lr{CENTRE[(m, b)]}_c")
                    d.mkdir(parents=True, exist_ok=True)
                    for k in ks:
                        (d / f"step_{k * N[b]:07d}.pt").write_bytes(b"x" * (100 + k))

    def file(self, rel, text, tracked=True):
        path = self.repo / rel
        path.write_text(text)
        if tracked:
            self.env["FAKE_TRACKED"] += f" {rel}"

    def run(self, args, dry=True, **extra):
        env = dict(os.environ, SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(self.project),
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"),
                   **self.env, **extra)
        env.pop("DRY_RUN", None)
        if dry:
            env["DRY_RUN"] = "1"
        return subprocess.run(["/bin/bash", *args], capture_output=True, text=True, env=env, cwd=self.repo)

    def dry_lines(self, res):
        return [shlex.split(x[len("DRY_RUN: "):].replace(str(self.project), "<PROJECT>"))
                for x in res.stdout.splitlines() if x.startswith("DRY_RUN: ") and not x.startswith("DRY_RUN: nothing")]

    def calls(self):
        path = self.project / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []


def eval_json(chosen):
    return json.dumps({"values": {"chosen": chosen}})


def decisions(**values):
    return "key\tvalue\tdecided_at\tnote\n" + "".join(f"{k}\t{v}\t2026-10-21\tt\n" for k, v in values.items())


def upper_tsv(precision="bf16", compile_="off", seqs="256", header=True):
    rows = [(m, b, lr, f"lr{lr}_B{b}", seqs, precision, compile_, est, cap) for m, b, lr, est, cap in UPPER_256]
    return (f"# written_by p4_check.py {'a' * 40}\n" if header else "") + "".join("\t".join(r) + "\n" for r in rows)


@pytest.mark.parametrize("name", ["p4_jeval.sbatch", "p4_reeval4096.sbatch", "p4_upper.sbatch", "p4_submit.sh"])
def test_t7_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(JOBS_DIR / name)]).returncode == 0


@pytest.mark.parametrize("name", ["p4_jeval.sbatch", "p4_reeval4096.sbatch", "p4_upper.sbatch"])
def test_t7_headers(name):
    lines = (JOBS_DIR / name).read_text().splitlines()
    for line in ("#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --output=logs/%x-%j.out",
                 "#SBATCH --no-requeue"):
        assert line in lines, line
    if name == "p4_jeval.sbatch":
        assert "#SBATCH --job-name=exp01-P4-jeval" in lines and "#SBATCH --time=02:29:00" in lines


# ----------------------------------------------------------------------------- J-eval

def test_t7_jeval_dry_run(tmp_path):
    P3 = load_module(JOBS_DIR / "p3_check.py", "p3_check")
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p4_jeval.sbatch"])
    assert res.returncode == 0, res.stderr
    listed = [x.split() for x in res.stdout.splitlines() if x.startswith("  ")]
    want = [(k, f"<PROJECT>/checkpoints/{P3.run_id(m, b, P3_R2_JOBS[m], f'lr{CENTRE[(m, b)]}_c')}/"
                f"step_{k * N[b]:07d}.pt") for m in METHODS for b in (16, 256) for k in range(1, 11)]
    assert [(int(k), path.replace(str(t.project), "<PROJECT>")) for k, _, path in listed] == want  # 80 lines
    assert all(int(size) == 100 + int(k) for k, size, _ in listed)  # sizes from ls -l
    part1, part2 = t.dry_lines(res)
    assert part1 == [PY, "experiments/exp01_pilot/p4_eval_ckpts.py", "--list",
                     f"<PROJECT>/exp01/P4/jeval_list_{JOB_ID}.txt", "--sizes", "256", "1024", "2048", "all",
                     "--precisions", "bf16", "fp32", "--compile", "off", "--out",
                     f"<PROJECT>/exp01/P4/jeval_{JOB_ID}.jsonl", "--wandb-group", "exp01-pilot-P4"]
    assert part2 == [PY, "experiments/exp01_pilot/p4_eval_ckpts.py", "--list",
                     f"<PROJECT>/exp01/P4/jeval_list_compile_{JOB_ID}.txt", "--sizes", "2048", "all", "--precisions",
                     "bf16", "fp32", "--compile", "on", "--out", f"<PROJECT>/exp01/P4/jeval_compile_{JOB_ID}.jsonl",
                     "--wandb-group", "exp01-pilot-P4"]
    assert not (t.project / "exp01").exists() and t.calls() == []  # DRY_RUN writes and runs nothing


def test_t7_jeval_missing_checkpoint(tmp_path):
    t = Tree(tmp_path)
    missing = t.project / "checkpoints" / rid3("muon", 256, "lr0.02_c") / "step_0000896.pt"
    missing.unlink()
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p4_jeval.sbatch"], dry=dry)
        assert res.returncode == 2 and str(missing) in res.stderr and "1 of 80" in res.stderr
        assert "DRY_RUN:" not in res.stdout and t.calls() == []


@pytest.mark.parametrize("script, args", [("p4_jeval.sbatch", []), ("p4_reeval4096.sbatch", []),
                                          ("p4_upper.sbatch", ["adamw"])])
def test_t7_code_check_fails(tmp_path, script, args):
    t = Tree(tmp_path)
    res = t.run([f"experiments/exp01_pilot/{script}", *args], FAKE_CODE_DIFF="1")
    assert res.returncode == 2 and "differ from f54abb7" in res.stderr and "DRY_RUN:" not in res.stdout


def test_t7_jeval_runs_both_parts(tmp_path):
    t = Tree(tmp_path)
    res = t.run(["experiments/exp01_pilot/p4_jeval.sbatch"], dry=False, FAKE_FAIL_COMPILE="none")
    assert res.returncode == 0, res.stderr
    lst = (t.project / "exp01" / "P4" / f"jeval_list_{JOB_ID}.txt").read_text().splitlines()
    compile_list = (t.project / "exp01" / "P4" / f"jeval_list_compile_{JOB_ID}.txt").read_text().splitlines()
    assert len(lst) == 80 and len(compile_list) == 8 and all(x.startswith("5 ") for x in compile_list)
    assert len(t.calls()) == 2 and "part 1 exit 0" in res.stdout and "part 2 exit 0" in res.stdout
    (t.project / "calls.txt").unlink()
    res = t.run(["experiments/exp01_pilot/p4_jeval.sbatch"], dry=False, FAKE_FAIL_COMPILE="off")
    assert res.returncode == 1 and "part 1 exit 3" in res.stdout and "part 2 exit 0" in res.stdout
    assert len(t.calls()) == 2  # part 2 ran after part 1 failed (6a Q8)


# ----------------------------------------------------------------------------- B = 4096 re-evaluation

@pytest.mark.parametrize("case, message", [
    ("missing", "missing or not committed"), ("untracked", "missing or not committed"),
    ("changed", "missing or not committed"), ("p3 setting", "P3 setting"),
    ("compile undecided", "decision needed"), ("decisions untracked", "is not committed")])
def test_t7_reeval_refuses(tmp_path, case, message):
    t = Tree(tmp_path)
    if case != "missing":
        t.file(EVAL, eval_json("256 bf16" if case == "p3 setting" else "2048 bf16"), tracked=case != "untracked")
    if case == "changed":
        t.env["FAKE_CHANGED"] = EVAL
    if case == "decisions untracked":
        t.file(DECISIONS, decisions(compile="off"), tracked=False)
    res = t.run(["experiments/exp01_pilot/p4_reeval4096.sbatch"])
    assert res.returncode == 1 and message in res.stderr and "DRY_RUN:" not in res.stdout


@pytest.mark.parametrize("chosen, decided, want", [
    ("2048 bf16", dict(compile="off"), ["2048", "bf16", "off"]),
    ("all fp32", dict(compile="on"), ["all", "fp32", "on"]),
    ("1024 fp32", {}, ["1024", "fp32", "off"]),
    (None, dict(chosen_setting="1024 bf16"), ["1024", "bf16", "off"])])
def test_t7_reeval_dry_run(tmp_path, chosen, decided, want):
    t = Tree(tmp_path)
    t.file(EVAL, eval_json(chosen))
    if decided:
        t.file(DECISIONS, decisions(**decided))
    res = t.run(["experiments/exp01_pilot/p4_reeval4096.sbatch"])
    assert res.returncode == 0, res.stderr
    listed = [x.split() for x in res.stdout.splitlines() if x.startswith("  ")]
    assert len(listed) == 72 and {k for k, _, _ in listed} == {str(k) for k in range(1, 19)}
    assert all(p.endswith(f"step_{int(k) * 8:07d}.pt") and "_B4096_" in p for k, _, p in listed)
    (cmd,) = t.dry_lines(res)
    assert cmd == [PY, "experiments/exp01_pilot/p4_eval_ckpts.py", "--list",
                   f"<PROJECT>/exp01/P4/reeval4096_list_{JOB_ID}.txt", "--sizes", want[0], "--precisions", want[1],
                   "--compile", want[2], "--out", f"<PROJECT>/exp01/P4/reeval4096_{JOB_ID}.jsonl", "--wandb-group",
                   "exp01-pilot-P4"]


def test_t7_reeval_job_name(tmp_path):
    t = Tree(tmp_path)
    t.file(EVAL, eval_json("1024 fp32"))
    res = t.run(["experiments/exp01_pilot/p4_reeval4096.sbatch"], dry=False, SLURM_JOB_NAME="p4_reeval4096.sbatch")
    assert res.returncode == 1 and "is not exp01-P4-reeval4096" in res.stderr and t.calls() == []


# ----------------------------------------------------------------------------- upper-end runs

@pytest.mark.parametrize("precision, compile_, seqs, flag", [("bf16", "off", "256", "--no-eval-compile"),
                                                             ("fp32", "on", "11791", "--eval-compile")])
def test_t7_upper_dry_run(tmp_path, precision, compile_, seqs, flag):
    t = Tree(tmp_path, checkpoints=False)
    t.file(TSV, upper_tsv(precision, compile_, seqs))
    for m in METHODS:
        res = t.run(["experiments/exp01_pilot/p4_upper.sbatch", m])
        assert res.returncode == 0, res.stderr
        got = [cmd[2:] for cmd in t.dry_lines(res)]
        want = [["--optimizer", m, "--lr", lr, "--global-batch", b, "--micro-batch", "32", "--cap-gpu-hours", cap,
                 "--est-gpu-hours", est, "--run-tag", f"lr{lr}_B{b}", *COMMON, "--eval-seqs", seqs,
                 "--eval-precision", precision, flag] for mm, b, lr, est, cap in UPPER_256 if mm == m]
        assert got == want  # B = 2048, 1024, 512 in file order, the TSV's LR strings


@pytest.mark.parametrize("case, message", [("missing", "missing or not committed"),
                                           ("untracked", "missing or not committed"),
                                           ("changed", "missing or not committed"), ("no header", "written_by"),
                                           ("no row", "no row for muon"), ("job name", "is not exp01-P4-upper-muon")])
def test_t7_upper_refuses(tmp_path, case, message):
    t = Tree(tmp_path, checkpoints=False)
    if case != "missing":
        text = upper_tsv(header=case != "no header")
        if case == "no row":
            text = "".join(x + "\n" for x in text.splitlines() if not x.startswith("muon"))
        t.file(TSV, text, tracked=case != "untracked")
    if case == "changed":
        t.env["FAKE_CHANGED"] = TSV
    res = t.run(["experiments/exp01_pilot/p4_upper.sbatch", "muon"], dry=case != "job name",
                **({"SLURM_JOB_NAME": "x"} if case == "job name" else {}))
    assert res.returncode == 1 and message in res.stderr and t.calls() == [] and "DRY_RUN: " not in res.stdout


def test_t7_upper_runs_and_log_lines(tmp_path):
    t = Tree(tmp_path, checkpoints=False)
    t.file(TSV, upper_tsv())
    res = t.run(["experiments/exp01_pilot/p4_upper.sbatch", "soap"], dry=False, SLURM_JOB_NAME="exp01-P4-upper-soap",
                FAKE_FAIL_COMPILE="none")
    assert res.returncode == 0, res.stderr
    assert [x for x in res.stdout.splitlines() if x.startswith("run ")] == [
        "run 1 lr0.003_B2048 soap exit 0", "run 2 lr0.003_B1024 soap exit 0", "run 3 lr0.003_B512 soap exit 0"]
    assert len(t.calls()) == 3


def test_t7_upper_cmd_lines(tmp_path):
    """Review item 4 (compile): before each run the job prints 'cmd <n> <tag> <the train.py command, printf %q>';
    p4_check.py reads it back as the arguments the run was given. DRY_RUN prints no cmd line."""
    P4 = load_module(JOBS_DIR / "p4_check.py", "p4_check")
    t = Tree(tmp_path, checkpoints=False)
    t.file(TSV, upper_tsv("fp32", "on", "11791"))
    res = t.run(["experiments/exp01_pilot/p4_upper.sbatch", "klsoap"], dry=False,
                SLURM_JOB_NAME="exp01-P4-upper-klsoap", FAKE_FAIL_COMPILE="none")
    assert res.returncode == 0, res.stderr
    rows = [(n, f"lr{lr}_B{b}", lr) for n, (_, b, lr, _, _) in enumerate(
        [r for r in UPPER_256 if r[0] == "klsoap"], 1)]
    assert [x.split()[:3] for x in res.stdout.splitlines() if x.startswith(("cmd ", "run "))] == [
        [word, str(n), tag] for n, tag, _ in rows for word in ("cmd", "run")]  # each cmd line before its run
    cmds = P4.cmd_lines(res.stdout, "log")
    assert list(cmds) == [(n, tag) for n, tag, _ in rows] and all(len(v) == 1 for v in cmds.values())
    argvs = [v[0] for v in cmds.values()]
    assert all(a[0] == str(t.project / "envs" / "soap" / "bin" / "python") for a in argvs)
    assert [" ".join(a[1:]) for a in argvs] == t.calls()  # the command that ran
    assert [P4.cmd_values(a) for a in argvs] == [
        dict(lr=lr, tag=tag, eval_seqs="11791", eval_precision="fp32", eval_compile="on") for _, tag, lr in rows]
    res = t.run(["experiments/exp01_pilot/p4_upper.sbatch", "klsoap"])
    assert res.returncode == 0 and not [x for x in res.stdout.splitlines() if x.startswith("cmd ")]


# ----------------------------------------------------------------------------- p4_submit.sh

def test_t7_submit_jeval(tmp_path):
    t = Tree(tmp_path, checkpoints=False)
    res = t.run(["experiments/exp01_pilot/p4_submit.sh", "jeval"])
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[0] == f"HEAD {COMMIT} Wed Oct 21 10:00:00 2026 -0400"
    assert t.dry_lines(res) == [["sbatch", "experiments/exp01_pilot/p4_jeval.sbatch"]]
    res = t.run(["experiments/exp01_pilot/p4_submit.sh", "jeval"], dry=False)
    assert res.returncode == 0 and res.stdout.splitlines()[-1] == "exp01-P4-jeval 7001"


@pytest.mark.parametrize("env, message", [
    (dict(FAKE_DIRTY="1"), "not clean"), (dict(FAKE_CODE_DIFF="1"), "differ from f54abb7"),
    (dict(FAKE_QUEUE="  49500001       exp01-P3-r2-soap  RUNNING      12:00"), "running or pending"),
    (dict(FAKE_QUEUE="  49500002          exp01-P4-jeval  PENDING       0:00"), "running or pending")])
def test_t7_submit_refuses(tmp_path, env, message):
    t = Tree(tmp_path, checkpoints=False)
    for dry in (True, False):
        res = t.run(["experiments/exp01_pilot/p4_submit.sh", "jeval"], dry=dry, **env)
        assert res.returncode == 1 and message in res.stderr and "sbatch" not in res.stdout
    assert not (tmp_path / "sbatch_calls.txt").exists()


def test_t7_submit_other_jobs_do_not_block(tmp_path):
    t = Tree(tmp_path, checkpoints=False)
    res = t.run(["experiments/exp01_pilot/p4_submit.sh", "jeval"],
                FAKE_QUEUE="  49500003         interactive  RUNNING       1:00\n"
                           "  49500004   exp01-P3-r1-x  COMPLETED  0:10")
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("chosen, decided, wall", [("2048 bf16", dict(compile="off"), "00:45:00"),
                                                   ("all fp32", dict(compile="off"), "01:26:00"),
                                                   ("256 fp32", {}, "00:42:00")])
def test_t7_submit_reeval_time(tmp_path, chosen, decided, wall):
    """--time = cap + 15 min, rounded up to the minute (6a); cap = 1.5 x (72 x (size x per-sequence time + 5 s)
    + 644 s): 2048 bf16 0.49 h -> 44.4 -> 45 min; all fp32 1.18 h -> 85.8 -> 86 min; 256 fp32 0.44 h -> 41.4
    -> 42 min."""
    t = Tree(tmp_path, checkpoints=False)
    t.file(EVAL, eval_json(chosen))
    if decided:
        t.file(DECISIONS, decisions(**decided))
    res = t.run(["experiments/exp01_pilot/p4_submit.sh", "reeval4096"])
    assert res.returncode == 0, res.stderr
    assert t.dry_lines(res) == [["sbatch", "--job-name", "exp01-P4-reeval4096", "--time", wall,
                                 "experiments/exp01_pilot/p4_reeval4096.sbatch"]]


def test_t7_submit_reeval_refuses_p3_setting(tmp_path):
    t = Tree(tmp_path, checkpoints=False)
    t.file(EVAL, eval_json("256 bf16"))
    res = t.run(["experiments/exp01_pilot/p4_submit.sh", "reeval4096"])
    assert res.returncode == 1 and "P3 setting" in res.stderr and t.dry_lines(res) == []


def test_t7_submit_upper_time(tmp_path):
    """Per method: the sum of the TSV caps + 15 min, rounded up to the minute (adamw 1.19 h -> 87 min)."""
    t = Tree(tmp_path, checkpoints=False)
    t.file(TSV, upper_tsv())
    res = t.run(["experiments/exp01_pilot/p4_submit.sh", "upper"])
    assert res.returncode == 0, res.stderr
    walls = dict(adamw="01:27:00", soap="01:29:00", muon="01:27:00", klsoap="01:29:00")
    assert t.dry_lines(res) == [["sbatch", "--job-name", f"exp01-P4-upper-{m}", "--time", walls[m],
                                 "experiments/exp01_pilot/p4_upper.sbatch", m] for m in METHODS]
    assert "total: estimates 3.22 GPU-hours = 6.44 SU" in res.stdout
    res = t.run(["experiments/exp01_pilot/p4_submit.sh", "upper"], dry=False)
    assert res.returncode == 0 and [x for x in res.stdout.splitlines() if x.startswith("exp01-P4-upper-")] == [
        f"exp01-P4-upper-{m} {7001 + i}" for i, m in enumerate(METHODS)]
