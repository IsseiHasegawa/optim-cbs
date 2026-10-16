"""Tests for spec 2-1 (specs/exp01/2-1_p2_jobs_and_check.md sec. 5, T8 and T8b): the four P2 job scripts.

Nothing is submitted. A fake git (a clean tree at a fixed commit) stands in for the repository. T8 checks the DRY_RUN
commands against a table written out here from README "P2: setup", "Jobs and runs" (not derived from the scripts).
T8b runs the non-DRY_RUN path with a fake python and a fake nvidia-smi, so that the log lines and exit codes the
analysis reads are those the scripts print.
"""
import importlib.util
import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
JOB_ID = "4242"
PY = "<PROJECT>/envs/soap/bin/python"
# README "P2: setup", "Jobs and runs" (2026-10-15) and spec 2-1 sec. 3.1-3, written out.
COMMON = ["--experiment", "exp01", "--role", "pilot", "--seed", "101", "--seed-role", "development",
          "--wandb-group", "exp01-pilot-P2-r1", "--data-dir", "<PROJECT>/data/fineweb_edu_gpt2_7B", "--horizon-ot", "8",
          "--eval-divisions", "200", "--warmup-steps", "20", "--max-steps", "220", "--save-final"]
LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")
# (B, micro-batch, run tag or None, cap, est) per run, in job order.
K_JOB = [(16, 16, "r1", "0.3", "0.12"), (16, 16, "nodiag", "0.1", "0.02"), (16, 16, "r2", "0.1", "0.02"),
         (64, 32, None, "0.1", "0.03"), (256, 32, None, "0.15", "0.05"), (1024, 32, None, "0.25", "0.1"),
         (4096, 32, None, "0.6", "0.3")]
PLAIN_JOB = [(16, 16, None, "0.3", "0.12"), (64, 32, None, "0.1", "0.03"), (256, 32, None, "0.15", "0.05"),
             (1024, 32, None, "0.25", "0.1"), (4096, 32, None, "0.6", "0.3")]
SCRIPTS = dict(p2_j1_adamw=("adamw", K_JOB, "exp01-P2-J1-adamw", "02:09:00"),
               p2_j2_soap=("soap", PLAIN_JOB, "exp01-P2-J2-soap", "01:39:00"),
               p2_j3_muon=("muon", PLAIN_JOB, "exp01-P2-J3-muon", "01:39:00"),
               p2_j4_klsoap=("klsoap", K_JOB, "exp01-P2-J4-klsoap", "01:51:00"))
RID_B1024 = "exp01-pilot-P2-r1_adamw_B1024_ot8_s101_j4242"
EVAL = ["<PROJECT>/checkpoints/" + RID_B1024 + "/final.pt", "--sizes", "256", "256", "1024", "2048", "all", "all",
        "--precisions", "bf16", "fp32", "--compile", "both", "--out", "<PROJECT>/exp01/P2/eval_checkpoint_4242.jsonl",
        "--wandb-group", "exp01-pilot-P2-r1"]


def expected(name):
    method, runs, _, _ = SCRIPTS[name]
    cmds = []
    for batch, micro, tag, cap, est in runs:
        opts = ["--optimizer", method, "--lr", LR[method], "--global-batch", str(batch), "--micro-batch", str(micro),
                "--cap-gpu-hours", cap, "--est-gpu-hours", est, *COMMON]
        opts += ["--run-tag", tag] if tag else []
        opts += ["--diag-every", "0"] if tag == "nodiag" else []
        cmds.append(([PY, "scripts/train.py"], opts))
    if method == "adamw":
        cmds.append(([PY, "scripts/eval_checkpoint.py"], EVAL))
    return cmds


def groups(tokens):
    """Options with their values, in order of appearance; positional arguments before the first option kept first."""
    out = []
    for t in tokens:
        if t.startswith("--") or not out:
            out.append([t])
        else:
            out[-1].append(t)
    return [tuple(g) for g in out]


def fake_tree(tmp_path, python_body=None):
    repo, bin_dir, project = tmp_path / "repo", tmp_path / "bin", tmp_path / "project"
    for path in (repo / "scripts" / "train.py", repo / "third_party" / "kl_opt.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    bin_dir.mkdir(exist_ok=True)
    git = bin_dir / "git"  # a clean tree at a fixed commit, without a repository
    git.write_text('#!/bin/sh\ncase " $* " in *" rev-parse "*) echo ' + "f" * 40 + ' ;; esac\nexit 0\n')
    smi = bin_dir / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'name, memory.total [MiB], driver_version'\n"
                   "echo 'NVIDIA H100 80GB HBM3, 81559 MiB, 0'\n")
    for f in (git, smi):
        f.chmod(0o755)
    if python_body is not None:
        py = project / "envs" / "soap" / "bin" / "python"
        py.parent.mkdir(parents=True)
        py.write_text(python_body)
        py.chmod(0o755)
    return repo, bin_dir, project


def run_job(name, tmp_path, dry=True, python_body=None, extra_env=None):
    repo, bin_dir, project = fake_tree(tmp_path, python_body)
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(project),
               PATH=f"{bin_dir}:{os.environ['PATH']}", **(extra_env or {}))
    env.pop("DRY_RUN", None)
    if dry:
        env["DRY_RUN"] = "1"
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / f"{name}.sbatch")], capture_output=True, text=True, env=env,
                         cwd=tmp_path)
    return res, project


def dry_lines(res, project):
    return [shlex.split(x[len("DRY_RUN: "):].replace(str(project), "<PROJECT>")) for x in res.stdout.splitlines()
            if x.startswith("DRY_RUN: ") and x != "DRY_RUN: nothing was run"]


# ----------------------------------------------------------------------------- T8: DRY_RUN commands

@pytest.mark.parametrize("name", list(SCRIPTS))
def test_t8_dry_run(name, tmp_path):
    path = JOBS_DIR / f"{name}.sbatch"
    assert subprocess.run(["/bin/bash", "-n", str(path)]).returncode == 0
    text = path.read_text()
    _, _, job_name, wall = SCRIPTS[name]
    for line in ("#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --output=logs/%x-%j.out",
                 "#SBATCH --no-requeue", f"#SBATCH --job-name={job_name}", f"#SBATCH --time={wall}"):
        assert line in text.splitlines(), line
    res, project = run_job(name, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.splitlines()[-1] == "DRY_RUN: nothing was run"
    got, want = dry_lines(res, project), expected(name)
    assert len(got) == len(want)
    for line, (prog, opts) in zip(got, want):
        assert line[:2] == prog
        assert sorted(groups(line[2:])) == sorted(groups(opts))  # same options and values, none other
        assert len({g[0] for g in groups(line[2:])}) == len(groups(line[2:]))  # none twice
    if name == "p2_j1_adamw":
        assert got[-1][:2] == [PY, "scripts/eval_checkpoint.py"] and got[-1][2] == EVAL[0]
    # DRY_RUN neither tests for final.pt nor creates the output directory (spec 2-1 sec. 6a).
    assert not (project / "exp01").exists()


def test_t8_dry_run_without_job_id(tmp_path):
    """On a login node SLURM_JOB_ID is unset: the placeholder <jobid> is printed (spec 2-1 sec. 3.3-1)."""
    repo, bin_dir, project = fake_tree(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
    env.update(DRY_RUN="1", SLURM_SUBMIT_DIR=str(repo), PROJECT=str(project), PATH=f"{bin_dir}:{os.environ['PATH']}")
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / "p2_j1_adamw.sbatch")], capture_output=True, text=True, env=env,
                         cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[0].startswith("job <jobid> on ")
    last = dry_lines(res, project)[-1]
    assert last[2] == "<PROJECT>/checkpoints/exp01-pilot-P2-r1_adamw_B1024_ot8_s101_j<jobid>/final.pt"
    assert "<PROJECT>/exp01/P2/eval_checkpoint_<jobid>.jsonl" in last


def test_t8_stops_on_dirty_tree(tmp_path):
    repo, bin_dir, project = fake_tree(tmp_path)
    (bin_dir / "git").write_text('#!/bin/sh\ncase " $* " in *" rev-parse "*) echo ' + "f" * 40
                                 + ' ;; *" status "*) echo "?? x" ;; esac\nexit 0\n')
    env = dict(os.environ, DRY_RUN="1", SLURM_SUBMIT_DIR=str(repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(project),
               PATH=f"{bin_dir}:{os.environ['PATH']}")
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / "p2_j2_soap.sbatch")], capture_output=True, text=True, env=env,
                         cwd=tmp_path)
    assert res.returncode == 1 and "not clean" in res.stderr and "DRY_RUN:" not in res.stdout


# ----------------------------------------------------------------------------- T8b: the non-DRY_RUN path

# The fake python logs its arguments; it fails (exit 3) for the run tag in $FAKE_FAIL_TAG or for the batch size in
# $FAKE_FAIL_B, and otherwise exits 0.
FAKE_PYTHON = """#!/bin/sh
echo "$*" >> "$PROJECT/calls.txt"
case " $* " in *" --run-tag $FAKE_FAIL_TAG "*) exit 3 ;; esac
case " $* " in *" --global-batch $FAKE_FAIL_B "*) exit 3 ;; esac
exit 0
"""


def load_p2_check():
    spec = importlib.util.spec_from_file_location("p2_check", JOBS_DIR / "p2_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def log_exits(stdout):
    P = load_p2_check()
    return [P.PC.LOG_LINE.fullmatch(x).groups() for x in stdout.splitlines() if P.PC.LOG_LINE.fullmatch(x)]


def test_t8b_untagged_runs_print_dash(tmp_path):
    res, project = run_job("p2_j2_soap", tmp_path, dry=False, python_body=FAKE_PYTHON,
                           extra_env=dict(FAKE_FAIL_TAG="none", FAKE_FAIL_B="none"))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "NVIDIA H100" in res.stdout  # nvidia-smi runs outside DRY_RUN
    assert log_exits(res.stdout) == [(str(n), "-", "soap", "0") for n in range(1, 6)]
    assert len((project / "calls.txt").read_text().splitlines()) == 5


def test_t8b_failed_run_and_eval(tmp_path):
    repo_ckpt = f"checkpoints/{RID_B1024}/final.pt"
    res, project = run_job("p2_j1_adamw", tmp_path, dry=False, python_body=FAKE_PYTHON,
                           extra_env=dict(FAKE_FAIL_TAG="nodiag", FAKE_FAIL_B="none"))
    # The job went on after the failed run; final.pt is missing (the fake python writes none).
    assert res.returncode == 1, res.stdout + res.stderr
    assert log_exits(res.stdout) == [("1", "r1", "adamw", "0"), ("2", "nodiag", "adamw", "3"),
                                     ("3", "r2", "adamw", "0"), ("4", "-", "adamw", "0"), ("5", "-", "adamw", "0"),
                                     ("6", "-", "adamw", "0"), ("7", "-", "adamw", "0")]
    assert res.stdout.splitlines()[-1] == "eval skipped: final.pt missing"
    assert not (project / repo_ckpt).exists() and not (project / "exp01").exists()
    # The analysis reads these lines as the scripts print them.
    P = load_p2_check()
    printed = [(n, t) for n, t, _, _ in log_exits(res.stdout)]
    assert printed == [(str(n), t or "-") for n, _, t in P.job_runs("adamw")]


def test_t8b_eval_runs_when_final_pt_exists(tmp_path):
    repo, bin_dir, project = fake_tree(tmp_path, FAKE_PYTHON)
    ckpt = project / "checkpoints" / RID_B1024 / "final.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("")
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(repo), SLURM_JOB_ID=JOB_ID, PROJECT=str(project),
               PATH=f"{bin_dir}:{os.environ['PATH']}", FAKE_FAIL_TAG="none", FAKE_FAIL_B="none")
    env.pop("DRY_RUN", None)
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / "p2_j1_adamw.sbatch")], capture_output=True, text=True, env=env,
                         cwd=tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.splitlines()[-1] == "eval exit 0" and (project / "exp01" / "P2").is_dir()
    last = (project / "calls.txt").read_text().splitlines()[-1].split()
    assert last[0] == "scripts/eval_checkpoint.py" and last[1] == str(ckpt)
    # A failing evaluation makes the job exit 1.
    env["FAKE_FAIL_B"] = "nothing"
    (project / "envs" / "soap" / "bin" / "python").write_text(FAKE_PYTHON.replace(
        "exit 0\n", 'case "$1" in *eval_checkpoint.py) exit 5 ;; esac\nexit 0\n'))
    res = subprocess.run(["/bin/bash", str(JOBS_DIR / "p2_j1_adamw.sbatch")], capture_output=True, text=True, env=env,
                         cwd=tmp_path)
    assert res.returncode == 1 and res.stdout.splitlines()[-1] == "eval exit 5"
