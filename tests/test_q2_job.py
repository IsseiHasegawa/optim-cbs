"""Spec 14-7 part 2a sec. 5 (exp03 TODO12 Q2): the job script todo12_q2_job.sbatch, the submit script
todo12_q2_submit.sh and the tool's check-report. The shell files run with bash in a temporary $HOME/soap-cbs-q2 (git)
whose cluster table points at temporary folders, with stand-ins for uname, sbatch, nvidia-smi, module and hostname and
for the environment's python (pip freeze, and the real interpreter with stand-in torch and triton modules) and
torchrun. check-report reads the records that the driver writes for the small model of tests/test_q2_probe.py. CPU only,
no network."""
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_q2_probe as TQ  # noqa: E402  (the small model, the saves and the groups' content)
from test_q2_probe import data_dir  # noqa: E402,F401  (the fixture)
import track3_cmp_q2 as Q  # noqa: E402
import track3_cmp_q2_probe as D  # noqa: E402
import track3_muonh_composite as MC  # noqa: E402

EXP = "experiments/exp03_track3_baseline"
JOB, SUBMIT = f"{EXP}/todo12_q2_job.sbatch", f"{EXP}/todo12_q2_submit.sh"
TABLE = ("# --- the cluster table", "# --- end of the cluster table ---")
CHECK = ["q2chk_muonw", "q2chk_muon1", "q2chk_muonh", "q2chk_muon2"]
JOB_ID = "7301"
FREEZE = "torch==2.14.0+cu130\ntriton==3.8.0"
GPU_LINE = "NVIDIA GH200 120GB, 580.95.05, 97871 MiB"
NODE = "gh042"

# ----------------------------------------------------------------------------- stand-ins

FAKE_UNAME = """#!/bin/sh
if [ "$1" = -m ]; then echo "${FAKE_ARCH:-aarch64}"; exit 0; fi
exec /usr/bin/uname "$@"
"""
FAKE_SBATCH = """#!/bin/sh
{ for a in "$@"; do echo "$a"; done; echo --; } >> "$CALLS.sbatch"
echo "Submitted batch job 4242"
"""
FAKE_NVIDIA_SMI = f"""#!/bin/sh
echo "{GPU_LINE}"
"""
FAKE_MODULE = """#!/bin/sh
echo "module $*" >> "$CALLS.module"
if [ "$1" = list ]; then echo "No modules loaded"; fi
echo "module stand-in output that the job drops"
exit "${FAKE_MODULE_EXIT:-0}"
"""
FAKE_HOSTNAME = f"""#!/bin/sh
echo {NODE}
"""
# The environment's python: pip freeze, "-c pass", and the job's version check run by the real interpreter with the
# stand-in torch and triton below first on its path
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -m) if [ "$2 $3" = "pip freeze" ]; then printf '%s\\n' "${FAKE_FREEZE:-FREEZE_TEXT}"; exit 0; fi ;;
    -c) if [ "$2" = pass ]; then [ -z "$FAKE_PY_FAIL" ]; exit $?; fi
        PYTHONPATH="MODS" exec REALPY -B "$@" ;;
esac
echo "python stand-in: unexpected $*" >&2
exit 3
""".replace("REALPY", sys.executable)
FAKE_TORCH = """import os, types
__version__ = os.environ.get("FAKE_TORCH", "2.14.0+cu130")
version = types.SimpleNamespace(cuda=os.environ.get("FAKE_CUDA", "13.0"))
backends = types.SimpleNamespace(
    cudnn=types.SimpleNamespace(version=lambda: int(os.environ.get("FAKE_CUDNN", "92400"))))
cuda = types.SimpleNamespace(
    is_available=lambda: os.environ.get("FAKE_GPU", "1") == "1",
    nccl=types.SimpleNamespace(version=lambda: tuple(int(x) for x in os.environ.get("FAKE_NCCL", "2.30.7").split("."))))
"""
FAKE_TRITON = """import os
__version__ = os.environ.get("FAKE_TRITON", "3.8.0")
"""
# torchrun: its arguments and the environment the driver would get, a line on stderr, the driver's screen lines
FAKE_TORCHRUN = """#!/bin/bash
{
    for a in "$@"; do echo "$a"; done
    echo "PATH1=${PATH%%:*}"
    for v in PROJECT PYTHONNOUSERSITE WANDB_MODE TMPDIR TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR CONDA_PREFIX \\
             PIP_INDEX_URL VIRTUAL_ENV SLURM_JOB_ID; do
        echo "$v=${!v-<unset>}"
    done
    echo "TMPDIR_EXISTS=$([ -d "${TMPDIR:-/nonexistent}" ] && echo yes || echo no)"
    echo --
} >> "$CALLS.torchrun"
g=
while [ $# -gt 0 ]; do [ "$1" = --group ] && g=$2; shift; done
echo "torchrun stand-in: a warning of $g" >&2
case ",$FAKE_FAIL," in
    *",$g,"*) echo "q2 $g stop: oom"; exit 1 ;;
esac
echo "q2 $g j1 ok 12.3"
echo "q2 $g end"
"""


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def table_of(text):
    """{name: value} of the cluster table block of a script."""
    lines = text.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith(TABLE[0]))
    j = lines.index(TABLE[1])
    return dict(x.split("=", 1) for x in lines[i + 1:j])


def rewrite_table(text, values):
    lines = text.splitlines(keepends=True)
    i = next(k for k, x in enumerate(lines) if x.startswith(TABLE[0]))
    j = lines.index(TABLE[1] + "\n")
    seen = set()
    for k in range(i + 1, j):
        name = lines[k].split("=", 1)[0]
        if name in values:
            lines[k] = f"{name}={values[name]}\n"
            seen.add(name)
    assert seen == set(values), set(values) - seen
    return "".join(lines)


class Tree:
    """$HOME/soap-cbs-q2 (git) with the two scripts, their cluster tables pointing at a $PROJECT and an environment per
    cluster made here, the four groups' content, and the stand-ins."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.home = tmp / "home"
        self.repo = self.home / "soap-cbs-q2"
        self.bin = tmp / "bin"
        self.tmproot = tmp / "tmproot"
        self.calls = tmp / "calls"
        self.project = {c: tmp / f"project_{c}" for c in ("deltaai", "anvil")}
        self.envbin = {c: tmp / f"env_{c}" / "bin" for c in ("deltaai", "anvil")}
        mods = tmp / "mods"
        for d in (self.repo / EXP, self.bin, self.tmproot, mods / "torch", mods / "triton", *self.envbin.values()):
            d.mkdir(parents=True, exist_ok=True)
        (mods / "torch" / "__init__.py").write_text(FAKE_TORCH)
        (mods / "triton" / "__init__.py").write_text(FAKE_TRITON)
        for path, body in ((self.bin / "uname", FAKE_UNAME), (self.bin / "sbatch", FAKE_SBATCH),
                           (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI), (self.bin / "module", FAKE_MODULE),
                           (self.bin / "hostname", FAKE_HOSTNAME)):
            path.write_text(body)
            path.chmod(0o755)
        for c, b in self.envbin.items():
            (b / "python").write_text(FAKE_PYTHON.replace("FREEZE_TEXT", FREEZE).replace("MODS", str(mods)))
            (b / "torchrun").write_text(FAKE_TORCHRUN)
            for x in ("python", "torchrun"):
                (b / x).chmod(0o755)
            for g in CHECK:
                sel = self.project[c] / "q2" / "select"
                sel.mkdir(parents=True, exist_ok=True)
                (sel / f"{g}.json").write_text("{}\n")
        values = dict(DELTAAI_PROJECT=self.project["deltaai"], DELTAAI_PY=self.envbin["deltaai"] / "python",
                      ANVIL_PROJECT=self.project["anvil"], ANVIL_PY=self.envbin["anvil"] / "python")
        job_values = dict(values, WANT_PIP_SHA=sha(FREEZE + "\n"), TMP_ROOT=self.tmproot)
        (self.repo / JOB).write_text(rewrite_table((REPO / JOB).read_text(), job_values))
        (self.repo / SUBMIT).write_text(rewrite_table((REPO / SUBMIT).read_text(), values))
        (self.repo / "README.md").write_text("q2\n")
        self.git("init", "-q")
        self.commit("q2")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              capture_output=True, text=True, check=True).stdout

    def commit(self, msg):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)

    @property
    def head(self):
        return self.git("rev-parse", "HEAD").strip()

    def env(self, **extra):
        drop = ("SLURM", "DRY_RUN", "Q2_", "SUBMIT_COMMIT", "TORCHDYNAMO_", "TORCH_COMPILE_", "TORCHINDUCTOR_",
                "TRITON_", "NVIDIA_TF32_OVERRIDE", "CUBLAS_", "PYTHONPATH", "PYTHONHOME", "FAKE_", "CONDA_", "PIP_",
                "VIRTUAL_ENV", "PROJECT", "WANDB_")
        env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
        env.update(HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.calls))
        env.update({k: str(v) for k, v in extra.items() if v is not None})
        return {k: v for k, v in env.items() if extra.get(k, "") is not None}

    def bash(self, rel, *args, stdin="", cwd=None, **extra):
        return subprocess.run(["/bin/bash", rel if cwd is None else str(self.repo / rel), *args], input=stdin,
                              capture_output=True, text=True, env=self.env(**extra), cwd=cwd or self.repo,
                              timeout=120)

    def job(self, cluster="deltaai", mode="check", **extra):
        env = dict(Q2_MODE=mode, Q2_CLUSTER=cluster, SUBMIT_COMMIT=self.head, SLURM_JOB_ID=JOB_ID,
                   SLURM_JOB_NAME="q2-check" if mode == "check" else "q2-check2", SLURM_SUBMIT_DIR=self.repo,
                   SLURM_CLUSTER_NAME=cluster if cluster == "anvil" else "delta",
                   FAKE_ARCH="aarch64" if cluster == "deltaai" else "x86_64", CONDA_PREFIX="/c", PIP_INDEX_URL="u",
                   VIRTUAL_ENV="/v", LD_LIBRARY_PATH="/l")
        env.update(extra)
        return self.bash(JOB, **env)

    def submit(self, *args, stdin="", cwd=None, **extra):
        env = dict(FAKE_ARCH="x86_64" if args[:1] == ("anvil",) else "aarch64")
        env.update(extra)
        return self.bash(SUBMIT, *args, stdin=stdin, cwd=cwd, **env)

    def recorded(self, what):
        path = Path(f"{self.calls}.{what}")
        out, cur = [], []
        for line in (path.read_text().splitlines() if path.exists() else []):
            if line == "--":
                out.append(cur)
                cur = []
            else:
                out.append(line) if what == "module" else cur.append(line)
        return out

    def logs(self, cluster="deltaai"):
        return self.project[cluster] / "q2" / "logs"


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


# ----------------------------------------------------------------------------- sec. 1: the cluster table

SPEC_TABLE = dict(
    DELTAAI_ACCOUNT="bjyc-dtai-gh", DELTAAI_PARTITION="ghx4", DELTAAI_GPUS="1", DELTAAI_CPUS="16", DELTAAI_MEM="100g",
    DELTAAI_PROJECT="/work/hdd/bjyc/ihasegawa", DELTAAI_PY="/projects/bjyc/ihasegawa/envs/soap/bin/python",
    DELTAAI_ARCH="aarch64", ANVIL_ACCOUNT="cis261753-ai", ANVIL_PARTITION="ai", ANVIL_GPUS="1", ANVIL_CPUS="12",
    ANVIL_MEM="", ANVIL_PROJECT="/anvil/projects/x-cis261753",
    ANVIL_PY="/anvil/projects/x-cis261753/envs/soap/bin/python", ANVIL_ARCH="x86_64", WANT_TREE="soap-cbs-q2")


def test_1_the_scripts_hold_the_cluster_table_of_the_spec():
    sub, job = table_of((REPO / SUBMIT).read_text()), table_of((REPO / JOB).read_text())
    assert sub == SPEC_TABLE
    shared = ("DELTAAI_PROJECT", "DELTAAI_PY", "ANVIL_PROJECT", "ANVIL_PY", "WANT_TREE")
    assert {k: job[k] for k in shared} == {k: SPEC_TABLE[k] for k in shared}
    assert {k: v for k, v in job.items() if k not in shared} == dict(
        WANT_PIP_SHA="d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0", WANT_TORCH="2.14.0+cu130",
        WANT_CUDA="13.0", WANT_CUDNN="92400", WANT_NCCL='"(2, 30, 7)"', WANT_TRITON="3.8.0", TMP_ROOT="/tmp")
    text = (REPO / JOB).read_text()
    assert "#SBATCH --no-requeue\n" in text and "--signal" not in text.split("set -uo pipefail")[0]
    assert [x for x in text.splitlines() if x.startswith("#SBATCH")] == ["#SBATCH --no-requeue"]


# ----------------------------------------------------------------------------- sec. 2 and 5-1: the submit script

def sbatch_args(cluster, mode, head, dep=None):
    t = {k.split("_", 1)[1]: v for k, v in SPEC_TABLE.items() if k.startswith(cluster.upper() + "_")}
    args = [f"--account={t['ACCOUNT']}", f"--partition={t['PARTITION']}", "--gpus-per-node=1",
            f"--cpus-per-task={t['CPUS']}"]
    args += [f"--mem={t['MEM']}"] if t["MEM"] else []
    args += [f"--job-name=q2-{mode}", f"--time={'03:00:00' if mode == 'check' else '01:00:00'}"]
    args += [f"--dependency=afterany:{dep}"] if dep else []
    return args + [f"--comment={head} q2 {mode}",
                   f"--export=ALL,Q2_MODE={mode},Q2_CLUSTER={cluster},SUBMIT_COMMIT={head}", "--output=logs/%x-%j.out",
                   JOB]


@pytest.mark.parametrize("cluster", ["deltaai", "anvil"])
@pytest.mark.parametrize("mode", ["check", "check2"])
def test_5_1_dry_run_prints_the_sbatch_line_of_the_table(tree, cluster, mode):
    args = (cluster, mode) + (("4242",) if mode == "check2" else ())
    res = tree.submit(*args, DRY_RUN="1")
    assert res.returncode == 0 and res.stderr == "", res.stderr
    lines = res.stdout.splitlines()
    assert lines[-1] == "DRY_RUN: nothing was submitted"
    assert lines[-2].startswith("DRY_RUN: sbatch ")
    assert shlex.split(lines[-2])[2:] == sbatch_args(cluster, mode, tree.head, "4242" if mode == "check2" else None)
    groups = "q2chk_muonw q2chk_muon1 q2chk_muonh q2chk_muon2" if mode == "check" else "q2chk_muonh"
    arch = SPEC_TABLE[f"{cluster.upper()}_ARCH"]
    assert lines[:-2] == [f"q2 submit: cluster {cluster}, mode {mode}",
                          f"q2 submit: tree: the root of $HOME/soap-cbs-q2, clean, HEAD {tree.head}",
                          f"q2 submit: uname -m {arch}: {cluster}",
                          f"q2 submit: the groups' content in $PROJECT/q2/select: {groups}",
                          "q2 submit: the Python of the cluster table runs: yes",
                          "q2 submit: the variables the job refuses: none in this shell"]
    assert tree.recorded("sbatch") == [] and not (tree.repo / "logs").exists()


def refused(res, tree, name=""):
    """A refusal: exit 2, one line on stderr naming no number (but q2's and those of a variable's name) and no path,
    sbatch not called."""
    assert res.returncode == 2, res.stdout + res.stderr
    err = res.stderr.splitlines()
    assert len(err) == 1 and err[0].startswith("q2 submit: ERROR: ") and err[0].endswith("; nothing is submitted")
    assert not re.search(r"[0-9]", re.sub(r"check2|q2|Q2", "", err[0].replace(name, ""))) and "/" not in err[0]
    assert tree.recorded("sbatch") == []
    return err[0]


@pytest.mark.parametrize("args", [("deltaai", "check2"), ("deltaai", "check2", "12a"), ("deltaai", "check2", ""),
                                  ("anvil", "check2", "-1"), ("deltaai", "check", "4242"),
                                  ("deltaai", "check2", "4242", "1")])
def test_5_1_check2_needs_a_job_id_of_digits_and_check_none(tree, args):
    refused(tree.submit(*args, DRY_RUN="1"), tree)


@pytest.mark.parametrize("args", [("deltaai", "all"), ("anvil", "prod"), ("deltaai",), ("bridges2", "check"),
                                  ("DeltaAI", "check"), ()])
def test_5_1_unknown_modes_and_clusters_are_refused(tree, args):
    refused(tree.submit(*args, DRY_RUN="1") if args else tree.bash(SUBMIT, DRY_RUN="1"), tree)


def test_5_1_a_tree_not_clean_not_at_its_root_or_another_tree_is_refused(tree):
    (tree.repo / "new.txt").write_text("x\n")
    assert "not clean" in refused(tree.submit("deltaai", "check", DRY_RUN="1"), tree)
    (tree.repo / "new.txt").unlink()
    assert "not the root" in refused(tree.submit("deltaai", "check", DRY_RUN="1", cwd=tree.repo / EXP), tree)
    other = tree.home / "other"
    shutil.copytree(tree.repo, other)
    res = subprocess.run(["/bin/bash", SUBMIT, "deltaai", "check"], capture_output=True, text=True, cwd=other,
                         env=tree.env(DRY_RUN="1", FAKE_ARCH="aarch64"))
    assert "not the root" in refused(res, tree)
    assert tree.submit("deltaai", "check", DRY_RUN="1").returncode == 0


@pytest.mark.parametrize("cluster,arch", [("deltaai", "x86_64"), ("anvil", "aarch64"), ("anvil", "ppc64le")])
def test_5_1_uname_must_be_the_clusters(tree, cluster, arch):
    assert "uname" in refused(tree.submit(cluster, "check", DRY_RUN="1", FAKE_ARCH=arch), tree)


@pytest.mark.parametrize("mode,gone,ok", [("check", "q2chk_muon2", False), ("check", "q2chk_muonh", False),
                                          ("check2", "q2chk_muonh", False), ("check2", "q2chk_muonw", True)])
def test_5_1_the_groups_content_of_the_mode_must_be_there(tree, mode, gone, ok):
    (tree.project["deltaai"] / "q2" / "select" / f"{gone}.json").unlink()
    res = tree.submit("deltaai", mode, *(("4242",) if mode == "check2" else ()), DRY_RUN="1")
    if ok:
        assert res.returncode == 0
    else:
        assert "content" in refused(res, tree)


def test_5_1_the_python_of_the_table_must_run(tree):
    assert "Python" in refused(tree.submit("anvil", "check", DRY_RUN="1", FAKE_PY_FAIL="1"), tree)
    (tree.envbin["anvil"] / "python").chmod(0o644)
    assert "Python" in refused(tree.submit("anvil", "check", DRY_RUN="1"), tree)


@pytest.mark.parametrize("answer,submitted", [("yes\n", True), ("no\n", False), ("", False), ("yes please\n", False)])
def test_5_1_only_yes_submits(tree, answer, submitted):
    res = tree.submit("deltaai", "check2", "4242", stdin=answer)
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    want = sbatch_args("deltaai", "check2", tree.head, "4242")
    assert shlex.split(lines[6])[1:] == want and lines[6].startswith("sbatch ")
    if submitted:
        assert lines[7:] == ["submit q2-check2? type yes: Submitted batch job 4242"]
        assert tree.recorded("sbatch") == [want] and (tree.repo / "logs").is_dir()
    else:
        assert lines[7:] == ["submit q2-check2? type yes: not submitted"] and tree.recorded("sbatch") == []


# Revision 1 (S2): the job's refused variables, one block in each script, the same lines
REFUSED_LINES = ["REFUSED='^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|TRITON_|NVIDIA_TF32_OVERRIDE$|"
                 "CUBLAS_WORKSPACE_CONFIG$'", "REFUSED+='|PYTHONPATH$|PYTHONHOME$)'"]
REFUSED_BLOCK = ("# --- the variables a job refuses", "# --- end of the variables a job refuses ---")
# One name per item of the job's sec. 3-1 (DRY_RUN apart: the job refuses it, the submit script reads it)
REFUSED_NAMES = ["TORCHDYNAMO_VERBOSE", "TORCH_COMPILE_DEBUG", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                 "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG", "PYTHONPATH", "PYTHONHOME"]


def refused_block(text):
    lines = text.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith(REFUSED_BLOCK[0]))
    j = lines.index(REFUSED_BLOCK[1])
    assert sum(x.startswith(REFUSED_BLOCK[0]) for x in lines) == 1
    return lines[i + 1:j]


def test_rev1_the_two_scripts_hold_the_same_refused_variables():
    job, sub = refused_block((REPO / JOB).read_text()), refused_block((REPO / SUBMIT).read_text())
    assert job == sub == REFUSED_LINES
    pattern = "".join(x.split("=", 1)[1].strip("'") for x in REFUSED_LINES)
    items = pattern[2:-1].split("|")
    assert items == ["TORCHDYNAMO_", "TORCH_COMPILE_", "TORCHINDUCTOR_", "TRITON_", "NVIDIA_TF32_OVERRIDE$",
                     "CUBLAS_WORKSPACE_CONFIG$", "PYTHONPATH$", "PYTHONHOME$"]
    assert all(re.match(pattern, n) for n in REFUSED_NAMES) and not re.match(pattern, "DRY_RUN")
    assert "-e '^DRY_RUN$'" in (REPO / JOB).read_text() and "DRY_RUN" not in "".join(sub)


@pytest.mark.parametrize("var", REFUSED_NAMES)
@pytest.mark.parametrize("dry", [True, False])
def test_rev1_the_submit_script_refuses_the_jobs_variables(tree, var, dry):
    kw = dict(DRY_RUN="1") if dry else {}
    res = tree.submit("deltaai", "check2", "4242", stdin="yes\n", **{var: "x"}, **kw)
    err = refused(res, tree, var)
    assert err == (f"q2 submit: ERROR: this shell has {var}, which the job refuses (--export=ALL passes it on); unset "
                   "it; nothing is submitted")
    assert "sbatch" not in res.stdout and not (tree.repo / "logs").exists()


# ----------------------------------------------------------------------------- sec. 3 and 5-2: the job script

def want_torchrun(tree, group, cluster="deltaai"):
    p = tree.project[cluster]
    tmp = tree.tmproot / f"q2_{JOB_ID}"
    return ["--standalone", "--nproc_per_node=1", "--local-addr", "127.0.0.1", "scripts/track3_cmp_q2_probe.py",
            "--group", group, "--data-dir",
            f"{p}/data/track3/fineweb10B", "--cluster", cluster, f"PATH1={tree.envbin[cluster]}", f"PROJECT={p}",
            "PYTHONNOUSERSITE=1", "WANDB_MODE=disabled", f"TMPDIR={tmp}", f"TORCHINDUCTOR_CACHE_DIR={tmp}/inductor",
            f"TRITON_CACHE_DIR={tmp}/triton", "CONDA_PREFIX=<unset>", "PIP_INDEX_URL=<unset>", "VIRTUAL_ENV=<unset>",
            f"SLURM_JOB_ID={JOB_ID}", "TMPDIR_EXISTS=yes"]


def want_head(tree, cluster, mode, purge=True):
    arch = "aarch64" if cluster == "deltaai" else "x86_64"
    return ((["q2 job: module purge: yes"] if purge else [])
            + ["q2 job: pip freeze hash as expected: yes",
               "q2 job: torch 2.14.0+cu130, cuda 13.0, cudnn 92400, nccl (2, 30, 7), triton 3.8.0: as expected yes",
               "q2 job: torch sees a GPU: yes", f"q2 job: gpu NVIDIA GH200 120GB, driver 580.95.05, memory 97871 MiB",
               f"q2 job: node {NODE}", f"q2 job: SLURM_CLUSTER_NAME {'delta' if cluster == 'deltaai' else 'anvil'}",
               f"q2 job: uname -m {arch}",
               f"q2 job: checks passed: mode {mode}, cluster {cluster}, HEAD = SUBMIT_COMMIT"])


@pytest.mark.parametrize("cluster", ["deltaai", "anvil"])
def test_5_2_check_measures_the_four_groups_in_order(tree, cluster):
    res = tree.job(cluster)
    assert res.returncode == 0 and res.stderr == "", res.stdout + res.stderr
    body = [x for g in CHECK for x in (f"q2 {g} j1 ok 12.3", f"q2 {g} end", f"q2 {g} torchrun exit 0")]
    assert res.stdout.splitlines() == (want_head(tree, cluster, "check", purge=cluster == "deltaai") + body
                                       + ["q2 job end: groups 4, exit 0 in 4"])
    assert tree.recorded("torchrun") == [want_torchrun(tree, g, cluster) for g in CHECK]
    purges = [x for x in tree.recorded("module") if x != "module list"]
    assert purges == (["module purge"] if cluster == "deltaai" else [])
    assert not (tree.tmproot / f"q2_{JOB_ID}").exists() and list(tree.tmproot.iterdir()) == []
    for g in CHECK:
        assert (tree.logs(cluster) / f"{g}_j{JOB_ID}.torchrun.log").read_text() == \
            f"torchrun stand-in: a warning of {g}\n"
    env_log = (tree.logs(cluster) / f"q2job_j{JOB_ID}.env.log").read_text()
    assert f"pip freeze sha256 {sha(FREEZE + chr(10))}\n" in env_log and '"cudnn": 92400' in env_log
    assert "module list:\nNo modules loaded\n" in env_log and "LD_LIBRARY_PATH=/l\n" in env_log
    assert "command -v gcc cc:\n" in env_log


def test_5_2_check2_measures_q2chk_muonh_only(tree):
    res = tree.job("deltaai", "check2")
    assert res.returncode == 0, res.stdout
    assert res.stdout.splitlines()[-4:] == ["q2 q2chk_muonh j1 ok 12.3", "q2 q2chk_muonh end",
                                            "q2 q2chk_muonh torchrun exit 0", "q2 job end: groups 1, exit 0 in 1"]
    assert tree.recorded("torchrun") == [want_torchrun(tree, "q2chk_muonh")]


def test_rev1_torchrun_meets_on_the_loopback_address(tree):
    """S1: every group's torchrun gets --local-addr 127.0.0.1 after --standalone --nproc_per_node=1."""
    assert tree.job("anvil").returncode == 0
    calls = tree.recorded("torchrun")
    assert len(calls) == 4 and all(c[:5] == ["--standalone", "--nproc_per_node=1", "--local-addr", "127.0.0.1",
                                             "scripts/track3_cmp_q2_probe.py"] for c in calls)


def test_5_2_a_group_that_stops_does_not_stop_the_next(tree):
    res = tree.job("deltaai", FAKE_FAIL="q2chk_muon1")
    assert res.returncode == 2
    lines = res.stdout.splitlines()
    assert "q2 q2chk_muon1 stop: oom" in lines and "q2 q2chk_muon1 torchrun exit 1" in lines
    assert lines[-1] == "q2 job end: groups 4, exit 0 in 3"
    assert [c[c.index("--group") + 1] for c in tree.recorded("torchrun")] == CHECK
    assert not (tree.tmproot / f"q2_{JOB_ID}").exists()


def stopped(res, tree):
    """A stop before any group: exit 2, the last line an ERROR, torchrun not called, TMPDIR not left."""
    assert res.returncode == 2, res.stdout + res.stderr
    assert res.stdout.splitlines()[-1].startswith("q2 job: ERROR: ")
    assert res.stdout.splitlines()[-1].endswith("; no group is measured")
    assert tree.recorded("torchrun") == [] and list(tree.tmproot.iterdir()) == []
    return res.stdout.splitlines()[-1]


@pytest.mark.parametrize("var", ["TORCHDYNAMO_VERBOSE", "TORCH_COMPILE_DEBUG", "TORCHINDUCTOR_CACHE_DIR",
                                 "TRITON_CACHE_DIR", "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG", "PYTHONPATH",
                                 "PYTHONHOME", "DRY_RUN"])
def test_5_2_refused_variables_stop_the_job(tree, var):
    assert var in stopped(tree.job("deltaai", **{var: "x"}), tree)


@pytest.mark.parametrize("change", ["mode", "cluster", "commit", "name", "name2", "job_id", "submit_dir", "subdir"])
def test_5_2_inputs_out_of_form_stop_the_job(tree, change):
    kw = dict(mode=dict(Q2_MODE="all"), cluster=dict(Q2_CLUSTER="bridges2"), commit=dict(SUBMIT_COMMIT="abc123"),
              name=dict(SLURM_JOB_NAME="q2-check2"), job_id=dict(SLURM_JOB_ID="x1"),
              submit_dir=dict(SLURM_SUBMIT_DIR=tree.tmp / "nowhere"), subdir=dict(SLURM_SUBMIT_DIR=tree.repo / EXP),
              name2=dict(SLURM_JOB_NAME="q2-check"))[change]
    mode = "check2" if change == "name2" else "check"
    stopped(tree.job("deltaai", mode, **kw), tree)


def test_5_2_head_and_the_tree_must_be_the_submissions(tree):
    old = tree.head
    (tree.repo / "README.md").write_text("q2 moved\n")
    assert "not clean" in stopped(tree.job("deltaai", SUBMIT_COMMIT=old), tree)
    tree.commit("moved")
    assert "HEAD" in stopped(tree.job("deltaai", SUBMIT_COMMIT=old), tree)
    other = tree.home / "soap-cbs-q2-copy"
    shutil.copytree(tree.repo, other)
    assert "root" in stopped(tree.job("deltaai", SLURM_SUBMIT_DIR=other), tree)


@pytest.mark.parametrize("cluster,arch,name", [("deltaai", "x86_64", "delta"), ("anvil", "aarch64", "anvil"),
                                               ("anvil", "x86_64", "bridges2"), ("anvil", "x86_64", None)])
def test_5_2_the_cluster_must_be_the_nodes(tree, cluster, arch, name):
    assert "uname" in stopped(tree.job(cluster, FAKE_ARCH=arch, SLURM_CLUSTER_NAME=name), tree)


@pytest.mark.parametrize("fake", [dict(FAKE_FREEZE="torch==2.13.0"), dict(FAKE_TORCH="2.14.0"),
                                  dict(FAKE_CUDA="12.8"), dict(FAKE_CUDNN="92300"), dict(FAKE_NCCL="2.30.6"),
                                  dict(FAKE_TRITON="3.7.0"), dict(FAKE_GPU="0")])
def test_5_2_an_environment_other_than_the_expected_stops_the_job(tree, fake):
    res = tree.job("anvil", **fake)
    stopped(res, tree)
    lines = res.stdout.splitlines()
    pip, versions, gpu = lines[0], lines[1], lines[2]
    assert pip.endswith("no" if "FAKE_FREEZE" in fake else "yes")
    assert versions.endswith("as expected " + ("yes" if set(fake) <= {"FAKE_FREEZE", "FAKE_GPU"} else "no"))
    assert gpu.endswith("no" if "FAKE_GPU" in fake else "yes")


def test_5_2_module_purge_that_fails_is_recorded_and_the_job_goes_on(tree):
    res = tree.job("deltaai", FAKE_MODULE_EXIT="1")
    assert res.stdout.splitlines()[0] == "q2 job: module purge: no" and res.returncode == 0
    assert "stand-in output" not in res.stdout


def strip_allowed(text, tree):
    """The job's output without what it may show: q2's names, the job id, yes and no, the versions, the records of sec.
    3-6 (GPU, node, cluster, uname -m), the exit codes and counts, the driver's lines."""
    text = re.sub(r"^q2 \S+ j[1-8] ok [0-9]+\.[0-9]$", "", text, flags=re.M)
    text = re.sub(r"^q2 job: torch .*, cuda .*, cudnn .*, nccl .*, triton .*: as expected (yes|no)$", "", text,
                  flags=re.M)
    text = re.sub(r"torchrun exit [0-9]+$", "", text, flags=re.M)
    text = re.sub(r"groups [0-9]+, exit 0 in [0-9]+$", "", text, flags=re.M)
    for s in (GPU_LINE.split(", ")[0], "580.95.05",
              "97871 MiB", NODE, "x86_64", "aarch64", JOB_ID, *CHECK, "q2-check2", "q2-check"):
        text = text.replace(s, "")
    return re.sub(r"\bq2\b", "", text)


@pytest.mark.parametrize("kw", [dict(), dict(FAKE_FAIL="q2chk_muon2"), dict(FAKE_TORCH="2.14.1"),
                                dict(PYTHONPATH="/x/1")])
def test_5_2_the_jobs_output_holds_no_other_number(tree, kw):
    res = tree.job("anvil", **kw)
    rest = strip_allowed(res.stdout + res.stderr, tree)
    assert not re.search(r"[0-9]", rest), rest
    assert str(tree.project["anvil"]) not in res.stdout and str(tree.tmp) not in res.stdout


# ----------------------------------------------------------------------------- sec. 4 and 5-3: check-report

JOBS = dict(q2chk_muonw="7101", q2chk_muon1="7102", q2chk_muonh="7103", q2chk_muon2="7104")
SECOND_JOB = "7105"


@pytest.fixture(scope="module")
def measured(tmp_path_factory, data_dir):  # noqa: F811
    """$PROJECT with the four check groups measured by the driver (the small model), and q2chk_muonh again."""
    project = tmp_path_factory.mktemp("project")
    with pytest.MonkeyPatch.context() as mp:
        for k, v in TQ.SMALL.items():
            mp.setattr(D, k, v)
        mp.setattr(D, "device_of", lambda: D.torch.device("cpu"))
        mp.setattr(D, "build_model", lambda device: TQ.tiny(0))
        mp.setattr(D, "shards_used", lambda data_dir, batch, K: 1)
        mp.setattr(D, "BLOCK0_SHA256", None)  # spec 14-7 part 2b sec. 10-2: the small data's block 0
        for g, job in list(JOBS.items()) + [("q2chk_muonh", SECOND_JOB)]:
            if not (Q.places(project)["select"] / f"{g}.json").exists():
                TQ.write_group(project, g)
            env = dict(PROJECT=str(project), SLURM_JOB_ID=job, SLURM_CLUSTER_NAME="testcluster")
            assert D.main(["--group", g, "--data-dir", str(data_dir), "--cluster", "deltaai"], environ=env) == 0
    return project


@pytest.fixture
def project(measured, tmp_path, monkeypatch):
    """A copy of the measured $PROJECT; the tool expects the small model's 6 matrices."""
    monkeypatch.setattr(Q, "CHECK_MATRICES", TQ.SMALL["N_MATRICES"])
    p = tmp_path / "project"
    shutil.copytree(measured, p)
    return p


def point_path(project, folder):
    return Q.places(project)["points"] / folder / "j1.json"


def ledger_path(project, group, job):
    return Q.places(project)["ledger"] / f"{group}_j{job}.json"


def edit(path, f):
    rec = json.loads(path.read_text())
    f(rec)
    path.write_text(json.dumps(rec, indent=2) + "\n")


def report(project):
    lines, code = Q.check_report(project)
    return lines, code


def line(lines, start):
    got = [x for x in lines if x.startswith(start)]
    assert len(got) == 1, (start, lines)
    return got[0]


def test_5_3_the_lines_of_each_group_are_its_records(project):
    lines, code = report(project)
    assert code == 0
    assert lines[0] == "check-report (spec 14-7 part 2a sec. 4): the check groups q2chk_<method> only"
    for g in CHECK:
        pt = json.loads(point_path(project, g).read_text())
        led = json.loads(ledger_path(project, g, JOBS[g]).read_text())
        sec = pt["seconds"]
        assert line(lines, f"{g}: ledger") == f"{g}: ledger j{JOBS[g]} status complete, stop none"
        nf = ", ".join(pt["null_forms"]) if pt["null_forms"] else "none"
        assert line(lines, f"{g}: point") == f"{g}: point j1 invalid no, non-finite no, null_forms {nf}"
        assert line(lines, f"{g}: seconds") == f"{g}: seconds " + ", ".join(
            f"{k} {sec[k]:.1f}" for k in ("load", "forward_backward", "copy_accumulate", "decomposition", "estimate",
                                          "total"))
        assert line(lines, f"{g}: first_call") == (f"{g}: first_call yes, gpu_memory max_allocated_mib none, "
                                                   "max_reserved_mib none")
        assert line(lines, f"{g}: save") == f"{g}: save keys_as_recorder_save yes, matrices 6"
        assert line(lines, f"{g}: block") == f"{g}: block sha256 {led['block']['sha256']}"
        assert line(lines, f"{g}: gpu_name") == (f"{g}: gpu_name None, cluster deltaai, torch_version "
                                                 f"{D.torch.__version__}, commit {pt['commit']}")
    block = json.loads(ledger_path(project, "q2chk_muonw", JOBS["q2chk_muonw"]).read_text())["block"]["sha256"]
    assert line(lines, "all: the 6 matrices") == "all: the 6 matrices' names and shapes the same in the 4 groups: yes"
    assert line(lines, "all: block 0") == f"all: block 0 sha256 the same in the 4 groups: yes {block}"
    assert line(lines, "P6 (1)").endswith(": yes") and line(lines, "P6 (2)").endswith(": yes")
    assert line(lines, "P6 (3)").endswith(": yes")
    assert line(lines, "P6 (4)") == "P6 (4) torch_version 2.14.0+cu130 (the 4 points and ledgers): no"
    assert line(lines, "P6 (5)") == "P6 (5) no number on the screen: for a person to see in the jobs' outputs"
    assert not any(str(project) in x or "/" in x.replace("t x 112 / 3600", "") for x in lines)


def all_records(project):
    for g in CHECK:
        yield point_path(project, g)
        yield ledger_path(project, g, JOBS[g])


def test_5_3_p6_4_is_yes_when_every_record_has_the_torch_of_the_cluster(project):
    for path in all_records(project):
        edit(path, lambda r: r.update(torch_version="2.14.0+cu130"))
    lines, code = report(project)
    assert line(lines, "P6 (4)").endswith(": yes") and code == 0
    edit(ledger_path(project, "q2chk_muon1", JOBS["q2chk_muon1"]), lambda r: r.update(torch_version="2.14.0"))
    assert line(report(project)[0], "P6 (4)").endswith(": no")


@pytest.mark.parametrize("t,hours,ok", [(800.0, "24.89", "yes"), (803.5, "25.00", "yes"), (900.0, "28.00", "no")])
def test_5_3_the_largest_time_and_the_halves_rule(project, t, hours, ok):
    edit(point_path(project, "q2chk_muon2"), lambda r: r["seconds"].update(total=t))
    got = line(report(project)[0], "all: the largest")
    assert got == (f"all: the largest seconds.total t {t:.1f} s (q2chk_muon2, 4 of the 4 groups); t x 112 / 3600 = "
                   f"{hours} GPU hours; at most 25: {ok} (yes: the halves at every point, MEASURE_HALVES True)")
    assert Q.POINTS_3_3 == 112 == len(Q.GROUPS) * 8


@pytest.mark.parametrize("what", ["nonfinite_fields", "nan", "invalid", "stopped"])
def test_5_3_p6_1_invalid_non_finite_or_not_complete(project, what):
    assert line(report(project)[0], "P6 (1)").endswith(": yes")
    pt = point_path(project, "q2chk_muon1")
    if what == "nonfinite_fields":
        edit(pt, lambda r: r.update(nonfinite_fields=["estimates.whole.N"]))
    elif what == "nan":
        pt.write_text(pt.read_text().replace('"loss_mean": ', '"loss_mean": NaN, "x": ', 1))
    elif what == "invalid":
        edit(pt, lambda r: r.update(invalid=True, invalid_reason="eigenvalue ratio"))
    else:
        edit(ledger_path(project, "q2chk_muon1", JOBS["q2chk_muon1"]),
             lambda r: r.update(status="stopped", stop=dict(code="oom", j=1, detail="x", traceback="y")))
    lines = report(project)[0]
    got = line(lines, "q2chk_muon1: point")
    if what in ("nonfinite_fields", "nan"):
        assert ", non-finite yes, " in got
    elif what == "invalid":
        assert got.startswith("q2chk_muon1: point j1 invalid yes (eigenvalue ratio), non-finite no, ")
    else:
        assert line(lines, "q2chk_muon1: ledger").endswith("status stopped, stop oom")
    assert line(lines, "P6 (1)").endswith(": no")


def test_5_3_p6_2_keys_names_and_shapes(project):
    edit(point_path(project, "q2chk_muonh"), lambda r: r["save"].update(keys_as_recorder_save=False))
    lines = report(project)[0]
    assert "keys_as_recorder_save no" in line(lines, "q2chk_muonh: save") and line(lines, "P6 (2)").endswith(": no")
    edit(point_path(project, "q2chk_muonh"), lambda r: r["save"].update(keys_as_recorder_save=True))
    def wider(r):
        r["matrix_shapes"][0][0] += 1
    edit(ledger_path(project, "q2chk_muon1", JOBS["q2chk_muon1"]), wider)
    lines = report(project)[0]
    assert line(lines, "all: the 6").endswith(": no") and line(lines, "P6 (2)").endswith(": no")


def test_5_3_the_matrices_must_be_the_expected_number(project):
    def drop(r):
        r["matrix_names"].pop()
        r["matrix_shapes"].pop()
    for g in CHECK:
        edit(ledger_path(project, g, JOBS[g]), drop)
    lines = report(project)[0]
    assert line(lines, "q2chk_muon2: save").endswith(", matrices 5")
    assert line(lines, "all: the 6").endswith(": no") and line(lines, "P6 (2)").endswith(": no")


def test_5_3_p6_3_block_0_differs(project):
    edit(ledger_path(project, "q2chk_muonh", JOBS["q2chk_muonh"]), lambda r: r["block"].update(sha256="0" * 64))
    lines = report(project)[0]
    assert line(lines, "all: block 0") == "all: block 0 sha256 the same in the 4 groups: no"
    assert line(lines, "P6 (3)").endswith(": no")


def test_5_3_muonh_up_recomputed_matches_the_record(project):
    lines = report(project)[0]
    for key in ("whole", "first_half", "second_half"):
        got = line(lines, f"muonh_up {key}:")
        assert got.endswith("; the null rule as recorded yes; match yes (q2chk_muonh)"), got
        diffs = re.findall(r"\b([NDnmB]) ([0-9.e+-]+|null both)", got)
        assert [d[0] for d in diffs] == ["N", "D", "n", "m", "B"]
        assert all(d[1] == "null both" or float(d[1]) <= 1e-9 for d in diffs)
    assert line(lines, "muonh_up (q2chk_muonh): match") == "muonh_up (q2chk_muonh): match yes"


@pytest.mark.parametrize("where", ["nu", "D0", "wn", "w_frob", "N", "kappa_w", "invalid"])
def test_5_3_muonh_up_recomputed_differs_from_a_changed_record(project, where):
    def change(r):
        e = r["estimates"]["whole"]
        if where in ("nu", "D0"):
            e["matrices"][2][where] *= 1 + 1e-6
        elif where == "wn":
            i = next(k for k, x in enumerate(e["matrices"]) if x["ip_A"] * x["ip_B"] > 0)
            e["matrices"][i]["wn"] *= 1.01  # the radial term is small next to D0
        elif where == "w_frob":
            r["w_frob"][0] *= 1 + 1e-6
        elif where == "N":
            e["muonh_up"]["N"] *= 1 + 1e-6
        elif where == "kappa_w":
            e["kappa_w"] *= 1 + 1e-6
        else:
            e["matrices"][1]["invalid"] = True
    edit(point_path(project, "q2chk_muonh"), change)
    lines = report(project)[0]
    assert line(lines, "muonh_up whole:").endswith("match no (q2chk_muonh)")
    assert line(lines, "muonh_up first_half:").endswith("match yes (q2chk_muonh)") or where == "w_frob"
    assert line(lines, "muonh_up (q2chk_muonh): match") == "muonh_up (q2chk_muonh): match no"


def test_5_3_the_null_rule_is_recomputed_too(project):
    """D <= 0: m and B null in the record (as the driver writes them with composite_R) and again here; a record that
    keeps an m, or a B with an invalid matrix, does not match."""
    def negative(r):
        e = r["estimates"]["whole"]
        for x in e["matrices"]:
            x["D0"] = -abs(x["D0"]) - 1.0
        e["muonh_up"] = D.muonh_up(e["matrices"], r["w_frob"], e["kappa_w"])
    path = point_path(project, "q2chk_muonh")
    edit(path, negative)
    up = json.loads(path.read_text())["estimates"]["whole"]["muonh_up"]
    assert up["m"] is None and up["b_seq"] is None and up["note"].startswith("signal <= 0")
    got = line(report(project)[0], "muonh_up whole:")
    assert "m null both, B null both" in got and got.endswith("null rule as recorded yes; match yes (q2chk_muonh)")
    edit(path, lambda r: r["estimates"]["whole"]["muonh_up"].update(m=1.0))
    assert line(report(project)[0], "muonh_up whole:").endswith("match no (q2chk_muonh)")


@pytest.mark.parametrize("change", ["note", "invalid"])
def test_5_3_the_null_rule_holds_the_note_and_the_invalid_mark(project, change):
    def flip(r):
        up = r["estimates"]["whole"]["muonh_up"]
        if change == "note":
            up["note"] = "signal <= 0: D = -1" if up["note"] is None else None
        else:
            up["invalid"] = not up["invalid"]
    edit(point_path(project, "q2chk_muonh"), flip)
    assert line(report(project)[0], "muonh_up whole:").endswith(
        "; the null rule as recorded no; match no (q2chk_muonh)")


def test_5_3_a_record_without_the_per_matrix_values_cannot_be_recomputed(project):
    edit(point_path(project, "q2chk_muonh"), lambda r: r["estimates"]["whole"].pop("matrices"))
    lines = report(project)[0]
    assert line(lines, "muonh_up whole:") == ("muonh_up whole: cannot be recomputed (no per-matrix values, w_frob or "
                                              "muonh_up in the record) (q2chk_muonh)")
    assert line(lines, "muonh_up (q2chk_muonh): match") == "muonh_up (q2chk_muonh): match no"


def test_5_3_the_plain_loop_is_composite_r():
    rnd = random.Random(5)
    for trial in range(200):
        L = rnd.randint(1, 8)
        mats = [dict(nu=rnd.uniform(0, 2), D0=rnd.uniform(-1, 3), ip_A=rnd.uniform(-1, 1), ip_B=rnd.uniform(-1, 1),
                     wn=rnd.uniform(0, 2), invalid=rnd.random() < 0.1) for _ in range(L)]
        w = [rnd.uniform(0.1, 5) for _ in range(L)]
        kw = rnd.uniform(0.01, 1)
        got, want = Q.recompute_up(mats, w, kw), D.muonh_up(mats, w, kw)
        c = MC.composite_R(mats, w, kw)
        for k in ("N", "D", "n"):
            assert got[k] == pytest.approx(want[k], rel=1e-12, abs=1e-300)
        assert (got["m"] is None) == (want["m"] is None) and (got["b_seq"] is None) == (want["b_seq"] is None)
        assert got["invalid"] == c["invalid"]
        if got["b_seq"] is not None:
            assert got["b_seq"] == pytest.approx(want["b_seq"], rel=1e-12)


def test_5_3_the_second_measurement(project):
    first = json.loads(point_path(project, "q2chk_muonh").read_text())["estimates"]["whole"]
    second = json.loads(point_path(project, "q2chk_muonh_r1").read_text())["estimates"]["whole"]
    lines = report(project)[0]
    assert line(lines, "second (q2chk_muonh_r1): ledger") == \
        f"second (q2chk_muonh_r1): ledger j{SECOND_JOB} status complete, stop none"
    assert line(lines, "second (q2chk_muonh_r1): point").startswith("second (q2chk_muonh_r1): point j1 invalid no, ")

    def rd(keys):
        a, b = second, first
        for k in keys:
            a, b = a[k], b[k]
        return "null" if a is None or b is None else f"{abs(a - b) / abs(b):.1e}"
    assert line(lines, "second (q2chk_muonh_r1): relative") == (
        "second (q2chk_muonh_r1): relative difference to the first (recorded only): "
        f"muonh_up B {rd(('muonh_up', 'b_seq'))}, s1_d0 B {rd(('s1', 'd0', 'b_s1_seq'))}, "
        f"b_simple {rd(('simple', 'b_simple_seq'))}")
    assert line(lines, "second (q2chk_muonh_r1): the same node") == (
        "second (q2chk_muonh_r1): the same node as the first: not in the records (the driver records no node name; "
        "see the node line of each job's output)")

    def put(values):
        def f(r):
            w = r["estimates"]["whole"]
            w["muonh_up"]["b_seq"], w["s1"]["d0"]["b_s1_seq"], w["simple"]["b_simple_seq"] = values
        return f
    edit(point_path(project, "q2chk_muonh"), put((100.0, 200.0, 10.0)))
    edit(point_path(project, "q2chk_muonh_r1"), put((150.0, 100.0, None)))
    assert line(report(project)[0], "second (q2chk_muonh_r1): relative") == (
        "second (q2chk_muonh_r1): relative difference to the first (recorded only): muonh_up B 5.0e-01, s1_d0 B "
        "5.0e-01, b_simple null")
    shutil.rmtree(Q.places(project)["points"] / "q2chk_muonh_r1")
    ledger_path(project, "q2chk_muonh", SECOND_JOB).unlink()
    lines = report(project)[0]
    assert [x for x in lines if x.startswith("second")] == ["second (q2chk_muonh_r1): none"]


def test_5_3_a_missing_group_is_named_and_exits_2(project, capsys, monkeypatch):
    point_path(project, "q2chk_muon2").unlink()
    lines, code = report(project)
    assert code == 2 and lines[-1] == ("missing: q2chk_muon2 (no ledger or no point record of the first "
                                       "measurement)")
    assert line(lines, "q2chk_muon2: point") == "q2chk_muon2: point j1 none"
    ledger_path(project, "q2chk_muonw", JOBS["q2chk_muonw"]).unlink()
    lines, code = report(project)
    assert code == 2 and lines[-1].startswith("missing: q2chk_muonw, q2chk_muon2 ")
    assert line(lines, "q2chk_muonw: ledger") == "q2chk_muonw: ledger none"
    assert line(lines, "P6 (1)").endswith(": no")
    monkeypatch.setenv("PROJECT", str(project))
    assert Q.main(["check-report"]) == 2
    out = capsys.readouterr().out
    assert out.splitlines() == lines


def test_5_3_other_measurement_folders_are_named_not_read(project):
    shutil.copytree(Q.places(project)["points"] / "q2chk_muonw", Q.places(project)["points"] / "q2chk_muonw_r1")
    lines = report(project)[0]
    assert line(lines, "other measurement") == ("other measurement folders of the check groups (not read): "
                                                "q2chk_muonw_r1")


def test_5_3_files_of_other_groups_are_not_opened_counted_or_named(project):
    """Files and folders of 3-3's groups (and any name not starting with q2chk_) next to the check groups' cannot be
    read; check-report gives the same lines, opens none of them and names none."""
    want = report(project)[0]
    pl = Q.places(project)
    planted = []
    for g in ("q2_muonh_95_s1", "q2_muonw_975_s1", "zz_other"):
        d = pl["points"] / g
        d.mkdir()
        (d / "j1.json").write_text('{"K_run": 3250}\n')
        (pl["ledger"] / f"{g}_j9999.json").write_text('{"K_run": 3250}\n')
        planted += [d / "j1.json", pl["ledger"] / f"{g}_j9999.json", d]
    (pl["points"] / "notes.txt").write_text("x\n")
    planted.append(pl["points"] / "notes.txt")
    opened, on = [], [True]

    def hook(event, args):  # an audit hook cannot be removed: it records while on[0] only
        if on[0] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            opened.append(os.fsdecode(args[0]))
    for p in planted:
        p.chmod(0)
    try:
        sys.addaudithook(hook)
        lines, code = report(project)
    finally:
        on[0] = False
        for p in reversed(planted):
            p.chmod(0o755)
    assert lines == want and code == 0
    assert not [p for p in opened if re.search(r"/(q2_|zz_other|notes)", p)], opened
    assert not any(re.search(r"q2_|zz_other|notes|9999", x) for x in lines)
