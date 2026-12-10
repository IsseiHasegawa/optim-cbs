"""Spec 14-6 sec. 14 (exp03 TODO12 stages 3-2 and 3-3): the shell files, J1-J4: the copy todo12_s33_anvil_run.sh, the
outer job todo12_s33_anvil_job.sbatch and the submit script todo12_s33_anvil_submit.sh, run with bash in a temporary
$HOME/soap-cbs-t12s33 (git) with stand-ins for squeue, sacct, sbatch, scontrol, nvidia-smi, myquota, mybalance, date
and sleep, and a python that runs the real scripts with this tree's constants. CPU only, no network."""
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cmp_s2 as T2  # noqa: E402  (the Tree and the Slurm stand-ins)
import test_t12s33_plan as TP  # noqa: E402
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_t12s33_driver as D  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402

EXP = "experiments/exp03_track3_baseline"
ORIG, RUN, JOB, SUBMIT = (f"{EXP}/todo12_anvil_train.sbatch", f"{EXP}/todo12_s33_anvil_run.sh",
                          f"{EXP}/todo12_s33_anvil_job.sbatch", f"{EXP}/todo12_s33_anvil_submit.sh")
BLOCK = ("# --- expected values (spec 14-6 sec. 4) ---", "# --- end of expected values ---")
SCRIPTS = ["track3_cmp_ledger_anvil.py", "track3_cmp_ledger_t12s33.py", "track3_cmp_t12s33_plan.py",
           "track3_cmp_t12s33_driver.py", "track3_cmp_t12s33.py", "track3_cmp_t12s33_upload.py", "track3_sweep_plan.py",
           "track3_cmp_s33_lr_match.py", "track3_cmp_s31.py", "track3_cmp_s31_anvil.py", "track3_tuned_hparams.py"]
# The python of $PROJECT/envs/soap: the versions and pip freeze of Anvil's checks; the scripts of spec 14-6 with this
# tree's SHA-256 of the select copy and its commits in place of c3e6025 and 53afcca; the driver replaced by FAKE_DRIVER
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*)
        echo '{"cuda": "13.0", "cudnn": 92400, "nccl": "2.30.7", "python": "3.12.14", "torch": "2.14.0+cu130", "triton": "3.8.0"}'
        exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    scripts/track3_cmp_t12s33_upload.py) echo "upload stand-in: nothing sent"; exit 1 ;;
    scripts/track3_cmp_t12s33_driver.py)
        if [ -n "$FAKE_DRIVER" ] && [ $# -eq 1 ]; then exec /bin/bash -c "$FAKE_DRIVER"; fi ;;
esac
case "$1" in
    scripts/track3_cmp_t12s33*.py) exec REALPY -B -c '
import os, runpy, sys
sys.path.insert(0, "scripts")
import track3_cmp_t12s33_plan as PL
PL.SELECT_SHA256 = os.environ.get("FAKE_SELECT_SHA", PL.SELECT_SHA256)
PL.SWITCH_BASE = os.environ.get("FAKE_SWITCH_BASE", PL.SWITCH_BASE)
PL.FROZEN4_BASE = os.environ.get("FAKE_FROZEN4_BASE", PL.FROZEN4_BASE)
sys.argv = sys.argv[1:]
if sys.argv[0].endswith("track3_cmp_t12s33_plan.py"):
    sys.exit(PL.main(sys.argv[1:]))
runpy.run_path(sys.argv[0], run_name="__main__")' "$@" ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_NVIDIA_SMI = """#!/bin/sh
case "$*" in
    -L) echo "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-x)" ;;
    *noheader*) echo "NVIDIA H100 80GB HBM3, 81559 MiB, 615.71.09" ;;
    *) echo "name, memory.total [MiB], driver_version"; echo "NVIDIA H100 80GB HBM3, 81559 MiB, 615.71.09" ;;
esac
"""
# squeue: FAKE_QUEUE lines "<id> <name> <state> <gres>"
FAKE_SQUEUE = """#!/bin/sh
job=""; fmt=""
while [ $# -gt 0 ]; do case "$1" in -j) job=$2; shift ;; -o) fmt=$2; shift ;; -u) shift ;; esac; shift; done
if [ "$fmt" = "%l" ]; then echo "${FAKE_LIMIT:-2-00:00:00}"; exit 0; fi
[ -n "$FAKE_QUEUE" ] || exit 0
if [ -n "$job" ]; then printf '%s\\n' "$FAKE_QUEUE" | awk -v j="$job" '$1 == j'; exit 0; fi
case "$fmt" in
    "%j") printf '%s\\n' "$FAKE_QUEUE" | awk '{ print $2 }' ;;
    "%i|%j|%T|%M") printf '%s\\n' "$FAKE_QUEUE" | awk '{ print $1 "|" $2 "|" $3 "|0:10" }' ;;
    *) printf '%s\\n' "$FAKE_QUEUE" ;;
esac
"""
FAKE_SCONTROL = """#!/bin/sh
case "$1 $2" in
    "show config") echo "ClusterName             = ${FAKE_CLUSTER:-anvil}" ;;
    *) echo "JobId=$3 AccrueTime=2026-11-18T00:10:00" ;;
esac
"""
FAKE_DATE = """#!/bin/sh
if [ "$1" = "+%s" ] && [ -n "$FAKE_NOW" ]; then echo "$FAKE_NOW"; exit 0; fi
exec /bin/date "$@"
"""
FAKE_SLEEP = """#!/bin/sh
exec /bin/sleep 0.05
"""
FAKE_MY = """#!/bin/sh
echo "$(basename "$0") stand-in"
"""


class Tree:
    """$HOME/soap-cbs-t12s33 with the files of the copy, the outer job and the submit script, the three JSON files of
    sec. 13 (synthetic), $PROJECT with the header-only shards of FineWeb 10B, and the stand-ins."""

    def __init__(self, tmp):
        t = T2.Tree(tmp, stage3=True)
        self.tmp, self.home, self.project, self.bin = tmp, t.home, t.project, t.bin
        self.repo = self.home / "soap-cbs-t12s33"
        t.repo.rename(self.repo)
        for rel in [f"scripts/{n}" for n in SCRIPTS] + [ORIG, RUN, JOB, SUBMIT]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        shutil.copy(REPO / f"{EXP}/todo/todo12.md", self.repo / "todo12.md")
        (self.repo / EXP / "todo").mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f"{EXP}/todo/todo12.md", self.repo / EXP / "todo" / "todo12.md")
        (self.repo / "todo12.md").unlink()
        self.sel = TP.select_bytes()
        res = self.repo / EXP / "results"
        res.mkdir(parents=True, exist_ok=True)
        (res / "todo12_s31_select.json").write_bytes(self.sel)
        (res / "todo12_s33_lr_table.json").write_text(json.dumps(TP.lr_table_of(self.sel), indent=1) + "\n")
        (res / "todo12_s33_step_seconds.json").write_text(json.dumps(TP.sb_table()) + "\n")
        envbin = self.project / "envs" / "soap" / "bin"
        for path, body in ((envbin / "python", FAKE_PYTHON), (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI),
                           (self.bin / "squeue", FAKE_SQUEUE), (self.bin / "scontrol", FAKE_SCONTROL),
                           (self.bin / "date", FAKE_DATE), (self.bin / "sleep", FAKE_SLEEP),
                           (self.bin / "myquota", FAKE_MY), (self.bin / "mybalance", FAKE_MY)):
            path.write_text(body)
            path.chmod(0o755)
        (self.project / "wandb").mkdir()
        values = dict(ANVIL_PROJECT=str(self.project), WANT_PIP_SHA=hashlib.sha256(b"torch==2.14.0\n").hexdigest(),
                      WANT_MANIFEST_SHA=hashlib.sha256(b"{}\n").hexdigest())
        lines = (self.repo / RUN).read_text().splitlines(keepends=True)
        i, j = lines.index(BLOCK[0] + "\n"), lines.index(BLOCK[1] + "\n")
        for k in range(i + 1, j):
            name = lines[k].split("=", 1)[0]
            if name in values:
                lines[k] = f"{name}={values[name]}\n"
        (self.repo / RUN).write_text("".join(lines))
        job = (self.repo / JOB).read_text().replace("ANVIL_PROJECT=/anvil/projects/x-cis261753",
                                                   f"ANVIL_PROJECT={self.project}")
        (self.repo / JOB).write_text(job)
        self.commit("t12s33")
        self.base = self.head

    def commit(self, msg):
        g = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-q", "-m", msg], check=True)

    @property
    def head(self):
        return subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()

    def env(self, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith((
            "SLURM", "DRY_RUN", "CAP_", "RETRY_OF", "FAKE_", "CMP_", "SWEEP_", "PROBE_", "CUBLAS_", "T12_", "T12S33_",
            "SUBMIT_COMMIT", "TORCHDYNAMO_", "TORCH_COMPILE_", "TORCHINDUCTOR_", "NVIDIA_TF32_OVERRIDE", "WANDB_",
            "PYTHONPATH", "JOB_T0"))}
        env.update(HOME=str(self.home), PROJECT=str(self.project), USER="u", PATH=f"{self.bin}:{os.environ['PATH']}",
                   CALLS=str(self.tmp / "calls.txt"), FAKE_SELECT_SHA=hashlib.sha256(self.sel).hexdigest(),
                   FAKE_SWITCH_BASE=self.base, FAKE_FROZEN4_BASE=self.base)
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def bash(self, rel, *args, stdin="", timeout=300, **extra):
        return subprocess.run(["/bin/bash", rel, *args], input=stdin, capture_output=True, text=True,
                              env=self.env(**extra), cwd=self.repo, timeout=timeout)

    def copy(self, **kw):
        """The copy as the driver runs the first run of w1 (kw changes or, with None, removes a variable)."""
        env = dict(T12_STAGE="3", T12_TEST="q95", CMP_METHOD="muonw", CMP_SETTING="dang", CMP_SEED="1",
                   CMP_RECORD_MATRIX="1", T12_B="524288", T12_K="3250", CAP_MIN="2880", SUBMIT_COMMIT=self.head,
                   CMP_LR_MULT="1.0", T12_SAVE_STEPS=",".join(map(str, PL.save_steps(3250))), T12_RUN_SERIAL="001",
                   T12S33_KIND="job", T12S33_JOB_NAME="t12s33-w1", T12S33_DRIVER="1", SLURM_CLUSTER_NAME="anvil",
                   SLURM_CPUS_ON_NODE="12", SLURM_JOB_ID="4321", SLURM_JOB_NAME="t12s33-w1",
                   SLURM_SUBMIT_DIR=str(self.repo), DRY_RUN="1")
        env.update(kw)
        return self.bash(RUN, **env)

    def calls(self):
        path = self.tmp / "calls.txt"
        out, cur = [], []
        for line in (path.read_text().splitlines() if path.exists() else []):
            if line == "--":
                out.append(cur)
                cur = []
            else:
                cur.append(line)
        return out


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


# ----------------------------------------------------------------------------- J1

# (op, the old lines, the new lines) of every block that differs, in order
WANT_BLOCKS = [
    ('replace', [
        '#SBATCH --partition=ai',
        '#SBATCH --account=cis261753-ai',
        '#SBATCH --gpus-per-node=1',
        '#SBATCH --cpus-per-task=12',
        '#SBATCH --output=logs/%x-%j.out',
        '#SBATCH --no-requeue',
        '#SBATCH --signal=B:USR1@300',
        '# --- expected values (spec 14-5 sec. 4-1) ---',
        "# The Anvil AI copy of todo12_train.sbatch for stage 3-1's case C (todo12.md revisions 7 and 8). It differs from the",
        '# original only in the rows of spec 14-5 sec. 4-1: the #SBATCH lines above; LD_LIBRARY_PATH, CC and CXX written to this',
        '# log and unset at the start (LD_PRELOAD, XALT, kept and written); $PROJECT, the CPUs and $PROJECT/wandb checked after',
        "# the inputs; the manifest's SHA-256; the versions, pip freeze's SHA-256 and the GPU's name compared with the values",
        '# below before anything is made (the original only records them); the ledger commands of',
        '# scripts/track3_cmp_ledger_anvil.py. Only these values are used for the checks; the tests rewrite only this block.',
    ], [
        '[ "${T12S33_DRIVER:-}" = 1 ] || { echo "ERROR: T12S33_DRIVER=1 is not set (spec 14-6 sec. 4)" >&2; exit 1; }',
        '# --- expected values (spec 14-6 sec. 4) ---',
        "# The copy of todo12_anvil_train.sbatch (stage 3-1's case C on Anvil AI) that runs one run of stages 3-2 and 3-3",
        '# (todo12.md "段階3-2・3-3"). It differs from that file only in the rows of spec 14-6 sec. 4: no #SBATCH lines (the',
        '# driver runs it with bash inside the outer job todo12_s33_anvil_job.sbatch); this heading and WANT_TREE; the tree',
        '# $HOME/$WANT_TREE; the inputs T12S33_KIND, T12S33_JOB_NAME and T12_RUN_SERIAL; the tests; the ledger directory; the',
        '# job name; the ledger commands of scripts/track3_cmp_ledger_t12s33.py; the job directory; the W&B upload; the',
        '# description below. Only these values are used for the checks; the tests rewrite only this block.',
    ]),
    ('insert', [
    ], [
        'WANT_TREE=soap-cbs-t12s33',
    ]),
    ('replace', [
        '# exp03 TODO12 (todo/todo12.md), spec 14-3 sec. 3: one training run per job, for stage 2 and stage 3 (T13). The copy',
        "# of the run's pair (scripts/track3_cmp_w.py for muonw and muon1, scripts/track3_cmp_h.py for muonh and muon2) runs",
        "# in the normal mode as todo8_run.sbatch runs TODO8's: torchrun --standalone --nproc_per_node=1 <copy>, nothing after",
        '# it, not through track3_probe.py, CUBLAS_WORKSPACE_CONFIG not set.',
        '# The submit script gives --job-name=exp03-todo12-s<stage>-<test>, --time, --comment="<HEAD> <method> s<seed>" and',
        '# --export=ALL,T12_STAGE=..,T12_TEST=..,CMP_METHOD=..,CMP_SETTING=..,CMP_SEED=..,CMP_RECORD_MATRIX=..,T12_B=..,',
        '# T12_K=..,CAP_MIN=..,SUBMIT_COMMIT=..,RETRY_OF=.. (and for stage 3 CMP_MU, CMP_LR_MULT, T12_SAVE_STEPS if wanted;',
        '# stage 2 stops if one of them is given or the record is off). A missing, unknown or out-of-range value stops the job',
        '# before anything is made, and so does TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE,',
        '# WANDB_MODE or PYTHONPATH in the environment the job got (spec 14-3 revision 2, R7; the caches the run is given below',
        '# come after this check). SWEEP_*, PROBE_*, CMP_* and CUBLAS_WORKSPACE_CONFIG of the submitting shell are dropped;',
        '# the run gets exactly the variables of scripts/track3_cmp_ledger.py train-env (SWEEP_BATCH_TOKENS, SWEEP_TRAIN_STEPS,',
        '# SWEEP_RECORD=1, the CMP_* above, the saves, the caches inside the run directory; SWEEP_EVAL_TOKENS and',
        '# SWEEP_RECORD_TOKENS keep their defaults 65,536,000 and 13,107,200).',
        "# Checks before anything is made: the tree is $HOME/soap-cbs-muoncmp, clean, at SUBMIT_COMMIT; third_party's",
        '# SHA256SUMS, the manifest and the data; the seven files training reads have TRAIN_CODE_SHA256 (track3_cmp_ledger.py',
        '# train-code-check); resolve() gives settings for these CMP_* and B, and the shard plan stays below the reserved',
        '# shards (track3_cmp_common.reserved; no GPU, in a temporary directory with a link to the data, removed at once); the',
        '# time limit is CAP_MIN minutes; the run_id fits 64 characters; train-precheck passes; the ledger, the job directory',
        '# and (with saves) the save directory do not exist, and with saves df shows more free space under $PROJECT than',
        '# 1.38 GB per save.',
        '# The run directory is $PROJECT/runs/exp03/<job name>_j<jobid>/run/ (logs/<uuid>.txt, data/fineweb10B ->',
        '# $PROJECT/data/track3/fineweb10B, sweep/); pip freeze goes to <job name>_j<jobid>/pip_freeze.txt. GPU memory:',
        '# nvidia-smi every 30 s into <run dir>/gpu_memory.csv while torchrun runs (T10). From 300 s before the time limit',
        '# (USR1) the children of torchrun get SIGTERM.',
        '# After the run, in this order: HEAD is compared with SUBMIT_COMMIT again and git status --porcelain must still give',
        '# nothing on stdout with exit 0 (if not, the rest still runs and the ledger gets tree_changed, the HEAD and why; R13,',
        '# R17);',
        '# scripts/track3_cmp_run_check.py <run dir>/sweep writes',
        '# <job dir>/run_check.json; train-finish; the W&B upload (a failure does not fail the job; see wandb_status).',
    ], [
        '# exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3"), spec 14-6 sec. 4: one run of stage 3. The driver',
        '# (scripts/track3_cmp_t12s33_driver.py) runs this file with bash for each run of the outer job, its stdout and stderr',
        "# in <run parent>/copy.out, and gives it exactly the run's variables: T12_STAGE=3, T12_TEST (q95, q975, q929; chk for",
        "# the check job), CMP_METHOD, CMP_SETTING=dang, CMP_SEED, CMP_RECORD_MATRIX=1, T12_B, T12_K, CAP_MIN (the outer job's",
        '# limit in minutes), SUBMIT_COMMIT, RETRY_OF (a retry only), CMP_MU (beta 0.975 or 0.929), CMP_LR_MULT,',
        "# T12_SAVE_STEPS (with saves), T12_RUN_SERIAL (the run's number in the job, 3 digits), T12S33_KIND (job or check),",
        "# T12S33_JOB_NAME, T12S33_DRIVER=1 and the T12S33_* that track3_cmp_ledger_t12s33.py writes into the ledger's t12s33.",
        "# The copy of the run's pair (scripts/track3_cmp_w.py for muonw and muon1, scripts/track3_cmp_h.py for muonh and",
        '# muon2) runs in the normal mode: torchrun --standalone --nproc_per_node=1 <copy>, nothing after it, not through',
        '# track3_probe.py, CUBLAS_WORKSPACE_CONFIG not set. A missing, unknown or out-of-range value stops the run before',
        '# anything is made, and so does TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE, WANDB_MODE or',
        '# PYTHONPATH in its environment (spec 14-3 revision 2, R7). SWEEP_*, PROBE_*, CMP_* and CUBLAS_WORKSPACE_CONFIG are',
        '# dropped; the run gets exactly the variables of track3_cmp_ledger_t12s33.py train-env.',
        "# Checks before anything is made: the tree is $HOME/$WANT_TREE, clean, at SUBMIT_COMMIT; third_party's SHA256SUMS, the",
        '# manifest and the data; the seven files training reads have TRAIN_CODE_SHA256_S3 (train-code-check); resolve() gives',
        "# settings for these CMP_* and B, and the shard plan stays below the reserved shards; the outer job's time limit is",
        '# CAP_MIN minutes; the run_id fits 64 characters; train-precheck passes; the ledger, the job directory and (with saves)',
        '# the save directory do not exist, and with saves df shows more free space under $PROJECT than 1.38 GB per save.',
        '# The run directory is $PROJECT/runs/exp03/<t12s33|t12s33_check>/<job name>_j<jobid>_r<NNN>/<job name>_j<jobid>/run/',
        '# (logs/<uuid>.txt, data/fineweb10B -> $PROJECT/data/track3/fineweb10B, sweep/); pip freeze goes to its parent. GPU',
        '# memory: nvidia-smi every 30 s into <run dir>/gpu_memory.csv while torchrun runs. A USR1 (the driver passes on the',
        "# outer job's, 300 s before its limit, or sends one at the cutoff 2026-11-25 23:59 EST) gives the children of torchrun",
        "# SIGTERM once training has started; before that, bash's default action ends this file.",
        '# After the run, in this order: HEAD and git status --porcelain again (tree_changed); scripts/track3_cmp_run_check.py;',
        '# train-finish; the W&B upload with scripts/track3_cmp_t12s33_upload.py (a failure does not fail the run).',
    ]),
    ('replace', [
        '# DRY_RUN=1 T12_STAGE=.. ... SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo12_train.sbatch runs the',
        '# checks and prints the commands and the environment; it makes no ledger, no directory and runs nothing.',
        '# logs/ is gitignored, so this log does not make the tree dirty.',
    ], [
        "# The submit script's DRY_RUN runs this file with the driver's environment of the run, SLURM_SUBMIT_DIR=$PWD and",
        '# DRY_RUN=1: it runs the checks and prints the commands; it makes no ledger, no directory and runs nothing.',
    ]),
    ('replace', [
        '[ -f scripts/track3_cmp_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-muoncmp)" >&2; exit 1; }',
    ], [
        '[ -f scripts/track3_cmp_ledger.py ] || { echo "submit from the repository root (~/$WANT_TREE)" >&2; exit 1; }',
    ]),
    ('replace', [
        'WANT=$(cd "$HOME/soap-cbs-muoncmp" 2> /dev/null && pwd -P || true)',
    ], [
        'WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)',
    ]),
    ('replace', [
        '    fail "the repository is $TOP, not \\$HOME/soap-cbs-muoncmp; TODO12 jobs run only from there"',
    ], [
        '    fail "the repository is $TOP, not \\$HOME/$WANT_TREE; the 3-3 runs run only from there"',
    ]),
    ('insert', [
    ], [
        'KIND=${T12S33_KIND:-}',
        'NAME_IN=${T12S33_JOB_NAME:-}',
        'SERIAL=${T12_RUN_SERIAL:-}',
    ]),
    ('insert', [
    ], [
        '# Spec 14-6 sec. 3 and 4: the kind of run, its tests, its job name and its number in the job',
        'case "$KIND" in',
        "    job) TESTS='^(q95|q975|q929)$' NAMES='^t12s33-[wh][123](r[1-9][0-9]?)?$' SUB=t12s33 ;;",
        "    check) TESTS='^chk$' NAMES='^t12s33-check$' SUB=t12s33_check ;;",
        '    *) fail "T12S33_KIND must be job or check, not \'$KIND\'" ;;',
        'esac',
        '[[ $TEST =~ $TESTS ]] || fail "T12_TEST must be a test of a $KIND run (spec 14-6 sec. 3), not \'$TEST\'"',
        '[[ $NAME_IN =~ $NAMES ]] || fail "T12S33_JOB_NAME must be the name of a $KIND job (spec 14-6 sec. 3), not \'$NAME_IN\'"',
        '[[ $SERIAL =~ ^[0-9]{3}$ ]] || fail "T12_RUN_SERIAL must be the run\'s number in the job, 3 digits, not \'$SERIAL\'"',
    ]),
    ('replace', [
        'LEDGER_DIR=$PROJECT/ledger/runs',
    ], [
        'LEDGER_DIR=$PROJECT/ledger/runs_$SUB',
    ]),
    ('replace', [
        'WANT_NAME=exp03-todo12-s$STAGE-$TEST',
    ], [
        'WANT_NAME=$NAME_IN',
    ]),
    ('replace', [
        'LEDGER=("$PY" scripts/track3_cmp_ledger_anvil.py)',
    ], [
        'LEDGER=("$PY" scripts/track3_cmp_ledger_t12s33.py)',
    ]),
    ('replace', [
        'WORK=$PROJECT/runs/exp03/${JOB_NAME}_j$JOB_ID',
    ], [
        'WORK=$PROJECT/runs/exp03/$SUB/${JOB_NAME}_j${JOB_ID}_r${SERIAL}/${JOB_NAME}_j$JOB_ID',
    ]),
    ('replace', [
        'UPLOAD=("$PY" scripts/upload_track3_cmp_wandb.py "$LEDGER_DIR/$RID.json")',
    ], [
        'UPLOAD=("$PY" scripts/track3_cmp_t12s33_upload.py "$LEDGER_DIR/$RID.json")',
    ]),
]


def test_j1_the_copy_differs_from_the_job_in_the_rows_of_sec_4_only():
    """Every block that differs, its old and its new lines in full (sec. 20-2, SF4): the rows of sec. 4's table."""
    old = (REPO / ORIG).read_text().splitlines()
    new = (REPO / RUN).read_text().splitlines()
    got = [(op, old[i1:i2], new[j1:j2]) for op, i1, i2, j1, j2 in
           difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes() if op != "equal"]
    assert [b[0] for b in got] == [b[0] for b in WANT_BLOCKS]
    for g, w in zip(got, WANT_BLOCKS):
        assert g == w
    assert len(got) == 14

    def values(lines, head):
        i, j = lines.index(head), lines.index(BLOCK[1])
        return [x for x in lines[i + 1:j] if not x.startswith("#")]
    assert values(new, BLOCK[0]) == values(old, "# --- expected values (spec 14-5 sec. 4-1) ---") + [
        "WANT_TREE=soap-cbs-t12s33"]


# ----------------------------------------------------------------------------- J2

def test_j2_the_copys_dry_run_goes_to_its_end(tree):
    res = tree.copy()
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert out.rstrip().endswith("DRY_RUN: nothing was run")
    assert f"--ledger-dir {tree.project}/ledger/runs_t12s33" in out
    assert f"{tree.project}/runs/exp03/t12s33/t12s33-w1_j4321_r001/t12s33-w1_j4321/run" in out
    assert "scripts/track3_cmp_ledger_t12s33.py" in out and "scripts/track3_cmp_t12s33_upload.py" in out
    chk = tree.copy(T12S33_KIND="check", T12_TEST="chk", T12S33_JOB_NAME="t12s33-check", SLURM_JOB_NAME="t12s33-check",
                    T12_K="50", T12_SAVE_STEPS="25,50", CAP_MIN="60", FAKE_LIMIT="1:00:00")
    assert chk.returncode == 0, chk.stderr
    assert f"{tree.project}/ledger/runs_t12s33_check" in chk.stdout and "/t12s33_check/t12s33-check_j4321_r001/" in \
        chk.stdout


@pytest.mark.parametrize("kw,err", [
    (dict(T12S33_DRIVER=None), "T12S33_DRIVER=1 is not set"), (dict(T12S33_DRIVER="0"), "T12S33_DRIVER=1 is not set"),
    (dict(T12S33_KIND=None), "T12S33_KIND must be job or check"), (dict(T12S33_KIND="jobs"), "T12S33_KIND must be"),
    (dict(T12S33_JOB_NAME=None), "T12S33_JOB_NAME must be"), (dict(T12S33_JOB_NAME="t12s33-check"),
                                                               "T12S33_JOB_NAME must be"),
    (dict(T12S33_JOB_NAME="exp03-todo12-s3-q95", SLURM_JOB_NAME="exp03-todo12-s3-q95"), "T12S33_JOB_NAME must be"),
    (dict(T12_RUN_SERIAL="01"), "T12_RUN_SERIAL must be"), (dict(T12_RUN_SERIAL=None), "T12_RUN_SERIAL must be"),
    (dict(T12_TEST="lr95c"), "T12_TEST must be a test of a job run"), (dict(T12_TEST="chk"), "T12_TEST must be"),
    (dict(SLURM_JOB_NAME="t12s33-h1"), "the job name is 't12s33-h1', not t12s33-w1"),
    (dict(FAKE_LIMIT="1-23:00:00"), "the job's time limit is '1-23:00:00'")])
def test_j2_the_copy_refuses(tree, kw, err):
    res = tree.copy(**kw)
    assert res.returncode == 1 and err in res.stderr, res.stderr
    assert not (tree.project / "runs").exists() and not (tree.project / "ledger").exists()


def test_j2_the_copy_runs_only_in_its_tree(tree):
    other = tree.home / "soap-cbs-muoncmp"
    shutil.copytree(tree.repo, other)
    res = subprocess.run(["/bin/bash", RUN], capture_output=True, text=True, cwd=other, timeout=120,
                         env=tree.env(**dict(T12_STAGE="3", T12_TEST="q95", CMP_METHOD="muonw", CMP_SETTING="dang",
                                             CMP_SEED="1", CMP_RECORD_MATRIX="1", T12_B="524288", T12_K="3250",
                                             CAP_MIN="2880", SUBMIT_COMMIT=tree.head, T12_RUN_SERIAL="001",
                                             T12S33_KIND="job", T12S33_JOB_NAME="t12s33-w1", T12S33_DRIVER="1",
                                             SLURM_CLUSTER_NAME="anvil", SLURM_CPUS_ON_NODE="12",
                                             SLURM_SUBMIT_DIR=str(other), DRY_RUN="1")))
    assert res.returncode == 1 and "not $HOME/soap-cbs-t12s33" in res.stderr


# ----------------------------------------------------------------------------- J3

STUB_DRIVER = """trap 'echo usr1 >> "$MARK"; exit 7' USR1
echo "t12s33 driver: stub started"
echo "$T12S33_MODE $T12S33_LABEL $T12S33_RESUME_N $JOB_T0" > "$SEEN"
if [ "$T12S33_MODE" = check ]; then
    d=$PROJECT/ledger/runs_t12s33_check
    mkdir -p "$d"
    printf '{\\n  "status": "running"\\n}\\n' > "$d/exp03-step6-muoncmp-s3_chk_muonh_B524288_K300_s1_j$SLURM_JOB_ID.json"
fi
for i in $(seq 200); do /bin/sleep 0.05; done
exit 3
"""


def outer(tree, **kw):
    env = dict(SLURM_SUBMIT_DIR=str(tree.repo), SLURM_JOB_ID="5555", SLURM_JOB_NAME="t12s33-w1",
               SLURM_CLUSTER_NAME="anvil", T12S33_MODE="all", T12S33_LABEL="w1", T12S33_RESUME_N="0",
               SUBMIT_COMMIT=tree.head, FAKE_DRIVER=STUB_DRIVER, MARK=str(tree.tmp / "mark"),
               SEEN=str(tree.tmp / "seen"))
    env.update(kw)
    return env


def test_j3_the_outer_job_starts_the_driver(tree):
    res = tree.bash(JOB, **outer(tree))
    assert res.returncode == 3, res.stdout + res.stderr
    lines = res.stdout.splitlines()
    assert all(x.startswith(("t12s33 job: ", "t12s33 driver: ")) for x in lines) and "checks passed" in res.stdout
    mode, label, n, t0 = (tree.tmp / "seen").read_text().split()
    assert (mode, label, n) == ("all", "w1", "0") and abs(int(t0) - time.time()) < 120


def test_j3_the_resume_name_and_a_usr1_reaches_the_driver(tree):
    env = outer(tree, T12S33_MODE="resume", T12S33_RESUME_N="2", SLURM_JOB_NAME="t12s33-w1r2")
    proc = subprocess.Popen(["/bin/bash", JOB], cwd=tree.repo, env=tree.env(**env), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    for _ in range(200):
        if (tree.tmp / "seen").exists():
            break
        time.sleep(0.05)
    proc.send_signal(__import__("signal").SIGUSR1)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 7, out + err  # the driver's own exit code, after the trap
    assert (tree.tmp / "mark").read_text() == "usr1\n"


@pytest.mark.parametrize("delay", ["0", "1"])
def test_j3_the_outer_wait_returns_the_drivers_code_after_a_usr1(tree, delay):
    stub = STUB_DRIVER.replace("""trap 'echo usr1 >> "$MARK"; exit 7' USR1""",
                               f"""trap 'echo usr1 >> "$MARK"; /bin/sleep {delay}; exit 9' USR1""")
    env = outer(tree, FAKE_DRIVER=stub)
    proc = subprocess.Popen(["/bin/bash", JOB], cwd=tree.repo, env=tree.env(**env), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    for _ in range(200):
        if (tree.tmp / "seen").exists():
            break
        time.sleep(0.05)
    proc.send_signal(__import__("signal").SIGUSR1)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 9, out + err
    assert "GOT=1" in (REPO / JOB).read_text() and "kill -0" not in (REPO / JOB).read_text()


def test_j3_the_check_jobs_child_sends_usr1_after_the_second_run_starts(tree):
    env = outer(tree, T12S33_MODE="check", T12S33_LABEL="check", SLURM_JOB_NAME="t12s33-check")
    res = tree.bash(JOB, timeout=120, **env)
    assert res.returncode == 7, res.stdout + res.stderr
    assert (tree.tmp / "mark").read_text() == "usr1\n"


@pytest.mark.parametrize("kw,err", [
    (dict(PYTHONPATH="/x"), "has PYTHONPATH"), (dict(T12_K="5"), "has T12_K"), (dict(CMP_MU="0.9"), "has CMP_MU"),
    (dict(DRY_RUN="1"), "has DRY_RUN"), (dict(RETRY_OF="1"), "has RETRY_OF"), (dict(CAP_MIN="1"), "has CAP_MIN"),
    (dict(CUBLAS_WORKSPACE_CONFIG=":4096:8"), "has CUBLAS"), (dict(TORCHINDUCTOR_X="1"), "has TORCHINDUCTOR_X"),
    (dict(T12S33_MODE="go"), "T12S33_MODE is not"), (dict(T12S33_RESUME_N="1"), "out of form for all"),
    (dict(T12S33_LABEL="w4"), "out of form for all"), (dict(SLURM_JOB_NAME="t12s33-h1"), "the job name is not"),
    (dict(SUBMIT_COMMIT="0" * 40), "HEAD is not SUBMIT_COMMIT"), (dict(SLURM_CLUSTER_NAME="bridges2"), "not anvil"),
    (dict(PROJECT="/elsewhere"), "PROJECT is not"), (dict(FAKE_SWITCH_BASE="HEAD~1"), "frozen-check exit 1"),
    (dict(T12S33_MODE="resume", T12S33_RESUME_N="1", SLURM_JOB_NAME="t12s33-w1"), "the job name is not")])
def test_j3_the_outer_job_refuses(tree, kw, err):
    if "FAKE_SWITCH_BASE" in kw:  # a file of the 27 changed after the base
        (tree.repo / "scripts" / "track3_cmp_ledger.py").write_text(
            (tree.repo / "scripts" / "track3_cmp_ledger.py").read_text() + "# changed\n")
        tree.commit("changed")
        kw = dict(SUBMIT_COMMIT=tree.head, FAKE_SWITCH_BASE=tree.base)
    res = tree.bash(JOB, **outer(tree, **kw))
    assert res.returncode == 2 and err in res.stdout, res.stdout + res.stderr
    assert not (tree.tmp / "seen").exists()
    assert all(x.startswith("t12s33 job: ") for x in res.stdout.splitlines())


def test_j3_a_dirty_tree_or_another_tree_is_refused(tree):
    (tree.repo / "x.txt").write_text("x\n")
    res = tree.bash(JOB, **outer(tree))
    assert res.returncode == 2 and "not clean" in res.stdout


# ----------------------------------------------------------------------------- J4

# The clock of J4 (added 2026-12-09): the submit script reads `date +%s` and refuses after PL.CUTOFF (2026-11-25
# 23:59 EST), and the tests were written before it, so after it they failed on the date alone. submit() gives the
# stand-in date (FAKE_DATE) one day before the cutoff, unless a test gives its own FAKE_NOW. The script is not changed.
J4_NOW = str(int(PL.CUTOFF.timestamp()) - 86400)


def submit(tree, *args, dry=True, stdin="", queue=None, **kw):
    extra = dict(FAKE_QUEUE=queue, FAKE_NOW=J4_NOW)
    if dry:
        extra["DRY_RUN"] = "1"
    extra.update(kw)
    return tree.bash(SUBMIT, *args, stdin=stdin, timeout=600, **extra)


def test_j4_all_submits_the_six_jobs_in_order(tree):
    res = submit(tree, "all", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    calls = tree.calls()
    head = tree.head
    assert len(calls) == 6
    for call, label in zip(calls, ("w1", "h1", "w2", "h2", "w3", "h3")):
        assert call == [f"--job-name=t12s33-{label}", "--time=48:00:00", f"--comment={head} t12s33 {label}",
                        f"--export=ALL,T12S33_MODE=all,T12S33_LABEL={label},T12S33_RESUME_N=0,SUBMIT_COMMIT={head}",
                        f"{EXP}/todo12_s33_anvil_job.sbatch"]
    out = res.stdout
    for text in ("HEAD (SUBMIT_COMMIT)", "queue (squeue", "the first runs of the 60 points", "myquota", "mybalance",
                 "status (track3_cmp_t12s33.py status)"):
        assert text in out, text
    plan = [x for x in out.splitlines() if x.startswith("  w1 ") or x.startswith("  h3 ")]
    assert len(plan) == 20


def test_j4_no_answer_no_submission_and_the_queue_is_read_again(tree, tmp_path):
    res = submit(tree, "all", dry=False, stdin="no\n")
    assert res.returncode == 0 and "not submitted" in res.stdout and tree.calls() == []


def test_j4_the_dry_run_of_all(tree):
    res = submit(tree, "all")
    assert res.returncode == 0, res.stderr
    shown = [x for x in res.stdout.splitlines() if x.startswith("DRY_RUN: sbatch")]
    assert len(shown) == 6 and tree.calls() == []
    assert res.stdout.count("DRY_RUN: nothing was run") == 6 and "DRY_RUN: nothing was submitted" in res.stdout
    for label in ("w1", "h1", "w2", "h2", "w3", "h3"):
        assert f"DRY_RUN: the copy for t12s33-{label}: exit 0" in res.stdout


def test_j4_the_dry_runs_environment_is_the_drivers(tree, monkeypatch):
    dump = tree.tmp / "env.txt"
    (tree.repo / RUN).write_text(f'#!/bin/bash\nenv > "{dump}"\necho "DRY_RUN: nothing was run"\n')
    tree.commit("a copy that shows its environment")
    res = submit(tree, "check")
    assert res.returncode == 0, res.stderr
    got = dict(x.split("=", 1) for x in dump.read_text().splitlines() if "=" in x)
    base = {k: v for k, v in tree.env(DRY_RUN="1", FAKE_QUEUE=None, FAKE_NOW=J4_NOW).items()}
    ctx = dict(kind="check", commit=tree.head, job_name="t12s33-check", label="check", resume_n=0,
               record=got["T12S33_PLAN_LOG"], sha=dict(lr_table=got["T12S33_LR_TABLE_SHA256"],
                                                      sb_table=got["T12S33_SB_TABLE_SHA256"]))
    want = D.child_env(base, ctx, PL.Point("muonw", "95", 524288), D.Step("run", "F", "check", 50, 1), 1, 1, "1.0",
                       (25, 50), "chk")
    want.update(SLURM_SUBMIT_DIR=str(tree.repo), DRY_RUN="1")
    for k in ("PWD", "SHLVL", "_", "OLDPWD"):  # bash's own
        got.pop(k, None)
        want.pop(k, None)
    assert {k: got[k] for k in want} == want and set(got) == set(want)
    assert got["T12S33_LR_TABLE_SHA256"] == hashlib.sha256((tree.repo / PL.LR_TABLE).read_bytes()).hexdigest()


@pytest.mark.parametrize("case,err", [
    ("cluster", "ClusterName is 'bridges2', not anvil"), ("dirty", "working tree is not clean"),
    ("logs", "logs/ is missing"), ("wandb", "wandb is not a directory"), ("env", "this shell has T12S33_KIND"),
    ("cmp", "this shell has CMP_SEED"), ("queued", "a t12s33 job is in the queue"),
    ("runs", "the ledgers of 3-3 hold 1 runs"), ("cutoff", "after 2026-11-25 23:59 EST"),
    ("frozen", "frozen-check failed")])
def test_j4_refusals(tree, case, err):
    kw = {}
    if case == "cluster":
        kw["FAKE_CLUSTER"] = "bridges2"
    elif case == "dirty":
        (tree.repo / "x.txt").write_text("x\n")
    elif case == "logs":
        shutil.rmtree(tree.repo / "logs")
    elif case == "wandb":
        (tree.project / "wandb").rmdir()
    elif case == "env":
        kw["T12S33_KIND"] = "job"
    elif case == "cmp":
        kw["CMP_SEED"] = "1"
    elif case == "queued":
        kw["queue"] = "77 t12s33-h3 PENDING gpu:1"
    elif case == "runs":
        led = tree.project / "ledger" / "runs_t12s33"
        led.mkdir(parents=True)
        (led / "exp03-step6-muoncmp-s3_q95_muonw_B524288_K3250_s1_j1.json").write_text(json.dumps(dict(
            experiment="exp03", todo="todo12", stage=3, test="q95", role="step6_muoncmp_s3_q95",
            submit_commit=tree.head)))
    elif case == "cutoff":
        kw["FAKE_NOW"] = str(int(PL.CUTOFF.timestamp()) + 1)
    elif case == "frozen":
        (tree.repo / "scripts" / "track3_cmp_ledger.py").write_text(
            (tree.repo / "scripts" / "track3_cmp_ledger.py").read_text() + "# changed\n")
        tree.commit("changed")
    queue = kw.pop("queue", None)
    for dry in (True, False):
        res = submit(tree, "all", dry=dry, stdin="yes\n", queue=queue, **kw)
        assert res.returncode == 1 and err in res.stderr, (dry, res.stderr)
        assert tree.calls() == []


def test_j4_the_cutoff_and_the_queue_are_read_again_after_the_answer(tree):
    # the answer comes after the cutoff: the stand-in date gives the cutoff on its second call
    marker = tree.tmp / "second"
    (tree.bin / "date").write_text(f"""#!/bin/sh
if [ "$1" = "+%s" ]; then
    if [ -e "{marker}" ]; then echo {int(PL.CUTOFF.timestamp()) + 1}; else : > "{marker}"; echo {J4_NOW}; fi
    exit 0
fi
exec /bin/date "$@"
""")
    res = submit(tree, "check", dry=False, stdin="yes\n")
    assert res.returncode == 1 and "after 2026-11-25 23:59 EST now" in res.stderr and tree.calls() == []


def test_j4_check(tree):
    res = submit(tree, "check", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    assert tree.calls() == [["--job-name=t12s33-check", "--time=01:00:00", f"--comment={tree.head} t12s33 check",
                             f"--export=ALL,T12S33_MODE=check,T12S33_LABEL=check,T12S33_RESUME_N=0,"
                             f"SUBMIT_COMMIT={tree.head}", f"{EXP}/todo12_s33_anvil_job.sbatch"]]


def test_j4_resume(tree):
    plan = tree.project / "ledger" / "t12s33_plan"
    plan.mkdir(parents=True)
    for name in ("t12s33-w2_j100.jsonl", "t12s33-w2r1_j120.jsonl"):
        (plan / name).write_text(json.dumps(dict(kind="job_start")) + "\n" + json.dumps(dict(kind="job_end")) + "\n")
    res = submit(tree, "resume", "w2", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    assert tree.calls()[0][:3] == ["--job-name=t12s33-w2r2", "--time=48:00:00", f"--comment={tree.head} t12s33 w2"]
    assert "T12S33_MODE=resume,T12S33_LABEL=w2,T12S33_RESUME_N=2" in tree.calls()[0][3]
    shown = [x.strip() for x in res.stdout.splitlines() if x.startswith("  ") and x.strip()[:2].strip().isdigit()]
    kinds = [x for x in shown if x.split()[-1] in ("そのほか（続き・済み）", "落ちたrunの走らせ直し")]
    assert [x.split()[0] for x in kinds] == [str(i) for i in range(1, 11)]
    assert all(x.split()[1] == "そのほか（続き・済み）" for x in kinds)  # sec. 21-3
    # its DRY_RUN shows the copy's exit and last line only, and writes the output in the record folder
    dry = submit(tree, "resume", "w2")
    assert dry.returncode == 0, dry.stderr
    assert "DRY_RUN: the copy for t12s33-w2r2: exit 0, last line 'DRY_RUN: nothing was run': yes" in dry.stdout
    assert "--ledger-dir" not in dry.stdout and list(plan.glob("dry_run_t12s33-w2r2_*.out"))


@pytest.mark.parametrize("case,err", [("none", "no record of w1"), ("queued", "a job of w1 is in the queue"),
                                      ("stop", "a run stops pair w")])
def test_j4_resume_refusals(tree, case, err):
    plan = tree.project / "ledger" / "t12s33_plan"
    plan.mkdir(parents=True)
    queue = None
    if case != "none":
        (plan / "t12s33-w1_j100.jsonl").write_text(json.dumps(dict(kind="job_start")) + "\n")
    if case == "queued":
        queue = "101 t12s33-w1r1 PENDING gpu:1"
    if case == "stop":
        led = tree.project / "ledger" / "runs_t12s33"
        led.mkdir(parents=True)
        rec = dict(experiment="exp03", todo="todo12", stage=3, test="q95", role="step6_muoncmp_s3_q95",
                   run_id="exp03-step6-muoncmp-s3_q95_muon1_B524288_K3250_s1_j100", job_id="100", cmp_method="muon1",
                   mu=None, run_check_ok=False, final_step=3250, train_steps=3250, diverged=False, tree_changed=False,
                   submit_commit=tree.head)
        (led / f"{rec['run_id']}.json").write_text(json.dumps(rec))
    res = submit(tree, "resume", "w1", queue=queue)
    assert res.returncode == 1 and err in res.stderr, res.stderr


@pytest.mark.parametrize("released", [False, True])
def test_j4_resume_refuses_a_stop_no_unstop_releases(tree, frozen_files, released):
    """2026-11-16 decision: a label with a run of classes 2, 5, 9 (here the tree changed) that no unstop record
    releases is refused before sbatch, DRY_RUN too; the message has no K and no run_id."""
    plan = tree.project / "ledger" / "t12s33_plan"
    plan.mkdir(parents=True)
    pt = PL.Point("muonw", "95", 524288)
    rec = TP.make_rec(tree.project, pt, 3250, 1, job="100", outcome="tree", label="w1", commit=tree.head,
                      submit_commit=tree.head)
    lines = [dict(kind="job_start"),
             dict(kind="before", serial=1, point=pt.name, slot="F", purpose="first", test="q95", K=3250, seed=1,
                  saves=list(PL.save_steps(3250)), lr_mult="1.0", retry_of_job=None, run_id=rec["run_id"]),
             dict(kind="after", serial=1, run_id=rec["run_id"], rows=[5]), dict(kind="job_end", reason="job_stop")]
    (plan / "t12s33-w1_j100.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    if released:
        (plan / "unstop.jsonl").write_text(json.dumps(dict(run_id=rec["run_id"], kind="tree_changed")) + "\n")
    for dry in (True, False):
        res = submit(tree, "resume", "w1", dry=dry, stdin="yes\n")
        if released:
            assert res.returncode == 0, res.stderr
            assert "  1 そのほか（続き・済み）" in res.stdout and "label stop:" not in res.stdout
            continue
        assert res.returncode == 1 and "w1 has a stop that no unstop record releases" in res.stderr, res.stderr
        assert "  1 止めで終えた・解除待ち" in res.stdout and "label stop: 1 run(s)" in res.stdout
        assert rec["run_id"] not in res.stdout + res.stderr and "K3250" not in res.stdout + res.stderr
        assert tree.calls() == []
    assert (tree.calls() != []) == released


@pytest.mark.parametrize("path", [RUN, JOB, SUBMIT])
def test_j_bash_syntax(path):
    assert subprocess.run(["/bin/bash", "-n", str(REPO / path)]).returncode == 0
