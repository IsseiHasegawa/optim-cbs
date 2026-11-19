#!/bin/bash
# exp03 TODO12 Q2 (todo/todo12.md revision 12, "Q2の事前登録"), spec 14-7 part 2a sec. 2: submits the job of Q2's
# check groups (todo12_q2_job.sbatch) from a login node of DeltaAI or Anvil, in the root of ~/soap-cbs-q2.
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_q2_submit.sh <deltaai|anvil> check | check2 <job id>
#   check          the job q2-check, --time=03:00:00: q2chk_muonw, q2chk_muon1, q2chk_muonh, q2chk_muon2
#   check2 <id>    the job q2-check2, --time=01:00:00, --dependency=afterany:<id> (the check job's id, digits only):
#                  q2chk_muonh measured again (the driver writes it to q2chk_muonh_r1)
# The other modes (the production) come with part 2b and are refused here.
# Before submitting (exit 2 at the first that fails, its reason in one line without a number or a path): the current
# folder is the root of $HOME/soap-cbs-q2, clean, with a full HEAD; uname -m is the cluster's (aarch64 for deltaai,
# x86_64 for anvil; SLURM_CLUSTER_NAME, set only inside a job, is checked by the job); $PROJECT/q2/select/ of the
# cluster's PROJECT (the table below) holds the content of every group of the mode; the table's Python runs; no
# variable the job refuses (its sec. 3-1: the lines below, the same as the job's) is in this shell's environment, which
# --export=ALL would pass on (revision 1: the job would stop only after waiting in the queue). DRY_RUN is this script's
# own and is not refused here.
# The sbatch line: the table's account, partition, GPU, CPUs and (DeltaAI) memory, --job-name, --time,
# [--dependency,] --comment="<HEAD> q2 <mode>", --export=ALL,Q2_MODE=<mode>,Q2_CLUSTER=<cluster>,SUBMIT_COMMIT=<HEAD>
# and --output=logs/%x-%j.out. DRY_RUN=1 prints the checks and that line and submits nothing; otherwise the line is
# printed, one line is read (echo yes | answers it), and only "yes" submits (logs/ is made first if it is missing) and
# prints sbatch's output.
set -uo pipefail
# --- the cluster table (spec 14-7 part 2a sec. 1; todo12_q2_job.sbatch holds the same PROJECT and Python) ---
DELTAAI_ACCOUNT=bjyc-dtai-gh
DELTAAI_PARTITION=ghx4
DELTAAI_GPUS=1
DELTAAI_CPUS=16
DELTAAI_MEM=100g
DELTAAI_PROJECT=/work/hdd/bjyc/ihasegawa
DELTAAI_PY=/projects/bjyc/ihasegawa/envs/soap/bin/python
DELTAAI_ARCH=aarch64
ANVIL_ACCOUNT=cis261753-ai
ANVIL_PARTITION=ai
ANVIL_GPUS=1
ANVIL_CPUS=12
ANVIL_MEM=
ANVIL_PROJECT=/anvil/projects/x-cis261753
ANVIL_PY=/anvil/projects/x-cis261753/envs/soap/bin/python
ANVIL_ARCH=x86_64
WANT_TREE=soap-cbs-q2
# --- end of the cluster table ---
JOB=experiments/exp03_track3_baseline/todo12_q2_job.sbatch
say() {
    echo "q2 submit: $*"
}
fail() {
    echo "q2 submit: ERROR: $*; nothing is submitted" >&2
    exit 2
}
CLUSTER=${1:-}
MODE=${2:-}
case "$CLUSTER" in
    deltaai) ACCOUNT=$DELTAAI_ACCOUNT PARTITION=$DELTAAI_PARTITION GPUS=$DELTAAI_GPUS CPUS=$DELTAAI_CPUS
             MEM=$DELTAAI_MEM PROJECT_DIR=$DELTAAI_PROJECT PY=$DELTAAI_PY ARCH=$DELTAAI_ARCH ;;
    anvil) ACCOUNT=$ANVIL_ACCOUNT PARTITION=$ANVIL_PARTITION GPUS=$ANVIL_GPUS CPUS=$ANVIL_CPUS MEM=$ANVIL_MEM
           PROJECT_DIR=$ANVIL_PROJECT PY=$ANVIL_PY ARCH=$ANVIL_ARCH ;;
    *) fail "the cluster is not deltaai or anvil" ;;
esac
DEP=
case "$MODE" in
    check) [ $# -eq 2 ] || fail "check takes no job id"
           NAME=q2-check
           TIME=03:00:00
           RUN_GROUPS=(q2chk_muonw q2chk_muon1 q2chk_muonh q2chk_muon2) ;;
    check2) [ $# -eq 3 ] || fail "check2 needs the job id of the check job"
            [[ $3 =~ ^[0-9]+$ ]] || fail "the job id of the check job is not digits only"
            DEP=$3
            NAME=q2-check2
            TIME=01:00:00
            RUN_GROUPS=(q2chk_muonh) ;;
    *) fail "the mode is not check or check2 (the modes of the production are not here yet)" ;;
esac
# 1. the tree
TOP=$(git rev-parse --show-toplevel 2> /dev/null) || fail "the current folder is not in a git repository"
WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)
[ -n "$WANT" ] && [ "$(pwd -P)" = "$WANT" ] && [ "$(cd "$TOP" && pwd -P)" = "$WANT" ] \
    || fail "the current folder is not the root of the clone for Q2 in HOME"
STATUS=$(git --no-optional-locks status --porcelain 2> /dev/null) || fail "git status fails"
[ -z "$STATUS" ] || fail "the working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || fail "git rev-parse HEAD fails"
[[ $HEAD =~ ^[0-9a-f]{40}$ ]] || fail "HEAD is not a full commit hash"
say "cluster $CLUSTER, mode $MODE"
say "tree: the root of \$HOME/$WANT_TREE, clean, HEAD $HEAD"
# 2. the cluster
GOT_ARCH=$(uname -m 2> /dev/null || true)
[ "$GOT_ARCH" = "$ARCH" ] || fail "uname -m is not the one of the cluster"
say "uname -m $GOT_ARCH: $CLUSTER"
# 3. the groups' content
for G in "${RUN_GROUPS[@]}"; do
    [ -f "$PROJECT_DIR/q2/select/$G.json" ] || fail "the content of a group of the mode is missing (the tool's status)"
done
say "the groups' content in \$PROJECT/q2/select: ${RUN_GROUPS[*]}"
# 4. the Python
[ -x "$PY" ] && "$PY" -c pass > /dev/null 2>&1 || fail "the Python of the cluster table does not run"
say "the Python of the cluster table runs: yes"
# 5. the variables the job refuses
# --- the variables a job refuses (spec 14-7 part 2a sec. 3-1; todo12_q2_job.sbatch holds the same lines) ---
REFUSED='^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|TRITON_|NVIDIA_TF32_OVERRIDE$|CUBLAS_WORKSPACE_CONFIG$'
REFUSED+='|PYTHONPATH$|PYTHONHOME$)'
# --- end of the variables a job refuses ---
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || fail "this shell has $(echo $LEFT), which the job refuses (--export=ALL passes it on); unset it"
say "the variables the job refuses: none in this shell"
ARGS=(--account="$ACCOUNT" --partition="$PARTITION" --gpus-per-node="$GPUS" --cpus-per-task="$CPUS")
[ -z "$MEM" ] || ARGS+=(--mem="$MEM")
ARGS+=(--job-name="$NAME" --time="$TIME")
[ -z "$DEP" ] || ARGS+=(--dependency="afterany:$DEP")
ARGS+=(--comment="$HEAD q2 $MODE" --export="ALL,Q2_MODE=$MODE,Q2_CLUSTER=$CLUSTER,SUBMIT_COMMIT=$HEAD"
       --output=logs/%x-%j.out "$JOB")
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: sbatch'; printf ' %q' "${ARGS[@]}"; echo
    echo "DRY_RUN: nothing was submitted"
    exit 0
fi
printf 'sbatch'; printf ' %q' "${ARGS[@]}"; echo
printf 'submit %s? type yes: ' "$NAME"
read -r ANSWER || ANSWER=
[ "$ANSWER" = yes ] || { echo "not submitted"; exit 0; }
[ -d logs ] || mkdir logs || fail "logs cannot be made"
sbatch "${ARGS[@]}"
