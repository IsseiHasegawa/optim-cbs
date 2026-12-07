#!/bin/bash
# --- expected values (spec 16-4 sec. 12) ---
# Only these values are used for the checks; the tests rewrite only this block.
ANVIL_PROJECT=/anvil/projects/x-cis261753
WANT_CLUSTER=anvil
WANT_TREE=soap-cbs-figc
# --- end of expected values ---
# exp03 TODO14 (Figure C, todo/todo14.md sec. 11), spec 16-4 sec. 12: the one way into the submission tool
# scripts/track3_figc_submit.py on an Anvil login node, from the root of ~/soap-cbs-figc:
#   [DRY_RUN=1] bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh <command> [arguments]
# <command> is one of the tool's (inputs, stage, plan-status, next, settle, remove, release, submit, record-cancel,
# record-recover, record-orphan, record-noledger); DRY_RUN=1 goes with submit only and adds --dry-run.
# Refused (exit 2, nothing run): DRY_RUN with another command; --now, --now=..., --dry-run or --dry-run=... among the
# user's arguments (--now is the tests' clock and would put a false time in the records; --dry-run comes from DRY_RUN=1;
# spec 16-4 revision 1); scontrol's ClusterName is not anvil; the current folder
# is not the root of $HOME/soap-cbs-figc, or not clean, or HEAD is not in origin/main; PROJECT is not ANVIL_PROJECT or
# has no envs/soap/bin/python; this shell has a variable the job refuses or would read through --export=ALL
# (SWEEP_*, MUONH_*, PROBE_*, CMP_*, S3_*, DCHECK_*, FIGC_*, CUBLAS_WORKSPACE_CONFIG, TORCHINDUCTOR_*, TORCHDYNAMO_*,
# TORCH_COMPILE_*, TRITON_CACHE_DIR, PYTHONPATH, SUBMIT_COMMIT, WANDB_MODE); the folder of the job script's
# "#SBATCH --output=" does not exist.
# The paths are given here, not held by the tool: --root $PROJECT/runs/exp03/figc and --ledger-dir
# $PROJECT/ledger/runs always, --data $PROJECT/data/track3/fineweb10B for submit, next, stage, plan-status, settle and
# remove, --canon (stage 3's canonical record in this repository) for inputs; the user's arguments follow. The tool's
# submit runs only with FIGC_SUBMIT_WRAPPER_SHA256 = the SHA-256 of this file (E15), which only this script sets.
set -euo pipefail
JOB_SCRIPT=experiments/exp03_track3_baseline/todo14_anvil_run.sbatch
CANON=experiments/exp03_track3_baseline/results/todo9_s3_canon_sha256.txt
say() {
    echo "figc submit wrapper: $*"
}
fail() {
    echo "figc submit wrapper: ERROR: $*; nothing is run" >&2
    exit 2
}
[ $# -ge 1 ] || fail "usage: todo14_anvil_submit.sh <command> [arguments]"
CMD=$1
shift
case "$CMD" in
    submit | next | stage | plan-status | settle | remove) DATA=1 ;;
    inputs | release | record-cancel | record-recover | record-orphan | record-noledger) DATA= ;;
    *) fail "unknown command '$CMD'" ;;
esac
DRY=
if [ -n "${DRY_RUN:-}" ]; then
    [ "$CMD" = submit ] || fail "DRY_RUN goes with submit only, not with $CMD"
    DRY=1
fi
for ARG in ${1+"$@"}; do
    case "$ARG" in
        --now | --now=* | --dry-run | --dry-run=*)
            fail "the argument $ARG is not given by hand (--now is for the tests; --dry-run comes from DRY_RUN=1)" ;;
    esac
done

# 1. the cluster
CONFIG=$(scontrol show config 2> /dev/null) || fail "scontrol show config fails"
CLUSTER=$(printf '%s\n' "$CONFIG" | awk '$1 == "ClusterName" && $2 == "=" { print $3 }')
[ "$CLUSTER" = "$WANT_CLUSTER" ] || fail "scontrol's ClusterName is '$CLUSTER', not $WANT_CLUSTER"
# 2. the tree
TOP=$(git rev-parse --show-toplevel 2> /dev/null) || fail "the current folder is not in a git repository"
WANT=$(cd "$HOME/$WANT_TREE" 2> /dev/null && pwd -P || true)
[ -n "$WANT" ] && [ "$(pwd -P)" = "$WANT" ] && [ "$(cd "$TOP" && pwd -P)" = "$WANT" ] \
    || fail "the current folder is not the root of \$HOME/$WANT_TREE"
STATUS=$(git --no-optional-locks status --porcelain 2> /dev/null) || fail "git status fails"
[ -z "$STATUS" ] || fail "the working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || fail "git rev-parse HEAD fails"
git --no-optional-locks merge-base --is-ancestor "$HEAD" origin/main 2> /dev/null \
    || fail "HEAD $HEAD is not in origin/main (only reviewed and merged code submits)"
# 3. $PROJECT
[ "${PROJECT:-}" = "$ANVIL_PROJECT" ] || fail "PROJECT is '${PROJECT:-}', not $ANVIL_PROJECT"
PY=$PROJECT/envs/soap/bin/python
[ -x "$PY" ] || fail "$PY is not there"
# 4. the variables of this shell that the job refuses or would read through --export=ALL
REFUSED='^(SWEEP_|MUONH_|PROBE_|CMP_|S3_|DCHECK_|FIGC_|CUBLAS_WORKSPACE_CONFIG$|TORCHINDUCTOR_|TORCHDYNAMO_'
REFUSED+='|TORCH_COMPILE_|TRITON_CACHE_DIR$|PYTHONPATH$|SUBMIT_COMMIT$|WANDB_MODE$)'
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || fail "this shell has $(echo $LEFT); unset it"
# 5. the folder of the job's Slurm output (spec 16-3's job script, its "#SBATCH --output=" line)
OUT=$(sed -n 's/^#SBATCH --output=//p' "$JOB_SCRIPT")
[ -n "$OUT" ] && [ "$(printf '%s\n' "$OUT" | wc -l)" -eq 1 ] || fail "$JOB_SCRIPT has no single #SBATCH --output= line"
[ -d "$(dirname "$OUT")" ] || fail "the folder $(dirname "$OUT") of the job's output ($OUT) does not exist; make it"
say "cluster $CLUSTER, tree \$HOME/$WANT_TREE clean at HEAD $HEAD (in origin/main), PROJECT $PROJECT"

ARGS=(--root "$PROJECT/runs/exp03/figc" --ledger-dir "$PROJECT/ledger/runs")
[ -z "$DATA" ] || ARGS+=(--data "$PROJECT/data/track3/fineweb10B")
[ "$CMD" != inputs ] || ARGS+=(--canon "$CANON")
[ -z "$DRY" ] || ARGS+=(--dry-run)
# sha256sum on Anvil; shasum where there is none (the Mac's tests)
SELF_SHA=$( (sha256sum "${BASH_SOURCE[0]}" 2> /dev/null || shasum -a 256 "${BASH_SOURCE[0]}") | cut -d' ' -f1)
[[ $SELF_SHA =~ ^[0-9a-f]{64}$ ]] || fail "the SHA-256 of this script cannot be computed"
exec env -u PYTHONPATH FIGC_SUBMIT_WRAPPER_SHA256="$SELF_SHA" "$PY" -B scripts/track3_figc_submit.py "$CMD" \
    "${ARGS[@]}" ${1+"$@"}
