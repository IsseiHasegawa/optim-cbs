#!/bin/bash
#SBATCH --partition=ai
#SBATCH --account=cis261753-ai
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
export JOB_T0=$(date +%s)
# exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3"), spec 14-6 sec. 5: the outer job. It checks, then
# runs scripts/track3_cmp_t12s33_driver.py, which runs the job's runs one after another with todo12_s33_anvil_run.sh.
# JOB_T0 above is the start of the 47.5 hours of the time rule (sec. 8-9).
# todo12_s33_anvil_submit.sh gives --job-name (t12s33-<label>, t12s33-<label>r<n> for a resume, t12s33-check),
# --time (48:00:00; 01:00:00 for the check job), --comment="<HEAD> t12s33 <label>" and --export=ALL,T12S33_MODE=
# <all|resume|check>,T12S33_LABEL=<w1..h3|check>,T12S33_RESUME_N=<0|n>,SUBMIT_COMMIT=<HEAD>.
# Refused before the driver starts (exit 2): TORCHDYNAMO_*, TORCH_COMPILE_*, TORCHINDUCTOR_*, NVIDIA_TF32_OVERRIDE,
# WANDB_MODE, PYTHONPATH, T12_*, CMP_*, SWEEP_*, PROBE_*, RETRY_OF, CAP_MIN, CUBLAS_WORKSPACE_CONFIG or DRY_RUN in the
# job's environment; inputs out of form; a job name other than that of the inputs; a tree that is not
# $HOME/soap-cbs-t12s33, not clean or not at SUBMIT_COMMIT; the 27 files of revision 7 (7) changed since c3e6025, the 4
# frozen files of stage 3-1 since 53afcca, or the files of spec 14-6 sec. 0 since the first submission's commit
# (track3_cmp_t12s33_plan.py frozen-check, which reads sacct); SLURM_CLUSTER_NAME not anvil; $PROJECT not Anvil's.
# The USR1 of --signal (300 s before the limit) is passed on to the driver, which passes it on to the copy that runs.
# The check job (sec. 12) also starts a child that sends this shell a USR1 90 s after the ledger of its second run says
# running (nothing after 40 minutes without it).
# This job's output (logs/<job name>-<job id>.out) gets the lines of the checks below and the driver's start and end
# lines only (sec. 9-8); still, the production jobs' output is not opened until the 3-3 jobs have left the queue
# (todo12.md 866, spec 14-6 sec. 19): status of scripts/track3_cmp_t12s33.py is what is looked at.
set -uo pipefail
ANVIL_PROJECT=/anvil/projects/x-cis261753
say() {
    echo "t12s33 job: $*"
}
stop() {
    echo "t12s33 job: ERROR: $*; the driver is not started"
    exit 2
}
# 2. variables that would change what a run does, or that the driver gives each run itself
REFUSED='^(TORCHDYNAMO_|TORCH_COMPILE_|TORCHINDUCTOR_|NVIDIA_TF32_OVERRIDE$|WANDB_MODE$|PYTHONPATH$'
REFUSED+='|T12_|CMP_|SWEEP_|PROBE_|RETRY_OF$|CAP_MIN$|CUBLAS_WORKSPACE_CONFIG$|DRY_RUN$)'
LEFT=$(compgen -e | grep -E "$REFUSED" || true)
[ -z "$LEFT" ] || stop "the job's environment has $(echo $LEFT) (spec 14-6 sec. 5)"
# 3. the inputs, the tree, the frozen files, the cluster
cd "${SLURM_SUBMIT_DIR:-/nonexistent}" 2> /dev/null || stop "SLURM_SUBMIT_DIR cannot be entered"
MODE=${T12S33_MODE:-}
LABEL=${T12S33_LABEL:-}
N=${T12S33_RESUME_N:-}
COMMIT=${SUBMIT_COMMIT:-}
case "$MODE" in
    all) [[ $LABEL =~ ^[wh][123]$ ]] && [ "$N" = 0 ] || stop "T12S33_LABEL or T12S33_RESUME_N out of form for all"
         WANT_NAME=t12s33-$LABEL ;;
    resume) [[ $LABEL =~ ^[wh][123]$ ]] && [[ $N =~ ^[1-9][0-9]?$ ]] \
                || stop "T12S33_LABEL or T12S33_RESUME_N out of form for resume"
            WANT_NAME=t12s33-${LABEL}r$N ;;
    check) [ "$LABEL" = check ] && [ "$N" = 0 ] || stop "T12S33_LABEL or T12S33_RESUME_N out of form for check"
           WANT_NAME=t12s33-check ;;
    *) stop "T12S33_MODE is not all, resume or check" ;;
esac
[[ $COMMIT =~ ^[0-9a-f]{40}$ ]] || stop "SUBMIT_COMMIT is not a 40-digit commit"
[ "${SLURM_JOB_NAME:-}" = "$WANT_NAME" ] || stop "the job name is not $WANT_NAME"
TOP=$(git rev-parse --show-toplevel 2> /dev/null) || stop "not inside a git repository"
WANT=$(cd "$HOME/soap-cbs-t12s33" 2> /dev/null && pwd -P || true)
[ -n "$WANT" ] && [ "$(cd "$TOP" && pwd -P)" = "$WANT" ] || stop "the repository is not \$HOME/soap-cbs-t12s33"
STATUS=$(git --no-optional-locks status --porcelain 2> /dev/null) || stop "git status failed"
[ -z "$STATUS" ] || stop "the working tree is not clean"
HEAD=$(git --no-optional-locks rev-parse HEAD 2> /dev/null) || stop "git rev-parse HEAD failed"
[ "$HEAD" = "$COMMIT" ] || stop "HEAD is not SUBMIT_COMMIT (the tree moved after the submission)"
[ "${SLURM_CLUSTER_NAME:-}" = anvil ] || stop "SLURM_CLUSTER_NAME is not anvil"
[ "${PROJECT:-}" = "$ANVIL_PROJECT" ] || stop "PROJECT is not $ANVIL_PROJECT"
PY=$PROJECT/envs/soap/bin/python
FROZEN=$("$PY" scripts/track3_cmp_t12s33_plan.py frozen-check 2>&1)
FCODE=$?
printf '%s\n' "$FROZEN" | sed 's/^/t12s33 job: /'
[ "$FCODE" -eq 0 ] || stop "frozen-check exit $FCODE"
say "checks passed: mode $MODE, label $LABEL, resume $N, HEAD = SUBMIT_COMMIT, cluster anvil"
# 4. the driver, in the background; 5. a USR1 is passed on to it
GOT=0
"$PY" scripts/track3_cmp_t12s33_driver.py &
DRIVER_PID=$!
trap 'GOT=1; kill -USR1 "$DRIVER_PID" 2> /dev/null || true' USR1
if [ "$MODE" = check ]; then  # sec. 12: the check of USR1 on the second run
    (
        for _ in $(seq 240); do
            for L in "$PROJECT"/ledger/runs_t12s33_check/exp03-step6-muoncmp-s3_chk_muonh_*_j"${SLURM_JOB_ID}".json; do
                if [ -f "$L" ] && grep -q '"status": "running"' "$L"; then
                    sleep 90
                    kill -USR1 $$
                    exit 0
                fi
            done
            sleep 10
        done
    ) &
fi
code=0
wait "$DRIVER_PID" || code=$?
while [ "$GOT" = 1 ]; do  # a USR1 ended the wait; this one returns the driver's own exit code (sec. 20-2, SF1)
    GOT=0
    code=0
    wait "$DRIVER_PID" || code=$?
done
# 6.
exit "$code"
