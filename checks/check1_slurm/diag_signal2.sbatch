#!/bin/bash
#SBATCH --job-name=chk1-diag-signal2
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:03:00
#SBATCH --output=logs/%x-%j.out
# Second diagnostic for check 1-C (2026-09-29). Question: at the Slurm time limit, does Python get SIGTERM, and
# is the KillWait grace (400 s) used, when bash does NOT end on SIGTERM?
# Background: in jobs 47259563 and 47260249 the batch step (bash) ended by signal 15 (sacct ExitCode 0:15) and
# Python was stopped in the same second without logging a SIGTERM (1-s ticks). Likely explanation, not yet
# confirmed: bash dies on SIGTERM, the batch step ends, and Slurm kills the remaining processes at once.
# The one change from diag_signal.sbatch: bash stays alive until Python has ended (Python runs in the
# background, bash traps the signals, logs them and keeps waiting). Measurement only: Python ticks every 0.1 s
# (diag_signal2.py) and both bash and Python log every signal they receive to the same log file.
# How the log will be read (fixed before the job):
#   R1 Python logs "SIGTERM received" and keeps ticking >= 60 s after it
#      -> Python gets SIGTERM; the grace is usable when bash waits; the cause in 1-C was bash ending first
#   R2 bash logs SIGTERM, Python logs none, Python keeps ticking >= 60 s after bash's SIGTERM
#      -> SIGTERM reaches bash only; the grace is usable when bash waits; the cause in 1-C was bash ending first
#   R3 Python's last tick is < 1 s after the first SIGTERM line (of bash or Python)
#      -> Python is killed at once even though bash waits: another cause (then ask PSC)
# Also recorded: SIGCONT lines (Python only), the time between bash's and Python's SIGTERM, and sacct for the job and its steps.
# Longest possible run: 3 min + KillWait 400 s (about 10 min, about 0.35 SU on an H100).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
LOG=$PROJECT/checks/check1_slurm/diag/diag_signal2_${SLURM_JOB_ID}.log
mkdir -p "$(dirname "$LOG")"
blog() { echo "$(date +%Y-%m-%dT%H:%M:%S.%3N) bash pid=$$ $*" | tee -a "$LOG"; }
# bash does not trap SIGCONT: tested locally (bash 5.2), when SIGCONT and SIGTERM arrive together during 'wait',
# bash runs only one of the two traps. Python logs SIGCONT instead.
for SIG in TERM INT HUP USR1 USR2; do
  trap "blog 'SIG$SIG received'" $SIG
done
blog "start (job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown))"
$PROJECT/envs/soap/bin/python checks/check1_slurm/diag_signal2.py --log "$LOG" --interval 0.1 --after-term 120 &
PY_PID=$!
blog "python started, pid $PY_PID"
# 'wait' returns early (status > 128) when a trapped signal arrives; keep waiting until Python has ended.
rc=
while :; do
  if wait "$PY_PID"; then rc=0; else rc=$?; fi
  kill -0 "$PY_PID" 2>/dev/null || break
done
blog "python exited with code $rc"
