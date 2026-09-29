#!/bin/bash
#SBATCH --job-name=chk1-diag-signal
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH --time=00:03:00
#SBATCH --output=logs/%x-%j.out
# Diagnostic for check 1-C (2026-09-29). In job 47259563 (timeout_seg1.sbatch) Slurm stopped the job at its
# time limit, but train.py wrote no ledger record, and the job ended at the moment of the time-limit message
# although KillWait is 400 s. This job keeps the structure of timeout_seg1.sbatch (bash with set -euo pipefail
# starts python as a child, no trap) but runs checks/check1_slurm/diag_signal.py instead of train.py: python
# logs one line per second with its parent pid, logs when SIGTERM arrives, and after SIGTERM keeps running for
# 120 s (like a run that needs time to write its record). No GPU work; a GPU is requested only because the
# partition requires one (H100, the same node type as job 47259563).
# How the python log will be read (fixed before the job):
#   no "SIGTERM received" line                          -> cause 1: python never got SIGTERM
#   "SIGTERM received", last line < 10 s after it        -> cause 2: python got SIGTERM, then was killed soon
#   "SIGTERM received", lines go on >= 60 s after it     -> neither: a child can use the KillWait grace, and the
#                                                          missing record has another cause inside train.py
#   "(parent changed ...)" on a tick line                -> bash had already ended at that time
#   The line "bash: python exited ..." in the Slurm log appears only if bash was alive when python ended.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/train.py ] || { echo "submit from the repository root (~/soap-cbs)"; exit 1; }
LOG=$PROJECT/checks/check1_slurm/diag/diag_signal_${SLURM_JOB_ID}.log
mkdir -p "$(dirname "$LOG")"
echo "bash pid $$ on $(hostname), job $SLURM_JOB_ID, $(date -Is), commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"
rc=0
$PROJECT/envs/soap/bin/python checks/check1_slurm/diag_signal.py --log "$LOG" --after-term 120 || rc=$?
echo "bash: python exited with code $rc at $(date -Is)"
