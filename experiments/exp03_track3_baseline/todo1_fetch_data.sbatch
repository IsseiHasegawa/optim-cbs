#!/bin/bash
#SBATCH --job-name=exp03-todo1-data
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp03 TODO1 (todo/todo1.md), spec 10-1 sec. 4: the Track 3 data into $PROJECT/data/track3/fineweb10B with
# third_party/modded_nanogpt/cached_fineweb10B.py (the val file and 20 train files of kjj0/fineweb10B-gpt2), then
# $PROJECT/data/track3/manifest.json (scripts/track3_data_manifest.py checks the 21 files and their headers).
# CPU-only work: a V100 slot is requested only because this allocation has no CPU partition (1 SU per hour, cap 0.75 SU).
# The script skips files that already exist, so a job cut off part way is simply submitted again; an existing
# manifest with other content is never replaced.
# Submit with experiments/exp03_track3_baseline/todo1_submit.sh data.
# DRY_RUN=1 SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo1_fetch_data.sbatch prints the checks
# and the commands without copying or downloading anything.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_data_manifest.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export HF_HOME=$PROJECT/.cache/huggingface  # as exp00
PY=$PROJECT/envs/soap/bin/python
DATA=$PROJECT/data/track3
SCRIPT=third_party/modded_nanogpt/cached_fineweb10B.py

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${SLURM_JOB_ID:-<jobid>} on $(hostname), commit $COMMIT"
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# spec 10-1 sec. 2: the third-party files must be the bytes of 4ea6b93.
sha256sum -c third_party/modded_nanogpt/SHA256SUMS || { echo "ERROR: third_party/modded_nanogpt differs from SHA256SUMS" >&2; exit 1; }
EXPECTED=$(awk -v f="$SCRIPT" '$2 == f { print $1 }' third_party/modded_nanogpt/SHA256SUMS)
[ -n "$EXPECTED" ] || { echo "ERROR: $SCRIPT is not in SHA256SUMS" >&2; exit 1; }
"$PY" -c 'import sys, huggingface_hub; print("python", sys.version.split()[0]); print("huggingface_hub", huggingface_hub.__version__)'

# The script saves next to itself, so it runs from $DATA. An existing copy is checked, never replaced.
if [ -e "$DATA/cached_fineweb10B.py" ]; then
    HAVE=$(sha256sum "$DATA/cached_fineweb10B.py" | cut -d' ' -f1)
    if [ "$HAVE" != "$EXPECTED" ]; then
        echo "ERROR: $DATA/cached_fineweb10B.py has sha256 $HAVE, $EXPECTED expected; it is not replaced" >&2
        exit 1
    fi
    echo "$DATA/cached_fineweb10B.py exists, sha256 OK"
elif [ -n "${DRY_RUN:-}" ]; then
    echo "DRY_RUN: copy: cp $SCRIPT $DATA/cached_fineweb10B.py"
else
    mkdir -p "$DATA"
    cp "$SCRIPT" "$DATA/cached_fineweb10B.py"
fi
FETCH=("$PY" "$DATA/cached_fineweb10B.py" 20)
REVISION=("$PY" -c 'import huggingface_hub; print(huggingface_hub.HfApi().dataset_info("kjj0/fineweb10B-gpt2").sha)')
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: fetch:'; printf ' %q' "${FETCH[@]}"; echo
    printf 'DRY_RUN: revision:'; printf ' %q' "${REVISION[@]}"; echo
    echo "DRY_RUN: manifest: $PY scripts/track3_data_manifest.py $DATA/fineweb10B --hf-revision <revision>"
    echo "DRY_RUN: nothing was copied or downloaded"
    exit 0
fi

code=0
"${FETCH[@]}" || code=$?
echo "fetch exit $code"
[ "$code" -eq 0 ] || exit "$code"
REV=$("${REVISION[@]}")
echo "hf revision kjj0/fineweb10B-gpt2 $REV"
code=0
"$PY" scripts/track3_data_manifest.py "$DATA/fineweb10B" --hf-revision "$REV" || code=$?
echo "manifest exit $code"
[ "$code" -ne 0 ] || echo "manifest sha256 $(sha256sum "$DATA/manifest.json" | cut -d' ' -f1)"
exit "$code"
