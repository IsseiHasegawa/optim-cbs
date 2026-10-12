#!/bin/bash
#SBATCH --job-name=exp00-prepare-data-7B
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# spec 0-1 sec. 6. CPU-only work (download + tokenization). A V100 slot is requested only because this
# allocation has no CPU partition; V100 is charged 1 SU per hour (H100 would be 2).
# logs/ is gitignored: a log file in the repository root would make script_git_commit "-dirty".
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME=$PROJECT/.cache/huggingface
export TIKTOKEN_CACHE_DIR=$PROJECT/.cache/tiktoken

PYTHON=$PROJECT/envs/soap/bin/python
OUT_DIR=$PROJECT/data/fineweb_edu_gpt2_7B

$PYTHON - <<'PY'
import sys
import datasets, fsspec, huggingface_hub, numpy, pyarrow, tiktoken
print("python", sys.version.split()[0])
for m in (datasets, huggingface_hub, pyarrow, fsspec, tiktoken, numpy):
    print(m.__name__, m.__version__)
PY
echo "git HEAD $(git rev-parse HEAD)"

# The manifest must point at a clean commit (spec 0-1 sec. 7.7: no "-dirty").
if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    git status --porcelain >&2
    exit 1
fi

# Never overwrite an earlier data set (the old $PROJECT/data/fineweb_edu_gpt2 is not touched either).
if [ -e "$OUT_DIR" ]; then
    echo "ERROR: $OUT_DIR already exists; refusing to overwrite" >&2
    exit 1
fi

$PYTHON scripts/prepare_data.py --out-dir "$OUT_DIR" --train-tokens 7.0e9 \
    --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9

# spec 0-1 sec. 7 criterion 8: the old train.bin (5,500,000,114 tokens) must be a byte prefix of the new
# one. Logged only: the exit code stays 0 either way, because it is what tells whether the process
# itself ended normally (criterion 9).
EXPECTED_SHA256=124c623a96afbbb6b741d7886dd89aa639641689fd3b5aec45049f103f25f539
PREFIX_SHA256=$(head -c 11000000228 "$OUT_DIR/train.bin" | sha256sum | cut -d' ' -f1) || PREFIX_SHA256="error"
echo "train.bin first 11000000228 bytes sha256: $PREFIX_SHA256"
echo "expected (old train.bin) sha256:          $EXPECTED_SHA256"
if [ "$PREFIX_SHA256" = "$EXPECTED_SHA256" ]; then
    echo "criterion 8: MATCH"
else
    echo "criterion 8: MISMATCH"
fi
