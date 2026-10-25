#!/bin/bash
#SBATCH --job-name=exp03-todo2-data
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --no-requeue
# exp03 TODO2 (todo/todo2.md), spec 10-2 sec. 5.2: the Track 3 train data up to 103 files into
# $PROJECT/data/track3/fineweb10B with third_party/modded_nanogpt/cached_fineweb10B.py, then
# $PROJECT/data/track3/manifest_103.json (scripts/track3_data_manifest.py --train-files 103 checks the 104 files and
# their headers). The script skips the files that exist (its line 8), so the 21 files of TODO1 are not written again;
# manifest.json and manifest_meta.json of TODO1 are not touched.
# After the manifest: a WARNING (the job does not stop) if the Hugging Face revision differs from that of manifest.json
# (TODO1, 889765ea1f903759787add96995d81171b632d0c) or if a file of manifest.json has another SHA-256 now.
# CPU-only work: a V100 slot is requested only because this allocation has no CPU partition (1 SU per hour, cap 1 SU).
# A job cut off part way is simply submitted again; an existing manifest with other content is never replaced.
# Submit with experiments/exp03_track3_baseline/todo2_submit.sh data.
# DRY_RUN=1 SLURM_SUBMIT_DIR=$PWD bash experiments/exp03_track3_baseline/todo2_fetch_data.sbatch prints the checks
# and the commands without copying or downloading anything.
# logs/ is gitignored, so this log does not make the tree dirty.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f scripts/track3_data_manifest.py ] || { echo "submit from the repository root (~/soap-cbs)" >&2; exit 1; }
export HF_HOME=$PROJECT/.cache/huggingface  # as exp00
PY=$PROJECT/envs/soap/bin/python
DATA=$PROJECT/data/track3
SCRIPT=third_party/modded_nanogpt/cached_fineweb10B.py
TRAIN_FILES=103
OUT=$DATA/manifest_103.json

# Assigned first, so that a failing git stops the job (set -e) instead of passing the checks below.
COMMIT=$(git --no-optional-locks rev-parse HEAD)
echo "job ${SLURM_JOB_ID:-<jobid>} on $(hostname), commit $COMMIT"
STATUS=$(git --no-optional-locks status --porcelain)
if [ -n "$STATUS" ]; then
    echo "ERROR: working tree is not clean; refusing to run" >&2
    echo "$STATUS" >&2
    exit 1
fi
# spec 10-2 sec. 2: the third-party files must be the bytes of 4ea6b93.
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
FETCH=("$PY" "$DATA/cached_fineweb10B.py" "$TRAIN_FILES")
REVISION=("$PY" -c 'import huggingface_hub; print(huggingface_hub.HfApi().dataset_info("kjj0/fineweb10B-gpt2").sha)')
manifest_cmd() {  # manifest_cmd <revision>: sets MANIFEST
    MANIFEST=("$PY" scripts/track3_data_manifest.py "$DATA/fineweb10B" --hf-revision "$1" --train-files "$TRAIN_FILES"
              --out "$OUT")
}
# Compares the new manifest with TODO1's: the revision and each file of manifest.json. Prints warnings only.
AGAINST_TODO1_PY='
import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
if old["hf_revision"] != new["hf_revision"]:
    print("WARNING: hf revision", new["hf_revision"], "differs from that of manifest.json,", old["hf_revision"])
files = {f["name"]: f for f in new["files"]}
same = 0
for f in old["files"]:
    g = files.get(f["name"], {})
    if (g.get("sha256"), g.get("bytes")) != (f["sha256"], f["bytes"]):
        print("WARNING:", f["name"], "differs from manifest.json: sha256", f["sha256"], "there,", g.get("sha256"), "now")
    else:
        same += 1
print(same, "of the", len(old["files"]), "files of manifest.json have the same sha256 and bytes now")
'
if [ -n "${DRY_RUN:-}" ]; then
    printf 'DRY_RUN: fetch:'; printf ' %q' "${FETCH[@]}"; echo
    printf 'DRY_RUN: revision:'; printf ' %q' "${REVISION[@]}"; echo
    manifest_cmd "<revision>"
    printf 'DRY_RUN: manifest:'; printf ' %q' "${MANIFEST[@]}"; echo
    echo "DRY_RUN: compare: $OUT against $DATA/manifest.json (warnings only)"
    echo "DRY_RUN: nothing was copied or downloaded"
    exit 0
fi

code=0
"${FETCH[@]}" || code=$?
echo "fetch exit $code"
[ "$code" -eq 0 ] || exit "$code"
REV=$("${REVISION[@]}")
echo "hf revision kjj0/fineweb10B-gpt2 $REV"
manifest_cmd "$REV"
code=0
"${MANIFEST[@]}" || code=$?
echo "manifest exit $code"
[ "$code" -eq 0 ] || exit "$code"
echo "manifest sha256 $(sha256sum "$OUT" | cut -d' ' -f1)"
if [ -f "$DATA/manifest.json" ]; then
    "$PY" -c "$AGAINST_TODO1_PY" "$DATA/manifest.json" "$OUT" || echo "WARNING: the comparison with manifest.json failed"
else
    echo "WARNING: $DATA/manifest.json is missing; the files of TODO1 are not compared"
fi
exit 0
