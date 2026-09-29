"""Check 3-A (2026-09-29): does the GPU node read the data that was recorded when the data set was made?

Computes the sha256 of train.bin and dev.bin (the two files train.py reads) and compares them with the sha256 values
that scripts/prepare_data.py wrote into manifest.json. Also records the sha256 of manifest.json itself (train.py
writes the same hash to the ledger as data_manifest_hash), the file sizes and the number of 1024-token sequences.
Standard library only; reads the files once, sequentially.

Run inside checks/check3_repro/verify_data.sbatch (on a GPU node). Writes JSON to --out.
Exit code 0 only if both files match the manifest.
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPLITS = ("train", "dev")  # the files train.py reads


def sha256_of(path, chunk=1 << 24):  # same rule as scripts/prepare_data.py
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=os.path.join(os.environ.get("PROJECT", "."), "data", "fineweb_edu_gpt2"))
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--out", required=True, help="JSON file to write")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    manifest_bytes = (data_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    splits = {}
    for s in SPLITS:
        path = data_dir / f"{s}.bin"
        t = time.time()
        digest = sha256_of(path)
        dt = time.time() - t
        size = path.stat().st_size
        want = (manifest.get("sha256") or {}).get(s)
        splits[s] = dict(path=str(path), bytes=size, n_seq=(size // 2 - 1) // args.seq_len, sha256=digest,
                         manifest_sha256=want, match=digest == want, seconds=round(dt, 1),
                         MBps=round(size / 1e6 / dt, 1) if dt > 0 else None)
        print(f"{s}.bin: {size:,} bytes, sha256 {digest} ({'matches' if digest == want else 'DOES NOT MATCH'} "
              f"the manifest), {dt:.1f} s", flush=True)
    result = dict(job=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname(),
                  time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), commit=git_commit(), data_dir=str(data_dir),
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), manifest_revision=manifest.get("revision"),
                  splits=splits, all_match=all(v["match"] for v in splits.values()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"written: {args.out}")
    sys.exit(0 if result["all_match"] else 1)


if __name__ == "__main__":
    main()
