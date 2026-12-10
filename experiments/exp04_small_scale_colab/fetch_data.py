"""The Track 3 data for exp04 TODO1, at a fixed Hugging Face revision (spec 17-1 sec. 4; todo1.md step 0.5-0.6).
Standard library and huggingface_hub.

    python fetch_data.py [--data /content/track3data/fineweb10B]

Downloads fineweb_val_000000.bin and fineweb_train_000001.bin .. 000020.bin of kjj0/fineweb10B-gpt2 at revision
889765ea1f903759787add96995d81171b632d0c into --data (outside the repository; a file already there is skipped), runs
scripts/track3_data_manifest.py on it, and compares the SHA-256 of <data>/../manifest.json with that of exp03. Exit 0
only if they are equal. third_party/modded_nanogpt/cached_fineweb10B.py is not used: it names no revision and saves
inside the repository.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp04_common as K  # noqa: E402

MANIFEST_TOOL = K.REPO / "scripts" / "track3_data_manifest.py"


def fetch(data):
    from huggingface_hub import hf_hub_download
    got = []
    for name in K.DATA_FILES:
        if (data / name).exists():
            continue
        hf_hub_download(repo_id=K.HF_REPO, filename=name, repo_type="dataset", revision=K.REVISION,
                        local_dir=str(data))
        got.append(name)
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=None)
    args = ap.parse_args(argv)
    data = Path(args.data) if args.data else K.default_data()
    if K.inside(data, K.REPO):
        print(f"ERROR: --data {data} is inside the repository {K.REPO}; the data must be outside it", file=sys.stderr)
        return 1
    data.mkdir(parents=True, exist_ok=True)
    got = fetch(data)
    print(f"downloaded {len(got)} files, {len(K.DATA_FILES) - len(got)} were already in {data} "
          f"(revision {K.REVISION})")
    res = subprocess.run([sys.executable, str(MANIFEST_TOOL), str(data), "--hf-revision", K.REVISION],
                         capture_output=True, text=True, check=False)
    print((res.stdout + res.stderr).strip())
    manifest = K.manifest_of(data)
    have = K.sha256_file(manifest) if manifest.exists() else None
    want = K.expected_manifest()
    if res.returncode == 0 and have == want:
        print(f"manifest {manifest} sha256 {have}: the same as exp03")
        return 0
    print(f"ERROR: manifest sha256 {have}, {want} expected (exp03); manifest tool exit "
          f"{res.returncode}", file=sys.stderr)
    print("A file may have been cut off during the download: delete the file named above (or, if none is named, the "
          f"files of the last download), and {manifest} and {manifest.with_name('manifest_meta.json')} if they exist, "
          "then run this again. The data are not used until the sha256 matches.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
