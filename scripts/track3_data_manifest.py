"""Manifest of the Track 3 data (spec 10-1 sec. 4; exp03 TODO1; --train-files and --out: spec 10-2 sec. 5.1).
Standard library only.

    python scripts/track3_data_manifest.py $PROJECT/data/track3/fineweb10B --hf-revision <sha>
    python scripts/track3_data_manifest.py $PROJECT/data/track3/fineweb10B --hf-revision <sha> --train-files 103 \
        --out $PROJECT/data/track3/manifest_103.json

Reads the .bin files directly under the directory (not the .cache/ that hf_hub_download writes), checks the
acceptance conditions of spec 10-1 sec. 4 and writes <directory>/../manifest.json: per file its name, bytes, SHA-256
and header (magic, version, tokens), and the Hugging Face revision. The manifest holds no time, so the same data give
the same bytes; the time goes to manifest_meta.json. The SHA-256 of manifest.json is the ledger's data_manifest_hash.
Exit 1 if a condition fails (nothing is written then) or if a manifest with other content exists (it is not
replaced); exit 0 if the same manifest already exists.
--train-files N expects fineweb_val_000000.bin and fineweb_train_000001.bin .. fineweb_train_<N>.bin (20 by default,
as TODO1); --out writes the manifest there instead, and its meta next to it with .json replaced by _meta.json. Without
the two the behaviour is that of TODO1.
"""
import argparse
import datetime
import hashlib
import json
import struct
import sys
from pathlib import Path

HF_REPO = "kjj0/fineweb10B-gpt2"
MAGIC, VERSION = 20240520, 1
HEADER_BYTES = 256 * 4  # int32 x 256, as _load_data_shard of the Track 3 code
DEFAULT_TRAIN_FILES = 20


def expected_files(train_files):
    return ["fineweb_val_000000.bin"] + [f"fineweb_train_{i:06d}.bin" for i in range(1, train_files + 1)]


EXPECTED = expected_files(DEFAULT_TRAIN_FILES)
MIN_VAL_TOKENS = 20 * 524288  # val_tokens of both codes


def file_entry(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        head = f.read(HEADER_BYTES)
        h.update(head)
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    magic, version, tokens = struct.unpack("<3i", head[:12]) if len(head) >= 12 else (None, None, None)
    return dict(name=path.name, bytes=path.stat().st_size, sha256=h.hexdigest(), magic=magic, version=version,
                tokens=tokens)


def problems(entries, expected=EXPECTED):
    """The acceptance conditions of spec 10-1 sec. 4 that fail (an empty list if all hold)."""
    out = []
    names = [e["name"] for e in entries]
    if sorted(names) != sorted(expected):
        missing = sorted(set(expected) - set(names))
        extra = sorted(set(names) - set(expected))
        out.append(f"the .bin files are not exactly the {len(expected)} expected: missing {missing}, unexpected {extra}")
    for e in entries:
        if e["magic"] != MAGIC or e["version"] != VERSION:
            out.append(f"{e['name']}: magic {e['magic']}, version {e['version']} ({MAGIC}, {VERSION} expected)")
        elif e["bytes"] != HEADER_BYTES + 2 * e["tokens"]:
            out.append(f"{e['name']}: {e['bytes']} bytes, 1024 + 2 x {e['tokens']} tokens expected")
    val = [e for e in entries if e["name"] == expected[0]]
    if val and val[0]["tokens"] is not None and val[0]["tokens"] < MIN_VAL_TOKENS:
        out.append(f"{expected[0]}: {val[0]['tokens']} tokens, at least {MIN_VAL_TOKENS} needed")
    return out


def manifest_text(entries, revision):
    return json.dumps(dict(hf_repo=HF_REPO, hf_revision=revision, files=sorted(entries, key=lambda e: e["name"])),
                      sort_keys=True, indent=1) + "\n"


def build(data_dir, revision, expected=EXPECTED):
    """(manifest text, problems) for the .bin files directly under data_dir."""
    entries = [file_entry(p) for p in sorted(Path(data_dir).glob("*.bin")) if p.is_file()]
    return manifest_text(entries, revision), problems(entries, expected)


def meta_path(path):
    path = Path(path)
    return path.with_name(path.name[:-len(".json")] + "_meta.json" if path.name.endswith(".json")
                          else path.name + "_meta.json")


def write(data_dir, revision, now=None, train_files=DEFAULT_TRAIN_FILES, out=None):
    """Check, then write manifest.json and manifest_meta.json next to data_dir (or out and its _meta.json). Returns
    (exit code, message)."""
    data_dir = Path(data_dir)
    text, bad = build(data_dir, revision, expected_files(train_files))
    if bad:
        return 1, "acceptance failed; no manifest written:\n  " + "\n  ".join(bad)
    path = data_dir.parent / "manifest.json" if out is None else Path(out)
    meta = meta_path(path)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if path.exists():
        if path.read_text() != text:
            return 1, f"{path} exists with other content; it is not replaced"
        return 0, f"{path} exists with the same content; sha256 {digest}"
    if meta.exists():
        return 1, f"{meta} exists without {path.name}; nothing is replaced"
    with open(path, "x") as f:
        f.write(text)
    created = now or datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    with open(meta, "x") as f:
        f.write(json.dumps(dict(created_at=created, manifest_sha256=digest, data_dir=str(data_dir)),
                           sort_keys=True, indent=1) + "\n")
    return 0, f"wrote {path}; sha256 {digest}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data_dir")
    ap.add_argument("--hf-revision", required=True)
    ap.add_argument("--train-files", type=int, default=DEFAULT_TRAIN_FILES)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if not args.hf_revision.strip():
        print("ERROR: --hf-revision is empty", file=sys.stderr)
        return 1
    if args.train_files < 1:
        print(f"ERROR: --train-files must be at least 1, not {args.train_files}", file=sys.stderr)
        return 1
    code, message = write(args.data_dir, args.hf_revision, train_files=args.train_files, out=args.out)
    print(message if code == 0 else f"ERROR: {message}", file=sys.stdout if code == 0 else sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
