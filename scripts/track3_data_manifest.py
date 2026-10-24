"""Manifest of the Track 3 data (spec 10-1 sec. 4; exp03 TODO1). Standard library only.

    python scripts/track3_data_manifest.py $PROJECT/data/track3/fineweb10B --hf-revision <sha>

Reads the .bin files directly under the directory (not the .cache/ that hf_hub_download writes), checks the
acceptance conditions of spec 10-1 sec. 4 and writes <directory>/../manifest.json: per file its name, bytes, SHA-256
and header (magic, version, tokens), and the Hugging Face revision. The manifest holds no time, so the same data give
the same bytes; the time goes to manifest_meta.json. The SHA-256 of manifest.json is the ledger's data_manifest_hash.
Exit 1 if a condition fails (nothing is written then) or if a manifest with other content exists (it is not
replaced); exit 0 if the same manifest already exists.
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
EXPECTED = ["fineweb_val_000000.bin"] + [f"fineweb_train_{i:06d}.bin" for i in range(1, 21)]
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


def problems(entries):
    """The acceptance conditions of spec 10-1 sec. 4 that fail (an empty list if all hold)."""
    out = []
    names = [e["name"] for e in entries]
    if sorted(names) != sorted(EXPECTED):
        missing = sorted(set(EXPECTED) - set(names))
        extra = sorted(set(names) - set(EXPECTED))
        out.append(f"the .bin files are not exactly the 21 expected: missing {missing}, unexpected {extra}")
    for e in entries:
        if e["magic"] != MAGIC or e["version"] != VERSION:
            out.append(f"{e['name']}: magic {e['magic']}, version {e['version']} ({MAGIC}, {VERSION} expected)")
        elif e["bytes"] != HEADER_BYTES + 2 * e["tokens"]:
            out.append(f"{e['name']}: {e['bytes']} bytes, 1024 + 2 x {e['tokens']} tokens expected")
    val = [e for e in entries if e["name"] == EXPECTED[0]]
    if val and val[0]["tokens"] is not None and val[0]["tokens"] < MIN_VAL_TOKENS:
        out.append(f"{EXPECTED[0]}: {val[0]['tokens']} tokens, at least {MIN_VAL_TOKENS} needed")
    return out


def manifest_text(entries, revision):
    return json.dumps(dict(hf_repo=HF_REPO, hf_revision=revision, files=sorted(entries, key=lambda e: e["name"])),
                      sort_keys=True, indent=1) + "\n"


def build(data_dir, revision):
    """(manifest text, problems) for the .bin files directly under data_dir."""
    entries = [file_entry(p) for p in sorted(Path(data_dir).glob("*.bin")) if p.is_file()]
    return manifest_text(entries, revision), problems(entries)


def write(data_dir, revision, now=None):
    """Check, then write manifest.json and manifest_meta.json next to data_dir. Returns (exit code, message)."""
    data_dir = Path(data_dir)
    text, bad = build(data_dir, revision)
    if bad:
        return 1, "acceptance failed; no manifest written:\n  " + "\n  ".join(bad)
    path, meta = data_dir.parent / "manifest.json", data_dir.parent / "manifest_meta.json"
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
    args = ap.parse_args(argv)
    if not args.hf_revision.strip():
        print("ERROR: --hf-revision is empty", file=sys.stderr)
        return 1
    code, message = write(args.data_dir, args.hf_revision)
    print(message if code == 0 else f"ERROR: {message}", file=sys.stdout if code == 0 else sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
