"""exp07 Figure B's probe sequences (design newexp_figB_design_v3_2026-12-22.md sec. 4.4; the part 4 request of
2026-12-22, sec. 2.1). Standard library only, so todo1_run.py (no torch) makes and checks probe_seqs.json with the same
code that figb_estimate.py reads it with.

The file is reserved_files.json's first reserved name (fineweb_train_000018.bin); its SHA-256 must be the json's.
Sequence n is the file's tokens [seq_len n, seq_len n + seq_len + 1): the inputs the first seq_len, the targets the
last seq_len (#37's shift); the file holds floor((N_tok - 1) / seq_len) of them (N_tok from the header). The key of n is
the hex SHA-256 of the UTF-8 string "exp07-figB-probe:<file SHA-256>:<n>"; the sequences sorted by key, the first n
of them, are the fixed order (the blocks, the microbatches and the halves A and B are taken in it).
"""
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("exp07_common", "exp07_common")

PROBE_N = 8192  # design B v3 sec. 3.1: 8,192 sequences
SEQ_LEN = 1024
RULE = "exp07-figB-probe:<file_sha256>:<n>"
KEYS = ("file", "file_sha256", "file_tokens", "seq_len", "n_seqs_in_file", "rule", "n", "seqs")
HEADER_INTS = 256  # #37's shard header: 256 int32 (magic, version, tokens, ...)
MAGIC, VERSION = 20240520, 1


class ProbeError(ValueError):
    """The probe file or record is not what the rule gives; nothing is estimated."""


def header_tokens(path):
    """The header's token count, with train_exp07._load_data_shard's checks (magic, version, enough bytes)."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(12)
    if len(head) < 12:
        raise ProbeError(f"{path.name}: no shard header")
    magic, version, tokens = struct.unpack("<3i", head)
    if magic != MAGIC or version != VERSION:
        raise ProbeError(f"{path.name}: header magic {magic}, version {version}")
    if path.stat().st_size < 4 * HEADER_INTS + 2 * tokens:
        raise ProbeError(f"{path.name}: shorter than its header's {tokens} tokens")
    return tokens


def reserved_first(reserved_json):
    """(name, sha256) of reserved_files.json's first reserved file."""
    spec = json.loads(Path(reserved_json).read_text())
    try:
        first = spec["reserved"][0]
        return first["name"], first["sha256"]
    except (KeyError, IndexError, TypeError) as e:
        raise ProbeError(f"{Path(reserved_json).name}: no first reserved file ({type(e).__name__})") from None


def checked_file(reserved_dir, reserved_json):
    """The reserved file's path, name and SHA-256, after its SHA-256 is found to be reserved_files.json's."""
    name, want = reserved_first(reserved_json)
    path = Path(reserved_dir) / name
    if not path.is_file():
        raise ProbeError(f"{path} does not exist")
    sha = C.sha256_file(path)
    if sha != want:
        raise ProbeError(f"{name}: SHA-256 {sha}, reserved_files.json has {want}")
    return path, name, sha


def key(file_sha256, n):
    return hashlib.sha256(f"exp07-figB-probe:{file_sha256}:{n}".encode("utf-8")).hexdigest()


def select(file_sha256, n_seqs_in_file, n):
    """The fixed order: the first n of the file's sequences by key (the index breaks a tie, never met)."""
    if n_seqs_in_file < n:
        raise ProbeError(f"the file holds {n_seqs_in_file} sequences, fewer than {n}")
    return [i for _, i in sorted((key(file_sha256, i), i) for i in range(n_seqs_in_file))[:n]]


def make_record(reserved_dir, reserved_json, n=PROBE_N, seq_len=SEQ_LEN):
    path, name, sha = checked_file(reserved_dir, reserved_json)
    tokens = header_tokens(path)
    n_in_file = (tokens - 1) // seq_len
    return dict(file=name, file_sha256=sha, file_tokens=tokens, seq_len=seq_len, n_seqs_in_file=n_in_file, rule=RULE,
                n=n, seqs=select(sha, n_in_file, n))


def record_text(rec):
    """reserved_files.json's form (exp07_common.json_text): the same record gives the same bytes."""
    return C.json_text({k: rec[k] for k in KEYS})


def check_record(rec, reserved_dir, reserved_json, n=PROBE_N, seq_len=SEQ_LEN):
    """A record read back: its keys, the file (name and SHA-256, the json's and the file's own), its header and the
    order rebuilt by the rule. Raises ProbeError; returns the record."""
    if not isinstance(rec, dict) or sorted(rec) != sorted(KEYS):
        raise ProbeError(f"probe_seqs.json's keys must be exactly {list(KEYS)}")
    path, name, sha = checked_file(reserved_dir, reserved_json)
    if rec["file"] != name or rec["file_sha256"] != sha:
        raise ProbeError(f"probe_seqs.json names {rec['file']}, the first reserved file is {name} (or its SHA-256 "
                         "differs)")
    if rec["rule"] != RULE or rec["n"] != n or rec["seq_len"] != seq_len:
        raise ProbeError(f"probe_seqs.json's rule, n or seq_len is not {RULE}, {n}, {seq_len}")
    tokens = header_tokens(path)
    if rec["file_tokens"] != tokens or rec["n_seqs_in_file"] != (tokens - 1) // seq_len:
        raise ProbeError(f"probe_seqs.json's file_tokens or n_seqs_in_file is not {name}'s header's")
    if rec["seqs"] != select(sha, rec["n_seqs_in_file"], n):
        raise ProbeError("probe_seqs.json's seqs are not the order the rule gives")
    return rec


def read_record(path, reserved_dir, reserved_json, n=PROBE_N, seq_len=SEQ_LEN):
    return check_record(json.loads(Path(path).read_text()), reserved_dir, reserved_json, n, seq_len)
