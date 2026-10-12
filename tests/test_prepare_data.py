"""Tests for scripts/prepare_data.py (spec specs/exp00/0-1_prepare_data.md sec. 4).

CPU only, no network: documents come from a fake iterator, and tiktoken reads the GPT-2 BPE from its
local cache.
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tiktoken

REPO = Path(__file__).resolve().parents[1]
OLD_COMMIT = "3d2425a"  # prepare_data.py before spec 0-1

N_DOCS = 20_000
TRAIN_TOKENS = 3_000_000  # stops at roughly row 13,000, so the stream never runs out
EVAL_TOKENS = 15_000      # about 40% of the ~200 dev candidates
WORDS = ("the of and to in a is that for it as was with be by on not he this are or his from at which "
         "but have an they you were her she there been one all we their has would when if so no will "
         "more can its what about who up out time into only some could them other than then now like "
         "learning energy water history school cell students research data system light plants").split()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pd = load_module(REPO / "scripts" / "prepare_data.py", "prepare_data")
ENC = tiktoken.get_encoding(pd.TOKENIZER)


def fake_documents(n=N_DOCS, seed=1234):
    """Deterministic (doc_id, text) stream; the row number in the text makes every text unique."""
    rng = np.random.default_rng(seed)
    for row in range(n):
        words = rng.choice(WORDS, size=int(rng.integers(20, 400)))
        yield f"<urn:uuid:fake-{row:06d}>", f"Document {row}. " + " ".join(words)


TEXT_TO_ID = {text: doc_id for doc_id, text in fake_documents()}
ROW_OF_ID = {doc_id: row for row, (doc_id, _) in enumerate(fake_documents())}


def run(out_dir, **kw):
    args = dict(train_tokens=TRAIN_TOKENS, eval_tokens=EVAL_TOKENS, documents=fake_documents())
    args.update(kw)
    return pd.prepare(out_dir, **args)


def read_tokens(path):
    return np.fromfile(path, dtype=np.uint16)


def split_documents(path):
    """Token arrays of the documents in a .bin file, in file order (every document ends with EOT)."""
    tokens = read_tokens(path)
    ends = np.flatnonzero(tokens == ENC.eot_token)
    assert len(tokens) == 0 or ends[-1] == len(tokens) - 1
    return [tokens[a:b] for a, b in zip(np.r_[0, ends[:-1] + 1], ends)]


def doc_ids(path):
    return [TEXT_TO_ID[ENC.decode(doc.tolist())] for doc in split_documents(path)]


def without_timing(manifest):
    return {k: v for k, v in manifest.items() if k != "elapsed_seconds"}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    out = tmp_path_factory.mktemp("base")
    return out, run(out)


def test_t1_no_document_in_two_splits(base):
    out, _ = base
    ids = {s: doc_ids(out / f"{s}.bin") for s in ("train", "dev", "test")}
    for s, lst in ids.items():
        assert len(lst) == len(set(lst)), f"duplicate document within {s}"
    assert not set(ids["train"]) & set(ids["dev"])
    assert not set(ids["train"]) & set(ids["test"])
    assert not set(ids["dev"]) & set(ids["test"])
    # Every document sits in the split its hash assigns it to.
    for s, lst in ids.items():
        assert all(pd.split_of(i) == s for i in lst)


def test_t2_token_targets(base):
    out, m = base
    sizes = {s: (out / f"{s}.bin").stat().st_size // 2 for s in ("train", "dev", "test")}
    assert sizes == m["tokens"]
    assert sizes["train"] >= TRAIN_TOKENS
    assert sizes["dev"] >= EVAL_TOKENS and sizes["test"] >= EVAL_TOKENS
    assert m["complete"] is True and m["missing_tokens"] == {}
    # Train stops at the first document that reaches the target.
    last_train = split_documents(out / "train.bin")[-1]
    assert sizes["train"] - len(last_train) < TRAIN_TOKENS


def test_t3_range_coverage(base):
    out, m = base
    top = m["train_row_index_max"]
    assert top is not None and top < N_DOCS - 1, "the fake stream must not run out"
    assert m["documents_seen"] > top + 1, "the batch tail after the last train document must be exercised"
    for s in ("dev", "test"):
        st = m["row_index_stats"][s]
        assert st["min"] <= 0.05 * top
        assert st["max"] >= 0.95 * top
        assert 0.40 * top <= st["median"] <= 0.60 * top
        assert st["max"] <= top
        rows = [ROW_OF_ID[i] for i in doc_ids(out / f"{s}.bin")]
        assert max(rows) <= top and min(rows) == st["min"] and max(rows) == st["max"]
        # Candidates are exactly the documents of this split at or before train_row_index_max.
        expected = sum(1 for doc_id, row in ROW_OF_ID.items() if row <= top and pd.split_of(doc_id) == s)
        assert m["candidate_documents"][s] == expected
        assert m["selected_documents"][s] == m["documents"][s] == m["selection_M"][s] == len(rows)


def test_t4_determinism(base, tmp_path):
    out, m = base
    m2 = run(tmp_path)
    for s in ("train", "dev", "test"):
        assert (out / f"{s}.bin").read_bytes() == (tmp_path / f"{s}.bin").read_bytes()
    assert without_timing(m) == without_timing(m2)
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert without_timing(on_disk) == without_timing(json.loads((out / "manifest.json").read_text()))


def test_t5_shuffle_seed(base, tmp_path):
    out, m = base
    m1 = run(tmp_path, eval_shuffle_seed=1)
    assert m1["eval_shuffle_seed"] == 1 and m["eval_shuffle_seed"] == 0
    for s in ("dev", "test"):
        a, b = out / f"{s}.bin", tmp_path / f"{s}.bin"
        assert a.read_bytes() != b.read_bytes()
        assert sorted(doc_ids(a)) == sorted(doc_ids(b))
    assert (out / "train.bin").read_bytes() == (tmp_path / "train.bin").read_bytes()


def test_t6_shortfall(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, eval_tokens=10_000_000)
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["complete"] is False
    assert m["missing_tokens"]["dev"] == 10_000_000 - m["tokens"]["dev"] > 0
    assert m["selection_M"]["dev"] is None
    # On a shortfall every eligible candidate is written.
    assert m["selected_documents"]["dev"] == m["candidate_documents"]["dev"]
    assert m["tokens"]["dev"] == m["candidate_tokens"]["dev"]


def brute_force_smallest_m(lengths, target):
    n = len(lengths)
    for m in range(1, n + 1):
        idx = [i * n // m for i in range(m)]
        if sum(lengths[i] for i in idx) >= target:
            return idx
    return None


def as_candidates(lengths):
    return [(row, f"id{row}", np.zeros(k, dtype=np.uint16)) for row, k in enumerate(lengths)]


def test_t8_select_evenly():
    assert pd.select_evenly(as_candidates([10] * 10), 35) == [0, 2, 5, 7]
    assert pd.select_evenly(as_candidates([10] * 10), 100) == list(range(10))
    assert pd.select_evenly(as_candidates([10] * 10), 101) is None
    assert pd.select_evenly([], 1) is None
    rng = np.random.default_rng(0)
    for _ in range(200):
        lengths = rng.integers(1, 2000, size=int(rng.integers(1, 120))).tolist()
        target = int(rng.integers(1, sum(lengths) + 1))
        got = pd.select_evenly(as_candidates(lengths), target)
        assert got == brute_force_smallest_m(lengths, target)
        assert sum(lengths[i] for i in got) >= target
        assert pd.select_evenly(as_candidates(lengths), sum(lengths) + 1) is None


@pytest.fixture(scope="module")
def old_module(tmp_path_factory):
    src = subprocess.check_output(["git", "-C", str(REPO), "show", f"{OLD_COMMIT}:scripts/prepare_data.py"], text=True)
    path = tmp_path_factory.mktemp("old") / "prepare_data_old.py"
    path.write_text(src)
    return load_module(path, "prepare_data_old")


@pytest.mark.parametrize("old_train_tokens", [1_000_000, 2_222_222, TRAIN_TOKENS])
def test_t7_train_path_unchanged(base, old_module, tmp_path, old_train_tokens):
    out, _ = base
    old_module.prepare(tmp_path, old_train_tokens, 1_000, fake_documents())
    old = (tmp_path / "train.bin").read_bytes()
    new = (out / "train.bin").read_bytes()
    assert len(old) // 2 >= old_train_tokens and len(old) <= len(new)
    assert new[:len(old)] == old
