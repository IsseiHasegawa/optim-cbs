"""Tokenize FineWeb-Edu (sample-10BT) into train/dev/test token files.

Follows GPU_EXPERIMENT_PROTOCOL_JA.md sec. 4.2:
  - documents are assigned to splits by a fixed hash of their id (no document is in two splits),
  - train documents are written in stream order until --train-tokens is reached; reading stops there,
  - dev and test each get at least --eval-tokens tokens, drawn evenly from the same rows as train
    (see select_evenly), then written in a seeded shuffled order,
  - the dataset revision and tokenizer are pinned and recorded in manifest.json.

Output (in --out-dir):
  train.bin, dev.bin, test.bin   raw uint16 token ids; each document ends with <|endoftext|>
  manifest.json                  dataset revision, tokenizer, split rule, token/doc counts, sha256

After a successful run, the manifest is logged to W&B (group "data") together with an artifact that
contains manifest.json and a reference (not an upload) to the token files, so every training run can
point to the exact data it used. Use --no-wandb to skip this.

Training-time shuffling (by seed) is done by train.py, not here.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import tiktoken

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
TOKENIZER = "gpt2"
SPLIT_MODULUS = 100  # bucket 0 -> dev, bucket 1 -> test, others -> train


def split_of(doc_id: str) -> str:
    bucket = int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % SPLIT_MODULUS
    return {0: "dev", 1: "test"}.get(bucket, "train")


def resolve_revision(revision):
    if revision:
        return revision
    from huggingface_hub import HfApi
    return HfApi().dataset_info(DATASET).sha


def iter_documents(revision):
    from datasets import load_dataset
    ds = load_dataset(DATASET, name=CONFIG, split="train", streaming=True, revision=revision)
    for row in ds:
        yield row["id"], row["text"]


def sha256_of(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit():
    """HEAD of this repository, with "-dirty" if there are uncommitted changes (same rule as train.py)."""
    repo = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return None


def select_evenly(candidates, target_tokens):
    """Indices into `candidates` (stream order) spread evenly over the whole list.

    Returns [i * N // M for i in range(M)] for the smallest M whose documents hold at least
    target_tokens tokens, or None if all N candidates together are short. No random numbers.
    """
    n = len(candidates)
    lengths = np.array([len(c[2]) for c in candidates], dtype=np.int64)
    if n == 0 or lengths.sum() < target_tokens:
        return [] if target_tokens <= 0 else None
    # The token sum is not monotone in M, so scan M upward instead of bisecting. M documents hold at
    # most M * max_len tokens, so no M below ceil(target / max_len) can qualify. M = N takes every
    # candidate, so the scan always ends.
    first = max(1, -(-int(target_tokens) // int(lengths.max())))
    for m in range(first, n + 1):
        idx = np.arange(m, dtype=np.int64) * n // m
        if lengths[idx].sum() >= target_tokens:
            return idx.tolist()


def row_index_stats(rows):
    if not rows:
        return None
    q = np.quantile(np.asarray(rows, dtype=np.int64), [0.25, 0.5, 0.75])
    return dict(min=int(min(rows)), q25=float(q[0]), median=float(q[1]), q75=float(q[2]), max=int(max(rows)))


def prepare(out_dir, train_tokens, eval_tokens, documents, batch_docs=1024, revision=None, eval_shuffle_seed=0):
    # Read the commit at the start: a git pull during a long run must not change the record
    # (job 46960441 recorded 39d3de1 although it started at 7ab0b39).
    script_commit = git_commit()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding(TOKENIZER)
    eot = enc.eot_token
    assert enc.n_vocab <= 2**16, "token ids must fit in uint16"

    targets = {"train": train_tokens, "dev": eval_tokens, "test": eval_tokens}
    counts = {s: 0 for s in targets}
    docs = {s: 0 for s in targets}
    # dev/test documents are kept as tokens (not text) until the read range is known: ~143 MB per
    # split at 7e9 train tokens, against ~1.2 GB as text.
    candidates = {"dev": [], "test": []}
    candidate_tokens_read = {s: 0 for s in candidates}
    train_row_index_max = None
    seen_docs = 0
    start = time.time()

    def flush_train(batch):
        # Same write rule as the previous version, so train.bin keeps its old bytes as a prefix.
        nonlocal train_row_index_max
        for (row, _), tokens in zip(batch, enc.encode_ordinary_batch([text for _, text in batch])):
            if counts["train"] >= targets["train"]:
                return
            tokens.append(eot)
            train_file.write(np.asarray(tokens, dtype=np.uint16).tobytes())
            counts["train"] += len(tokens)
            docs["train"] += 1
            train_row_index_max = row

    def flush_eval(split, batch):
        for (row, doc_id, _), tokens in zip(batch, enc.encode_ordinary_batch([text for _, _, text in batch])):
            tokens.append(eot)
            candidates[split].append((row, doc_id, np.asarray(tokens, dtype=np.uint16)))
            candidate_tokens_read[split] += len(tokens)

    pending = {s: [] for s in targets}
    with open(out_dir / "train.bin", "wb") as train_file:
        for row, (doc_id, text) in enumerate(documents):
            seen_docs = row + 1
            split = split_of(doc_id)
            pending[split].append((row, text) if split == "train" else (row, doc_id, text))
            if len(pending[split]) >= batch_docs:
                if split == "train":
                    flush_train(pending[split])
                else:
                    flush_eval(split, pending[split])
                pending[split] = []
            if seen_docs % 200_000 == 0:
                rate = counts["train"] / max(time.time() - start, 1e-9)
                print(f"docs={seen_docs:,} train_tokens={counts['train']:,} "
                      f"eval_candidate_tokens={candidate_tokens_read} ({rate / 1e6:.1f}M train tok/s)", flush=True)
            if counts["train"] >= targets["train"]:
                break
        if pending["train"]:
            flush_train(pending["train"])
        for split in candidates:
            if pending[split]:
                flush_eval(split, pending[split])

    # dev/test cover exactly the rows train covers: the batch tail read after the last written
    # train document is not eligible.
    selection = {}
    for split in candidates:
        eligible = [c for c in candidates[split]
                    if train_row_index_max is not None and c[0] <= train_row_index_max]
        picked = select_evenly(eligible, targets[split])
        selected = [eligible[i] for i in picked] if picked is not None else eligible
        order = np.random.default_rng(eval_shuffle_seed).permutation(len(selected))
        with open(out_dir / f"{split}.bin", "wb") as f:
            for i in order:
                f.write(selected[i][2].tobytes())
        counts[split] = sum(len(c[2]) for c in selected)
        docs[split] = len(selected)
        selection[split] = dict(
            candidate_documents=len(eligible), candidate_tokens=sum(len(c[2]) for c in eligible),
            selected_documents=len(selected), selection_M=len(picked) if picked is not None else None,
            row_index_stats=row_index_stats([c[0] for c in selected]),
        )
        candidates[split] = None  # release the token arrays before the next split

    missing = {s: targets[s] - counts[s] for s in targets if counts[s] < targets[s]}
    manifest = dict(
        dataset=DATASET, config=CONFIG, revision=revision,
        tokenizer=TOKENIZER, tiktoken_version=tiktoken.__version__, vocab_size=enc.n_vocab,
        eot_token=eot, dtype="uint16", document_separator="eot appended after every document",
        split_rule=f"md5(id) % {SPLIT_MODULUS}: 0=dev, 1=test, else=train",
        selection_rule=("train: stream order until the train target, then stop reading; dev/test: candidates "
                        "with row_index <= train_row_index_max, indices i*N//M for the smallest M reaching the "
                        "eval target, written in numpy default_rng(eval_shuffle_seed).permutation order"),
        eval_shuffle_seed=eval_shuffle_seed,
        target_tokens=targets, tokens=counts, documents=docs, documents_seen=seen_docs,
        train_row_index_max=train_row_index_max,
        **{key: {s: selection[s][key] for s in selection} for key in
           ("candidate_documents", "candidate_tokens", "selected_documents", "selection_M", "row_index_stats")},
        complete=not missing, missing_tokens=missing,
        sha256={s: sha256_of(out_dir / f"{s}.bin") for s in targets},
        script_git_commit=script_commit, elapsed_seconds=round(time.time() - start, 1),
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    if missing:
        raise SystemExit(f"Dataset ran out before targets were reached: {missing}")
    return manifest


def log_to_wandb(manifest, out_dir):
    import wandb
    out_dir = Path(out_dir).resolve()
    run = wandb.init(
        entity="hasegawa01-allegheny-college", project="soap-cbs",
        group="data", job_type="data-prep", name=f"data_{out_dir.name}",
        config={k: v for k, v in manifest.items() if k not in ("tokens", "documents", "sha256")},
    )
    run.summary.update({f"tokens_{s}": n for s, n in manifest["tokens"].items()})
    run.summary.update({f"documents_{s}": n for s, n in manifest["documents"].items()})
    run.summary["out_dir"] = str(out_dir)
    artifact = wandb.Artifact(out_dir.name, type="dataset", metadata=manifest,
                              description=f"{DATASET}/{CONFIG} tokenized with {TOKENIZER}; files stay on Ocean")
    artifact.add_file(str(out_dir / "manifest.json"))
    for split in ("train", "dev", "test"):
        # Reference only (no upload, no checksum pass over GBs of data); sha256 is in the manifest.
        artifact.add_reference(f"file://{out_dir / f'{split}.bin'}", name=f"{split}.bin", checksum=False)
    run.log_artifact(artifact)
    run.finish()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=os.path.join(os.environ.get("PROJECT", "."), "data", "fineweb_edu_gpt2_7B"))
    p.add_argument("--train-tokens", type=float, default=7.0e9,
                   help="default covers the OT=8x horizon (5,353,758,720 tokens) with a 23.5%% margin")
    p.add_argument("--eval-tokens", type=float, default=1.2e7, help="per split (dev and test); protocol requires >= 1e7")
    p.add_argument("--revision", default=REVISION, help="dataset commit sha (default: the pinned revision)")
    p.add_argument("--eval-shuffle-seed", type=int, default=0, help="seed for the write order of dev.bin and test.bin")
    p.add_argument("--no-wandb", action="store_true", help="do not log the result to W&B")
    args = p.parse_args()
    revision = resolve_revision(args.revision)
    print(f"dataset {DATASET}/{CONFIG} @ {revision}", flush=True)
    manifest = prepare(args.out_dir, int(args.train_tokens), int(args.eval_tokens), iter_documents(revision),
                       revision=revision, eval_shuffle_seed=args.eval_shuffle_seed)
    if not args.no_wandb:
        log_to_wandb(manifest, args.out_dir)


if __name__ == "__main__":
    import sys
    import traceback

    # End with os._exit, skipping interpreter finalization: with Python 3.14.8 and pyarrow 25.0.1 the
    # pyarrow ThreadPool destructor waits forever for an I/O worker parked mid-read on the HTTPS stream
    # that is left open when reading stops at the train target (spec 0-1 sec. 3.8). Every output file is
    # closed and the W&B run is finished by the time main() returns.
    try:
        main()
        code = 0
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            code = e.code or 0
        else:
            print(e.code, file=sys.stderr)
            code = 1
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
