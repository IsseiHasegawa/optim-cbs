"""Tokenize FineWeb-Edu (sample-10BT) into train/dev/test token files.

Follows GPU_EXPERIMENT_PROTOCOL_JA.md sec. 4.2:
  - documents are assigned to splits by a fixed hash of their id (no document is in two splits),
  - dev and test each get at least --eval-tokens tokens,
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


def prepare(out_dir, train_tokens, eval_tokens, documents, batch_docs=1024, revision=None):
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
    files = {s: open(out_dir / f"{s}.bin", "wb") for s in targets}
    seen_docs = 0
    start = time.time()

    def flush(split, texts):
        for tokens in enc.encode_ordinary_batch(texts):
            if counts[split] >= targets[split]:
                return
            tokens.append(eot)
            files[split].write(np.asarray(tokens, dtype=np.uint16).tobytes())
            counts[split] += len(tokens)
            docs[split] += 1

    pending = {s: [] for s in targets}
    try:
        for doc_id, text in documents:
            seen_docs += 1
            split = split_of(doc_id)
            if counts[split] >= targets[split]:
                continue  # split is full; drop the document (never move it to another split)
            pending[split].append(text)
            if len(pending[split]) >= batch_docs:
                flush(split, pending[split])
                pending[split] = []
            if seen_docs % 200_000 == 0:
                rate = counts["train"] / max(time.time() - start, 1e-9)
                print(f"docs={seen_docs:,} tokens={counts} ({rate / 1e6:.1f}M train tok/s)", flush=True)
            if all(counts[s] >= targets[s] for s in targets):
                break
        for split, texts in pending.items():
            if texts:
                flush(split, texts)
    finally:
        for f in files.values():
            f.close()

    missing = {s: targets[s] - counts[s] for s in targets if counts[s] < targets[s]}
    manifest = dict(
        dataset=DATASET, config=CONFIG, revision=revision,
        tokenizer=TOKENIZER, tiktoken_version=tiktoken.__version__, vocab_size=enc.n_vocab,
        eot_token=eot, dtype="uint16", document_separator="eot appended after every document",
        split_rule=f"md5(id) % {SPLIT_MODULUS}: 0=dev, 1=test, else=train; full splits drop further docs",
        target_tokens=targets, tokens=counts, documents=docs, documents_seen=seen_docs,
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
    p.add_argument("--out-dir", default=os.path.join(os.environ.get("PROJECT", "."), "data", "fineweb_edu_gpt2"))
    p.add_argument("--train-tokens", type=float, default=5.5e9,
                   help="default covers OT=8x (160 tokens/param) for a ~34M-parameter model")
    p.add_argument("--eval-tokens", type=float, default=1.2e7, help="per split (dev and test); protocol requires >= 1e7")
    p.add_argument("--revision", default=None, help="dataset commit sha; resolved to the current one if omitted")
    p.add_argument("--no-wandb", action="store_true", help="do not log the result to W&B")
    args = p.parse_args()
    revision = resolve_revision(args.revision)
    print(f"dataset {DATASET}/{CONFIG} @ {revision}", flush=True)
    manifest = prepare(args.out_dir, int(args.train_tokens), int(args.eval_tokens), iter_documents(revision),
                       revision=revision)
    if not args.no_wandb:
        log_to_wandb(manifest, args.out_dir)


if __name__ == "__main__":
    main()
