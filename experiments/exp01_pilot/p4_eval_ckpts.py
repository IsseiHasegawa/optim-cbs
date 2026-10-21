"""P4 checkpoint evaluator (spec 4-1 sec. 2.1; README "P4: setup", P-3): the evaluation of scripts/eval_checkpoint.py
for many checkpoints in one process, so that the start-up is paid once per job. It calls the same `evaluate` of
train.py (line 906) and adds nothing to scripts/ (P-3: scripts/ stays equal to f54abb7).

--list holds one line '<k> <checkpoint path>' per checkpoint (k = the checkpoint index, written in every row). The model
is built once, from the first checkpoint; every later checkpoint must have the same model fields and data_dir (else
exit 2) and is loaded into the same model object, so that with --compile on the model is compiled once. Each checkpoint
is evaluated with its own micro-batch (the training micro-batch, as train.py's in-run evaluation).

TF32 is turned on as train.py does for a run (lines 1081-1082), so that a bf16 evaluation here is in the state of P3's
in-run point evaluations; an fp32 evaluation turns it off inside `evaluate` (train.py lines 911-912). The tf32 field of
a row is the state during that evaluation.

One strict-JSON line per evaluation is appended to --out at once (a job that is cut keeps what it did); one W&B run per
invocation (job_type eval) logs the table at the end.

Example:
  python experiments/exp01_pilot/p4_eval_ckpts.py --list ckpts.txt --sizes 256 1024 2048 all --precisions bf16 fp32 \
      --compile off --out jeval.jsonl --wandb-group exp01-pilot-P4
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import train as T  # noqa: E402

MODEL_FIELDS = ("vocab", "d_model", "n_layer", "n_head", "d_ff", "seq_len")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--list", required=True, help="file of lines '<k> <checkpoint path>'")
    p.add_argument("--sizes", nargs="+", default=["256", "1024", "2048", "all"],
                   help="numbers of dev sequences from the start of dev.bin, or 'all'")
    p.add_argument("--precisions", nargs="+", choices=["bf16", "fp32"], default=["bf16", "fp32"])
    p.add_argument("--compile", choices=["off", "on"], default="off")
    p.add_argument("--data-dir", default=None, help="default: the --data-dir of the first checkpoint")
    p.add_argument("--out", required=True, help="JSON lines file to append to")
    p.add_argument("--wandb-group", default=None, help="W&B group (required unless --no-wandb)")
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args(argv)
    for size in args.sizes:
        if size != "all" and not (size.isdigit() and int(size) > 0):
            p.error(f"--sizes: {size!r} is neither a positive integer nor 'all'")
    if not args.no_wandb and not args.wandb_group:
        p.error("--wandb-group is required unless --no-wandb")
    return args


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr, flush=True)
    sys.exit(2)


def read_list(path):
    """[(k, path)] in file order; exit 2 for a malformed line, a repeated path or an empty list."""
    entries = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) < 1:
            fail(f"{path} line {i}: expected '<k> <checkpoint path>', got {line!r}")
        entries.append((int(parts[0]), parts[1].strip()))
    paths = [p for _, p in entries]
    if not entries or len(set(paths)) != len(paths):
        fail(f"{path}: empty, or a checkpoint listed twice")
    return entries


def main(argv=None):
    args = parse_args(argv)
    entries = read_list(args.list)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    first = torch.load(entries[0][1], map_location="cpu", weights_only=False)
    a0 = first["args"]
    fields = {k: a0[k] for k in MODEL_FIELDS}
    model = T.GPT(a0["vocab"], a0["d_model"], a0["n_layer"], a0["n_head"], a0["d_ff"], a0["seq_len"]).to(device)
    dev = T.TokenStream(Path(args.data_dir or a0["data_dir"]) / "dev.bin", a0["seq_len"], 0)
    m = None
    rows = []
    for i, (k, path) in enumerate(entries):
        ckpt = first if i == 0 else torch.load(path, map_location="cpu", weights_only=False)
        a = ckpt["args"]
        if {f: a[f] for f in MODEL_FIELDS} != fields or a["data_dir"] != a0["data_dir"]:
            fail(f"{path}: model fields or data_dir differ from the first checkpoint {entries[0][1]}")
        model.load_state_dict(ckpt["model"])  # in place: a compiled model sees the new weights
        if m is None:
            m = torch.compile(model) if args.compile == "on" else model
        for precision in args.precisions:
            for size in args.sizes:
                n_seq = dev.n_seq if size == "all" else min(int(size), dev.n_seq)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t = time.time()
                loss = T.evaluate(m, dev, n_seq, a["micro_batch"], device, precision)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                row = dict(checkpoint=str(Path(path).resolve()), run_id=a["run_id"], step=ckpt["step"],
                           tokens=ckpt["tokens_seen"], size=size, eval_seqs=n_seq, precision=precision,
                           compile=args.compile == "on", loss=loss, seconds=time.time() - t,
                           peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
                           ckpt_index=k, micro_batch=a["micro_batch"], order=len(rows) + 1,
                           tf32=precision == "bf16" and torch.backends.cuda.matmul.allow_tf32
                           and torch.backends.cudnn.allow_tf32)
                T.append_strict_jsonl(Path(args.out), row)
                print(row, flush=True)
                rows.append(row)
        del ckpt
        first = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group=args.wandb_group,
                         job_type="eval", name=f"p4_eval_{os.environ.get('SLURM_JOB_ID', 'local')}_{args.compile}",
                         config=dict(list=str(Path(args.list).resolve()), checkpoints=len(entries), sizes=args.sizes,
                                     precisions=args.precisions, compile=args.compile))
        run.log({"evaluations": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
        run.finish()
    return rows


if __name__ == "__main__":
    main()
