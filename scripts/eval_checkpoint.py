"""Evaluate a saved checkpoint on several dev subset sizes and precisions, for the pilot (spec 0-5 sec. 3.6).

The pilot fixes the in-run subset size (D6-2), the in-run precision (D6-3) and whether to compile the evaluation
(D6-4) from these numbers, without adding their cost to the training runs whose speed it measures (Q1).

For every (size, precision, compile) combination it appends one strict-JSON line to --out with the loss, the time,
the peak GPU memory and the checkpoint's run_id, step and tokens, and logs the table to W&B (job_type "eval").
It uses the same `evaluate` as train.py, does not train, and only reads the checkpoint.

Example:
  python scripts/eval_checkpoint.py $PROJECT/checkpoints/<run_id>/final.pt --sizes 256 1024 2048 all \
      --precisions bf16 fp32 --compile both --out eval_<run_id>.jsonl --wandb-group exp02-pilot-P2-r1
"""
import argparse
import sys
import time
from pathlib import Path

import torch

TRAIN = Path(__file__).resolve().parent / "train.py"
sys.path.insert(0, str(TRAIN.parent))
import train as T  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("checkpoint")
    p.add_argument("--sizes", nargs="+", default=["256", "1024", "2048", "all"],
                   help="numbers of dev sequences from the start of dev.bin, or 'all'")
    p.add_argument("--precisions", nargs="+", choices=["bf16", "fp32"], default=["bf16", "fp32"])
    p.add_argument("--compile", choices=["off", "on", "both"], default="off")
    p.add_argument("--data-dir", default=None, help="default: the checkpoint's --data-dir")
    p.add_argument("--micro-batch", type=int, default=None, help="default: the checkpoint's --micro-batch")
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


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    model = T.GPT(a["vocab"], a["d_model"], a["n_layer"], a["n_head"], a["d_ff"], a["seq_len"]).to(device)
    model.load_state_dict(ckpt["model"])
    dev = T.TokenStream(Path(args.data_dir or a["data_dir"]) / "dev.bin", a["seq_len"], 0)
    micro_batch = args.micro_batch or a["micro_batch"]
    compiled = dict(off=[False], on=[True], both=[False, True])[args.compile]
    rows = []
    for use_compile in compiled:
        m = torch.compile(model) if use_compile else model
        for precision in args.precisions:
            for size in args.sizes:
                n_seq = dev.n_seq if size == "all" else min(int(size), dev.n_seq)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t = time.time()
                loss = T.evaluate(m, dev, n_seq, micro_batch, device, precision)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                row = dict(checkpoint=str(Path(args.checkpoint).resolve()), run_id=a["run_id"], step=ckpt["step"],
                           tokens=ckpt["tokens_seen"], size=size, eval_seqs=n_seq, precision=precision,
                           compile=use_compile, loss=loss, seconds=time.time() - t,
                           peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None)
                T.append_strict_jsonl(Path(args.out), row)
                print(row, flush=True)
                rows.append(row)
    if not args.no_wandb:
        import wandb
        run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group=args.wandb_group,
                         job_type="eval", name=f"eval_{a['run_id']}_step{ckpt['step']}",
                         config=dict(checkpoint=rows[0]["checkpoint"], run_id=a["run_id"], step=ckpt["step"],
                                     tokens=ckpt["tokens_seen"], sizes=args.sizes, precisions=args.precisions,
                                     compile=args.compile, micro_batch=micro_batch))
        run.log({"evaluations": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
        run.finish()
    return rows


if __name__ == "__main__":
    main()
