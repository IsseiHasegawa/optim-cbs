"""Correctness checks for train.py (GPU_EXPERIMENT_PROTOCOL_JA.md sec. 6.1).

For each optimizer, five short runs are made with train.py (FP32, deterministic, no compile):

  cont_a   2k steps in one process                         reference
  cont_b   the same run again                              run-to-run noise floor
  part     k steps, then save a checkpoint
  resumed  load that checkpoint in a new process, continue to 2k steps
  accum    2k steps with 4x smaller micro-batches (same global batch)

Checks:
  resume        diff(resumed, cont_a) <= max(10 * diff(cont_b, cont_a), --abs-tol), where diff covers
                the weights AND the full optimizer state
  accumulation  (a) the accumulated gradient of one global batch equals the single-pass gradient:
                    relative max difference <= --grad-tol (checked in this process, before any step)
                (b) the optimizer step counters after the accum run equal those of cont_a
                    (the optimizer and SOAP basis/moments are updated once per global batch)
  learning      loss is finite and the final training loss is below the first one

diff = max |a - b| / max |a| over all tensors compared.
The final-weight difference between accum and cont_a is reported but is NOT a pass criterion:
SOAP and Muon amplify rounding-level gradient differences (SOAP: near-degenerate eigenbases and
near-zero second moments; Muon: Newton-Schulz in bfloat16), so equal gradients do not imply
bit-close weights after many steps.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

TRAIN = Path(__file__).resolve().parent / "train.py"
sys.path.insert(0, str(TRAIN.parent))
import train as T  # noqa: E402


def tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from tensors(v)


def state_of(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return [t.double() for t in tensors(ckpt["model"])] + \
           [t.double() for t in tensors(ckpt["optimizer"]["state"]) if t.is_floating_point()]


def rel_diff_lists(a, b):
    assert len(a) == len(b), "different structure"
    num = max(float((x - y).abs().max()) for x, y in zip(a, b))
    den = max(float(x.abs().max()) for x in a)
    return num / max(den, 1e-30)


def rel_diff(a_path, b_path):
    return rel_diff_lists(state_of(a_path), state_of(b_path))


def weight_diff(a_path, b_path):
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)["model"]
    a, b = load(a_path), load(b_path)
    return rel_diff_lists([a[k].double() for k in a], [b[k].double() for k in a])


def step_counters(path):
    state = torch.load(path, map_location="cpu", weights_only=False)["optimizer"]["state"]
    return sorted({int(v["step"]) for v in state.values() if "step" in v})


def accumulated_gradients(train_argv, micro_batch):
    """Gradients of the first global batch, computed with the given micro-batch size (FP32)."""
    args = T.parse_args(train_argv + ["--micro-batch", str(micro_batch)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stream = T.TokenStream(Path(args.data_dir) / "train.bin", args.seq_len, args.seed)
    torch.manual_seed(args.seed)
    model = T.GPT(args.vocab, args.d_model, args.n_layer, args.n_head, args.d_ff, args.seq_len).to(device)
    x, y = stream.take(args.global_batch)
    accum = args.global_batch // micro_batch
    for i in range(accum):
        sl = slice(i * micro_batch, (i + 1) * micro_batch)
        (model(x[sl].to(device), y[sl].to(device)) / accum).backward()
    return [p.grad.detach().double().cpu() for p in model.parameters()]


def run_train(common, extra, run_id, out):
    cmd = [sys.executable, str(TRAIN), *common, *extra, "--run-id", run_id, "--save-final",
           "--no-wandb", "--precision", "fp32", "--deterministic", "--no-compile"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    (out / f"{run_id}.log").write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"{run_id} failed; see {out / (run_id + '.log')}")
    record = json.loads(res.stdout[res.stdout.index("{"):])
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--optimizers", nargs="+", default=["adamw", "soap", "muon"])
    p.add_argument("--lrs", nargs="+", type=float, default=[1e-3, 3e-3, 0.02], help="one per optimizer")
    p.add_argument("--k", type=int, default=15, help="steps before the checkpoint; total is 2k")
    p.add_argument("--global-batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--abs-tol", type=float, default=1e-6)
    p.add_argument("--grad-tol", type=float, default=1e-5)
    p.add_argument("--out-dir", default="correctness_out")
    p.add_argument("--no-wandb", action="store_true")
    args, passthrough = p.parse_known_args()  # model/data flags are passed to train.py unchanged
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "ckpt"
    stamp = time.strftime("%Y%m%d-%H%M%S")

    results = []
    for opt, lr in zip(args.optimizers, args.lrs):
        common = ["--optimizer", opt, "--lr", str(lr), "--role", "test", "--seed", "1", "--seed-role", "test",
                  "--horizon-ot", "0", "--est-gpu-hours", "0.1", "--cap-gpu-hours", "0.5",
                  "--global-batch", str(args.global_batch), "--ckpt-dir", str(ckpt_dir),
                  "--measure-skip", "0", *passthrough]
        mb, mb4 = args.micro_batch, max(args.micro_batch // 4, 1)
        rid = lambda name: f"check_{opt}_{name}_{stamp}"
        steps = str(2 * args.k)
        ra = run_train(common, ["--max-steps", steps, "--micro-batch", str(mb)], rid("cont_a"), out)
        run_train(common, ["--max-steps", steps, "--micro-batch", str(mb)], rid("cont_b"), out)
        run_train(common, ["--max-steps", str(args.k), "--micro-batch", str(mb)], rid("part"), out)
        run_train(common, ["--max-steps", steps, "--micro-batch", str(mb),
                           "--resume", str(ckpt_dir / rid("part") / "final.pt")], rid("resumed"), out)
        run_train(common, ["--max-steps", steps, "--micro-batch", str(mb4)], rid("accum"), out)

        final = lambda name: ckpt_dir / rid(name) / "final.pt"
        noise = rel_diff(final("cont_a"), final("cont_b"))
        resume = rel_diff(final("cont_a"), final("resumed"))
        grad = rel_diff_lists(accumulated_gradients(common + ["--max-steps", "1"], mb),
                              accumulated_gradients(common + ["--max-steps", "1"], mb4))
        counters_a, counters_acc = step_counters(final("cont_a")), step_counters(final("accum"))
        first, last = ra["throughput"]["first_train_loss"], ra["throughput"]["final_train_loss"]
        row = dict(optimizer=opt, lr=lr, noise_floor=noise, resume_diff=resume, grad_accum_diff=grad,
                   step_counters=counters_acc, final_weight_diff_accum_info=weight_diff(final("cont_a"), final("accum")),
                   first_loss=first, final_loss=last,
                   resume_ok=resume <= max(10 * noise, args.abs_tol),
                   accum_ok=grad <= args.grad_tol and counters_acc == counters_a and len(counters_a) > 0
                   and max(counters_a) in (2 * args.k, 2 * args.k - 1),
                   learning_ok=all(map(lambda v: v == v and abs(v) != float("inf"), [first, last])) and last < first)
        row["passed"] = row["resume_ok"] and row["accum_ok"] and row["learning_ok"]
        results.append(row)
        print(json.dumps(row), flush=True)

    summary = dict(all_passed=all(r["passed"] for r in results), results=results,
                   settings=dict(vars(args), passthrough=passthrough))
    (out / "correctness_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not args.no_wandb:
        import wandb
        run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group="correctness",
                         name=f"correctness_{stamp}", job_type="test", config=summary["settings"])
        run.log({"checks": wandb.Table(columns=list(results[0]), data=[list(r.values()) for r in results])})
        run.summary["all_passed"] = summary["all_passed"]
        run.finish()
    sys.exit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
