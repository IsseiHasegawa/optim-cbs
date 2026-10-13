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
                    diff <= --grad-tol (checked in this process, before any step)
                (b) the optimizer step counters after the accum run equal those of cont_a
                    (the optimizer and SOAP basis/moments are updated once per global batch)
  learning      loss is finite and the final training loss is below the first one

diff = the largest per-tensor relative difference, max_i max|a_i - b_i| / max|a_i| (max|a_i - b_i| when
max|a_i| < 1e-12; a non-finite difference counts as inf), over named tensors (model.<name>,
opt.<param name>.<state key>[<index>], grad.<name>); the row names the tensor that sets it (spec 0-7 sec. 3.8).
Per tensor, so that a large-valued state tensor (KL-SOAP's eigen_sqrt_inv reaches 384-1152) cannot hide a
difference in a small one. The old normalization by the largest value over all tensors is kept as
resume_diff_global_info (not a criterion).
The final-weight difference between accum and cont_a is reported but is NOT a pass criterion:
SOAP and Muon amplify rounding-level gradient differences (SOAP: near-degenerate eigenbases and
near-zero second moments; Muon: Newton-Schulz in bfloat16), so equal gradients do not imply
bit-close weights after many steps.

--out-dir is required, and --data-dir must be passed through to train.py (its default is the 14 GB production data).
--wandb-group must be passed through as well: the summary W&B run goes into that group, named
<group>_correctness_j<job>[_a<task>] (_local<time> outside Slurm), job_type test (CLAUDE.md sec. 5).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

TRAIN = Path(__file__).resolve().parent / "train.py"
sys.path.insert(0, str(TRAIN.parent))
import train as T  # noqa: E402


def tensors(obj, prefix=""):
    """(name, tensor) pairs of a nested state, depth first; list entries are named <prefix>[<index>]."""
    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from tensors(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from tensors(v, f"{prefix}[{i}]")


def optimizer_param_names(ckpt_args):
    """(name, shape) of every parameter in the order its optimizer indexes them in state_dict(), taken from a model and
    an optimizer built on the CPU with build_optimizer itself and the checkpoint's arguments (spec 0-7 sec. 6a-4)."""
    args = argparse.Namespace(**ckpt_args)
    model = T.GPT(args.vocab, args.d_model, args.n_layer, args.n_head, args.d_ff, args.seq_len)
    opt, _ = T.build_optimizer(model, args)
    name_of = {id(p): n for n, p in model.named_parameters()}
    return [(name_of[id(p)], tuple(p.shape)) for g in opt.param_groups for p in g["params"]]


def named_state(ckpt, names):
    """Named tensors compared between runs: every model tensor and every floating optimizer-state tensor. Stops if the
    names built on the CPU do not fit the checkpoint (number of parameters, their shapes, the moments' shapes)."""
    model, opt = ckpt["model"], ckpt["optimizer"]
    n_indexed = sum(len(g["params"]) for g in opt["param_groups"])
    if n_indexed != len(names) or sorted(model) != sorted(n for n, _ in names):
        raise RuntimeError(f"checkpoint has {n_indexed} optimizer parameters and {len(model)} model tensors; the "
                           f"optimizer built on the CPU has {len(names)}")
    for name, shape in names:
        if tuple(model[name].shape) != shape:
            raise RuntimeError(f"{name}: shape {tuple(model[name].shape)} in the checkpoint, {shape} on the CPU")
    out = [(f"model.{n}", t) for n, t in tensors(model)]
    for idx, state in opt["state"].items():
        name, shape = names[idx]
        moment = state.get("exp_avg", state.get("momentum_buffer"))
        if torch.is_tensor(moment) and tuple(moment.shape) != shape:
            raise RuntimeError(f"optimizer state {idx}: moment shape {tuple(moment.shape)}, parameter {name} {shape}")
        out += [(f"opt.{name}.{k}", t) for k, t in tensors(state) if t.is_floating_point()]
    return out


def per_tensor_diff(a, b):
    """(max_i d_i, name of the tensor attaining it), d_i = max|a_i - b_i| / max|a_i| (max|a_i - b_i| when
    max|a_i| < 1e-12); a non-finite d_i counts as inf."""
    assert [n for n, _ in a] == [n for n, _ in b], "different structure"
    best, best_name = -1.0, None
    for (name, x), (_, y) in zip(a, b):
        assert x.shape == y.shape, f"{name}: shapes {tuple(x.shape)} and {tuple(y.shape)}"
        if not x.numel():
            continue
        x, y = x.double(), y.double()
        d, scale = float((x - y).abs().max()), float(x.abs().max())
        d = d / scale if scale >= 1e-12 else d
        if not math.isfinite(d):
            d = math.inf
        if d > best:
            best, best_name = d, name
    return max(best, 0.0), best_name


def global_rel_diff(a, b):
    """The normalization used before spec 0-7: max over tensors of max|a - b|, divided by the max of |a| over all
    tensors. Reported for information only."""
    assert len(a) == len(b), "different structure"
    num = max(float((x.double() - y.double()).abs().max()) for x, y in zip(a, b))
    den = max(float(x.double().abs().max()) for x in a)
    return num / max(den, 1e-30)


def step_counters(ckpt):
    return sorted({int(v["step"]) for v in ckpt["optimizer"]["state"].values() if "step" in v})


def accumulated_gradients(train_argv, micro_batch):
    """Gradients of the first global batch, computed with the given micro-batch size (FP32), named grad.<param>."""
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
    return [(f"grad.{n}", p.grad.detach().double().cpu()) for n, p in model.named_parameters()]


def run_train(common, extra, run_id, out):
    cmd = [sys.executable, str(TRAIN), *common, *extra, "--run-id", run_id, "--save-final",
           "--no-wandb", "--precision", "fp32", "--deterministic", "--no-compile"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    (out / f"{run_id}.log").write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"{run_id} failed; see {out / (run_id + '.log')}")
    record = json.loads(res.stdout[res.stdout.index("{"):])
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--optimizers", nargs="+", default=["adamw", "soap", "muon"])
    p.add_argument("--lrs", nargs="+", type=float, default=[1e-3, 3e-3, 0.02], help="one per optimizer")
    p.add_argument("--k", type=int, default=15, help="steps before the checkpoint; total is 2k")
    p.add_argument("--global-batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--abs-tol", type=float, default=1e-6)
    p.add_argument("--grad-tol", type=float, default=1e-5)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--child-cap-gpu-hours", type=float, default=0.5,
                   help="--cap-gpu-hours of every train.py run; keep it well below the job's --time, since a run "
                        "killed by Slurm stays 'running' in the ledger")
    args, passthrough = p.parse_known_args(argv)  # model/data flags are passed to train.py unchanged
    # zip() would silently drop the optimizers without an LR, and the summary would still say all_passed.
    if len(args.optimizers) != len(args.lrs):
        p.error(f"--optimizers has {len(args.optimizers)} entries and --lrs {len(args.lrs)}; give one LR each")
    if not any(a == "--data-dir" or a.startswith("--data-dir=") for a in passthrough):
        p.error("--data-dir must be given (passed through to train.py, whose default is the 14 GB production data)")
    # Read the way train.py's parser reads it (no prefix matching, the last one wins), so the summary run gets the
    # group of its children.
    group_parser = argparse.ArgumentParser(prog=p.prog, add_help=False, allow_abbrev=False)
    group_parser.add_argument("--wandb-group")
    group = group_parser.parse_known_args(passthrough)[0].wandb_group
    if group is None:
        p.error("--wandb-group must be given (passed through to train.py; also the group of the summary W&B run)")
    if not (math.isfinite(args.child_cap_gpu_hours) and args.child_cap_gpu_hours > 0):
        p.error(f"--child-cap-gpu-hours {args.child_cap_gpu_hours} must be finite and > 0")
    summary_name = f"{group}_correctness{T.run_id_suffix(None)}"
    # accumulated_gradients() turns on deterministic mode in this process; cuBLAS needs this set before its first use.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "ckpt"
    stamp = time.strftime("%Y%m%d-%H%M%S")

    results = []
    for opt, lr in zip(args.optimizers, args.lrs):
        common = ["--optimizer", opt, "--lr", str(lr), "--role", "test", "--seed", "1", "--seed-role", "test",
                  "--horizon-ot", "0", "--est-gpu-hours", "0.1", "--cap-gpu-hours", str(args.child_cap_gpu_hours),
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

        load = lambda name: torch.load(ckpt_dir / rid(name) / "final.pt", map_location="cpu", weights_only=False)
        ckpts = {name: load(name) for name in ("cont_a", "cont_b", "resumed", "accum")}
        names = optimizer_param_names(ckpts["cont_a"]["args"])
        states = {name: named_state(c, names) for name, c in ckpts.items()}
        noise, noise_tensor = per_tensor_diff(states["cont_a"], states["cont_b"])
        resume, resume_tensor = per_tensor_diff(states["cont_a"], states["resumed"])
        grad, grad_tensor = per_tensor_diff(accumulated_gradients(common + ["--max-steps", "1"], mb),
                                            accumulated_gradients(common + ["--max-steps", "1"], mb4))
        resume_global = global_rel_diff([t for _, t in states["cont_a"]], [t for _, t in states["resumed"]])
        weights = lambda name: [t for n, t in states[name] if n.startswith("model.")]
        counters_a, counters_acc = step_counters(ckpts["cont_a"]), step_counters(ckpts["accum"])
        first, last = ra["throughput"]["first_train_loss"], ra["throughput"]["final_train_loss"]
        row = dict(optimizer=opt, lr=lr, noise_floor=noise, noise_floor_tensor=noise_tensor, resume_diff=resume,
                   resume_diff_tensor=resume_tensor, resume_diff_global_info=resume_global, grad_accum_diff=grad,
                   grad_accum_diff_tensor=grad_tensor, step_counters=counters_acc,
                   final_weight_diff_accum_info=global_rel_diff(weights("cont_a"), weights("accum")),
                   first_loss=first, final_loss=last,
                   resume_ok=resume <= max(10 * noise, args.abs_tol),
                   accum_ok=grad <= args.grad_tol and counters_acc == counters_a and len(counters_a) > 0
                   and max(counters_a) in (2 * args.k, 2 * args.k - 1),
                   learning_ok=all(map(lambda v: v == v and abs(v) != float("inf"), [first, last])) and last < first)
        row["passed"] = row["resume_ok"] and row["accum_ok"] and row["learning_ok"]
        results.append(row)
        print(json.dumps(row), flush=True)

    summary = dict(all_passed=all(r["passed"] for r in results), results=results,
                   settings=dict(vars(args), passthrough=passthrough, wandb_group=group, wandb_name=summary_name))
    (out / "correctness_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not args.no_wandb:
        import wandb
        run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group=group,
                         name=summary_name, job_type="test", config=summary["settings"])
        run.log({"checks": wandb.Table(columns=list(results[0]), data=[list(r.values()) for r in results])})
        run.summary["all_passed"] = summary["all_passed"]
        run.finish()
    sys.exit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
