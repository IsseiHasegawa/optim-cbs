"""exp03 TODO11 (todo/todo11.md): the 4.2 check of spec 13-3 sec. 3, eight 8,192-sequence probes against the
65,536-sequence reference at two saves of TODO8's first runs.

    cd <work dir with data/fineweb10B> && CHECK42_OUT=<new dir> \
        torchrun --standalone --nproc_per_node=1 scripts/track3_cbs_check42.py

For each point of track3_check42_ledger.POINTS, in order (P1, P2): read the save named by the parent's save line
(TODO7's load_point, which checks its SHA-256 and the training code's), measure the val loss as TODO7 does, then run
the 65,536 sequences of TODO7's train region as 8,192 microbatches of 8 sequences through spec 13-2's probe_grads. One
backward feeds two sums: probe q (microbatches 1,024q .. 1,024q + 1,023, each its own group of b = 8, R = 1,024),
whose values are taken and whose sums are dropped as soon as it is full, and the reference (8 consecutive microbatches
summed into one group of b = 64, R = 1,024, TODO7's layout; halves = probes 0-3 and 4-7). The reference is checked
against TODO7's record of the same point. One JSON per point in CHECK42_OUT (point_step<step>.json).
The data loader, the model and the checks of the save come from scripts/track3_gns_probe.py (imported, not copied);
the estimators are spec 13-2's (scripts/track3_cbs_probe.py).
Stop conditions (todo11.md; exit 2, the JSON of the points before are kept and CHECK42_OUT/stopped.json says why):
NaN or Inf (spec 13-2's ProbeError included), a SHA-256 that differs, a val loss more than 5e-4 from TODO7's, a
covariance eigenvalue below -1e-10 x its largest (composite2's invalid), a reference more than 1% from TODO7's in any
of its five sums, a train region that differs, a save that cannot be read.
"""
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_check42_ledger as L  # noqa: E402
import track3_gns_probe as G  # noqa: E402
import track3_sweep_common as sweep  # noqa: E402

KNOWN = ("CHECK42_OUT",)
SEQ = G.SEQ
# Spec 13-3 sec. 3.2 steps 4-5: 8 probes of 1,024 microbatches of 8 sequences; the reference sums 8 microbatches
LAYOUT = dict(mb_seq=8, probes=8, probe_groups=1024, ref_k=8)
BETA = 0.95  # composite2's beta: for the kappa record only (B_core does not depend on it)
VAL_MATCH = 5e-4  # todo11.md: |val loss - TODO7's|
TODO7_MATCH = 0.01  # todo11.md: the relative difference of each of the reference's five sums from TODO7's
EXIT_STOP = 2


class Check42Stop(G.ProbeStop):
    """A stop condition of todo11.md, with the values behind it (written to stopped.json)."""

    def __init__(self, reason, details=None):
        super().__init__(reason)
        self.details = details


# ----------------------------------------------------------------------------- inputs (sec. 3.1)

def load_env(env=None):
    env = os.environ if env is None else env
    unknown = sorted(k for k in env if k.startswith("CHECK42_") and k not in KNOWN)
    if unknown:
        raise SystemExit(f"check42: unknown variables {unknown} (known: {', '.join(KNOWN)})")
    if not env.get("CHECK42_OUT"):
        raise SystemExit("check42: CHECK42_OUT is required")
    out = Path(env["CHECK42_OUT"])
    if out.exists():
        raise SystemExit(f"check42: CHECK42_OUT {out} exists; it is not reused")
    return dict(out=out)


def check_code():
    """The training's three files (TODO7's check) and the TODO7 probe and the modules of specs 13-1 and 13-2 have the
    SHA-256 of spec 13-3 sec. 1; returns the SHA-256 of every file the measurement stands on, itself included."""
    G.check_code()
    got = {rel: sweep.sha256_file(L.REPO / rel) for rel in L.CODE_SHA256}
    if got != L.CODE_SHA256:
        raise Check42Stop(f"files differ from spec 13-3 sec. 1: "
                          f"{sorted(k for k in got if got[k] != L.CODE_SHA256[k])}", details=got)
    return {L.MEASURE: sweep.sha256_file(Path(__file__)), **got}


def data_region(device, load_shard=None):
    """TODO7's train region on the device, (inputs int32, targets int64) as sequences x 1024, and its record; a stop if
    its SHA-256 is not TODO7's."""
    inputs, targets, record = G.train_region(load_shard or G._load_data_shard)
    if record["sha256"] != L.DATA_SHA256:
        raise Check42Stop(f"the train region has SHA-256 {record['sha256']}, TODO7's is {L.DATA_SHA256}",
                          details=record)
    inputs = inputs.to(device=device, dtype=torch.int32).view(-1, SEQ)
    targets = targets.to(device=device, dtype=torch.int64).view(-1, SEQ)
    return inputs, targets, record


def check_val(value, todo7):
    """|val loss - TODO7's| <= VAL_MATCH, else a stop."""
    diff = value - todo7
    rec = dict(todo7_val_loss=todo7, diff=diff, limit=VAL_MATCH)
    if not (math.isfinite(value) and abs(diff) <= VAL_MATCH):
        raise Check42Stop(f"val loss {value} differs from TODO7's {todo7} by {diff} (limit {VAL_MATCH})", details=rec)
    return rec


# ----------------------------------------------------------------------------- the estimates (sec. 3.2 steps 4-6)

CORE = ("N", "N_s1")


def values(sums, weights, names, K, what):
    """composite2 of full sums (spec 13-2 sec. 5) with the seconds of its decompositions; a stop if a covariance is
    invalid (an eigenvalue ratio below -1e-10) or a sum is not finite."""
    timer = E.Timer()
    t0 = time.perf_counter()
    est = P.composite2(P.matrix_values2(sums, weights, names=names, timer=timer), sums.R, sums.b, BETA, K)
    sec = dict(decomposition=timer.seconds.get("svd", 0.0), estimate=time.perf_counter() - t0)
    if est["invalid"]:
        raise Check42Stop(f"{what}: {est['invalid_reason']}")
    core = {k: est[k] for k in CORE}
    core.update({f"{k}_D": est["muonh"][k]["D"] for k in P.FORMS})
    core.update({f"s1_{k}_D": est["s1"][k]["D"] for k in P.S1_FORMS})
    core.update(tr_sigma=est["simple"]["tr_sigma"], grad_sq=est["simple"]["grad_sq"])
    bad = {k: v for k, v in core.items() if not math.isfinite(v)}
    if bad:
        raise Check42Stop(f"{what}: not finite: {bad}")
    est["seconds"] = sec
    return est


def accumulate(model, params, names, inputs, targets, K, timer, layout=LAYOUT, keep=None):
    """Spec 13-3 sec. 3.2 steps 4-5: one probe_grads pass over the region feeding probe q (k = 1, b = mb_seq,
    R = probe_groups) and the reference (k = ref_k, b = ref_k mb_seq). A probe's values are taken when it is full and its
    sums are then dropped (keep(q, sums), for the tests, sees them first). The arithmetic is spec 13-2 feed_many's: the
    k gradients of a group added in order, then divided by b. Returns ([probe values], reference values)."""
    mb, n_probes, groups, ref_k = layout["mb_seq"], layout["probes"], layout["probe_groups"], layout["ref_k"]
    n_mb = n_probes * groups
    if inputs.shape[0] != n_mb * mb or n_mb % ref_k:
        raise ValueError(f"{inputs.shape[0]} sequences: {n_probes} probes of {groups} microbatches of {mb} expected")
    shapes = [tuple(p.shape) for p in params]
    ref = P.MuonHSums2(shapes, n_mb // ref_k, mb * ref_k)
    probes, probe, acc, held, j = [], None, None, 0, -1
    grads_iter = P.probe_grads(model, params, inputs, targets, mb, names=names, timer=timer)
    try:
        for j, grads in enumerate(grads_iter):
            t0 = time.perf_counter()
            if j % groups == 0:
                probe = P.MuonHSums2(shapes, groups, mb)
            probe.add_group([g / probe.b for g in grads])
            acc = list(grads) if acc is None else [a + g for a, g in zip(acc, grads)]
            held += 1
            if held == ref_k:
                ref.add_group([a / ref.b for a in acc])
                acc, held = None, 0
            E._sync(grads[0])
            P._add(timer, "copy_accumulate", t0)
            if (j + 1) % groups == 0:
                q = j // groups
                if keep is not None:
                    keep(q, probe)
                est = values(probe, params, names, K, f"probe {q}")
                est.update(q=q, microbatches=[q * groups, (q + 1) * groups - 1])
                probes.append(est)
                probe = None  # the sums of a probe are dropped (GPU memory)
    finally:
        grads_iter.close()
    if j + 1 != n_mb or len(probes) != n_probes or ref.count != ref.R or held:
        raise ValueError(f"{j + 1} microbatches, {len(probes)} probes, {ref.count} reference groups")
    return probes, values(ref, params, names, K, "the reference")


def todo7_check(ref, todo7):
    """Spec 13-3 sec. 3.2 step 6: the reference's five sums against TODO7's record of the point; a stop if any differs
    by more than TODO7_MATCH (relative). Returns the record with all five relative differences."""
    got = dict(num_s1_seq=ref["N_s1"], den_s1=ref["s1"]["d0"]["D"], d_low=ref["s1"]["di"]["D"],
               tr_sigma=ref["simple"]["tr_sigma"], grad_sq=ref["simple"]["grad_sq"])
    rel = {k: abs(got[k] - todo7[k]) / abs(todo7[k]) for k in todo7}
    rec = dict(values=got, todo7=dict(todo7), rel_diff=rel, limit=TODO7_MATCH)
    over = {k: v for k, v in rel.items() if not v <= TODO7_MATCH}
    if over:
        raise Check42Stop(f"the reference differs from TODO7's by more than {TODO7_MATCH:.0%}: {over}", details=rec)
    return rec


# ----------------------------------------------------------------------------- one point (sec. 3.2)

def measure(pt, model, region, val, base, first_call):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    path, rec = G.parent_ledger(os.environ["PROJECT"], pt["parent_run_id"])
    if (rec.get("job_id"), rec.get("batch_tokens"), rec.get("train_steps")) != (
            pt["parent_job_id"], pt["batch_tokens"], pt["train_steps"]):
        raise Check42Stop(f"{path}: job, batch and K {rec.get('job_id')}, {rec.get('batch_tokens')}, "
                          f"{rec.get('train_steps')}; {pt['parent_job_id']}, {pt['batch_tokens']}, "
                          f"{pt['train_steps']} expected")
    lines = [s for s in rec.get("saves") or [] if s.get("step") == pt["step"]]
    if len(lines) != 1:
        raise Check42Stop(f"{path}: {len(lines)} save lines of step {pt['step']}")
    line = lines[0]
    if line.get("sha256") != pt["save_sha256"]:
        raise Check42Stop(f"the save line of step {pt['step']} says SHA-256 {line.get('sha256')}, spec 13-3 sec. 1 "
                          f"says {pt['save_sha256']}")
    save_path = Path(line["path"])
    sd, t_load = G.timed(lambda: G.load_point(save_path, line["sha256"], pt["step"]))
    _, t_copy = G.timed(lambda: model.load_state_dict(sd, strict=True))
    del sd
    v, t_val = G.timed(lambda: G.val_loss(model, *val))
    val_check = check_val(v, pt["todo7_val_loss"])
    names, params = G.muon_matrices(model)
    model.train()  # as TODO7's gradients
    timer = E.Timer()
    t0 = time.perf_counter()
    probes, ref = accumulate(model, params, names, region[0], region[1], pt["step"] + 1, timer, layout=LAYOUT)
    t_grad = time.perf_counter() - t0
    t7 = todo7_check(ref, pt["todo7"])
    sec = timer.seconds
    seconds = dict(load=t_load + t_copy, val_loss=t_val, forward_backward=sec.get("forward_backward", 0.0),
                   copy_accumulate=sec.get("copy_accumulate", 0.0),
                   decomposition_probes=[p["seconds"]["decomposition"] for p in probes],
                   decomposition_reference=ref["seconds"]["decomposition"],
                   estimate_probes=[p["seconds"]["estimate"] for p in probes],
                   estimate_reference=ref["seconds"]["estimate"], gradients_and_estimates=t_grad,
                   total=time.perf_counter() - t_start)
    out = dict(base, point=pt["name"], label=pt["label"], parent_run_id=pt["parent_run_id"],
               parent_job_id=pt["parent_job_id"], parent_ledger=str(path), batch_tokens=pt["batch_tokens"],
               train_steps=pt["train_steps"], step=pt["step"], j=pt["j"], save_path=str(save_path),
               save_sha256=line["sha256"], val_loss=v, val_loss_check=val_check, beta=BETA, K=pt["step"] + 1,
               probes=probes, reference=ref, todo7_check=dict(t7, todo7_job=pt["todo7_job"],
                                                              todo7_file=f"point_step{pt['step']:06d}.json"),
               seconds=seconds,
               max_memory_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
               first_call=first_call)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def write_json(path, obj):
    with open(path, "x") as f:
        f.write(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def main():
    cfg = load_env()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    cfg["out"].mkdir(parents=True)
    done = []
    try:
        code = check_code()
        inputs, targets, region = data_region(device)
        val = next(G.distributed_data_generator(G.VAL_PATTERN, G.VAL_TOKENS))
        model = G.GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
        model.compile(dynamic=False)
        base = dict(todo="todo11", data_region=region, precision="bf16 forward (as the training)",
                    layout=dict(LAYOUT, probe_sequences=LAYOUT["probe_groups"] * LAYOUT["mb_seq"],
                                reference_sequences=LAYOUT["probes"] * LAYOUT["probe_groups"] * LAYOUT["mb_seq"],
                                reference_b=LAYOUT["ref_k"] * LAYOUT["mb_seq"]),
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(device), hostname=socket.gethostname(),
                    code_sha256=code)
        for k, pt in enumerate(L.POINTS):
            point = measure(pt, model, (inputs, targets), val, base, first_call=k == 0)
            write_json(cfg["out"] / f"point_step{pt['step']:06d}.json", point)
            done.append(point)
            r = point["reference"]
            print(f"check42: {pt['name']} step {pt['step']}: val loss {point['val_loss']:.6f}, reference N "
                  f"{r['N']:.6g} sum c D0 {r['muonh']['d0t0']['D']:.6g}, max TODO7 rel diff "
                  f"{max(point['todo7_check']['rel_diff'].values()):.2e}, {point['seconds']['total']:.1f} s, "
                  f"max memory {point['max_memory_allocated_bytes'] / 2 ** 30:.1f} GiB", flush=True)
    except (G.ProbeStop, P.ProbeError) as e:
        write_json(cfg["out"] / "stopped.json", dict(reason=f"{type(e).__name__}: {e}",
                                                     details=getattr(e, "details", None),
                                                     points_written=[p["step"] for p in done]))
        print(f"check42: STOP: {e}", file=sys.stderr)
        return EXIT_STOP
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
