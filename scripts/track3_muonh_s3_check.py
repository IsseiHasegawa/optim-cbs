"""exp03 stream M stage 3: the tools of the check job exp03-todo9-s3-check (spec 11-4a sec. 7; decisions 101-108, 112,
113). The job runs them on its compute node.

    torchrun --standalone --nproc_per_node=1 scripts/track3_muonh_s3_check.py det-run <target>
        The deterministic launch of a copy (decision 112), in the order of scripts/track3_probe.py main() without its
        probe and stop: CUBLAS_WORKSPACE_CONFIG must be :4096:8 (the job sets it before the process), then
        torch.use_deterministic_algorithms(True, warn_only=False), torch.manual_seed(1) (stage 0's PROBE_SEED=1),
        sys.argv = [target] and runpy.run_path(target, run_name="__main__"); TF32 and cuDNN are not touched. The copy's
        exit is passed on as it is. <SWEEP_OUT>/det_run_meta.json (open) gets the target and its SHA-256, the seed,
        the deterministic setting, CUBLAS_WORKSPACE_CONFIG, torch, the backend settings and the start and end times.
    python scripts/track3_muonh_s3_check.py fused --out <json> [--device cuda]
        7.2's fused check on one GPU: pass or fail, the relative differences and where they came from (decision 113).
    python scripts/track3_muonh_s3_check.py verify <job dir> [--out <json>]
        7.2's verdict from the sub-runs' records under <job dir>/<sub-run>/: (i) det_s2 and det_s3, (i') det_q_s2 and
        det_q_s3, (ii) jump_on and one_on, (iii) alg1_up and alg1_s1, simple_neg and simple_stop, and fused
        (<job dir>/s3_fused.json). The output (open) holds verdicts, counts and the kinds of reasons only: never theta,
        an estimate, n or m. The values recorded only ((i') 5, (ii) 4) go to <sub-run>/sweep/s3_check_closed.json
        (closed). Exit 0 pass; 1 a part failed (a stop condition, CLAUDE.md sec. 8; decision 106: (i') too); 2 (iii)
        unconfirmed (B never changed) or a record missing or of another form (ask the user).
"""
import argparse
import datetime
import json
import math
import os
import runpy
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_composite as COMP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402

CUBLAS = ":4096:8"
DET_SEED = 1  # stage 0's PROBE_SEED (track3_sweep_ledger.PROBE_SEED)
META_FILE = "det_run_meta.json"
CLOSED_RECORD = "s3_check_closed.json"
FUSED_FILE = "s3_fused.json"
FUSED_SEED = 20261030
FUSED_BETAS = ((0.8, 0.993629), (0.9, 0.934418))  # 1/4x's, then 4x's (sec. 7.2)
FUSED_LR, FUSED_EPS = 1e-3, 1e-10
FUSED_TOL = dict(float32=(1e-5, 1e-2), bfloat16=(1e-2, 1e-1))  # (new betas at most, old betas at least), decisions 102, 104
DP_TOL, DP_OTHER = 1e-3, 0.1
NORM_TOL = 1e-3  # (ii) 2, decision 103
EPS_SPAN = 2 * 2 ** 24 * 1e-10  # (i') 3: sqrt(v hat) below this is where eps can matter
SWITCH = dict(jump_on=[1000, 1040, 1080, 1120], one_on=[1000])  # sec. 7.2 (ii) 2
CONST_STEP = 500  # a step of constant B other than 1x (1/4x, factor 4)
LAST_ACTUAL = dict(one_on=1048576, one_off=1048576, simple_neg=1572864, simple_stop=262144)
SIMPLE = dict(simple_neg=dict(start=262144, doublings=3, end=2097152),
              simple_stop=dict(start=131072, doublings=3, end=1048576))
DET_STEP, DET_Q_STEP = 250, 1
DET_EVALS, DET_GRADS, DET_PROBE = [0, 125, 250, 300], list(range(0, 300, 25)), (2, 1)  # (i) 2, 3: steps; (m, block)
GROUP_FIELDS = ("lr", "betas", "eps", "weight_decay", "mu")
GRAD_FIELDS = ("tokens", "batch_tokens", "first_mb_tokens", "first_mb_sqsum", "batch_sqsum", "train_loss_first_mb",
               "train_loss_batch")


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- det-run (decision 112)

def det_run(target, env=None):
    """Runs target deterministically with seed 1; returns 0 when it ends (its SystemExit and exceptions pass)."""
    import torch

    import track3_sweep_common as common

    env = os.environ if env is None else env
    have = env.get("CUBLAS_WORKSPACE_CONFIG")
    if have != CUBLAS:
        raise SystemExit(f"det-run: CUBLAS_WORKSPACE_CONFIG is {have!r}, {CUBLAS} expected (set it before the process "
                         "starts)")
    start = now_text()
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.manual_seed(DET_SEED)
    out = Path(env.get("SWEEP_OUT") or Path.cwd() / "sweep")
    target = Path(target)
    sys.argv = [str(target)]
    try:
        runpy.run_path(str(target), run_name="__main__")
    finally:
        if env.get("RANK", "0") == "0" and out.is_dir():
            meta = dict(target=str(target.resolve()), target_sha256=common.sha256_file(target), seed=DET_SEED,
                        deterministic=torch.are_deterministic_algorithms_enabled(), cublas_workspace_config=have,
                        torch=torch.__version__, backend=common.backend_settings(), start_time=start,
                        end_time=now_text())
            with open(out / META_FILE, "x") as f:
                f.write(json.dumps(meta, indent=1) + "\n")
    return 0


# ----------------------------------------------------------------------------- fused (sec. 7.2, decision 113)

def fused_check(device="cuda"):
    """Two steps of fused AdamW with the betas switched between them; dict(verdict, comparisons, ...)."""
    import torch
    from torch.optim import AdamW

    start = now_text()
    gen = torch.Generator().manual_seed(FUSED_SEED)
    pa = torch.nn.Parameter(torch.ones(1000, dtype=torch.float32, device=device))
    pb = [torch.nn.Parameter(torch.ones(64, 32, dtype=torch.bfloat16, device=device)),
          torch.nn.Parameter(torch.ones(64, 32, dtype=torch.float32, device=device)),
          torch.nn.Parameter(torch.ones(64, dtype=torch.float32, device=device))]
    kw = dict(lr=FUSED_LR, betas=FUSED_BETAS[0], eps=FUSED_EPS, weight_decay=0.0, fused=True)
    opt_a = AdamW([pa], **kw)
    opt_b = AdamW([dict(params=[p]) for p in pb], **kw)
    params = [("a", pa, opt_a)] + [(f"b_g{i}", p, opt_b) for i, p in enumerate(pb)]
    grads = {name: [] for name, _, _ in params}

    def give():
        for name, p, _ in params:  # made on the CPU, rounded to the parameter's type, then moved
            g = (torch.rand(p.shape, generator=gen, dtype=torch.float32) + 0.5).to(p.dtype)
            p.grad = g.to(device)
            grads[name].append(g.to(torch.float64))

    give()
    opt_a.step()
    opt_b.step()
    p1 = pa.detach().to(device="cpu", dtype=torch.float64).clone()
    for opt in (opt_a, opt_b):
        for group in opt.param_groups:
            group["betas"] = FUSED_BETAS[1]
    give()
    opt_a.step()
    opt_b.step()
    p2 = pa.detach().to(device="cpu", dtype=torch.float64)

    def rel(x, y):
        return float((x - y).norm() / y.norm())

    (b1, b2), (c1, c2) = FUSED_BETAS
    comparisons, dtypes, ok = [], {}, True
    for name, p, opt in params:
        g1, g2 = grads[name]
        m1, v1 = (1 - b1) * g1, (1 - b2) * g1 ** 2
        want = dict(exp_avg=(c1 * m1 + (1 - c1) * g2, b1 * m1 + (1 - b1) * g2),
                    exp_avg_sq=(c2 * v1 + (1 - c2) * g2 ** 2, b2 * v1 + (1 - b2) * g2 ** 2))
        st = opt.state[p]
        dtypes[name] = str(st["exp_avg"].dtype).replace("torch.", "")
        new_max, old_min = FUSED_TOL["bfloat16" if p.dtype == torch.bfloat16 else "float32"]
        for key, (new, old) in want.items():
            got = st[key].to(device="cpu", dtype=torch.float64)
            r_new, r_old = rel(got, new), rel(got, old)
            passed = r_new <= new_max and r_old >= old_min
            ok = ok and passed
            comparisons.append(dict(param=name, dtype=str(p.dtype).replace("torch.", ""), state=key, rel_new=r_new,
                                    rel_old=r_old, new_at_most=new_max, old_at_least=old_min, passed=passed))
    g1, g2 = grads["a"]
    m2 = c1 * (1 - b1) * g1 + (1 - c1) * g2
    v2 = c2 * (1 - b2) * g1 ** 2 + (1 - c2) * g2 ** 2

    def step_of(bc1, bc2):
        return -FUSED_LR * (m2 / bc1) / ((v2 / bc2).sqrt() + FUSED_EPS)

    dp = p2 - p1
    r_cur = rel(dp, step_of(1 - c1 ** 2, 1 - c2 ** 2))
    r_first = rel(dp, step_of(1 - b1 ** 2, 1 - b2 ** 2))
    r_prod = rel(dp, step_of(1 - b1 * c1, 1 - b2 * c2))
    passed = r_cur <= DP_TOL and r_first >= DP_OTHER and r_prod >= DP_OTHER
    ok = ok and passed
    comparisons.append(dict(param="a", dtype="float32", state="delta_p", rel_current=r_cur, rel_first_betas=r_first,
                            rel_product=r_prod, current_at_most=DP_TOL, others_at_least=DP_OTHER, passed=passed))
    gpu = torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") else str(device)
    return dict(verdict="pass" if ok else "fail", comparisons=comparisons, exp_avg_dtype=dtypes,
                code_file=str(Path(__file__).resolve()), code_sha256=S3.sha256_file(__file__),
                torch=torch.__version__, gpu=gpu, device=str(device), seed=FUSED_SEED, start_time=start,
                end_time=now_text())


# ----------------------------------------------------------------------------- reading

class Missing(Exception):
    """A record is missing or of another form (exit 2)."""


def jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise Missing(f"{path.name} missing")
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise Missing(f"{path.name} has a line that is not JSON") from None
    return rows


def read_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        raise Missing(f"{path.name} missing or not JSON") from None


def load_save(path):
    import torch
    path = Path(path)
    if not path.is_file():
        raise Missing(f"save {path.parent.parent.name}/{path.name} missing")
    return torch.load(path, map_location="cpu", weights_only=True)


def dumps(v):
    """A value as JSON text, the comparison of floats by their JSON strings (sec. 7.2 (i) 2)."""
    return json.dumps(v, sort_keys=True)


class Sub:
    """One sub-run's files: <job>/<name>/sweep (SWEEP_OUT) and <job>/<name>/ckpt (the saves)."""

    def __init__(self, work, name):
        self.name, self.dir = name, Path(work) / name
        self.sweep, self.ckpt = self.dir / "sweep", self.dir / "ckpt"

    def rows(self, file, kind=None):
        rows = jsonl(self.sweep / file)
        return [r for r in rows if kind is None or r.get("kind") == kind]

    def steps(self):
        rows = jsonl(self.sweep / S3.STEPS_FILE)
        if not rows or [r["step"] for r in rows] != list(range(len(rows))):
            raise Missing(f"{self.name}: {S3.STEPS_FILE} is not one row per step from 0")
        return rows

    def json(self, file):
        return read_json(self.sweep / file)

    def save(self, step):
        return load_save(self.ckpt / f"step{step:06d}.pt")

    def write_closed(self, record):
        with open(self.sweep / CLOSED_RECORD, "w") as f:
            f.write(json.dumps(record, indent=1) + "\n")


def part(verdict, reasons=(), **counts):
    return dict(verdict=verdict, reasons=sorted(set(reasons)), **counts)


def verdict_of(reasons):
    return "fail" if reasons else "pass"


# ----------------------------------------------------------------------------- (i) and (i') (decisions 105, 106)

def adamw_keys(model_sd, groups):
    """[[model key per parameter] per AdamW group]: embed.weight, proj.weight and the vectors in model order (the copy's
    groups); the rotary buffers are not parameters."""
    params = [k for k in model_sd if ".rotary." not in k]
    keys = [["embed.weight"], ["proj.weight"], [k for k in params if model_sd[k].ndim < 2]]
    if [len(g["params"]) for g in groups] != [len(k) for k in keys]:
        raise Missing("the AdamW groups are not the copy's three")
    return keys


def matrix_keys(model_sd):
    return [k for k in model_sd if k.startswith("blocks.") and model_sd[k].ndim == 2]


def compare_saves(a, b, scale=False):
    """Reason kinds where save b is not save a: equal (scale False) or b's AdamW exp_avg and MuonH momentum 4 times,
    exp_avg_sq 16 times a's and the MuonH matrices equal (scale True; the AdamW parameters are left to eps_check)."""
    import torch
    why, n = [], 0
    ma, mb = a["model"], b["model"]
    if list(ma) != list(mb):
        return ["model keys"], 0
    keys = matrix_keys(ma) if scale else list(ma)
    for k in keys:
        n += 1
        if not torch.equal(ma[k], mb[k]):
            why.append("model tensor")
    (aa, am), (ba, bm) = a["optimizers"], b["optimizers"]
    if set(aa["state"]) != set(ba["state"]) or set(am["state"]) != set(bm["state"]):
        return why + ["optimizer state keys"], n
    for i, s in aa["state"].items():
        t = ba["state"][i]
        for key, f in (("exp_avg", 4), ("exp_avg_sq", 16), ("step", 1)):
            n += 1
            want = s[key] * f if scale and key != "step" else s[key]
            if not torch.equal(t[key], want):
                why.append(f"adamw {key}")
    for i, s in am["state"].items():
        n += 1
        if not torch.equal(bm["state"][i]["momentum"], s["momentum"] * 4 if scale else s["momentum"]):
            why.append("muonh momentum")
    if not scale:
        why += groups_differ(a, b)
    return why, n


def groups_differ(a, b):
    why = []
    for oa, ob in zip(a["optimizers"], b["optimizers"]):
        if len(oa["param_groups"]) != len(ob["param_groups"]):
            why.append("param_groups")
            continue
        for ga, gb in zip(oa["param_groups"], ob["param_groups"]):
            if any(ga.get(k) != gb.get(k) for k in GROUP_FIELDS):
                why.append("param_groups")
    if a.get("data_position") != b.get("data_position"):
        why.append("data_position")
    return why


def eps_check(a, b):
    """(i') 3: (unequal AdamW elements, all elements, how many are outside sqrt(v hat) < EPS_SPAN on a's side)."""
    import torch
    opt = a["optimizers"][0]
    keys = adamw_keys(a["model"], opt["param_groups"])
    beta2s = [g["betas"][1] for g in opt["param_groups"]]
    unequal = total = outside = 0
    for g, names, beta2 in zip(opt["param_groups"], keys, beta2s):
        for idx, k in zip(g["params"], names):
            pa, pb = a["model"][k], b["model"][k]
            v = opt["state"][idx]["exp_avg_sq"].to(torch.float64)
            if v.shape != pa.shape:
                raise Missing("an AdamW state is not its parameter's shape")
            differ = pa != pb
            vhat = v / (1 - float(beta2))
            unequal += int(differ.sum())
            total += pa.numel()
            outside += int((differ & ~(vhat.sqrt() < EPS_SPAN)).sum())
    return unequal, total, outside


def metrics_rows(sub, kinds=("eval", "lr", "grad")):
    return [{k: v for k, v in r.items() if k != "train_time_s"} for r in sub.rows("metrics.jsonl")
            if r.get("kind") in kinds]


def check_det(work):
    a, b = Sub(work, "det_s2"), Sub(work, "det_s3")
    why, n = compare_saves(a.save(DET_STEP), b.save(DET_STEP))
    ra, rb = metrics_rows(a), metrics_rows(b)
    if [dumps(r) for r in ra] != [dumps(r) for r in rb]:
        why.append("metrics rows")
    evals = [r["step"] for r in ra if r["kind"] == "eval"]
    grads = [r["step"] for r in ra if r["kind"] == "grad"]
    if evals != DET_EVALS or grads != DET_GRADS:
        why.append("metrics steps")
    pa = [r for r in a.rows("cbs_probe.jsonl") if r.get("step") == DET_STEP]
    pb = [r for r in b.rows("cbs_probe.jsonl") if r.get("step") == DET_STEP]
    if len(pa) != 1 or len(pb) != 1 or (pa[0]["m"], pa[0]["block"]["index"]) != DET_PROBE:
        raise Missing(f"no single probe row at step {DET_STEP} (m, block {DET_PROBE}) in det_s2 and det_s3")
    drop = ("seconds", "first_call", "alg1")
    if dumps({k: v for k, v in pa[0].items() if k not in drop}) != dumps({k: v for k, v in pb[0].items()
                                                                           if k not in drop}):
        why.append("probe row")
    ev = [r for r in a.rows(S3.EVENTS_FILE, "probe_step") if r.get("step") == DET_STEP]
    alg = [r for r in b.rows(S3.ALG1_FILE) if r.get("k") == 1]
    if len(ev) != 1 or len(alg) != 1 or ev[0].get("w_frob") is None:
        raise Missing(f"no single radius row at step {DET_STEP} in det_s2 or k = 1 row in det_s3")
    est = COMP.composite_R(pa[0]["matrices"], ev[0]["w_frob"], pa[0]["kappa"]["kappa_w"])
    got = alg[0]["muonh_up"]
    if (est["n"], est["m"]) != (got["n"], got["m"]):
        why.append("composite")
    return part(verdict_of(why), why, n_compared=n + len(ra) + 2)


def check_det_q(work):
    a, b = Sub(work, "det_q_s2"), Sub(work, "det_q_s3")
    why = []
    g0a = [r for r in metrics_rows(a, ("grad",)) if r["step"] == 0]
    g0b = [r for r in metrics_rows(b, ("grad",)) if r["step"] == 0]
    if len(g0a) != 1 or len(g0b) != 1:
        raise Missing("no single grad row at step 0 in det_q_s2 and det_q_s3")
    if any(dumps(g0a[0].get(k)) != dumps(g0b[0].get(k)) for k in GRAD_FIELDS):
        why.append("grad row before the normalization")
    upd_a, upd_b = g0a[0].get("update_norm") or {}, g0b[0].get("update_norm") or {}
    if dumps(upd_a.get("muonh_g0")) != dumps(upd_b.get("muonh_g0")) or "muonh_g0" not in upd_a:
        why.append("muonh update_norm")
    sa, sb = a.save(DET_Q_STEP), b.save(DET_Q_STEP)
    scaled, n = compare_saves(sa, sb, scale=True)
    why += scaled
    unequal, total, outside = eps_check(sa, sb)
    if outside:
        why.append("adamw parameter outside the eps span")
    why += groups_differ(sa, sb)
    # (i') 5, recorded only (decision 106): the closed record of det_q_s3
    late_a, late_b = a.save(DET_STEP), b.save(DET_STEP)
    import torch
    tensors = {}
    for k, x in late_a["model"].items():
        y = late_b["model"][k]
        d = (y.to(torch.float64) - x.to(torch.float64)).abs()
        tensors[k] = dict(unequal=int((x != y).sum()),
                          rel_max=float((d / x.to(torch.float64).abs().clamp(min=1e-300)).max()))
    ea = {r["step"]: r["val_loss"] for r in a.rows("metrics.jsonl", "eval")}
    eb = {r["step"]: r["val_loss"] for r in b.rows("metrics.jsonl", "eval")}
    b.write_closed(dict(kind="det_q", step=DET_STEP, tensors=tensors,
                        val_loss_diff={str(s): eb[s] - ea[s] for s in sorted(set(ea) & set(eb))},
                        adamw_update_norm=dict(det_q_s2={k: v for k, v in upd_a.items() if k != "muonh_g0"},
                                               det_q_s3={k: v for k, v in upd_b.items() if k != "muonh_g0"})))
    return part(verdict_of(why), why, n_compared=n, adamw_unequal=unequal, adamw_elements=total,
                adamw_unequal_fraction=unequal / total if total else None)


# ----------------------------------------------------------------------------- (ii) (decisions 101, 103, 107)

def switch_steps(rows):
    """The steps where B_sched changed (sec. 7.2): not step 0, not the last step's smaller B_actual."""
    return [r["step"] for prev, r in zip(rows, rows[1:]) if r["B_sched"] != prev["B_sched"]]


def tokens_end(rows, summary, T):
    last = rows[-1]
    return last["read"] + last["B_actual"] == T and summary.get("tokens") == T


def norm_ratios(trace_rows, names, step, B_actual, normalize):
    """(reason kinds, names off) of (ii) 2 at one step: after / before of each tensor's squared gradient against
    (B_1x / B_actual)^2 within NORM_TOL, a zero before only with a zero after, every tensor there."""
    rows = [r for r in trace_rows if r.get("kind") == "trace" and r.get("step") == step]
    if len(rows) != 1:
        return ["trace row missing"], []
    sq = rows[0]["sq"]
    why, off = [], []
    if set(sq) != set(names):
        why.append("tensor names")
        off += sorted(set(names) ^ set(sq))
    want = (S3.B1 / B_actual) ** 2 if normalize else 1.0
    for name in names:
        v = sq.get(name)
        if v is None:
            if name in sq:
                why.append("p.grad None")
                off.append(name)
            continue
        before, after = v
        if before == 0:
            if after != 0:
                why.append("zero before, not after")
                off.append(name)
        elif not abs(after / before / want - 1) <= NORM_TOL:
            why.append("ratio")
            off.append(name)
    return why, off


def switch_record(sub, rows, trace_rows):
    """(ii) 4, recorded only (closed): around each switch step s, the squared gradient after the normalization over
    the median of s-10..s-1, the update norm ratios over the lr ratios, the mean train loss of s..s+9 minus s-10..s-1."""
    by = {r["step"]: r for r in rows}
    total = {r["step"]: sum(v[1] for v in r["sq"].values() if v is not None)
             for r in trace_rows if r.get("kind") == "trace"}
    out = []
    for s in switch_steps(rows):
        before = [x for x in range(s - 10, s) if x in total]
        r = dict(step=s, grad_sq_ratio=total[s] / statistics.median([total[x] for x in before])
                 if s in total and before else None)
        if s - 1 in by and "update_norm" in by[s] and "update_norm" in by[s - 1]:
            r["update_over_lr"] = {g: (by[s]["update_norm"][g] / by[s - 1]["update_norm"][g])
                                   / (by[s]["lr"][g] / by[s - 1]["lr"][g]) for g in by[s]["update_norm"]}
        after = [by[x]["train_loss"] for x in range(s, s + 10) if x in by and "train_loss" in by[x]]
        prior = [by[x]["train_loss"] for x in range(s - 10, s) if x in by and "train_loss" in by[x]]
        r["train_loss_jump"] = sum(after) / len(after) - sum(prior) / len(prior) if after and prior else None
        out.append(r)
    return dict(kind="switch", sub_run=sub.name, switches=out,
                bias_ratio_max=max(x["bias_ratio"] for x in rows) if rows else None)


def finite_losses(sub, rows):
    vals = [r.get("train_loss") for r in rows]
    evals = [r["val_loss"] for r in sub.rows("metrics.jsonl", "eval")]
    return all(S3.finite(v) for v in vals) and bool(evals) and all(S3.finite(v) for v in evals)


def check_switch(work, name):
    sub = Sub(work, name)
    rows, hp, summary = sub.steps(), sub.json("hparams.json"), sub.json("summary.json")
    trace_rows = sub.rows(S3.TRACE_FILE)
    heads = [r for r in trace_rows if r.get("kind") == "names"]
    if len(heads) != 1:
        raise Missing(f"{name}: no names row in {S3.TRACE_FILE}")
    names = heads[0]["names"]
    why = []
    if not finite_losses(sub, rows):
        why.append("loss not finite")
    switches = switch_steps(rows)
    if switches != SWITCH[name]:
        why.append("switch steps")
    targets = sorted(set(switches) | {rows[-1]["step"], CONST_STEP})
    off = set()
    for s in targets:
        if s >= len(rows):
            why.append("step missing")
            continue
        w, bad = norm_ratios(trace_rows, names, s, rows[s]["B_actual"], hp.get("normalize"))
        why += w
        off |= set(bad)
    if not tokens_end(rows, summary, hp["tokens"]):
        why.append("tokens")
    if name in LAST_ACTUAL and rows[-1]["B_actual"] != LAST_ACTUAL[name]:
        why.append("last B_actual")
    sub.write_closed(switch_record(sub, rows, trace_rows))
    return part(verdict_of(why), why, n_steps=len(rows), n_switches=len(switches), n_targets=len(targets),
                tensors_off=len(off), names_off=sorted(off))


def record_switch_off(work, name):
    """The *_off runs: (ii) 4 only, in their closed record."""
    sub = Sub(work, name)
    rows = sub.steps()
    sub.write_closed(switch_record(sub, rows, sub.rows(S3.TRACE_FILE)))
    return dict(written=CLOSED_RECORD, n_steps=len(rows))


# ----------------------------------------------------------------------------- (iii) and simple

def batch_rules(rows, T):
    """Reason kinds of the rules every stage-3 run keeps: B_sched a multiple of 65,536 in 1/4x..4x, B_actual = B_sched
    but at the last step, the tokens adding up to T."""
    why = []
    if any(r["B_sched"] % S3.MB_TOKENS or not S3.B_MIN <= r["B_sched"] <= S3.B_MAX for r in rows):
        why.append("B_sched out of the rules")
    if any(r["B_actual"] != r["B_sched"] for r in rows[:-1]) or rows[-1]["B_actual"] != min(
            rows[-1]["B_sched"], T - rows[-1]["read"]):
        why.append("B_actual")
    if any(b["read"] != a["read"] + a["B_actual"] for a, b in zip(rows, rows[1:])) or rows[0]["read"] != 0:
        why.append("read")
    return why


def check_alg1(work, name):
    sub = Sub(work, name)
    rows, hp, summary = sub.steps(), sub.json("hparams.json"), sub.json("summary.json")
    T = hp["tokens"]
    alg = sub.rows(S3.ALG1_FILE)
    theta = float(S3.plan_value(hp["plan_path"], hp["plan_key"]))
    why = batch_rules(rows, T)
    statuses = {}
    for r in alg:
        statuses[r.get("point_status")] = statuses.get(r.get("point_status"), 0) + 1
    if [(r["m"], r["block"]) for r in alg] != [(2, 1), (4, 3)]:
        why.append("probe points")
    if not tokens_end(rows, summary, T):
        why.append("tokens")
    if any(b["B_sched"] < a["B_sched"] for a, b in zip(rows, rows[1:])):
        why.append("B_sched decreased")
    changes = switch_steps(rows)
    probe_steps = [r["step"] for r in alg]
    if any(s not in probe_steps for s in changes):
        why.append("change outside a probe")
    for r in alg:
        s = r["step"]
        est = r.get(hp["estimator"]) or {}
        before = rows[s - 1]["B_sched"] if s > 0 else S3.B_MIN
        usable = (S3.eligible(r["read"], T) and r.get("point_status") not in ("invalid", "error")
                  and r.get("radius_ok") is True and S3.finite(est.get("n")) and S3.finite(est.get("m"))
                  and est["m"] > 0)
        want = S3.next_batch(est["n"], est["m"], theta, before) if usable else before
        if r.get("B_before") != before or rows[s]["B_sched"] != want:
            why.append("B after a probe")
    del theta
    out = dict(n_probes=len(alg), probe_status=statuses, n_changes=len(changes))
    if why:
        return part("fail", why, **out)
    if not changes:
        return part("unconfirmed", ["B never changed"], **out)
    return part("pass", **out)


def check_simple(work, name):
    sub = Sub(work, name)
    rows, hp, summary = sub.steps(), sub.json("hparams.json"), sub.json("summary.json")
    T, want = hp["tokens"], SIMPLE[name]
    taus = S3.simple_schedule(hp["t0"], T)
    why = batch_rules(rows, T)
    B, done = S3.B_MIN, (0, False)
    for r in rows:
        n, done = S3.simple_next(r["read"], T, done, taus)
        B *= 2 ** n
        if r["B_sched"] != B:
            why.append("B_sched against the schedule")
            break
    changes = switch_steps(rows)
    if rows[0]["B_sched"] != want["start"] or len(changes) != want["doublings"] or rows[-1]["B_sched"] != want["end"]:
        why.append("doublings")
    if rows[-1]["B_actual"] != LAST_ACTUAL[name]:
        why.append("last B_actual")
    if not tokens_end(rows, summary, T):
        why.append("tokens")
    grads = sub.rows("metrics.jsonl", "grad")
    evals = sub.rows("metrics.jsonl", "eval")
    if not (grads and evals and all(S3.finite(g.get("train_loss_batch")) and S3.finite(g.get("train_loss_first_mb"))
                                    for g in grads) and all(S3.finite(e["val_loss"]) for e in evals)):
        why.append("loss not finite")
    return part(verdict_of(why), why, n_steps=len(rows), n_changes=len(changes))


def check_fused(work):
    out = read_json(Path(work) / FUSED_FILE)
    if out.get("verdict") not in ("pass", "fail"):
        raise Missing(f"{FUSED_FILE} has no verdict")
    return part(out["verdict"], [c["state"] for c in out.get("comparisons", []) if not c.get("passed")],
                n_comparisons=len(out.get("comparisons", [])))


# ----------------------------------------------------------------------------- the clock (sec. 10 E)

def clock_by_interval(work, name):
    """Per interval of s3_summary.json's dn: the median SM clock and power of gpu_clock.csv between its steps' times
    (recorded beside the Delta_n flags, never a condition)."""
    sub = Sub(work, name)
    rows, dn = sub.steps(), sub.json(S3.SUMMARY_FILE).get("dn") or []
    samples = []
    path = sub.dir / "gpu_clock.csv"
    for line in (path.read_text().splitlines() if path.is_file() else []):
        f = [x.strip() for x in line.split(",")]
        try:
            t = time.mktime(time.strptime(f[0].split(".")[0], "%Y/%m/%d %H:%M:%S"))
            samples.append((t, float(f[1]), float(f[3])))
        except (ValueError, IndexError):
            continue
    out = []
    for d in dn:
        lo, hi = rows[d["first_step"]]["wall"], rows[d["last_step"]]["wall"]
        inside = [s for s in samples if lo <= s[0] <= hi]
        out.append(dict(B=d["B"], first_step=d["first_step"], last_step=d["last_step"], flag=d["flag"],
                        rel_diff=d["rel_diff"], n_samples=len(inside),
                        sm_clock_median=statistics.median(s[1] for s in inside) if inside else None,
                        power_median=statistics.median(s[2] for s in inside) if inside else None))
    return out


# ----------------------------------------------------------------------------- verify

PARTS = (("det", check_det), ("det_q", check_det_q), ("switch_jump_on", lambda w: check_switch(w, "jump_on")),
         ("switch_one_on", lambda w: check_switch(w, "one_on")), ("alg1_up", lambda w: check_alg1(w, "alg1_up")),
         ("alg1_s1", lambda w: check_alg1(w, "alg1_s1")), ("simple_neg", lambda w: check_simple(w, "simple_neg")),
         ("simple_stop", lambda w: check_simple(w, "simple_stop")), ("fused", check_fused))
RECORD_ONLY = ("jump_off", "one_off")
CLOCK_SUBS = ("jump_on", "jump_off", "one_on", "one_off", "simple_neg", "simple_stop", "alg1_up", "alg1_s1")


def verify(work):
    """(output, exit code) of sec. 7.2."""
    start = now_text()
    parts = {}
    for key, fn in PARTS:
        try:
            parts[key] = fn(work)
        except Missing as e:
            parts[key] = part("missing", [str(e)])
        except Exception as e:  # noqa: BLE001 - a record of another form is asked about, not passed
            parts[key] = part("missing", [f"{type(e).__name__}"])
    records = {}
    for name in RECORD_ONLY:
        try:
            records[name] = record_switch_off(work, name)
        except Exception as e:  # noqa: BLE001
            records[name] = dict(written=None, error=type(e).__name__)
    clocks = {}
    for name in CLOCK_SUBS:
        try:
            clocks[name] = clock_by_interval(work, name)
        except Exception as e:  # noqa: BLE001 - recorded only
            clocks[name] = dict(error=type(e).__name__)
    verdicts = [p["verdict"] for p in parts.values()]
    code = 1 if "fail" in verdicts else (2 if any(v in ("missing", "unconfirmed") for v in verdicts) else 0)
    out = dict(verdict={0: "pass", 1: "fail", 2: "ask"}[code], exit=code, parts=parts, records_only=records,
               dn_clock=clocks, code_file=str(Path(__file__).resolve()), code_sha256=S3.sha256_file(__file__),
               start_time=start, end_time=now_text())
    return out, code


def summary_lines(out):
    lines = []
    for key, p in out["parts"].items():
        counts = " ".join(f"{k} {v}" for k, v in p.items() if k not in ("verdict", "reasons", "names_off",
                                                                         "probe_status"))
        lines.append(f"{key}: {p['verdict']}" + (f" {counts}" if counts else "")
                     + (f" ({'; '.join(p['reasons'])})" if p["reasons"] else ""))
    lines.append(f"overall: {out['verdict']} (exit {out['exit']})")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("det-run")
    p.add_argument("target")
    p = sub.add_parser("fused")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("verify")
    p.add_argument("work")
    p.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.cmd == "det-run":
        return det_run(args.target)
    if args.cmd == "fused":
        out = fused_check(args.device)
        with open(args.out, "x") as f:
            f.write(json.dumps(out, indent=1) + "\n")
        print(f"fused: {out['verdict']} ({args.out})")
        return 0 if out["verdict"] == "pass" else 1
    out, code = verify(args.work)
    text = json.dumps(out, indent=1) + "\n"
    if args.out:
        with open(args.out, "x") as f:
            f.write(text)
    for line in summary_lines(out):
        print(line, file=sys.stderr if not args.out else sys.stdout)
    if not args.out:
        sys.stdout.write(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
