"""Spec 9-1 (track B T1) core: one native step from a fixed checkpoint state (protocol sec. 9A) and its local progress.

The probe data (spec sec. 3), the state and its per-probe load (sec. 4.1), the gradient, the step, the actual-loss
progress and the inner products (sec. 2, 4.2), the curvature (sec. 4.3) and the checks V1, V2, V3 and V5 (sec. 5).
scripts/train.py is imported as T and used as it is (F14); nothing in it or in the optimizers changes.
"""
import copy
import math
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import train as T  # noqa: E402

# ----------------------------------------------------------------------------- probe data (spec 9-1 sec. 3)

P_END = 5_228_544  # pool = permutation positions >= P_END (F12: the largest 8x consumption over the B grid)
GRID = (8, 16, 64, 256, 512, 1024, 2048, 4096)
PROBES_PER_B = 128
REF_SLOT, HALF_SLOT, N_REF_MAX = 16_384, 8_192, 8
# name: (pool offset, size); the probes block holds a sub-block of capacity 128 x B per grid B, in grid order.
BLOCKS = dict(E_sel=(0, 8_192), E_eval=(8_192, 16_384), G=(24_576, 16_384), H=(40_960, 4_096), ref=(45_056, 196_608),
              probes=(241_664, 1_027_072))
ASSIGNED_END = 1_268_736  # T2 and T3 set their own rules for the rest
MATRIX_BLOCK = 3  # spec 9-1 sec. 8 Q1: block 3 of 8
MATRICES = ("qkv", "proj", "w1", "w2")
CURVATURE_KIND = dict(hvp="hessian_hvp_fp32_math", fd="hessian_fd")


class DataError(Exception):
    """The probe data cannot be laid out or is not there (the job stops before any GPU work, exit 2)."""


def probe_start(b):
    if b not in GRID:
        raise DataError(f"B = {b} is not in the grid {GRID} (spec 9-1 sec. 3)")
    return BLOCKS["probes"][0] + PROBES_PER_B * sum(x for x in GRID if x < b)


def probe_span(b, i):
    """(block, pool offset, length) of probe i at B."""
    if not 0 <= i < PROBES_PER_B:
        raise DataError(f"probe index {i} is outside 0..{PROBES_PER_B - 1}")
    return ("probes", probe_start(b) + i * b, b)


def block_span(name, n):
    """The first n sequences of E_sel, E_eval or H."""
    start, size = BLOCKS[name]
    if not 0 < n <= size:
        raise DataError(f"{name}: {n} sequences, the block holds {size}")
    return (name, start, n)


def g_spans(n):
    """G1 and G2: n / 2 sequences from the start of each half of the G block."""
    start, size = BLOCKS["G"]
    if n <= 0 or n % 2 or n // 2 > size // 2:
        raise DataError(f"|G| = {n} must be even and at most {size}")
    return ("G1", start, n // 2), ("G2", start + size // 2, n // 2)


def ref_span(k, b_ref, half):
    """Reference batch k at B_ref (slot k x 16,384) or at B_ref / 2 (slot 131,072 + k x 8,192)."""
    start = BLOCKS["ref"][0]
    if not 0 <= k < N_REF_MAX:
        raise DataError(f"reference batch {k} is outside 0..{N_REF_MAX - 1}")
    if b_ref % 2 or not 0 < b_ref <= REF_SLOT:
        raise DataError(f"B_ref = {b_ref} must be even and at most {REF_SLOT}")
    if half:
        return ("ref_half", start + N_REF_MAX * REF_SLOT + k * HALF_SLOT, b_ref // 2)
    return ("ref", start + k * REF_SLOT, b_ref)


def spans_overlap(a, b):
    return a[1] < b[1] + b[2] and b[1] < a[1] + a[2]


def role_overlaps(spans):
    """V7: pairs of (role, span) whose sequences overlap although their roles differ."""
    out = []
    for i, (ra, a) in enumerate(spans):
        for rb, b in spans[i + 1:]:
            if ra != rb and spans_overlap(a, b):
                out.append((ra, a, rb, b))
    return out


def consumption(args, n_params):
    """Sequences the parent run takes over its horizon (S x B, or max_steps x B with OT = 0)."""
    S, _ = T.horizon_steps(n_params, args.global_batch, args.seq_len, args.horizon_ot, args.decay_frac)
    return max(S or 0, args.max_steps or 0) * args.global_batch


def check_pool(n_seq, run_consumption, end):
    """Refuses a pool below the run's consumption or shorter than the offsets used (spec 9-1 sec. 3)."""
    if run_consumption > P_END:
        raise DataError(f"the run consumes {run_consumption} sequences, beyond the pool start {P_END}")
    if n_seq - P_END < end:
        raise DataError(f"train.bin holds {n_seq} sequences: the pool has {max(n_seq - P_END, 0)}, the probes need "
                        f"{end}")


class PoolView:
    """Pool sequences start..start + n_seq - 1 as a TokenStream-like source: gather(local index) reads the run's
    permutation at P_END + start + index. T.evaluate reads data.gather(np.arange(n)) (F13), so passing a view makes it
    read the pool, not the first file positions."""

    def __init__(self, stream, span):
        self.stream, self.span = stream, span
        self.start, self.n_seq = span[1], span[2]

    def ids(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_seq):
            raise IndexError(f"index outside the {self.n_seq} sequences of {self.span}")
        return self.stream.order[P_END + self.start + idx]

    def gather(self, idx):
        return self.stream.gather(self.ids(idx))

    def batch(self, n=None):
        return self.gather(np.arange(self.n_seq if n is None else n))


def run_batch(stream, cursor, b):
    """The run's own next batch after a checkpoint (train.py take): order[cursor:cursor + B]."""
    return stream.gather(stream.order[cursor:cursor + b])


# ----------------------------------------------------------------------------- state (spec 9-1 sec. 4.1)

def train_arg_keys():
    """Every argument key train.py's parse_args gives."""
    argv = ["--experiment", "exp02", "--role", "test", "--seed", "0", "--seed-role", "test", "--horizon-ot", "0",
            "--est-gpu-hours", "1", "--cap-gpu-hours", "1", "--wandb-group", "exp02-keys", "--global-batch", "1",
            "--micro-batch", "1", "--optimizer", "adamw", "--lr", "1", "--max-steps", "1"]
    return set(vars(T.parse_args(argv)))


def check_args(saved):
    missing = sorted(train_arg_keys() - set(saved))
    if missing:
        raise DataError(f"the checkpoint's arguments lack {missing}")


def apply_mode(deterministic):
    """train.py 1077-1082, once per process (spec 9-1 sec. 4.4: never switched inside a process)."""
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = not deterministic
    torch.backends.cudnn.allow_tf32 = not deterministic


def micro_for(b, micro):
    """m_B = min(B, the run's micro-batch); B must be a multiple of it (spec 9-1 sec. 2)."""
    m = min(b, micro)
    if m <= 0 or b % m:
        raise DataError(f"B = {b} is not a multiple of its micro-batch {m}")
    return m


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def differences(live, ref, path):
    """Where two values differ, for V1 and V2: dict keys, tensor dtype, shape, stride and values (torch.equal), and
    non-tensor values. ref may sit on another device (V1 compares with the CPU checkpoint)."""
    if torch.is_tensor(live) or torch.is_tensor(ref):
        if not (torch.is_tensor(live) and torch.is_tensor(ref)):
            return [f"{path}: tensor against {type(ref if torch.is_tensor(live) else live).__name__}"]
        for what, a, b in (("dtype", live.dtype, ref.dtype), ("shape", tuple(live.shape), tuple(ref.shape)),
                           ("stride", live.stride(), ref.stride())):
            if a != b:
                return [f"{path}: {what} {a} against {b}"]
        if not torch.equal(live, ref if ref.device == live.device else ref.to(live.device)):
            return [f"{path}: values differ"]
        return []
    if isinstance(live, dict) and isinstance(ref, dict):
        if set(live) != set(ref):
            return [f"{path}: keys {sorted(map(str, set(live) ^ set(ref)))} in one only"]
        return [d for k in live for d in differences(live[k], ref[k], f"{path}.{k}")]
    if isinstance(live, (list, tuple)) and isinstance(ref, (list, tuple)):
        if type(live) is not type(ref) or len(live) != len(ref):
            return [f"{path}: {type(live).__name__} of {len(live)} against {type(ref).__name__} of {len(ref)}"]
        return [d for i, (a, b) in enumerate(zip(live, ref)) for d in differences(a, b, f"{path}.{i}")]
    if isinstance(live, np.ndarray) and isinstance(ref, np.ndarray):  # the numpy RNG state
        return [] if live.dtype == ref.dtype and np.array_equal(live, ref) else [f"{path}: array differs"]
    if type(live) is not type(ref) or live != ref:
        return [f"{path}: {live!r} against {ref!r}"]
    return []


def storages(obj):
    """(device, storage address) of every non-empty tensor in nested dicts and lists."""
    if torch.is_tensor(obj):
        return {(str(obj.device), obj.untyped_storage().data_ptr())} if obj.numel() else set()
    if isinstance(obj, dict):
        return set().union(*(storages(v) for v in obj.values())) if obj else set()
    if isinstance(obj, (list, tuple)):
        return set().union(*(storages(v) for v in obj)) if obj else set()
    return set()


def non_finite(tensors, path):
    """Dotted names of the tensors (nested dicts and lists) with a NaN or Inf entry."""
    if torch.is_tensor(tensors):
        return [] if not tensors.is_floating_point() or bool(torch.isfinite(tensors).all()) else [path]
    if isinstance(tensors, dict):
        return [x for k, v in tensors.items() for x in non_finite(v, f"{path}.{k}")]
    if isinstance(tensors, (list, tuple)):
        return [x for i, v in enumerate(tensors) for x in non_finite(v, f"{path}.{i}")]
    return []


class State:
    """One checkpoint: its model and optimizer built as train.py builds them, loaded again before every probe."""

    def __init__(self, path, device, ckpt=None):
        # Spec 9-1 sec. 13 Q1: the compiled KL-SOAP functions guard on the optimizer instance, so each checkpoint
        # starts from the compile state of a new process (otherwise the recompile limit is reached, V8).
        torch._dynamo.reset()
        self.path, self.device = str(path), device
        self.ckpt = ckpt if ckpt is not None else torch.load(path, map_location="cpu", weights_only=False)
        check_args(self.ckpt["args"])
        a = self.args = Namespace(**self.ckpt["args"])
        self.u, self.cursor = self.ckpt["step"], self.ckpt["cursor"]
        self.model = T.GPT(a.vocab, a.d_model, a.n_layer, a.n_head, a.d_ff, a.seq_len).to(device)
        self.names = [n for n, _ in self.model.named_parameters()]
        self.params = [p for _, p in self.model.named_parameters()]
        self.n_params = sum(p.numel() for p in self.params)
        self.opt, self.routing = T.build_optimizer(self.model, a)
        self.base_lrs = [g["lr"] for g in self.opt.param_groups]  # F4: from the freshly built optimizer, before a load
        self.S, self.K = T.horizon_steps(self.n_params, a.global_batch, a.seq_len, a.horizon_ot, a.decay_frac)
        self.multiplier = T.lr_multiplier(self.u + 1, a.warmup_steps, self.S, self.K, a.final_lr_frac)
        self.eta0 = a.lr * self.multiplier  # spec 9-1 sec. 2: one scalar, so the group LR ratios stay inside u
        self.amp = a.precision == "bf16"
        self.fwd = torch.compile(self.model) if a.compile else self.model
        # spec 9-1 sec. 4.4 and 13 L: a compiled copy for the evaluation where the run compiled (P5's --eval-compile)
        self.eval_model = torch.compile(self.model) if a.compile else self.model
        self.w = self.ref = None
        self.method = a.optimizer

    def load(self):
        """train.py's resume path (F2) on a deep copy, then the LR of update u + 1 (F4) and the RNG state (sec. 13 Q2).
        The deep copy keeps the optimizer from being bound to the checkpoint's tensors: torch's cast returns the same
        tensor when neither dtype nor device changes, and SOAP and KL-SOAP replace and update state tensors in their
        step (F6, F7)."""
        self.model.load_state_dict(self.ckpt["model"])
        self.opt.load_state_dict(copy.deepcopy(self.ckpt["optimizer"]))
        for g, base in zip(self.opt.param_groups, self.base_lrs):
            g["lr"] = base * self.multiplier
        T.set_rng_state(self.ckpt["rng"])

    def lr_differences(self):
        want = [base * self.multiplier for base in self.base_lrs]
        have = [g["lr"] for g in self.opt.param_groups]
        return [] if have == want else [f"group lrs {have} against base x multiplier(u + 1) {want}"]

    def v1(self):
        """The first load, then V1: every model and optimizer tensor and every non-tensor entry equals the checkpoint's
        (value, dtype, shape, stride), the group LRs are base x the multiplier of u + 1, the state is finite. Then the
        weights w and a reference copy of the optimizer state are kept (on the device, never bound to the optimizer)."""
        self.load()
        saved = self.ckpt["optimizer"]
        live = self.opt.state_dict()
        diffs = differences(live["state"], saved["state"], "optimizer.state")
        drop_lr = lambda groups: [{k: v for k, v in g.items() if k != "lr"} for g in groups]
        diffs += differences(drop_lr(live["param_groups"]), drop_lr(saved["param_groups"]), "optimizer.param_groups")
        diffs += differences(self.model.state_dict(), self.ckpt["model"], "model")
        diffs += self.lr_differences()
        bad = non_finite(self.ckpt["model"], "model") + non_finite(saved["state"], "optimizer.state")
        self.w = [p.detach().clone() for p in self.params]
        self.ref = copy.deepcopy(self.opt.state_dict())
        return diffs, bad

    def v2(self):
        """V2 after a load, before the gradient: the state equals the reference copy (with stride), the weights equal w,
        the group LRs are those of V1 (they are in the reference copy's param_groups), and no state tensor shares
        storage with the reference copy or with the checkpoint (an optimizer bound to either is an aliased load that
        a comparison of values alone cannot see: compared with itself, the reference is always equal)."""
        live = self.opt.state_dict()
        diffs = differences(live, self.ref, "optimizer")
        shared = storages(live["state"]) & (storages(self.ref["state"]) | storages(self.ckpt["optimizer"]["state"]))
        if shared:
            diffs.append(f"optimizer state: {len(shared)} tensor storage(s) shared with the reference copy or the "
                         "checkpoint")
        diffs += [d for i, (p, w) in enumerate(zip(self.params, self.w))
                  for d in differences(p.detach(), w, f"model.{self.names[i]}")]
        return diffs + self.lr_differences()

    def groups_of_params(self):
        """(lr, weight decay) of each parameter's group, in parameter order."""
        by_id = {id(p): (g["lr"], g["weight_decay"]) for g in self.opt.param_groups for p in g["params"]}
        return [by_id[id(p)] for p in self.params]

    def refreshed(self):
        if self.method == "soap":
            return T.soap_refreshed(self.opt)
        if self.method == "klsoap":
            return T.soap_refreshed(self.opt.parts[0])
        return False

    def matrix_index(self, name):
        if name not in MATRICES:
            raise DataError(f"matrix {name!r} is not one of {MATRICES} (spec 9-1 sec. 8 Q1)")
        full = f"blocks.{MATRIX_BLOCK}.{name}.weight"
        if full not in self.names:
            raise DataError(f"the model has no {full}")
        return self.names.index(full)


# ----------------------------------------------------------------------------- step (spec 9-1 sec. 2, 4.2)

def gradient(state, x, y, micro):
    """train.py 1287-1295: B // m micro-batches, loss / accum, bf16 autocast in the run's precision, the run's forward
    (compiled where the run compiled)."""
    accum = len(x) // micro
    dev = state.device
    for i in range(accum):
        xs = x[i * micro:(i + 1) * micro].to(dev, non_blocking=True)
        ys = y[i * micro:(i + 1) * micro].to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=state.amp):
            loss = state.fwd(xs, ys) / accum
        loss.backward()


class Step:
    """One native step: delta[i] = w'_i - w_i per parameter (decay included, as the method applies it)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def probe(state, x, y, wd_off=False, keep_after=False):
    """Load (sec. 4.1), V2, gradient, clip with the run's clip_norm, one opt.step() (spec 9-1 sec. 2). p.grad is set to
    None before and after and never read after the step: Muon rewrites it in the step and clipping scales it in
    place."""
    dev = state.device
    times = {}
    sync(dev)
    t0 = time.time()
    state.load()
    v2 = state.v2()
    sync(dev)
    t1 = time.time()
    state.opt.zero_grad(set_to_none=True)
    m = micro_for(len(x), state.args.micro_batch)
    gradient(state, x, y, m)
    pre = torch.nn.utils.clip_grad_norm_(state.model.parameters(), state.args.clip_norm)  # pre-clip norm (train.py 1296)
    groups = state.groups_of_params()
    eta = [g["lr"] for g in state.opt.param_groups]
    sync(dev)
    t2 = time.time()
    state.opt.step()
    state.opt.zero_grad(set_to_none=True)
    sync(dev)
    t3 = time.time()
    with torch.no_grad():
        delta = [p.detach() - w for p, w in zip(state.params, state.w)]
        after = [p.detach().clone() for p in state.params] if keep_after else None
        delta0 = wd_off_delta(state.method, state.params, state.w, groups) if wd_off else None
    sync(dev)
    times.update(load_s=t1 - t0, gradient_s=t2 - t1, step_s=t3 - t2)
    pre = float(pre)
    clip = state.args.clip_norm
    return Step(delta=delta, delta0=delta0, after=after, v2=v2, micro=m, pre_clip_norm=pre,
                fired=bool(math.isfinite(clip) and pre > clip), refresh=state.refreshed(), eta=eta, times=times)


def wd_off_delta(method, params, w, groups):
    """The decay-off displacement from the native step, without a second step (spec 9-1 sec. 2), per parameter with its
    group's lr (not SOAP's bias-corrected step size) and weight decay: decay before the update (AdamW, Muon)
    delta0 = delta + lr wd w; decay after (SOAP, KL-SOAP) delta0 = w' / (1 - lr wd) - w."""
    before = T.DECAY_ORDER[method] == "before the update"
    out = []
    for p, w0, (lr, wd) in zip(params, w, groups):
        after = p.detach()
        if before:
            out.append(after - w0 + (lr * wd) * w0)
        else:
            out.append(after / (1 - lr * wd) - w0)
    return out


def norms(delta, indices=()):
    """Float64 norm of the whole displacement and of the listed parameters."""
    total = math.sqrt(sum(float(d.double().square().sum()) for d in delta))
    return total, {i: float(delta[i].double().norm()) for i in indices}


def same_delta(a, b):
    """V3: (bitwise equal, ||b - a|| / ||a||)."""
    bitwise = all(torch.equal(x, y) for x, y in zip(a, b))
    num = math.sqrt(sum(float((y.double() - x.double()).square().sum()) for x, y in zip(a, b)))
    den = math.sqrt(sum(float(x.double().square().sum()) for x in a))
    return bitwise, (num / den if den else (0.0 if num == 0 else math.inf))


# ----------------------------------------------------------------------------- progress (spec 9-1 sec. 2, 4.2)

@torch.no_grad()
def evaluate(model, data, n_seq, micro_batch, device, precision):
    """T.evaluate (train.py 905-926) with the mean of every micro-batch kept: (mean, micro-batch means). The mean is
    accumulated exactly as T.evaluate accumulates it, so the two are equal."""
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model.eval()
    try:
        total, count, means = 0.0, 0, []
        for start in range(0, n_seq, micro_batch):
            idx = np.arange(start, min(start + micro_batch, n_seq))
            x, y = data.gather(idx)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                loss = model(x.to(device), y.to(device))
            value = loss.item()
            means.append(value)
            total += value * len(idx)
            count += len(idx)
    finally:
        model.train()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return total / count, means


@torch.no_grad()
def set_params(state, delta, c, index=None):
    """The parameters at w + c delta (all, or only parameter `index`); w + c delta is formed from the snapshot."""
    for i, (p, w, d) in enumerate(zip(state.params, state.w, delta)):
        if index is None or i == index:
            p.copy_(torch.add(w, d, alpha=c))


@torch.no_grad()
def restore(state, index=None):
    """Back to w by copy from the snapshot, never by subtracting c delta (spec 9-1 sec. 2)."""
    for i, (p, w) in enumerate(zip(state.params, state.w)):
        if index is None or i == index:
            p.copy_(w)


def progress(state, delta, cs, view, targets, precisions, baseline):
    """A(c) = L_E(w) - L_E(w + c delta) per target (None: the whole model; an index: that matrix only) and precision,
    with the micro-batch means of L_E(w + c delta), and the evaluation seconds per precision. The weights are restored
    after every (target, c)."""
    out, seconds = {}, {p: 0.0 for p in precisions}
    dev, micro = state.device, state.args.micro_batch
    restore(state)  # after a step the parameters are at w'; a matrix target moves only its matrix from w
    for name, index in targets:
        for c in cs:
            set_params(state, delta, float(c), index)
            for prec in precisions:
                sync(dev)
                t = time.time()
                loss, means = evaluate(state.eval_model, view, view.n_seq, micro, dev, prec)
                sync(dev)
                seconds[prec] += time.time() - t
                out.setdefault(name, {}).setdefault(prec, {})[str(c)] = dict(A=baseline[prec] - loss, loss=loss,
                                                                             means=means)
            restore(state, index)
    return out, seconds


def gradient_at_w(state, view):
    """g on the view at w (spec 9-1 sec. 2: the run's precision, no clipping), as fp32 tensors per parameter."""
    restore(state)
    state.opt.zero_grad(set_to_none=True)
    x, y = view.batch()
    gradient(state, x, y, micro_for(len(x), state.args.micro_batch))
    g = [p.grad.detach().clone() for p in state.params]
    state.opt.zero_grad(set_to_none=True)
    return g


def inner(g, delta, eta0):
    """g^T u with u = -delta / eta0, in float64."""
    return -sum(float(torch.dot(a.flatten().double(), d.flatten().double())) for a, d in zip(g, delta)) / eta0


# ----------------------------------------------------------------------------- curvature (spec 9-1 sec. 4.3)

def chunks(view, chunk):
    for start in range(0, view.n_seq, chunk):
        idx = np.arange(start, min(start + chunk, view.n_seq))
        x, y = view.gather(idx)
        yield x, y, len(idx)


class Fp32Math:
    """fp32 (TF32 off), eager, math attention (fused attention kernels have no second derivative, spec 9-1 sec. 4.3)."""

    def __enter__(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        self.tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.ctx = sdpa_kernel(SDPBackend.MATH)
        self.ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.tf32


def hvp_quad(model, params, view, v, chunk, device):
    """v^T H v of the mean loss over the view, by double backward on chunks of `chunk` sequences (the HVP is linear in
    the batch mean); the eager model, no autocast."""
    total = 0.0
    with Fp32Math():
        for x, y, n in chunks(view, chunk):
            loss = model(x.to(device), y.to(device))
            grads = torch.autograd.grad(loss, params, create_graph=True)
            gv = sum((g * d).sum() for g, d in zip(grads, v))
            hv = torch.autograd.grad(gv, params)
            total += sum(float(torch.dot(h.flatten().double(), d.flatten().double())) for h, d in zip(hv, v)) * n
            del loss, grads, gv, hv
    return total / view.n_seq


def fd_quad(model, params, view, v, chunk, device, eps):
    """Fallback (spec 9-1 sec. 4.3, hessian_fd): (grad L(w + eps v) - grad L(w - eps v))^T v / (2 eps), in the same
    fp32 math setting; the weights are restored by copy."""
    w = [p.detach().clone() for p in params]
    dots = []
    with Fp32Math():
        for sign in (1.0, -1.0):
            with torch.no_grad():
                for p, w0, d in zip(params, w, v):
                    p.copy_(torch.add(w0, d, alpha=sign * eps))
            acc = [torch.zeros_like(p) for p in params]
            for x, y, n in chunks(view, chunk):
                loss = model(x.to(device), y.to(device))
                for a, g in zip(acc, torch.autograd.grad(loss, params)):
                    a.add_(g, alpha=n / view.n_seq)
            dots.append(sum(float(torch.dot(a.flatten().double(), d.flatten().double())) for a, d in zip(acc, v)))
    with torch.no_grad():
        for p, w0 in zip(params, w):
            p.copy_(w0)
    return (dots[0] - dots[1]) / (2 * eps)
