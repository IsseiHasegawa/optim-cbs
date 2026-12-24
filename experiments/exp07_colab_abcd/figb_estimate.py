"""exp07 Figure B's estimator (design newexp_figB_design_v3_2026-12-22.md secs. 2, 3, 4.2 to 4.4 and 6; the part 4
request of 2026-12-22, sec. 2): from an analysis checkpoint of train_exp07.py and the fixed probe of 8,192 sequences
(figb_probe.py), the numerator, the denominators U and L, the realized NS5 constants on 8 blocks, the extra records and
the composites.

    python -u figb_estimate.py time --ckpt <path> --probe-seqs <json> --reserved-dir <dir> --reserved-json <json>
        --probe-mbs {8,32} --out-record <json>
    python -u figb_estimate.py estimate --ckpt <path> --probe-seqs <json> --reserved-dir <dir> --reserved-json <json>
        --probe-mbs {8,32} --out <prefix> [--val-jsonl <path>]

One GPU, no torchrun. The command line takes only the production values: N = 8,192 (probe_seqs.json's n), b_mb 8 or
32, seq_len 1,024, the model compiled; tests pass smaller ones to the functions (main's keywords).

Symbols: N the probe's sequences, b_mb the probe microbatch's sequences, R = N / b_mb, B the checkpoint run's batch
tokens (meta.batch_tokens), b_B = B / seq_len (a block's sequences). With g_j the sum-unit gradient of microbatch j
(gradients(), the training step's own form) and G_j = g_j / (b_mb seq_len) in float64:
  - numerator (2.3): S_P, S_P^row, S_P^col summed in float64 for P = N/4, N/2, N; C_row,P = b_mb / (R_P - 1) (S^row_P
    - S_P S_P^T / R_P), C_col likewise; nu_P = min(tr C_row^(1/2), tr C_col^(1/2)) from float64 eigvalsh, negative
    eigenvalues clipped to 0.
  - denominators (2.4): Gbar = S_N / R, the halves A (microbatches j < R/2) and B; D_0 = ||Gbar||_S1, D_i = (<G_A,
    p(G_B)> + <G_B, p(G_A)>) / 2 with p the float64 SVD's U V^T; from the checkpoint's W: R_l = ||W||_F, w = W / R_l,
    ||w||_S1, X = <w, G_A>, Y = <w, G_B>, Z = <w, Gbar>.
  - constants (2.5): 8 blocks of b_B sequences (the first 8 b_B of the fixed order), each the float32 sum of its g_j in
    order; line 3's NS5 input C_k = G_k.lerp(M.lerp(G_k, 1 - beta), beta) on a copy of the saved momentum (#37's
    muon_update order); a_k, b_k, l_k, s_min from s = sigma / ||C_k||_F (float32 SVD) and f = phi^5 (f_ns5).
  - extras (2.6): E_l = ||(G_A - G_B) / 2||_S1, tr Sigma_l = tr C_row,N, ||Gbar||_F^2, <G_A, G_B>.
  - composites (2.7, composites()): from the materials only.
Both modes run the same function (run()). values returns the materials and the composites; time returns only the
stages' seconds, the largest GPU memory, the settings, the materials' byte counts from shapes and dtypes, and whether
every material is finite. The time command's record (TIME_RECORD_KEYS) adds the status and, for an exception, its
type, its text and where it was raised: exception_where, "<file name>:<line> <function>" of the traceback's frames in
this folder and of its last 3 frames, each frame once, outermost first (None when complete). No exception raised here
carries a material or composite value (names, shapes, steps and file names only), and exception_where holds file
names, lines and function names only.
"""
import argparse
import importlib.util
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")  # the alias todo1_gputests uses, so both share one module
C = _load("exp07_common", "exp07_common")
FP = _load("figb_probe", "exp07_figb_probe")

N_BLOCKS = 8  # design B v3 sec. 3.4 (review M3): 8 blocks at every batch
MBS_CHOICES = (8, 32)  # design B v3 sec. 3.1: 8 sequences, or 32 (R = 256), chosen in stage 1 by cost alone
QUANTILES = (0.0, 0.001, 0.01)
SMALL_S = 1e-3
GRID_POINTS = 200_001
TAUS = (0.9, 0.5)
VERSIONS = ("main", "lemma4", "lemma4_rho_ba")
SIDES = ("U", "L")
B_SIDES = ("U", "L", "plugin")
EPS32 = torch.finfo(torch.float32).eps
MATERIALS_FORMAT = "exp07-figb-materials-1"
TIME_SETTINGS = ("n", "b_mb", "R", "b_B", "n_blocks", "n_matrices", "compiled")
TIME_KEYS = ("stages", "seconds_total", "gpu_memory", "settings", "material_bytes", "materials_finite")
TIME_RECORD_KEYS = ("status",) + TIME_KEYS + ("exception_type", "exception_text", "exception_where")
STAGES = ("ckpt_load", "probe_data", "model", "first_microbatch", "other_microbatches", "eigenvalues",
          "denominator_svd", "block_constants", "composite_sums", "weights_check")


# ----------------------------------------------------------------------------- f, kappa and the units

def f_ns5(s):
    """f = phi^5, phi(x) = a x + b x^3 + c x^5 with train_exp07's (a, b, c): the singular value NS5 makes of a
    normalized one (design A v3 sec. 2, the draft's Lemma 4). Called with float64. The one definition: todo1_gputests
    (test 1) imports it."""
    a, b, c = T.NS5_COEFFS
    x = s.clone()
    for _ in range(T.NS5_STEPS):
        x = a * x + b * x ** 3 + c * x ** 5
    return x


def kappa_nes(beta, K):
    """The draft's eq. (8): sum of the squared normalized Nesterov weights after K updates from zero."""
    num = (1 - beta * beta) ** 2 + (1 - beta) ** 2 * beta ** 4 * (1 - beta ** (2 * (K - 1))) / (1 - beta * beta)
    return num / (1 - beta ** (K + 1)) ** 2


def kappa_w(beta, K):
    """Design B v3 sec. 2.2: 1 without momentum (lines 1 and 2), eq. (8) with K = the checkpoint's step + 1 (line 3)."""
    return 1.0 if beta == 0 else kappa_nes(beta, K)


def bnd_factor(tau):
    return 1.0 / (1.0 - math.sqrt(tau)) ** 2


def tau_key(tau):
    return "bnd_tau" + repr(tau).replace(".", "p")


def div(x, y):
    """x / y with IEEE's answers for y = 0 (Python raises), so a degenerate constant gives inf or nan, never an
    exception that would end the estimate."""
    try:
        return x / y
    except ZeroDivisionError:
        if x == 0 or math.isnan(x):
            return math.nan
        return math.copysign(math.inf, x) * math.copysign(1.0, y)


def sign(x):
    return 0.0 if x == 0 else math.copysign(1.0, x)


def units(v, seq_len):
    """A composite in sequences, tokens (x seq_len) and B_bnd(tau) = B_token / (1 - sqrt(tau))^2 (design B v3 sec.
    2.4), with whether it is +inf."""
    tok = v * seq_len
    out = dict(seq=v, token=tok)
    for tau in TAUS:
        out[tau_key(tau)] = tok * bnd_factor(tau)
    out["infinite"] = v == math.inf
    return out


def jsonable(x):
    """Strict JSON: +inf as {"infinite": true} (never null, which means no value), -inf with "sign", nan as
    {"nan": true}; tensors as lists."""
    if isinstance(x, torch.Tensor):
        return jsonable(x.tolist())
    if isinstance(x, float):
        if math.isnan(x):
            return {"nan": True}
        if math.isinf(x):
            return {"infinite": True} if x > 0 else {"infinite": True, "sign": "negative"}
        return x
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


# ----------------------------------------------------------------------------- the model, the checkpoint, the data

def expected_muonh():
    """#37's 48 MuonH matrices (model.blocks' 2-D weights) in named_parameters order, with their shapes."""
    d = T.MODEL_DIM
    shapes = (("attn.q", (d, d)), ("attn.k", (d, d)), ("attn.v", (d, d)), ("attn.proj", (d, d)),
              ("mlp.fc", (4 * d, d)), ("mlp.proj", (d, 4 * d)))
    return [(f"blocks.{i}.{name}.weight", shape) for i in range(T.NUM_LAYERS) for name, shape in shapes]


def muonh_named(model):
    """The training's choice (train_exp07.build_optimizers: model.blocks' 2-D weights), in named_parameters order,
    checked to be the 48 of expected_muonh()."""
    ids = {id(p) for p in model.blocks.parameters() if p.ndim == 2}
    named = [(name, p) for name, p in model.named_parameters() if id(p) in ids]
    if [(name, tuple(p.shape)) for name, p in named] != expected_muonh():
        raise ValueError(f"the MuonH matrices are not #37's 48 ({len(named)} found)")
    return named


def load_ckpt(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "params" not in obj or "meta" not in obj:
        raise ValueError(f"{Path(path).name}: not an analysis checkpoint (params and meta)")
    meta = obj["meta"]
    missing = [k for k in ("run_id", "step", "batch_tokens", "mu", "polar") if k not in meta]
    if missing:
        raise ValueError(f"{Path(path).name}: meta lacks {missing}")
    if meta["mu"] > 0 and "momentum" not in obj:
        raise ValueError(f"{Path(path).name}: mu > 0 and no momentum")
    return obj


def put_params(model, params):
    """The checkpoint's parameters into the model by name with copy_, dtypes kept (the embedding stays bf16)."""
    names = [name for name, _ in model.named_parameters()]
    if sorted(params) != sorted(names):
        raise ValueError("the checkpoint's parameter names are not the model's")
    with torch.no_grad():
        for name, p in model.named_parameters():
            q = params[name]
            if q.dtype != p.dtype or q.shape != p.shape:
                raise ValueError(f"{name}: checkpoint {q.dtype} {tuple(q.shape)}, model {p.dtype} {tuple(p.shape)}")
            p.copy_(q)


def ckpt_params_sha256(params, model):
    """train_exp07.params_sha256 of the checkpoint's tensors, in the model's order."""
    order = [name for name, _ in model.named_parameters()]
    return T.params_sha256(SimpleNamespace(named_parameters=lambda: [(name, params[name]) for name in order]))


def probe_tensors(path, seqs, seq_len, device):
    """The probe's inputs and targets in the fixed order, as TokenStream makes a batch: sequence n is tokens [seq_len
    n, seq_len n + seq_len + 1), inputs int32 the first seq_len, targets int64 the last seq_len."""
    tokens = T._load_data_shard(Path(path))
    rows = torch.stack([tokens[s * seq_len:s * seq_len + seq_len + 1].to(torch.int32) for s in seqs])
    return rows[:, :-1].to(device).contiguous(), rows[:, 1:].to(device=device, dtype=torch.int64).contiguous()


def gradients(model, named, inputs, targets, mbs):
    """2.2, the one gradient function (the estimator and momtest): the gradient emptied, then for each microbatch of
    mbs sequences loss = model(x, y) (reduction "sum") and loss.backward(), as the training step; float32 copies of the
    48 MuonH p.grad (sum unit). The gradient is emptied again after the copy."""
    if inputs.size(0) % mbs or inputs.shape != targets.shape:
        raise ValueError(f"{inputs.size(0)} sequences are not microbatches of {mbs} (or inputs {tuple(inputs.shape)}"
                         f" and targets {tuple(targets.shape)} differ)")
    model.zero_grad(set_to_none=True)
    for i in range(inputs.size(0) // mbs):
        loss = model(inputs[i * mbs:(i + 1) * mbs], targets[i * mbs:(i + 1) * mbs])
        loss.backward()
    out = {}
    for name, p in named:
        if p.grad is None:
            raise ValueError(f"{name} has no gradient")
        out[name] = p.grad.detach().to(torch.float32, copy=True)
    model.zero_grad(set_to_none=True)
    return out


def add_in_order(acc, g):
    """acc + g in float32 as p.grad accumulates over microbatches (acc None: a copy of g)."""
    if acc is None:
        return {name: v.clone() for name, v in g.items()}
    for name, v in g.items():
        acc[name].add_(v)
    return acc


def block_gradient(model, named, inputs, targets, b_mb):
    """2.5's block gradient on its own (momtest (d)): the g_j of b_mb sequences each (gradients(), mbs = b_mb) summed
    in order. The estimator adds the g_j it computes for the numerator in the same way."""
    acc = None
    for j in range(inputs.size(0) // b_mb):
        acc = add_in_order(acc, gradients(model, named, inputs[j * b_mb:(j + 1) * b_mb],
                                          targets[j * b_mb:(j + 1) * b_mb], b_mb))
    return acc


def nesterov_input(G, M, beta):
    """Line 3's NS5 input from a sum-unit gradient G and the saved momentum M, in #37's muon_update order on copies:
    M' = M.lerp(G, 1 - beta), C = G.lerp(M', beta). Returns (M', C); G and M are left as they are."""
    M2 = M.lerp(G, 1 - beta)
    return M2, G.lerp(M2, beta)


# ----------------------------------------------------------------------------- the materials

def eig_record(Cm):
    lam = torch.linalg.eigvalsh(Cm)
    return dict(eig=lam.cpu(), tr_sqrt=float(lam.clamp_min(0).sqrt().sum()),
                min_over_max=float(lam.min() / lam.max()), clipped=int((lam < 0).sum()))


def numerator(S, Sr, Sc, R_P, b_mb):
    """2.3 at one P from the sums of its R_P microbatches; tr_row = tr C_row,P (2.6's tr Sigma at P = N)."""
    Crow = (Sr - S @ S.mT / R_P) * (b_mb / (R_P - 1))
    tr_row = float(torch.diagonal(Crow).sum())
    row = eig_record(Crow)
    del Crow
    col = eig_record((Sc - S.mT @ S / R_P) * (b_mb / (R_P - 1)))
    chosen = "row" if row["tr_sqrt"] <= col["tr_sqrt"] else "col"
    return dict(R_P=R_P, row=row, col=col, chosen=chosen, nu=row["tr_sqrt"] if chosen == "row" else col["tr_sqrt"],
                tr_row=tr_row)


def polar64(X):
    U, s, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh, s


def denominators(S_N, S_half, R, W):
    """2.4 and 2.6's E, ||Gbar||_F^2 and <G_A, G_B> for one matrix (float64)."""
    Gbar = S_N / R
    GA = S_half / (R // 2)
    GB = (S_N - S_half) / (R // 2)
    sv = torch.linalg.svdvals(Gbar)
    pA, sA = polar64(GA)
    pB, sB = polar64(GB)
    W = W.to(Gbar.device, torch.float64)
    norm = W.square().sum().sqrt()
    w = W / norm
    return dict(D0=float(sv.sum()), Di=0.5 * (float((GA * pB).sum()) + float((GB * pA).sum())), W_fro=float(norm),
                w_s1=float(torch.linalg.svdvals(w).sum()), X=float((w * GA).sum()), Y=float((w * GB).sum()),
                Z=float((w * Gbar).sum()), sv_G=sv.cpu(), sv_GA=sA.cpu(), sv_GB=sB.cpu(),
                E=float(torch.linalg.svdvals((GA - GB) / 2).sum()), G_fro2=float(Gbar.square().sum()),
                GA_dot_GB=float((GA * GB).sum()))


def block_constants(Cm, polar):
    """2.5 for one block's NS5 input (float32): the float32 SVD's singular values (kept in float64), F = ||C||_F in
    float64, s = sigma / F, the rank (sigma > sigma_max max(m, n) eps_float32), a = sum s f(s) / sum s, b = max f(s),
    l = sqrt(sum f(s)^2), s_min, the quantiles of s and the count of s < 1e-3; line 1 also l_svd = sqrt(rank)."""
    sigma = torch.linalg.svdvals(Cm.float()).double()
    F = Cm.double().square().sum().sqrt()
    s = sigma / F
    m, n = Cm.shape
    rank = int((sigma > sigma.max() * max(m, n) * EPS32).sum())
    fs = f_ns5(s)
    q = torch.quantile(s, torch.tensor(QUANTILES, dtype=torch.float64, device=s.device))
    out = dict(sigma=sigma.cpu(), F=float(F), rank=rank, a=float((s * fs).sum() / s.sum()), b=float(fs.max()),
               ell=float(fs.square().sum().sqrt()), s_min=float(s.min()), s_quantiles=[float(x) for x in q],
               n_below=int((s < SMALL_S).sum()))
    if polar == "svd":
        out["ell_svd"] = math.sqrt(rank)
    return out


class Sums:
    """2.3's float64 sums of one probe pass (S, S^row, S^col per matrix, copied when P = N/4 and N/2 are reached)
    and 2.5's block gradients (the float32 g_j added in order). add() takes the microbatches in the fixed order."""

    def __init__(self, shapes, *, n, b_mb, seq_len, b_B, n_blocks, device):
        self.n, self.b_mb, self.scale, self.R = n, b_mb, b_mb * seq_len, n // b_mb
        self.per_block, self.n_blocks = b_B // b_mb, n_blocks
        self.sums = {name: [torch.zeros(m, k, dtype=torch.float64, device=device),
                            torch.zeros(m, m, dtype=torch.float64, device=device),
                            torch.zeros(k, k, dtype=torch.float64, device=device)] for name, (m, k) in shapes.items()}
        self.copies = {}
        self.blocks = [None] * n_blocks
        self.j = 0

    def add(self, g):
        """Microbatch j's sum-unit gradients (float32): G_j = g_j / (b_mb seq_len), converted to float64 before the
        division, into the sums; g_j into its block."""
        j = self.j
        if j >= self.R:
            raise ValueError(f"more than R = {self.R} microbatches")
        if j // self.per_block < self.n_blocks:
            self.blocks[j // self.per_block] = add_in_order(self.blocks[j // self.per_block], g)
        for name, v in g.items():
            G = v.double() / self.scale
            S, Sr, Sc = self.sums[name]
            S.add_(G)
            Sr.addmm_(G, G.mT)
            Sc.addmm_(G.mT, G)
        if (j + 1) * self.b_mb in (self.n // 4, self.n // 2):
            self.copies[(j + 1) * self.b_mb] = {name: [x.clone() for x in v] for name, v in self.sums.items()}
        self.j = j + 1

    def numerators(self):
        """{name: dict(numerator={"<P>": 2.3's record}, tr_Sigma)} for P = N/4, N/2, N."""
        if self.j != self.R:
            raise ValueError(f"{self.j} microbatches added, R = {self.R}")
        at = {self.n // 4: self.copies[self.n // 4], self.n // 2: self.copies[self.n // 2], self.n: self.sums}
        out = {name: dict(numerator={}) for name in self.sums}
        for P in (self.n // 4, self.n // 2, self.n):
            for name in self.sums:
                S, Sr, Sc = at[P][name]
                rec = numerator(S, Sr, Sc, P // self.b_mb, self.b_mb)
                out[name]["numerator"][str(P)] = rec
                if P == self.n:
                    out[name]["tr_Sigma"] = rec["tr_row"]
        return out

    def denominators(self, W):
        """{name: 2.4's and 2.6's values}, the halves A (microbatches j < R/2) and B from the copy at N/2."""
        return {name: denominators(self.sums[name][0], self.copies[self.n // 2][name][0], self.R, W[name])
                for name in self.sums}

    def free(self):
        self.sums, self.copies = {}, {}


def block_inputs(Gk, momentum, beta):
    """A block's NS5 inputs: G_k itself without momentum (lines 1 and 2), else nesterov_input's C on the saved
    momentum's copy (line 3)."""
    if beta == 0:
        return Gk
    return {name: nesterov_input(G, momentum[name], beta)[1] for name, G in Gk.items()}


class Stages:
    """Seconds by stage, each border after torch.cuda.synchronize() (train_exp07._sync)."""

    def __init__(self, device):
        self.device = device
        self.seconds = {}
        self.t0 = self.t = time.perf_counter()

    def mark(self, name):
        T._sync(self.device)
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + (now - self.t)
        self.t = now

    def total(self):
        return time.perf_counter() - self.t0


def settings_of(meta, n, b_mb, seq_len, n_blocks):
    B = meta["batch_tokens"]
    if B % seq_len:
        raise ValueError(f"batch_tokens {B} is not whole sequences of {seq_len}")
    b_B = B // seq_len
    if n % b_mb or (n // b_mb) % 4 or n // b_mb < 8:
        raise ValueError(f"N {n} with b_mb {b_mb}: R must be a multiple of 4 and at least 8 (P = N/4, N/2, N)")
    if b_B % b_mb or n_blocks * b_B > n:
        raise ValueError(f"b_B {b_B}: b_mb {b_mb} must divide it and {n_blocks} blocks must fit in N {n}")
    return dict(n=n, b_mb=b_mb, R=n // b_mb, seq_len=seq_len, b_B=b_B, n_blocks=n_blocks,
                P=[n // 4, n // 2, n], batch_tokens=B, step=meta["step"], K=meta["step"] + 1, mu=meta["mu"],
                polar=meta["polar"], run_id=meta["run_id"], quantiles=list(QUANTILES), small_s=SMALL_S)


def reset_cuda_peak(device):
    """The CUDA allocator's peak statistics start here, so the largest GPU memory is the estimate's.

    PyTorch 2.14's torch.cuda.reset_peak_memory_stats does not initialize CUDA: called before the CUDA allocator
    exists it fails with "Invalid device argument" (todo1 stage 1, 2026-12-23, esttime_p8_a1). Before CUDA is
    initialized there is nothing to reset: the allocator is made at the first CUDA call and its statistics, the peak
    included, start at 0. time and estimate run only run() in a new process, so the peak stays the largest during the
    estimate. Once CUDA is initialized (an earlier GPU use in the same process) the peak is reset as before. This is
    PyTorch's own rule for torch.cuda.memory_stats ({} before initialization) and for
    torch.accelerator.memory.reset_peak_memory_stats (documented to do nothing before initialization).
    """
    if device.type == "cuda" and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(device)


def run(ckpt_path, probe_path, reserved_dir, reserved_json, *, b_mb, device, compile_on=True, n=FP.PROBE_N,
        seq_len=T.SEQ_LEN, n_blocks=N_BLOCKS, stages=None):
    """2.2 to 2.7, the same for both modes. Returns (materials, composites, info)."""
    st = stages if stages is not None else Stages(device)
    precision = T.check_float32_precision()
    reset_cuda_peak(device)
    ckpt = load_ckpt(ckpt_path)
    meta = ckpt["meta"]
    cfg = settings_of(meta, n, b_mb, seq_len, n_blocks)
    ckpt_sha = T.sha256_file(ckpt_path)
    st.mark("ckpt_load")
    probe = FP.read_record(probe_path, reserved_dir, reserved_json, n, seq_len)
    path, _, file_sha = FP.checked_file(reserved_dir, reserved_json)
    inputs, targets = probe_tensors(path, probe["seqs"], seq_len, device)
    st.mark("probe_data")

    model = T.build_model(device, compile_on)
    named = muonh_named(model)
    put_params(model, ckpt["params"])
    want = ckpt_params_sha256(ckpt["params"], model)
    if T.params_sha256(model) != want:
        raise ValueError("the model's parameters are not the checkpoint's after loading")
    beta, polar = meta["mu"], meta["polar"]
    momentum = None
    if beta > 0:
        mom = ckpt["momentum"]
        if sorted(mom) != sorted(name for name, _ in named):
            raise ValueError("the checkpoint's momentum is not the 48 MuonH matrices'")
        momentum = {}
        for name, p in named:
            if mom[name].dtype != torch.float32 or mom[name].shape != p.shape:
                raise ValueError(f"momentum {name}: {mom[name].dtype} {tuple(mom[name].shape)}")
            momentum[name] = mom[name].to(device, copy=True)
    cfg.update(compiled=bool(compile_on), n_matrices=len(named), names=[name for name, _ in named],
               shapes=[list(p.shape) for _, p in named])
    st.mark("model")

    acc = Sums({name: tuple(p.shape) for name, p in named}, n=n, b_mb=b_mb, seq_len=seq_len, b_B=cfg["b_B"],
               n_blocks=n_blocks, device=device)
    for j in range(cfg["R"]):
        acc.add(gradients(model, named, inputs[j * b_mb:(j + 1) * b_mb], targets[j * b_mb:(j + 1) * b_mb], b_mb))
        st.mark("first_microbatch" if j == 0 else "other_microbatches")
    del inputs, targets

    mats = {name: dict(shape=list(p.shape), r=min(p.shape)) for name, p in named}
    for name, rec in acc.numerators().items():
        mats[name].update(rec)
    st.mark("eigenvalues")
    for name, rec in acc.denominators({name: ckpt["params"][name] for name, _ in named}).items():
        mats[name].update(rec)
    blocks = acc.blocks
    acc.free()
    st.mark("denominator_svd")

    for name, _ in named:
        mats[name]["blocks"] = []
    for k in range(n_blocks):
        Ck = block_inputs(blocks[k], momentum, beta)
        for name, _ in named:
            mats[name]["blocks"].append(block_constants(Ck[name], polar))
        blocks[k] = Ck = None
    st.mark("block_constants")

    materials = dict(format=MATERIALS_FORMAT, run=cfg, matrices=mats)
    comps = composites(materials)
    st.mark("composite_sums")
    if T.params_sha256(model) != want:
        raise ValueError("the model's parameters changed during the estimate")
    st.mark("weights_check")
    info = dict(precision=precision, params_sha256=want, ckpt=Path(ckpt_path).name, ckpt_sha256=ckpt_sha,
                probe_seqs_sha256=T.sha256_file(probe_path), reserved_file=probe["file"],
                reserved_file_sha256=file_sha, meta={k: v for k, v in meta.items()})
    return materials, comps, info


# ----------------------------------------------------------------------------- the composites (2.7)

def a_ns(x):
    """Lemma 4's interval gains (min f, max f) on [x, 1]: 200,001 log-spaced and 200,001 linear points and both ends,
    in float64. For x <= 0 the log grid does not exist and the linear points and the ends are used (f(0) = 0, so the
    lemma4 versions become inf or nan, which the record shows)."""
    x = float(x)
    parts = [torch.linspace(x, 1.0, GRID_POINTS, dtype=torch.float64), torch.tensor([x, 1.0], dtype=torch.float64)]
    if x > 0:
        parts.append(10.0 ** torch.linspace(math.log10(x), 0.0, GRID_POINTS, dtype=torch.float64))
    v = f_ns5(torch.cat(parts))
    return float(v.min()), float(v.max())


def constants(mat, polar):
    """The three versions' a, b, rho, l_max of one matrix (2.7's table); line 1 (svd): a = b = rho = 1, l_max =
    sqrt(r) in every version (the draft's Lemma 4, last row)."""
    r = mat["r"]
    if polar == "svd":
        return {v: dict(a=1.0, b=1.0, rho=1.0, ell_max=math.sqrt(r)) for v in VERSIONS}
    blocks = mat["blocks"]
    ells = [bk["ell"] for bk in blocks]
    main = dict(a=min(bk["a"] for bk in blocks), b=max(bk["b"] for bk in blocks), rho=div(max(ells), min(ells)),
                ell_max=max(ells))
    aL, bL = a_ns(min(bk["s_min"] for bk in blocks))
    return dict(main=main, lemma4=dict(a=aL, b=bL, rho=main["rho"], ell_max=main["ell_max"]),
                lemma4_rho_ba=dict(a=aL, b=bL, rho=div(bL, aL), ell_max=math.sqrt(r) * bL))


def radial(X, Y, Z, w_s1):
    """(rad^U, rad^L) = ((X sign Y + Y sign X) / 2 ||w||_S1, |Z| ||w||_S1), sign 0 = 0 (design B v3 sec. 3.3)."""
    return 0.5 * (X * sign(Y) + Y * sign(X)) * w_s1, abs(Z) * w_s1


def ratio2(kappa, num, den):
    """kappa num^2 / den^2, +inf when den <= 0 (design B v3 sec. 2.3's (.)_+ on the sum)."""
    if den <= 0:
        return math.inf
    return kappa * div(num * num, den * den)


def composites(materials):
    """2.7 from the materials alone (run settings and the per-matrix values)."""
    cfg, mats = materials["run"], materials["matrices"]
    names = cfg["names"]
    L = cfg["seq_len"]
    kap = kappa_w(cfg["mu"], cfg["K"])
    n = cfg["n"]
    nu = {name: mats[name]["numerator"][str(n)]["nu"] for name in names}
    rads = {name: radial(mats[name]["X"], mats[name]["Y"], mats[name]["Z"], mats[name]["w_s1"]) for name in names}
    radU = {name: rads[name][0] for name in names}
    radL = {name: rads[name][1] for name in names}
    D = dict(U={name: mats[name]["D0"] for name in names}, L={name: mats[name]["Di"] for name in names})
    rad = dict(U=radU, L=radL)
    const = {name: constants(mats[name], cfg["polar"]) for name in names}

    def entry(v, nonpositive=None):
        out = units(v, L)
        if nonpositive is not None:
            out["nonpositive"] = nonpositive
        return out

    versions = {}
    for ver in VERSIONS:
        c = {name: dict(const[name][ver]) for name in names}
        for name in names:
            c[name]["t"] = div(c[name]["b"], c[name]["a"]) * c[name]["rho"]
            c[name]["w"] = div(mats[name]["W_fro"] * c[name]["a"], c[name]["ell_max"])
            for side in SIDES:
                c[name]["d_" + side] = D[side][name] - c[name]["t"] * rad[side][name]
        A, A2, per = {}, {}, {}
        a_s, b_s = min(c[x]["a"] for x in names), max(c[x]["b"] for x in names)
        rho_s = max(c[x]["rho"] for x in names)
        t_s = div(b_s, a_s) * rho_s
        w2 = {name: div(mats[name]["W_fro"], c[name]["ell_max"]) for name in names}
        for side in SIDES:
            d = {name: c[name]["d_" + side] for name in names}
            num = sum(c[x]["w"] * c[x]["t"] * nu[x] for x in names)
            A[side] = entry(ratio2(kap, num, sum(c[x]["w"] * d[x] for x in names)),
                            sum(1 for x in names if d[x] <= 0))
            d2 = {name: D[side][name] - t_s * rad[side][name] for name in names}
            A2[side] = entry(ratio2(kap, t_s * sum(w2[x] * nu[x] for x in names), sum(w2[x] * d2[x] for x in names)),
                             sum(1 for x in names if d2[x] <= 0))
            per[side] = {x: entry(ratio2(kap, c[x]["t"] * nu[x], d[x])) for x in names}
        versions[ver] = dict(constants=c, A=A, A2=A2, A2_constants=dict(a=a_s, b=b_s, rho=rho_s, t=t_s),
                             per_matrix=per)

    dB = dict(U={x: D["U"][x] - radU[x] for x in names}, L={x: D["L"][x] - radL[x] for x in names},
              plugin={x: D["U"][x] - radL[x] for x in names})
    B = {side: entry(ratio2(kap, sum(nu[x] for x in names), sum(dB[side][x] for x in names)),
                     sum(1 for x in names if dB[side][x] <= 0)) for side in B_SIDES}

    def small_side(x):
        m, k = mats[x]["shape"]
        return "row" if m <= k else "col"
    nu_small = {x: mats[x]["numerator"][str(n)][small_side(x)]["tr_sqrt"] for x in names}
    naganuma = {side: entry(ratio2(1.0, sum(nu_small[x] for x in names), sum(D[side][x] for x in names)),
                            sum(1 for x in names if D[side][x] <= 0)) for side in SIDES}

    cm = versions["main"]["constants"]
    num_main = sum(cm[x]["w"] * cm[x]["t"] * nu[x] for x in names)
    ceiling = entry(ratio2(kap, num_main, sum(cm[x]["w"] * mats[x]["E"] for x in names)),
                    sum(1 for x in names if mats[x]["E"] <= 0))
    check = {}
    for P in (n // 4, n // 2):
        nuP = {x: mats[x]["numerator"][str(P)]["nu"] for x in names}
        num = sum(cm[x]["w"] * cm[x]["t"] * nuP[x] for x in names)
        check[str(P)] = {side: entry(ratio2(kap, num, sum(cm[x]["w"] * cm[x]["d_" + side] for x in names)),
                                     sum(1 for x in names if cm[x]["d_" + side] <= 0)) for side in SIDES}

    tr = sum(mats[x]["tr_Sigma"] for x in names)
    den_u = sum(mats[x]["G_fro2"] - mats[x]["tr_Sigma"] / n for x in names)
    den_h = sum(mats[x]["GA_dot_GB"] for x in names)
    euclid = dict(unbiased=entry(math.inf if den_u <= 0 else div(tr, den_u),
                                 sum(1 for x in names if mats[x]["G_fro2"] - mats[x]["tr_Sigma"] / n <= 0)),
                  halves=entry(math.inf if den_h <= 0 else div(tr, den_h),
                               sum(1 for x in names if mats[x]["GA_dot_GB"] <= 0)))
    out = dict(kappa_w=kap, K=cfg["K"], beta=cfg["mu"], polar=cfg["polar"], seq_len=L,
               bnd_factors={tau_key(t): bnd_factor(t) for t in TAUS}, versions=versions, B=B, naganuma=naganuma,
               ceiling=ceiling, numerator_check=check, euclid=euclid)
    if cfg["polar"] == "svd":
        out["rank_below_r"] = {x: min(bk["rank"] for bk in mats[x]["blocks"]) < mats[x]["r"] for x in names}
    return out


# ----------------------------------------------------------------------------- the two modes

def gpu_memory(device):
    """The largest GPU memory allocated and reserved since reset_cuda_peak, or None when it was not measured: no
    device, not CUDA, or CUDA not initialized yet. Before initialization torch.cuda.memory_stats is {}, so
    max_memory_allocated would give a 0 that was never measured (esttime_p8_a1's record had max_allocated 0)."""
    if device is None or device.type != "cuda" or not torch.cuda.is_initialized():
        return None
    return dict(max_allocated=torch.cuda.max_memory_allocated(device),
                max_reserved=torch.cuda.max_memory_reserved(device))


def _walk(x, tensors, scalars):
    if isinstance(x, torch.Tensor):
        tensors.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            _walk(v, tensors, scalars)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _walk(v, tensors, scalars)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        scalars.append(x)


def material_bytes(materials):
    """Byte counts from shapes and dtypes only: the float64 sums (S, S^row, S^col) and their copies at N/4 and N/2,
    the float32 block gradients, and the materials' tensors and numbers (8 bytes each)."""
    cfg = materials["run"]
    shapes = cfg["shapes"]
    sums = 8 * sum(m * k + m * m + k * k for m, k in shapes)
    tensors, scalars = [], []
    _walk(materials["matrices"], tensors, scalars)
    out = dict(sums=sums, sum_copies=2 * sums, block_gradients=4 * cfg["n_blocks"] * sum(m * k for m, k in shapes),
               materials_tensors=sum(t.numel() * t.element_size() for t in tensors), materials_scalars=8 * len(scalars))
    out["total"] = sum(out.values())
    return out


def materials_finite(materials):
    tensors, scalars = [], []
    _walk(materials["matrices"], tensors, scalars)
    return bool(all(bool(torch.isfinite(t).all()) for t in tensors) and all(math.isfinite(x) for x in scalars))


def time_mode(ckpt_path, probe_path, reserved_dir, reserved_json, *, b_mb, device, compile_on=True, n=FP.PROBE_N,
              seq_len=T.SEQ_LEN, n_blocks=N_BLOCKS, stages=None):
    """Everything computed by run(); only TIME_KEYS returned, no value of a material or a composite."""
    st = stages if stages is not None else Stages(device)
    materials, comps, info = run(ckpt_path, probe_path, reserved_dir, reserved_json, b_mb=b_mb, device=device,
                                 compile_on=compile_on, n=n, seq_len=seq_len, n_blocks=n_blocks, stages=st)
    out = dict(stages=dict(st.seconds), seconds_total=st.total(), gpu_memory=gpu_memory(device),
               settings={k: materials["run"][k] for k in TIME_SETTINGS}, material_bytes=material_bytes(materials),
               materials_finite=materials_finite(materials))
    del materials, comps, info
    return out


def values_mode(ckpt_path, probe_path, reserved_dir, reserved_json, *, b_mb, device, compile_on=True, n=FP.PROBE_N,
                seq_len=T.SEQ_LEN, n_blocks=N_BLOCKS, stages=None):
    """(materials, composites, info) of run()."""
    return run(ckpt_path, probe_path, reserved_dir, reserved_json, b_mb=b_mb, device=device, compile_on=compile_on,
               n=n, seq_len=seq_len, n_blocks=n_blocks, stages=stages)


# ----------------------------------------------------------------------------- the command line

def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("time", "estimate"):
        p = sub.add_parser(name)
        p.add_argument("--ckpt", required=True)
        p.add_argument("--probe-seqs", required=True)
        p.add_argument("--reserved-dir", required=True)
        p.add_argument("--reserved-json", required=True)
        p.add_argument("--probe-mbs", required=True, type=int, choices=MBS_CHOICES)
    sub.choices["time"].add_argument("--out-record", required=True)
    sub.choices["estimate"].add_argument("--out", required=True)
    sub.choices["estimate"].add_argument("--val-jsonl")
    return ap.parse_args(argv)


def gpu_device():
    if not torch.cuda.is_available():
        raise RuntimeError("figb_estimate.py runs on the GPU")
    return torch.device("cuda", 0)


def fmt_s(x):
    return "-" if x is None else f"{x:.3f}"


def time_lines(rec):
    """The screen of time: these four lines and no other."""
    mem = rec.get("gpu_memory") or {}
    return [f"status: {rec['status']}", f"seconds_total: {fmt_s(rec.get('seconds_total'))}",
            f"seconds_first_microbatch: {fmt_s((rec.get('stages') or {}).get('first_microbatch'))}",
            f"max_gpu_memory_allocated_bytes: {mem.get('max_allocated', '-')}"]


WHERE_LAST = 3  # exception_where keeps the innermost frames wherever they are (torch, the standard library)


def exception_where(e):
    """Where e was raised, with no value: "<file name>:<line> <function>" of the traceback's frames whose file is in
    this folder (figb_estimate.py, train_exp07.py, ...) and of its last WHERE_LAST frames, each frame once, outermost
    first."""
    frames = traceback.extract_tb(e.__traceback__)
    keep = set(range(max(0, len(frames) - WHERE_LAST), len(frames)))
    for i, f in enumerate(frames):
        # a name such as "<frozen ...>" is no path: resolved, it would land in the working directory
        if Path(f.filename).is_absolute() and Path(f.filename).resolve().parent == HERE:
            keep.add(i)
    return [f"{Path(frames[i].filename).name}:{frames[i].lineno} {frames[i].name}" for i in sorted(keep)]


def time_command(args, *, n, seq_len, compile_on, device):
    t0 = time.perf_counter()
    st = None
    try:
        device = device if device is not None else gpu_device()
        st = Stages(device)
        out = time_mode(args.ckpt, args.probe_seqs, args.reserved_dir, args.reserved_json, b_mb=args.probe_mbs,
                        device=device, compile_on=compile_on, n=n, seq_len=seq_len, stages=st)
        rec = dict(status="complete", **out, exception_type=None, exception_text=None, exception_where=None)
    except Exception as e:  # noqa: BLE001 - the record keeps the type, the text and where; the screen only the status
        rec = dict(status="failed", stages=dict(st.seconds) if st else {}, seconds_total=time.perf_counter() - t0,
                   gpu_memory=gpu_memory(device if isinstance(device, torch.device) else None), settings=None,
                   material_bytes=None, materials_finite=None, exception_type=type(e).__name__,
                   exception_text=str(e), exception_where=exception_where(e))
    C.write_checked(args.out_record, C.json_text({k: rec[k] for k in TIME_RECORD_KEYS}))
    print("\n".join(time_lines(rec)))
    return 0 if rec["status"] == "complete" else 1


def val_losses(path, step):
    """The raw val losses at step, one per val row (subset and kinds kept)."""
    out = []
    for row in T.read_jsonl(path):
        raw = (row.get("versions") or {}).get("raw")
        if row.get("step") == step and raw is not None:
            out.append(dict(subset_m=row.get("subset_m"), kinds=row.get("kinds"), loss=raw.get("loss")))
    return out


def write_replace(path, write):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def estimate_command(args, *, n, seq_len, compile_on, device):
    try:
        return _estimate(args, n=n, seq_len=seq_len, compile_on=compile_on, device=device)
    except Exception as e:  # noqa: BLE001 - one line, the type and the text (which carry no value)
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


def _estimate(args, *, n, seq_len, compile_on, device):
    device = device if device is not None else gpu_device()
    st = Stages(device)
    t_start = T._utc_now()
    materials, comps, info = values_mode(args.ckpt, args.probe_seqs, args.reserved_dir, args.reserved_json,
                                         b_mb=args.probe_mbs, device=device, compile_on=compile_on, n=n,
                                         seq_len=seq_len, stages=st)
    meta = info["meta"]
    point = dict(run_id=meta["run_id"], step=meta["step"], tokens=meta.get("tokens"),
                 lr=dict(matrix_lr=meta.get("matrix_lr"), aux_lr=meta.get("aux_lr"), lr_mult=meta.get("lr_mult")),
                 val_raw=val_losses(args.val_jsonl, meta["step"]) if args.val_jsonl else None,
                 K=materials["run"]["K"], kappa_w=comps["kappa_w"], probe_mbs=args.probe_mbs, env=T.env_record(device),
                 started_at=t_start, seconds=dict(st.seconds), seconds_total=st.total(),
                 gpu_memory=gpu_memory(device), code=dict(figb_estimate_sha256=T.sha256_file(Path(__file__)),
                                                         figb_probe_sha256=T.sha256_file(HERE / "figb_probe.py"),
                                                         train=T.code_record()),
                 ckpt=info["ckpt"], ckpt_sha256=info["ckpt_sha256"], probe_seqs_sha256=info["probe_seqs_sha256"],
                 reserved_file=info["reserved_file"], reserved_file_sha256=info["reserved_file_sha256"],
                 params_sha256=info["params_sha256"], precision=info["precision"])
    prefix = Path(args.out)
    pt, js = prefix.with_name(prefix.name + ".pt"), prefix.with_name(prefix.name + ".json")
    write_replace(pt, lambda tmp: torch.save(materials, tmp))
    C.write_checked(js, C.json_text(jsonable(dict(point=point, composites=comps))))
    shas = {pt.name: T.sha256_file(pt), js.name: T.sha256_file(js)}
    sha_file = prefix.with_name(prefix.name + ".sha256.json")
    C.write_checked(sha_file, C.json_text(shas))
    for name, sha in shas.items():
        print(f"written: {name} sha256 {sha}")
    print(f"written: {sha_file.name}")
    return 0


def main(argv=None, *, n=FP.PROBE_N, seq_len=T.SEQ_LEN, compile_on=True, device=None):
    """The command line (production values only); the keywords are the tests' way to smaller sizes on the CPU."""
    args = parse(sys.argv[1:] if argv is None else argv)
    kw = dict(n=n, seq_len=seq_len, compile_on=compile_on, device=device)
    if args.cmd == "time":
        return time_command(args, **kw)
    return estimate_command(args, **kw)


if __name__ == "__main__":
    sys.exit(main())
