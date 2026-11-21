"""exp03 TODO12 Q2 (todo/todo12.md revision 12, "Q2の事前登録"; spec 14-7 part 1 sec. 3): the probe driver on the
saves of one group.

    torchrun --standalone --nproc_per_node=1 scripts/track3_cmp_q2_probe.py --group <group> --data-dir <dir>
        [--skip-j <j,...>] [--cluster <name>]

The group's content is read from $PROJECT/q2/select/<group>.json (scripts/track3_cmp_q2.py select or check-groups);
no save path is given on the command line. --data-dir is the folder of Track 3's fineweb_train_*.bin (103 shards).

The model and the shard loader are the training's (track3_cmp_w.py and track3_cmp_h.py at 1ad7d1f, the same lines in
both), copied unchanged between the "copy begin" and "copy end" marks; their SHA-256 is checked here before anything
runs. The probe data: the last 8 of the 103 shards in name order cut into blocks of 65,536 sequences, block 0 (sec.
3-3), read once; the training of each group must stay below the reserved shards (track3_sweep_common.shard_plan, the
function the training copies call). For each save j (sec. 3-4): its SHA-256, torch.load(weights_only=True), the step,
train_steps, code_sha256, common_sha256 and the matrices' momentum (the mu of the one optimizer with mu, which must
hold the 72 matrices; the save's config has no momentum) against the group's content, load_state_dict(strict),
|W_l|_F, then one probe of 1,024 microbatches of 64 sequences (track3_cbs_probe.probe_grads) into three MuonHSums2:
the whole (R = 1,024) and, unless MEASURE_HALVES is False outside the 24 points of revision 12 item 15 (1), the first
and the second half (R = 512 each); per sums matrix_values2, composite2 and muonh_up (composite_R with R_l = |W_l|_F),
the matrices' lr multiplier at s, the probe's mean loss, the times and the GPU memory. One record per point,
$PROJECT/q2/points/<group>[_r<n>]/j<j>.json, created exclusively (a measurement again goes to the next _r<n>); the
job's ledger $PROJECT/ledger/runs_q2/<group>_j<job id>.json; the log $PROJECT/q2/logs/<group>_j<job id>.log.

The screen (sec. 3-7) gets only "q2 <group> j<j> ok <seconds>" per point (an invalid point too), "q2 <group> stop:
<code>" and "q2 <group> end". Everything else (tracebacks, warnings, torch's messages) goes to the log: the standard
output and error are moved to the log at the file descriptors, and every exception is caught. Exit 0 at the end, 2 at a
stop (sha256, check, nan, load, data, overlap, oom, other; sec. 3-6), with the reason in full in the ledger and the log.
A point is recorded as invalid only when the shared code marks the whole probe invalid; the forms whose B is null are
listed in null_forms (the point's and each probe's); either way the next j runs (sec. 3-5, revision 1). --skip-j
records those js as invalid without measuring them (sec. 3-8).

Sec. 3-9 as part 1 revision 2 (spec 14-7 part 2b sec. 6) has it, for a group of 3-3: a content localized on DeltaAI
(it holds "localized") is checked against $PROJECT/q2/select/_final.json by the tool's final_chain and is not chosen
again (the ledger gets reselect "skipped (final)" and final_sha256); only with --cluster deltaai, else the stop check.
A content without "localized" (measured on Anvil) is chosen again as before (reselect "done").
"""
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_cmp_hparams as H  # noqa: E402
import track3_cmp_q2 as Q  # noqa: E402  (names and places; select is read when it is called)
import track3_muonh_composite as MC  # noqa: E402
import track3_sweep_common as SW  # noqa: E402
from track3_ledger import write_ledger  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
# Sec. 3-1: the training's model, GPT(vocab_size=50304, num_layers=12, model_dim=768)
VOCAB, LAYERS, DIM = 50304, 12, 768
N_MATRICES = 72
MATRIX_NAME = re.compile(r"blocks\.[0-9]+\.(attn|mlp)\.[a-z]+\.weight")
# Sec. 3-3 and revision 12 items 5-7: 65,536 sequences, 1,024 microbatches of 64, the halves R = 512
SEQ_LEN = P.SEQ
PROBE_SEQS = 65536
MB_SEQ = 64
TRAIN_GLOB = "fineweb_train_*.bin"
TRAIN_SHARDS, RESERVED = 103, 8
# Sec. 3-4 5 and 6-3: whether every group measures the halves; the 24 points of revision 12 item 15 (1) always do
MEASURE_HALVES = True
# Sec. 3-3: the SHA-256 of block 0, the same in the 4 groups of the check job (spec 14-7 part 2b sec. 6)
BLOCK0_SHA256 = "6cbab44df787c399571f346f4d0d4e689ff21607050622405541c9a61c3e1702"
# Sec. 3-1: the source of the copies and the SHA-256 of the lines between each pair of marks
COPY_SOURCE = "1ad7d1f"
COPY_SHA256 = ("1d3985bde01098ea1cefc879f4f0c1e78f2f6f9a0a68d28f4901c84e9646111c",  # _load_data_shard
               "6bb76335c6248f63d46c9d93a509a29501d4fbaa9fd501e32af5895810f2e061")  # RMSNorm to the end of GPT
COPY_BEGIN, COPY_END = "# ---- copy begin:", "# ---- copy end"
# The keys of track3_sweep_common.Recorder.save's payload (recorded, not required)
SAVE_KEYS = ("batch_tokens", "code_sha256", "common_sha256", "config", "data_position", "model", "optimizers",
             "saved_at", "step", "torch", "train_steps")
STOP_CODES = ("sha256", "check", "nan", "load", "data", "overlap", "oom", "other")
# Sec. 3-5 (revision 1): the forms whose null B is recorded, muonh_up, S1's two, and the c_l weights' four
NULL_FORMS = ("muonh_up", "s1_d0", "s1_di", "muonh.up", "muonh.lo", "muonh.d0t0", "muonh.dit0")


class Stop(Exception):
    """A stop of sec. 3-6: its code (STOP_CODES) and the reason in full (for the ledger and the log only)."""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.code, self.detail = code, detail


# ----------------------------------------------------------------------------- the copies (sec. 3-1)

# ---- copy begin: scripts/track3_cmp_w.py lines 38-48 at 1ad7d1f (track3_cmp_h.py lines 46-56), unchanged
def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens
# ---- copy end


# ---- copy begin: scripts/track3_cmp_w.py lines 70-167 at 1ad7d1f (track3_cmp_h.py lines 78-175), unchanged
class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
# ---- copy end


def copied_sections(text):
    """The text strictly between each "copy begin" and "copy end" mark, in order (ValueError if the marks do not
    pair)."""
    out, cur = [], None
    for line in text.splitlines(keepends=True):
        if line.startswith(COPY_BEGIN):
            if cur is not None:
                raise ValueError("a copy begins inside another")
            cur = []
        elif line.startswith(COPY_END):
            if cur is None:
                raise ValueError("a copy ends that did not begin")
            out.append("".join(cur))
            cur = None
        elif cur is not None:
            cur.append(line)
    if cur is not None:
        raise ValueError("a copy does not end")
    return out


def check_copies(path=None):
    """Sec. 3-6: the copied lines must be COPY_SHA256 (tests/test_q2_probe.py checks these against 1ad7d1f)."""
    try:
        got = tuple(hashlib.sha256(s.encode()).hexdigest() for s in copied_sections(Path(path or __file__).read_text()))
    except (OSError, ValueError) as e:
        raise Stop("sha256", f"the copies cannot be read: {type(e).__name__}: {e}")
    if got != COPY_SHA256:
        raise Stop("sha256", f"the copies' SHA-256 are {got}, {COPY_SHA256} expected (the training's lines at "
                             f"{COPY_SOURCE})")


# ----------------------------------------------------------------------------- the model and the probe (sec. 3-1, 3-2, 3-4)

def device_of():
    return torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))


def build_model(device):
    """The training's model and compile (track3_cmp_w.py, track3_cmp_h.py); its forward runs in bf16 as in the
    training (the embedding is bf16 and every Linear takes the input's type)."""
    model = GPT(vocab_size=VOCAB, num_layers=LAYERS, model_dim=DIM).to(device)
    model.compile(dynamic=False)
    return model


def matrices(model):
    """Sec. 3-2: the names and parameters of named_parameters() that start with blocks. and are 2-D, in that order."""
    named = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
    if len(named) != N_MATRICES or not all(MATRIX_NAME.fullmatch(n) for n, _ in named):
        raise Stop("check", f"the model has {len(named)} 2-D parameters of blocks, {N_MATRICES} expected, or one is "
                            "not named blocks.<i>.<attn|mlp>.<x>.weight")
    return [n for n, _ in named], [p for _, p in named]


class LossSum(nn.Module):
    """The model, with the sum of the losses its forward returns kept (sec. 3-4 4): the forward's value is returned as
    it is, and its detached copy is added up in float64 for the probe's mean loss. The shared code is not changed."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.reset()

    def reset(self):
        self.total, self.calls = None, 0

    def forward(self, inputs, targets):
        loss = self.model(inputs, targets)
        d = loss.detach().to(torch.float64)
        self.total = d if self.total is None else self.total + d
        self.calls += 1
        return loss

    def total_value(self):
        return None if self.total is None else float(self.total)


def feed_point(grads_iter, targets, mb_seq, timer=None):
    """Sec. 3-4 5: microbatch i (from 0) of the probe goes to every (sums, lo, hi) of targets with lo <= i < hi, each
    microbatch one group as feed_many with k = 1 makes it: sums.add_group([g / sums.b for g in grads]). Every sums
    must take exactly its R groups. Returns the number of microbatches."""
    for i, (sums, lo, hi) in enumerate(targets):
        if sums.b != mb_seq or hi - lo != sums.R:
            raise ValueError(f"sums {i}: b = {sums.b}, R = {sums.R} for microbatches {lo}..{hi - 1} of {mb_seq}")
    n = 0
    for grads in grads_iter:
        t0 = time.perf_counter()
        for sums, lo, hi in targets:
            if lo <= n < hi:
                sums.add_group([g / sums.b for g in grads])
        n += 1
        E._sync(grads[0] if grads else None)
        P._add(timer, "copy_accumulate", t0)
    for i, (sums, lo, hi) in enumerate(targets):
        if sums.count != sums.R:
            raise ValueError(f"{n} microbatches: sums {i} has {sums.count} of R = {sums.R} groups")
    return n


def muonh_up(mats, w_frob, kappa_w):
    """Sec. 3-4 7: composite_R (track3_muonh_composite, the R_l = |W_l|_F weights) with composite2's kappa_w; B = n / m
    in sequences, None when m is None, m <= 0 or a matrix is invalid; tokens = sequences x 1,024."""
    c = MC.composite_R(mats, w_frob, kappa_w)
    ok = c["m"] is not None and c["m"] > 0 and not c["invalid"]
    return dict(N=c["N"], D=c["D"], n=c["n"], m=c["m"], note=c["note"], invalid=c["invalid"],
                **E.seq_tok("b", c["n"] / c["m"] if ok else None))


def null_forms(values):
    """Sec. 3-5 (revision 1): the forms of NULL_FORMS whose B is null (signal <= 0, m <= 0 or m None), in that order."""
    b = {"muonh_up": values["muonh_up"]["b_seq"], "s1_d0": values["s1"]["d0"]["b_s1_seq"],
         "s1_di": values["s1"]["di"]["b_s1_seq"]}
    b.update({f"muonh.{f}": values["muonh"][f]["b_muonh_seq"] for f in P.FORMS})
    return [f for f in NULL_FORMS if b[f] is None]


def values_of(c2, up):
    """Sec. 3-4 8: composite2's values (muonh's four forms with the c_l weights, s1, simple, radial, width, invalid and
    its reason, kappa_w, kappa_stationary, matrices) with muonh_up, for s1's d0 and di N_s1, n = N_s1^2 and m = D^2
    (None when D <= 0, as alg1_terms2), and null_forms (sec. 3-5)."""
    out = dict(c2)
    out["muonh_up"] = up
    out["s1"] = {f: dict(v, N_s1=c2["N_s1"], n=c2["N_s1"] ** 2,
                         m=v["D"] ** 2 if E.finite(v["D"]) and v["D"] > 0 else None) for f, v in c2["s1"].items()}
    out["null_forms"] = null_forms(out)
    return out


class _Cfg(NamedTuple):
    """What track3_cmp_hparams.resolve reads of track3_cmp_common.CmpConfig."""
    method: str
    setting: str
    mu: object
    lr_mult: float
    restore: bool


def cooldown_frac(content):
    """Sec. 3-4 9: the matrices' cooldown_frac of the group's run, from the training's own track3_cmp_hparams.resolve
    (the save's config, track3_sweep_common's settings, holds none): cooldown_frac for MuonW and Muon1,
    matrix_cooldown_frac for MuonH and Muon2."""
    pair = "w" if content["method"] in H.PAIRS["w"] else "h"
    cfg = _Cfg(content["method"], content["setting"], content.get("mu"), float(content.get("lr_mult") or 1.0), False)
    try:
        hp, _ = H.resolve(pair, cfg, content["batch_tokens"])
    except SystemExit as e:
        raise Stop("check", f"track3_cmp_hparams.resolve refuses the group's settings: {e}")
    return hp.cooldown_frac if pair == "w" else hp.matrix_cooldown_frac


def lr_mult(s, K_run, cf):
    """Sec. 3-4 9: the matrices' lr multiplier of the training after s updates (set_hparams of the copies): 1 while
    s / K_run < 1 - cf, then (1 - s / K_run) / cf; 0 at s = K_run."""
    if s == K_run:
        return 0.0
    progress = s / K_run
    return 1.0 if progress < 1 - cf else (1 - progress) / cf


def halves_of(group):
    """Sec. 3-4 5 and 6-3: the halves are measured everywhere unless MEASURE_HALVES is False, and always at the 24
    points of revision 12 item 15 (1) (revision 12 item 6)."""
    return MEASURE_HALVES or group.first_24


# ----------------------------------------------------------------------------- the data (sec. 3-3)

def probe_data(data_dir):
    """Block 0 of the probe blocks (65,536 sequences) of the last 8 of the 103 train shards in name order, read with the
    copied _load_data_shard; its SHA-256 is checked against BLOCK0_SHA256 when that is set."""
    files = sorted(Path(data_dir).glob(TRAIN_GLOB))
    if len(files) != TRAIN_SHARDS:
        raise Stop("data", f"{len(files)} files match {TRAIN_GLOB} in {data_dir}, {TRAIN_SHARDS} expected")
    try:
        reserved = P.reserved_shards(files, n=RESERVED)
        blocks = P.probe_blocks(reserved, seqs=PROBE_SEQS, seq_len=SEQ_LEN)
        if not blocks:
            raise ValueError("the reserved shards give no block")
        inputs, targets, rec = P.read_block(_load_data_shard, blocks[0], PROBE_SEQS, SEQ_LEN)
    except Exception as e:  # noqa: BLE001 - every failure to read the block is the stop "data"
        raise Stop("data", f"block 0 cannot be read: {type(e).__name__}: {e}")
    if BLOCK0_SHA256 is not None and rec["sha256"] != BLOCK0_SHA256:
        raise Stop("sha256", f"block 0 has SHA-256 {rec['sha256']}, {BLOCK0_SHA256} expected")
    return dict(inputs=inputs, targets=targets, block=dict(rec, file_name=Path(rec["file"]).name),
                first_reserved=reserved[0][0], n_blocks=len(blocks))


@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def shards_used(data_dir, batch_tokens, K):
    """Sec. 3-3: the shards the training read for K batches of batch_tokens tokens, shards_used of
    track3_sweep_common.shard_plan, the function both training copies call before training (the files in name order;
    the rest of a shard is dropped when pos + B + 1 >= its tokens), over data_dir's fineweb_train_*.bin."""
    with _cwd(data_dir):
        try:
            plan = SW.shard_plan(TRAIN_GLOB, batch_tokens, K)
        except SystemExit as e:
            raise Stop("data", f"track3_sweep_common.shard_plan: {e}")
    return plan["shards_used"]


# ----------------------------------------------------------------------------- one point (sec. 3-4)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matrix_optimizer(payload):
    """The matrices' optimizer of the save: the one optimizer whose param groups hold mu (Muon or MuonH; AdamW's hold
    betas), as (its index, the mu of each of its groups, the number of parameters its groups hold); None unless there
    is exactly one such optimizer and every one of its groups has a float mu. Not taken from the index alone (the
    answer of 2026-11-18 to the question on sec. 3-4 1)."""
    try:
        found = [(i, o["param_groups"]) for i, o in enumerate(payload["optimizers"])
                 if any("mu" in g for g in o["param_groups"])]
        if len(found) != 1:
            return None
        i, groups = found[0]
        mus = [g.get("mu") for g in groups]
        n = sum(len(g["params"]) for g in groups)
    except (KeyError, TypeError):
        return None
    return (i, mus, n) if all(type(m) is float for m in mus) else None


def read_save(j, point, content):
    """Sec. 3-4 1: (payload, what is recorded of it). The file's SHA-256 (sha256), torch.load (load), then the step,
    train_steps, code_sha256 and common_sha256 against the group's content, and the matrices' momentum, which the
    save's config (track3_sweep_common's settings) does not hold: the mu of every param group of the matrices'
    optimizer must be the group's beta, and that optimizer must hold the N_MATRICES matrices (check)."""
    path = Path(point["path"])
    try:
        sha = sha256_file(path)
    except OSError as e:
        raise Stop("load", f"j{j}: the save cannot be read: {type(e).__name__}: {e}")
    if sha != point["sha256"]:
        raise Stop("sha256", f"j{j}: {path} has SHA-256 {sha}, {point['sha256']} expected")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001 - every failure to load is the stop "load"
        raise Stop("load", f"j{j}: torch.load fails: {type(e).__name__}: {e}")
    if not isinstance(payload, dict):
        raise Stop("check", f"j{j}: the save is a {type(payload).__name__}, not a dict")
    want = dict(step=point["s"], train_steps=content["K_run"], code_sha256=content["code_sha256"],
                common_sha256=content["common_sha256"])
    bad = [k for k, v in want.items() if type(payload.get(k)) is not type(v) or payload.get(k) != v]
    opt = matrix_optimizer(payload)
    if opt is None:
        bad.append("the matrices' optimizer (not exactly one optimizer with mu)")
    else:
        if opt[2] != N_MATRICES:
            bad.append(f"the number of parameters of the matrices' optimizer ({opt[2]}, {N_MATRICES} expected)")
        if any(m != content["beta_value"] for m in opt[1]):
            bad.append("the matrices' momentum")
    if bad:
        raise Stop("check", f"j{j}: the save's {', '.join(bad)} differ from the group's "
                            f"({ {k: payload.get(k) for k in want} }, momentum {None if opt is None else opt[1]}; "
                            f"group {want}, beta {content['beta_value']})")
    groups = payload["optimizers"][opt[0]]["param_groups"]
    info = dict(keys=sorted(payload), keys_as_recorder_save=sorted(payload) == list(SAVE_KEYS), mu=opt[1][0],
                matrix_optimizer=opt[0], matrix_optimizer_params=opt[2],
                cooldown_frac=[g.get("cooldown_frac") for g in groups], saved_at=payload.get("saved_at"),
                torch=payload.get("torch"))
    return payload, info


def measure_point(model, wrap, names, params, data, beta, s, halves, timer):
    """Sec. 3-4 3-8 on the model as loaded: |W_l|_F, one probe of PROBE_SEQS sequences in microbatches of MB_SEQ into
    the whole (R = PROBE_SEQS / MB_SEQ) and, with halves, the first and the second half (R / 2 each), and the values of
    each. A loss or a gradient that is not finite raises the shared code's ProbeError."""
    w_frob = [float(torch.linalg.matrix_norm(p.detach().to(torch.float64))) for p in params]
    if not all(math.isfinite(w) for w in w_frob):
        raise Stop("nan", "a matrix's |W|_F is not finite")
    shapes = [tuple(p.shape) for p in params]
    R = PROBE_SEQS // MB_SEQ
    parts = [("whole", P.MuonHSums2(shapes, R, MB_SEQ), 0, R)]
    if halves:
        parts += [("first_half", P.MuonHSums2(shapes, R // 2, MB_SEQ), 0, R // 2),
                  ("second_half", P.MuonHSums2(shapes, R // 2, MB_SEQ), R // 2, R)]
    wrap.reset()
    grads = P.probe_grads(wrap, params, data["inputs"], data["targets"], MB_SEQ, names=names, timer=timer)
    try:
        n = feed_point(grads, [(sums, lo, hi) for _, sums, lo, hi in parts], MB_SEQ, timer)
    finally:
        grads.close()
    est = {}
    for i, (key, sums, _, _) in enumerate(parts):
        t0 = time.perf_counter()
        mats = P.matrix_values2(sums, params, names=names, timer=timer)
        c2 = P.composite2(mats, sums.R, sums.b, beta, s)
        est[key] = values_of(c2, muonh_up(mats, w_frob, c2["kappa_w"]))
        parts[i] = None  # the sums of one part are let go before the next part's decompositions
        del sums, mats
        timer.add("estimate", time.perf_counter() - t0)
    loss_sum = wrap.total_value()
    seqs = data["inputs"].shape[0]
    probe = dict(seqs=seqs, seq_len=data["inputs"].shape[1], mb_seq=MB_SEQ, microbatches=n, R=R, b=MB_SEQ,
                 halves=halves, loss_sum=loss_sum,
                 loss_mean=None if loss_sum is None else loss_sum / (seqs * data["inputs"].shape[1]))
    return dict(w_frob=w_frob, estimates=est, probe=probe)


def invalid_of(est):
    """Sec. 3-5 (revision 1): a point is invalid only when the shared code marks the whole probe invalid. A form whose
    B is null is listed in null_forms instead (the forms a group uses differ, revision 12 item 12)."""
    whole = est["whole"]
    return (True, whole["invalid_reason"]) if whole["invalid"] else (False, None)


# ----------------------------------------------------------------------------- the group (sec. 3-3 to 3-9)

def read_content(pl, group):
    """The group's content (sec. 2), checked for the fields the driver reads."""
    path = pl["select"] / f"{group.name}.json"
    if not path.is_file():
        raise Stop("check", f"{path} does not exist (select or check-groups has not written it)")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise Stop("check", f"{path} cannot be read: {type(e).__name__}: {e}")
    pts = data.get("points") if isinstance(data.get("points"), list) else []
    ok = (data.get("group") == group.name and data.get("kind") == group.kind and data.get("method") == group.method
          and data.get("beta") == group.beta and data.get("beta_value") == Q.BETA_VALUE[group.beta]
          and type(data.get("K_run")) is int and type(data.get("batch_tokens")) is int
          and all(isinstance(data.get(k), str) for k in ("run_id", "setting", "code_sha256", "common_sha256"))
          and len(pts) == group.n_points
          and [p.get("j") if isinstance(p, dict) else None for p in pts] == list(range(1, group.n_points + 1))
          and all(type(p.get("s")) is int and 1 <= p["s"] <= data["K_run"] and isinstance(p.get("path"), str)
                  and isinstance(p.get("sha256"), str) for p in pts))
    if not ok:
        raise Stop("check", f"{path} is not the content of {group.name} (spec 14-7 sec. 2)")
    return data, sha256_file(path)


def reselect(group, content, pl):
    """Sec. 3-9: the group chosen again, just before measuring, by the tool's select function; the run must be the
    content's."""
    try:
        got = Q.choose(group, pl["plan"], pl["runs"])
    except Exception as e:  # noqa: BLE001
        raise Stop("check", f"the group cannot be chosen again: {type(e).__name__}: {e}")
    if got is None or got[1].get("run_id") != content["run_id"]:
        raise Stop("check", f"choosing {group.name} again gives {None if got is None else got[1].get('run_id')}, "
                            f"not {content['run_id']}")


def parse_skip(text, group):
    if not text:
        return set()
    if not re.fullmatch(r"[1-9](,[1-9])*", text):
        raise Stop("check", f"--skip-j {text!r} is not j,j,...")
    js = {int(x) for x in text.split(",")}
    if not js <= set(range(1, group.n_points + 1)):
        raise Stop("check", f"--skip-j {text!r} names a j the group does not have")
    return js


def git_text(*args):
    try:
        r = subprocess.run(["git", "-C", str(REPO), "--no-optional-locks", *args], capture_output=True, text=True,
                           timeout=60)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def environment(cluster, environ, device):
    """Sec. 3-4 10: the cluster (--cluster, else SLURM_CLUSTER_NAME), the GPU, torch, the driver's SHA-256, the commit."""
    head, porcelain = git_text("rev-parse", "HEAD"), git_text("status", "--porcelain")
    gpu = None
    if device.type == "cuda":
        try:
            gpu = torch.cuda.get_device_name(device)
        except Exception:  # noqa: BLE001 - recorded as unknown; the probe itself fails later if there is no GPU
            gpu = None
    return dict(cluster=cluster or environ.get("SLURM_CLUSTER_NAME"), gpu_name=gpu, device=str(device),
                torch_version=torch.__version__, cuda_version=torch.version.cuda,
                driver_sha256=sha256_file(__file__), commit=None if head is None else head.strip(),
                tree_clean=None if porcelain is None else porcelain == "")


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def gpu_memory(device):
    if device.type != "cuda":
        return dict(max_allocated_mib=None, max_reserved_mib=None)
    return dict(max_allocated_mib=torch.cuda.max_memory_allocated(device) / 2 ** 20,
                max_reserved_mib=torch.cuda.max_memory_reserved(device) / 2 ** 20)


OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


def code_of(e):
    """The stop code of an exception (sec. 3-6)."""
    if isinstance(e, Stop):
        return e.code
    if isinstance(e, P.ProbeError):
        return "nan"
    if isinstance(e, OOM) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower()):
        return "oom"
    return "other"


def run(args, group, job, pl, screen, log, environ):
    """The group's measurement; returns the exit code. Every exception becomes a stop: its code on the screen, its
    text and traceback in the ledger and the log only."""
    t_start = time.perf_counter()
    led_path = pl["ledger"] / f"{group.name}_j{job}.json"
    led = dict(spec=f"{Q.SPEC} sec. 2", group=group.name, kind=group.kind, job_id=job, status="running",
               start_time=now_text(), end_time=None, points_dir=None, skip_j=None, measure_halves=None,
               block0_sha256_constant=BLOCK0_SHA256, points_measured=0, points_invalid=0, stop=None, seconds={})
    created, measured, invalid, j_now = False, 0, 0, None
    try:
        if led_path.exists():
            raise Stop("check", f"{led_path} exists; a job's ledger is never replaced by another")
        device = device_of()
        led.update(environment(args.cluster, environ, device))
        pl["ledger"].mkdir(parents=True, exist_ok=True)
        write_ledger(led_path, led, create=True)
        created = True
        led["points_dir"] = Q.new_points_dir(pl["points"], group.name).name
        write_ledger(led_path, led)
        check_copies()
        content, select_sha = read_content(pl, group)
        skip = parse_skip(args.skip_j, group)
        halves = halves_of(group)
        led.update(select_sha256=select_sha, run_id=content["run_id"], skip_j=sorted(skip), measure_halves=halves)
        if group.kind == "q2":
            try:
                final = Q.final_chain(group.name, content, pl["select"])
            except Q.ToolError as e:
                raise Stop("check", f"the content's chain to the final selection: {e}")
            if final is None:
                reselect(group, content, pl)
                led["reselect"] = "done"
            elif args.cluster != "deltaai":
                raise Stop("check", f"the content is localized (final) but --cluster is {args.cluster!r}, not deltaai")
            else:
                led.update(reselect="skipped (final)", final_sha256=final)
        cf = cooldown_frac(content)
        t0 = time.perf_counter()
        data = probe_data(args.data_dir)
        used = shards_used(args.data_dir, content["batch_tokens"], content["K_run"])
        try:
            P.check_no_overlap(used, data["first_reserved"])
        except ValueError as e:
            raise Stop("overlap", str(e))
        led.update(block=data["block"], shards_used=used, first_reserved_index=data["first_reserved"],
                   cooldown_frac=cf)
        led["seconds"]["data"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        model = build_model(device)
        names, params = matrices(model)
        wrap = LossSum(model)
        led["seconds"]["model"] = time.perf_counter() - t0
        led.update(matrix_names=names, matrix_shapes=[list(p.shape) for p in params])
        write_ledger(led_path, led)
        points_dir = pl["points"] / led["points_dir"]
        first = True
        for point in content["points"]:
            j_now = j = point["j"]
            t0 = time.perf_counter()
            base = dict(spec=f"{Q.SPEC} sec. 3-4", group=group.name, kind=group.kind, run_id=content["run_id"],
                        method=content["method"], beta=content["beta"], beta_value=content["beta_value"],
                        seed=content["seed"], j=j, s=point["s"], K_run=content["K_run"], job_id=job,
                        save=dict(path=point["path"], sha256=point["sha256"]))
            if j in skip:
                rec = dict(base, invalid=True, skipped=True,
                           invalid_reason="not measured: --skip-j (NaN or Inf at this j twice, spec 14-7 sec. 3-8)",
                           null_forms=None, measured_at=now_text())
                write_ledger(points_dir / f"j{j}.json", rec, create=True)
                measured, invalid = measured + 1, invalid + 1
                screen(f"q2 {group.name} j{j} ok {time.perf_counter() - t0:.1f}")
                continue
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            timer = P.ProbeTimer()
            payload, info = read_save(j, point, content)
            try:
                model.load_state_dict(payload["model"], strict=True)
            except (RuntimeError, KeyError, TypeError) as e:
                raise Stop("check", f"j{j}: load_state_dict(strict=True): {type(e).__name__}: {e}")
            del payload
            timer.add("load", time.perf_counter() - t0)
            vals = measure_point(model, wrap, names, params, data, content["beta_value"], point["s"], halves, timer)
            bad, why = invalid_of(vals["estimates"])
            sec = timer.seconds
            total = time.perf_counter() - t0
            rec = dict(base, invalid=bad, invalid_reason=why, null_forms=vals["estimates"]["whole"]["null_forms"],
                       skipped=False, save=dict(base["save"], **info),
                       lr_mult=lr_mult(point["s"], content["K_run"], cf), cooldown_frac=cf,
                       progress=point["s"] / content["K_run"], probe=dict(vals["probe"], block=data["block"]),
                       w_frob=vals["w_frob"], estimates=vals["estimates"],
                       seconds=dict(load=sec.get("load", 0.0), forward_backward=sec.get("forward_backward", 0.0),
                                    copy_accumulate=sec.get("copy_accumulate", 0.0),
                                    decomposition=sec.get("svd", 0.0), estimate=sec.get("estimate", 0.0),
                                    total=total),
                       first_call=first, gpu_memory=gpu_memory(device), cluster=led.get("cluster"),
                       gpu_name=led.get("gpu_name"), torch_version=torch.__version__,
                       driver_sha256=led.get("driver_sha256"), commit=led.get("commit"), measured_at=now_text())
            write_ledger(points_dir / f"j{j}.json", rec, create=True)
            first = False
            measured, invalid = measured + 1, invalid + bool(bad)
            screen(f"q2 {group.name} j{j} ok {total:.1f}")
        led["status"] = "complete"
        code = None
    except BaseException as e:  # noqa: BLE001 - every exception is a stop (sec. 3-6, 3-7)
        code = code_of(e)
        detail = e.detail if isinstance(e, Stop) else f"{type(e).__name__}: {e}"
        log.write(f"stop {code} at j{j_now}: {detail}\n")
        traceback.print_exc(file=log)
        led.update(status="stopped", stop=dict(code=code, j=j_now, detail=detail, traceback=traceback.format_exc()))
    led.update(points_measured=measured, points_invalid=invalid, end_time=now_text())
    led["seconds"]["total"] = time.perf_counter() - t_start
    if created:
        try:
            write_ledger(led_path, led)
        except Exception:  # noqa: BLE001 - the log keeps it
            log.write("the ledger could not be written at the end\n")
            traceback.print_exc(file=log)
            code = code or "other"
    if code is None:
        screen(f"q2 {group.name} end")
        return 0
    screen(f"q2 {group.name} stop: {code}")
    return 2


@contextlib.contextmanager
def to_log(path):
    """Moves the standard output and error to the log, at the file descriptors (torch's own messages too) and in sys;
    yields (print one line on the screen, the log as a text file). Put back at the end."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    log_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    screen_file = os.fdopen(os.dup(saved[0]), "w")
    log = open(path, "a", buffering=1)
    sys_saved = sys.stdout, sys.stderr

    def screen(line):
        screen_file.write(line + "\n")
        screen_file.flush()

    try:
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        sys.stdout = sys.stderr = log
        yield screen, log
    finally:
        sys.stdout, sys.stderr = sys_saved
        log.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, log_fd):
            os.close(fd)
        log.close()
        screen_file.close()


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--group")
    ap.add_argument("--data-dir")
    ap.add_argument("--skip-j", default="")
    ap.add_argument("--cluster")
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            args, rest = ap.parse_known_args(argv)
    except SystemExit:
        args, rest = None, None
    name = args.group if args is not None and args.group in Q.BY_NAME else "?"
    job = environ.get("SLURM_JOB_ID") or ""
    project = environ.get("PROJECT")
    if name == "?" or rest or not args.data_dir or not re.fullmatch(r"[0-9]+", job) or not project:
        print(f"q2 {name} stop: check", flush=True)  # nothing else: the reason would name the arguments
        return 2
    pl = Q.places(project)
    try:
        pl["logs"].mkdir(parents=True, exist_ok=True)
        log_path = pl["logs"] / f"{name}_j{job}.log"
        with to_log(log_path) as (screen, log):
            log.write(f"{now_text()} q2 driver {name} job {job} argv {argv if argv is not None else sys.argv}\n")
            return run(args, Q.BY_NAME[name], job, pl, screen, log, environ)
    except Exception:  # noqa: BLE001 - the log cannot be made: nothing but the code is shown
        print(f"q2 {name} stop: other", flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
