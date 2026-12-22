"""
train_gpt_simple_muonh.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.

Differs from `train_gpt_simple.py` only in the init and the optimizer: the matrix-parameter
Muon update is replaced by MuonH (the same Newton-Schulz orthogonalised direction, applied
via a hyperball projection that preserves the Frobenius norm of every hidden 2D weight
matrix at every step), and the residual-side projections / mlp.fc are initialised with
per-module multipliers on the default Kaiming init so MuonH has non-zero matrices to operate
on from step 0.

exp07 part 1 (train_exp07.py): a copy of third_party/modded_nanogpt/track3_37_muonh.py (#37, SHA-256
0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403), changed only as the table of sec. 3.2 of the
part 1 request (2026-12-22) lists; the designs are experiments/exp07_colab_abcd/design/ (v3). By the table's number:
  1. Size: 8 layers and width 384 (head_dim stays 128, so 3 heads), constants NUM_LAYERS and MODEL_DIM, not
     arguments; 52,874,112 parameters.
  2. Importable: what #37 does on import (reading sys.argv[0], the process group, the log, the data, the model and
     the training) runs in main(); NS5, the polar factor, muon_update, the Hyperball step, the LR multiplier, the
     matrix and auxiliary rules, the token stream, the init, the optimizers and one run's training are functions.
  3. Several runs in one process, in place of #37's num_trials loop: a JSON list of runs (or one run); every run of a
     process has the same batch tokens and training microbatch (checked before the first starts). Each run seeds and
     initialises again and makes new optimizers, momentum, token stream and records; the compiled model is reused.
  4. NS5: (a, b, c) = (3.4445, -4.7750, 2.0315) 5 times, all in float32 (#37: bfloat16, (2, -1.5, 0.5) 12 times);
     the division by ||X||_F + 1e-7 (over dim (-2, -1), keepdim) and the transpose of a tall input are #37's, but
     ||X||_F is _fro_norm_f32 (the square root of the float32 sum of squares, the input kept float32) in place of
     X.norm(). The reason (decided 2026-12-22):
     Macのtorch 2.14のCPUでは、float32の.norm()の相対誤差が589,824要素で1.41e-5、147,456要素で2.2e-6だった
     （2026-12-22、Macでの測定）。式（Frobeniusノルム）とfloat32は変えず、和の取り方だけを変える。
     二乗の和がfloat32の範囲（約3.4e38）を超えるとinfになる。
  5. Exact polar factor (line 1): U V^T from float32 torch.linalg.svd(C, full_matrices=False); not compiled.
  6. Momentum: muon_update's lines are #37's; beta is the run's mu (0 allowed); polar ("ns5" or "svd") chooses the
     map applied to C.
  7. Hyperball: scale_invariant_update_'s formula is #37's; the update is float32 now, so its norms are computed in
     float32, each (p_norm, u_norm, new_norm) by _fro_norm_f32 in place of .norm(). The reason is the one of 4:
     Macのtorch 2.14のCPUでは、float32の.norm()の相対誤差が589,824要素で1.41e-5、147,456要素で2.2e-6だった
     （2026-12-22、Macでの測定）。式（Frobeniusノルム）とfloat32は変えず、和の取り方だけを変える。
     二乗の和がfloat32の範囲（約3.4e38）を超えるとinfになる。
  8. LR shape: no decay (#37's cooldown_frac and the decay in set_hparams are gone); the multiplier at step t (from 0)
     is min(1, (t + 1) / W) for a warmup of W steps, 1 for W = 0, the same on every group of MuonH and of the
     auxiliary AdamW.
  9. Matrix LR: lr_ref x sqrt(kappa), kappa = B / 524,288 (B: the batch's tokens).
 10. Auxiliary AdamW: #37's LRs (0.910, 0.0064, 0.0195) x min(sqrt(kappa), 1) x aux_mult, beta2 = 0.95^kappa; beta1,
     eps and weight decay #37's; fused only on CUDA. B = 524,288 with aux_mult 1 gives #37's values bit for bit.
 11. Seed: torch.manual_seed and torch.cuda.manual_seed_all right before #37's init lines, which are unchanged; the
     SHA-256 of the initial parameters is recorded.
 12. Data: TokenStream (the request's sec. 3.3) replaces #37's training loader: the files of reserved_files.json's
     train_files, checked against the folder, in the seed's order, joined into one token stream.
 13. Training loss: the token mean of every step (the sum of the microbatch loss sums / B), kept on the device and
     written every TRAIN_LOG_EVERY steps, at the end and on an exception, with the step, tokens and LR multiplier.
 14. Training microbatch: the run's number of sequences (it divides B / 1024); #37's val keeps 64.
 15. Timing mode (the run's "timing"): a synchronize around the data, the forward and backward, the AdamW step and
     the MuonH step of every step, written to timing.jsonl; off, no synchronize is added.
 16. Dump (the run's "dump_step" k, from 1): for the 48 MuonH matrices, W_{k-1}, M_{k-1}, the raw gradient taken
     before opt.step() (#37's line 192 overwrites p.grad with C_k), C_k, M_k, and the batch's first token, in one file.
 17. float32: a run stops before it starts unless torch.get_float32_matmul_precision() is "highest" and
     torch.backends.cuda.matmul.allow_tf32 is False; the values are recorded.
 18. One GPU: when torch.distributed is initialised (torchrun), its world size must be 1 and #37's all_reduce,
     broadcast and all_gather run; when it is not (the CPU tests), they are skipped.
 19. Val: #37's (the first 10,485,760 tokens of fineweb_val_*.bin, the whole of it at fixed steps), from the run's
     data folder every val_every steps (0: none); distributed_data_generator is kept for it only. Part 2 replaces it
     (part 2b, c and d below).
 20. Length: the run's max_steps (part 2 adds the target, the caps and the 1.5x rule; part 2b below).
 21. Records: the run's folder (config.json, log.txt, train_loss.jsonl, end.json; timing.jsonl and dump_step<k>.pt
     when asked) in place of #37's logs/<uuid>.txt; end.json gives the end (part 2a, b).
 22. --no-compile turns off compiling the model and muon_update (for the tests); compiling, as #37, is the default.

exp07 part 2a (fixes of part 1, sec. 2.1 of the part 2 request, 2026-12-22):
  a. Init on the CPU: the process keeps a CPU model of the same shape; each run seeds (11) and applies #37's init
     lines to it, then copies every parameter into the training model (copy_, dtype kept: the embedding stays bf16),
     so that the initial values do not depend on the GPU's random numbers. The SHA-256 of both models is recorded; if
     they differ, the run ends as tool_error before its first step.
  b. Ends (todo1.md "止める規則とやり直し"): complete lets the process's next run start; data_exhausted, oom
     (torch.cuda.OutOfMemoryError), stopped_by_user (KeyboardInterrupt), tool_error (a failure of this tool itself)
     and exception (any other) stop the process after the run's records are written, with a non-zero exit code
     (EXIT_CODES); nonfinite (a training loss, checked when the losses are written, or a val loss that is NaN or Inf)
     follows --on-nonfinite: stop_process or next_run. interrupted is not written here: a killed process leaves no
     end.json, and part 3's tool tells that case.

exp07 part 2b (secs. 3.1 to 3.5 of the part 2 request, 2026-12-22, and the answers of the same day):
  c. Run keys: val_every is gone; ewa_taus, ewa_radius, val_subset_m, val_microbatch_seqs, val_grid, target_loss,
     fine_margin, fine_from_start, stop_at_target, stop_versions and ckpt_grid have no default; extra_val is optional.
  d. EWA copies (EWACopies): a float32 copy of every parameter per tau, set to the weights after W = warmup_steps
     steps and then moved after every step by _foreach_lerp_ (w_bar <- tau w_bar + (1 - tau) w). Versions: raw,
     ewa<tau>:keep (the copy) and ewa<tau>:restore (each of the 48 MuonH matrices scaled to the raw matrix's norm).
     A version is measured by saving the raw weights to one spare buffer, loading the version, the val, and loading
     the raw weights back, whose bits are checked (on the first load of a run, or on every load with
     restore_check="always").
  e. Val: #37's 10,240 sequences in 8 classes (i mod 8), each summed by itself; subset m is the classes r with
     r mod m = 0. The vals: step 0, the token grid T_k = round(5,000,000 x 2^(k/8)) at step ceil(T_k / B) (coarse: k a
     multiple of 4; fine: every k, from the start or after the val at which a version is within fine_margin of
     target_loss; val_grid "ends" has neither), the checkpoint steps, the last step and extra_val. val.jsonl has a row
     per val.
  f. Stops: target_reached (a stop version below target_loss at a val, with stop_at_target) or max_steps; S of each
     stop version (crossing_steps, linear between the two vals around the target) goes to end.json.
  g. Planner: run_all's next_run(done) gives the process's runs after the list; each gets part 1's prechecks.
"""

import os
import sys
import argparse
import datetime
import fnmatch
import hashlib
import json
import math
import re
import subprocess
import time
import traceback
from fractions import Fraction
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist


########################################
#           exp07: constants           #
########################################

NUM_LAYERS = 8  # exp07 (1): design A sec. 2
MODEL_DIM = 384
VOCAB_SIZE = 50304
N_PARAMS = 52_874_112
SEQ_LEN = 1024
REF_BATCH = 8 * 64 * 1024  # #37's batch: kappa = B / REF_BATCH
VAL_TOKENS = 20 * 524288  # #37's val
VAL_CLASSES = 8  # part 2b (e): sequence i of the val is in class i mod 8
VAL_CLASS_SEQS = VAL_TOKENS // SEQ_LEN // VAL_CLASSES  # 1,280
VAL_KINDS = ("initial", "coarse", "fine", "ckpt", "final", "extra")  # the order of a val.jsonl row's kinds
GRID_T0 = 5_000_000  # part 2b (e): T_0 of the token grid
TRAIN_LOG_EVERY = 100  # exp07 (13): steps between two writes of the training loss
TRAIN_PATTERN = "fineweb_train_*.bin"
VAL_PATTERN = "fineweb_val_*.bin"
FILES_PER_SEED = 8  # exp07 (12): seed s starts (s - 1) x 8 files later


def _dist():
    """exp07 (18): whether #37's process group is up (torchrun); the CPU tests run without one."""
    return dist.is_available() and dist.is_initialized()


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        # exp07 (12): pinned only when there is CUDA (the CPU tests have none)
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=torch.cuda.is_available())
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024, *, folder: Path, device):
    # exp07 (19): the val only, from the run's data folder (#37: the cwd), on the run's device; one GPU or none (18)
    files = sorted(Path(folder).glob(filename_pattern))
    world_size, rank = (dist.get_world_size(), dist.get_rank()) if _dist() else (1, 0)
    assert batch_size % world_size == 0
    local_batch_size = batch_size // world_size
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + rank * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device=device, dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device=device, dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


class DataExhausted(Exception):
    """exp07 (12): the token stream cannot give the next batch. The run ends as data_exhausted; the reserved files are
    never read."""


class ToolError(Exception):
    """exp07 part 2a (b): a failure of this tool itself (the CPU and the device initial values differ, ...). The run
    ends as tool_error."""


class NonFinite(Exception):
    """exp07 part 2a (b): a training or val loss is NaN or Inf. The run ends as nonfinite."""


# exp07 part 2a (b): the process's exit code when a run's end stops it
EXIT_CODES = dict(exception=1, data_exhausted=3, oom=4, nonfinite=5, tool_error=6, stopped_by_user=130)


def _shard_num_tokens(file: Path) -> int:
    """The token count in a shard's header (#37's form), without reading its tokens."""
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    return int(header[2])


def check_data(data_dir, reserved_json):
    """exp07 (12), request sec. 3.3: read reserved_files.json ({"train_files": [names], "reserved": [{"name": ...,
    "sha256": ...}, ...]}) and stop unless the folder's fineweb_train_*.bin are exactly its train_files and none of its
    reserved names is in the folder. The files' SHA-256 are checked by the preparing tool (part 3), not here. Returns
    the train_files names."""
    data_dir, reserved_json = Path(data_dir), Path(reserved_json)
    if not data_dir.is_dir():
        raise ValueError(f"data folder {data_dir} does not exist")
    spec = json.loads(reserved_json.read_text())
    if not isinstance(spec, dict) or sorted(spec) != ["reserved", "train_files"]:
        raise ValueError(f"{reserved_json}: the keys must be exactly train_files and reserved")
    train, reserved = spec["train_files"], spec["reserved"]
    if not (isinstance(train, list) and train and all(isinstance(n, str) for n in train)):
        raise ValueError(f"{reserved_json}: train_files must be a non-empty list of names")
    for n in train:
        if "/" in n or not fnmatch.fnmatchcase(n, TRAIN_PATTERN):
            raise ValueError(f"{reserved_json}: {n!r} is not a {TRAIN_PATTERN} file name")
    if len(set(train)) != len(train):
        raise ValueError(f"{reserved_json}: train_files has a name twice")
    if not (isinstance(reserved, list) and all(isinstance(r, dict) and sorted(r) == ["name", "sha256"]
                                               and isinstance(r["name"], str) and isinstance(r["sha256"], str)
                                               and r["name"] and "/" not in r["name"] for r in reserved)):
        raise ValueError(f"{reserved_json}: reserved must be a list of {{name, sha256}}")
    names = [r["name"] for r in reserved]
    if len(set(names)) != len(names) or set(names) & set(train):
        raise ValueError(f"{reserved_json}: a reserved name is repeated or is also in train_files")
    present = sorted(n for n in names if (data_dir / n).exists())
    if present:
        raise ValueError(f"reserved files are in the training folder {data_dir}: {present}")
    listing = sorted(p.name for p in data_dir.glob(TRAIN_PATTERN))
    if listing != sorted(train):
        raise ValueError(f"the {TRAIN_PATTERN} files of {data_dir} are not {reserved_json}'s train_files:"
                         f" only in the folder {sorted(set(listing) - set(train))},"
                         f" only in the list {sorted(set(train) - set(listing))}")
    return list(train)


def data_order(train_files, seed: int):
    """exp07 (12): seed s's order of the training files: by name, with the first (s - 1) x 8 (modulo their number)
    moved to the end (17 files: seed 1 from the first, seed 2 from the ninth)."""
    names = sorted(train_files)
    k = (seed - 1) * FILES_PER_SEED % len(names)
    return names[k:] + names[:k]


class TokenStream:
    """exp07 (12), request sec. 3.3: the training's data in place of #37's distributed_data_generator. The files, in
    the given order, are one stream of tokens, with no token dropped where a file ends (#37 drops each file's tail, by
    an amount that depends on the batch). Step t's batch (t from 0) is the B + 1 tokens from token tB on: the inputs
    the first B, the targets the last B (#37's shift), each viewed as (-1, seq_len). A file is read, with #37's
    _load_data_shard, when the stream reaches it; DataExhausted when the files run out."""

    def __init__(self, files, batch_size: int, seq_len: int, device):
        assert batch_size > 0 and seq_len > 0 and batch_size % seq_len == 0
        self.files = [Path(f) for f in files]
        self.batch_size, self.seq_len, self.device = batch_size, seq_len, device
        self.next_file = 0
        self.segments = []  # [tokens, offset] of the files read and not yet passed, in order
        self.position = 0  # the stream's index of the next batch's first token

    def next_batch(self):
        need = self.batch_size + 1
        pieces, have, i = [], 0, 0
        while have < need:
            if i == len(self.segments):
                if self.next_file == len(self.files):
                    raise DataExhausted(f"the batch from token {self.position} needs {need} tokens; the stream has"
                                        f" {have} more")
                self.segments.append([_load_data_shard(self.files[self.next_file]), 0])
                self.next_file += 1
            tokens, offset = self.segments[i]
            piece = tokens[offset:offset + need - have]
            pieces.append(piece)
            have += len(piece)
            i += 1
        buf = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        inputs = buf[:-1].to(device=self.device, dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device=self.device, dtype=torch.int64, non_blocking=True)
        self._advance(self.batch_size)
        return inputs.view(-1, self.seq_len), targets.view(-1, self.seq_len)

    def _advance(self, n: int):
        self.position += n
        while n:
            tokens, offset = self.segments[0]
            k = min(n, len(tokens) - offset)
            n -= k
            if offset + k == len(tokens):
                self.segments.pop(0)
            else:
                self.segments[0][1] = offset + k


########################################
#             Architecture             #
########################################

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


########################################
#              Optimizer               #
########################################

NS5_COEFFS = (3.4445, -4.7750, 2.0315)  # exp07 (4): the draft's eq. (6) and Lemma 4
NS5_STEPS = 5

def _fro_norm_f32(x: Tensor, dim=None, keepdim: bool = False) -> Tensor:
    """exp07 (4, 7): the Frobenius norm as the square root of the sum of squares, summed in x's float32. The CPU's
    float32 .norm() was off by up to 1.41e-5 relative (the docstring's item 4); this sum is not."""
    return x.square().sum(dim=dim, keepdim=keepdim).sqrt()

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.float()  # exp07 (4): float32 throughout (#37: G.bfloat16())
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (_fro_norm_f32(X, dim=(-2, -1), keepdim=True) + 1e-7)  # exp07 (4): #37's X.norm(dim=(-2, -1), keepdim=True)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = NS5_COEFFS  # exp07 (4): #37 used (2, -1.5, 0.5) 12 times
    for _ in range(NS5_STEPS):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

def polar_via_svd(G: Tensor) -> Tensor:
    """exp07 (5): line 1's exact polar factor U V^T, from the float32 thin SVD."""
    assert G.ndim == 2
    U, S, Vh = torch.linalg.svd(G.float(), full_matrices=False)
    return U @ Vh

def muon_update(grad, momentum, mu=0.95, nesterov=True, *, polar):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    # exp07 (5, 6): NS5 (lines 2 and 3) or the exact polar factor (line 1)
    if polar == "ns5":
        update = zeropower_via_newtonschulz5(update)
    elif polar == "svd":
        update = polar_via_svd(update)
    else:
        raise ValueError(f"polar {polar!r}")
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

# exp07 (5, 22): #37's @torch.compile, used for NS5 when the run compiles; the SVD path is never compiled
muon_update_compiled = torch.compile(muon_update)

def scale_invariant_update_(param: Tensor, update: Tensor, lr: float, eps: float = 1e-10) -> None:
    """Hyperball-constrained step: take a Muon-orthogonalised update of size lr * ||param||,
    then renormalise back onto the Frobenius sphere of the parameter's initial radius. Preserves
    ||param|| exactly across training; the invariant lets us drop weight decay on hidden
    matrices entirely (the constraint already prevents norm growth)."""
    # exp07 (7): #37's formula; param and update are both float32 now (#37's update was bfloat16), so every norm
    # below is computed in float32, by _fro_norm_f32 in place of #37's .norm()
    p_norm = _fro_norm_f32(param)
    u_norm = _fro_norm_f32(update)
    new_param = param - lr * update * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(_fro_norm_f32(new_param), min=eps)
    param.copy_(new_param / new_norm * p_norm)

class MuonH(torch.optim.Optimizer):
    """MuonH: same Newton-Schulz orthogonalised direction as Muon, applied via a Frobenius-
    norm-preserving hyperball projection. Used here for ALL hidden 2D weight matrices —
    q, k, v, mlp.fc, attn.proj, mlp.proj — under non-zero (Kaiming-derived) init."""
    def __init__(self, params, lr=0.014, mu=0.95, *, polar, compile_update):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        assert polar in ("ns5", "svd") and 0 <= mu < 1
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu, polar=polar)
        super().__init__(params, defaults)
        # exp07 (5, 22): the compiled update for NS5 when compiling, else the plain function
        self.update_fn = muon_update_compiled if compile_update and polar == "ns5" else muon_update

    @torch.no_grad()
    def step(self):
        # exp07 (18): one GPU; #37's all_gather only when its process group is up
        world_size, rank = (dist.get_world_size(), dist.get_rank()) if _dist() else (1, 0)
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                    update = self.update_fn(p.grad, state["momentum"], mu=group["mu"], polar=group["polar"])
                    scale_invariant_update_(p, update, group["lr"])
                if _dist():
                    dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


########################################
#       exp07: settings and records    #
########################################

def batch_hparams(batch_tokens: int, lr_ref: float, aux_mult: float):
    """exp07 (9, 10), design A sec. 2: the optimizers' settings at batch B, kappa = B / 524,288. MuonH's LR is
    lr_ref x sqrt(kappa). The auxiliary AdamW's LRs are #37's x min(sqrt(kappa), 1) x aux_mult (so 1,048,576 keeps
    524,288's), its beta2 0.95^kappa; beta1, eps and weight decay are #37's. At B = 524,288 with aux_mult 1 every value
    is #37's bit for bit (sqrt(1.0), min(1.0, 1.0), 0.95 ** 1.0 and x 1.0 are exact)."""
    kappa = batch_tokens / REF_BATCH
    root = math.sqrt(kappa)
    aux = min(root, 1.0)
    return dict(kappa=kappa, muon_lr=lr_ref * root,
                adam_lr_embed=0.910 * aux * aux_mult, adam_lr_head=0.0064 * aux * aux_mult,
                adam_lr_scalar=0.0195 * aux * aux_mult, adam_beta1=0.8, adam_beta2=0.95 ** kappa,
                adam_eps=1e-10, adam_weight_decay=0.001)


def lr_multiplier(step: int, warmup_steps: int) -> float:
    """exp07 (8), design A sec. 2 "学習率の形": the LR multiplier at step t (from 0): min(1, (t + 1) / W) for a warmup
    of W steps, 1 for W = 0; constant after the warmup (no decay)."""
    if warmup_steps == 0:
        return 1.0
    return min(1.0, (step + 1) / warmup_steps)


def params_sha256(model):
    """SHA-256 of every parameter's name, dtype, shape and bytes, in the order of named_parameters (exp04's)."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        t = p.detach().cpu().contiguous()
        h.update(f"{name}:{t.dtype}:{tuple(t.shape)}\n".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def check_float32_precision():
    """exp07 (17), design A sec. 2: float32 matmuls must be full float32 (NS5, the SVD's U V^T, the Hyperball norms),
    so a run does not start unless the precision is "highest" and TF32 is off for CUDA matmuls. Returns the values."""
    rec = dict(float32_matmul_precision=torch.get_float32_matmul_precision(),
               cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
               cuda_matmul_fp32_precision=getattr(torch.backends.cuda.matmul, "fp32_precision", None),
               cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))
    if rec["float32_matmul_precision"] != "highest" or rec["cuda_matmul_allow_tf32"]:
        raise RuntimeError(f"float32 matmuls are not full float32: {rec}")
    return rec


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def code_record():
    """The code's path, SHA-256 and git commit (None outside a git tree)."""
    path = Path(__file__).resolve()
    rec = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), git_commit=None, git_dirty=None)
    try:
        git = ["git", "--no-optional-locks", "-C", str(path.parent)]
        rec["git_commit"] = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                                           timeout=60).stdout.strip()
        rec["git_dirty"] = bool(subprocess.run(git + ["status", "--porcelain"], capture_output=True, text=True,
                                               check=True, timeout=60).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return rec


def env_record(device):
    return dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                world_size=dist.get_world_size() if _dist() else None)


########################################
#          exp07: the run list         #
########################################

# exp07 (3) and request sec. 3.4: the experiment's conditions have no default; run_id has none either. Part 2b (c):
# val_every is gone and the val, EWA and stop keys have no default.
RUN_KEYS = ("run_id", "polar", "mu", "batch_tokens", "lr_ref", "aux_mult", "warmup_steps", "seed", "microbatch_seqs",
            "max_steps", "data_dir", "reserved_files",
            "ewa_taus", "ewa_radius", "val_subset_m", "val_microbatch_seqs", "val_grid", "target_loss", "fine_margin",
            "fine_from_start", "stop_at_target", "stop_versions", "ckpt_grid")
RUN_OPTIONAL = dict(timing=False, dump_step=None, extra_val=())  # exp07 (15, 16), part 2b (c): on only when asked


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def version_names(taus, radius):
    """Part 2b (d): raw, then ewa<repr(tau)>:<radius> for every tau and every radius, in the run's order."""
    return ["raw"] + [f"ewa{float(t)!r}:{r}" for t in taus for r in radius]


def validate_run(obj, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS):
    """One run of the list: every key of RUN_KEYS, the optional keys of RUN_OPTIONAL, nothing else. Returns a new dict
    with the optional keys filled in and mu, lr_ref, aux_mult and the taus as floats. val_class_seqs is #37's 1,280
    sequences per val class unless a test makes the val small."""
    if not isinstance(obj, dict):
        raise ValueError(f"a run must be a JSON object, not {obj!r}")
    missing = [k for k in RUN_KEYS if k not in obj]
    if missing:
        raise ValueError(f"run {obj.get('run_id')!r}: missing {missing} (no default)")
    unknown = sorted(set(obj) - set(RUN_KEYS) - set(RUN_OPTIONAL))
    if unknown:
        raise ValueError(f"run {obj.get('run_id')!r}: unknown keys {unknown}")
    run = dict(RUN_OPTIONAL, **obj)
    rid = run["run_id"]
    if not (isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", rid)):
        raise ValueError(f"run_id {rid!r} must be letters, digits, '.', '_' or '-'")

    def bad(key, why):
        raise ValueError(f"run {rid}: {key} {run[key]!r} {why}")
    if run["polar"] not in ("ns5", "svd"):
        bad("polar", "is not ns5 or svd")
    if not (_is_number(run["mu"]) and 0 <= run["mu"] < 1):
        bad("mu", "is not in [0, 1)")
    for key in ("lr_ref", "aux_mult"):
        if not (_is_number(run[key]) and run[key] > 0):
            bad(key, "is not a positive number")
    for key, low in (("batch_tokens", 1), ("warmup_steps", 0), ("seed", 1), ("microbatch_seqs", 1), ("max_steps", 1)):
        if not (_is_int(run[key]) and run[key] >= low):
            bad(key, f"is not an integer >= {low}")
    if run["batch_tokens"] % seq_len:
        bad("batch_tokens", f"is not a multiple of {seq_len}")
    if (run["batch_tokens"] // seq_len) % run["microbatch_seqs"]:
        bad("microbatch_seqs", f"does not divide the batch's {run['batch_tokens'] // seq_len} sequences")
    for key in ("data_dir", "reserved_files"):
        if not (isinstance(run[key], str) and run[key]):
            bad(key, "is not a path")
    if not isinstance(run["timing"], bool):
        bad("timing", "is not true or false")
    if run["dump_step"] is not None and not (_is_int(run["dump_step"]) and 1 <= run["dump_step"] <= run["max_steps"]):
        bad("dump_step", "is not null or a step in [1, max_steps]")
    for key in ("mu", "lr_ref", "aux_mult"):
        run[key] = float(run[key])
    # part 2b (c)
    taus = run["ewa_taus"]
    if not (isinstance(taus, list) and taus and all(_is_number(t) and 0 < t < 1 for t in taus)
            and len({float(t) for t in taus}) == len(taus)):
        bad("ewa_taus", "is not a non-empty list of distinct numbers in (0, 1)")
    run["ewa_taus"] = [float(t) for t in taus]
    if run["ewa_radius"] not in (["keep"], ["restore"], ["keep", "restore"]):
        bad("ewa_radius", 'is not ["keep"], ["restore"] or ["keep", "restore"]')
    if not (_is_int(run["val_subset_m"]) and run["val_subset_m"] in (1, 2, 4, 8)):
        bad("val_subset_m", "is not 1, 2, 4 or 8")
    if not (_is_int(run["val_microbatch_seqs"]) and run["val_microbatch_seqs"] >= 1
            and val_class_seqs % run["val_microbatch_seqs"] == 0):
        bad("val_microbatch_seqs", f"is not a positive integer dividing {val_class_seqs}")
    if run["val_grid"] not in ("grid", "ends"):
        bad("val_grid", 'is not "grid" or "ends"')
    if run["target_loss"] is not None and not _is_number(run["target_loss"]):
        bad("target_loss", "is not a number or null")
    if run["fine_margin"] is not None and not (_is_number(run["fine_margin"]) and run["fine_margin"] >= 0):
        bad("fine_margin", "is not a number >= 0 or null")
    if run["target_loss"] is None and run["fine_margin"] is not None:
        bad("fine_margin", "must be null when target_loss is null")
    for key in ("fine_from_start", "stop_at_target"):
        if not isinstance(run[key], bool):
            bad(key, "is not true or false")
    if run["stop_at_target"] and run["target_loss"] is None:
        bad("stop_at_target", "needs a target_loss")
    # the answer of 2026-12-22: without the grid's vals neither the fine grid nor the stop at the target can work
    if run["val_grid"] == "ends" and (run["fine_from_start"] or run["stop_at_target"]):
        bad("val_grid", "is \"ends\", with which fine_from_start and stop_at_target must be false")
    versions = version_names(run["ewa_taus"], run["ewa_radius"])

    def names_ok(names):
        return isinstance(names, list) and names and all(v in versions for v in names) and len(set(names)) == len(names)
    if run["stop_versions"] is not None and not names_ok(run["stop_versions"]):
        bad("stop_versions", f"is not null or a list of distinct versions of {versions}")
    if run["ckpt_grid"] is not None and not (_is_int(run["ckpt_grid"]) and run["ckpt_grid"] in (4, 8)):
        bad("ckpt_grid", "is not null, 4 or 8")
    if not isinstance(run["extra_val"], (list, tuple)):
        bad("extra_val", "is not a list")
    for e in run["extra_val"]:
        if not (isinstance(e, dict) and set(e) == {"step", "subset_m", "versions"}
                and _is_int(e["step"]) and 0 <= e["step"] <= run["max_steps"]
                and _is_int(e["subset_m"]) and e["subset_m"] in (1, 2, 4, 8)
                and (e["versions"] == "all" or names_ok(e["versions"]))):
            bad("extra_val", f"has {e!r}, not {{step in [0, max_steps], subset_m 1, 2, 4 or 8, versions \"all\" or a"
                f" list of {versions}}}")
    run["extra_val"] = [dict(e) for e in run["extra_val"]]
    return run


def load_runs(path, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS):
    """exp07 (3): the JSON file's list of runs (a single object is one run), each checked by validate_run."""
    obj = json.loads(Path(path).read_text())
    runs = obj if isinstance(obj, list) else [obj]
    if not runs:
        raise ValueError(f"{path}: no run")
    return [validate_run(r, seq_len, val_class_seqs) for r in runs]


def precheck(runs, out_dir, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS):
    """exp07 (3, 12, 21): what must hold before the first run starts: one batch and one training microbatch in the
    process, distinct run_ids whose folders do not exist yet, and each run's data folder as check_data wants it with a
    val file (part 2b: every run has a val at step 0) whose first file holds the val's tokens and the 2 more that
    #37's loader reads."""
    for key in ("batch_tokens", "microbatch_seqs"):
        values = sorted({r[key] for r in runs})
        if len(values) != 1:
            raise ValueError(f"the runs of one process must have one {key}, not {values}")
    ids = [r["run_id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a run_id is repeated: {ids}")
    for r in runs:
        if (Path(out_dir) / r["run_id"]).exists():
            raise ValueError(f"the run folder {Path(out_dir) / r['run_id']} exists already")
        check_data(r["data_dir"], r["reserved_files"])
        val_files = sorted(Path(r["data_dir"]).glob(VAL_PATTERN))
        if not val_files:
            raise ValueError(f"run {r['run_id']}: no {VAL_PATTERN} in {r['data_dir']} for its val")
        need = VAL_CLASSES * val_class_seqs * seq_len + 2
        if _shard_num_tokens(val_files[0]) < need:
            raise ValueError(f"run {r['run_id']}: the val needs {need} tokens in {val_files[0]}, which has"
                             f" {_shard_num_tokens(val_files[0])}")


########################################
#                Setup                 #
########################################

_logfile = None  # exp07 (21): the current run's log.txt, in place of #37's logs/<uuid>.txt

def print0(s, console=False, log=True):
    if not _dist() or dist.get_rank() == 0:
        if console:
            print(s)
        if log and _logfile is not None:
            with open(_logfile, "a") as f:
                print(s, file=f)


def setup_device():
    """#37's setup for one GPU (exp07 (18)): under torchrun (LOCAL_RANK set) #37's NCCL process group, which must have
    world size 1; otherwise no process group, on CUDA when there is one, else on the CPU (the tests)."""
    if "LOCAL_RANK" in os.environ:
        # torchrun sets these env variables
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
        # exp07 (18): one GPU only (#37 ran with 1, 2, 4 or 8)
        if dist.get_world_size() != 1:
            raise RuntimeError(f"world size {dist.get_world_size()}: train_exp07.py runs on one GPU")
        return device
    if torch.cuda.is_available():
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        return device
    return torch.device("cpu")


def build_model(device, compile_on: bool):
    """exp07 (1, 22): #37's model at 8 layers and width 384, compiled as #37 unless compile_on is False."""
    model = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM).to(device)
    if compile_on:
        model.compile(dynamic=False)
    return model


########################################
#       Init & Optim Hyperparams       #
########################################

def init_params(model, seed: int):
    # exp07 (11): the run's seed right before #37's init, which sets every parameter (design A sec. 2 "seed")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # initialize model parameters. Per-module multipliers on the default nn.Linear Kaiming-uniform
    # init (std = 1/sqrt(3*fan_in), so ~0.0208 for fan_in=768 and ~0.0104 for fan_in=3072):
    #   - attn.proj.weight (fan_in=768):  default × 1.25 → std ≈ 0.026
    #   - mlp.proj.weight  (fan_in=3072): default × 3.0  → std ≈ 0.031
    #   - mlp.fc.weight    (fan_in=768):  default × 1.5  → std ≈ 0.031
    # qkv weights keep their default init. The vocab head (proj.weight) and all "proj" biases are
    # zeroed so initial logits are 0.
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")
        if name.endswith(".attn.proj.weight"):
            w.mul_(1.25)
        elif name.endswith(".mlp.proj.weight"):
            w.mul_(3.0)
        elif name.endswith(".mlp.fc.weight"):
            w.mul_(1.5)

def init_from_cpu(model, cpu_model, seed: int):
    """exp07 part 2a (a): #37's init (init_params, seeded) on the process's CPU model, then every parameter copied into
    the training model with its dtype kept. PyTorch does not promise the same random numbers from one seed on
    different GPUs or on a GPU and the CPU, and the GPU type check of todo1.md must not see a difference of initial
    values. Returns the SHA-256 of the training model's and of the CPU model's parameters."""
    init_params(cpu_model, seed)
    with torch.no_grad():
        for (name, p), (cpu_name, q) in zip(model.named_parameters(), cpu_model.named_parameters(), strict=True):
            if name != cpu_name or p.dtype != q.dtype or p.shape != q.shape:
                raise ToolError(f"the CPU model's {cpu_name} {q.dtype} {tuple(q.shape)} is not the training model's"
                                f" {name} {p.dtype} {tuple(p.shape)}")
            p.copy_(q)
    return params_sha256(model), params_sha256(cpu_model)

def build_optimizers(model, hp, *, mu: float, polar: str, fused: bool, compile_update: bool):
    # create the optimizer(s)
    # aux AdamW hyperparameters grafted from the tuned baseline in
    # https://github.com/KellerJordan/modded-nanogpt/pull/323 (embed 0.3->0.7,
    # head 1/320->0.004, scalars 0.01->0.015, weight_decay 0->0.001)
    # per-module aux lr tuning around x1.3 center: head_hi (others at x1.3)
    # exp07 (9, 10): the values of batch_hparams; fused only on CUDA
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=hp["adam_lr_embed"]),
                        dict(params=[model.proj.weight], lr=hp["adam_lr_head"]),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=hp["adam_lr_scalar"])],
                       betas=(hp["adam_beta1"], hp["adam_beta2"]), eps=hp["adam_eps"],
                       weight_decay=hp["adam_weight_decay"], fused=fused)
    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=hp["muon_lr"], mu=mu, polar=polar,
                       compile_update=compile_update)
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizers

# exp07 (8): no decay (#37's cooldown_frac and its decay are removed); the warmup's multiplier on every group of MuonH
# and of the auxiliary AdamW
def set_hparams(optimizers, step, warmup_steps):
    eta = lr_multiplier(step, warmup_steps)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
    return eta


########################################
#   exp07 part 2b: grid, S, EWA copies #
########################################

def grid_tokens(k: int) -> int:
    """Part 2b (e): T_k = round(5,000,000 x 2^(k/8)) tokens."""
    return round(GRID_T0 * 2 ** (k / 8))


def grid_steps(batch_tokens: int, max_steps: int, every: int):
    """Part 2b (e): the steps ceil(T_k / B) <= max_steps of the k >= 0 that are multiples of every (1: the fine grid; 4:
    the coarse grid and ckpt_grid 4; 8: ckpt_grid 8), in order, each step once (points on the same step merged)."""
    steps, k = [], 0
    while True:
        step = -(-grid_tokens(k) // batch_tokens)
        if step > max_steps:
            return steps
        if not steps or steps[-1] != step:
            steps.append(step)
        k += every


def crossing_step(points, target):
    """Part 2b (f): points are (step, loss) in step order. The first point (s2, L2) with L2 < target and the point
    (s1, L1) before it give S = s1 + (s2 - s1)(L1 - target)/(L1 - L2). S is s2 when no point comes before it, and None
    when no point is below the target."""
    prev = None
    for s2, L2 in points:
        if L2 < target:
            if prev is None:
                return float(s2)
            s1, L1 = prev
            return s1 + (s2 - s1) * (L1 - target) / (L1 - L2)
        prev = (s2, L2)
    return None


def crossing_steps(rows, target, versions):
    """Part 2b (f): S of each version from val.jsonl's rows, for the records and part 3's tools alike. The extra_val
    rows (another subset) and a version's null values (an EWA copy before step W) are left out."""
    out = {}
    for v in versions:
        points = sorted((r["step"], r["versions"][v]["loss"]) for r in rows
                        if "extra" not in r["kinds"] and r["versions"].get(v) is not None)
        out[v] = crossing_step(points, target)
    return out


def read_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


class EWACopies:
    """Part 2b (d): for each tau, a float32 copy of every parameter (the embedding included), in the order of
    named_parameters. They are never parameters of the model, so they touch no gradient, optimizer or loss."""

    @torch.no_grad()
    def __init__(self, params, taus, is_muonh):
        self.taus = list(taus)
        self.is_muonh = list(is_muonh)
        self.copies = {tau: [p.detach().float().clone() for p in params] for tau in self.taus}

    @torch.no_grad()
    def update(self, params):
        """After a step: w_bar <- tau w_bar + (1 - tau) w for each tau in order, parameter by parameter."""
        raw = [p.detach().float() for p in params]  # a float32 copy of the bf16 embedding; the others as they are
        for tau in self.taus:
            torch._foreach_lerp_(self.copies[tau], raw, 1 - tau)

    @torch.no_grad()
    def load(self, params, tau, radius, raw):
        """Puts version ewa<tau>:<radius> into params (copy_ casts the embedding to bf16). raw: the raw weights, for
        restore's norms."""
        for p, c, r, m in zip(params, self.copies[tau], raw, self.is_muonh, strict=True):
            if radius == "restore" and m:
                p.copy_(c * (_fro_norm_f32(r) / _fro_norm_f32(c)))
            else:
                p.copy_(c)


########################################
#        Training and Validation       #
########################################

def train_one_run(model, run, out_dir, ctx, *, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS, on_start=None):
    """exp07 (3): one run of the list, the body of #37's num_trials loop. ctx: device, compile, code, code_rec, env,
    process, on_nonfinite, cpu_model, spare, restore_check. seq_len and val_class_seqs are #37's unless a test makes
    them small; on_start(model, optimizers), if given, is called once the run's optimizers exist. Returns the end
    record with the run's settings and folder."""
    global _logfile
    device = ctx["device"]
    batch_size = run["batch_tokens"]
    train_mbs = run["microbatch_seqs"]  # exp07 (14)
    max_steps = run["max_steps"]  # exp07 (20)
    run_dir = Path(out_dir) / run["run_id"]
    run_dir.mkdir()
    _logfile = run_dir / "log.txt"
    t_start = time.time()
    optimizers, initialized = None, False
    # exp07 (13, 15): the training loss of every step stays on the device until a write; timing records likewise
    pending, timings = [], []
    # part 2b (c, d, f)
    versions = version_names(run["ewa_taus"], run["ewa_radius"])
    version_of = {f"ewa{t!r}:{r}": (t, r) for t in run["ewa_taus"] for r in run["ewa_radius"]}
    stop_versions = versions if run["stop_versions"] is None else list(run["stop_versions"])
    target, margin = run["target_loss"], run["fine_margin"]

    def flush():
        """Writes the pending rows; returns the first written step whose training loss is not finite, or None (part
        2a (b): the losses are checked here, so no synchronize is added to a step)."""
        bad = None
        if pending:
            sums = torch.stack([s for _, s, _ in pending]).cpu().tolist()
            with open(run_dir / "train_loss.jsonl", "a") as f:
                for (k, _, eta), s in zip(pending, sums):
                    loss = s / batch_size
                    if bad is None and not math.isfinite(loss):
                        bad = k
                    f.write(json.dumps(dict(step=k, tokens=k * batch_size, train_loss=loss, lr_mult=eta)) + "\n")
            pending.clear()
        if timings:
            with open(run_dir / "timing.jsonl", "a") as f:
                for rec in timings:
                    f.write(json.dumps(rec) + "\n")
            timings.clear()
        return bad

    status, error, steps_done, stop_reason = None, None, 0, None
    fine_after = -1 if run["fine_from_start"] else None  # part 2b (e): fine vals at the steps after this one
    try:
        # we begin by logging this file itself
        print0(ctx["code"])
        print0("="*100)
        print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
               + f" on {ctx['env']['gpu'] or device} with world_size {ctx['env']['world_size']}")
        print0("="*100)

        fp32 = check_float32_precision()
        order = data_order(check_data(run["data_dir"], run["reserved_files"]), run["seed"])
        files = [Path(run["data_dir"]) / name for name in order]
        file_tokens = [_shard_num_tokens(f) for f in files]
        hp = batch_hparams(batch_size, run["lr_ref"], run["aux_mult"])
        # part 2b (e): #37's val tokens; class r holds the sequences r, r + 8, r + 16, ... in index order
        val_tokens = VAL_CLASSES * val_class_seqs * seq_len
        val_inputs, val_targets = next(distributed_data_generator(VAL_PATTERN, val_tokens, seq_len,
                                                                  folder=run["data_dir"], device=device))
        val_inputs = val_inputs.view(val_class_seqs, VAL_CLASSES, seq_len).transpose(0, 1).contiguous()
        val_targets = val_targets.view(val_class_seqs, VAL_CLASSES, seq_len).transpose(0, 1).contiguous()

        model.zero_grad(set_to_none=True)
        init_sha, cpu_init_sha = init_from_cpu(model, ctx["cpu_model"], run["seed"])  # part 2a (a)
        initialized = True
        optimizers = build_optimizers(model, hp, mu=run["mu"], polar=run["polar"], fused=device.type == "cuda",
                                      compile_update=ctx["compile"])
        muonh_ids = {id(p) for p in optimizers[1].param_groups[0]["params"]}
        muonh_named = [(name, p) for name, p in model.named_parameters() if id(p) in muonh_ids]
        params = [p for _, p in model.named_parameters()]
        is_muonh = [id(p) in muonh_ids for p in params]

        train_loader = TokenStream(files, batch_size, seq_len, device)
        if _dist():
            for p in model.parameters():
                dist.broadcast(p.detach(), 0)
            init_sha = params_sha256(model)
        stream_tokens = sum(file_tokens)
        # part 2b (e): the grids' steps; val_grid "ends" has no grid val
        on_grid = run["val_grid"] == "grid"
        coarse = grid_steps(batch_size, max_steps, 4) if on_grid else []
        fine = grid_steps(batch_size, max_steps, 1) if on_grid else []
        ckpts = grid_steps(batch_size, max_steps, run["ckpt_grid"]) if run["ckpt_grid"] else []
        coarse_set, fine_set, ckpt_set = set(coarse), set(fine), set(ckpts)
        extra_at = {}
        for e in run["extra_val"]:
            extra_at.setdefault(e["step"], []).append(e)
        W = run["warmup_steps"]
        config = dict(
            run=run, process=ctx["process"],
            model=dict(num_layers=NUM_LAYERS, model_dim=MODEL_DIM, vocab_size=VOCAB_SIZE, seq_len=seq_len,
                       n_params=sum(p.numel() for p in model.parameters())),
            kappa=hp["kappa"], kappa_fraction=str(Fraction(batch_size, REF_BATCH)), matrix_lr=hp["muon_lr"],
            aux=dict(lr_embed=hp["adam_lr_embed"], lr_head=hp["adam_lr_head"], lr_scalar=hp["adam_lr_scalar"],
                     beta1=hp["adam_beta1"], beta2=hp["adam_beta2"], eps=hp["adam_eps"],
                     weight_decay=hp["adam_weight_decay"]),
            warmup_steps=run["warmup_steps"],
            optimizer_groups=dict(
                adamw=[dict(lr=g["initial_lr"], betas=list(g["betas"]), eps=g["eps"], weight_decay=g["weight_decay"],
                            fused=g["fused"], n_params=len(g["params"])) for g in optimizers[0].param_groups],
                muonh=[dict(lr=g["initial_lr"], mu=g["mu"], polar=g["polar"], n_params=len(g["params"]))
                       for g in optimizers[1].param_groups]),
            data=dict(order=order, tokens=file_tokens, stream_tokens=stream_tokens,
                      steps_available=max(stream_tokens - 1, 0) // batch_size,
                      reserved_files=str(run["reserved_files"]),
                      reserved_files_sha256=hashlib.sha256(Path(run["reserved_files"]).read_bytes()).hexdigest()),
            val=dict(tokens=val_tokens, classes=VAL_CLASSES, class_seqs=val_class_seqs,
                     microbatch_seqs=run["val_microbatch_seqs"], subset_m=run["val_subset_m"], grid=run["val_grid"],
                     pattern=VAL_PATTERN, coarse_steps=coarse, fine_steps=fine, ckpt_steps=ckpts,
                     restore_check=ctx["restore_check"]),
            ewa=dict(taus=run["ewa_taus"], radius=run["ewa_radius"], start_step=W, dtype="float32", versions=versions),
            stop=dict(target_loss=target, fine_margin=margin, fine_from_start=run["fine_from_start"],
                      stop_at_target=run["stop_at_target"], stop_versions=stop_versions, max_steps=max_steps),
            train_log_every=TRAIN_LOG_EVERY, init_params_sha256=init_sha, cpu_init_params_sha256=cpu_init_sha,
            on_nonfinite=ctx["on_nonfinite"], float32=fp32, env=ctx["env"], code=ctx["code_rec"],
            started_at=_utc_now())
        (run_dir / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        print0(f"exp07_run: {run['run_id']} init_params_sha256:{init_sha}", console=True)
        if init_sha != cpu_init_sha:  # part 2a (a)
            raise ToolError(f"the initial parameters' SHA-256 {init_sha} differs from the CPU model's {cpu_init_sha}")
        if on_start is not None:
            on_start(model, optimizers)

        ewa = None
        spare = ctx["spare"]
        restore_checked = [False]

        def class_sums(classes):
            """Part 2b (e): the loss sum of each class, microbatch by microbatch in index order, added in float64."""
            vm = run["val_microbatch_seqs"]
            sums = {}
            with torch.no_grad():
                for r in classes:
                    total = torch.zeros((), dtype=torch.float64, device=device)
                    for j in range(0, val_class_seqs, vm):
                        total += model(val_inputs[r, j:j + vm], val_targets[r, j:j + vm]).double()
                    if _dist():
                        dist.all_reduce(total, op=dist.ReduceOp.SUM)
                    sums[r] = total
            return {r: t.item() for r, t in sums.items()}

        def measure(step, subset_m, names):
            """Part 2b (d, e): one val row; the versions of names on the classes of subset m."""
            classes = [r for r in range(VAL_CLASSES) if r % subset_m == 0]
            n_tokens = len(classes) * val_class_seqs * seq_len
            model.eval()
            _sync(device)
            t_val = time.perf_counter()
            row = dict(step=step, tokens=step * batch_size, kinds=None, subset_m=subset_m, versions={})
            for name in names:
                if name != "raw" and ewa is None:
                    row["versions"][name] = None  # before step W
                    continue
                t_version = time.perf_counter()
                if name != "raw":
                    check = ctx["restore_check"] == "always" or not restore_checked[0]
                    before = params_sha256(model) if check else None
                    with torch.no_grad():
                        for sp, p in zip(spare, params, strict=True):
                            sp.copy_(p)
                    ewa.load(params, *version_of[name], spare)
                sums = class_sums(classes)
                if name != "raw":
                    with torch.no_grad():
                        for sp, p in zip(spare, params, strict=True):
                            p.copy_(sp)
                    if check:
                        after = params_sha256(model)
                        if after != before:
                            raise ToolError(f"the raw weights after the val of {name} at step {step} are not the ones"
                                            f" before it: SHA-256 {after}, not {before}")
                        restore_checked[0] = True
                _sync(device)
                row["versions"][name] = dict(class_sums=[sums.get(r) for r in range(VAL_CLASSES)],
                                             loss=sum(sums[r] for r in classes) / n_tokens,
                                             seconds=time.perf_counter() - t_version)
            row["seconds"] = time.perf_counter() - t_val
            model.train()
            return row

        def write_row(row):
            with open(run_dir / "val.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            bad = [v for v, x in row["versions"].items() if x is not None and not math.isfinite(x["loss"])]
            if bad:  # part 2a (b)
                raise NonFinite(f"val loss of {bad} at step {row['step']} is not finite")

        # start the clock
        training_time = 0
        last_val_step = 0
        if _dist():
            dist.barrier()
        t0 = time.perf_counter()
        for step in range(max_steps + 1):
            if step == W:
                ewa = EWACopies(params, run["ewa_taus"], is_muonh)  # part 2b (d): the weights after W steps

            # --------------- VALIDATION SECTION -----------------
            kinds = {"initial"} if step == 0 else set()
            if step in coarse_set:
                kinds.add("coarse")
            if step in fine_set and fine_after is not None and step > fine_after:
                kinds.add("fine")
            if step in ckpt_set:
                kinds.add("ckpt")
            extras = extra_at.get(step, [])
            if kinds or step == max_steps or extras:
                # stop the clock
                if _dist():
                    dist.barrier()
                time_since_last_val = time.perf_counter() - t0
                step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
                last_val_step = step
                training_time += time_since_last_val
                if kinds or step == max_steps:
                    row = measure(step, run["val_subset_m"], versions)
                    losses = {v: x["loss"] for v, x in row["versions"].items() if x is not None}
                    # part 2b (f): the target first, so both at one step is target_reached
                    if run["stop_at_target"] and any(losses.get(v, math.inf) < target for v in stop_versions):
                        stop_reason = "target_reached"
                    elif step == max_steps:
                        stop_reason = "max_steps"
                    if stop_reason is not None:
                        kinds.add("final")
                        if run["ckpt_grid"] is not None:
                            kinds.add("ckpt")  # the last step's checkpoint (part 2c)
                    row["kinds"] = [k for k in VAL_KINDS if k in kinds]
                    print0(f"step:{step}/{max_steps} val_loss:{losses['raw']:.5f} train_time:{training_time:.3f}s"
                           + f" step_avg:{1000*step_avg:.2f}ms", console=True)
                    write_row(row)
                    if (fine_after is None and margin is not None
                            and any(loss <= target + margin for loss in losses.values())):
                        fine_after = step  # part 2b (e): never back to the coarse grid
                for e in extras:  # part 2b (e): extra_val, a row of its own
                    row = measure(step, e["subset_m"], versions if e["versions"] == "all" else e["versions"])
                    row["kinds"] = ["extra"]
                    write_row(row)
                # start the clock again
                if _dist():
                    dist.barrier()
                t0 = time.perf_counter()

            if stop_reason is not None:
                break

            # --------------- TRAINING SECTION -----------------
            if run["timing"]:
                _sync(device)
                marks = [time.perf_counter()]
            inputs, targets = train_loader.next_batch()
            if run["timing"]:
                _sync(device)
                marks.append(time.perf_counter())
            # accumulate across microbatches in case we are running with fewer than 8 gpus
            assert len(inputs) % train_mbs == 0
            train_loss = torch.zeros((), dtype=torch.float64, device=device)
            for i in range(len(inputs) // train_mbs):
                loss = model(inputs[i*train_mbs:(i+1)*train_mbs], targets[i*train_mbs:(i+1)*train_mbs])
                loss.backward()
                train_loss += loss.detach()  # exp07 (13): the sum of the microbatch loss sums
            for name, p in model.named_parameters():
                assert p.grad is not None, name
                if _dist():
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            # exp07 (16): before opt.step(), since muon_update overwrites p.grad with C_k
            dump = run["dump_step"] == step + 1
            if dump:
                before = {name: (p.detach().clone(),
                                 optimizers[1].state[p]["momentum"].clone() if optimizers[1].state[p]
                                 else torch.zeros_like(p),
                                 p.grad.detach().clone()) for name, p in muonh_named}
            if run["timing"]:
                _sync(device)
                marks.append(time.perf_counter())
            # set optimization hyperparameters and take a step
            eta = set_hparams(optimizers, step, run["warmup_steps"])
            for opt in optimizers:
                opt.step()
                if run["timing"]:
                    _sync(device)
                    marks.append(time.perf_counter())
            if ewa is not None:
                ewa.update(params)  # part 2b (d): after both optimizers' steps
            if run["timing"]:
                _sync(device)
                marks.append(time.perf_counter())
            if dump:
                torch.save(dict(
                    step=step + 1, batch_start_token=step * batch_size, batch_tokens=batch_size, mu=run["mu"],
                    polar=run["polar"], names=[name for name, _ in muonh_named],
                    W_prev={name: before[name][0].cpu() for name, _ in muonh_named},
                    M_prev={name: before[name][1].cpu() for name, _ in muonh_named},
                    G_raw={name: before[name][2].cpu() for name, _ in muonh_named},
                    C={name: p.grad.detach().cpu() for name, p in muonh_named},
                    M={name: optimizers[1].state[p]["momentum"].cpu() for name, p in muonh_named}),
                    run_dir / f"dump_step{step + 1}.pt")
                del before
            model.zero_grad(set_to_none=True)
            steps_done = step + 1
            pending.append((step + 1, train_loss, eta))
            if run["timing"]:
                timings.append(dict(step=step + 1, step_s=marks[5] - marks[0], data_s=marks[1] - marks[0],
                                    fwd_bwd_s=marks[2] - marks[1], adamw_s=marks[3] - marks[2],
                                    muonh_s=marks[4] - marks[3], ewa_s=marks[5] - marks[4]))
            if len(pending) >= TRAIN_LOG_EVERY:
                bad = flush()
                if bad is not None:  # part 2a (b)
                    raise NonFinite(f"training loss at step {bad} is not finite")
            approx_training_time = training_time + (time.perf_counter() - t0)
            print0(f"step:{step+1}/{max_steps} train_time:{approx_training_time:.3f}s"
                   + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)
        status = "complete"
    # part 2a (b): every end is recorded here and none is raised further; run_all decides whether the next run starts
    except DataExhausted as e:
        status, error = "data_exhausted", str(e)
    except NonFinite as e:
        status, error = "nonfinite", str(e)
    except ToolError as e:
        status, error = "tool_error", "".join(traceback.format_exception(e))
    except torch.cuda.OutOfMemoryError as e:
        status, error = "oom", "".join(traceback.format_exception(e))
    except KeyboardInterrupt as e:
        status, error = "stopped_by_user", "".join(traceback.format_exception(e))
    except BaseException as e:
        status, error = "exception", "".join(traceback.format_exception(e))
    finally:
        flush_error = bad = None
        try:
            bad = flush()
        except Exception as e:
            flush_error = repr(e)
        # a non-finite loss found by the last flush makes a complete run nonfinite; another end is kept, since it
        # stops the process, which is the safer of the two
        if bad is not None and status == "complete":
            status, error = "nonfinite", f"training loss at step {bad} is not finite"
        end = dict(run_id=run["run_id"], status=status, stop_reason=stop_reason if status == "complete" else None,
                   steps=steps_done, tokens=steps_done * batch_size, error=error)
        if bad is not None:
            end["nonfinite_train_loss_step"] = bad
        if flush_error is not None:
            end["flush_error"] = flush_error
        end["fine_after_step"] = fine_after  # part 2b (e): -1 from the start, null never
        if target is not None:  # part 2b (f)
            try:
                end["S"] = crossing_steps(read_jsonl(run_dir / "val.jsonl"), target, stop_versions)
            except Exception as e:
                end["S_error"] = repr(e)
        end["final_params_sha256"] = None  # not this run's parameters unless its init ran
        if initialized:
            try:
                end["final_params_sha256"] = params_sha256(model)
            except Exception as e:
                end["final_params_error"] = repr(e)
        end.update(ended_at=_utc_now(), wall_s=time.time() - t_start)
        (run_dir / "end.json").write_text(json.dumps(end, indent=1) + "\n")
        print0(f"exp07_end: {json.dumps(dict((k, v) for k, v in end.items() if k != 'error'))}", console=True)
        _logfile = None
    return dict(end, run=run, run_dir=run_dir)


class RunResults(list):
    """The end records of a process's runs, in order. stopped: the end that stopped the process (None if every run
    ran; "invalid_next_run" when a planner's run failed its prechecks, with error); exit_code: the process's exit code
    (part 2a (b))."""
    stopped = None
    exit_code = 0
    error = None


def check_next_run(run, first, used_ids, out_dir, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS):
    """Part 2b (g): a planner's run gets part 1's prechecks: the first run's batch and microbatch, a run_id not used
    in the process, and precheck's folder and data checks."""
    for key in ("batch_tokens", "microbatch_seqs"):
        if run[key] != first[key]:
            raise ValueError(f"run {run['run_id']}: {key} {run[key]} is not the process's {first[key]}")
    if run["run_id"] in used_ids:
        raise ValueError(f"run_id {run['run_id']} was used in this process")
    precheck([run], out_dir, seq_len, val_class_seqs)


def run_all(runs, out_dir, *, device, compile_on, process, code, on_nonfinite, seq_len=SEQ_LEN,
            val_class_seqs=VAL_CLASS_SEQS, on_start=None, next_run=None, restore_check="first"):
    """exp07 (3): the process's runs one after another on one compiled model. Part 2a (b): a run that ends as complete
    lets the next one start, and so does nonfinite when on_nonfinite is "next_run"; any other end stops the process
    after the run's records are written. Part 2b (g): after the list, next_run(done), if given, gives the next run
    (None: no more), done being the process's end records so far (each with its run's settings, status,
    stop_reason and S). restore_check: "first" (each run's first version load) or "always" (the tests)."""
    if on_nonfinite not in ("stop_process", "next_run"):
        raise ValueError(f"on_nonfinite {on_nonfinite!r} is not stop_process or next_run")
    if restore_check not in ("first", "always"):
        raise ValueError(f"restore_check {restore_check!r} is not first or always")
    runs = list(runs)
    if not runs and next_run is None:
        raise ValueError("no run")
    if runs:
        precheck(runs, out_dir, seq_len, val_class_seqs)
    check_float32_precision()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ctx = dict(device=device, compile=compile_on, code=code, code_rec=code_record(), env=env_record(device),
               process=process, on_nonfinite=on_nonfinite, restore_check=restore_check)
    model = build_model(device, compile_on)
    # part 2a (a): the CPU model whose init is copied into the training model; never compiled or trained
    ctx["cpu_model"] = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM)
    # part 2b (d): the one spare buffer of the raw weights while a version is loaded
    ctx["spare"] = [torch.empty_like(p) for p in model.parameters()]
    results = RunResults()
    first, used = (runs[0] if runs else None), {r["run_id"] for r in runs}
    while True:
        if runs:
            run = runs.pop(0)
        elif next_run is not None:
            run = next_run([dict(r) for r in results])
            if run is None:
                break
            try:
                run = validate_run(run, seq_len, val_class_seqs)
                check_next_run(run, first or run, used, out_dir, seq_len, val_class_seqs)
            except ValueError as e:
                results.stopped, results.exit_code, results.error = "invalid_next_run", 2, str(e)
                break
            first = first or run
            used.add(run["run_id"])
        else:
            break
        end = train_one_run(model, run, out_dir, ctx, seq_len=seq_len, val_class_seqs=val_class_seqs,
                            on_start=on_start)
        results.append(end)
        if end["status"] == "complete" or (end["status"] == "nonfinite" and on_nonfinite == "next_run"):
            continue
        results.stopped, results.exit_code = end["status"], EXIT_CODES[end["status"]]
        break
    return results


def main(argv=None, *, on_start=None, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS, restore_check="first"):
    """The command line. on_start, seq_len, val_class_seqs and restore_check are for the tests only (CPU steps at
    #37's seq_len take about 46 s); the command line has no way to set them, so a real run always has #37's."""
    ap = argparse.ArgumentParser(description="exp07 part 1: MuonH runs from #37 (one process, one GPU).")
    ap.add_argument("--runs", required=True, help="JSON file: a list of runs, or one run (keys: see RUN_KEYS)")
    ap.add_argument("--out-dir", required=True, help="the runs' folders are made in it")
    ap.add_argument("--no-compile", action="store_true", help="exp07 (22): no compile, for the tests")
    ap.add_argument("--on-nonfinite", required=True, choices=("stop_process", "next_run"),
                    help="part 2a (b): after a run that ends as nonfinite, stop the process or start the next run")
    args = ap.parse_args(argv)
    with open(__file__) as f:
        code = f.read() # read the code of this file ASAP, for logging
    try:
        runs = load_runs(args.runs, seq_len, val_class_seqs)
        precheck(runs, args.out_dir, seq_len, val_class_seqs)
        check_float32_precision()
    except (ValueError, RuntimeError, OSError) as e:
        ap.error(str(e))
    process = dict(argv=list(sys.argv if argv is None else argv), runs_file=str(Path(args.runs).resolve()),
                   runs_sha256=hashlib.sha256(Path(args.runs).read_bytes()).hexdigest(),
                   out_dir=str(Path(args.out_dir).resolve()), compile=not args.no_compile,
                   on_nonfinite=args.on_nonfinite)
    device = setup_device()
    try:
        results = run_all(runs, args.out_dir, device=device, compile_on=not args.no_compile, process=process,
                          code=code, on_nonfinite=args.on_nonfinite, seq_len=seq_len, val_class_seqs=val_class_seqs,
                          on_start=on_start, restore_check=restore_check)
    finally:
        if _dist():
            dist.destroy_process_group()
    if results.stopped is not None:  # part 2a (b)
        end = results[-1]
        print(f"exp07: run {end['run_id']} ended as {end['status']}; the process stops", file=sys.stderr)
        if end["error"]:
            print(end["error"], file=sys.stderr)
        sys.exit(results.exit_code)
    return results


if __name__ == "__main__":
    main()
