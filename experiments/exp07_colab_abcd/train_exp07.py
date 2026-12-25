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
  5. Exact polar factor (line 1): U V^T from the float64 torch.linalg.svd(C, full_matrices=False), returned in float32
     (todo1.md revision 4); not compiled.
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

exp07 part 2c (sec. 4 of the part 2 request, 2026-12-22, and the answers of the same day):
  h. Checkpoints for the analyses (ckpt_grid 4 or 8: the coarse grid's k that are multiples of it, and the last step):
     ckpt/step<7 digits>.pt with the parameters (their dtypes), the MuonH momentum when beta > 0 (token-sum unit) and
     a meta record; ckpt_index.jsonl. The resume state (--resume-every ckpt) after every checkpoint before the last:
     resume/state.pt with the parameters, the EWA copies, both optimizers' state_dicts, the RNG states, the data
     position, the stop rules' state and a SHA-256 per part. Both are written to a temp file and renamed.
  i. Mirror (--mirror-dir): a thread copies the checkpoints, the records and the resume state, in that order, to
     <mirror-dir>/<run_id>/, each to a temp file read back and renamed when its SHA-256 is the local one (otherwise the
     run ends as tool_error); a local file is not written while its copy waits; mirror_log.jsonl.
  j. Resume (--resume-from): the state's parts are checked against its table (tool_error), the run and its settings
     must be the list's first; the records come from the local run folder, or from the state's folder when there is
     none; the rows after the state's step go to <name>.pre_resume<n> (the kept rows written back), later
     checkpoints to ckpt/pre_resume<n>/, later dumps to <name>.pre_resume<n>, end.json to end.pre_resume<n>.json,
     on the mirror's side too; then config.resume<n>.json. --deterministic: CUBLAS_WORKSPACE_CONFIG=:4096:8 and
     deterministic algorithms.

exp07 part 3a (sec. 2.1 of the part 3 request, 2026-12-22):
  k. GPU memory: torch.cuda.reset_peak_memory_stats() at a run's start; end.json has max_memory_allocated and
     max_memory_reserved in bytes (null on the CPU).
  l. Times (todo1.md 測ること 1, 2): every val row and end.json have train_time_s, the training time so far (the
     time outside the vals, #37's training_time). After a run's first training step one synchronize; end.json has
     first_step_s (from the run's start, train_one_run's first line, to the end of that step) and
     first_step_since_process_start_s (from the start of main to the same point; null when main did not start the
     process, as in the tests that call run_all).
  m. state_index.jsonl: a row per resume state written (step, tokens, bytes, the seconds to write it, the SHA-256 of
     the whole file, the seconds of that SHA-256 and the parts' SHA-256 table), copied to the mirror before the
     state; a resume sets its rows after the state's step aside as the other records'.
  n. Compiles: end.json's compiles is the number of frames dynamo compiled during the run (a recompile included),
     the difference of torch._dynamo.utils.counters["frames"]["ok"] at the run's end and start; compile_counts has
     the differences of frames total and ok and of stats unique_graphs. Checked on the Mac's torch 2.14.0
     (2026-12-22) with backend "eager" and dynamic=False: frames ok went +1 at a function's first call, +0 at a
     second call of the same shape, +1 at a new shape (a recompile) and +1 at a module's compile(). If the counters
     cannot be read, compiles is null and compiles_error says why.
  o. Dumps: dump_step<k>.pt goes to the mirror as a checkpoint does (temp file, read back, SHA-256, rename) and has
     its row in mirror_log.jsonl.
  p. main(..., next_run=None): the planner of run_all from Python only (the command line has no way to give it, as
     hook); with a next_run, --runs may be the empty list [].

exp07 part 10 (sec. 2 of the part 10 request, 2026-12-24; todo/todo2.md "線1のpolarの候補と受け入れの規則"):
  q. The run key polar_impl (line 1 only: polar "svd"), one of POLAR_IMPLS, todo2.md's six candidates for the exact
     polar factor U V^T, whose settings are fixed here before they are measured (polar_many). It is not in
     RUN_OPTIONAL and has no default, so a run without it has the checked dict and the settings SHA-256 it had before.
     With it, MuonH makes the inputs of all its matrices first (muon_update's lines, in their order), takes their
     polar factors in one call of polar_many, then scales and applies each step; without it, MuonH's step is the
     one before (polar_via_svd, one matrix at a time). The dump of a run with the key has polar_impl.
  r. env_record: the CPU's model, count and affinity, torch's thread count, torch.__config__.show() and
     torch.__config__.parallel_info().

exp07 part 12 (sec. 2 of the part 12 request, 2026-12-24, with the answers of the same day; todo/todo3.md
"再開用の状態"):
  s. Resume slots. --state-every-minutes M and --state-at-steps S1,S2,... are process arguments, not run keys, so
     validate_run and run_settings_sha256 are as before; either needs --resume-every none. A run then writes its resume
     state (the parts of (h)) to resume/state_a.pt and resume/state_b.pt in turn: a first, or after a resume from the
     slots the slot it did not use. A state is written after step s when s is one of the steps, or when M minutes of
     wall clock (_state_clock, time.monotonic unless a test replaces it) have passed since the loop's first pass (after
     step 0's val, or the resumed step) or since the last state was written; never at step 0, at the resumed step or at
     the last step, and one state at most per step. In order: the training losses are written (a non-finite one ends
     the run as nonfinite with no state), the records go to the mirror, the state is written locally (temp file and
     rename) with its state_index.jsonl row (slot and trigger added), then state_index.jsonl and the slot go to the
     mirror. The slot is copied to the mirror's own path with no temp file, since a rename on Drive puts the old bytes
     in the trash, and read back; its mirror_log.jsonl row has mode "inplace". It is written in the stopped clock, so
     train_time_s does not count it.
  t. --resume-from-slots DIR (<run folder>/resume/ of the list's first run, local or the mirror's). Every slot there is
     checked without changing a folder (SLOT_BLANK, load_resume_state, the run and its settings, the records) and gets
     a result: slot, step, ok, reason and index (its last state_index.jsonl row against the state's step and parts
     table; recorded, never used to choose). The usable slot of the larger step is resumed (a on a tie) by
     prepare_resume, whose config.resume<n>.json has slot and slots; with no usable slot the process stops with nothing
     changed (no_usable_slot, exit code 2). Both print exp07_resume_select: <JSON>.
  u. prepare_resume asks for the val rows of the state's step only when the run measures there: step 0, the coarse
     grid, the fine grid after fine_after, the checkpoints, and the extra_val entries of that step.
  v. After a run ends complete and its last copies are done, every slot in its mirror folder and its local folder is
     written over with SLOT_BLANK (open "wb", never deleted, for the same trash), the mirror's read back;
     state_index.jsonl gets a "blank" row and goes to the mirror; the local mirror_log.jsonl gets a row for each mirror
     slot (mode "blank") and for that copy. A failure there is recorded and printed and changes neither the run's end
     nor end.json.

exp07 part 14a (sec. 2 of the part 14a request, 2026-12-25; todo/todo4.md "本番の道具" 2, approved 2026-12-25 12:03
EST):
  w. Line 1's polar input: MuonH with polar_impl makes the inputs C of all its matrices, then raises NonFinite (the run
     ends as nonfinite, naming polar_impl) when any element of any of them is NaN or Inf, before polar_many is called;
     the check reads the inputs only and synchronizes once (the stacked isfinite(C).all() copied to the host in one
     call). MuonH without polar_impl is as before.
  x. The run key common_step C (todo3.md rule X; todo4.md "固定する条件" 共通の長さ), in RUN_IF_GIVEN, so a run
     without it is checked and hashed as before. It needs 1 <= C < max_steps, target_loss not null, stop_at_target
     false, val_grid "grid", ckpt_grid and stop_versions not null. Step C always has a val (kind "common") and a
     checkpoint. The stops, judged on the vals that are not extra_val's: before C none at the target; at C,
     "common_step" when a stop version was below target_loss at any val up to C (C's checkpoint is then the last),
     else the run goes on (extended); after C, target_reached at the first val where a stop version is below
     target_loss; max_steps as before. A resumed run computes "below at a val up to its step" again from its kept
     val.jsonl rows, so it stops as the run without a break. config.json's stop has common_step, and end.json has
     common = {step, reached (steps >= C), crossed_by_common_step (null before C), extended (steps > C)}; neither is
     there for a run without the key.
"""

import concurrent.futures
import os
import sys
import argparse
import datetime
import fnmatch
import hashlib
import json
import math
import queue
import re
import shutil
import subprocess
import threading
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
# the order of a val.jsonl row's kinds; part 14a (x): "common" at a run's common_step
VAL_KINDS = ("initial", "coarse", "fine", "ckpt", "common", "final", "extra")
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

    def __init__(self, files, batch_size: int, seq_len: int, device, start: int = 0):
        assert batch_size > 0 and seq_len > 0 and batch_size % seq_len == 0 and start >= 0
        self.files = [Path(f) for f in files]
        self.batch_size, self.seq_len, self.device = batch_size, seq_len, device
        self.next_file = 0
        self.segments = []  # [tokens, offset] of the files read and not yet passed, in order
        self.position = 0  # the stream's index of the next batch's first token
        self._skip(start)

    def _skip(self, n: int):
        """Part 2c (j): the stream starts at token n (a resume). The files before the one that holds token n are
        passed by their headers' sizes, unread."""
        while n:
            if self.next_file == len(self.files):
                raise DataExhausted(f"the stream has {self.position} tokens, fewer than the start's"
                                    f" {self.position + n}")
            size = _shard_num_tokens(self.files[self.next_file])
            if n >= size:
                self.next_file += 1
                self.position += size
                n -= size
            else:
                self.segments.append([_load_data_shard(self.files[self.next_file]), 0])
                self.next_file += 1
                self._advance(n)
                n = 0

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
    """exp07 (5): line 1's exact polar factor U V^T, from the float64 thin SVD, returned in float32 (todo1.md
    revision 4: the float32 SVD (gesvdj on the A100) missed test 1's 1e-5 on the GPU)."""
    assert G.ndim == 2
    U, S, Vh = torch.linalg.svd(G.double(), full_matrices=False)
    return (U @ Vh).float()


# part 10 (q): todo2.md's candidates for line 1's U V^T, in the order B1a, B1b, B2, B3a, B3b, B4. Their settings are the
# part 10 request's sec. 2.3 and are not changed once they are measured.
POLAR_IMPLS = ("svd_batched", "svd_cpu", "eigh_gram", "ns_converged", "qdwh", "gesvda")
POLAR_IMPL_SYMBOLS = dict(svd_batched="B1a", svd_cpu="B1b", eigh_gram="B2", ns_converged="B3a", qdwh="B3b",
                          gesvda="B4")
NS_CONVERGED_TOL = 1e-10  # ||X X^T - I||_F of every matrix of the batch
NS_CONVERGED_MAX_ITER = 100
QDWH_L0 = 1e-15  # the lower bound l_0 of sigma_min(X_0)
QDWH_TOL = 1e-14  # stop when 1 - l_{k+1} <= QDWH_TOL
QDWH_MAX_ITER = 10
QDWH_QR_ABOVE = 100  # c_k > 100: the QR form; otherwise the Cholesky form
# qdwh against the paper: the user's answer of 2026-12-24 (the part 10 request: "この式が論文と違えば、止めて聞く"), word
# for word, in the record's settings and in _qdwh's docstring
QDWH_NOTES = (
    "反復の式・重み・ℓの更新・QRの形は、Nakatsukasa, Bai & Gygi (2010)の(3.3)(3.14)(3.15)(3.16)(4.6)と同じ。"
    "Choleskyの形は、同じ反復を(4.5)の形で計算したもの。"
    "c_k≤100でCholeskyに切り替えることは2010年の論文にはなく、後の文献で提案されたもの（arXiv 1608.01164の2.2節が、その文献の[39]の提案として説明している。"
    "元の文献の本文は照合していない）。",
    "止め方1−ℓ_{k+1}≤1e-14は、論文の止め方(3.21)ではなく、論文の評価‖X_k−U‖_2≤|1−ℓ_k|（ℓ_0がσ_min(X_0)の下界のとき）を使ったもの。"
    "ℓ_0=1e-15では、反復の回数は入力によらず6回（QR 2回、Cholesky 4回）。",
)
POLAR_IMPL_SETTINGS = dict(
    svd_batched=dict(orientation="wide", grouped_by_shape=True, dtype="float64",
                     call="torch.linalg.svd(X64, full_matrices=False) on the inputs' device", driver="default",
                     P="U V^T"),
    svd_cpu=dict(orientation="wide", grouped_by_shape=True, dtype="float64",
                 copies="the batch to the CPU once, P (float32) back to the device once",
                 call="torch.linalg.svd(X64, full_matrices=False) on the CPU, one matrix per task",
                 executor="concurrent.futures.ThreadPoolExecutor, made at the first use and kept",
                 workers="len(os.sched_getaffinity(0))", torch_num_threads_during_call=1, P="U V^T"),
    eigh_gram=dict(orientation="wide", grouped_by_shape=True, dtype="float64", A="X X^T", call="torch.linalg.eigh(A)",
                   P="V diag(w^(-1/2)) V^T X", fails_when="some w_i <= 0, or P has NaN or Inf"),
    ns_converged=dict(orientation="wide", grouped_by_shape=True, dtype="float64", X0="X / ||X||_F",
                      iteration="X_{k+1} = 1.5 X_k - 0.5 (X_k X_k^T) X_k",
                      stop="||X_k X_k^T - I||_F <= tol for every matrix of the batch", tol=NS_CONVERGED_TOL,
                      max_iter=NS_CONVERGED_MAX_ITER, fails_when="the stop is not met after max_iter iterations"),
    qdwh=dict(orientation="tall", grouped_by_shape=True, dtype="float64",
              reference="Nakatsukasa, Bai & Gygi (2010), SIAM J. Matrix Anal. Appl. 31(5)", alpha="||X||_F",
              l0=QDWH_L0, qr_when_c_above=QDWH_QR_ABOVE, stop="1 - l_{k+1} <= tol", tol=QDWH_TOL,
              max_iter=QDWH_MAX_ITER, fails_when="the stop is not met after max_iter iterations, or NaN or Inf",
              notes=list(QDWH_NOTES)),
    gesvda=dict(orientation="tall", grouped_by_shape=True, dtype="float64",
                call="torch.linalg.svd(X64, full_matrices=False, driver=\"gesvda\")", cuda_only=True, P="U V^T"),
)


class PolarImplError(RuntimeError):
    """Part 10 (q): a candidate could not make P in this call (the part 10 request's sec. 2.3 "失敗"). In a run it ends
    the run as exception."""


def _polar_inputs(mats):
    if not all(isinstance(m, torch.Tensor) and m.ndim == 2 and m.dtype == torch.float32 for m in mats):
        raise ValueError("polar_many takes 2-D float32 matrices")
    if len({m.device for m in mats}) > 1:
        raise ValueError(f"polar_many takes matrices on one device, not {sorted({str(m.device) for m in mats})}")


def _by_shape(mats, wide):
    """The matrices turned wide (rows <= cols) or tall (rows >= cols), grouped by their new shape in the order of first
    appearance: {shape: [(index, transposed, matrix), ...]}."""
    groups = {}
    for i, m in enumerate(mats):
        flip = m.size(0) > m.size(1) if wide else m.size(0) < m.size(1)
        x = m.mT if flip else m
        groups.setdefault(tuple(x.shape), []).append((i, flip, x))
    return groups


def _fro64(X):
    """The Frobenius norm of each matrix of a float64 batch (keepdim), as the square root of the sum of squares: the
    code calls no .norm() (exp07 (4, 7))."""
    return X.square().sum(dim=(-2, -1), keepdim=True).sqrt()


def _finite_or_raise(P, name):
    if not bool(torch.isfinite(P).all()):
        raise PolarImplError(f"{name}: P has NaN or Inf")


def _svd_uvt(X):
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def _gesvda_uvt(X):
    U, S, Vh = torch.linalg.svd(X, full_matrices=False, driver="gesvda")
    return U @ Vh


def _eigh_gram(X):
    """X: (b, r, c), r <= c. P = V diag(w^(-1/2)) V^T X from X X^T = V diag(w) V^T."""
    w, V = torch.linalg.eigh(X @ X.mT)
    if not bool((w > 0).all()):
        raise PolarImplError(f"eigh_gram: an eigenvalue of X X^T is not > 0 (the smallest is {w.min().item()!r})")
    P = (V * w.rsqrt().unsqueeze(-2)) @ V.mT @ X
    _finite_or_raise(P, "eigh_gram")
    return P


def _ns_converged(X, max_iter):
    """X: (b, r, c), r <= c. Newton-Schulz from X / ||X||_F until every matrix of the batch has ||X X^T - I||_F <= the
    tolerance, at most max_iter iterations."""
    X = X / _fro64(X)
    eye = torch.eye(X.size(-2), dtype=X.dtype, device=X.device)
    for k in range(max_iter + 1):
        A = X @ X.mT
        if bool((_fro64(A - eye) <= NS_CONVERGED_TOL).all()):
            return X
        if k == max_iter:
            break
        X = 1.5 * X - 0.5 * (A @ X)
    raise PolarImplError(f"ns_converged: ||X X^T - I||_F <= {NS_CONVERGED_TOL} not met after {max_iter} iterations")


def qdwh_weights(ell):
    """(a_k, b_k, c_k) of QDWH at the lower bound l_k (Nakatsukasa, Bai & Gygi 2010, eqs. (3.14), (3.15))."""
    d = (4 * (1 - ell * ell) / ell ** 4) ** (1 / 3)
    a = math.sqrt(1 + d) + 0.5 * math.sqrt(8 - 4 * d + 8 * (2 - ell * ell) / (ell * ell * math.sqrt(1 + d)))
    b = (a - 1) ** 2 / 4
    return a, b, a + b - 1


def _qdwh(X):
    """X: (b, m, n), m >= n. QDWH from X / ||X||_F with l_0 = QDWH_L0: the QR form while c_k > QDWH_QR_ABOVE, the
    Cholesky form after, until 1 - l_{k+1} <= QDWH_TOL, at most QDWH_MAX_ITER iterations. Against the paper (the user's
    answer of 2026-12-24, QDWH_NOTES):
    1. 反復の式・重み・ℓの更新・QRの形は、Nakatsukasa, Bai & Gygi (2010)の(3.3)(3.14)(3.15)(3.16)(4.6)と同じ。
       Choleskyの形は、同じ反復を(4.5)の形で計算したもの。
       c_k≤100でCholeskyに切り替えることは2010年の論文にはなく、後の文献で提案されたもの
       （arXiv 1608.01164の2.2節が、その文献の[39]の提案として説明している。元の文献の本文は照合していない）。
    2. 止め方1−ℓ_{k+1}≤1e-14は、論文の止め方(3.21)ではなく、
       論文の評価‖X_k−U‖_2≤|1−ℓ_k|（ℓ_0がσ_min(X_0)の下界のとき）を使ったもの。
       ℓ_0=1e-15では、反復の回数は入力によらず6回（QR 2回、Cholesky 4回）。
    """
    m, n = X.size(-2), X.size(-1)
    X = X / _fro64(X)
    eye = torch.eye(n, dtype=X.dtype, device=X.device)
    ell = QDWH_L0
    for _ in range(QDWH_MAX_ITER):
        a, b, c = qdwh_weights(ell)
        if c > QDWH_QR_ABOVE:
            Q, _ = torch.linalg.qr(torch.cat([math.sqrt(c) * X, eye.expand(X.size(0), n, n)], dim=-2))
            X = (b / c) * X + (1 / math.sqrt(c)) * (a - b / c) * (Q[..., :m, :] @ Q[..., m:, :].mT)
        else:
            W, info = torch.linalg.cholesky_ex(eye + c * (X.mT @ X))  # Z = W W^T
            if bool((info != 0).any()):
                raise PolarImplError("qdwh: the Cholesky factorization of I + c X^T X failed")
            Y = torch.linalg.solve_triangular(W, X.mT, upper=False)  # W^-1 X^T
            X_Zinv = torch.linalg.solve_triangular(W.mT, Y, upper=True).mT  # (W^-T W^-1 X^T)^T = X Z^-1
            X = (b / c) * X + (a - b / c) * X_Zinv
        ell = ell * (a + b * ell * ell) / (1 + c * ell * ell)
        if 1 - ell <= QDWH_TOL:
            _finite_or_raise(X, "qdwh")
            return X
    raise PolarImplError(f"qdwh: 1 - l <= {QDWH_TOL} not met after {QDWH_MAX_ITER} iterations")


_svd_cpu_pool = None


def _polar_svd_cpu(mats):
    """svd_cpu: each batch to the CPU in one copy, one thin SVD per matrix on the executor's threads with torch at one
    thread, P back to the device in one copy per batch."""
    global _svd_cpu_pool
    if _svd_cpu_pool is None:
        _svd_cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(os.sched_getaffinity(0)))
    out = [None] * len(mats)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for items in _by_shape(mats, wide=True).values():
            batch = torch.stack([x for _, _, x in items]).cpu()
            P = torch.stack([f.result() for f in [_svd_cpu_pool.submit(_svd_one_cpu, x) for x in batch.unbind(0)]])
            P = P.to(mats[0].device)
            for (i, flip, _), p in zip(items, P.unbind(0), strict=True):
                out[i] = (p.mT if flip else p).contiguous()
    finally:
        torch.set_num_threads(threads)
    return out


def _svd_one_cpu(x):
    return _svd_uvt(x.double()).float()


def polar_many(impl, mats, *, ns_max_iter=None):
    """Part 10 (q): U V^T of each float32 matrix of mats (one device), as float32 matrices of the same shapes on the
    same device, computed in float64 by todo2.md's candidate impl (POLAR_IMPLS), or by polar_via_svd one matrix at a
    time when impl is None (line 1's method before part 10). Raises PolarImplError when the candidate cannot make P.
    ns_max_iter: the tests' smaller cap of ns_converged (None: NS_CONVERGED_MAX_ITER)."""
    mats = list(mats)
    if impl is None:
        return [polar_via_svd(m) for m in mats]
    if impl not in POLAR_IMPLS:
        raise ValueError(f"polar_impl {impl!r} is not one of {list(POLAR_IMPLS)}")
    if not mats:
        return []
    _polar_inputs(mats)
    if impl == "gesvda" and mats[0].device.type != "cuda":
        raise PolarImplError(f"gesvda is CUDA only (torch.linalg.svd's driver= is for CUDA inputs); the inputs are on"
                             f" {mats[0].device}")
    if impl == "svd_cpu":
        return _polar_svd_cpu(mats)
    max_iter = NS_CONVERGED_MAX_ITER if ns_max_iter is None else ns_max_iter
    fn, wide = dict(svd_batched=(_svd_uvt, True), eigh_gram=(_eigh_gram, True),
                    ns_converged=(lambda X: _ns_converged(X, max_iter), True), qdwh=(_qdwh, False),
                    gesvda=(_gesvda_uvt, False))[impl]
    out = [None] * len(mats)
    for items in _by_shape(mats, wide).values():
        P = fn(torch.stack([x for _, _, x in items]).double())
        for (i, flip, _), p in zip(items, P.unbind(0), strict=True):
            out[i] = (p.mT if flip else p).float().contiguous()
    return out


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
    def __init__(self, params, lr=0.014, mu=0.95, *, polar, compile_update, polar_impl=None):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        assert polar in ("ns5", "svd") and 0 <= mu < 1
        assert polar_impl is None or (polar_impl in POLAR_IMPLS and polar == "svd")  # part 10 (q)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu, polar=polar)
        super().__init__(params, defaults)
        # exp07 (5, 22): the compiled update for NS5 when compiling, else the plain function
        self.update_fn = muon_update_compiled if compile_update and polar == "ns5" else muon_update
        # part 10 (q): an attribute, not a default, so param_groups and state_dict stay as they were without it
        self.polar_impl = polar_impl

    @torch.no_grad()
    def step(self):
        if self.polar_impl is not None:  # part 10 (q)
            return self._step_polar_many()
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

    @torch.no_grad()
    def _step_polar_many(self):
        """Part 10 (q): the inputs C of all the group's matrices by muon_update's lines in their order (p.grad holds C
        afterwards, as before), their U V^T in one call of polar_many, then each update scaled and applied."""
        world_size = dist.get_world_size() if _dist() else 1
        if world_size != 1:
            raise RuntimeError(f"polar_impl runs on one GPU, not world size {world_size}")
        for group in self.param_groups:
            params, mu = group["params"], group["mu"]
            inputs = []
            for p in params:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                state["momentum"].lerp_(p.grad, 1 - mu)
                inputs.append(p.grad.lerp_(state["momentum"], mu))  # MuonH's muon_update is always Nesterov
            # part 14a (w): one synchronize (one copy of the stacked flags to the host), reading the inputs only
            finite = torch.stack([torch.isfinite(x).all() for x in inputs]).tolist()
            if not all(finite):
                bad = finite.count(False)
                raise NonFinite(f"MuonH's polar input C has NaN or Inf in {bad} of {len(inputs)} matrices (polar_impl"
                                f" {self.polar_impl}); polar_many was not called")
            for p, P in zip(params, polar_many(self.polar_impl, inputs), strict=True):
                update = P * max(1, p.grad.size(-2) / p.grad.size(-1))**0.5
                scale_invariant_update_(p, update, group["lr"])
            if _dist():  # #37's all_gather, as step's with world size 1
                params_pad = params + [torch.empty_like(params[-1])]
                for i in range(len(params)):
                    dist.all_gather(params_pad[i:i + 1], params_pad[i])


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


def _cpu_model():
    """Part 10 (r): the first "model name" of /proc/cpuinfo, or None when it cannot be read."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def env_record(device):
    return dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                world_size=dist.get_world_size() if _dist() else None,
                # part 10 (r): the CPU and the BLAS/LAPACK settings (todo2.md's B1b uses the CPU)
                cpu_model=_cpu_model(), cpu_count=os.cpu_count(),
                cpu_affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                torch_num_threads=torch.get_num_threads(), torch_config=torch.__config__.show(),
                torch_parallel_info=torch.__config__.parallel_info())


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
# part 10 (q), part 14a (x): keys allowed and never filled in, so a run without them is checked and hashed as before
RUN_IF_GIVEN = ("polar_impl", "common_step")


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
    unknown = sorted(set(obj) - set(RUN_KEYS) - set(RUN_OPTIONAL) - set(RUN_IF_GIVEN))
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
    if "polar_impl" in run:  # part 10 (q)
        if not (isinstance(run["polar_impl"], str) and run["polar_impl"] in POLAR_IMPLS):
            bad("polar_impl", f"is not one of {list(POLAR_IMPLS)}")
        if run["polar"] != "svd":
            bad("polar_impl", f"is given with polar {run['polar']!r}: only line 1 (polar svd) takes it")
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
    if "common_step" in run:  # part 14a (x)
        if not (_is_int(run["common_step"]) and 1 <= run["common_step"] < run["max_steps"]):
            bad("common_step", f"is not an integer in [1, max_steps {run['max_steps']})")
        for key, ok, why in (("target_loss", run["target_loss"] is not None, "not null"),
                             ("stop_at_target", run["stop_at_target"] is False, "false"),
                             ("val_grid", run["val_grid"] == "grid", '"grid"'),
                             ("ckpt_grid", run["ckpt_grid"] is not None, "not null"),
                             ("stop_versions", run["stop_versions"] is not None, "not null")):
            if not ok:
                bad("common_step", f"needs {key} {why}, not {run[key]!r}")
    return run


def load_runs(path, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS, allow_empty=False):
    """exp07 (3): the JSON file's list of runs (a single object is one run), each checked by validate_run. Part 3a
    (p): the empty list only with allow_empty (main with a next_run)."""
    obj = json.loads(Path(path).read_text())
    runs = obj if isinstance(obj, list) else [obj]
    if not runs and not allow_empty:
        raise ValueError(f"{path}: no run")
    return [validate_run(r, seq_len, val_class_seqs) for r in runs]


def precheck(runs, out_dir, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS, resume_run_id=None, state_at_steps=None):
    """exp07 (3, 12, 21): what must hold before the first run starts: one batch and one training microbatch in the
    process, distinct run_ids whose folders do not exist yet, and each run's data folder as check_data wants it with a
    val file (part 2b: every run has a val at step 0) whose first file holds the val's tokens and the 2 more that
    #37's loader reads. Part 2c (j): the folder of resume_run_id, the resumed run, may exist. Part 12 (s): every step
    of state_at_steps below each run's max_steps (no state is written after the last step)."""
    for key in ("batch_tokens", "microbatch_seqs"):
        values = sorted({r[key] for r in runs})
        if len(values) != 1:
            raise ValueError(f"the runs of one process must have one {key}, not {values}")
    ids = [r["run_id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a run_id is repeated: {ids}")
    if state_at_steps:
        for r in runs:
            if max(state_at_steps) >= r["max_steps"]:
                raise ValueError(f"run {r['run_id']}: --state-at-steps {list(state_at_steps)} has a step that is not"
                                 f" below its max_steps {r['max_steps']}")
    for r in runs:
        if (Path(out_dir) / r["run_id"]).exists() and r["run_id"] != resume_run_id:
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
_mirror = None  # part 2c (i): the current run's Mirror, or None
_mirror_test_hook = None  # tests only: called with each copy's temp file (a slot's: its path) before it is read back
_process_t0 = None  # part 3a (l): time.perf_counter() at the start of main, or None when main did not start
_state_clock = time.monotonic  # part 12 (s): the wall clock of --state-every-minutes, which a test replaces


def _compile_counts():
    """Part 3a (n): dynamo's counters of compiled frames and graphs (torch 2.14's torch._dynamo.utils.counters)."""
    from torch._dynamo.utils import counters
    return dict(frames_total=int(counters["frames"]["total"]), frames_ok=int(counters["frames"]["ok"]),
                unique_graphs=int(counters["stats"]["unique_graphs"]))

def print0(s, console=False, log=True):
    if not _dist() or dist.get_rank() == 0:
        if console:
            print(s)
        if log and _logfile is not None:
            if _mirror is not None:
                _mirror.wait_for("log.txt")  # part 2c (i)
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

def build_optimizers(model, hp, *, mu: float, polar: str, fused: bool, compile_update: bool, polar_impl=None):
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
                       compile_update=compile_update, polar_impl=polar_impl)  # part 10 (q): None without the key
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
#  exp07 part 2c: checkpoints, mirror  #
########################################

# part 2c (j): the records whose rows after a resume's step are set aside; every row of them has its step
RESUME_ROW_FILES = ("train_loss.jsonl", "val.jsonl", "timing.jsonl", "ckpt_index.jsonl", "mirror_log.jsonl",
                    "state_index.jsonl")
STATE_PARTS = ("meta", "params", "ewa", "optim_adamw", "optim_muonh", "rng", "stop")
RESUME_FORMAT = "exp07-resume-1"
# part 12 (s, v): the two slots, and what a complete run's slots are written over with (26 bytes)
SLOTS = ("a", "b")
SLOT_BLANK = b"exp07-resume-slot-blanked\n"
SLOT_BLANK_REASON = "空にした置き場"  # the request's words for a slot that holds SLOT_BLANK


def slot_rel(slot):
    return f"resume/state_{slot}.pt"


def _other_slot(slot):
    return "b" if slot == "a" else "a"


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _canon(h, obj):
    """The bytes of a resume state's part, the same before the save and after the load: tensors by dtype, shape and
    bytes; dicts by sorted keys; lists and tuples in order; None, bool, int, float and str by type and repr."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        h.update(f"T:{t.dtype}:{tuple(t.shape)}:".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy())
    elif isinstance(obj, dict):
        h.update(f"D{len(obj)}:".encode())
        for k in sorted(obj, key=repr):
            h.update(f"{k!r}=".encode())
            _canon(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(f"L{len(obj)}:".encode())
        for x in obj:
            _canon(h, x)
    elif obj is None or isinstance(obj, (bool, int, float, str)):
        h.update(f"{type(obj).__name__}:{obj!r};".encode())
    else:
        raise TypeError(f"no canonical bytes for {type(obj).__name__}")


def part_sha256(obj):
    h = hashlib.sha256()
    _canon(h, obj)
    return h.hexdigest()


def run_settings_sha256(run):
    """Part 2c (j): the SHA-256 of a checked run's settings (validate_run's dict, keys sorted)."""
    return hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def ckpt_name(step: int) -> str:
    return f"step{step:07d}.pt"


class Mirror:
    """Part 2c (i): copies files of the run folder to the mirror's run folder, one at a time, in the order they are
    given, on a thread of its own. A copy goes to a temp file, which is read back and renamed only when its SHA-256 is
    the local file's (a resume slot, part 12 (s): to its own path, read back); any other outcome sets error, which the
    training loop turns into tool_error, and the copies after it are skipped. Every copy gets a row in mirror_log.jsonl
    (with the step at which it was asked for; a slot's with mode "inplace")."""

    def __init__(self, src_dir, dst_dir):
        self.src, self.dst = Path(src_dir), Path(dst_dir)
        self.queue = queue.Queue()
        self.pending = {}  # relative path -> copies asked for and not done
        self.cv = threading.Condition()
        self.error = None
        self.thread = threading.Thread(target=self._work, name="exp07-mirror", daemon=True)
        self.thread.start()

    def submit(self, rel, step, inplace=False):
        """inplace (part 12 (s)): copied to the mirror's own path, with no temp file (a resume slot)."""
        rel = str(rel)
        with self.cv:
            self.pending[rel] = self.pending.get(rel, 0) + 1
        self.queue.put((rel, step, inplace))

    def submit_records(self, step):
        """The records: the run folder's own files, except the .pt files (dumps), the temp files and the files a
        resume set aside, which the resume renamed on the mirror's side too."""
        for f in sorted(self.src.iterdir()):
            if f.is_file() and f.suffix not in (".pt", ".tmp") and not any(r.fullmatch(f.name) for r in _RESUME_N):
                self.submit(f.name, step)

    def wait_for(self, rel):
        """Until no copy of rel is waiting or running (or a copy failed)."""
        with self.cv:
            while self.pending.get(str(rel), 0) and self.error is None:
                self.cv.wait()

    def drain(self):
        with self.cv:
            while any(self.pending.values()) and self.error is None:
                self.cv.wait()

    def close(self):
        self.queue.put(None)
        self.thread.join()

    def _work(self):
        while (item := self.queue.get()) is not None:
            rel, step, inplace = item
            row, error = dict(file=rel, step=step), None
            if inplace:
                row["mode"] = "inplace"
            if self.error is not None:
                row["result"] = "skipped: an earlier copy failed"
            else:
                try:
                    row.update(self._copy(rel, inplace))
                    if row["result"] != "ok":
                        error = f"{rel}: {row['result']}"
                except Exception as e:
                    row["result"] = f"error: {e!r}"
                    error = f"{rel}: {e!r}"
            try:
                with open(self.src / "mirror_log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            except Exception as e:
                error = error or f"mirror_log.jsonl: {e!r}"
            with self.cv:
                if error is not None and self.error is None:
                    self.error = error
                self.pending[rel] -= 1
                self.cv.notify_all()

    def _copy(self, rel, inplace=False):
        return _copy_to(self.src, self.dst, rel, inplace)


def _copy_to(src_root, dst_root, rel, inplace=False):
    """Part 2c (i): one copy, read back and checked against the local file's SHA-256. A copy goes to a temp file
    renamed only when it matches; inplace (part 12 (s): a resume slot) writes over the mirror's own path instead, since
    on Drive a rename puts the old bytes in the trash and a write over the same path does not."""
    t = time.perf_counter()
    src, dst = Path(src_root) / rel, Path(dst_root) / rel
    size, local = src.stat().st_size, sha256_file(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    target = dst if inplace else dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, target)
    if _mirror_test_hook is not None:
        _mirror_test_hook(target)
    copied = sha256_file(target)
    if copied != local:  # the temp file is left as it is, for a look
        return dict(size=size, sha256=local, copied_sha256=copied, seconds=time.perf_counter() - t,
                    result="sha256_mismatch")
    if not inplace:
        os.replace(target, dst)
    return dict(size=size, sha256=local, seconds=time.perf_counter() - t, result="ok")


def _write_blank(path):
    """Part 12 (v): a slot written over in place (never deleted: on Drive a deleted file goes to the trash)."""
    with open(path, "wb") as f:
        f.write(SLOT_BLANK)


def blank_slots(run_dir, mirror_run_dir, step):
    """Part 12 (v): after a complete run's last copies, every slot of the mirror's run folder (an earlier process's
    included) and of the local one written over with SLOT_BLANK, the mirror's read back through the mount; a "blank"
    row in the local state_index.jsonl, which then goes to the mirror (temp file, read back, rename). The answer of
    2026-12-24: the local mirror_log.jsonl gets a row for each mirror slot (mode "blank", the read-back bytes' size and
    SHA-256, ok only when they are SLOT_BLANK) and one for that copy, so that the last ok row of each file is what the
    mirror holds. Nothing when no slot is there (None); else the blank row with mirror_log (those rows) and, when the
    row or those rows could not be written, error. A slot that fails is recorded and the others go on."""
    run_dir = Path(run_dir)
    targets = []
    if mirror_run_dir is not None:
        targets += [("mirror", Path(mirror_run_dir) / slot_rel(s)) for s in SLOTS]
    targets += [("local", run_dir / slot_rel(s)) for s in SLOTS]
    targets = [(where, path) for where, path in targets if path.is_file()]
    if not targets:
        return None
    files, log_rows = [], []
    for where, path in targets:
        rel = f"resume/{path.name}"
        t = time.perf_counter()
        row = dict(file=rel, step=step, mode="blank")
        try:
            _write_blank(path)
            if where == "mirror":
                got = path.read_bytes()
                row.update(size=len(got), sha256=hashlib.sha256(got).hexdigest(), seconds=time.perf_counter() - t,
                           result="ok" if got == SLOT_BLANK else
                           f"read back {len(got)} bytes that are not SLOT_BLANK's {len(SLOT_BLANK)}")
            result = row.get("result", "ok")
        except Exception as e:
            result = row["result"] = f"error: {e!r}"
        files.append(dict(where=where, file=rel, result=result))
        if where == "mirror":
            log_rows.append(row)
    entry = dict(kind="blank", step=step, files=files, at=_utc_now())
    try:
        with open(run_dir / "state_index.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        if mirror_run_dir is not None:
            row = dict(file="state_index.jsonl", step=step)
            try:
                row.update(_copy_to(run_dir, mirror_run_dir, "state_index.jsonl"))
            except Exception as e:
                row["result"] = f"error: {e!r}"
            log_rows.append(row)
        if log_rows:
            with open(run_dir / "mirror_log.jsonl", "a") as f:
                for row in log_rows:
                    f.write(json.dumps(row) + "\n")
    except Exception as e:
        return dict(entry, error=repr(e), mirror_log=log_rows)
    return dict(entry, mirror_log=log_rows)


def load_resume_state(path):
    """Part 2c (j): the resume state, each part checked against its SHA-256 in the state's table (tool_error)."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        raise ToolError(f"the resume state {path} could not be read: {e!r}")
    if not (isinstance(state, dict) and set(state) == set(STATE_PARTS) | {"sha256"}
            and isinstance(state["meta"], dict) and state["meta"].get("format") == RESUME_FORMAT):
        raise ToolError(f"{path} is not an {RESUME_FORMAT} resume state")
    bad = [part for part in STATE_PARTS if part_sha256(state[part]) != state["sha256"].get(part)]
    if bad:
        raise ToolError(f"the resume state {path}: the SHA-256 of {bad} is not the table's")
    return state


_RESUME_N = (re.compile(r".+\.pre_resume(\d+)$"), re.compile(r"end\.pre_resume(\d+)\.json$"))


def _resume_numbers(run_dir):
    """The k of <name>.pre_resume<k>, end.pre_resume<k>.json and ckpt/pre_resume<k>/ in a run folder."""
    run_dir, ks = Path(run_dir), []
    if run_dir.is_dir():
        for f in run_dir.iterdir():
            for pattern in _RESUME_N:
                if m := pattern.fullmatch(f.name):
                    ks.append(int(m.group(1)))
        if (run_dir / "ckpt").is_dir():
            ks += [int(d.name[len("pre_resume"):]) for d in (run_dir / "ckpt").iterdir()
                   if d.is_dir() and re.fullmatch(r"pre_resume\d+", d.name)]
    return ks


def _rows_or_tool_error(path):
    try:
        return read_jsonl(path)
    except ValueError as e:
        raise ToolError(f"{path} has a line that is not JSON: {e}")


def _set_aside(run_dir, step, n, rewrite):
    """Part 2c (j): in a run folder, the records with rows after step become <name>.pre_resume<n> (rewrite: the rows
    up to step are written back under the old name, line for line), the checkpoints after step move to
    ckpt/pre_resume<n>/, the dumps after step become <name>.pre_resume<n> (the resumed run would write them again),
    and end.json becomes end.pre_resume<n>.json. Nothing is deleted. Every row and every target is checked before
    anything moves, so a ToolError leaves the folder as it was."""
    run_dir = Path(run_dir)
    moves, kept = [], {}
    for name in RESUME_ROW_FILES:
        f = run_dir / name
        if not f.exists():
            continue
        moves.append((f, run_dir / f"{name}.pre_resume{n}"))
        if rewrite:
            kept[name] = []
            for i, line in enumerate(f.read_text().splitlines(keepends=True), start=1):
                if not line.strip():
                    continue
                try:
                    row_step = json.loads(line)["step"]
                except (ValueError, KeyError, TypeError) as e:
                    raise ToolError(f"line {i} of {f} is not a row with a step: {e!r}")
                if row_step <= step:
                    kept[name].append(line if line.endswith("\n") else line + "\n")
    ckpt = run_dir / "ckpt"
    later = sorted(f for f in ckpt.glob("step*.pt") if int(f.stem[len("step"):]) > step) if ckpt.is_dir() else []
    moves += [(f, ckpt / f"pre_resume{n}" / f.name) for f in later]
    moves += [(f, f.with_name(f"{f.name}.pre_resume{n}")) for f in sorted(run_dir.glob("dump_step*.pt"))
              if int(f.stem[len("dump_step"):]) > step]
    if (run_dir / "end.json").exists():
        moves.append((run_dir / "end.json", run_dir / f"end.pre_resume{n}.json"))
    for _, target in moves:
        if target.exists() or (target.parent.exists() and not target.parent.is_dir()):
            raise ToolError(f"{target} cannot be made: something is there already")
    for source, target in moves:
        target.parent.mkdir(exist_ok=True)
        os.replace(source, target)
    for name, lines in kept.items():
        (run_dir / name).write_text("".join(lines))
    return [str(t.relative_to(run_dir)) for _, t in moves]


def val_rows_needed(run, step, fine_after):
    """Part 12 (u): the val rows the loop wrote at step, by its rules: (whether a row that is not extra_val's,
    {subset_m: how many extra_val rows}). A row that is not extra_val's at step 0, a point of the coarse grid (val_grid
    "grid"), a point of the fine grid after fine_after (not null), a checkpoint (ckpt_grid) and the last step (where no
    state is written)."""
    batch, max_steps = run["batch_tokens"], run["max_steps"]
    main = step == 0 or step == max_steps
    if run["val_grid"] == "grid":
        main = main or step in grid_steps(batch, max_steps, 4)
        main = main or (fine_after is not None and step > fine_after and step in grid_steps(batch, max_steps, 1))
    if run["ckpt_grid"]:
        main = main or step in grid_steps(batch, max_steps, run["ckpt_grid"])
    if run.get("common_step") is not None:  # part 14a (x): step C has its val
        main = main or step == run["common_step"]
    extra = {}
    for e in run["extra_val"]:
        if e["step"] == step:
            extra[e["subset_m"]] = extra.get(e["subset_m"], 0) + 1
    return main, extra


def check_records(folder, run, step, fine_after):
    """Part 2c (j), part 12 (u): the records a resume from step needs in folder (ToolError): config.json, the training
    loss of every step from 1 to step, and the val rows of step that the loop wrote there (val_rows_needed)."""
    folder = Path(folder)
    losses = {r["step"] for r in _rows_or_tool_error(folder / "train_loss.jsonl")}
    missing = sorted(set(range(1, step + 1)) - losses)
    if missing or not (folder / "config.json").is_file():
        raise ToolError(f"the records in {folder} lack the training loss of steps {missing[:10]} (up to the state's"
                        f" step {step}) or config.json")
    main, extra = val_rows_needed(run, step, fine_after)
    rows = [r for r in _rows_or_tool_error(folder / "val.jsonl") if r["step"] == step]
    if main and not any("extra" not in r["kinds"] for r in rows):
        raise ToolError(f"the records in {folder} lack the val at the state's step {step}")
    for m, k in sorted(extra.items()):
        have = sum(1 for r in rows if r["kinds"] == ["extra"] and r["subset_m"] == m)
        if have < k:
            raise ToolError(f"the records in {folder} have {have} extra val rows of subset {m} at the state's step"
                            f" {step}, not {k}")


def _check_state_is_the_runs(state, run):
    meta = state["meta"]
    if meta["run_id"] != run["run_id"] or meta["settings_sha256"] != run_settings_sha256(run):
        raise ValueError(f"the resume state is run {meta['run_id']}'s with settings {meta['settings_sha256']}, not"
                         f" run {run['run_id']}'s with {run_settings_sha256(run)} (the list's first run)")


def _slot_index(records, slot, state):
    """The answer of 2026-12-24 to todo3.md 置き方の8: the slot's last row in the records' state_index.jsonl against
    the state's step and parts table. match, differs (with that row's step), no_row (none, or no file), or no_row with
    index_error when the file cannot be read. Recorded only: a resume never chooses by it."""
    try:
        rows = _rows_or_tool_error(Path(records) / "state_index.jsonl")
    except ToolError as e:
        return dict(index="no_row", index_error=str(e))
    mine = [r for r in rows if isinstance(r, dict) and r.get("slot") == slot]
    if not mine:
        return dict(index="no_row")
    last = mine[-1]
    if last.get("step") == state["meta"]["step"] and last.get("parts_sha256") == state["sha256"]:
        return dict(index="match")
    return dict(index="differs", index_step=last.get("step"))


def select_slot(run, out_dir, slots_dir):
    """Part 12 (t): every slot of slots_dir checked without changing a folder; the records are those prepare_resume
    would use (the local run folder when there is one, else slots_dir's parent). Returns (the chosen slot or None, the
    results in slot order, {slot: state} of the chosen one). ValueError when slots_dir's parent is not the run's
    folder."""
    slots_dir = Path(os.path.abspath(slots_dir))
    if slots_dir.parent.name != run["run_id"]:
        raise ValueError(f"--resume-from-slots {slots_dir}: its parent folder is {slots_dir.parent.name!r}, not the"
                         f" list's first run {run['run_id']!r}")
    local = Path(out_dir) / run["run_id"]
    records = local if local.is_dir() else slots_dir.parent
    results, states = [], {}
    for slot in SLOTS:
        path = slots_dir / f"state_{slot}.pt"
        if not path.is_file():
            continue
        res = dict(slot=slot, step=None, ok=False, reason=None, index="not_compared")
        state = None
        try:
            if path.stat().st_size == len(SLOT_BLANK) and path.read_bytes() == SLOT_BLANK:
                res["reason"] = SLOT_BLANK_REASON
            else:
                state = load_resume_state(path)
                res["step"] = state["meta"]["step"]
                res.update(_slot_index(records, slot, state))
                _check_state_is_the_runs(state, run)
                check_records(records, run, res["step"], state["stop"]["fine_after"])
                res["ok"] = True
                states[slot] = state
        except (ToolError, ValueError, OSError, KeyError, TypeError) as e:
            res["reason"] = f"{type(e).__name__}: {e}"
        del state  # a state that failed goes now; a usable one stays in states
        results.append(res)
    usable = [r for r in results if r["ok"]]
    chosen = None
    if usable:  # the larger step; a on a tie (a comes first, and max keeps the first of equals)
        chosen = max(usable, key=lambda r: r["step"])["slot"]
    for s in [s for s in states if s != chosen]:
        del states[s]
    line = dict(run_id=run["run_id"], dir=str(slots_dir), records=str(records), slots=results, chosen=chosen)
    print(f"exp07_resume_select: {json.dumps(line)}", flush=True)
    return chosen, results, states


def prepare_resume(run, out_dir, state_path, mirror_dir, process, *, state=None, extra=None):
    """Part 2c (j): loads and checks the state (tool_error), checks that it is the run's (ValueError), brings the
    records to the local run folder (from the state's run folder when there is no local one) and checks them
    (tool_error), sets the rows and checkpoints after the state's step aside on the mirror's side and then on the
    local side (one n for both: one more than the largest k of either side), and writes config.resume<n>.json.
    Part 12 (t): state, a state select_slot has loaded and checked already (not read again); extra, keys added to the
    resume record (slot, slots). Returns the state and the resume record."""
    state_path = Path(state_path)
    if state is None:
        if not state_path.is_file():
            raise ValueError(f"no resume state at {state_path}")
        state = load_resume_state(state_path)
    meta = state["meta"]
    _check_state_is_the_runs(state, run)
    step = meta["step"]
    local = Path(out_dir) / run["run_id"]
    source = state_path.parent.parent  # the state's run folder: <dir>/<run_id>/resume/state.pt
    mirror = Path(mirror_dir) / run["run_id"] if mirror_dir is not None else None
    n = 1 + max([0] + [k for d in (local, source, mirror) if d is not None for k in _resume_numbers(d)])
    if local.is_dir():
        records_from = dict(kind="local", path=str(local.resolve()))
    else:  # the answer of 2026-12-22: a new machine; the records come from the state's run folder
        kind = "mirror" if mirror is not None and source.resolve() == mirror.resolve() else "state_folder"
        records_from = dict(kind=kind, path=str(source.resolve()))
        try:
            local.mkdir(parents=True)
            for f in sorted(source.iterdir()):
                if f.is_file() and f.suffix not in (".pt", ".tmp"):
                    shutil.copyfile(f, local / f.name)
        except OSError as e:
            raise ToolError(f"the records of {source} could not be copied to {local}: {e!r}")
    check_records(local, run, step, state["stop"]["fine_after"])  # part 12 (u)
    if (local / f"config.resume{n}.json").exists():
        raise ToolError(f"{local / f'config.resume{n}.json'} exists already")
    set_aside = {}
    if mirror is not None and mirror.is_dir() and mirror.resolve() != local.resolve():
        try:  # the answer of 2026-12-22: before this run writes anything to the mirror
            set_aside["mirror"] = _set_aside(mirror, step, n, rewrite=False)
        except Exception as e:
            raise ToolError(f"the mirror's records in {mirror} could not be set aside: {e!r}")
    try:
        set_aside["local"] = _set_aside(local, step, n, rewrite=True)
    except Exception as e:
        raise ToolError(f"the records in {local} could not be set aside: {e!r}")
    record = dict(n=n, step=step, tokens=meta["tokens"], time=_utc_now(), state=str(state_path.resolve()),
                  state_sha256=state["sha256"], records_from=records_from, set_aside=set_aside, process=process)
    if extra:
        record.update(extra)
    config = json.loads((local / "config.json").read_text())
    (local / f"config.resume{n}.json").write_text(json.dumps(dict(config, resume=record), indent=1) + "\n")
    return state, record


########################################
#        Training and Validation       #
########################################

def train_one_run(model, run, out_dir, ctx, *, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS, on_start=None,
                  hook=None, resume=None):
    """exp07 (3): one run of the list, the body of #37's num_trials loop. ctx: device, compile, code, code_rec, env,
    process, on_nonfinite, cpu_model, spare, restore_check, resume_every, mirror_dir. seq_len and val_class_seqs are
    #37's unless a test makes them small; on_start(model, optimizers), if given, is called once the run's optimizers
    exist; hook(event, step), for the tests, after every step ("step") and after a checkpoint, before its resume state
    ("ckpt"). resume: prepare_resume's state and record, for a run that goes on from its resume state (the state is
    taken out of the dict, so its memory goes once it is copied).
    Returns the end record with the run's settings and folder."""
    global _logfile, _mirror
    device = ctx["device"]
    batch_size = run["batch_tokens"]
    train_mbs = run["microbatch_seqs"]  # exp07 (14)
    max_steps = run["max_steps"]  # exp07 (20)
    run_dir = Path(out_dir) / run["run_id"]
    if resume is None:
        run_dir.mkdir()
    _logfile = run_dir / "log.txt"
    t_start = time.time()
    t_run0 = time.perf_counter()  # part 3a (l): the run's start
    optimizers, initialized, ewa, mirror = None, False, None, None
    settings_sha = run_settings_sha256(run)
    if device.type == "cuda":  # part 3a (k)
        torch.cuda.reset_peak_memory_stats(device)
    try:  # part 3a (n)
        compiles_at_start, compiles_error = _compile_counts(), None
    except Exception as e:
        compiles_at_start, compiles_error = None, f"the counters could not be read at the run's start: {e!r}"
    training_time = 0  # part 3a (l): defined before anything can fail, for end.json
    first_step_s = first_step_since_process_start_s = None

    def mw(rel):
        """Part 2c (i): a local file is not written while its copy to the mirror waits or runs."""
        if mirror is not None:
            mirror.wait_for(rel)
    # exp07 (13, 15): the training loss of every step stays on the device until a write; timing records likewise
    pending, timings = [], []
    # part 2b (c, d, f)
    versions = version_names(run["ewa_taus"], run["ewa_radius"])
    version_of = {f"ewa{t!r}:{r}": (t, r) for t in run["ewa_taus"] for r in run["ewa_radius"]}
    stop_versions = versions if run["stop_versions"] is None else list(run["stop_versions"])
    target, margin = run["target_loss"], run["fine_margin"]
    common = run.get("common_step")  # part 14a (x): None for a run without the key

    def below(losses):
        """Part 14a (x): a stop version below target_loss in a val row's losses."""
        return any(losses.get(v, math.inf) < target for v in stop_versions)

    def flush():
        """Writes the pending rows; returns the first written step whose training loss is not finite, or None (part
        2a (b): the losses are checked here, so no synchronize is added to a step)."""
        bad = None
        if pending:
            sums = torch.stack([s for _, s, _ in pending]).cpu().tolist()
            mw("train_loss.jsonl")
            with open(run_dir / "train_loss.jsonl", "a") as f:
                for (k, _, eta), s in zip(pending, sums):
                    loss = s / batch_size
                    if bad is None and not math.isfinite(loss):
                        bad = k
                    f.write(json.dumps(dict(step=k, tokens=k * batch_size, train_loss=loss, lr_mult=eta)) + "\n")
            pending.clear()
        if timings:
            mw("timing.jsonl")
            with open(run_dir / "timing.jsonl", "a") as f:
                for rec in timings:
                    f.write(json.dumps(rec) + "\n")
            timings.clear()
        return bad

    status, error, steps_done, stop_reason = None, None, 0, None
    fine_after = -1 if run["fine_from_start"] else None  # part 2b (e): fine vals at the steps after this one
    crossed = False  # part 14a (x): a stop version below target_loss at a val up to common_step
    try:
        if ctx["mirror_dir"] is not None:  # part 2c (i)
            mirror = _mirror = Mirror(run_dir, Path(ctx["mirror_dir"]) / run["run_id"])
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
        init_sha = cpu_init_sha = None
        if resume is None:
            init_sha, cpu_init_sha = init_from_cpu(model, ctx["cpu_model"], run["seed"])  # part 2a (a)
            initialized = True
        optimizers = build_optimizers(model, hp, mu=run["mu"], polar=run["polar"], fused=device.type == "cuda",
                                      compile_update=ctx["compile"], polar_impl=run.get("polar_impl"))
        muonh_ids = {id(p) for p in optimizers[1].param_groups[0]["params"]}
        muonh_named = [(name, p) for name, p in model.named_parameters() if id(p) in muonh_ids]
        params = [p for _, p in model.named_parameters()]
        is_muonh = [id(p) in muonh_ids for p in params]
        start_step = start_position = 0
        if resume is not None:  # part 2c (j): the run as its resume state has it
            state = resume.pop("state")
            if state["meta"]["data_position"] != state["meta"]["step"] * batch_size:
                raise ToolError(f"the resume state's data position {state['meta']['data_position']} is not step"
                                f" {state['meta']['step']} x {batch_size}")
            with torch.no_grad():
                for name, p in model.named_parameters():
                    p.copy_(state["params"][name])
            initialized = True
            optimizers[0].load_state_dict(state["optim_adamw"])
            optimizers[1].load_state_dict(state["optim_muonh"])
            if state["ewa"] is not None:
                ewa = EWACopies(params, run["ewa_taus"], is_muonh)
                with torch.no_grad():
                    for tau in ewa.taus:
                        for c, saved in zip(ewa.copies[tau], state["ewa"][repr(tau)], strict=True):
                            c.copy_(saved)
            torch.set_rng_state(state["rng"]["cpu"])
            if torch.cuda.is_available() and state["rng"]["cuda"]:
                torch.cuda.set_rng_state_all(state["rng"]["cuda"])
            start_step, start_position = state["meta"]["step"], state["meta"]["data_position"]
            steps_done = start_step
            fine_after = state["stop"]["fine_after"]
        # part 14a (x): the resumed run's from its kept rows (prepare_resume keeps those up to the state's step)
        if common is not None and resume is not None:
            crossed = any(below({v: x["loss"] for v, x in r["versions"].items() if x is not None})
                          for r in _rows_or_tool_error(run_dir / "val.jsonl")
                          if "extra" not in r["kinds"] and r["step"] <= min(start_step, common))

        train_loader = TokenStream(files, batch_size, seq_len, device, start=start_position)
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
                      stop_at_target=run["stop_at_target"], stop_versions=stop_versions, max_steps=max_steps,
                      **({} if common is None else dict(common_step=common))),  # part 14a (x)
            train_log_every=TRAIN_LOG_EVERY, init_params_sha256=init_sha, cpu_init_params_sha256=cpu_init_sha,
            on_nonfinite=ctx["on_nonfinite"], resume_every=ctx["resume_every"], settings_sha256=settings_sha,
            deterministic=dict(enabled=torch.are_deterministic_algorithms_enabled(),
                               cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
            float32=fp32, env=ctx["env"], code=ctx["code_rec"], started_at=_utc_now())
        if resume is None:
            mw("config.json")
            (run_dir / "config.json").write_text(json.dumps(config, indent=1) + "\n")
            print0(f"exp07_run: {run['run_id']} init_params_sha256:{init_sha}", console=True)
            if init_sha != cpu_init_sha:  # part 2a (a)
                raise ToolError(f"the initial parameters' SHA-256 {init_sha} differs from the CPU model's"
                                f" {cpu_init_sha}")
        else:  # config.json is the first start's; config.resume<n>.json has this start
            print0(f"exp07_resume: {run['run_id']} from step {start_step} (n {resume['record']['n']}, state"
                   f" {resume['record']['state']}, records from {resume['record']['records_from']['kind']}"
                   + ("" if resume["record"].get("slot") is None else f", slot {resume['record']['slot']}") + ")",
                   console=True)
            if mirror is not None:  # the records cut back to the state's step, before the mirror can lack them long
                mirror.submit_records(start_step)
        config_sha = sha256_file(run_dir / "config.json")
        if on_start is not None:
            on_start(model, optimizers)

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
            mw("val.jsonl")
            with open(run_dir / "val.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            bad = [v for v, x in row["versions"].items() if x is not None and not math.isfinite(x["loss"])]
            if bad:  # part 2a (b)
                raise NonFinite(f"val loss of {bad} at step {row['step']} is not finite")

        def write_ckpt(step):
            """Part 2c (h): the checkpoint of step, its ckpt_index row, and its copy and the records' to the mirror."""
            t = time.perf_counter()
            rel = f"ckpt/{ckpt_name(step)}"
            path = run_dir / rel
            path.parent.mkdir(exist_ok=True)
            mw(rel)
            obj = dict(params={name: p.detach().cpu() for name, p in model.named_parameters()})
            if run["mu"] > 0:  # before the first step MuonH has no buffer yet: zeros, as for the dumps
                obj["momentum"] = {name: (optimizers[1].state[p]["momentum"].detach().cpu() if optimizers[1].state[p]
                                          else torch.zeros_like(p, device="cpu")) for name, p in muonh_named}
            aux = optimizers[0].param_groups
            obj["meta"] = dict(
                run_id=run["run_id"], step=step, tokens=step * batch_size, batch_tokens=batch_size, seed=run["seed"],
                polar=run["polar"], mu=run["mu"], matrix_lr=optimizers[1].param_groups[0]["lr"],
                aux_lr=dict(embed=aux[0]["lr"], head=aux[1]["lr"], scalar=aux[2]["lr"]),
                lr_mult=lr_multiplier(step - 1, W) if step > 0 else None, kappa=hp["kappa"],
                momentum_unit="the gradient of the sum (not the mean) of the batch's token losses",
                config_sha256=config_sha, code_sha256=ctx["code_rec"]["sha256"])
            tmp = path.with_name(path.name + ".tmp")
            torch.save(obj, tmp)
            os.replace(tmp, path)
            row = dict(step=step, tokens=step * batch_size, file=rel, size=path.stat().st_size,
                       sha256=sha256_file(path), seconds=time.perf_counter() - t)
            mw("ckpt_index.jsonl")
            with open(run_dir / "ckpt_index.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            if mirror is not None:  # the answer of 2026-12-22: the checkpoint, the records, then the resume state
                mirror.submit(rel, step)
                mirror.submit_records(step)

        def write_state(step, slot=None, trigger=None):
            """Part 2c (h): the resume state after step (the training losses up to it are written). Part 12 (s): with
            a slot, to resume/state_<slot>.pt, its row with slot and trigger, its copy to the mirror's own path."""
            t = time.perf_counter()
            rel = "resume/state.pt" if slot is None else slot_rel(slot)
            path = run_dir / rel
            path.parent.mkdir(exist_ok=True)
            mw(rel)
            state = dict(
                meta=dict(format=RESUME_FORMAT, run_id=run["run_id"], step=step, tokens=step * batch_size,
                          settings_sha256=settings_sha, data_position=train_loader.position, written_at=_utc_now()),
                params={name: p.detach().cpu() for name, p in model.named_parameters()},
                ewa=None if ewa is None else {repr(tau): [c.cpu() for c in ewa.copies[tau]] for tau in ewa.taus},
                optim_adamw=_to_cpu(optimizers[0].state_dict()), optim_muonh=_to_cpu(optimizers[1].state_dict()),
                rng=dict(cpu=torch.get_rng_state(),
                         cuda=list(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else []),
                stop=dict(fine_after=fine_after, training_time=training_time, last_val_step=last_val_step))
            state["sha256"] = {part: part_sha256(state[part]) for part in STATE_PARTS}
            tmp = path.with_name(path.name + ".tmp")
            torch.save(state, tmp)
            os.replace(tmp, path)
            seconds = time.perf_counter() - t
            print0(f"resume_state: step {step}" + ("" if slot is None else f" slot {slot} trigger {trigger}")
                   + f" bytes {path.stat().st_size} seconds {seconds:.3f}", console=True)
            t_sha = time.perf_counter()
            whole = sha256_file(path)
            row = dict(step=step, tokens=step * batch_size, file=rel, bytes=path.stat().st_size, seconds=seconds,
                       sha256=whole, sha256_seconds=time.perf_counter() - t_sha, parts_sha256=state["sha256"])
            if slot is not None:
                row.update(slot=slot, trigger=trigger)
            del state
            mw("state_index.jsonl")  # part 3a (m)
            with open(run_dir / "state_index.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            if mirror is not None:  # a record, so before the state (the answer of 2026-12-22 on the order)
                mirror.submit("state_index.jsonl", step)
                mirror.submit(rel, step, inplace=slot is not None)

        def write_slot_state(step, slot, trigger):
            """Part 12 (s), the request's sec. 2.4: the losses up to step written (a non-finite one stops the run
            before the state), the records to the mirror, then the state and its copies. Without a checkpoint the
            mirror would lack config.json and the losses up to the state's step, and a new machine could not resume."""
            bad = flush()
            if bad is not None:
                raise NonFinite(f"training loss at step {bad} is not finite")
            if mirror is not None:
                mirror.submit_records(step)
            write_state(step, slot=slot, trigger=trigger)

        # start the clock
        training_time = 0
        last_val_step = 0
        if resume is not None:
            training_time, last_val_step = state["stop"]["training_time"], state["stop"]["last_val_step"]
            del state  # the run's own tensors hold its values now
        # part 12 (s): the slots' triggers, and the slot of the next state (after a resume from the slots, the other)
        state_minutes, state_steps = ctx.get("state_every_minutes"), set(ctx.get("state_at_steps") or ())
        states_on = state_minutes is not None or bool(state_steps)
        resumed_slot = None if resume is None else resume["record"].get("slot")
        next_slot = "a" if resumed_slot is None else _other_slot(resumed_slot)
        state_ref = None  # _state_clock() at the loop's first pass, then when the last state was written
        if _dist():
            dist.barrier()
        t0 = time.perf_counter()
        for step in range(start_step, max_steps + 1):
            if mirror is not None and mirror.error is not None:  # part 2c (i)
                raise ToolError(f"mirror: {mirror.error}")
            if step == W and ewa is None:
                ewa = EWACopies(params, run["ewa_taus"], is_muonh)  # part 2b (d): the weights after W steps

            # --------------- VALIDATION SECTION -----------------
            kinds = {"initial"} if step == 0 else set()
            if step in coarse_set:
                kinds.add("coarse")
            if step in fine_set and fine_after is not None and step > fine_after:
                kinds.add("fine")
            if step in ckpt_set:
                kinds.add("ckpt")
            if common is not None and step == common:  # part 14a (x): a val and a checkpoint at C, always
                kinds.update(("common", "ckpt"))
            extras = extra_at.get(step, [])
            clock_stopped = False
            if resume is not None and step == start_step:
                pass  # part 2c (j): the state's step had its vals, checkpoint and state before the state was written
            elif kinds or step == max_steps or extras:
                # stop the clock
                if _dist():
                    dist.barrier()
                time_since_last_val = time.perf_counter() - t0
                step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
                last_val_step = step
                training_time += time_since_last_val
                clock_stopped = True
                if kinds or step == max_steps:
                    row = measure(step, run["val_subset_m"], versions)
                    row["train_time_s"] = training_time  # part 3a (l)
                    losses = {v: x["loss"] for v, x in row["versions"].items() if x is not None}
                    if common is not None and step <= common and below(losses):  # part 14a (x)
                        crossed = True
                    # part 2b (f): the target first, so both at one step is target_reached
                    if run["stop_at_target"] and any(losses.get(v, math.inf) < target for v in stop_versions):
                        stop_reason = "target_reached"
                    elif common is not None and step == common and crossed:  # part 14a (x): S is known by C
                        stop_reason = "common_step"
                    elif common is not None and step > common and below(losses):  # part 14a (x): extended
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
                    row["train_time_s"] = training_time
                    write_row(row)
                if "ckpt" in kinds:  # part 2c (h)
                    bad = flush()
                    if bad is not None:
                        raise NonFinite(f"training loss at step {bad} is not finite")
                    write_ckpt(step)
                    if hook is not None:
                        hook("ckpt", step)
                    # none after the last step: the run has ended, and a resume from it would train past its end
                    if ctx["resume_every"] == "ckpt" and stop_reason is None:
                        write_state(step)
            # part 12 (s): judged after the val section; not after the last step, nor at the loop's first pass (step 0
            # or the resumed step), which only starts the minutes' clock
            if states_on and stop_reason is None:
                if step == start_step:
                    state_ref = _state_clock()
                else:
                    trigger = []
                    if state_minutes is not None and _state_clock() - state_ref >= 60 * state_minutes:
                        trigger.append("minutes")
                    if step in state_steps:
                        trigger.append("steps")
                    if trigger:
                        if not clock_stopped:  # a step with no val: the clock stops here for the state alone
                            if _dist():
                                dist.barrier()
                            training_time += time.perf_counter() - t0
                            last_val_step = step  # so the next val's step_avg counts from here, as after a resume
                            clock_stopped = True
                        write_slot_state(step, next_slot, trigger[0] if len(trigger) == 1 else trigger)
                        state_ref = _state_clock()  # written locally and its copies asked for
                        next_slot = _other_slot(next_slot)
                        if hook is not None:  # tests only, in the stopped clock
                            hook("state", step)
            if clock_stopped:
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
                dump_rel = f"dump_step{step + 1}.pt"
                mw(dump_rel)
                torch.save(dict(
                    step=step + 1, batch_start_token=step * batch_size, batch_tokens=batch_size, mu=run["mu"],
                    polar=run["polar"], names=[name for name, _ in muonh_named],
                    W_prev={name: before[name][0].cpu() for name, _ in muonh_named},
                    M_prev={name: before[name][1].cpu() for name, _ in muonh_named},
                    G_raw={name: before[name][2].cpu() for name, _ in muonh_named},
                    C={name: p.grad.detach().cpu() for name, p in muonh_named},
                    M={name: optimizers[1].state[p]["momentum"].cpu() for name, p in muonh_named},
                    **({"polar_impl": run["polar_impl"]} if "polar_impl" in run else {})),  # part 10 (q)
                    run_dir / dump_rel)
                del before
                if mirror is not None:  # part 3a (o): a later session may read it from the mirror
                    mirror.submit(dump_rel, step + 1)
            model.zero_grad(set_to_none=True)
            steps_done = step + 1
            if first_step_s is None:  # part 3a (l): the run's first step in this process, compile included
                _sync(device)
                now = time.perf_counter()
                first_step_s = now - t_run0
                if _process_t0 is not None:
                    first_step_since_process_start_s = now - _process_t0
            pending.append((step + 1, train_loss, eta))
            if run["timing"]:
                timings.append(dict(step=step + 1, step_s=marks[5] - marks[0], data_s=marks[1] - marks[0],
                                    fwd_bwd_s=marks[2] - marks[1], adamw_s=marks[3] - marks[2],
                                    muonh_s=marks[4] - marks[3], ewa_s=marks[5] - marks[4]))
            if len(pending) >= TRAIN_LOG_EVERY:
                bad = flush()
                if bad is not None:  # part 2a (b)
                    raise NonFinite(f"training loss at step {bad} is not finite")
            if hook is not None:
                hook("step", steps_done)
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
        if resume is not None:
            end["resume"] = dict(n=resume["record"]["n"], step=resume["record"]["step"])
        if common is not None:  # part 14a (x)
            end["common"] = dict(step=common, reached=steps_done >= common,
                                 crossed_by_common_step=crossed if steps_done >= common else None,
                                 extended=steps_done > common)
        end["train_time_s"] = float(training_time)  # part 3a (l): up to the run's last val
        end["first_step_s"] = first_step_s
        end["first_step_since_process_start_s"] = first_step_since_process_start_s
        end["max_memory_allocated"] = end["max_memory_reserved"] = None  # part 3a (k)
        if device.type == "cuda":
            try:
                end["max_memory_allocated"] = int(torch.cuda.max_memory_allocated(device))
                end["max_memory_reserved"] = int(torch.cuda.max_memory_reserved(device))
            except Exception as e:
                end["memory_error"] = repr(e)
        end["compiles"] = end["compile_counts"] = None  # part 3a (n)
        if compiles_at_start is not None:
            try:
                at_end = _compile_counts()
                end["compile_counts"] = {k: at_end[k] - compiles_at_start[k] for k in at_end}
                end["compiles"] = end["compile_counts"]["frames_ok"]
            except Exception as e:
                compiles_error = f"the counters could not be read at the run's end: {e!r}"
        if compiles_error is not None:
            end["compiles_error"] = compiles_error
        if mirror is not None:  # part 2c (i): the copies asked for during the run
            mirror.drain()
            if mirror.error is not None:
                end["mirror_error"] = mirror.error
                if status == "complete":
                    status, end["stop_reason"], end["error"] = "tool_error", None, f"mirror: {mirror.error}"
                    end["status"] = status
        end.update(ended_at=_utc_now(), wall_s=time.time() - t_start)
        mw("end.json")
        (run_dir / "end.json").write_text(json.dumps(end, indent=1) + "\n")
        print0(f"exp07_end: {json.dumps(dict((k, v) for k, v in end.items() if k != 'error'))}", console=True)
        if mirror is not None:  # the records at the run's end; a failed copy here makes a complete run tool_error
            if mirror.error is None:
                mirror.submit_records(steps_done)
            mirror.drain()
            mirror.close()
            _mirror = None
            if mirror.error is not None and "mirror_error" not in end:
                end["mirror_error"] = mirror.error
                if status == "complete":
                    status, end["stop_reason"], end["error"] = "tool_error", None, f"mirror: {mirror.error}"
                    end["status"] = status
                (run_dir / "end.json").write_text(json.dumps(end, indent=1) + "\n")
                print0(f"exp07_end_mirror_error: {mirror.error} (end.json rewritten; status {status})",
                       console=True)
        if status == "complete":  # part 12 (v): only now, so a run cut off before here keeps a usable slot
            try:
                blank = blank_slots(run_dir, None if ctx["mirror_dir"] is None
                                    else Path(ctx["mirror_dir"]) / run["run_id"], steps_done)
            except Exception as e:
                blank = dict(error=repr(e))
            if blank is not None:
                print0(f"exp07_slot_blank: {json.dumps(blank)}", console=True)
        _logfile = _mirror = None
    return dict(end, run=run, run_dir=run_dir)


class RunResults(list):
    """The end records of a process's runs, in order. stopped: the end that stopped the process (None if every run
    ran; "invalid_next_run" when a planner's run failed its prechecks, with error); exit_code: the process's exit code
    (part 2a (b))."""
    stopped = None
    exit_code = 0
    error = None


def check_next_run(run, first, used_ids, out_dir, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS,
                   state_at_steps=None):
    """Part 2b (g): a planner's run gets part 1's prechecks: the first run's batch and microbatch, a run_id not used
    in the process, and precheck's folder and data checks (part 12 (s): and the state steps below its max_steps)."""
    for key in ("batch_tokens", "microbatch_seqs"):
        if run[key] != first[key]:
            raise ValueError(f"run {run['run_id']}: {key} {run[key]} is not the process's {first[key]}")
    if run["run_id"] in used_ids:
        raise ValueError(f"run_id {run['run_id']} was used in this process")
    precheck([run], out_dir, seq_len, val_class_seqs, state_at_steps=state_at_steps)


def check_state_options(resume_every, resume_from, state_every_minutes, state_at_steps, resume_from_slots):
    """Part 12 (s, t), the request's sec. 2.1: the values and the combinations of the state options (ValueError)."""
    if state_every_minutes is not None and not (_is_number(state_every_minutes) and state_every_minutes > 0):
        raise ValueError(f"--state-every-minutes {state_every_minutes!r} is not a positive number")
    if state_at_steps is not None:
        steps = list(state_at_steps)
        if not (steps and all(_is_int(s) and s > 0 for s in steps) and all(a < b for a, b in zip(steps, steps[1:]))):
            raise ValueError(f"--state-at-steps {state_at_steps!r} is not a strictly increasing list of positive"
                             " integers")
    states = state_every_minutes is not None or state_at_steps is not None
    if states and resume_every != "none":
        raise ValueError("--state-every-minutes and --state-at-steps need --resume-every none (the resume states after"
                         " the checkpoints, resume/state.pt, are not mixed with the slots)")
    if resume_from is not None and resume_from_slots is not None:
        raise ValueError("--resume-from and --resume-from-slots cannot be used together")
    if resume_from is not None and states:
        raise ValueError("--resume-from cannot be used with --state-every-minutes or --state-at-steps")


def run_all(runs, out_dir, *, device, compile_on, process, code, on_nonfinite, resume_every, mirror_dir=None,
            resume_from=None, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS, on_start=None, next_run=None,
            restore_check="first", hook=None, state_every_minutes=None, state_at_steps=None, resume_from_slots=None):
    """exp07 (3): the process's runs one after another on one compiled model. Part 2a (b): a run that ends as complete
    lets the next one start, and so does nonfinite when on_nonfinite is "next_run"; any other end stops the process
    after the run's records are written. Part 2b (g): after the list, next_run(done), if given, gives the next run
    (None: no more), done being the process's end records so far (each with its run's settings, status,
    stop_reason and S). restore_check: "first" (each run's first version load) or "always" (the tests). Part 2c:
    resume_every "ckpt" or "none"; mirror_dir, the mirror's folder (None: no mirror); resume_from, a resume state of
    the list's first run, which then goes on from it (a state that is not its run's stops the process before any run
    with exit code 2, a state whose parts fail their SHA-256 with 6, as tool_error); hook goes to train_one_run.
    Part 12: state_every_minutes and state_at_steps, the slots' triggers (None: no slot is written); resume_from_slots,
    the list's first run's resume/ folder whose usable slot of the larger step it goes on from (none usable: the
    process stops with exit code 2 as no_usable_slot, nothing changed)."""
    if on_nonfinite not in ("stop_process", "next_run"):
        raise ValueError(f"on_nonfinite {on_nonfinite!r} is not stop_process or next_run")
    if resume_every not in ("ckpt", "none"):
        raise ValueError(f"resume_every {resume_every!r} is not ckpt or none")
    if restore_check not in ("first", "always"):
        raise ValueError(f"restore_check {restore_check!r} is not first or always")
    check_state_options(resume_every, resume_from, state_every_minutes, state_at_steps, resume_from_slots)
    runs = list(runs)
    if not runs and next_run is None:
        raise ValueError("no run")
    resuming = resume_from is not None or resume_from_slots is not None
    if resuming and not runs:
        raise ValueError("a resume needs its run as the list's first")
    if runs:
        precheck(runs, out_dir, seq_len, val_class_seqs, resume_run_id=runs[0]["run_id"] if resuming else None,
                 state_at_steps=state_at_steps)
    check_float32_precision()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ctx = dict(device=device, compile=compile_on, code=code, code_rec=code_record(), env=env_record(device),
               process=process, on_nonfinite=on_nonfinite, restore_check=restore_check, resume_every=resume_every,
               mirror_dir=None if mirror_dir is None else str(mirror_dir), state_every_minutes=state_every_minutes,
               state_at_steps=None if state_at_steps is None else list(state_at_steps))
    results = RunResults()
    resume = None
    if resuming:  # part 2c (j); part 12 (t)
        try:
            state, extra, state_path = None, None, resume_from
            if resume_from_slots is not None:
                chosen, slots, states = select_slot(runs[0], out_dir, resume_from_slots)
                if chosen is None:
                    why = "; ".join(f"{s['slot']}: {s['reason']}" for s in slots) or "there is none"
                    results.stopped, results.exit_code = "no_usable_slot", 2
                    results.error = f"no slot of {resume_from_slots} can be resumed: {why}"
                    return results
                state, extra = states.pop(chosen), dict(slot=chosen, slots=slots)
                state_path = Path(os.path.abspath(resume_from_slots)) / f"state_{chosen}.pt"
                del states
            state, record = prepare_resume(runs[0], out_dir, state_path, mirror_dir,
                                           dict(process, code=ctx["code_rec"], env=ctx["env"]), state=state,
                                           extra=extra)
            resume = dict(state=state, record=record)
            del state
        except ValueError as e:
            results.stopped, results.exit_code, results.error = "invalid_resume", 2, str(e)
            return results
        except ToolError as e:
            results.stopped, results.exit_code, results.error = "tool_error", EXIT_CODES["tool_error"], str(e)
            return results
    model = build_model(device, compile_on)
    # part 2a (a): the CPU model whose init is copied into the training model; never compiled or trained
    ctx["cpu_model"] = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM)
    # part 2b (d): the one spare buffer of the raw weights while a version is loaded
    ctx["spare"] = [torch.empty_like(p) for p in model.parameters()]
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
                check_next_run(run, first or run, used, out_dir, seq_len, val_class_seqs,
                               state_at_steps=state_at_steps)
            except ValueError as e:
                results.stopped, results.exit_code, results.error = "invalid_next_run", 2, str(e)
                break
            first = first or run
            used.add(run["run_id"])
        else:
            break
        end = train_one_run(model, run, out_dir, ctx, seq_len=seq_len, val_class_seqs=val_class_seqs,
                            on_start=on_start, hook=hook, resume=resume)
        resume = None
        results.append(end)
        if end["status"] == "complete" or (end["status"] == "nonfinite" and on_nonfinite == "next_run"):
            continue
        results.stopped, results.exit_code = end["status"], EXIT_CODES[end["status"]]
        break
    return results


def main(argv=None, *, on_start=None, seq_len=SEQ_LEN, val_class_seqs=VAL_CLASS_SEQS, restore_check="first",
         hook=None, next_run=None):
    """The command line. on_start, seq_len, val_class_seqs, restore_check and hook are for the tests only (CPU steps
    at #37's seq_len take about 46 s); the command line has no way to set them, so a real run always has #37's.
    next_run (part 3a (p)): run_all's planner, given from Python only (exp07_group.py); with it, --runs may be []."""
    global _process_t0
    _process_t0 = time.perf_counter()
    try:
        return _main(argv, on_start=on_start, seq_len=seq_len, val_class_seqs=val_class_seqs,
                     restore_check=restore_check, hook=hook, next_run=next_run)
    finally:
        _process_t0 = None  # a later run_all in the same process (the tests) did not start from a main


def _positive_minutes(text):
    """Part 12 (s): --state-every-minutes, a positive finite number."""
    try:
        x = float(text)
    except ValueError:
        x = math.nan
    if not (math.isfinite(x) and x > 0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number of minutes")
    return x


def _step_list(text):
    """Part 12 (s): --state-at-steps S1,S2,..., positive integers in strictly increasing order."""
    parts = text.split(",")
    if not all(re.fullmatch(r"[0-9]+", p) for p in parts):
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of integers joined by commas")
    steps = [int(p) for p in parts]
    if not (all(s > 0 for s in steps) and all(a < b for a, b in zip(steps, steps[1:]))):
        raise argparse.ArgumentTypeError(f"{text!r} is not a strictly increasing list of positive integers")
    return steps


def build_parser():
    ap = argparse.ArgumentParser(description="exp07 part 1: MuonH runs from #37 (one process, one GPU).")
    ap.add_argument("--runs", required=True, help="JSON file: a list of runs, or one run (keys: see RUN_KEYS)")
    ap.add_argument("--out-dir", required=True, help="the runs' folders are made in it")
    ap.add_argument("--no-compile", action="store_true", help="exp07 (22): no compile, for the tests")
    ap.add_argument("--on-nonfinite", required=True, choices=("stop_process", "next_run"),
                    help="part 2a (b): after a run that ends as nonfinite, stop the process or start the next run")
    ap.add_argument("--resume-every", required=True, choices=("ckpt", "none"),
                    help="part 2c (h): a resume state after every checkpoint but the last, or none")
    ap.add_argument("--mirror-dir", default=None, help="part 2c (i): the mirror's folder (omitted: no mirror)")
    ap.add_argument("--resume-from", default=None,
                    help="part 2c (j): a resume state (local or the mirror's) of the list's first run")
    ap.add_argument("--deterministic", action="store_true",
                    help="part 2c (j): CUBLAS_WORKSPACE_CONFIG=:4096:8 and deterministic algorithms")
    ap.add_argument("--state-every-minutes", type=_positive_minutes, default=None, metavar="M",
                    help="part 12 (s): a resume slot after the first step at which M minutes of wall clock have passed"
                         " since the loop's first pass or the last state (needs --resume-every none)")
    ap.add_argument("--state-at-steps", type=_step_list, default=None, metavar="S1,S2,...",
                    help="part 12 (s): a resume slot after each of these steps, each below every run's max_steps"
                         " (needs --resume-every none)")
    ap.add_argument("--resume-from-slots", default=None, metavar="DIR",
                    help="part 12 (t): the resume/ folder (local or the mirror's) of the list's first run, whose usable"
                         " slot of the larger step is resumed")
    return ap


def parse_args(argv):
    """The command line and part 12's combinations of the state options (the request's sec. 2.1): ap.error, exit
    code 2. Returns the parser and the arguments."""
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        check_state_options(args.resume_every, args.resume_from, args.state_every_minutes, args.state_at_steps,
                            args.resume_from_slots)
    except ValueError as e:
        ap.error(str(e))
    return ap, args


def _main(argv, *, on_start, seq_len, val_class_seqs, restore_check, hook, next_run):
    ap, args = parse_args(argv)
    if args.deterministic:  # before any CUDA use
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    with open(__file__) as f:
        code = f.read() # read the code of this file ASAP, for logging
    resuming = args.resume_from is not None or args.resume_from_slots is not None
    try:
        runs = load_runs(args.runs, seq_len, val_class_seqs, allow_empty=next_run is not None)
        if resuming and not runs:
            raise ValueError(f"{'--resume-from' if args.resume_from is not None else '--resume-from-slots'} needs its"
                             " run as the first of --runs")
        if runs:
            precheck(runs, args.out_dir, seq_len, val_class_seqs,
                     resume_run_id=runs[0]["run_id"] if resuming else None, state_at_steps=args.state_at_steps)
        check_float32_precision()
    except (ValueError, RuntimeError, OSError) as e:
        ap.error(str(e))
    process = dict(argv=list(sys.argv if argv is None else argv), runs_file=str(Path(args.runs).resolve()),
                   runs_sha256=hashlib.sha256(Path(args.runs).read_bytes()).hexdigest(),
                   out_dir=str(Path(args.out_dir).resolve()), compile=not args.no_compile,
                   on_nonfinite=args.on_nonfinite, resume_every=args.resume_every, mirror_dir=args.mirror_dir,
                   resume_from=args.resume_from, deterministic=args.deterministic, next_run=next_run is not None,
                   # part 12: null when not given
                   state_every_minutes=args.state_every_minutes, state_at_steps=args.state_at_steps,
                   resume_from_slots=args.resume_from_slots)
    device = setup_device()
    try:
        results = run_all(runs, args.out_dir, device=device, compile_on=not args.no_compile, process=process,
                          code=code, on_nonfinite=args.on_nonfinite, resume_every=args.resume_every,
                          mirror_dir=args.mirror_dir, resume_from=args.resume_from, seq_len=seq_len,
                          val_class_seqs=val_class_seqs, on_start=on_start, restore_check=restore_check, hook=hook,
                          next_run=next_run, state_every_minutes=args.state_every_minutes,
                          state_at_steps=args.state_at_steps, resume_from_slots=args.resume_from_slots)
    finally:
        if _dist():
            dist.destroy_process_group()
    if results.stopped is not None:  # part 2a (b)
        if results.error is not None:  # a planner's run, a resume state or the slots that failed (part 2b, c, 12)
            print(f"exp07: {results.stopped}: {results.error}; the process stops", file=sys.stderr)
        else:
            end = results[-1]
            print(f"exp07: run {end['run_id']} ended as {end['status']}; the process stops", file=sys.stderr)
            if end["error"]:
                print(end["error"], file=sys.stderr)
        sys.exit(results.exit_code)
    return results


if __name__ == "__main__":
    main()
