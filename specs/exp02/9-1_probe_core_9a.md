# spec 9-1 — Track B T1: one-step probes from a fixed checkpoint state (protocol sec. 9A), local progress D(B), and the cost and variance measurement

Status: **decided** (2026-10-22). Drafted by Claude in the chat; an independent reviewer (agentId
`a79337c1dfbd49c98`) checked v1 (must-fix 4, should-fix 10, notes), v2 (must-fix 2, should-fix 9, notes) and v3
(no must-fix; 2 should-fix and notes); every finding is applied (sec. 10-12). The user decided sec. 8 Q1-Q6 at
19:57-19:59 EDT, all as Claude recommended (sec. 8). Track B is split into three specs (user, 2026-10-22 19:15 EDT):
**T1** (this spec: the common parts, sec. 9A and the cost measurement), T2 (sec. 9B and the sec. 10 interventions),
T3 (sec. 9C branches). Also decided at 19:15 EDT: the code is checked and its cost measured on **pilot
checkpoints**; the code is written **before the H2 wording** is settled (D-infinity, R(B) and local B90 are measured
from the start, so that either wording can be tested). The sec. 9 / 10 pre-registration (the scored checkpoints,
the B grid, the probe counts, the criteria per hypothesis) is a separate document; it waits for P6 (decision list
E8-E10) and for H2. `scripts/` and `third_party/` are not changed (equal to `f54abb7`).

Labels (CLAUDE.md sec. 4.3, and 【推測】 as in the README): 【決定】, 【pilotで確定】 (fixed from the measurement of sec. 6), 【提案】,
【未確認】, 【推測】. Sec. 2-7 are 【決定】 with this spec, except the values marked 【pilotで確定】, 【未確認】 or 【推測】.

## 0. Purpose and scope
- Purpose (protocol sec. 9A, 2.1, 12.1, 14): from one saved state of a real training run, change only the
  current-gradient batch B, make one native step from the same incoming state each time, and measure the local
  progress of that step: D(B), D-infinity, R(B) = D(B) / D-infinity, local B90 with its bracket and outcome class
  (protocol sec. 2.1).
- The protocol asks for a cost estimate on 1-2 pre-specified attention and MLP matrices and a whole-model actual-loss
  probe before every layer and condition is measured (sec. 9, first paragraph). The measurement of sec. 6 is that
  estimate; its numbers set the counts of the pre-registration 【pilotで確定】.
- In scope: loading a `train.py` checkpoint of any of the four methods; the per-probe state load; the probe data; the
  native one-step probe; the actual-loss progress; the quadratic-model quantities; D-infinity, R(B), local B90; the
  validity checks; the outputs, the ledger and W&B; the cost and variance job on pilot checkpoints; the analysis on
  the Mac; tests.
- Not in scope: hypothesis criteria and scored runs (pre-registration); rebuilt states and interventions (T2);
  branches (T3); Hyperball (sec. 11); any change to `train.py` or to the optimizers.

## 1. Facts (read at `b442611`; the implementation plan checks each against the files)
| F | Fact | Source |
|---|---|---|
| F1 | A checkpoint holds `model`, `optimizer` (CompositeOptimizer layout for klsoap, global parameter indices), `step`, `cursor`, `tokens_seen`, `rng` and `args` | `scripts/train.py` 881-903, 277-319 |
| F2 | Resume: `model.load_state_dict`, `opt.load_state_dict`, then step, tokens_seen, cursor, RNG | train.py 1136-1140 |
| F3 | Routing: AdamW (decay on dim >= 2), SOAP (all), Muon (blocks 2-D) + aux AdamW (others, LR x `aux_lr_ratio` 0.015), KL-SOAP on blocks 2-D + SOAP on embedding and norms | train.py 347-401, 321-333 |
| F4 | `base_lrs` are taken from the freshly built optimizer (line 1123) before the load (1138); torch's `load_state_dict` restores each group's saved `lr` (= base x the multiplier of the last update u); before each update u + 1 every group gets `lr = base x lr_multiplier(u + 1, W, S, K, m)` with S, K of the run's own B | train.py 1123, 1136-1140, 1284-1286, 438-445 |
| F5 | Gradient: `accum = global_batch // micro_batch` micro-batches, loss / accum, bf16 autocast, the forward compiled when `--compile` (default on with CUDA, 1075-1076); then `clip_grad_norm_(..., clip_norm)` (returns the pre-clip norm; scales `p.grad` in place), then `opt.step()` once; TF32 on unless `--deterministic` | train.py 1075-1082, 1141-1143, 1287-1301 |
| F6 | SOAP step: update 1 only initializes; m, v updated in the current basis; direction `project_back(m / (sqrt(v) + eps))` with bias correction; `p.add_(d, alpha=-step_size)`; decay on the updated p; then `update_preconditioner`, which **replaces** `state["exp_avg"]` (every step) and `Q`, `exp_avg_sq` (at a refresh) with new tensors; `state["step"]` is a Python int | `third_party/soap.py` 109-212, 268-308, 425-430 |
| F7 | KL-SOAP step: update 1 only initializes; direction from `klsoap_update`, then `update_preconditioner` (replaces `eigen_sqrt_inv[idx]` every step, `Q` and `exp_avg` at a refresh), then `p.add_(-lr d)`, then decay on the updated p; no bias correction; `state["step"]` is a Python int | `third_party/kl_opt.py` 117-121, 226-244, 248-304, 325-337; train.py 419-421 |
| F8 | AdamW and Muon decay before the update; SOAP and KL-SOAP after | train.py 108-109 |
| F9 | SOAP and KL-SOAP skip update 1, so at update u + 1 the state step becomes u; the probe step refreshes iff u % 10 == 0 | train.py 113, 680-687 |
| F10 | `TokenStream`: fixed-length sequences, a permutation seeded by the run seed; `gather(idx)` reads file positions; `take` refuses to repeat; `--data-in-memory` is the default (random memmap reads on Ocean ~14 ms per sequence) | train.py 191-219, 953-954 |
| F11 | train.bin: 7,000,000,695 tokens → 6,835,938 sequences of 1,024 (`(n - 1) // 1024`; independent reviewer recomputed) | `experiments/exp00_setup/README.md` 83; train.py 467-470 |
| F12 | Consumption S x B: 653,312-655,360 sequences at 1x and 5,226,496-5,228,544 at 8x for B = 16-4096; the largest 8x value over B in {8, 16, 64, 256, 512, 1024, 2048, 4096} is 5,228,544 (B = 1024 and 2048); the tail is 1,607,394 sequences | `T.horizon_steps` (Claude's computation, checked by the reviewer) |
| F13 | `evaluate(model, data, n_seq, micro_batch, device, precision)` reads `data.gather(np.arange(...))`, i.e. file positions 0..n-1, and returns the mean only | train.py 906-928 |
| F14 | Other entry points import `train as T` without changing `scripts/` | `scripts/eval_checkpoint.py` 21-23; `experiments/exp01_pilot/p4_eval_ckpts.py` 29-31 |
| F15 | The Mac probe code binds a fresh `copy.deepcopy(state)` for every probe and applies the unmodified author step | `paper/experiments/soap_state_probe.py` 80-94 |
| F16 | P3-C7 job 3: train.py's load path restores values and layout exactly (Z); KL-SOAP `Q` is column-major; the first-call effect is in the preconditioner update after the direction, so it does not reach the weights of that update | README "P3-C7 job 3 (P3C7-C2): results" |
| F17 | Pilot checkpoints (presence 【未確認】, P6 list F3): P3 round-2 centre runs (1x, B = 16 / 256 / 4096, every 2,043 / 128 / 8 updates, unclipped); P5 runs (8x, B = 256 / 4096, every 1,022 / 64 updates; untuned 1x-centre LRs with tau; micro-batch 32; point evaluations all bf16 with `--eval-compile`); P3-C7 job-1 R1 runs (B = 64, `--deterministic`, every 25 updates, decay 368-408) | README 611-612, 1197-1212, 1549-1576 |
| F18 | Speeds: training tokens/s (README "P2: results" 466-543); evaluation per sequence 0.309 ms (bf16) and 1.87 ms (fp32) with compile on, 1.14 ms bf16 with compile off; cold start 644 s | `p4_check.py` `PER_SEQ_S`, `COLD_S` |

## 2. Definitions
- **Incoming state X**: the checkpoint at update u (weights w, optimizer state). The probe step is update u + 1,
  with lr = base x `lr_multiplier(u + 1, W, S, K, m)` from the run's own arguments (F4). Whether it refreshes
  (u % 10 == 0, F9) is recorded; the direction does not depend on it (F6, F7), the time does. No RNG is used in a
  probe (no dropout); the RNG state is not needed.
- **Probe i at batch B**: B sequences of the probe pool (sec. 3). The gradient is computed as `train.py` does (F5)
  with micro-batch m_B = min(B, the run's micro-batch) and B % m_B == 0 (else refused), `p.grad` set to None before,
  clipped with the run's `clip_norm` (pre-clip norm and firing recorded), then one `opt.step()` on a fresh load of X
  (sec. 4.1). The native displacement Δ_i = w' − w (decay included, as the method applies it).
- **Decay-off displacement**, computed exactly from the native step, no second step: AdamW and Muon (decay before the
  update) Δ⁰ = Δ + η_g wd_g w; SOAP and KL-SOAP (decay after) Δ⁰ = w' / (1 − η_g wd_g) − w, per group g with its
  `group["lr"]` η_g (not SOAP's bias-corrected step size) and its weight decay wd_g. It is a derived series named
  `wd_off` (protocol sec. 5); native is the primary series.
- **Common-LR family**: w + c Δ_i, c in a grid C (c = 1 is the native step). One c per B for all probes of that B
  (protocol sec. 2.1). w is restored by copying from the snapshot, never by subtracting cΔ.
- **Actual-loss progress** A_i(c) = L_E(w) − L_E(w + c Δ_i), paired (the same sequences of E). The evaluation records
  the mean of every micro-batch, so that the paired standard error over E is available; its mean must equal
  `T.evaluate` on the same sequences. **D_act(B)**: ĉ_B = argmax over C of the mean over the selection probes on
  E_sel; D_act(B) = mean over the held-out probes of A_i(ĉ_B) on E_eval (protocol sec. 12.1). ĉ at an end of C is
  flagged `c_at_edge`.
- **Matrix probes**: Δ_i restricted to one pre-specified matrix M (all other parameters at w), with its own ĉ^M_B and
  D^M_act(B). D^M of different matrices are never summed (protocol sec. 2.1).
- **Quadratic model** (secondary; protocol sec. 2.1 "実 loss の有限変位を主測定"): u_i = −Δ_i / η₀ with one scalar η₀ = the
  run's `--lr` x the multiplier of update u + 1, so that the group LR ratios (Muon's aux ratio, protocol sec. 2.1)
  stay inside u_i. g is the gradient at w on a batch G disjoint from the probes, in the run's precision and without
  clipping; G = G1 ∪ G2. The held-out probes with an even index form probe half 1, the odd ones half 2. The unbiased
  estimate of (gᵀ E u)² is the product (mean over half 1 of g_{G1}ᵀu_i) x (mean over half 2 of g_{G2}ᵀu_i)
  (protocol sec. 12.1, split-sample); the plain [mean]₊² is recorded next to it. e_B = mean_i u_iᵀHu_i over the
  held-out probes of B, with H from Hessian-vector products on H_batch (sec. 4.3). D_q(B) = (the unbiased product)₊ /
  (2 e_B) if e_B > 0, otherwise "curvature not positive" (never replaced). The predicted progress of the family is
  c η₀ a_B − c² η₀² e_B / 2 with a_B = gᵀ mean_i u_i; the c range where it agrees with Ā_B(c) within two standard
  errors is recorded.
- **D-infinity**: the same procedure with the current gradient replaced by a reference gradient on B_ref sequences
  (B_ref larger than the largest grid B), n_ref = 8 independent reference batches: 4 choose ĉ on E_sel, 4 are
  evaluated on E_eval. The same at B_ref / 2 with its own 8 batches. Recorded as `finite_reference` with B_ref.
  "Reference stable" iff |D(B_ref) − D(B_ref / 2)| ≤ δ x D(B_ref) and SE(D(B_ref)) ≤ s_max x D(B_ref), with δ and
  s_max fixed in the pre-registration 【pilotで確定】. Residual noise (protocol sec. 2.1 "残留雑音を評価"): if
  1 < D(B_ref) / D(B_ref / 2) < 2, the B_n of D(B) = D∞ / (1 + B_n / B) that the two sizes imply and the
  extrapolated D∞ are recorded as a diagnostic (never used as D-infinity); otherwise "not defined" is recorded.
- **R(B)** = D_act(B) / D-infinity_act (the primary series; the quadratic series has its own R_q). **Local B90**: the
  first grid B with R ≥ 0.9, reported as the bracket [previous grid B, B]; never an interpolated value.
- **Outcome classes**, in this order of precedence (the first that applies): `dinf_not_positive` (D-infinity ≤ 0),
  `zero_signal` (D-infinity ≤ 2 SE, or D_act(B) ≤ 2 SE at every grid B; protocol sec. 12.1), `reference_unstable`,
  `non_monotone` (some R(B_{k+1}) < R(B_k) − 2 SE of the difference), `all_above` (R ≥ 0.9 at every grid B),
  `all_below` (R < 0.9 at every grid B), `crossing` (R < 0.9 at the smallest grid B and ≥ 0.9 at a larger one),
  `above_then_below` (R ≥ 0.9 at the smallest grid B and < 0.9 at a larger one, without a significant drop), and
  `other` for any curve that none of these describes (with its values). The bracket of the first crossing is also
  recorded for a `non_monotone` curve. All classes are reported; none is dropped (protocol sec. 12.1).
- **Standard errors**: of D at one B, over its held-out probes; of R, of R differences and of every ratio, by a
  bootstrap that resamples the selection and held-out probes of every B and the reference batches together (2,000
  resamples, fixed seed) and chooses ĉ again in each resample, so that the shared D-infinity and the choice of ĉ are
  accounted for. The paired standard error over E is reported separately (E is
  fixed per checkpoint). The unit of independence is the probe (protocol sec. 9A); probes are never counted as
  training runs.
- **Counts**: protocol sec. 9A starts at 64 independent probes per B and 128 if the paired differences are coarse.
  The counts of the scored experiments are fixed in the pre-registration from sec. 6 【pilotで確定】.

## 3. Probe data
- Pool: for a checkpoint of a run with seed s, the positions ≥ P_end = 5,228,544 of that run's permutation
  (`np.random.default_rng(s).permutation(n_seq)`, F10-F12), and never below the run's own consumption. No sequence
  of the pool is used by that run, even later, nor by a run of the same seed up to 8x. dev and test are not used
  (sec. 8 Q2).
- Fixed blocks (offsets within the pool, so that changing one count shifts nothing else):

  | Block | Offsets | Size |
  |---|---|---|
  | E_sel | 0-8,191 | 8,192 |
  | E_eval | 8,192-24,575 | 16,384 |
  | G (G1 first half, G2 second) | 24,576-40,959 | 16,384 |
  | H_batch | 40,960-45,055 | 4,096 |
  | Reference batches: 8 of B_ref ≤ 16,384 at offset k x 16,384, then 8 of B_ref / 2 at 131,072 + k x 8,192 (k < 8) | 45,056-241,663 | 196,608 |
  | Probes: a sub-block per B in {8, 16, 64, 256, 512, 1024, 2048, 4096} of capacity 128 x B, in this order | 241,664-1,268,735 | 1,027,072 |
  | Not assigned (T2 and T3 set their own data rules) | 1,268,736-1,607,393 | 338,658 |

  Probe (B, i) takes the sequences `start(B) + i x B` to `start(B) + (i + 1) x B − 1`, i < 128; probes i < n_sel
  are selection probes, the rest held-out. A smaller E_sel, E_eval or H_batch uses the first sequences of its block;
  a smaller G takes |G| / 2 from the start of each half (G1: the first 8,192 offsets of the block, G2: the next
  8,192). A grid B outside the eight values is refused (exit 2) until this spec is revised. The rebuilt histories of
  sec. 9B need far more data than the unassigned part 【推測】; T2 decides its data rule.
- Evaluation and gradients read the pool through a view whose `gather(local index)` maps to the pool's sequence ids
  (F13: `T.evaluate` reads file positions). train.bin is read into memory (F10).
- Every row records its sample ids as (block, offset, length). The same pool serves every checkpoint of the run. The
  data amount is checked before any GPU work; a shortfall stops the job (exit 2).

## 4. Code (new files only, in `experiments/exp02_probe/`, sec. 8 Q6; the plan proposes the file names)
### 4.1 State
- `load(ckpt_path, device)`: `torch.load` the checkpoint to the CPU once; build the model with `T.GPT` and the
  optimizer with `T.build_optimizer(model, Namespace(**ckpt["args"]))`; record `base_lrs` before any load (F4);
  apply the run's settings (precision, compile, TF32 and `--deterministic` as train.py 1075-1082); check that the
  arguments hold every key `train.py` needs.
- **Per probe**: `model.load_state_dict(ckpt["model"])` and `opt.load_state_dict(copy.deepcopy(ckpt["optimizer"]))`
  (train.py's own path, exact in values and layout on CUDA, F16), then set every group's lr to base x the multiplier
  of update u + 1 (F4). The deep copy is needed on the CPU: torch's cast returns the same tensor when neither dtype
  nor device changes, so the optimizer would otherwise be bound to the dict (tests/test_klsoap.py 273-274). The same
  code runs on the CPU and the GPU, so the step's in-place changes and the tensors that the step replaces (F6, F7)
  never reach `ckpt`.
- A reference copy on the GPU, taken after the first load and never bound to the optimizer, serves V2.
### 4.2 Step and progress
- `probe(batch)`: load (4.1), gradient (sec. 2), clip, step; returns Δ (per-parameter, on the GPU), η per group,
  pre-clip norm, fired, refresh, times. Muon overwrites `p.grad` during the step, and clipping scales it in place:
  nothing reads `p.grad` after the step.
- `progress(Δ, C, E, matrices)`: A(c) whole-model and per matrix, setting the parameters in place to w + cΔ (or
  w + cΔ|M) and back to w by copy.
- `directional(Δ)`: g_{G1}ᵀu, g_{G2}ᵀu, with g computed once per checkpoint.
### 4.3 Curvature
- Primary: exact Hessian-vector products by double backward (`torch.autograd.grad`, `create_graph=True`), fp32, eager,
  inside `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` (fused attention kernels have no second derivative
  【未確認】), over H_batch in chunks of a few sequences (the fp32 logits are ~206 MB per sequence; the HVP is linear in
  the batch mean). `curvature_kind = "hessian_hvp_fp32_math"`.
- Fallback if sec. 6 shows it too slow or too large: a central finite difference of gradients along u
  (`curvature_kind = "hessian_fd"`, step recorded); chosen in the pre-registration, not after scored data.
- The sign of uᵀHu is recorded for every probe.
### 4.4 Compile and call order
- The job script sets `TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0` in the environment of the probe process (as P3-C7
  job 3 did), so that each micro-batch shape (m_B < 32 at small B) gets its own static graph; the process asserts
  `torch._dynamo.config.automatic_dynamic_shapes is False` and prints it with the recompile limit; the job log is
  checked for `torch._dynamo hit config` (V8). Each shape gets one discarded warm-up call before any timed or
  compared call.
- `--deterministic` is never switched inside a process: a deterministic part runs in its own process, with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` set in its environment by the job script (train.py 1078).
- The evaluation uses a compiled copy of the model (as P5's `--eval-compile`), in the precision of the series (sec.
  8 Q5).
### 4.5 Job entry point
- Arguments: checkpoint list, B grid, probes per B (selection, held-out), C, |E_sel|, |E_eval|, |G|, |H_batch|,
  B_ref, n_ref, matrices, evaluation precisions, output directory, W&B group.
- Order in a job: process 2 (deterministic checks, sec. 6) first; process 1 starts only if process 2 passed.
- For each checkpoint: load, V1, warm-up, G, then for each B its probes and the repeat of its first probe (V3), then
  the reference sizes, then a repeat of the checkpoint's first probe (V3).
- One strict-JSON line per probe evaluation, appended at once: checkpoint, run id, u, method, B, probe index, role,
  sample ids, η, pre-clip norm, fired, refresh, times, ‖Δ‖ per matrix and in total, the inner products, uᵀHu, A(c)
  for every c and target (whole model, each matrix) and precision, with the micro-batch means, and the `wd_off`
  values. Displacements are not saved (size).
- Ledger: one record per (job, checkpoint), with every field of train.py's `REQUIRED_AT_START` (train.py 73-77) and
  the protocol sec. 13.2 fields: `role = probe`, `experiment` (sec. 8 Q6), `run_id` (the W&B run name below),
  `protocol_revision` (the commit), `parent_checkpoint` (that checkpoint); from the parent run: `method`, `horizon_ot`,
  `global_sequences` and `tokens_per_update` (the run's B), `seed_role`, `seed`, `model_parameters`,
  `data_manifest_hash`, `optimizer_config_hash`, `lr_schedule_hash` (from its ledger or recomputed from its
  arguments as train.py does; `tokens_per_update` = the run's B x L, as train.py line 1144); of the probe job: `planned_tokens` (sequences read for gradients and evaluations x
  L), `gpu_model`, `gpu_count`, `estimated_gpu_hours`, `hard_gpu_hour_cap`, `actual_gpu_hours` (the job's time
  apportioned by measured wall time), `status`, `failure_reason`, `artifact_paths`. A null in a required field stops
  the job before the first probe. W&B `job_type = probe`, run name
  `<group>_<method>_B<run B>_ot<OT>_s<seed>_u<u>_j<job id>` (CLAUDE.md sec. 5).
### 4.6 Analysis (the Mac; numpy and matplotlib)
- D_act, D^M_act, D_q, D-infinity, R, local B90, outcome classes, standard errors, the agreement range, the
  variance components of sec. 6, figures by code (title, axes, units, source line).
- Refuses an input whose validity checks failed, and says which.

### 4.7 Job script and submission
- `probe_9a.sbatch <method>`: one H100 (`--gpus=h100-80:1`, as the P3 jobs, README 622); process 2, then process 1 only if
  process 2 passed (sec. 6), each with the environment of 4.4; prints HEAD, the environment and the dynamo settings;
  refuses a dirty tree. Job name `exp02-probe-9A-<method>`; outputs in `$PROJECT/exp02/probe9A/<job id>/`; the
  checkpoints are read in place and never written.
- `probe_9a_submit.sh [<method> ...]`, run from the repository root on a login node: before anything is submitted it
  refuses (exit 1) if the tree is not clean, if `scripts/` or `third_party/` differ from `f54abb7`, if any `exp02-`
  job is in the queue in any state, or if a listed checkpoint is absent. It prints the estimate and the cap of each
  job (cap = 1.5 x the estimate; `--time` = cap + 15 min) and the row total: the SU of every sacct row whose JobName
  starts with `exp02-` (elapsed x 2) plus the caps of the planned jobs, which must be ≤ 360 SU (protocol sec. 13.1,
  "Checkpoint と state 介入"); otherwise it refuses. `DRY_RUN=1` prints the sbatch commands instead and submits nothing.
  Budget layer 1 (spent + running caps + planned caps + reserve 295 ≤ remaining, from `projects`) is checked in the
  chat before the submission, as before.
- A file list for the copy to the Mac (the outputs, the job log, sacct), as `p3c7_j3_runs.py files`.

## 5. Validity checks (a failed check is reported; the affected rows are not read)
- V1 load: after the first load, every state tensor and non-tensor entry equals the checkpoint's (value, dtype,
  shape, stride); the group lr equals base x the multiplier of u + 1.
- V2 per probe: after each load and before the gradient, every state tensor `torch.equal` to the GPU reference copy
  with the same stride, every non-tensor entry equal, the weights equal to w, the group lrs as in V1.
- V3 repeat: the repeated first probe of each B, and of the checkpoint at its end, gives the same Δ: bitwise with
  `--deterministic`; otherwise ‖Δ_rep − Δ_1‖ / ‖Δ_1‖ ≤ a tolerance fixed in the pre-registration 【pilotで確定】.
- V4 the evaluation noise floor: L_E(w) evaluated twice per E and precision; 0 with `--deterministic`; otherwise
  recorded, and a B whose |Ā_B(c)| is below twice the floor is flagged `below_noise_floor`.
- V5 finite: every value finite; a non-finite probe is recorded and its B flagged.
- V6 clipping: a B where clipping fired in any probe is flagged.
- V7 data: no sample id in two roles; the pool disjoint from the run's consumption.
- V8 the job log has no `torch._dynamo hit config` line.

## 6. Cost and variance measurement on pilot checkpoints (one job per method)
- Purpose: the time of each part, and the variance components that set the counts and the settings: between
  probes at each B; of A(c) over E; **bf16 against fp32 evaluation on the same probes** (one step changes the loss
  by about 1e-5 nats at these checkpoints 【推測】 from P5's delta 0.00181 over ~102 updates, and the bf16 rounding of
  w + cΔ does not cancel in the pair or shrink with |E|); the effect of `wd_off`; V3 and V4 with and without
  `--deterministic`; HVP time and memory.
- Each job runs process 2 first and process 1 only if process 2 passed.
- Process 1 (the run's mode, not deterministic): P5 8x B = 256, checkpoints 5 and 10 (updates 5,110 and 10,220),
  four methods (sec. 8 Q3). Both are refresh steps (u % 10 == 0, F9). For the time of a non-refresh step, one probe
  per method at a P3 1x B = 256 checkpoint with u % 10 ≠ 0 (checkpoint 1, update 128), timing only.
  - B in {16, 256, 4096}; 8 selection + 8 held-out probes per B; C = {1/4, 1, 4, 16}; targets: whole model and two
    matrices (Q1's `qkv` and `w1`); E_sel = E_eval = 1,024 sequences, both precisions on every evaluation; on B = 256,
    c = 4, whole model, the 8 held-out probes also on E_eval = 8,192 in fp32; G 2 x 4,096; H_batch 16 sequences,
    uᵀHu for the 8 held-out probes of each B and the 4 held-out reference batches at B_ref (28 HVPs); B_ref 16,384 and
    8,192, n_ref = 8 each; `wd_off` evaluated for the 8 held-out probes of B = 256, whole model, every c, both
    precisions.
- Process 2 (`--deterministic`, its own process, train.bin by memmap): the P3-C7 job-1 R1 checkpoints of the four
  methods (B = 64, made in deterministic mode; README "P3-C7 GPU check ...: setup", Jobs and runs) at updates 350
  (constant phase) and 375 (decay): the GPU T2 of sec. 7, V3 and V4. Its time (~0.12 h) is uncertain: each of its two
  `train.py` runs pays a start, possibly a cold compile (P2: 506-511 s), and the final full-dev fp32 evaluation
  (~25 s); the 1.5 x cap per job leaves room for it.
- Estimate 【推測】 per checkpoint of process 1: gradients ~279 k sequences (probes 69,888, repeats 4,384, G 8,192,
  references 196,608; ~5 min at ~1 M tokens/s); evaluations (48 probes + 16 reference batches) x 4 c x 3 targets x
  1,024 sequences in bf16 (~4.1 min) and fp32 (~24.5 min), the 8,192-sequence term (~2.0 min), `wd_off` (~1.2 min);
  HVP ~6 min; loads and steps ~2 min: **~45 min**. Per job: 2 checkpoints (~1.5 h), a cold start (~0.18 h), a timing
  probe (~0.05 h), process 2 (~0.12 h): ~1.85 GPU-h. Four jobs: **~7.4 GPU-h, ~15 SU**. The code computes the
  estimate and the caps (1.5 x per job) before submitting; the user decides the submission. Charged to protocol sec.
  13.1 "Checkpoint と state 介入" (180 GPU-h = 360 SU). Largest unknowns: compile time of the static graphs, HVP time
  and memory, the host-to-GPU copy of each load (~0.75 GB).
- Output: a record of the numbers the pre-registration needs (probe counts for a target standard error at 64 and
  128 probes per B, |E|, C, B_ref and n_ref, δ and s_max, the V3 tolerance, the evaluation precision, the curvature
  method), not a result about H1-H3.

## 7. Tests (CPU, tiny model, before any GPU job; each checked once with a deliberate break)
- T1 load: after 20 probes per method on the CPU, including probes whose step refreshes (F6, F7: tensors replaced),
  `ckpt` and the reference copy are unchanged; V2 catches a deliberately aliased load (the optimizer bound to the
  reference, and a load without the deep copy); non-tensor entries (`step`) restored.
- T2 native step: Δ at the run's own next batch equals one `train.py` update from the same checkpoint (`--resume`,
  `--max-steps u + 1`) for each method, from a checkpoint in the warmup, one in the constant phase and one in the
  decay (catches a wrong lr, F4), and once with clipping firing.
- T3 micro-batch: a probe with B smaller than the run's micro-batch uses m_B = B (catches accum = 0).
- T4 data: the evaluation and the gradients read exactly the pool ids; blocks do not overlap; the pool is disjoint
  from the run's consumption for every B and horizon of F12; the amount check stops a job that would run out.
- T5 progress: A(0) = 0 on the CPU; the micro-batch means average to `T.evaluate`; ĉ_B depends on E_sel only; a
  matrix probe changes only M; w and the state stay bitwise equal after many evaluations.
- T6 HVP: against a finite difference and an explicit Hessian on a toy model, and on a tiny GPT inside the
  math-attention context.
- T7 `wd_off`: the derived Δ⁰ equals a second step with decay 0 within fp32 rounding (not bitwise; AdamW is fused on
  the GPU).
- T8 analysis: synthetic curves for every outcome class and their precedence; the bracket, never an interpolated
  value; the unbiased split product against the plain square.
- GPU T2, in process 2 of the cost job (sec. 6): on the P3-C7 job-1 R1 checkpoints at updates 350 and 375 (made in
  deterministic mode; `train.py` refuses to resume a non-deterministic checkpoint with `--deterministic`, because
  `deterministic` is not in `RESUME_MAY_DIFFER`, train.py 80-83, 1087-1089), the probe's Δ at the run's own next
  batch (the run's `order[cursor:cursor + 64]`, a check outside the probe pool) must equal bitwise the weights of
  `train.py --resume <checkpoint> --max-steps u + 1 --save-final` with R1's arguments, run in the same environment.
  R1's `--experiment exp01` and `--wandb-group exp01-pilot-P3C7` must be kept (they are not in `RESUME_MAY_DIFFER`),
  so these two `train.py` runs are recorded as exp01 pilot runs with their own run tags, ledgers in the probe job's
  ledger directory, and `--no-wandb`. A difference stops process 1 from starting (the CPU path has no compile and no
  fused AdamW).

## 8. Decisions (user, 2026-10-22 19:57-19:59 EDT; Q1-Q6 all as Claude recommended)
- Q1 matrices (fixed before any probe; protocol sec. 9 "層を「効いたもの」だけ事後選択しない"): **block 3 of 8, `qkv` and
  `proj` (attention), `w1` and `w2` (MLP)**; a middle block, away from the embedding and the output. Not chosen:
  blocks 0 and 7 as well.
- Q2 data for E, G and the probes: **the never-used tail of each run's permutation** (sec. 3); dev and test stay
  untouched for the training CBS. Not chosen: a dev subset for E.
- Q3 checkpoints of the cost job: **P5 8x B = 256 checkpoints 5 and 10, four methods, plus one P3 checkpoint for a
  non-refresh step time and the P3-C7 R1 checkpoints at 350 and 375 for the deterministic checks** (~15 SU). Not
  chosen: P3 1x B = 256 for the full measurement as well.
- Q4 the quadratic model: **in T1, with HVP, as the secondary series**. Not chosen: actual loss only, HVP in T2.
- Q5 evaluation precision in the cost job: **bf16 and fp32 on every evaluation**; the scored setting is chosen in the
  pre-registration from it. Not chosen: fp32 only.
- Q6 names: **a new experiment id exp02**: this spec `specs/exp02/9-1_probe_core_9a.md`, folder
  `experiments/exp02_probe/`, branch `feat/9-1-probe-core`, W&B group `exp02-probe-9A`, ledger `experiment = exp02`,
  `role = probe` (CLAUDE.md sec. 5: one folder per experiment id). The `train.py` runs of the GPU T2 stay exp01 pilot
  runs (sec. 7). Not chosen: exp01 with a second folder.

## 9. Order of work
1. The commit of this spec with the notebook record.
2. Claude Code: implementation plan (F1-F18 checked against the files), code and tests, report.
3. Review (Claude and an independent reviewer), fixes, merge.
4. Bridges-2: checkpoint list (P6 list F3), DRY_RUN, the user's decision, the cost job, copy, analysis, record.
5. The sec. 9 / 10 pre-registration uses the record of step 4.

## 10. Review of v1 (independent reviewer `a79337c1dfbd49c98`, 2026-10-22) and what v2 changed
- M1 state: tensors replaced inside the step (F6, F7) and Python-int steps made "restore into the same objects"
  wrong → per-probe load from the CPU dict with train.py's path; V2 against a GPU reference never bound (4.1, V2, T1).
- M2 lr: `load_state_dict` restores the saved lr; S and K from the run's B → base x multiplier(u + 1) (F4, 4.1, T2).
- M3 micro-batch: B < micro-batch gave accum = 0 → m_B = min(B, micro-batch) (sec. 2, T3).
- M4 evaluation data: `T.evaluate` reads file positions → a pool view; train.bin in memory (sec. 3, T4).
- S1 compile: the first-call effect does not reach Δ; the risk is the forward under shape changes → static shapes,
  warm-up, the log check, a checkpoint-level repeat (4.4, V3, V8).
- S2 `wd_off` derived exactly, no second step (sec. 2, T7). S3 split-sample product, the precision of g, D-infinity
  selection, the stability rule with an SE ceiling, residual noise, c at the edge, which D defines R (sec. 2).
- S4 outcome classes with `zero_signal` and precedence; D^M not summed. S5 64 / 128 probes and 【pilotで確定】. S6 HVP in
  chunks. S7 cost recomputed and the job reduced (v2: ~11 SU; v3: ~15 SU, sec. 11). S8 signal size: bf16 and fp32 on the same probes;
  micro-batch means. S9 fixed blocks and a reserve for T2 / T3. S10 no `resume_mismatches` self-comparison; ledger
  fields per (job, checkpoint); `p.grad` set to None; V4 as a noise floor.
- Notes: labels, one folder per experiment id (Q6), W&B run name, figures need matplotlib, the reason in Q1.

## 11. Review of v2 (the same reviewer, 2026-10-22) and what v3 changed
- N1 the GPU check could not run: `train.py` refuses `--deterministic` on a non-deterministic checkpoint → GPU T2 on
  the P3-C7 R1 checkpoints in a separate deterministic process (sec. 6 process 2, sec. 7).
- N2 the per-probe load aliased `ckpt` on the CPU → `copy.deepcopy` on every load, the same code on CPU and GPU (4.1,
  T1). On CUDA the reviewer found no aliasing left (【未確認】 for torch 2.14).
- S-a deterministic mode in its own process with `CUBLAS_WORKSPACE_CONFIG` from the job script; S-b the dynamo
  variable set by the job script and asserted (4.4). S-c `wd_off` evaluated on a stated subset (sec. 6). S-d one
  scalar η₀, Muon's ratio kept inside u (sec. 2). S-e n_ref = 8, a relative bound δ, `zero_signal` before
  `reference_unstable`, B_n only where defined. S-f class definitions, the bracket of a non-monotone curve, bootstrap
  standard errors. S-g 128 probes per B, G halves, reference layout, refusal of other B (sec. 3). S-h HVPs per B and
  for the reference. S-i every `REQUIRED_AT_START` field in the ledger (4.5).
- Recomputed cost: ~45 min per checkpoint, ~7.4 GPU-h, ~15 SU (sec. 6); the sec. 10 figure of v2 is superseded.
- Notes: C includes 1/4; the noise floor flags `below_noise_floor` (V4); the W&B run name has ot and seed.

## 12. Check of v3 (the same reviewer, 2026-10-22)
- No must-fix. Should-fix applied: a class for a curve above 0.9 at the smallest B that falls below without a
  significant drop (`above_then_below`) and a catch-all `other`; the order of the two processes stated (4.5, sec. 6).
  Notes applied: ĉ chosen again in each bootstrap resample; `tokens_per_update` = B x L; the GPU T2 runs keep R1's
  `--experiment` and `--wandb-group`; the uncertain time of process 2.
- The reviewer confirmed from the README that R1 saved at 350 and 375, that update 351 is a refresh step in the
  constant phase and 376 an ordinary step in the decay, and that the resume with `--max-steps u + 1` is accepted;
  the block table and the cost (~45 min per checkpoint, ~7.4 GPU-h, ~14.8 SU) were recomputed and agree.
- Added after this check, not reviewed: sec. 4.7 (the job script and the submission), modelled on the P3-C7 job-3
  scripts; it is checked in the review of the implementation plan.

## 13. Implementation-plan review (2026-10-22 20:22-20:35 EDT)
- Claude Code's plan (reported 20:22 EDT; worktree `~/Documents/soap-cbs-probe9a` on `feat/9-1-probe-core` at
  `ad88fdd`; pytest baseline 1097 passed, 1 skipped, the skip `tests/test_klsoap.py:212`). Claude checked it against
  this spec: F1-F18 hold (line ends differ by 1-2 lines); F11, F12, the block table of sec. 3 and the estimate of
  sec. 6 recomputed and equal (4 jobs 14.72 SU, caps 22.08 SU before the changes below). New fact (Claude Code's reading of
  the installed package): Muon writes `p.grad` in its step (`grad.lerp_`, muon.py 36) and fills a None gradient with
  zeros (261-263).
- The F3 facts of the P6 list (the user's Bridges-2 output, 20:10-20:11 EDT): every checkpoint of sec. 6 exists (P5
  8x B = 256 `step_0005110.pt` and `step_0010220.pt` of jobs 49564985, 49564989, 49564998, 49565006; P3 1x B = 256
  `step_0000128.pt` of jobs 49499450-49499453; P3-C7 job 49578771 R1 `step_0000350.pt` and `step_0000375.pt`, four
  methods); Ocean 390 of 1,000 free.
- Decided by the user (20:35 EDT, all as Claude recommended):
  - Q1 (Claude Code's finding): the compiled KL-SOAP functions guard on the optimizer instance, so a new optimizer per
    checkpoint recompiles and reaches the recompile limit (V8) at the second or third checkpoint of a process
    (shown on the Mac with the eager backend). **`torch._dynamo.reset()` before each checkpoint is built**, so that
    each checkpoint starts from the compile state of a new process (~33 s each, `WARM_S`, added to the estimate). Not
    chosen: one optimizer reused across the checkpoints of a process (it carries the previous checkpoint's compile
    state).
  - Q2 (protocol sec. 9A copies the RNG state; sec. 2 of this spec said it is not needed): **the RNG state of the
    checkpoint is restored with `T.set_rng_state(ckpt["rng"])` before every probe and recorded** (`rng_restored`).
    The computation does not use it.
  - C-L as proposed, except I: C (process 2: the GPU T2 batch and its repeat, a repeat of probe 0 at B = 16 and 256,
    L_E(w) twice in bf16 and fp32 on the first 256 sequences of E_sel); D (probe ledgers in the standard ledger
    directory with `experiment = exp02`; the GPU T2 `train.py` ledgers in `$OUT/ledger/`, outside the exp01 totals);
    E (V1, V2, GPU T2 or a non-finite state stop the process with exit 3, protocol sec. 13.3); F (a cap check before
    each probe, `stopped_cap`); G (the checkpoint list from the README values, checked by the submit script); H (the
    estimate includes the resets); J (one W&B run per checkpoint, summary metrics, the JSONL saved); K (`--matrices`
    only from the four of Q1; the cost job uses `qkv` and `w1`); L (compiled evaluation only where the run compiled).
  - I changed: the two GPU T2 `train.py` runs use `--no-data-in-memory` (in `RESUME_MAY_DIFFER`, train.py 80-83; no
    change to what is computed; avoids reading 14 GB), `--est-gpu-hours 0.1 --cap-gpu-hours 0.5`. Reason: the cap
    counts from the process start (`elapsed_gpu_hours`, train.py 1242-1243) and stops the run with `stopped_cap`
    (1351-1354), and the first run of a P2 job needed 506-511 s to start (README 518-519); 0.15 GPU-h (540 s) could
    stop the check and then process 1 would not start. Process 2 is estimated at ~0.25 h instead of 0.12 h; the job
    estimate and caps grow accordingly (~8 GPU-h, ~16 SU, caps ~24 SU for four jobs; Claude's computation 【推測】,
    recomputed by the code).
  - Also accepted from the plan: the sbatch refuses a difference from `f54abb7` (exit 2) as the job-3 sbatch does;
    the exit codes 0 / 1 / 2 / 3 of the plan; the copy list without the GPU T2 `final.pt`.

## 14. Implementation review (2026-10-22 21:45-22:15 EDT)
- Reviewed: `669b81f` (code and tests, on `53da9d1`, the spec with sec. 13), from a `git archive` on the Mac
  (`logs/drafts_2026-10-22/t1_code_669b81f/src_669b81f.tar`, SHA-256 `8ab2ffa1…52b6`). Claude Code's report: pytest
  1242 passed, 1 skipped (145 new tests); 54 deliberate breakages each caught; `scripts/` and `third_party/` equal
  `f54abb7`. Claude read the state, step and data code; an independent reviewer (agentId `ad021c82dcdc23bce`) read
  all of it against this spec and the protocol and ran the shell scripts and the analysis with stub commands (no
  torch in its container).
- No must-fix. Should-fix, all to be fixed before the merge (user, 22:14 EDT, as Claude recommended):
  - S1: the HVP (double backward) is tried only on the CPU; a CUDA kernel without a second derivative would stop
    process 1 at its first held-out probe 【未確認】. Fix: process 2 runs one HVP (4 sequences) on an R1 checkpoint and
    records the result; in process 1 a failed HVP is recorded (`hvp_error`) and that probe's curvature is computed with
    the finite-difference fallback (`curvature_kind = "hessian_fd"`), and the job continues.
  - S2: the checkpoint-argument check (`check_args`) and the other header checks run only on the GPU node, after the
    GPU T2 runs and process 2. Fix: a CPU check-only mode of `probe_9a.py` (no GPU work: the arguments of every listed
    checkpoint against `train_arg_keys()`, the pool and data amount, the data manifest, ledger-name collisions), run
    by the submit script under `DRY_RUN` on the login node and before each real submission.
  - S3 (A and B, user's choice): (A) with `--deterministic`, a failed V3 (not bitwise) or V4 (≠ 0) makes process 2 exit
    3, so process 1 does not start; (B) the analysis decides per checkpoint: it reads a checkpoint whose own rows are
    complete and whose checks passed, and reports the others (sec. 5, "the affected rows are not read"), also when the
    cap stops a later checkpoint.
  - S4: `eval_s_per_sequence` used the gradient micro-batch m_B (2x too high at B = 16). Fix: the number of
    micro-batch means x the evaluation micro-batch.
  - S5: the GPU T2 arguments come from `p3c7_runs.train_argv` at HEAD. Fix: the sbatch and the submit script refuse a
    `p3c7_runs.py` that differs from `5aa8058`, as the job-3 scripts did.
  - Small: the per-checkpoint `peak_vram_gb` (reset per checkpoint, not by the HVP); process 1 runs with
    `CUBLAS_WORKSPACE_CONFIG` explicitly unset; the W&B summary holds the counts and times of the checkpoint; the copy
    list includes the GPU T2 logs; a non-finite reference value is flagged (V5) instead of giving NaN silently; the
    sbatch usage notes that a hand DRY_RUN needs `SLURM_SUBMIT_DIR`; two tests: a probe B different from the run's B
    gets the run's lr (S and K of the run's B), and process 1 reads train.bin in memory while process 2 uses memmap.
- Recorded, not changed (S6): the estimate counts one cold compile per job; process 1 runs in another global mode
  (TF32 on, not deterministic) and may compile again (~0.1-0.2 h 【推測】); the cap (1.5 x the estimate) covers it, and
  the cost job measures it.

## 15. Review of the fixes (2026-10-22 23:55 - 2026-10-23 00:15 EDT)
- Reviewed: `0e8268c` (sec. 14) and `cee5fac` (the fixes), read with git on the Mac (`git archive` of `cee5fac`:
  `logs/drafts_2026-10-22/t1_code_cee5fac/src_cee5fac.tar`, SHA-256 `e63cb773…3900`). Claude Code's report: pytest 1259
  passed, 1 skipped (162 new tests in all); 77 deliberate breakages each caught; the estimate unchanged (per job est 2.00,
  cap 3.00 GPU-h, `--time 03:15:00`; four jobs 16.00 SU, caps 24.00 SU). Claude checked: sec. 14 is the only change of
  the spec (`git diff --numstat` "33 0"), `scripts/` and `third_party/` equal `f54abb7`, and every item of sec. 14 is in
  the code. The pytest numbers were not rerun by Claude 【未確認】. An independent reviewer (agentId
  `a7105b96634b21966`) read the code against sec. 14 and the fix request.
- Must-fix (in the code since `669b81f`; missed by the review of sec. 14):
  - M1: the sbatch's own closing line `V8: <n> 'torch._dynamo hit config' line(s) in the logs of this job's processes`
    (`probe_9a.sbatch` 156) is in the job log; the analysis counts every job-log line holding that string and
    subtracts only the hits of the process and GPU T2 logs (`probe_9a_analysis.py` 273-276). One hit is always left
    over, so every checkpoint of a real job is not read (V8) and the analysis exits 3.
- Should-fix:
  - S-a: the analysis no longer requires `process1.json` and `process2.json` and does not read their `not_run`; a
    process 1 refused at its start (exit 2) leaves the process 2 checkpoints read and exit 0, and a checkpoint that
    never started is not mentioned.
  - S-b: after a per-probe fallback (sec. 14 S1) the HVP and the finite-difference values are averaged into one e_B, and
    R_q can divide D_q of different kinds; sec. 4.3 uses one curvature method.
- Decided by the user (2026-10-23 00:13 EDT, all as Claude recommended):
  - M1, S-a and S-b are fixed before the merge, on `feat/9-1-probe-core`, in the analysis and its tests only; the job
    side (`probe_core.py`, `probe_9a.py`, `probe_9a.sbatch`, `probe_9a_submit.sh`, `probe_9a_runs.py`) is not changed.
    M1 is fixed in the analysis (the sbatch's own closing line is not counted), not by rewording the sbatch.
  - The default `--fd-eps 1.0` of `cee5fac` (it was 1e-3) is accepted and recorded: `fd_quad` takes the central
    difference of the gradients at w ± eps Δ along Δ, so eps = 1 gives the mean curvature over one step on each side of
    w (exact for a quadratic); every row records `fd_eps` and the kind. The curvature method and step of the scored
    experiments are chosen in the pre-registration.
- Recorded, not changed: the HVP trial of process 2 runs in deterministic mode, so its exception text tells a missing
  second derivative from a deterministic-mode refusal; a non-finite `uHu` (secondary) also removes its B from D_act (V5
  as written); the flags are keyed by B only, so a B_ref / 2 equal to a grid B would share them (not in the cost job:
  8,192 and 4,096); the GPU T2 stop carries no `checks`; the W&B time sums do not split the precisions; the check-only
  test does not assert that no state is built and no train.bin is read; the real `check_argv` command first runs in the
  Bridges-2 DRY_RUN.

## 16. Pre-submission review against the purpose (2026-10-23 00:51-01:17 EDT)
- The user asked, before the Bridges-2 steps, whether the plan fits its purpose and whether the code fits the plan.
  Reviewed: `main` at `7430fa5` (`git archive`: `logs/drafts_2026-10-22/t1_code_7430fa5/src_7430fa5.tar`, SHA-256
  `bb92759d…251e`). Two independent reviewers, given the documents and the code but not Claude's conclusions: (A) the
  plan against its purpose (protocol sec. 2.1, 9, 9A, 12.1, 13; this spec; the README; P6 E9), agentId
  `a7ec1cf240fc22100`; (B) the code against the plan along the whole job path (submit, sbatch, runs, probe_9a,
  probe_core, train.py, the analysis), agentId `a46b5d60fd3bc0ae0`.
- (B) found no must-fix: the checkpoints are read in place and never written; the outputs go to `$OUT` and to new
  ledger files; lr, the decay-off displacement, the A(c) pairs, the pool and V7 follow sec. 2-3; times are taken with
  GPU synchronisation and the warm-ups are left out of the medians; the cap and `--time` leave room. Its statements on
  torch 2.14 on CUDA are inference 【推測】.
- (A) found nothing that keeps the job from its purpose, but the deterministic-mode measurement for P6 E9 is
  incomplete. Claude checked in the code:
  - E1: process 2 evaluates only in `baseline()` (`probe_9a.py` 442-450), which records no time; process 2 reads
    train.bin through memmap and `evaluate()` gathers inside its loop (`probe_core.py` 421-424), so a first
    evaluation also times the reads from Ocean. The evaluation is about 70% of the estimate of a full checkpoint.
  - E2: the process-2 HVP trial is one cold call on 4 sequences; process 1 takes the median of 28 calls on 16
    sequences. They cannot be compared.
  - E3: the only non-refresh step of process 1 (the P3 timing checkpoint) runs last (`probe_9a_runs.py` 131-133) and
    is lost if the cap stops the second full checkpoint.
  - Comparable as they stand (A, checked): `gradient_s` and `step_s` at B = 16 and 256 (micro-batch 32, bf16,
    compile in both processes; R1 u = 350 and P5 are refresh steps, R1 u = 375 and P3 u = 128 are not).
- Decided by the user (2026-10-23 01:09 EDT, all as Claude recommended):
  - J1: `baseline()` synchronises and times each of its evaluations and records `times.eval_s[E][precision]` with the
    number of sequences, in both processes. The analysis reports the seconds per sequence of the baseline evaluations
    per process (deterministic or not), precision and index (index 2 of process 2 is the comparable one).
  - J2: the process-2 HVP trial uses the first 16 sequences of H_batch (chunk 4, as process 1) and runs twice at the
    first checkpoint; both are recorded (success or the exception, seconds, peak memory), neither is a reason to stop;
    the plan's spans and planned sequences include them.
  - J3: process 1 runs the timing checkpoint first, then the full checkpoints 5,110 and 10,220.
  - J4: `probe_9a_analysis.py --costs-only`, for the README reading rule: the output holds the times, the checks, the
    variance components (the between-probe standard deviation of A per B, c, target and precision, also divided by
    D-infinity of the same target and precision; `se_at_64` and `se_at_128` likewise), the paired standard errors over
    E, bf16 − fp32, native − `wd_off`, the noise floors, the relative standard error of the reference progress at
    B_ref and at B_ref / 2, the number of cells with ĉ at each end of C, the V3 differences, the HVP trials and the
    curvature costs and failures, and (added 01:17 EDT, for the README rules 1 and 2) per B and reference size,
    target, precision and c: the standard error over E of the probe-averaged A (the held-out probes' A averaged per
    micro-batch of E_eval, then the standard deviation over the micro-batches divided by the square root of their
    number), and for bf16 − fp32 the mean over the held-out probes, its standard error and their standard deviation,
    each also divided by D-infinity; it leaves out D_act, D^M_act, R(B), local B90, the outcome classes, the reference
    difference, D_q, R_q, the agreement ranges and the figures.
  - The README of exp02 is revised before any submission: the deterministic-mode ratios for E9 and the two meanings of
    "deterministic" (training and probes, or probes only), a V3 / V4 failure in process 2 as an E9 result, the reading
    rule, the derivation rules of the 【pilotで確定】 values, the 90% limitation, and the horizon of R1 (OT 0.04, not
    1x).
  - Decided by the user at 01:17 EDT, after asking for the basis of every number of the rules (all as Claude
    recommended): each rule names its basis (calculation, protocol or spec, judgement); σ_R* = 0.05 from the model
    R = B / (B + B_n) and a one-sided 5% error at the grid point one factor of 2 below the crossing; an equal split of
    σ_R*² over the probes, the reference batches and E (σ_part = 0.029); s_max = 0.029 and δ = 0.082 (a 2-SE test),
    replacing 0.035 and 0.10; |E| from the standard error over E of the probe-averaged A against D-infinity (the first
    draft compared the per-probe paired standard error with the between-probe spread, which is wrong because one E
    serves every probe); the bf16 rule from the bias against σ_R* / 4 and the spread against 0.25 x the between-probe
    spread; C extended if ĉ is at an end in any whole-model cell (the first draft's 25% had no basis); the V3 bound
    1e-2 removed; the HVP bounds 20% and 60 GB kept and labelled as judgement.
  - The 90% checkpoint (P5 u = 18,396, presence 【未確認】, about +6.4 SU) is not added.
- Recorded, not changed: `load_s` includes the CPU deep copy and the V2 comparison; the W&B time sums include the
  warm-ups; the process-1 HVPs have no warm-up call; recompiles below the limit are not logged; the SOAP and KL-SOAP
  decay-off division is in fp32; the state-build time is only inside `checkpoint_wall_s`; the comment "~0.2 GB" of
  `HVP_CHUNK` is per sequence (a chunk of 4 is ~0.8 GB); the per-chunk u^T H u is not kept; the finite difference is
  not compared with the HVP on the GPU; the 1x variance is not measured.

## 17. The cost job ran; `--costs-only` hides D-infinity (2026-10-23 07:50 EDT)
- The four jobs (`f1f4884`; 49668578 AdamW, 49668579 SOAP, 49668580 Muon, 49668581 KL-SOAP) ended with every step at
  exit 0 (GPU T2 at 350 and 375, process 2, process 1) and V8 at 0 lines (the job logs, read by the user on Bridges-2).
- Before the analysis Claude found (K1) that `--costs-only` (sec. 16 J4) lets D-infinity be computed: it writes several
  quantities both as they are and divided by D-infinity (`sd_between_probes`, `se_at_64`, `se_at_128`, `se`, `mean`,
  `sd`, `se_over_E` with their `*_over_dinf`), and `bf16_minus_fp32_all_probes` gives, in loss units, the mean of
  values whose per-B means are written divided by D-infinity. D-infinity is not on the list of sec. 16 J4, but it is
  each method's large-batch one-step progress, which the README reading rule means to keep unread until the H2
  wording is committed.
- Decided by the user (07:50 EDT, as Claude recommended): before the analysis is run, `--costs-only` writes every
  quantity in units of loss only divided by D-infinity of its target and precision (bf16 − fp32 by the fp32 one), and
  no quantity from which D-infinity can be computed: the plain values of the pairs above are left out,
  `paired_se_over_E_median`, `native_minus_wd_off` and `big_E` are written divided by D-infinity only, and
  `bf16_minus_fp32_all_probes` is left out. Where D-infinity is not positive, only the reason is written. The noise
  floor (V4) stays in loss units (no quantity divided by D-infinity pairs with it). The README rules 1-8 need only the
  divided values, relative standard errors and ratios.
- K2 (the times of a checkpoint that is not read) is not needed for this job (every process passed) and is not done.
- Claude reads the copy (`logs/exp02_probe9A/`) except `rows/*.jsonl`, which only the analysis reads (the user's
  permission, 07:50 EDT).

## 18. Reading of the cost job, and rules 1-3 at ĉ (2026-10-23 08:28-08:41 EDT)
Basis labels in sec. 18-19: [data] a measured value (file and job), [calc] a calculation, [doc] the protocol, this
spec or the README, [judgement] a choice without a derivation, 【推測】 an inference not measured.
- The `--costs-only` analysis (main `8d6e93c`, `logs/exp02_probe9A/costs_only.json`, SHA-256 `8a3f699c…98b3`) read 20
  of 20 checkpoints; `not_read`, `missing_processes`, `job_failures` and `nonfinite_fields` are empty. Claude read this
  output and the copy without `rows/` (the user's permission, 07:50 EDT). Numbers: README "Cost and variance job:
  results".
- The README rules as registered (c in {1, 4}): rule 1 gives fp32; rule 2 gives no value (the standard error over E of
  the probe-averaged A over D-infinity reaches 0.702 at 1,024 sequences; ~605,000 would be needed; the rule does not
  say what follows when no listed size reaches σ_part); rule 3 gives 128 with a shortfall (se_at_128 / D-infinity up to
  2.15); rules 4-8: n_ref = 8, s_max = 0.029, δ = 0.082, add 1/16 to C (ĉ = 1/4, the lower end, in 40 of 40
  whole-model cells for each precision), V3 tolerance 0.242 (10 x Muon's 0.0242), HVP [data].
- Cause: the rules evaluate the noise at c in {1, 4}, a stand-in chosen by Claude on the assumption that ĉ lies near
  them. D_act(B) is A at ĉ_B (sec. 2) and the README error budget is that of R(B) [doc]; with ĉ at 1/4 in every
  whole-model cell, A at c = 1 and 4 enters no whole-model D_act. The ratios grow faster than c: se_at_64 /
  D-infinity reaches 0.0269 at c = 1/4, 0.152 at c = 1 and 3.03 at c = 4 (fp32, whole model) [data]. (Claude first
  told the user "3.03 at c = 1, about 100 times c = 1/4"; the independent reviewer found the error and Claude
  corrected it to the user.)
- Decided by the user (08:41 EDT, as Claude recommended, after asking for the basis): rules 1-3 are evaluated at the ĉ
  of each cell (B or reference size, target, precision) instead of at c in {1, 4}; a deviation from the registration
  of `e788674` / `a5408c2`. Basis: the definition of D_act (sec. 2) and the README error budget [doc]; the registered
  rule 6 output [data]; rule 2 having no value as written [doc]. Neither R(B), D_act, D-infinity nor a comparison of
  methods was seen. Claude computed the values at c = 1/4 before the decision and showed them (fp32: se_at_64 /
  D-infinity up to 0.0269, standard error over E up to 0.0417 at 1,024; bf16 fails rule 1 there too) [data]; recorded
  as it happened. The change touches design numbers only (|E|, probe counts), not a target, hypothesis or criterion.
  Rule 1 stays fp32 from the cost job (it fails for bf16 at c in {1, 4} and at 1/4) and is not re-evaluated.
- Two inferences under the decision are not measured: (6) the true ĉ, if below 1/4, gives noise-to-D-infinity ratios
  no larger than at 1/4 (quadratic model A(c) = c a − c² b / 2 【推測】); (7) 64 probes reach σ_part (0.0269 against
  0.0289 from 7 df). Decided by the user (08:41, 08:44 EDT): a ĉ scan measures them before the scored
  pre-registration (sec. 18.1). The user asked at 09:07 EDT that every decision carry its basis.

### 18.1 The ĉ scan (decided 08:44-09:22 EDT, all as Claude recommended; README "ĉ scan: setup" is its pre-registration)
| Setting | Value | Basis |
|---|---|---|
| Checkpoints | P5 8x B = 256, updates 5,110 and 10,220, four methods (one job per method) | rule 3's maximum at 1/4 is at u = 5,110 (SOAP, B = 16, 0.0269); the default-mode V3 spread differs strongly between the two (Muon B = 16: 0.024 at 10,220, 1.5e-5 at 5,110) [data] |
| C | {1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1} | ĉ at the lower end 1/4 in every whole-model cell [data]; a factor-2 grid gives three points around the maximum, so the scan can check whether the quadratic model describes A(c) there (R-C4''), the premise of the worst-case grid losses (36% at factor 4, 11.1% at factor 2, 2.9% at factor √2) [calc 【推測】] |
| B | 8, 16, 256, 4096; B_ref 16,384 and 8,192, n_ref = 8 | B = 8 is a spec sec. 3 grid value and appears in P6 E5 [doc]; rule 3 binds at the smallest B [data], the between-probe spread growing as B falls 【推測】 |
| Probes | 16 selection (i < 16) + 16 held-out (16 ≤ i < 32) per B | 15 df instead of 7: the 95% interval of a variance shrinks from 0.44-4.1x to 0.55-2.4x [calc]; i < 16 repeats the cost job's probes 0-15 in the selection role [doc, sec. 3] |
| Evaluation | fp32, whole model only, \|E_sel\| = \|E_eval\| = 1,024; `--big-eval 256 0.0625 8192 fp32` | rule 1 gave fp32 [data]; matrices are not decided for the scored runs (sec. 0) and `qkv` and `w1` would triple the evaluations (three targets instead of one) [doc, calc]; rule 2 checks its 1/√\|E\| projection at 8,192 [doc] |
| Left out | G, HVP, `wd_off`, process 2 | not inputs of rules 1-6 [doc]; determinism is sec. 19 [decision 09:04] |

- `probe_9a.py --process 1 --grid 8 16 256 4096 --n-sel 16 --n-held 16 --c 0.015625 0.03125 0.0625 0.125 0.25 0.5 1
  --matrices --e-sel 1024 --e-eval 1024 --g 0 --h 0 --b-ref 16384 --n-ref 8 --precisions fp32 --wd-off-b --big-eval
  256 0.0625 8192 fp32`, no `--timing`.
- Names: Slurm job `exp02-probe-9A-scan-<method>`; W&B group `exp02-probe-9A-scan` and run
  `exp02-probe-9A-scan_<method>_B256_ot8_s101_u<u>_j<job id>` (CLAUDE.md sec. 5); outputs
  `$PROJECT/exp02/probe9A_scan/<job id>/`; ledger `experiment = exp02`, `role = probe`.
- Estimate and caps from the code (cap 1.5 x, `--time` cap + 15 min); with the code's constants ~1.67 GPU-h per job,
  ~13.4 SU for four, caps ~20.1 SU 【推測】 (the independent reviewer's run of the estimator; the cost job used 0.71 of
  its estimate [data]). Charged to protocol sec. 13.1
  "Checkpoint と state 介入" (11.30 SU used [data]).
- Analysis `--costs-only --scan` over the four copies at once, pooled over all read checkpoints and cells (whole model,
  fp32); nothing per B, per c or per checkpoint is written except the checks, the times and the V3 differences
  (blinding: ĉ per B relates to R(B) under the quadratic model 【推測】; independent reviewer, 08:55 EDT):
  - (i) the smallest and largest ĉ over all cells and the numbers of cells with ĉ at 1/64 and at 1;
  - (ii) at the ĉ of each cell, the maxima over cells of se_at_64 / D-infinity and se_at_128 / D-infinity (grid B) and
    of the standard error over E of the probe-averaged A at 1,024 / D-infinity (grid B and reference sizes);
  - (iii) the largest ratio, over checkpoints, of the measured standard error over E at 8,192 (B = 256, c = 1/16) to
    its 1/√|E| projection from 1,024;
  - (iv) R-C3 counts: the cells where the value at ĉ is at most the value at c = 1/4, for se_at_64 and for the standard
    error over E, and the cells with ĉ = 1/4 (not applicable);
  - (v) R-C4'' (the shape of A(c) near its maximum; decided 09:31 EDT, replacing R-C4' of 09:22 and R-C4 of 09:07):
    for each cell, the mean A over the held-out probes on E_eval as a function of c is fitted by least squares with
    A(c) = α c − β c² / 2 (two parameters, no intercept, since A(0) = 0) on the grid maximum and its two neighbours.
    A cell is "fit not available" if the maximum is at an end of C, if β ≤ 0, or if c* = α / β lies outside the two
    neighbours. With three points and two parameters one degree of freedom is left, so the residuals are multiples of
    one contrast k·Ā (k orthogonal to the two columns c and −c²/2 at the three grid values); the statistic of a cell
    is z = k·Ā / SE(k·Ā). At three grid values in a factor-2 progression k is proportional to (8, −6, 1), the same in
    every cell [calc]. SE(k·Ā) is the standard deviation of k·Ā over 2,000 bootstrap resamples (seed 20261023): the
    three grid points and k stay as chosen on the original data; each resample draws the held-out probe indices and the
    E_eval micro-batch indices independently with replacement and applies both to the matrix A_{i,m}(c) (the
    micro-batch mean of the first baseline L_E(w) minus that of the probe at w + c Δ_i, the inputs of `se_over_e`),
    because the three points share their probes and E. This two-way resampling counts the probe-by-micro-batch
    interaction twice and so slightly overstates the standard error, which leans towards "supported" [calc; recorded].
    z is counted only in the grid-B cells (16 held-out probes each); the reference cells (4 held-out batches, too few for
    a bootstrap: it would understate the standard error by about sqrt(3/4) and inflate |z| [calc]) enter the fit counts
    only. Written, pooled over cells: the numbers of cells with and without a fit (grid B and reference), the number of
    fitted grid-B cells and of those with |z| > 2, and the largest loss_sel = 1 − A_eval(ĉ_sel) / A*, with
    A* = α² / (2 β) and ĉ_sel the grid value chosen on E_sel (a ratio, so D_act is not readable).
    [calc; the quadratic model 【推測】]
  - Basis of the change (09:22 EDT): the R-C4 decided at 09:07 EDT compared the measured largest loss over cells with σ_part.
    Under the quadratic model the loss of one cell depends only on where c* falls between grid points; a loss ≤ 0.0289
    needs the best grid point within 0.83-1.17 x c*, about 49% of positions at factor 2 and 25% at factor 4, so over
    48 cells the rule would almost surely answer "factor 2 with a shortfall" before any measurement, and the scored
    checkpoints have their own c* [calc]. The spacing of the scored C is therefore decided in the sec. 9
    pre-registration from the worst-case losses, with R-C4'' checking the model they rest on.
  - R-C4'' criterion (09:31 EDT): the quadratic model is "supported" if at least 80% of the cells (grid B and reference)
    have a fit and at most 10% of the fitted grid-B cells have |z| > 2 (about 5% expected under the model) [judgement:
    80% and 10%; under a true quadratic about 14% chance of "not supported" by chance with ~40 cells, whose cost is only
    the finer grid; the cells share E_eval, so the counts are not independent (final review, 09:33 EDT)]. Supported: the
    sec. 9 pre-registration chooses the spacing from the worst-case losses (36% at factor 4, 11.1% at factor 2, 2.9% at
    factor √2) and the cost. Not supported: the worst-case table does not apply and the sec. 9 C uses factor √2, the
    finest candidate [judgement]. Basis of having a criterion now: without it the spacing would be chosen after seeing
    the scan (CLAUDE.md sec. 4.1) [doc]; the residual statistic accounts for the one degree of freedom and the shared
    probes and E of the three points [calc; second review, 09:25 EDT].
  - Recorded for the sec. 9 pre-registration (the user, 09:31 EDT): a fit-based choice of c (fit the selection probes,
    evaluate the held-out probes once at the fitted c*) would remove most of the grid loss for one evaluation more per
    probe, but changes the definition of D_act (sec. 2) and rests on the same quadratic model; R-C4'' is its check.
- Validity (sec. 5): V1, V2, V5 (flags its B), V7, V8; V3 within 0.242 (README rule 7) [doc]; a checkpoint failing
  V1, V2, V7, V8 or V3 is not read.
- Residual information: the pooled smallest and largest ĉ (i) show whether ĉ depends on B at all; R-C1 needs them, so
  this is accepted and recorded [judgement].

### 18.2 Implementation of the scan (Claude Code; together with sec. 19.2, decided 09:04 EDT)
- `probe_9a_runs.py`: a scan configuration (settings, checkpoint list, process-1 command, estimate and plan, copy
  list), the cost-job configuration unchanged.
- New scripts `probe_9a_scan.sbatch` and `probe_9a_scan_submit.sh`, modelled on the cost-job scripts (unchanged): the
  same refusals (clean tree, `scripts/` and `third_party/` equal to `f54abb7`, `probe_core.py` equal to `f1f4884`, the
  checkpoints present, no `exp02-` job in the queue, the check-only mode, the row total ≤ 360 SU), process 1 only,
  `TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0`, `CUBLAS_WORKSPACE_CONFIG` removed, `DRY_RUN`, and a closing V8 line that
  the analysis recognises (sec. 15 M1).
- `probe_9a_analysis.py`: `--scan` (with `--costs-only`) writes sec. 18.1 (i)-(v) and, per checkpoint, only its times,
  checks and V3 differences: the per-checkpoint `costs` block of sec. 16 J4 and 17 (`variance`, `se_over_E`,
  `c_hat_at_end`, `big_E`, `reference_rel_se` and the rest) is not written; a test asserts the exact set of output
  keys. Copies with process 1 only are expected (no `missing_processes` for process 2); the default-mode V3 tolerance
  is checked; a test passes a real scan job log through the analysis.
- `probe_9a.py` / `probe_9a_runs.py`: the run-name prefix follows the W&B group (`exp02-probe-9A-scan_…`), so that the
  run_id begins with its group (CLAUDE.md sec. 5); the cost-job names are unchanged.
- The scan runs `probe_9a.py` as changed for sec. 19: the review of the diff records that the process-1 path is
  unchanged, and the existing tests pass unchanged.

## 19. Deterministic probing of default-mode checkpoints (E9-(ii)) (decided 2026-10-23 09:04 EDT)
- Asked by the user (08:59 EDT) for P6 E9-(ii), before the sec. 9 pre-registration; charged to protocol sec. 13.1
  "Checkpoint と state 介入". Decided as Claude recommended (Qa-Qd, 09:04 EDT).
- Purpose: (a) whether probes on checkpoints made without `--deterministic`, computed in deterministic mode, repeat bit
  for bit (V3) with V4 = 0; (b) whether the Δ of the same probe differs between deterministic and default mode by more
  than the default mode's own run-to-run spread; (c) the time of each part in both modes on the same checkpoint.
- Expectations, not criteria 【推測】: (a) yes (determinism depends on the computation, not on how the checkpoint was
  made); (b) larger than the spread for SOAP, KL-SOAP and Muon, whose steps use fp32 matrix products that change with
  TF32 off; (c) gradients ~1.8x, fp32 evaluation ~1.0x, as in the cost job [data, across checkpoints].
- Facts: the cost job's default-mode V4 was exactly 0 at all 40 values (8 checkpoints, E_sel, E_eval, E_big, bf16 and
  fp32), so the default-mode spread is in V3 (Δ), not in V4 [data]; `train.py` refuses to resume a checkpoint made
  without `--deterministic` with `--deterministic` (train.py 80-83, 1087-1089), so there is no GPU T2 [doc].

| Setting | Value | Basis |
|---|---|---|
| Checkpoints | P5 8x B = 256, updates 5,110 and 10,220, four methods (one job per method) | the default V3 spread depends on the checkpoint (Muon B = 16: 0.024 vs 1.5e-5; KL-SOAP B = 16: 4.4e-3 vs 7.3e-4) [data]; the same as sec. 18.1 |
| Probes | B in {16, 256, 4096}, probes i = 0-3 of each B (sec. 3 spans), each computed twice in each mode | 12 repeat pairs per checkpoint and mode instead of 4 in the cost job [calc]; 4 probes per B [judgement: a systematic difference about twice the spread is expected to show 【推測】] |
| Compared | relative difference ‖Δ_a − Δ_b‖ / ‖Δ_b‖ for the whole model and block 3 `qkv` and `w1` | the pre-specified matrices (sec. 8 Q1) and protocol sec. 9 [doc] |
| Storage | the deterministic Δ of every probe (fp32, 33,460,992 parameters, 133.8 MB each; 96 files, 12.85 GB) on Ocean | ledger `model_parameters` [data]; Ocean 390 of 1,000 free on 2026-10-22 (`projects`, the unit probably GB 【推測】) [data] |

- Two processes per job (deterministic mode is never switched inside a process, sec. 4.4):
  - process D (deterministic: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(True)`, TF32 off,
    compile as the run, train.bin by memmap): per checkpoint V1; warm-up; each probe twice (V2 at each load; V3 bitwise
    recorded); the Δ of the first computation saved with its SHA-256; L_E(w) twice on the first 256 sequences of E_sel
    in bf16 and fp32 (V4, timed as sec. 16 J1; the evaluation time per sequence is taken from the second, since the
    first can include reading E from Ocean through memmap [data: in the cost job the first bf16 evaluation at u = 350
    took 0.017-0.020 s per sequence against 0.00068 at the second; fp32 and u = 375 were not slowed]).
    Batches are gathered before the timed gradient, as in process 1.
  - process N (the run's mode: TF32 on, not deterministic, train.bin in memory), after D: the same probes twice each
    (the default spread), L_E(w) twice as in D, and for each probe and each of its two computations the relative
    difference ‖Δ_N − Δ_D‖ / ‖Δ_N‖ to D's saved Δ (24 values per checkpoint); the N spread is ‖Δ_N,2 − Δ_N,1‖ /
    ‖Δ_N,1‖ (12 values per checkpoint). Whole model and block 3 `qkv` and `w1`.
  - A V3 or V4 failure in D is an outcome, not a stop: D records it and N runs. V1, V2, a non-finite state, V7 and V8
    stop as in sec. 5 and 13 E; a non-finite probe value flags its probe (V5). If D stops, N still runs its repeats and
    times, and the D-against-N differences of the missing probes are reported as "no D".
- Readings, fixed now:
  - R-D1: "deterministic probing of default-mode checkpoints repeats" iff every D repeat is bitwise and V4 = 0 at
    every checkpoint and method; otherwise the failing cases are listed.
  - R-D2' (decided 09:22 EDT, replacing the R-D2 of 09:04; per B since 09:29 EDT): per method, checkpoint, B and
    target (whole model, `qkv`, `w1`), ρ = (median of the 8 D-against-N differences of that B) / (median of its 4 N
    repeat differences), and the implied b / s = sqrt(2 ρ² − 1) (bias over spread). Recorded as "within the default
    spread" if ρ ≤ 1.2 (with b / s "not defined" if ρ < 1/√2), "undetermined" if 1.2 < ρ < 2, "systematic difference"
    if ρ ≥ 2 (b about 2.6 s or more). A zero N spread: "identical" if the D-against-N median is also 0, otherwise
    "systematic difference" (ρ = ∞). The summary per method and checkpoint is the most severe label over B and
    targets, in the order identical < within < undetermined < systematic; "no D" is reported separately. The maxima are reported next to the medians. Per B because the default spread differs by orders of
    magnitude between B (Muon u = 5,110: 1.5e-5 at B = 16, 1.9e-2 at B = 256; AdamW 5e-8 against 2.9e-4) [data]; the
    4 N pairs per B make each median coarse [judgement, accepted]. Where D stopped, R-D1 is "not determined" for that
    checkpoint and ρ uses the available pairs, with their count. Basis: if D were one more draw of N, ρ ≈ 1; if D
    were the noise-free centre, ρ ≈ 0.71; a bias b gives ρ ≈ sqrt(b² + s²) / (√2 s), so b = s, 2 s, 3 s give ρ ≈
    1.0, 1.6, 2.2 [calc, independent normal errors 【推測】]; the thresholds 1.2 and 2 are [judgement]. The R-D2 of
    09:04 EDT split at ρ = 1, where no difference already gives ρ near 1. No setting follows from R-D1 or R-D2; P6 E9
    decides.
- Names: Slurm job `exp02-probe-9A-det-<method>`; W&B group `exp02-probe-9A-det`, run
  `exp02-probe-9A-det_<method>_B256_ot8_s101_u<u>_<D|N>_j<job id>`; outputs `$PROJECT/exp02/probe9A_det/<job id>/`
  (the Δ files under `delta/`; kept until the record is committed; deleting them would be an exception to CLAUDE.md
  sec. 3 and needs the user's decision; otherwise they move to an `archive_*` folder).
- Estimate and caps from the code; Claude's estimate ~0.6 GPU-h per job, ~5 SU for four, caps ~7 SU 【推測】.
- Reading rule: only Δ differences, V3, V4 and times are read; no mean of A, D_act, R(B) or D-infinity is computed.

### 19.2 Implementation (Claude Code; together with sec. 18.2)
- `probe_9a.py`: a deterministic process for checkpoints made without `--deterministic` (without GPU T2), the saving of
  each probe's Δ, and a default-mode process that compares with saved Δ; existing paths unchanged (the existing tests
  pass unchanged). `probe_core.py` stays equal to `f1f4884`; if that proves impossible, the report proposes the change
  instead of making it.
- `probe_9a_runs.py`: the configuration of this job; new `probe_9a_det.sbatch` and `probe_9a_det_submit.sh` (D then N,
  N also when D records a V3 / V4 failure; the refusals of sec. 18.2).
- `probe_9a_analysis.py --det`: R-D1, R-D2' and the time ratios per part (same checkpoint and B), and the checks.
- The run-name prefix follows the W&B group (`exp02-probe-9A-det_…_<D|N>_…`).
