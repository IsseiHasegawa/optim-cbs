# spec 0-6: KL-SOAP — fetch script, composite optimizer (KL-SOAP for block matrices, SOAP for embedding and norms), checks V1-V8

- Status: 【決定】 2026-10-12 (written by Claude, approved by the user; Q1 standard state_dict, Q2 in train.py).
- Scope: the last of five train.py specs (notebook 2026-10-12, "train.py work split").
- Decisions implemented: handoff D7 (routing candidate B; D7-3 one LR for both sides; D7-4 decay as each method's
  native form; verification V1-V9), D9 (D9-1 `using_klsoap=True`; D9-2 betas: KL-SOAP upstream and the shared long
  candidate L, SOAP side uses the KL-SOAP side's betas; D9-3 state in fp32; D9-4 clamping/damping/init_factor at
  defaults, clamping rate recorded; D9-5 LR range searched in the pilot), weight decay 0.1 (notebook 2026-10-12),
  and the decisions of 2026-10-12: A = fetch from GitHub with an explicit JSON fallback, B = checks in eager mode plus
  V3 compiled, C = bias-correction difference recorded, not changed.
- Protocol: sec. 3 and sec. 16 (v) (third-party code: pinned, verified, not redistributed), sec. 5 (routing table,
  moment details incl. bias correction, numerical stability incl. clamping), sec. 6.1 (correctness checks).
- Branch: `feat/0-6-klsoap`, from `main` (`32e804a`).
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Facts this spec relies on (read from `kl_opt.py` at a02e622, SHA-256 442d743e…, lines cited)

| Item | KL-SOAP (`kl_opt.py`, `using_klsoap=True`) | SOAP (`third_party/soap.py`) |
|---|---|---|
| First update of a parameter | builds state and preconditioner, then `continue`: no update, no decay (277-285) | same |
| Weight decay | after the update, `p += -lr*wd*p` (301-302) | same |
| Moments | `exp_avg`, `exp_avg_sq` in the rotated basis, re-projected when the basis changes (229-244, 329-331) | same idea |
| Bias correction | **none** (325-337) | **yes** (`correct_bias=True` default, 179-182) |
| Clamping | `eigen_sqrt_inv` clamped at `max(10, min(factor dim, 4000))` (118): 384, 1024 or 1152 for this model, never 4000 | none |
| 1-D tensors | preconditioner list is empty; the first step fails (90-91, 225) | handled (Adam-type) |
| Embedding 50,257 x 384 | no dimension limit: a 50,257 x 50,257 factor | one-sided (max_precond_dim 10,000) |
| `@torch.compile` | on `update_S`, `update_eigen_value`, the 2-D/3-D preconditioner updates (101, 107, 124, 167) | none |
| Constructor | prints its settings to stdout (65-81; no `{`, so the stdout record parse is unaffected) | silent |

## 2. What must NOT change

- Everything specs 0-2 to 0-5 protect. AdamW, SOAP and Muon runs compute exactly what they compute at `32e804a`
  (test T10).
- `kl_opt.py` is never modified and never committed (protocol sec. 16 (v); handoff D7): `third_party/kl_opt.py` is in
  `.gitignore`, and `train.py` refuses a file whose SHA-256 is not `442d743e516f7ed453e60d0502460ffdc744b8e1708dbdac56d4aef0929a9c1a`.

## 3. Changes

### 3.1 Fetch script — `scripts/fetch_kl_opt.py` (decision A)
1. Default: download `https://raw.githubusercontent.com/yorkerlin/KL-Methods/a02e6221556301cf84f9607c73f327910afb2b95/optim/kl_opt.py`.
2. `--from-json`: take the source text from `paper/experiments/results/soap_sources.json` (`klsoap.source`) instead,
   without network.
3. Either way: verify SHA-256 before writing; on mismatch write nothing and exit 1. Write `third_party/kl_opt.py`
   and print the source used (URL or JSON path), the commit and the SHA-256.
4. `.gitignore` gains `third_party/kl_opt.py`.

### 3.2 `--optimizer klsoap` in `scripts/train.py`
1. Import check like SOAP: the file exists and its SHA-256 matches, else stop with a message naming the fetch script.
2. Composite optimizer (routing candidate B, D7-1/2):
   - `KLOpt(params = blocks_2d, using_klsoap=True, cast_dtype=torch.float32, betas, eps, weight_decay,
     precondition_frequency, shampoo_beta=-1, init_factor=0.1, using_damping=False, using_clamping=True,
     max_clamp_value=4000, normalize_grads=False)`;
   - `SOAP(params = embedding + norm gains, betas, eps, weight_decay, precondition_frequency, max_precond_dim=10000)`
     (the klsoap run's LR, betas, eps, weight decay, precondition frequency and max_precond_dim, sec. 3.2.4 and D7-3;
     embedding one-sided, norm gains Adam-type, as in a SOAP run) [corrected by spec 0-8, 2026-10-15, to match the
     code, `train.py` 327-331];
   - both receive the same LR and the same betas (D7-3, D9-2); each steps exactly once per global batch.
3. The composite behaves as one `torch.optim.Optimizer` for the rest of `train.py`: `param_groups` lists both
   sides' groups (so the LR schedule of spec 0-3 scales both, D7-3), `zero_grad`, `step`, `state` (lookup by parameter
   over both sides), and `state_dict` / `load_state_dict` in the standard torch layout with global parameter indices,
   so that checkpoints, resume (spec 0-3), the diagnostics (spec 0-4) and `scripts/check_correctness.py`
   (`state_of`, `step_counters`) work unchanged. Q1.
4. Defaults (D9; one reference per method, notebook 2026-10-12): betas (0.9, 0.98) = `kl_opt.py` defaults (the paper
   tunes per method and gives no fixed value), weight decay 0.1 on both sides (same as SOAP), eps 1e-8, precondition
   frequency 10. `optimizer_config` records `defaults_source` and `bias_correction: {klsoap: false, soap: true}` (C).
5. Routing table: blocks_2d -> `klsoap`; `embed.weight` -> `soap` ("one-sided: 50,257 > max_precond_dim");
   norm gains -> `soap` ("1-D: Adam-type").
6. Spec 0-4 tables extended: `decay_order` klsoap "after the update" (both sides); `skipped_updates`: u = 1 on both
   sides; moment norms read `exp_avg`, `exp_avg_sq` on both sides.
7. Clamping rate (D9-4): every diagnostic step (spec 0-4 `--diag-every`), on the GPU without a host sync, the fraction
   of `eigen_sqrt_inv` entries of the KL-SOAP side equal to their cap `max(10, min(dim, 4000))`; interval mean and max
   at log points (`klsoap/clamp_fraction`), the run mean in the ledger. Read from the state; `kl_opt.py` untouched.

8. Basis refresh records (protocol sec. 6.2 "refresh time", sec. 14 "basis refresh time"): a klsoap run marks the
   steps at which the KL-SOAP side refreshed its basis (its state step % precondition_frequency == 0 after the step;
   both sides refresh at the same updates) and records the same timing fields as a SOAP run (refresh and plain
   optimizer-step medians, refresh count). [added 2026-10-12 after review, finding 1]
9. Compile state: the spec 0-2 `env` block records `TORCH_COMPILE_DISABLE` (the value, or null if unset), so eager
   runs of `kl_opt.py` (Mac, or a Bridges-2 fallback) are identifiable. [added after review, finding 2]

### 3.3 Where the composite lives
In `scripts/train.py`, next to `build_optimizer`. Q2.

## 4. Tests (CPU, Mac, no network) — `tests/test_klsoap.py`

All V-checks run in eager mode (compile disabled for `kl_opt.py`, decision B); V3 runs a second time compiled and is
reported as skipped if compilation is unavailable on the Mac.

| ID | Test | Pass condition |
|---|---|---|
| V1 | routing | every parameter is in exactly one side; KL-SOAP gets exactly the 2-D `blocks.*` weights; SOAP gets `embed.weight` and the 1-D gains; the tied embedding is counted once |
| V2 | inclusion | the composite with its KL-SOAP side replaced by SOAP equals a plain SOAP run (fp32, deterministic): weights and optimizer state identical after k steps |
| V3 | KL-SOAP side | given the same gradients, the composite's KL-SOAP side equals a standalone `KLOpt(using_klsoap=True, cast_dtype=float32, …)` on the same parameters (identical weights and state); eager, then compiled (skip allowed) |
| V4 | step count | after k global batches both sides' step counters are k-1 (first update skipped) and the KL-SOAP basis was refreshed at the expected steps (`step % 10 == 0`) |
| V5 | LR | at every step, every group of both sides has LR = base LR x the spec 0-3 multiplier; the two sides' LRs are equal |
| V6 | weight decay | from the same state and gradient (u >= 2), one update with wd 0.1 gives exactly (1 - lr x 0.1) x the weights of the same update with wd 0, on both sides (decay after the update) |
| V7 | resume | k steps, save, load in a new process, continue to 2k: weights and full optimizer state equal a 2k-step run (difference 0, fp32 deterministic); also `check_correctness.py --optimizers klsoap` passes its resume check |
| V8 | accumulation | `check_correctness.py --optimizers klsoap` passes its accumulation check (accumulated gradient = single pass; step counters equal) |
| T9 | guards | `train.py --optimizer klsoap` stops before training if `third_party/kl_opt.py` is missing or its SHA-256 differs |
| T10 | other methods | AdamW, SOAP, Muon: losses and weights bit-identical to `train.py` at `32e804a` |
| T11 | fetch script | with a local fake source: a correct SHA writes the file; a wrong SHA writes nothing and exits 1; `--from-json` reproduces the pinned file from `soap_sources.json` |
| T12 | clamping rate | on a state with a known number of capped entries, `klsoap/clamp_fraction` equals that fraction |
| T13 | diagnostics | spec 0-4 records exist for klsoap: categories, `decay_order`, `skipped_updates` (u = 1), moment norms from both sides |
| T14 | earlier specs | all spec 0-1 to 0-5 tests pass |
| T15 | refresh records | a klsoap run of 23 updates marks refreshes at u = 11 and 21 only, and the ledger has the refresh timing fields and count 2 [finding 1] |
| T16 | compile state in env | `env.TORCH_COMPILE_DISABLE` is "1" when the variable is set and null when unset [finding 2] |

V9 (a short GPU run with finite, decreasing loss) is part of pilot P1, not of this spec.

## 5. Acceptance
1. All tests pass on the Mac (`.venv`); V3-compiled passes or is reported as skipped with the reason.
2. `scripts/fetch_kl_opt.py` run once on the Mac from GitHub gives the pinned SHA-256. Done 2026-10-12 by the user:
   source raw.githubusercontent.com/…/a02e622…/optim/kl_opt.py, sha256 442d743e…, 18,328 bytes.
3. `git diff` touches only `scripts/train.py`, `scripts/fetch_kl_opt.py`, `tests/test_klsoap.py`, `.gitignore`, and
   one line of spec 0-2's T8 (`ENV_KEYS` gains `TORCH_COMPILE_DISABLE`: 3.2.9 deliberately extends the `env` block, so
   the expected exact key set changes; the strength of the check is unchanged). `kl_opt.py` is not in git.
   [revised 2026-10-12, implementation question]

## 6. Questions (settled by the user, 2026-10-12)
- Q1 **Decided: one standard torch `state_dict`** with global parameter indices, so checkpoints, the resume check, the
  diagnostics and `check_correctness.py` work unchanged. Rejected: nested per side (breaks `state_of`/`step_counters`),
  two files (changes the checkpoint format protected by spec 0-2).
- Q2 **Decided: in `train.py`** next to `build_optimizer`. Rejected for now: a new `soapcbs/` package (a refactor mixed
  into the last pre-pilot item); to be done after P1 as a behaviour-preserving change.

## 6a. Notes from the implementation review (2026-10-12)
- V3 compiled is skipped on the Mac: torch 2.14's CPU header `vec128_uint_aarch64.h` line 186 uses `uint`, which the
  Mac's Homebrew clang 23.1.3 rejects (an Inductor/toolchain issue, not `kl_opt.py`). The compiled path is first
  exercised on the GPU in pilot P1 (V9). If compilation fails there, `TORCH_COMPILE_DISABLE=1` runs it eagerly and
  the `env` block records it (3.2.9).
- On the Mac, KL-SOAP runs need `TORCH_COMPILE_DISABLE=1`.
- The composite is a duck-typed optimizer (not a `torch.optim.Optimizer` subclass); `step()` takes no closure.
- `optimizer_config` also records `klsoap_settings` (cast dtype, clamping, damping, init factor, …), so the hash covers
  every fixed setting (protocol sec. 14).

## 7. Out of scope
Choosing the KL-SOAP LR range and the long-memory candidate L (pilot, D9-2, D9-5); KL-Shampoo; matched-filter
controls (protocol sec. 8-2); the redistribution question of `soap_sources.json` (it contains the full source; to be
settled before the repository is ever made public).
