# spec 1-6: P1b stage 0 — optimizer-state analysis of the P1 checkpoints (SOAP and KL-SOAP, r1 vs r2)

- Status: 【決定】 2026-10-13 (written by Claude in the chat; the observation list O1-O4 and the summary thresholds
  0.9 and 1e-3 approved by the user before any of these quantities was computed).
- Why: P1 recorded a same-seed run-to-run difference that is much larger for KL-SOAP than for the other methods
  (README "P1: results", 1-C ③). The user chose option B (2026-10-13): find where it comes from before P2, in stages:
  stage 0 (this spec: existing checkpoints, no GPU), stage 1 (source of the differences), stage 2 (amplification).
  Stage 0 is descriptive: no pass/fail, no causal claim; it informs the design of stages 1-2, which are
  pre-registered after it. Not part of the protocol; approved by the user as an added diagnostic (CLAUDE.md sec. 9).
- Branch: `feat/1-6-p1b-stage0` (from main `0e1e48e`). Implementer: Claude Code. Reviewer: Claude (chat).

## 1. Facts this spec relies on

| # | Fact | Where |
|---|---|---|
| F1 | KL-SOAP mode update = exp_avg / (sqrt(exp_avg_sq) + eps) in the projected basis (Adam type, as SOAP); `eigen_sqrt_inv` enters only the basis computation, not the update | `kl_opt.py` 326-337 (`klsoap_update`), 196-245, 99-170; `train.py` 68-69 (`using_klsoap=True`) |
| F2 | Basis state per preconditioned 2-D parameter: `GG` (list, one matrix per side, or `[]` for a side not preconditioned) and `Q` (list of orthogonal matrices, or `[]`); KL-SOAP also `eigen_sqrt_inv`; both `exp_avg`, `exp_avg_sq` | `soap.py` 135-137, 220-223; `kl_opt.py` 89-96, 227, 242 |
| F3 | KL-SOAP runs use a composite optimizer: KL-SOAP for the block 2-D matrices, SOAP for the embedding and the norm gains | `train.py` 260-292, 327; handoff D7 candidate B |
| F4 | eps = 1e-8 for both methods | `train.py` 90, 95 |
| F5 | Checkpoints on the Mac: `logs/exp01_P1/ckpt/<run_id>/final.pt` for `soap` and `klsoap`, tags r1 and r2 (step 100; sizes equal to Bridges-2's) | P1 record |
| F6 | `per_tensor_diff` (`check_correctness.py` 94-110) and the per-tensor weight differences of Figure 4 (`figures/p1_fig4_weight_diff.csv`) | spec 1-4 |

Whether eigenvectors are the columns of `Q` must be read from `project` / `project_back` of each implementation and
stated in the report (do not assume).

## 2. What must NOT change
- No existing file. No GPU job. Inputs are read only.

## 3. The script: `experiments/exp01_pilot/p1b_stage0_state.py`
Inputs: the four `final.pt` of F5 (`--in-dir logs/exp01_P1`, `--j2-job 49111398`). Outputs: `results/p1b_stage0_state.json`,
and figures + CSV in `figures/` with the rules of spec 1-4 sec. 3.1 (titles, axis labels with units or
"dimensionless", r1/r2 or method told apart by colour and line style or marker, source line, layout check, English).
Map optimizer state to parameter names as `check_correctness.py` does (`optimizer_param_names`, `named_state`);
import, do not copy. For KL-SOAP, report the KL-SOAP part and the SOAP part separately (label `part`).

For every parameter with a basis, every side i with a non-empty `Q[i]`, in float64 on the CPU:
- **O1 basis agreement r1 vs r2.** M = |Q1ᵀ Q2| (Q1, Q2 the side-i bases of r1 and r2, eigenvectors as found in
  sec. 1). overlap_j = max_k M[j, k] for each eigenvector j of r1 (sign and order ignored). Report n, min, 5th
  percentile, median, mean, and the fraction with overlap < 0.9.
- **O2 eigenvalue spacing.** For each run separately: eigenvalues of the symmetrised `GG[i]` (`eigvalsh`), ascending;
  relative gap g_j = (λ_{j+1} − λ_j) / max(|λ_{j+1}|, 1e-300). Report n, min gap, median gap, the fraction with
  g < 1e-3, the fraction of λ <= 1e-12 · max λ, and λ_max / λ_min over the positive eigenvalues.
For every parameter with `exp_avg_sq` (both parts of both methods), for each run:
- **O3 second moment and update ratio.** fraction of entries with exp_avg_sq < eps² (1e-16, where eps dominates the
  denominator); ratio r = |exp_avg| / (sqrt(exp_avg_sq) + eps): max, 99.9th and 99th percentiles, median.
- **O4 by layer.** One table: parameter name, method, part, side, O1 summary, O2 summaries (r1 and r2), O3 summaries
  (r1 and r2), and the Figure 4 per-tensor weight difference of that parameter (from the CSV of F6, or recomputed with
  `per_tensor_diff`; they must be equal).
Every parameter and every quantity is reported; none is selected or dropped after looking.

### Figures
| File | Panels | x | y |
|---|---|---|---|
| `p1b_s0_o1_basis_overlap.png` | SOAP, KL-SOAP | parameter (state-dict order, group ticks as Figure 4), one marker per side | fraction of eigenvectors with overlap < 0.9 (dimensionless) |
| `p1b_s0_o2_gaps.png` | SOAP, KL-SOAP | parameter, per side; r1 and r2 | fraction of relative eigenvalue gaps < 1e-3 (dimensionless) |
| `p1b_s0_o3_ratio.png` | SOAP, KL-SOAP (both parts) | parameter; r1 and r2 | max update ratio r (dimensionless, log scale) |
Subtitle of each figure: "P1b stage 0, descriptive, not a criterion; state after 100 steps".

## 4. Tests: `tests/test_p1b_stage0_state.py` (CPU, synthetic tensors)
| # | What |
|---|---|
| T1 | O1: identical bases -> all overlaps 1; the same basis with permuted and sign-flipped columns -> all 1; a 45° rotation within a 2-D subspace -> two overlaps ≈ 0.7071, fraction < 0.9 = 2/n |
| T2 | O2: a diagonal GG with known eigenvalues -> known gaps, fraction, and count of tiny eigenvalues |
| T3 | O3: known exp_avg / exp_avg_sq -> known fraction below eps² and known ratio quantiles |
| T4 | O4: the weight difference read from the CSV equals `per_tensor_diff` on the same tensors; a mismatch is an error |
| T5 | Output: every parameter of a synthetic state appears in the JSON (none dropped); figures and CSV written with titles, labels and source line |

## 5. Acceptance
1. `pytest -q` from the root: all pass; the only skip is the known V3 compiled test.
2. `git diff --stat main` touches only the new script, the new test file and this spec.
3. Claude Code runs the script on the real checkpoints, opens every PNG (clipped or overlapping text), and reports
   stdout, the eigenvector orientation found in sec. 1, the JSON summary per method (not the full table), and the
   file list. It does not commit the outputs and does not interpret them.
4. Claude (chat) looks at every figure; the outputs are committed with the stage-0 record.

## 5a. Implementation review (Claude, 2026-10-13; decisions by the user the same day)
1. Claude Code's report: pytest 225 passed, 1 skipped (known V3 compiled); five deliberate faults each detected
   (the eps vs eps² fault only after T3 got a value between them); real run exit 0; layout OK.
2. Eigenvectors are the columns of `Q` in both implementations (`soap.py` project 255, project_back 323, eigh + flip
   361-365, QR 415-417; `kl_opt.py` project 352, project_back 370, eigh + flip 405-411, QR 452); `exp_avg` and
   `exp_avg_sq` are stored in the projected basis in both (`soap.py` 172, 186; `kl_opt.py` 325-337).
3. Claude (chat) opened the three PNGs (titles, axis labels, source line, no clipped or overlapping text) and
   recounted from `o4_table`: KL-SOAP has eigenvalues <= 1e-12 x max on 15 of its 80 block basis sides (mainly the
   `qkv` output side and the `proj` input side, increasing with depth, in r1 and r2), SOAP on none; the median
   best-match overlap of the block sides is 0.21 (SOAP) and 0.22 (KL-SOAP).
4. Details decided by Claude Code, all approved: part identified by `eigen_sqrt_inv` in the state (40 / 18,
   matching the param groups); eps read from each param group and squared in code; numpy default percentiles; O2 also
   records the numbers of gaps and of positive eigenvalues; the weight difference recomputed with `per_tensor_diff`
   (r1 reference) and required equal to the Figure 4 CSV (else exit 1); the source-line commit read from the four
   ledgers (one 40-hex commit), the "100 steps" from the checkpoint step, ledgers listed with sha256; arguments
   `--fig4-csv`, `--out-json`, `--out-dir` (an existing JSON is not overwritten, exit 2; figures are); figure design
   (state-dict order with group ticks; O1 sides by marker fill and offset in neutral black; O2 r1/r2 by colour and
   marker; KL-SOAP's SOAP-part parameters shaded; legends outside; O1/O2 y-range fitted, O3 log); O4 one row per
   (parameter, side), parameters without a basis one row with side null; per method x part min/median/max summaries;
   exit 1 on layout problems or input mismatches.

## 6. Out of scope
- Intermediate states (stage 2 saves checkpoints during training); AdamW and Muon (no basis); any change to
  `kl_opt.py`, `soap.py` or `train.py`; any causal conclusion.
