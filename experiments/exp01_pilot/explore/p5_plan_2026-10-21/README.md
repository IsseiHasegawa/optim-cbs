# P5 plan review: exploratory projections (2026-10-21)

Exploratory, not pre-registered. These scripts produced the numbers of section 3.3 of the plan review (project document
`claude/p5_plan_review_2026-10-21.md`, v8), which README "P5: setup" summarises under "What had been seen". They are
kept as the source of that section; no P5 rule reads their output.

- Decision record: `plan_review_v8.md` (the plan review v8, marked as decided).
- Input: the P3 point-evaluation curves of the 30 centre-LR runs at B = 16, 256, 4096 that P4 stage 1 read (Mac
  `logs/exp01_P3_r2/ckpt/<run_id>/eval_curve.jsonl`, 256 sequences in bf16). `load.py` takes the run list from
  `results/p4_stage1.json` (the other P3 runs in the folder are not used) and stops on a missing file or a SHA-256
  mismatch. On 2026-10-21 the scripts ran in Claude's workspace on a copy of the 30 files (30 of 30 equal); afterwards
  the paths were changed to the repository layout (environment variable `P3_CKPT` overrides the folder), the run list
  was taken from `p4_stage1.json` (independent review) and a printed label was renamed (V8 -> V3); the numbers are
  unchanged. Read with the user's permission of 2026-10-21 02:39 EDT.
- Run from this folder, e.g. `cd experiments/exp01_pilot/explore/p5_plan_2026-10-21 && ../../../../.venv/bin/python
  f_consistent.py`. `d_extrap256.py` needs scipy.

| Script | What it computes (plan review section 3.3) |
|---|---|
| `load.py` | Reads and checks the curves |
| `a_proxy16.py` | Projection (iii): the 8x rules applied to the 1x B = 16 centre runs by horizon fraction |
| `c_ratio256.py`, `c2_ratios.py`, `c4_ratio_combos.py` | Time ratio r at equal loss between methods at 1x B = 256 (centre runs; all run combinations) |
| `c3_doubling.py` | Loss drop per doubling of updates D and its shrink factor q at the end of the 1x constant-LR phase |
| `d_extrap256.py` | Power-law fits over three windows (discarded: unstable across windows) |
| `e_doubling_model.py` | Projection (i) with D: thresholds 1.51 / 5.45 / 3.03 / 3.71, the margins 0.094 and 0.252, delta at 8x |
| `f_consistent.py` | Projection (ii): each method's own D applied to all methods (12 variants): lowering, reach, time margin |
| `g_margins.py` | Projection (ii): whether the reference runs pass the loss margins 0.094 and 0.252 |
| `h_x4_q.py` | Per-run D and q; X4 under projection (ii) |
| `i_smallB.py` | X7: token fraction at the first reach of deep levels, B = 16 vs 256 |
| `j_bcrit_time_margin.py` | Bcrit needed to pass the time margin under the protocol sec. 2.2 model (a lower bound) |
| `k_margin_time_1x.py` | The 1x loss margins m_m as time factors near the 1x crossings at B = 256 |
| `l_noise_depth.py` | The two noise scales against depth: relative reach spread and loss differences (cross-job pairs) |
| `m_x6_interval_drop.py` | X6: loss drop per 8x point interval at updates 3,400-9,000; thresholds on the 3,472 basis |

Limitations: the curves end at the 1x decay start (update 2,298 at B = 256); every 8x number is an extrapolation
(【推測】), and the extrapolations disagree on several points (plan review section 3.3). The P3 runs are unclipped and
evaluated in 256 bf16; P5 runs are clipped and evaluated in all bf16.
