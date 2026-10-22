# P4-b and P4-d: method, fixed before the values are computed (Claude, 2026-10-22 18:47 EDT)

Exploratory, record only (notebook 2026-10-21 "Within P4"). No P4 rule, threshold or result changes. The user allowed
Claude to read `logs/exp01_P3*`, `logs/exp01_P4*`, `results/p3_*`, `results/p4_*` (2026-10-22 18:43 EDT).

What Claude had seen before fixing this method: README "P4: setup" and "P4: results" (the all-bf16 knee table, the
targets, sigma_m, m_m); notebook 2026-10-21, cause analysis (B = 16 first reaches target(0.25) at 2.0-5.5% of the
horizon on the P3 curves; d varies with the loss level). No P3-setting reach bracket of a reference run and no
B = 4096 pairing.

## Inputs (SHA-256 checked against `results/p4_verdict.json` "inputs")
- P3 curves: `logs/exp01_P3_r2/ckpt/<run>/eval_curve.jsonl` (kind "point"; 256 sequences, bf16, compile off) of the
  8 reference runs (round-2 centre runs at B = 16 and 256) and of the 4 round-2 centre runs at B = 4096.
- `logs/exp01_P4/reeval4096_49535830.jsonl` (all bf16, compile on; B = 4096 checkpoints 1-18 = updates 8-144).
- `logs/exp01_P4/jeval_49531803.jsonl` (checkpoints 1-10 of the 8 reference runs, compile off).
- Committed values: targets, sigma_m, the knee values (`results/p4_verdict.json`).

## Check of the re-implementation (before any new value is read)
- `reach`, `segment`, `outcome` are written again from `p4_check.py` (lines 425-436, 597-631; the Linux VM has no
  torch, so `p4_check.py` cannot be imported). From the J-eval all-bf16 rows they must reproduce the committed
  16 -> 256 segments and reaches of `p4_verdict.json` exactly (all three targets, four methods). If not, stop.

## P4-d: e on 16 -> 256 from the P3-setting curves
- The branch of README "P4: setup" step 5 that applies when the P3 setting is the chosen setting: S(B) = the reach
  bracket of the reference run on its P3 curve, at the P3-setting target (`targets["256 bf16"]`: p = 0.25 primary;
  0.15 and 0.5 recorded); e_min = ln(S16_above / S256_reach) / ln 16, e_max = ln(S16_reach / S256_above) / ln 16;
  delta_e = 2 ln(1 + sigma_m) / ln 16 with the committed sigma_m; interval [e_min - delta_e, e_max + delta_e]. A reach
  at the first point evaluation or not reached: not determined.
- Per method, the segment alone is labelled: "linear-scaling side" (low >= 0.8), "saturation side" (high <= 0.2) or
  "neither".
- Recorded, labelled as a mix of settings (option (c) of P-1, not chosen in P4; not a P4 result): the outcome function
  of step 5 applied to this 16 -> 256 interval together with the committed all-bf16 256 -> 1024 interval.
- Recorded: the P3-curve reach bracket next to the J-eval all-bf16 bracket for each reference run; the bracket width.

## P4-b: d at high loss (B = 4096)
- For each B = 4096 round-2 centre run and k = 1..18: d = loss(256 bf16, P3 curve point at update 8k) - loss(all bf16,
  re-evaluated checkpoint k). Sign and reference are Claude's choice: all bf16 is the only whole-dev value at B = 4096
  (stage 1: all bf16 minus all fp32 has range 0.0005). If several P3 points share an update, their losses must be equal;
  otherwise they are all reported.
- On the same basis, d for the J-eval rows: loss(256 bf16) - loss(all bf16) at checkpoints 1-10 of the 8 reference
  runs.
- Reported: d per point with the all-bf16 loss; per method min, max, mean; d against the all-bf16 loss level in bins of
  0.5 nats/token (both sources).
- Known difference: the re-evaluation ran with compile on, the P3 points with compile off (compile on minus off at most
  3.6e-5 in bf16 at checkpoint 5, stage 1).
- These values are exploratory. If P6 fixes a criterion for a cheaper evaluation setting (P6-3), they are part of
  "what had been seen".
