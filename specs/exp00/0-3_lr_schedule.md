# spec 0-3: train.py — LR schedule (warmup, constant, linear decay over the last fraction of the horizon)

- Status: 【決定】 2026-10-12 (written by Claude, approved by the user; Q1 (a), Q2 A', Q3 d).
- Scope: the second of five train.py specs (notebook 2026-10-12, "train.py work split").
- Decisions implemented: handoff `claude/handoff_2026-10-11.md` D4-1, D4-2, D4-3 (and D7-3: one multiplier for all groups).
- Protocol: sec. 4.3 (1x and 8x each define their own LR schedule), sec. 7.2 (a compressed screen schedule is a
  different experiment), sec. 8 (different schedules at 1x and 8x give different trajectories), sec. 13.2
  (`lr_schedule_hash` in the ledger), sec. 14 (the schedule is part of the run manifest; checkpoints keep the LR state).
- Branch: `feat/0-3-lr-schedule`, from `main` (`260b27c`).
- Implementer: Claude Code. Reviewer before any job: Claude (chat).

## 1. Purpose

Replace "linear warmup, then constant" with the D4 schedule, defined as a fraction of the horizon so that the same
fraction of the horizon has the same LR multiplier at every batch size. W, f and the final multiplier are fixed by
the pilot (【pilotで確定】); this spec only makes them arguments and records them.

## 2. What must NOT change

- Everything spec 0-2 protects (computation, checkpoint format, stdout record, ledger, naming).
- With `--decay-frac 0` (the default) the multiplier is exactly the current one: `min(1, (step+1)/W)` for W > 0,
  else 1. A run with the old arguments gives bit-identical losses and weights (test T8).
- One multiplier is applied to every parameter group (`base_lr * multiplier`), so group LR ratios are unchanged (D7-3).

## 3. Definition

Notation: B = `--global-batch` (sequences), L = `--seq-len`, P = measured parameter count, OT = `--horizon-ot`,
W = `--warmup-steps`, f = `--decay-frac`, m = `--final-lr-frac`, u = update number (u = step + 1, 1-based).

1. Horizon in steps: `S = round(OT * 20 * P / (B * L))` (Python `round`, half to even) when OT > 0, computed exactly
   with `fractions.Fraction(str(OT))`, not in floating point. Rounding is decided in sec. 6, Q1. The only exact half
   in the grid is 8x at B = 16 (326,767.5 -> 326,768).
2. Decay steps: `K = round(f * S)`; decay starts after update `S - K`.
3. Multiplier for update u:
   - warmup, u <= W: `u / W`;
   - constant, W < u <= S - K: `1`;
   - decay, S - K < u <= S: `1 - (1 - m) * (u - (S - K)) / K`, so the last update uses exactly m.
4. Validity (stop with an error before the model is built, except where P is needed: then before the first step):
   - `0 <= f < 1`; if f > 0 then m is given and `0 <= m <= 1`; if f = 0 then m must not be given;
   - `W + K <= S` when OT > 0 (warmup ends before decay starts);
   - OT = 0 (tests, throughput runs) allows only f = 0;
   - `--max-steps` defaults to S when OT > 0; a value above S is an error (a run never goes past its horizon);
     a value below S is allowed for roles `pilot` and `test` only (the schedule is still the full-horizon one);
     for roles `tune` and `confirm` it must equal S (Q2, option A').
5. A compressed screen schedule (protocol sec. 7.2) is expressed as a run with a smaller OT. It is a different
   experiment, and the run name already contains OT.

## 4. Changes to `scripts/train.py`

1. `lr_multiplier(u, W, S, K, m)` as a pure function of the update number (no `args` inside), and a helper that
   computes S and K from P, B, L, OT, f.
2. Arguments: `--decay-frac` (float, default 0), `--final-lr-frac` (float, default None). `--warmup-steps` unchanged
   (default 0). `--max-steps` becomes optional when OT > 0 (default S); still required when OT = 0.
3. Ledger and W&B config: a `lr_schedule` block `{shape: "warmup_constant_linear_decay", warmup_steps: W,
   decay_frac: f, final_lr_frac: m, horizon_steps: S, decay_steps: K, horizon_tokens: S*B*L}`;
   `lr_schedule_hash` = sha256 of that block. `planned_tokens` stays `max_steps * B * L`.
4. W&B: log `lr_multiplier` next to `lr` at every log point.
5. Ledger: `horizon_steps` (S), `horizon_fraction_reached` (= steps done / S, at the end) and `truncated`
   (= `max_steps < S`, known at the start). A run stopped early is never mistaken for a full-horizon run
   (protocol sec. 12.2: no final step in place of a target that was not reached). (Q2, option A')
6. Resume (Q3, option d): when `--resume` is given, every argument saved in the checkpoint (`args`) must equal the
   current one, except this allow-list of arguments that do not change what is computed: `run_id`, `run_tag`,
   `max_steps`, `resume`, `ckpt_dir`, `save_every`, `save_final`, `ledger_dir`, `est_gpu_hours`, `cap_gpu_hours`,
   `no_wandb`, `log_every`, `measure_skip`, `data_in_memory`. A mismatch stops the run before the first step and
   names the arguments. A checkpoint written before this spec has no `decay_frac` / `final_lr_frac`: they are read as
   0 / None. Branching to another batch from a shared checkpoint (protocol sec. 9C) is out of scope; it will add an
   explicit branch option and widen the allow-list in its own spec.

## 5. Tests (CPU, Mac, no network, no W&B) — `tests/test_lr_schedule.py`

| ID | Test | Pass condition |
|---|---|---|
| T1 | boundaries | multiplier = 1/W at u=1, 1 at u=W, 1 at u=S-K, m at u=S; strictly decreasing over the decay |
| T2 | same fraction, same multiplier | for B in {16, 64, 256, 1024, 4096} at 1x and 8x (P = 33,460,992, L = 1024, f = 0.1, m = 0.1): at fractions x in {0.5, 0.9, 0.95, 1.0} of the horizon, the multipliers differ across B by at most (1-m)/K_min + rounding (stated in the test) |
| T3 | S values | for P = 33,460,992, L = 1024: S at 1x = 40,846 / 10,211 / 2,553 / 638 / 160 for B = 16 / 64 / 256 / 1024 / 4096 (half-to-even rounding; changes if Q1 changes) |
| T4 | validity | each rule in sec. 3.4 rejects a bad combination before the first step, including `--max-steps` < S with role `tune` or `confirm`; the same is accepted with role `pilot` |
| T5 | resume continuity | a run of n steps, saved and resumed to 2n, applies the same multiplier at every update as one run of 2n steps |
| T6 | resume check | a different f, W, m, B, or lr stops before the first step and names the argument; a different `cap_gpu_hours` or `max_steps` (allow-list) resumes; a checkpoint without `decay_frac` resumes with f = 0 |
| T7 | ledger | the `lr_schedule` block is recorded and its hash equals `lr_schedule_hash`; different f gives a different hash |
| T8 | unchanged with f = 0 | losses and weights of a 5-step run with `--warmup-steps 2` equal those of `train.py` at `260b27c` |
| T9 | groups | with Muon's two groups (if `muon` is unavailable on the Mac, with AdamW's two groups), every group's LR equals base LR x multiplier at each step |
| T10 | spec 0-1 and 0-2 tests | still pass |
| T11 | truncation record | a pilot run with `--max-steps` < S has `truncated: true` and `horizon_fraction_reached` = steps / S; a full run has `truncated: false` and 1.0 |

## 5a. Acceptance
1. T1-T11 pass on the Mac (`.venv`).
2. `git diff` touches only `scripts/train.py` and `tests/test_lr_schedule.py`.
3. No GPU job is part of this spec; the schedule is first used on a GPU in pilot P1.

## 6. Questions (settled)

- Q1 Rounding of S. 653,535 sequences (1x) and 5,228,280 (8x) are not divisible by any B in the grid.
  (a) round to nearest: tokens differ from the horizon by at most B/2 sequences (at most +0.28% at B = 4096, 1x);
  (b) floor: never above the horizon (up to -0.35% at B = 4096, 1x; the handoff's D6-1 "159 steps" used this);
  (c) ceil: never below (up to +0.28%). **Decided (user, 2026-10-12): (a).**
  D6-1's 1x B = 4096 figure becomes 160 steps (handoff to be updated).
- Q2 `--max-steps`: **decided (user, 2026-10-12): A'** = default S, error above S, below S only for `pilot`/`test`,
  truncation recorded in the ledger (sec. 3.4, 4.5).
- Q3 Resume check: **decided (user, 2026-10-12): d** = every computation-relevant argument must match, with an
  allow-list (sec. 4.6).


## 7. Out of scope

Choosing W, f, m (pilot); evaluation points (0-5); checkpoint positions (sec. 9, decided together with f);
branching rules for sec. 9C; token-fixed memory (sec. 8-3).
