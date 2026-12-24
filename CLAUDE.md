# CLAUDE.md — working rules for this repository

Code, specs and records for the SOAP / KL-SOAP batch-response experiments.
Paper target: CPAL 2027, Proceedings Track: one submission deadline, 2026-12-05 23:59 AoE, abstract and full paper together on OpenReview; no separate abstract registration (organizers' reply, 2026-11-08).
Update (decided 2026-11-24 and 2026-11-29): the CPAL 2027 submission was dropped on 2026-11-24. Overall targets: experiments finished by 2026-12-15; first draft complete by 2026-12-31. These are targets, not gates (sec. 4.6).

Reply to the user in Japanese. Accuracy before speed.

## 1. Source of truth

| File | Role |
|---|---|
| `paper/GPU_EXPERIMENT_PROTOCOL_JA.md` | The experiment protocol (2026-09-15). The research design follows it: measured quantities, estimation, forbidden practices and stop conditions. Items it calls a starting proposal or candidate (the workload: model, data, horizon, batch range, how targets are chosen) may be changed to match related work or standard benchmarks (decided 2026-10-24). Cite as "protocol sec. X.Y". |
| `paper/MANUSCRIPT_DESIGN_JA.md` | The manuscript design: the central question and what may be claimed. |
| `specs/expNN/N-M.md` | The implementation spec for one work item. This is what you implement. |
| `notebook/YYYY-MM-DD.md` | Dated record of what was done and why. Template: `notebook/TEMPLATE.md`. |
| `experiments/expNN_name/README.md` | One page per experiment: pre-registration and final result. |

`Experiment_plan.md` was deleted on 2026-10-11. Do not look for it and do not reinstate it.

Updated research (decided 2026-10-27): the central question and the claims follow the v2 draft (`paper/paper_en.tex`, `paper/paper_parts/v2/`) and the mentor's 2026-10-27 direction (project doc `claude/research_update_2026-10-27.md`). `paper/MANUSCRIPT_DESIGN_JA.md` and the question-specific parts of the protocol were written for v1 and are not referenced until they are revised; the protocol's question-independent rules (pre-registration, no post-hoc reselection, stop conditions, recording) still apply. Materials that do not fit the v2 draft (the v1 manuscript and its Japanese explanation, `paper/archive/`, `paper/notes/`, and the 2026-09 files directly under `paper/research/`; `paper/research/v2/` is current) are not referenced.

If a spec and the protocol disagree, stop and ask. Do not resolve the conflict yourself.
If the protocol and related work or a standard benchmark disagree, stop and ask: the chat lays out the evidence and the user decides.

## 2. Division of work

| Step | Where | Who |
|---|---|---|
| 1. Explain the experiment (purpose, why, RQ/hypothesis, input, output, criteria) | chat | Claude (chat) |
| 2. Write the spec | `specs/` | Claude (chat) |
| 3. Implement | this repository | Claude Code |
| 4. Review before running: does the code reflect the spec and the protocol? | chat | Claude (chat) |
| 5. Run on Bridges-2 | Slurm | the user |
| 6. Explain the result (what it shows, what it does not) | chat | Claude (chat) |
| 7. Record | notebook, W&B, ledger | Claude (chat) drafts, the user commits |

No job is submitted before step 4 passes. Claude Code's part is step 3.

## 3. Implementation rules

- Implement exactly what the spec says. Work outside the spec's scope is proposed in the report to the
  chat, not done.
- One work item = one branch, merged into `main` with `git merge --no-ff` (no pull request: single-person
  repository, the review is step 4 in the chat; decided 2026-10-12). Never squash or rebase a merged branch:
  the notebook cites its commit hashes. Branch name `feat/<item>-<short-name>`, e.g. `feat/0-1-split-soapcbs`.
- Change one thing at a time in any comparison that claims a cause, so cause and effect stay traceable. Adopting or switching a baseline setup is done as one package and recorded with a diff table against the old setup; the old-versus-new difference is not attributed to any single factor (decided 2026-10-24).
- Run the spec's acceptance tests and report their output in the chat; the results are recorded in the
  experiment README or the notebook.
- Never edit files on Bridges-2. Edit on the Mac, commit, push, then pull on Bridges-2.
  Never pull while a job is running (a pull during job 46960441 put the wrong commit in a manifest).
- Do not change or delete existing results, logs, ledger records or W&B runs. Superseded material
  moves to `experiments/archive_*/`; invalid runs keep their records and are tagged, not removed
  (protocol sec. 12.2, 13, 16).

## 4. Recording rules

### 4.1 Pre-register every experiment
Write `experiments/expNN_name/README.md` and the notebook `setup` section — purpose, hypothesis,
variable changed, conditions held fixed, metrics, pass criteria, cost cap — and commit them
**before** the run. The commit date is the evidence that the criteria predate the result
(protocol sec. 6, 7.2, 12.2). Never switch between final loss, steps-to-target and wall-clock
after seeing the result.
For exp03, the pre-registration of each TODO is written in `experiments/exp03_track3_baseline/todo/todoN.md` and linked from the TODO list in that README; the linked file counts as the README for this rule (decided 2026-10-24).

### 4.2 Every number carries its source
Write the unit and the origin with the value: measurement date, Slurm job id, commit, and whether
it came from sacct, the ledger or W&B.
Example: `1,084,750 tokens/s (2026-09-25, job 47066180, commit 75e0ee0, W&B pilot-a1-throughput-v2)`.
SU is tracked from sacct (elapsed x 2 on H100); the `projects` display lags.

### 4.3 Labels
Every setting, number and claim carries one label:

| Label | Meaning |
|---|---|
| 【決定】 | Decided. Changing it needs a revision entry. |
| 【pilotで確定】 | The pilot's measurement fixes the value. A starting proposal is given alongside. |
| 【提案】 | Claude's proposal. Provisional until the user approves it. |
| 【未確認】 | Not verified; an assumption or a guess. |
| 【参考値】 | Measured with older code or settings. Never used for a pass/fail judgement. |

### 4.4 Before submitting a job
1. Changes committed and pulled on Bridges-2; no job currently running from this tree.
2. No null left in the required ledger fields (protocol sec. 13.2).
3. spent + caps of running jobs + caps of planned jobs + reserve <= remaining SU.

### 4.5 Separate what the result shows from what it does not
Every experiment record has a "what the results show and do not show" section. Protocol sec. 15
maps completed evidence to what may be written; that section is how it gets filled. Do not report
a correlation as a cause.

### 4.6 Gates are events, not dates
Applies to every study, stream and chat in this research (decided 2026-11-29).
- Do not use a date or a time as a gate in a research design. A gate is a rule such as "do not open the values until <time>", "stop the runs at <time>" or "do not move to the next stage until <time>".
- Define every gate by an event, e.g. "all planned runs have finished" or "the previous stage's output is committed". When the previous stage is done, move to the next one at once.
- 2026-12-15 (experiments finished) and 2026-12-31 (first draft complete) are overall targets only. Never use them as a wait inside the work.
- Define the stopping rule (the rule that keeps us from stopping when the results look good) as "all planned runs have been run", not as a time.
- A date gate already written in a pre-registration is replaced only by a revision entry that is written and approved before anyone sees the values it governs (protocol sec. 6, 7.2).

## 5. Naming

The experiment id appears in four places and must match:

| Place | Example |
|---|---|
| Folder | `experiments/exp01_pilot/` |
| W&B group | `exp01-pilot-P1-r1`; run `{group}_{method}_B{batch}_ot{ot}_s{seed}` |
| Ledger fields | `experiment=exp01`, `role=pilot` |
| Branch | suffix is the work item, e.g. `feat/0-1-...` |

Exception for exp03 TODO1 (Track 3 reproduction, decided 2026-10-24, spec 10-1 revision 1): Track 3 has no overtraining multiple and the #36 code has no seed, so the runs are named `exp03-baseline-todo1_muon36_r<rep>_j<jobid>`.

Exception for exp03 step 4 (batch sweep from TODO2 on, decided 2026-10-25, spec 10-2): the W&B group is `exp03-step4-todo<N>`; TODO2 runs are named `exp03-step4-todo2_muon36_<check>_<mode>_B<batch tokens>_K<steps>_j<jobid>` (`<check>`: orig, new, e25, origrep, new0, full; `<mode>`: det, prod). TODO3 onward keep `<method>`, `B<batch tokens>` and `K<steps>` and state the rest in their spec.

Exception for exp03 TODO3 (batch sweep of #36, decided 2026-10-25, spec 10-3): the W&B group is `exp03-step4-todo3`; one run per job, named `exp03-step4-todo3_muon36_B<batch tokens>_K<steps>_j<jobid>` (no `<check>` or `<mode>`: every run is the new code in the normal mode); `job_type` and the ledger role are `step4_sweep`.

Exception for exp03 TODO8 (MuonW with Dang et al.'s settings per batch, decided 2026-10-26, spec 10-5): the W&B group is `exp03-step4-todo8`; one run per job, named `exp03-step4-todo8_muonw_B<batch tokens>_K<steps>_j<jobid>`; `job_type` and the ledger role are `step4_sweep`; ledger `method=muonw_dang_tuned`.

Exception for exp03 TODO7 (the GNS probe of TODO8's first runs, decided 2026-10-26, spec 10-6): the W&B group is `exp03-step4-todo7`; one run per job, named `exp03-step4-todo7_gns_muonw_B<batch tokens>_K<parent run's K>_j<jobid>` (the pilot adds `_pilot`); `job_type` and the ledger role are `step4_gns`; ledger `method=muonw_dang_tuned`.

Exception for exp03 TODO11 (the 4.2 check, decided 2026-10-28, spec 13-3): the W&B group is `exp03-step5-check42`; one job measures both points, its run is named `exp03-step5-check42_muonw_j<jobid>`; `job_type` and the ledger role are `step5_check`; ledger `method=muonw_dang_tuned`.

Exception for stream M (MuonH, todo9, decided 2026-10-28, spec 11-1): the W&B group is `exp03-step5-muonh-s<stage>` (s0, s2, s3); runs are named `exp03-step5-muonh-s<stage>_<role>_B<batch tokens>_K<steps>_j<jobid>`. Stage 0 roles: `dang`, `rec37`, `det-orig`, `det-copy`, `recheck`, `timing`. `job_type` and the ledger role are `step5_muonh_s0` for the training runs (`dang`, `rec37`) and `step5_muonh_s0_<role>` with `-` written as `_` for the others (e.g. `step5_muonh_s0_det_orig`); ledger `method` is `muonh_dang_tuned` (Dang et al.'s settings) or `muonh37` (the #37 record's settings). Later stages fix theirs in their spec.
Stream M's time job (decided 2026-10-28, spec 11-3a) has the W&B group `exp03-step5-muonh-time`; its runs are named `exp03-step5-muonh-time_timing_B<batch tokens>_K240_j<jobid>`, and `job_type` and the ledger role are `step5_muonh_time`. The stage 0 role `timing` runs in this group, not in the stage 0 group. Ledger `method` may also be `muonh_dang_interp` (decision 15's 1/2x row, not Dang et al.'s values).
Stream M's stage 2 (decided 2026-10-29, spec 11-3b) has the W&B group `exp03-step5-muonh-s2`; its runs are named `exp03-step5-muonh-s2_lr_mu<level>_x<mult>_B<batch tokens>_K<steps>_j<jobid>` (the 1x LR runs) and `exp03-step5-muonh-s2_<sweep|repro>_mu<level>_B<batch tokens>_K<steps>_j<jobid>`, and `job_type` and the ledger role are `step5_muonh_s2_<lr|sweep|repro>`. Ledger `method` may also be `muonh_s2` (the `STAGE2` rows of spec 11-3b, not Dang et al.'s values). Its jobs are named `exp03-todo9-s2-<role>-mu<level>[-x<mult>]-B<batch tokens>-K<steps>` (the multiplier for lr only; the rerun of run 1 is `exp03-todo9-s2-rerun1`).
Stream M's stage 3 (decided 2026-10-30, spec 11-4a) has the W&B group `exp03-step5-muonh-s3`; a stage 3 run has no fixed B or K, so its runs are named `exp03-step5-muonh-s3_<role>_mu<level>_T<tokens>_j<jobid>` (roles `adapt_up`, `adapt_s1`, `simple`, `nocal_up`, `nocal_s1`, `rep_up`) and the check job's sub-runs `exp03-step5-muonh-s3_check_<sub-run>_j<jobid>`; `job_type` and the ledger role are `step5_muonh_s3_<role>`; ledger `method` is `muonh_s3`. Its jobs are named `exp03-todo9-s3-<role>[-mu<level>-T<tokens>]`.
Stream M's stage 3 on Anvil (decided 2026-11-18, spec 11-4c) replaces the job names of the line above: the fixed-batch runs are named `exp03-step5-muonh-s3_fixed_mu<level>_B<batch tokens>_K<steps>_j<jobid>` (role `fixed`, `job_type` `step5_muonh_s3_fixed`, ledger `method` that of the stage 2 setting); one job runs several runs, each with its own ledger, and is named `exp03-todo9-s3-b<NN>` (`<NN>` the number in `s3_submissions.jsonl`) or `exp03-todo9-s3-fixed-mu<level>-(a|b)[-r<n>]`.

W&B: entity `hasegawa01-allegheny-college`, project `soap-cbs`. `job_type` carries the ledger role.
The W&B run name is the `run_id` = run name + `_j<jobid>` (+ `_a<task>` in an array job), so a rerun of the same
configuration gets its own name (decided 2026-10-12, spec 0-2).

Exception for stream K (KL-SOAP-H, todo10, decided 2026-10-30, spec 12-2): the W&B group is `exp03-step5-klsoap-s<stage>` (s0, s2, s3); runs are named `exp03-step5-klsoap-s<stage>_<role>_B<batch tokens>_K<steps>_j<jobid>`. Stage 0 roles: `dang`, `rec19`, `det-orig1`, `det-orig2`, `det-orig3`, `det-copy`, `recheck`, `timing`. `job_type` and the ledger role are `step5_klsoap_s0` for the training runs (`dang`, `rec19`) and `step5_klsoap_s0_<role>` with `-` written as `_` for the others; ledger `method` is `klsoaph_dang_tuned` (Dang et al.'s settings), `klsoaph_dang_interp` (stream K decision 2's 1/2x row) or `klsoaph19` (the #19 record's settings). Jobs are named `exp03-todo10-s0-<unit>`. Later stages fix theirs in their spec.

Exception for exp03 TODO13 (E1: MuonH's momentum β widened, decided 2026-12-01, `experiments/exp03_track3_baseline/todo/todo13.md`): the W&B group is `exp03-step7-e1beta`; runs are named `exp03-step7-e1beta_<test>_muonh_B<batch tokens>_K<steps>_s<seed>_j<jobid>`; jobs are named `exp03-todo13-<test>`; `job_type` and the ledger role are `step7_e1beta_<test>`; ledger `method` is `muonh_dang`; branches are `feat/15-<n>-<short-name>`. The form of `<test>` (the codes of β and of the LR point) is fixed in spec 15-1.

Exception for exp03 TODO14 (Figure C, adaptive-batch training curves with seeds, decided 2026-12-04, `experiments/exp03_track3_baseline/todo/todo14.md`): the W&B group is `exp03-step8-figc`; runs are named `exp03-step8-figc_<cond>_mu<level>_s<seed>[_k<shift>]_B<batch tokens>_K<steps>_j<jobid>` (`<cond>`: adapt, q, x1, big4, big2, bbar, ramp, replay); jobs are named `exp03-todo14-<unit>`; `job_type` and the ledger role are `step8_figc_<cond>`, and the shifted-data-order set adds `_shift` and the ledger field `start_shard`; branches are `feat/16-<n>-<short-name>`. Spec 16-3 (decided 2026-12-06) fixes the rest: the ledger `method` is `muonh_figc`; `<unit>` is `<cond>-mu<level>-s<seed>[-k<shift>][-r<n>]` (`-r<n>` for the n-th rerun); `<batch tokens>` is the batch of q, x1, big2 and big4, b̄_int for bbar, and 131072 for adapt, ramp and replay; adapt runs have no `_K<steps>` (S_A is their result); Figure C's job files are `$PROJECT/runs/exp03/figc/jobs/<unit>.json`, its job directories `$PROJECT/runs/exp03/figc/<job name>_j<jobid>/`, and its closed records `$PROJECT/ledger/figc_closed/<run_id>.json`.

Exception for exp04 TODO1 (#36 reproduced on Colab Pro's A100 40GB, decided 2026-12-09, `experiments/exp04_small_scale_colab/todo/todo1.md`, spec 17-1): the W&B group is `exp04-colab-todo1`; a Colab run has no job id, so one trial is one W&B run named by its run_id, `exp04-colab-todo1_muon36_r<rep>_a<attempt>` (the memory check: `exp04-colab-todo1_memcheck_a<attempt>`), `<attempt>` counting the trials of the same rep; `job_type` and the ledger role are `memcheck` or `colab_repro`; the ledger has `experiment=exp04` and `method=muon_track3_36`; a trial's ledger is `/content/exp04_runs/<run_id>/ledger.json` on the Colab disk and `<run_id>/ledger.json` in the Drive folder `MyDrive/optim-cbs/exp04/todo1/`, and is copied at the end into `experiments/exp04_small_scale_colab/results/todo1_records/`; branches are `feat/17-<n>-<short-name>`.

Exception for exp04 TODO2 (timing of the small #37 MuonH model on Colab Pro's A100 40GB, decided 2026-12-12, `experiments/exp04_small_scale_colab/todo/todo2.md` revision 1): the W&B group is `exp04-todo2`; one trial is one W&B run named by its run_id, `exp04-todo2-<run>_a<attempt>` (`<run>`: b524k, b65k; `<attempt>` counts the trials of the same run, failed starts included), which is also the W&B id; `job_type` and the ledger role are `timing`; the ledger has `experiment=exp04` and `method=muonh37_l<layers>_d<width>` (`muonh37_l8_d384`); a trial's ledger is `/content/exp04_runs/<run_id>/ledger.json` on the Colab disk and `<run_id>/ledger.json` in the Drive folder `MyDrive/optim-cbs/exp04/todo2/`, and the check writes `check/todo2_timing_<UTC time>.json` and `.md` there; the branch is `feat/exp04-todo2-timing`.

Exception for exp04 TODO3 (the base run of the small #37 MuonH model, its target val loss and the estimates during training, on Colab Pro's A100 40GB, decided 2026-12-12, `experiments/exp04_small_scale_colab/todo/todo3.md` revision 1): the W&B group is `exp04-todo3`; one trial is one W&B run named by its run_id, `exp04-todo3-<run>_a<attempt>` (`<run>`: base; `<attempt>` counts the trials of the same run, failed starts included), which is also the W&B id; `job_type` and the ledger role are `base`; the ledger has `experiment=exp04` and `method=muonh37_l<layers>_d<width>` (`muonh37_l8_d384`); a trial's ledger is `/content/exp04_runs/<run_id>/ledger.json` on the Colab disk and `<run_id>/ledger.json` in the Drive folder `MyDrive/optim-cbs/exp04/todo3/`, with the estimate records `cbs_train.jsonl`, `cbs_events.jsonl` and `cbs_summary.json` beside it in both places; the check writes `check/todo3_base_<UTC time>.json` and `.md` there; the branch is `feat/exp04-todo3-base`.

Exception for exp04 TODO4 (the batch sweep of the small #37 MuonH model to the target val loss 3.89389, on Colab Pro's A100s, decided 2026-12-13, `experiments/exp04_small_scale_colab/todo/todo4.md` revision 1): the W&B group is `exp04-todo4`; one trial is one W&B run named by its run_id, `exp04-todo4-b<batch tokens>_k<K>_s<seed>_a<attempt>` (`<attempt>` counts the trials of the same run, failed starts included), which is also the W&B id; `job_type` and the ledger role are `sweep` (runs of the K rule), `sigma` (the run that measures sigma) or `seedrep` (runs of the seed rule); the ledger has `experiment=exp04` and `method=muonh37_l8_d384_sqrtkappa`; a trial's ledger is `<run_id>/ledger.json` in the Drive folder `MyDrive/optim-cbs/exp04/todo4/`, the plans are in `todo4/plan/` and the analysis outputs in `todo4/check/`; the branch is `feat/exp04-todo4-sweep`.

Exception for exp05 TODO1 (the one-step CBS on a small MLP, run on the Mac's CPU, decided 2026-12-16, `experiments/exp05_onestep_cbs/todo/todo1.md`): the W&B group is `exp05-todo1`; a Mac run has no job id, so one trial is one W&B run named by its run_id, `exp05-todo1-<part>_s<seed>_a<attempt>` (`<part>`: check, main; `<attempt>` counts the trials of the same part and seed; a resumed trial keeps its number), which is also the W&B id; `job_type` and the ledger role are `check` or `main`; the ledger has `experiment=exp05` and `method=muonh_muon_mlp`; a trial's ledger is `logs/exp05_todo1/<run_id>/ledger.json` (outside git); the branch is `feat/exp05-todo1-mlp`.

Exception for exp05 TODO2 (a way of measuring the one-step CBS that can also be used on a language model, tried on TODO1's MLP, run on the Mac's CPU, decided 2026-12-17, `experiments/exp05_onestep_cbs/todo/todo2.md`): as for exp05 TODO1, with the W&B group `exp05-todo2`; the run_id and W&B id `exp05-todo2-main_s<seed>_a<attempt>`; `job_type` and the ledger role `main`; `method=muonh_mlp_chunks`; the ledger `logs/exp05_todo2/<run_id>/ledger.json` (outside git); the branch `feat/exp05-todo2-method`.

Exception for exp04 TODO5 (MuonH with momentum β 0.95 and without it, β 0: steps to the target val loss 3.89389 by batch and the CBS of each, Figure A at small scale, on Colab Pro's A100s, decided 2026-12-18, `experiments/exp04_small_scale_colab/todo/todo5.md`): the W&B group is `exp04-todo5`; one trial is one W&B run named by its run_id, `exp04-todo5-mu<β x 1000, 4 digits>_lr<LR_ref>_b<batch tokens>[_auxref]_k<K>_s<seed>_a<attempt>` (`<LR_ref>`: MuonH's LR at batch 524,288 to 4 significant digits, trailing zeros kept, with `p` for the decimal point, e.g. `mu0950_lr0p01800` for β 0.95 at 0.018; `_auxref` marks a run whose auxiliary AdamW keeps #37's LRs at every batch, a run without it has the AdamW LRs moved by sqrt(kappa); `<attempt>` counts the trials of the same run, failed starts included), which is also the W&B id; `job_type` and the ledger role are `lrscan` for stage 1, the LR search (the later stages' roles are fixed when they are requested); the ledger has `experiment=exp04` and `method=muonh37_l8_d384_mulr`; a trial's ledger is `<run_id>/ledger.json` in the Drive folder `MyDrive/optim-cbs/exp04/todo5/`, the plans are in `todo5/plan/` and the analysis outputs in `todo5/check/`; stage 1's branch is `feat/exp04-todo5-stage1`.

Exception for exp07 TODO1 (pilot stage 1 of the mentor's four-panel figure on Colab Pro+: times, sizes, GPU kinds and the implementation's tests on an A100 and an L4, decided 2026-12-22, `experiments/exp07_colab_abcd/todo/todo1.md` revision 5): the W&B group is `exp07-todo1`; one trial is one W&B run named by its run_id, `exp07-todo1-<role>_<polar>_mu<β x 1000, 4 digits>_b<batch tokens>_s<seed>_<gpu>[_<tag>]_a<attempt>` (`<role>`: gpucheck, timing, resume, mbfit, detprobe; `<polar>` and β name the line: `svd_mu0000` line 1, `ns5_mu0000` line 2, `ns5_mu0950` line 3; `<gpu>`: a100, l4; `<tag>`: u1, u2, r for resume and m64, m32, m16 for mbfit; `<attempt>` counts the trials of the same run, failed starts included), which is also the W&B id; the records that are not training runs are named `exp07-todo1-setup_<gpu>_a<attempt>`, `exp07-todo1-ns5gpu_a<attempt>`, `exp07-todo1-momtest_a<attempt>`, `exp07-todo1-esttime_p<8 or 32>_a<attempt>` and `exp07-todo1-drivecheck_<gpu>_a<attempt>`; `job_type` and the ledger role are the `<role>` (setup, ns5gpu, momtest, esttime and drivecheck for the records); the ledger has `experiment=exp07` and `method=muonh_l8_d384_<polar>_mu<β x 1000, 4 digits>`; a run's training folder is `/content/exp07_runs/<run_id>/` on the Colab disk and `<run_id>/` in the Drive folder `MyDrive/optim-cbs/exp07/todo1/`, and its ledger is `/content/exp07_supervisor/<run_id>/ledger.json` on the Colab disk and `<run_id>/supervisor/ledger.json` in that Drive folder; the check writes `check/todo1_<UTC time>.json` and `.md` there; `reserved_files.json` is in `MyDrive/optim-cbs/exp07/data/` and in `experiments/exp07_colab_abcd/data/`; the branch is `feat/exp07-colab-abcd`. The later stages fix their names in their own pre-registrations.

## 6. Files and folders

```
CLAUDE.md                     these rules
paper/                        protocol, manuscript design, manuscript
specs/expNN/                  implementation specs
soapcbs/                      library code (planned; not created yet)
scripts/                      entry points (train.py, check_correctness.py, eval_checkpoint.py, ...)
tests/                        pytest, CPU only
experiments/expNN_name/       README.md, *.sbatch, results/, figures/
experiments/archive_2026-09/  superseded job scripts (kept, not used)
notebook/                     YYYY-MM-DD.md, TEMPLATE.md
checks/                       the 2026-09-29 cluster-readiness checks (kept as they are)
third_party/                  soap.py (pinned); kl_opt.py is gitignored, fetched by script
                              modded_nanogpt/: Track 3 code taken unchanged from the record logs of
                              Modded-NanoGPT 4ea6b93, checked with its SHA256SUMS (spec 10-1)
```

Large files never enter git. They live on Ocean:
`$PROJECT/data/`, `$PROJECT/checkpoints/<run_id>/`, `$PROJECT/ledger/runs/<run_id>.json` (one file per run),
`$PROJECT/wandb/`.
Track 3 jobs (exp03) use `$PROJECT/runs/exp03/<job name>_j<jobid>/` as their working directory (one job may hold several runs), since the Track 3 code writes its logs relative to it (decided 2026-10-24, spec 10-1).

## 7. Commands and output to the user

- State the environment, the directory and the prerequisites for every command.
- Label terminals `Terminal 1`, `Terminal 2`, and say which one runs what.
- Say what output to check and what the normal state looks like.
- Flag destructive operations and anything that could alter an existing result.
- Avoid ambiguous referents; write a clear subject and predicate.
- Do not produce a large amount of output at once without being asked.

## 8. What the protocol forbids

Keep these in view while running experiments (they are the easiest to break by accident):

1. Keeping only the range where the preferred ranking appeared (sec. 6).
2. Switching the selection criterion after the fact (sec. 7.2).
3. Substituting the final step for a run that never reached the target (sec. 12.2).
4. Counting N probes as N training experiments (sec. 12.1).
5. Counting branches from a shared parent checkpoint as independent training seeds (sec. 9C).
6. Selecting, after the fact, only the layers where the effect appeared (sec. 9).
7. Changing the target while running confirmation seeds (sec. 12.2).

Immediate stop conditions for a cell: NaN/Inf, an invalid reference, a state-restore mismatch,
data duplication, an implementation inconsistency (sec. 13.3). A result that contradicts the main
hypothesis is not a reason to stop.

## 9. When to stop and ask

- The spec is unclear or disagrees with the protocol.
- A decision is needed that the spec does not cover.
- The work would need an experiment the protocol does not describe: report it with the reason,
  and do not run it until the user approves.
- A number or a claim cannot be verified: say what would have to be checked instead of asserting.
- An error appears: isolate the cause from the logs and the state first, list the possible causes
  and how to check each, and only then propose a fix.

## 10. Environment

- Bridges-2: `$PROJECT=/ocean/projects/cis260285p/ihasegaw`, Python `$PROJECT/envs/soap/bin/python`,
  repository at `~/soap-cbs` (pull only). GPU-shared, `--gpus=h100-80:1`, `--time` is required
  (omitting it stops the job after 1 hour; the limit is 48 hours).
- A second working tree on Bridges-2, `~/soap-cbs-repro` (pull only), is for the 1x reproduction jobs of #37 and #19
  only. While a TODO3 job is running or waiting, do not pull in `~/soap-cbs` (decided 2026-10-25, spec 10-3).
  It was never created: TODO4 and TODO5 stage (a) were moved unrun to `experiments/archive_2026-10/` (2026-10-28).
- A third working tree on Bridges-2, `~/soap-cbs-probe` (pull only), is for the TODO7 probe jobs and the 4.2 check
  (spec 13-3, TODO11) only. Both only read the saves, so their jobs may be submitted independently of the training
  jobs (decided 2026-10-26, spec 10-6; extended 2026-10-28, spec 13-3).
- A fourth working tree on Bridges-2, `~/soap-cbs-muonh` (pull only), is for the stream M (MuonH, specs 11-x, todo9)
  jobs, both training and save-reading jobs. While a stream M job is running or waiting, do not pull in it (decided
  2026-10-28, spec 11-1).
- A fifth working tree on Bridges-2, `~/soap-cbs-klsoap` (pull only), is for the stream K (KL-SOAP-H, specs 12-x, todo10) jobs, both training and save-reading jobs. While a stream K job is running or waiting, do not pull in it (decided 2026-10-29, rule 5 between the streams; spec 12-2).
- A sixth working tree on Bridges-2, `~/soap-cbs-s3` (a separate clone, pull only), is for stream M's stage 3 jobs (specs 11-4a to 11-4c, todo9), the check job included. Pull in it only while no stage 3 job is running or waiting; stage 2 stays in `~/soap-cbs-muonh` (decided 2026-10-30, decision 93).
- On Anvil, stream M's stage 3 jobs run from `~/soap-cbs-s3` (a separate clone, pull only; do not pull while a stage 3 job is running or waiting) and its tools (calib, recheck, spec 11-4d) from `~/soap-cbs-s3tools` (pull only, any time); when the job clone's tools need a fix while a stage 3 job is waiting or running, a new clone `~/soap-cbs-s3-<first 7 digits of its HEAD>` (pull only) is made and used instead (decided 2026-11-18, spec 11-4c).
- Charging: H100 = 2 SU per GPU-hour, L40S and V100 = 1. Main runs use H100 only
  (L40S measured 33.1% of H100 throughput on 2026-09-25, job 47066181).
- Mac: editing, tests and analysis.
- Versions pinned as of 2026-09-25: Python 3.12.14, torch 2.14.0+cu130, numpy 2.5.3, wandb 0.30.0,
  tiktoken 0.14.0, muon-optimizer 0.1.0 (KellerJordan/Muon@f98f1ca), SOAP nikhilvyas/SOAP@a1e5535.
- Bridges-2 `$PROJECT/envs/soap` also has matplotlib 3.11.2 (with contourpy 1.4.0, cycler 0.12.1, fonttools 4.67.0,
  kiwisolver 1.5.1, pillow 12.3.0, pyparsing 3.3.3), added 2026-10-15 for the analysis jobs; no other package changed
  (`pip freeze` before/after in `$PROJECT/envs/`). Training does not import it.
- NCSA DeltaAI (GH200, account `bjyc-dtai-gh`): TODO13 (E1) runs only on DeltaAI, from `~/soap-cbs-e1` (a separate clone, pull only; do not pull while an E1 job is running or waiting). On the Mac, E1 is edited in `~/Documents/soap-cbs-e1` (decided 2026-12-01, todo/todo13.md).
- Figure C (TODO14) runs on Anvil from `~/soap-cbs-figc` and its check jobs run on DeltaAI from `~/soap-cbs-figc` (separate clones, pull only; do not pull while a Figure C job is running or waiting). Stage 3's clone `~/soap-cbs-s3` is not used. The Mac working tree is fixed in spec 16-x (decided 2026-12-04, todo/todo14.md).
- On Anvil, Figure C's tools that only read the records (spec 16-5: verify, open, open-fix, wandb) run from `~/soap-cbs-figctools` (a separate clone, pull only, any time); the job clone `~/soap-cbs-figc` is not used for them (decided 2026-12-07, spec 16-5).
- On the Mac, exp07 (Figures A-D on Colab Pro+, `experiments/exp07_colab_abcd/`) is edited in `~/Documents/soap-cbs-exp07`, a worktree of the branch `feat/exp07-colab-abcd` made from main `16533d3`; `~/Documents/soap-cbs` (exp06) is not used for it. Its tests run with `~/Documents/soap-cbs/.venv/bin/python`, into which nothing is installed (decided 2026-12-22).
