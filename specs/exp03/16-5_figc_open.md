# spec 16-5：Figure Cの照らし合わせ・値を開く道具・判定・表・図・W&B（TODO14）

- 状態：版1.3（2026-12-08、Figure CのチャットのClaude）。17節のE1〜E24（E5は取り下げ）はユーザーが2026-12-08 14:30 ESTに承認した。独立レビュー1回目（2026-12-07、`review_spec16-5_r1.md`）の指摘と、その指摘への決定R1-M4・R1-S6・R1-S7・R1-S8（ユーザーが2026-12-07 13:33〜17:11 ESTに承諾）を入れた下書き1.2を、2回目の独立レビュー（2026-12-08、`review_spec16-5_r2.md`）にかけ、その指摘を入れた。直しは18節。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo14.md`（改定2まで、SHA-256 `c5dcb1894a405e6a018e365cc068aea47b95ceaf58537bc0c54c739306ffc1e3`、commit `25169e6`）の7〜11・14〜16節。決定の記録`todo14_design/figC_design_decisions_2026-12-02.md`（事前登録が節名で引く記録）。
- 決めることの記録：`todo14_design/spec16-5_decisions_2026-12-07.md`（D1〜D12はユーザーが2026-12-07 10:55〜12:50 ESTに承認。R1-M4・R1-S6・R1-S7・R1-S8は13:33〜17:11 ESTに承諾）。このspecの「Dn」「In」「Jn」「R1-xx」はその記録の項。
- 参考の値（版3）：`todo14_design/16-5_reference_values_2026-12-07.md`、機械で読む`todo14_design/16-5_reference_values_2026-12-07.json`（SHA-256 `a8d1110c12f156fa7ac4d79b6bac5876d4a4232dcf4a1db59c6ea4424e0b34b6`、312,680 bytes）、参考のコード`todo14_design/16-5_reference_code_2026-12-07.py`（`cf6bfd0867b2480cd430aa542020b1c9773b5ae57bcf8834c10f244a2e6418c4`、14,414 bytes）。チャットのClaudeが道具とは別に計算した（D11の2。E13）。
- 前のspec：16-1（起動の道具。10節で照らし合わせ・判定の表・図を16-5とした）、16-3（記録の道具・状態の道具・Anvilのjob。改め3まで。10節でW&Bの送信を16-5とした）、16-4（投入の道具。`plan-status`の`ALL PLANNED RUNS ARE DONE`）。
- このspecの文書には、段階3・TODO12・Q2・Figure Cの結果の値（loss、T、θ、t0、判定の語）を書かない。
- ラベル：【決定】ユーザー承認済み、【確認】確かめた事実、【計算】、【推論】、【推測】、【未確認】。D1〜D12とR1-xxから来る文と、このspecを書くときに決めた17節のE1〜E24（2026-12-08 14:30 ESTに承認）は【決定】。

## 0. 作るもの（D1、R1-M4）
1. `scripts/track3_figc_open.py`（Anvil）：命令`verify`（3節）、`open`（4節。`DRY_RUN`あり）、`open-fix`（4-6）、`wandb`（10節）。
2. `experiments/exp03_track3_baseline/todo14_anvil_open.sh`（Anvilの包み。2-3）。
3. `scripts/track3_figc_figures.py`（Mac）：束から図と注を作る（9節）。
4. `tests/test_figc_open.py`・`tests/test_figc_figures.py`（CPUだけ。12節）。
5. `experiments/exp03_track3_baseline/todo/todo14_design/`に、決めることの記録と参考の値の3つのファイル（md・JSON・コード）を入れる。
6. CLAUDE.md 10節に1行（2-4）。
- 変えないもの：16-1〜16-4の道具・包み・jobのscript・テスト、段階3の記述の道具（読み込むだけ）、照合されるファイル。

## 1. 前提（確かめた事実。main `5b103bc`）
- 投入の道具`scripts/track3_figc_submit.py`【確認】：
  - `Ctx`（516行〜）は`R/inputs/`の`figc_inputs.json`・`figc_stage.json`を読む。`State(Ctx(a))`（564行〜）が計画した各run（鍵`(cond, level, seed, shift)`）の試みを集める。
  - 試み（`_attempts`、605〜652行）：`R/jobs/<unit>.json`のjobファイル1つが1つの試み。`submitted`か`recovered`の行が要る。ledgerはないこともある（`ledger`がNone）。`figc_submissions.jsonl`の`cancelled`・`no_ledger`の行をjob idで結ぶ。試みは`rerun`の順で、`retry_of`が前の試みの`run_id`。
  - `finished_attempt`（670〜678行）：最後の試みが`complete`（`SL.is_invalid`でない）か、`diverged`で`figc_holds.jsonl`の`finding`が`genuine_divergence`のもの。
  - `classify`（700〜728行）：`not_run`（`figc_not_run.jsonl`の行。理由は`a_failed_twice`・`a_diverged`・`x1_over_kmax`・`big_none`・`partner_failed_twice`・`removed_budget`）、`finished`、`failed_final`（基盤の理由の試みが2つ、`infra` 680〜691行）、`waiting`（そのほか）。`cmd_plan_status`（1307〜1328行）は`waiting`が0のとき`ALL PLANNED RUNS ARE DONE`を出す。
  - 定数：`LEVELS`・`MAIN`・`ADDED`・`SHIFT`・`SHIFT_J`・`X1_KMAX`・`BIG4_MAX`・`BIG2_MAX`（62〜67行）。「大」の決めは`R/inputs/figc_big_mu<ℓ>.json`（`result`が`big4`・`big2`・`none`。591〜599行）。
  - `shift_ks`（353〜366行）：`State.ks[level][seed]`は`j`・`n_T`・`k`。この`n_T`はshard 0から数えたn_T(0)、`k`＝`F.shift_k(j, n_T(0))`。
  - 相手（`adapt`でないrun）のjobファイルの`submission`（939〜988行）：`a_run_id`（元にしたAの試みの`run_id`）、`a_s3_steps_sha256`（そのAの`sweep/s3_steps.jsonl`のSHA-256）、`S_A`。ずらしの組では`shift_j`・`n_T`（n_T(0)）・`k`。`bbar`・`replay`では`b_lo`・`b_hi`・`n_hi`・`bbar_int`。`ramp`では`t0`・`c_star`（16-4の`simple_steps`で数えたstep数）・`c_star_minus_S_A`。`big`では`big_file_sha256`・`big_result`・`big_m2`。`run.steps`＝S_A。
  - `run-mark --invalid`（記録の道具 1089〜1105行）はledgerの状態を確かめずに無効の印をつける。`classify`は無効のledgerを`running`の確かめより先に扱う（718・728行）。
- 記録の道具`scripts/track3_figc_ledger.py`（改め3の後）【確認】：
  - jobの中のrunのフォルダは`<job_dir>/run`・`check_launch`・`check_partner`（76行）。開いてよいファイルは`OPEN_TOP`（81行）とrun dirの`figc_launch.json`・`figc_evals.json`・`figc_lr.jsonl`・`figc_plain.json`と`sweep/s3_steps.jsonl`（`is_open` 727〜736行）。
  - 閉じた記録`$PROJECT/ledger/figc_closed/<run_id>.json`（schema `figc-closed-record/1`、欄`run_id`・`final_val_loss`・`files`〔job dirの閉じたファイルのすべての`path`と`sha256`〕。`closed_files` 737〜751行、`_write_closed_record` 752〜769行）。
  - ledgerの`phase`（`short_check`で始まり、本番に入ると`production`。562〜567行・689行）と`closed_written`（閉じた記録を書いたら真。852行）。
  - ledgerの本番の欄（`production_result`、770〜801行）：`init_weights_sha256`・`n_evals`・`steps_done`・`tokens_read`・`copy_open`（段階3の写しは`{"hparams", "summary", "s3_summary"}`ごとの開いてよい欄。`n_probes`は`copy_open.s3_summary.n_probes`。705〜726行）・`nonfinite_step`、`ramp`の`steps_minus_target`。段階2の写し（`q`・`x1`・`big`）の`steps_done`は、写しの`summary.json`の`finished`が真のときだけ`last_eval_step`で、ほかはnull（788〜791行）。発散したq・x1・bigの`steps_done`はnull。
  - 改め3の`run-finish --recover`（1044〜1088行）で記録を書き直したrunのledgerには`finish_recovered`（commit、時刻、人、host、Slurmの標準出力、sacct、`production_end`、理由）がある。最初の4本のA（job 22587451〜22587454）がこれにあたる（notebook 2026-12-07）。
- 起動の道具`scripts/track3_figc_launch.py`の記録（spec 16-1 7節）【確認】：
  - `figc_launch.json`（128〜138行）：`run`（run fileの中身。`mult`・`tokens`・`steps`を含む）、`bbar`、`replay`、`start_shard`、`n_T`（shard kから数えたn_T(k)。ずらしのないrunではnull）、`plan`（`plan_path`・`plan_key`）、`init_weights_sha256`など。
  - `figc_lr.jsonl`（`bbar`・`replay`）：1行＝`{"step": k, "read_bbar": F.bbar_read(F.bbar(T, S_A), k), "lr": {"embed", "head", "scalar", "matrix"}, "betas": [β1, β2]}`（`wrap_steps` 359〜396行）。LRは`F.lr_betas(k, T, S_A, mult, cfs)`で、`cfs`は写しのoptimizerの`param_groups`の`cooldown_frac`（377行）。その値は`S3.ROW_1X`の`aux_cooldown_frac`（AdamWの3つの群）と`matrix_cooldown_frac`（MuonH）。
  - `figc_evals.json`（`{"eval_steps", "n"}`）、run dirの`figc_closed.json`（`adapt`・`ramp`だけ、`{"schema": "figc-closed/1", "plan_sha256"}`、権限600）。
- 共通の関数`scripts/track3_figc_common.py`【確認】：`bbar(T, S_A)`・`bbar_read(b, k)`・`bbar_batches(b)`・`bbar_values(T, S_A)`（87〜131行）、`lr_betas(k, T, S_A, mult, cooldown_fracs)`（132〜151行）、`replay_points(rows)`・`replay_check(points, T, S_A)`（154・177行）、`shard_count`・`shift_k(j, n_T)`（206・217行）、`setting_s2(level, mult)`（293行）。`bbar_values`の`b_hi`は`b_lo`＋65,536。
- 写しの記録【確認】：段階3の写しの`metrics.jsonl`の評価の行は`{"kind": "eval", "step", "tokens": read, "val_loss", "train_time_s"}`（`track3_muonh_s3.py` 555〜560行）。段階2の写しは`tokens`がstep×B（`track3_sweep_common.py`の`Recorder.eval`）。`s3_steps.jsonl`の行は`step`・`read`・`B_sched`・`B_actual`・`eta`・`betas`・`clock_s`など（`track3_muonh_s3.py` 912〜933行）。段階3の写しの開いてよい欄`OPEN_KEYS_S3`（94〜109行）に`n_probes`・`probe_seconds_median`がある。probeの秒の行は`cbs_events.jsonl`の`kind: "probe_step"`（閉じたファイル）。単純な増加の並びは`S3.simple_schedule`・`S3.simple_next`（16-4の`simple_steps` 883〜896行がこれで数える）。
- 段階3の記述の道具`scripts/track3_muonh_s3_describe.py`【確認】：`t_of(B)`（797行）・`c_of(B)`（813行）・`probe_points(rows, T)`（824行）・`run_time(role, x)`（849行）・`eight_consts()`（1242行）・`t8_of(B, k)`（1250行）・`run_time8(role, x, t81, k)`（1260行）。`run_time`のprobeの部分は`role`が`PROBE_ROLES`（`adapt_up`など）のときだけ。
- 1×などの行`scripts/track3_muonh_hparams.py`【確認】：`hparams(setting, batch_tokens)`（130行）の行の`ref_steps`。段階2の設定の名前は`F.setting_s2(level, mult)`。
- σ_Aの出どころ【確認】：段階3の正本の`out/summary.json`の`sigma_a`。nullのとき、事前登録（todo14.md 5節、R2-S1）の「そろった組だけの値」は`out/judge.json`の`sigma.partial.sigma_hat`（spec 11-4d-2a 補遺1 27行、`track3_muonh_s3_judge.py` 676〜698行）。組が1つもなければ`sigma.partial`そのものがnullで、`sigma.partial`が辞書なら`sigma_hat`は数（同692〜698行）。正本の記録`experiments/exp03_track3_baseline/results/todo9_s3_canon_sha256.txt`に、`out/summary.json`と`out/judge.json`の行（`<SHA-256>  out/summary.json`の形）がある。
- Anvilの入力【確認：notebook 2026-12-06の3節目・2026-12-07】：`$PROJECT/runs/exp03/figc/inputs/`に`s3_out_summary.json`（`15d68711…c245`）、`figc_inputs.json`（`74be14ec…12a5`）、`mybalance_20261207T051318Z.txt`、`figc_stage.json`（`0513258f…33e1`、段0）、`figc_big_mu0929.json`（`22d1760c…bc00`）。
- 名前（CLAUDE.md 5節）：W&B group `exp03-step8-figc`、runの名前は`run_id`、`job_type`はrole。

## 2. 名前と場所
### 2-1. Anvil（D1・D2）
- R＝`$PROJECT/runs/exp03/figc`（Anvilの絶対path `/anvil/projects/x-cis261753/runs/exp03/figc`）。入力は`R/inputs/`、開いた結果は`R/open/`、直した結果は`R/open/fix<n>/`（4-6）、開いた後の分析は`R/posthoc_<n>/`（D3の4）。
- ledger L＝`$PROJECT/ledger/runs`、閉じた記録CD＝`$PROJECT/ledger/figc_closed`、データ`$PROJECT/data/track3/fineweb10B`（16-4の`--data`と同じ）。
- 道具のclone：`~/soap-cbs-figctools`（新しく作る。pull only。読むだけなので、Figure Cのjobが待っている・走っている間もpullしてよい）。jobのclone `~/soap-cbs-figc`は使わない（D2の3）。
### 2-2. 新しい入力（D4の5）
- `R/inputs/s3_out_judge.json`：Macの`~/s3_tstar/20261201T170011Z/out/judge.json`を写したもの（権限600）。SHA-256は正本の記録の`out/judge.json`の行と同じこと。`sigma_a`がnullかどうかに関わらず、開く前に写す。`open`は、門（4-1）でいつもあることとSHA-256を確かめ、中身は`sigma_a`がnullのときだけ読む（S4）。
### 2-3. 包み`todo14_anvil_open.sh`（M5、S13、C8）
- 16-4の包み（`todo14_anvil_submit.sh`）と同じ確かめ：clusterがAnvil、cloneが`$HOME/soap-cbs-figctools`、cleanでHEADが`origin/main`に含まれる、`PROJECT`。Pythonは`$PROJECT/envs/soap/bin/python`を`env -u PYTHONPATH`で。
- 包みは自分のSHA-256を環境変数`FIGC_OPEN_WRAPPER_SHA256`で道具に渡す。道具はこれが自分のcloneの包みのファイルのSHA-256と同じことを確かめ、違えば拒む（16-4のE15と同じ形）。包みを通らない呼び出しを拒むため。
- 命令ごとに包みが渡す引数（利用者が渡すと拒む）：

| 命令 | 包みが渡す引数 | `DRY_RUN` |
|---|---|---|
| `verify` | `--root R --ledger-dir L --data DATA` | 拒む |
| `open` | `--root R --ledger-dir L --closed-dir CD --data DATA` | 受ける（環境変数`DRY_RUN=1`を道具へ渡す） |
| `open-fix` | `open`と同じ。利用者は`--reason TEXT`だけを渡す | 拒む |
| `wandb` | `--root R --ledger-dir L`（送るrunの一覧は束から読む。10節）。利用者は`--limit N`だけを渡せる | 拒む |

- `DRY_RUN`は包みと道具の両方が`open`以外で拒む（打ち間違えた`DRY_RUN=1 … open-fix`が本番で走ることを防ぐ。S2-3）。道具が試験のために時刻などを受け取る引数（`--now`など）を持つなら、包みはそれを利用者から受けると拒む（開いた時刻は証拠なので、偽の時刻を入れさせない）。
- `wandb`：包みは環境変数`WANDB_MODE`・`WANDB_DISABLED`があれば拒む。道具は`wandb.init`に`mode="online"`と`dir=$PROJECT/wandb`（CLAUDE.md 6節）を渡す（送ったつもりで送られないことを防ぐ。C2-3）。

### 2-4. CLAUDE.md 10節に足す行
- 「On Anvil, Figure C's tools that only read the records (spec 16-5: verify, open, open-fix, wandb) run from `~/soap-cbs-figctools` (a separate clone, pull only, any time); the job clone `~/soap-cbs-figc` is not used for them (decided 2026-12-07, spec 16-5).」
### 2-5. repo（D10）
- 結果：`experiments/exp03_track3_baseline/results/todo14_open/`（`figc_open.json`・`figc_bundle.json`・`tables.md`・`wandb_sent.jsonl`をAnvilの`R/open/`からそのまま写す。`open-fix`の結果は`fix<n>/`の形のまま写す）。
- 図：`experiments/exp03_track3_baseline/figures/todo14_figC.{pdf,png}`・`todo14_figS_replay.{pdf,png}`・`todo14_figS_dataorder.{pdf,png}`・`todo14_captions.md`。
- 開いた後の分析：`results/todo14_posthoc_<n>/`。
### 2-6. 道具の中の固定値（S11）
- 道具は次の値を定数として持ち、門（4-1）で照らす。値を変えるのはこのspecの改めだけ。
  - `todo14.md`（改定2）：`c5dcb1894a405e6a018e365cc068aea47b95ceaf58537bc0c54c739306ffc1e3`。事前登録を改めたら、このspecも改めて値を変える。
  - `figc_inputs.json`：`74be14ecd9f5839371d7256c1cf75292b9c56ada0e230245b70c1a50319012a5`。
  - `figc_stage.json`：`0513258f5ea13c4a1a5b43e58cddd61f7d56ace8eebb59e42b025177569933e1`。
  - 正本の記録の行の名前`out/summary.json`・`out/judge.json`（SHA-256は記録のファイル`experiments/exp03_track3_baseline/results/todo9_s3_canon_sha256.txt`から読む）。
  - 参考の値のJSON（`todo14_design/16-5_reference_values_2026-12-07.json`）：`a8d1110c12f156fa7ac4d79b6bac5876d4a4232dcf4a1db59c6ea4424e0b34b6`。

## 3. `verify`（D2、M1、M2、S18）
### 3-1. 試みの分け方と照らす範囲
- 16-4の`State`で読んだ計画した各runの試みを、表の上の行から順に、最初に当てはまる行に分ける（どの試みもちょうど1つの行に入る。E2・E3、M2-1）。

| 順 | 分け方 | 条件 | 照らすもの |
|---|---|---|---|
| 1 | 無効の試み | ledgerがあり`SL.is_invalid`（`status`に関わらない） | 照らさない。数だけ出す |
| 2 | 数える試み | `classify`が`finished`のrunの最後の試みで、`status`が`complete` | V1〜V5の当てはまるもの |
| 3 | 発散の試み | `classify`が`finished`のrunの最後の試みで、`status`が`diverged` | V1、V2・V3は`nonfinite_step`より前の行だけ、V4、V5 |
| 4 | 飛ばした試み | ledgerの`status`が`running` | 照らさない。数を出す |
| 5 | 途中の試み | ledgerの`status`が`failed`か`stopped_cap` | V1だけ（`init_weights_sha256`がnullでないとき） |
| 6 | 照らす物なし | ledgerがなく、`cancelled`か`no_ledger`の行がある | 照らさない。数だけ出す |
| 7 | 待っている試み | ledgerがなく、`cancelled`・`no_ledger`の行もない（squeueにある、始まっていない、記録なしに消えた） | 照らさない。数を出す |
| 8 | 分け方の食い違い | 上のどれにも当てはまらない（例：無効でない`complete`・`diverged`の試みが、`finished`のrunの最後の試みでない。16-4の道具だけでは起きない） | 不合格（照らしの名前V0） |

- 「飛ばした」の数＝4の試みの数＋7の試みの数。別に、`classify`が`waiting`の計画したrunの数（「待っているrun」）も出す。`open`の門（4-1の3）は、飛ばしたが0でV0の不合格が0であることを求める。待っているrunは4-1の2が止める。無効の試みと照らす物なしは門を止めない。

- 照らすファイルがない・読めない（数える試みと発散の試みで`s3_steps.jsonl`・`figc_launch.json`などがない）ときは、その照らしの不合格とする。
- 出すもの：照らし（V0〜V5）ごとに合格・不合格の数、分け方ごとの試みの数、待っているrunの数、照らさなかった数（3-4の「相手の欠けで照らさない」）、不合格の試みの`run_id`と照らしの名前。lossの値、計画のファイルのSHA-256、初期重みのハッシュの値は出さない。
- 誤り：道具の中のどの誤り（読めないファイル、思わない形）も捕まえ、ファイルのpathと照らしの名前だけを出す。中身の値は出さない。`verify`は何も書かない（S18）。
- 終了コード：0（不合格なし）、1（不合格が1つでもある。3-7）、2（拒む：包み、入力が読めない、clone、path）。
### 3-2. V1 初期重み
- 照らす範囲の試み（3-1）のうち`init_weights_sha256`がnullでないもののすべてで：同じseed（`seed`の欄）なら全条件・全試みで同じ値、seedが違えば違う値。数える試みと発散の試みでnullなら不合格（本番が始まったのにハッシュがない）。
### 3-3. V2 batchとtoken（S3、C7）
- `adapt`：`s3_steps.jsonl`の行の`step`が0から1ずつ続き、最初の行の`read`が0、各行の`read`が前の行の`read`＋`B_actual`、最後の`read`＋`B_actual`がT（`figc_inputs.json`の水準のT）、行の数が`steps_done`。
- `bbar`・`replay`・`ramp`のすべてで：`step`が0から1ずつ続き、最初の行の`read`が0、各行の`read`が前の行の`read`＋`B_actual`（C2-5）。
- `bbar`：`s3_steps.jsonl`の`B_actual`の列が`F.bbar_batches(F.bbar(T, S_A))`と同じ、行の数がS_A、tokenの合計がT。jobファイルの`submission.b_lo`・`submission.b_hi`・`submission.n_hi`が`F.bbar_values(T, S_A)`と同じ。
- `replay`：`B_actual`の列が、同じ水準・seed・ずらしの`adapt`の数える試みの`B_actual`の列と同じ（最後の端数を含む）。tokenの合計がT。
- `ramp`：`B_actual`の列が、そのrunの計画のファイル（jobファイルの`run.plan_path`、`run.plan_key`の値がt0の文字列）から作った並びと同じ。並びの作り方：B＝131,072から始め、各stepの前に`S3.simple_next(read, T, done, taus)`（`taus`＝`S3.simple_schedule(t0, T)`）の倍数だけBを2倍にし、`B_actual`＝min(B, T − read)（16-4の`simple_steps`の進め方を、最後のτの後もまとめずに1 stepずつ並べたもの。submit 883〜896行）。tokenの合計がT。`steps_done`がjobファイルの`submission.c_star`と同じ。`steps_done − run.steps`が`steps_minus_target`と同じ（差は不合格にしない）。
- `q`・`x1`・`big`（数える試み）：ledgerの`steps_done`がjobファイルの`run.steps`（S_A）と同じ、`batch_tokens`がjobファイルの`run.batch_tokens`、`tokens_read`＝`steps_done`×`batch_tokens`。発散の試みは`steps_done`がnullなので、V2は照らさない。
- ずらしの組：同じ水準・seedの`adapt`・`bbar`・`replay`の`figc_launch.json`の`start_shard`が同じで、`State.ks[level][seed]["k"]`と同じ。jobファイルの`submission.n_T`が`State.ks[level][seed]["n_T"]`（n_T(0)）と同じ。`figc_launch.json`の`n_T`（n_T(k)）は照らさない（数え始めが違う。T4はn_T(0)を使う）。
- 発散の試みは、`nonfinite_step`より前の行だけを照らす（行の数とtokenの合計は照らさない）。
### 3-4. V3 LRとβ（M3、C7）
- `bbar`と`replay`の`figc_lr.jsonl`：行の`step`が0からS_A−1まで（発散の試みは`nonfinite_step`の前まで）続く。各行で：
  - `read_bbar`が`F.bbar_read(F.bbar(T, S_A), step)`と同じ（`==`）。
  - 4つのLRと2つのβが`F.lr_betas(step, T, S_A, mult, cfs)`と相対10⁻¹²以内で一致（|x−y|≦10⁻¹²×|y|。y＝0ならx＝0）。`T`・`S_A`・`mult`は`figc_launch.json`の`run`の`tokens`・`steps`・`mult`。`cfs`＝`[S3.ROW_1X.aux_cooldown_frac] * 3 + [S3.ROW_1X.matrix_cooldown_frac]`。
- `replay`の各行が、同じ水準・seed・ずらしの`bbar`の数える試み（発散の試みなら`nonfinite_step`の前まで）の同じstepの行と相対10⁻¹²以内で一致。`bbar`が欠けなら、この照らしだけをしないで「相手の欠けで照らさない」の数に入れる。この数は門を止めない（「飛ばした」とは別。M2-2）。`replay`の各行は上の`F.lr_betas`の照らしをいつも受ける。
### 3-5. V4 計画のファイル
- `adapt`の数える試みと発散の試み：run dirの`figc_closed.json`の`plan_sha256`が、水準ごとにすべての試みで同じで、`figc_inputs.json`のその水準の`plan_path`のファイルの今のSHA-256と同じ。
- `ramp`の数える試みと発散の試み：`plan_sha256`が、jobファイルの`run.plan_path`のファイルの今のSHA-256と同じ。
- 計画のファイルは、SHA-256を計算するためだけに読み、中身を解かない（`ramp`のt0は3-3でjobファイルの指すファイルから読む。t0は投入の道具が書いたFigure Cの値で、段階3の値ではない）。
### 3-6. V5 相手とAの結びつき（M2）
- `adapt`でない数える試みと発散の試みのそれぞれで、jobファイルの`submission`が次を満たす：`a_run_id`が同じ水準・seed・ずらしの`adapt`の数える試みの`run_id`と同じ。`a_s3_steps_sha256`がそのAの`sweep/s3_steps.jsonl`の今のSHA-256と同じ。`S_A`と`run.steps`がそのAの`steps_done`と同じ。`big`では、`submission.big_file_sha256`が今の`R/inputs/figc_big_mu<ℓ>.json`のSHA-256と同じで、`submission.big_result`がそのファイルの`result`と同じ（C2-7）。
### 3-7. 開くファイルと落ちたとき
- 開いてよいファイル：16-4の`State`が読むもの（`R/`の記録、jobファイル、ledger）、`figc_inputs.json`・`figc_stage.json`、run dirの`figc_launch.json`・`figc_lr.jsonl`・`figc_evals.json`・`sweep/s3_steps.jsonl`・`figc_closed.json`、計画のファイル（SHA-256と、`ramp`のt0）。それ以外（CDの閉じた記録、`metrics.jsonl`、写しの`summary.json`・`s3_summary.json`・`cbs_events.jsonl`、console、`logs/`）は開かない。
- 不合格：CLAUDE.md 8節の「実装の食い違い」。新しいrunは出さず、出力をチャットに貼る。待っている・走っているjobは自動では取り消さない（D2の4）。途中の試みのV1だけが落ちたときは、原因を調べ、その試みが数えるrunに関わらないと確かめたうえで、ユーザーの判断で`run-mark --invalid`（理由つき）を打ち、notebookに書く（C2-16）。

## 4. `open`（D3・D4、R1-M4）
### 4-1. 開く条件（どれかが外れたら、閉じた値を読まずに終了コード2。M5、S4、S11）
1. 道具が自分で確かめる：包みのSHA-256（2-3）、cloneがclean（`git status --porcelain`が空）、HEADが`origin/main`に含まれる（`git merge-base --is-ancestor HEAD origin/main`）。`DRY_RUN`は`open`だけ。
2. 16-4の`State`で、計画したすべてのrunの`classify`が`waiting`でない（`ALL PLANNED RUNS ARE DONE`と同じ）。Figure Cのjob（名前が`exp03-todo14-`で始まる）がsqueueにない。
3. `verify`（3節）を同じ呼び出しの中で走らせ、不合格（V0〜V5）が0で、飛ばしたが0（無効の試み・照らす物なし・相手の欠けで照らさないは門を止めない）。
4. 固定値（2-6）：自分のcloneの`todo14.md`、`figc_inputs.json`、`figc_stage.json`のSHA-256が定数と同じ。`s3_out_summary.json`と`s3_out_judge.json`がどちらもあり、SHA-256が正本の記録の行と同じ。`figc_stage.json`の`stage`が`"0"`（I8。ほかの段なら拒む）。
4b. σ_Aと段階3の値（M2-6）：σ_Aを決め（4-3の規則）、T6に写す`s3_out_summary.json`の`fixed`・`configs`の欄を読む。どちらもFigure Cの閉じた値ではない。形が思うものでなければ（`sigma_a`が数でもnullでもない、`sigma.partial`がnullでも辞書でもない、辞書なのに`sigma_hat`が数でない、`fixed`・`configs`の鍵がない）拒む。読んだ値は画面に出さない。
5. 自己照合（R1-M4の5、M2-4）：参考の値のJSONのSHA-256が定数と同じ。判定の関数（5-0）で7つの世界（S-A〜S-G）を計算し、8節の判定の部分の鍵のすべてで、JSONの`results`と同じ（JSONにない鍵はnullとして照らす。数は|x−y|≦10⁻¹²×|y|、y＝0ならx＝0。語・null・真偽・整数の列は`==`）。版3のJSONの`results`には、8節の鍵のほかの鍵はない【確認：`run_xmje4j6sgmffgzrvkk932faaq3`】。
6. `R/open/`がない（4-5・4-6の例外を除く。C2-15）。
7. sacct（T5の時間の欄）を、閉じた値を読む前に取る：計画したrunのすべての試みのjob idで`sacct -X -n -P -j <ids> -o JobID,ElapsedRaw,NodeList,Start,End`（C5）。読めなければ拒む。
- `DRY_RUN=1`：1〜7を確かめ、合否と、読む予定のrunの数（数えるrun・発散・欠け）と、閉じたファイルの数と大きさの合計（時間の見込み、13節）を出し、何も書かず、閉じたファイルを開かない。閉じたファイルの数と大きさは、閉じた記録（`final_val_loss`を含む）を読まずに、job dirを記録の道具の`closed_files`と同じ歩き方で歩き、`lstat`だけで数える（C2-1）。全部のrunが終わる前でも走らせてよい（2が外れたと出る）。
### 4-2. 開いた記録（閉じた値を読む前）
- `R/open/`を作り（`exist_ok`なし。4-5の例外を除く）、`R/open/figc_open.json`を新しいファイルとして書く（`"x"`、権限600）：`schema` `"figc-open/1"`、開いた時刻（UTC、EST）、開いた人（`getpass.getuser()`）、host、道具のcommitと`track3_figc_open.py`・包みのSHA-256、`todo14.md`のSHA-256と`25169e6`、`figc_inputs.json`・`figc_stage.json`・`s3_out_summary.json`・`s3_out_judge.json`・参考の値のJSONのSHA-256、分け方を決める記録`figc_not_run.jsonl`・`figc_holds.jsonl`・`figc_removed.jsonl`・`figc_big_mu<ℓ>.json`（あるものすべて）のSHA-256（S2-5）、自己照合の結果（合格、照らした欄の数）、`verify`の結果の数、数えるrun・発散・欠けの`run_id`（欠けは鍵と理由）の一覧、W&Bに送るrunの一覧（10節）、sacctを取った時刻。
- 画面に、notebookに写す行を出す：「Figure Cの値を開いた：<EST>、<user>、todo14.md `c5dcb189…`（`25169e6`）、道具 <commit>」。
### 4-3. 読むもの（D4）
- 各計画したrunを`classify`で分ける：`finished`で`status` `complete`→数えるrun。`finished`で`diverged`→発散。`failed_final`→欠け（理由`infra_twice`）。`not_run`→欠け（`figc_not_run.jsonl`の理由）。
- 数えるrunと発散したrunの閉じた記録（CDの`<run_id>.json`）を読み、確かめる（違えば実装の食い違いとして終了コード1、それまでに書いたのは4-2の記録だけ。続きは4-6の`open-fix`）：
  1. `schema`が`figc-closed-record/1`、`run_id`が同じ。
  2. `files`のすべてのファイルの今のSHA-256が記録と同じ。
  3. `<job_dir>/run/sweep/metrics.jsonl`が`files`にある。その`kind: "eval"`の行のstepの列が、`figc_evals.json`の`eval_steps`と同じ。
  4. 数えるrun：`final_val_loss`が有限で、`metrics.jsonl`の最後の評価の行の`val_loss`と同じ値（`==`）、その行の`step`が`steps_done`と同じ。
- σ_A（D4の5、M2-6。4-1の4bで決める）：`s3_out_summary.json`の`sigma_a`が数ならσ_A＝その値（出どころ`sigma_a`）。nullなら、`s3_out_judge.json`の`sigma.partial`が辞書ならσ_A＝max(0.0013, `sigma.partial.sigma_hat`)（出どころ`partial`）、`sigma.partial`がnullなら0.0013（出どころ`none`）。σ_C＝0.0013。
- 段階3の値の表（7節のT6）：4-1の4bで読んだ`fixed`と`configs`から写す。
- 記録を書き直したrun（改め3）：ledgerに`finish_recovered`があるrunを、束と表で印をつける（7節、8節。E15）。
### 4-4. 書くもの（S5、E16）
- 5〜7節の計算をすべてメモリで行い、終わってから`R/open/tables.md`（7節）、最後に`R/open/figc_bundle.json`（8節）を書く（権限644）。束があることが「書き終えた」の印。束がなく`tables.md`だけがあれば、書き終えていない。
- 書き方（S2-4）：この節と4-2・4-6のファイルはすべて、同じフォルダの一時ファイル（`.<名前>.<pid>.tmp`、`"x"`）に書き、`flush`と`os.fsync`の後、`os.link(一時ファイル, 本名)`（本名があれば失敗する）で作り、一時ファイルを消す。途中で止まっても、書きかけの本名のファイルは残らない（一時ファイルは残りうる。名前で分かる）。
- 画面：T1（7節）の答えの文と、22の比べの語の行。
### 4-5. 一度だけ（D3の3）
- `R/open/figc_open.json`があり`figc_bundle.json`がないとき：`figc_open.json`の道具のcommitが今のHEADと同じなら、4-1の1〜5と7を確かめ直し、さらに4-7を確かめてから4-3・4-4を行う（4-2は書き直さない。前に`tables.md`があれば、それを消さずに`tables.md.<UTC>`の名前に移してから書く）。commitが違えば拒む（直したコードで続けるのは4-6）。`figc_bundle.json`があれば拒む。`R/open/`があり`figc_open.json`がない（4-2の前に止まった）ときは拒み、ユーザーが中身を確かめる。
### 4-6. `open-fix`（R1-M4）
- 開いた後に道具を直したとき（4-3の確かめで止まった、束の後に誤りが見つかった）の道。`R/open/`の元のファイルには触らない。
- 前提：`R/open/figc_open.json`がある。
- 門：4-1の1〜5と7（`open`と同じ。今のcommitで`verify`が合格、自己照合が合格）と4-7。さらに、HEADの`notebook/`のどれかのファイルに`figc-open-fix <n>: <理由>`の形の行がちょうど1つあり、`<理由>`が`--reason`の文と同じ（nは下の番号。C2-10）。
- 番号n：`R/open/fix<m>/`のmの最大＋1（なければ1）。`R/open/fix<n>/`を`exist_ok`なしで作る。
- 書く順：最初に`fix<n>/figc_open_fix.json`（`"x"`、権限600）：`schema` `"figc-open-fix/1"`、n、時刻（UTC、EST）、人、host、元の`figc_open.json`のSHA-256、前のcommit（n＝1なら`figc_open.json`の、ほかは`fix<n−1>/figc_open_fix.json`の）と今のcommit、`git diff --name-only <前>..<今>`のファイルの一覧、`--reason`の文、4-2と同じ入力のSHA-256と自己照合・`verify`の結果。その後、4-3・4-4と同じ計算で`fix<n>/tables.md`、最後に`fix<n>/figc_bundle.json`。
- 結果として使う束（M2-3、R1-M4の6）：`R/open/fix<m>/`のフォルダがあれば、その最大のmの`fix<m>/figc_bundle.json`。フォルダが1つもなければ`R/open/figc_bundle.json`。使う束のファイルがなければ（最後の`fix<m>`が書き終えていない）、`wandb`と図の道具は拒む。notebookに使う束とその理由を書く。
- 弱点（R1-M4）：参考の世界が覆わない部分（表の欄、図の入力）の直しは仕組みで縛れない。ファイルの一覧とnotebookで見えるようにする。
### 4-7. 開いた後に分け方と入力が変わっていないこと（S2-5）
- 4-5と4-6の門で、`figc_open.json`に書いた次のものが今と同じことを確かめる：数えるrun・発散・欠け（鍵と理由）の`run_id`の一覧、`figc_inputs.json`・`figc_stage.json`・`s3_out_summary.json`・`s3_out_judge.json`と分け方を決める記録（`figc_not_run.jsonl`・`figc_holds.jsonl`・`figc_removed.jsonl`・`figc_big_mu<ℓ>.json`）のSHA-256、W&Bに送るrunの一覧。違えば終了コード2で止まり、何も書かない。開いた後にrunの分け方を変えること（値を見た後に選び直すこと。protocol 6・12.2節、CLAUDE.md 8節）を仕組みで止めるため。どうしても要るときは、ユーザーが決め、このspecを改める。

## 5. 判定の計算（D5、R1-S6・S7・S8。todo14.md 7〜9節）
### 5-0. 判定の関数（E14）
- 判定は、ファイルを読まない1つの関数`judge(world)`で行う。worldは、水準ごとのT、各run（cond・水準・seed）の状態（`complete`・`diverged`・`missing:<理由>`）とL、S_A（`adapt`のseedごと）、`sigma_a`・`partial_sigma_hat`（`sigma.partial`がnullならnull）、水準ごとの`M2`と「大」のbatch（`figc_big_mu<ℓ>.json`の`M2`と`result`から。`none`ならbatchはnull。S2-7）。参考の値のJSONの`worlds`と`common`はこの形で、自己照合（4-1の5）とテストはこの関数を同じ形の入力で呼ぶ。`open`は記録からこの形を作って呼ぶ。
### 5-1. 値
- L(c, ℓ, s, k)：条件c・水準ℓ・seed s・ずらしkの数えるrunの`final_val_loss`。数えるrunがなければ、発散か欠け。
- b̄(ℓ, s)＝T(ℓ)÷S_A(ℓ, s)（実数）。S_A(ℓ, s)はその`adapt`の`steps_done`。
### 5-2. 22の比べ（水準ごとに11。I1：「X − Y」はd(s)＝L_Y(s) − L_X(s)、正ならXのlossが低い）
| # | 名前 | X | Y | seed（段0） | σ_X, σ_Y |
|---|---|---|---|---|---|
| 1 | A − 1/4× | adapt | q | 211・307・419 | σ_A, σ_C |
| 2 | A − 1× | adapt | x1 | 211・307・419 | σ_A, σ_C |
| 3 | A − 「大」 | adapt | big | 211・307・419 | σ_A, σ_C |
| 4 | A − b̄ | adapt | bbar | 211・307・419・503・607・701 | σ_A, σ_C |
| 5 | A − 単純な増加 | adapt | ramp | 211・307・419 | σ_A, σ_C |
| 6 | 単純な増加 − b̄ | ramp | bbar | 211・307・419 | σ_C, σ_C |
| 7 | 再生 − b̄ | replay | bbar | 211・307・419・503・607・701 | σ_C, σ_C |
| 8 | A − 再生 | adapt | replay | 211・307・419・503・607・701 | σ_A, σ_C |
| 9 | ずらし A − b̄ | adapt | bbar | 809・907・1009（各自のk） | σ_A, σ_C |
| 10 | ずらし 再生 − b̄ | replay | bbar | 809・907・1009 | σ_C, σ_C |
| 11 | ずらし A − 再生 | adapt | replay | 809・907・1009 | σ_A, σ_C |
### 5-3. 組・閾値・3つの語（C1、C2）
- 比べのseedを、次の順で1つずつ分ける（E19）：
  1. Aを含む比べで、Aが発散：欠け（相手は走っていない。S5）。
  2. Aでない側（Aを含まない比べではXとYのどちら）が発散：発散の組。発散した側ごとにkに1を足す（両方が発散ならX・Yの両方に1）。
  3. XとYの両方が数えるrun：組。
  4. それ以外：欠け。
- n'＝組の数。
- 語の決め方（この順）：(a) 発散の組があれば「<条件の名前>が発散（k組）」（両方の側にあれば「<X>が発散（k₁組）、<Y>が発散（k₂組）」の順）で、勝ち負けに変えない。残りの組（n'≧2なら）のd̄と語は記述として並べる（束の`descriptive_word`）。(b) (a)でなく、n'＜2なら「runの欠けで判定できない」。(c) それ以外は次の3つの語。
- 条件の名前：`adapt`「A」、`q`「Constant 1/4×」、`x1`「Constant 1×」、`big`「Constant「大」」、`bbar`「Constant b̄」、`ramp`「単純な増加」、`replay`「再生」。
- 3つの語：d̄＝fsum(d(s))÷n'、閾値＝3.08×√((σ_X²＋σ_Y²)/n')。d̄≧閾値なら「XのlossはYより低い」、d̄≦−閾値なら「XのlossはYより高い」、それ以外は「区別できない」（I2）。
- 揺れの印（R2-S1、I3）：n'≧2で、d(s)の標本の標準偏差（n'−1で割る）＞ 倍率×√(σ_X²＋σ_Y²) なら「揺れが仮定より大きい」。倍率は√(χ²₀.₉₉(n'−1)/(n'−1))：n'＝2：2.575829303548901、3：2.145966026289347、4：1.9446393607508456、5：1.8218605967518222、6：1.7370246094623407【計算：自由度1〜5のχ²の上側確率の閉じた式を二分法で解いた値。参考の値の文書の4節】（E6）。
- n'≧2なら、語が(a)（記述）のときもd̄・閾値・標準偏差・揺れの印を出す（C2、E20）。n'＜2ならnull。
### 5-4. 2つの観点（M1、Aを含む比べ1〜5・8・9・11。R1-S7・R1-S8）
- stepの観点（語が3つの語のとき）：「XのlossはYより低い」→「Aが勝つ」、「高い」→「Aが負ける」、「区別できない」→「区別できない」。
- tokenの観点（語が3つの語のとき）：b̄・単純な増加・再生（比べ4・5・8・9・11）はstepの観点と同じ語。1/4×・1×・「大」は、Cのtokenの側で決める：
  - 側：1/4×は「少ない」（CのtokenがAより少ない）、「大」は「多い」に固定する（todo14.md 8節。R1-S7）。1×は、Cのbatch 524,288と、水準の最初の3 seed（211・307・419）のうちAが数えるrunのseedのb̄の平均（I5）を比べ、524,288＞平均なら「多い」、＜なら「少ない」、等しければ側なし。そのseedがなければ平均はnullで、側なし。「大」のbatchがない（`result`が`none`）なら側なし。
  - 語：側が「多い」なら、stepの観点が「Aが勝つ」のときだけ「Aが勝つ」、ほかは「判定できない」。「少ない」なら、「Aが負ける」のときだけ「Aが負ける」、ほかは「判定できない」。側なしなら「判定できない」。
  - 側の注（表T1に書く。判定の語は変えない）：1/4×・「大」で、平均があり、Cのbatchがあり（「大」は`result`が`none`でない）、平均が固定した側にない（1/4×で131,072≧平均、「大」で「大」のbatch≦平均）とき、等しければ「平均がB_Cと等しい」、反対なら「平均が事前登録の側と反対」。1×で、平均があり側なしなら「側が決まらない」。
  - 反対の側の組の数（R1-S8）：その比べの組（n'の組。語が(a)なら残りの組）のうち、b̄(s)が使った側と逆にあるseedの数（側が「少ない」ならb̄(s)＜B_C、「多い」ならb̄(s)＞B_C。等しいseedは数えない）。側なしかn'＝0ならnull。
- 語が3つの語でない（欠け・発散）ときは、2つの観点の欄をnullにし、表T1ではその欄にその比べの語をそのまま書く（S9、E18）。
- Aを含まない比べ（6・7・10）は3つの語だけ（言い回しは結果の後にメンターと決める。R2-M1）。
### 5-5. 2水準のまとめとデータの順の差（R2-M1、I7）
- 2水準のまとめ（比べ1〜11のそれぞれ）：両水準が3つの語のどれかで同じ語ならその語。違う語なら、|d̄₁ − d̄₂| ＞ 3.08×√(Var₁＋Var₂)（Var＝(σ_X²＋σ_Y²)/n'）で「水準で効果が違った」、超えなければ「違いは検出されなかった」と両方の語。どちらかが欠けか発散なら検定せず「（検定なし）」と両方の状態を並べる。
- データの順の差（比べ4と9、7と10、8と11、水準ごと）：両方が3つの語のどれかのとき、|d̄_主 − d̄_ずらし| ＞ 3.08×√(Var_主＋Var_ずらし) で「データの順で効果が違った」、超えなければ「違いは検出されなかった」。どちらかが欠けか発散なら「（検定なし）」。主の判定は変えない。
### 5-6. 答えの文（M1の5、R2-M1の2、S5、I6、R1-S6）
- (1) 発散したAがあれば、主のデータの順（seed 211〜701）を先に、水準（0929、0975）・seedの順で「Aがseed <s>（水準<ℓ>）で発散した」。続けて、ずらしの組（seed 809・907・1009）を同じ順で「Aがseed <s>（水準<ℓ>、別のデータの順）で発散した」。
- (2) 比べ4が「runの欠けで判定できない」水準があれば、水準の順に「Constant b̄との比べは、runの欠けで判定できなかった（水準<ℓ>）」。続けて、比べ4でConstant b̄が発散した水準があれば、水準の順に「Constant b̄は<k>組で発散し、この比べは判定しなかった（残りの組の判定は表に記述として並べる）（水準<ℓ>）」（kは比べ4のConstant b̄の発散の組の数）。
- (3) (2)がなく、両水準で比べ4のstepの観点が「Aが勝つ」なら「Aは、同じtoken数で、より少ないstepでL_Aに届いた」。
- (4) (2)も(3)もなければ「この比べでは、Aがstepを減らしたことは検出されなかった」。
- 文の並び：(1)の文、続けて(2)の文か(3)か(4)。
### 5-7. 数の扱い（I9、E12）
- float64、和は`math.fsum`、比べる前に丸めない。束には丸めない値、`tables.md`と画面は小数5桁（`f"{x:.5f}"`）。
- 式はこの形で書く（境目の値が実装で変わらないように）：d̄＝`math.fsum(d) / n`、閾値＝`3.08 * math.sqrt((sx * sx + sy * sy) / n)`、標本の標準偏差＝`math.sqrt(math.fsum((x - dbar) ** 2 for x in d) / (n - 1))`、揺れの印の右辺＝`factor * math.sqrt(sx * sx + sy * sy)`、2水準のまとめとデータの順の差の閾値＝`3.08 * math.sqrt(v1 + v2)`（`v＝(sx * sx + sy * sy) / n`）、1×の側の平均＝`math.fsum(b̄) / m`。

## 6. L_AとS̄_A（D6）
- 水準ごとに、主のデータの順のA（seed 211・307・419・503・607・701、ずらし0）のうち数えるrunの集合Mで：L_A＝fsum(L)÷|M|、S̄_A＝fsum(S_A)÷|M|。最初の3 seedのL_A（記述）はMのうち211・307・419。ずらしの組のA・発散したA・欠けたAは含めない。|M|＝0ならL_AとS̄_Aはnullで、図はその水準を描かず注に書く（E7）。

## 7. 表（D7）：`tables.md`と束の`tables`
- `tables.md`の見出しと列の順は、この節の表の順と欄の順（S12）。
- T1 判定の表：先頭に5-6の文。比べ1〜11×水準の行。欄の順：比べ、水準、組の数n'、d̄、閾値、語、stepの観点、tokenの観点、側、側の注、反対の側の組の数、d(s)の標本の標準偏差、揺れの印、発散と欠けの注、記述の語、記録を書き直したrunを含む組のseed（E15）。続けて2水準のまとめ（11行）とデータの順の差（6行）。
- T2 seedと水準の表：水準×seed（主のデータの順の6 seed）ごとのS_A(s)・b̄(s)・L_A(s)と状態。水準ごとのL_A・最初の3 seedのL_A・L_A − 3.28・S̄_A・|M|、最初の3 seedのb̄の平均、1×の側（平均がnullならnull）、「大」の`result`と`M2`（`figc_big_mu<ℓ>.json`）、σ_Aの値と出どころ。
- T3 runごとの表：計画した78本のすべて（鍵の順は16-4の`order_of`）。条件・水準・seed・ずらし・分け方（数える・発散・欠け〔理由〕）・`run_id`・step数・読んだtoken数・batch（固定はB、`bbar`は`b_lo`・`b_hi`・`n_hi`、ほかは「並び」）・最終loss・記録の書き直し（ledgerに`finish_recovered`があれば「あり（spec 16-3 改め3）」）。`adapt`は`n_probes`とprobeのtoken（`n_probes`×8,388,608、決定6-2）。`ramp`は`steps_minus_target`。`q`・`x1`・`big`はS_A÷`ref_steps`（`ref_steps`は`HP.hparams(F.setting_s2(level, mult), B).ref_steps`、C3）と注。注は整数で決める（C2-4、E24）：`10 * S_A > 13 * ref_steps`なら「調整した長さより30%以上長い」、`13 * S_A < 10 * ref_steps`なら「30%以上短い」（S8）。`bbar`で、gridのbatch B（131,072・524,288・1,048,576・2,097,152）のどれかで`T == B * S_A`のとき「gridのbatchと同じ」（C2、E8。S10）。
- T4 ずらしの組の表：seed 809・907・1009ごとに、水準、k、n_T(0)（`State.ks[level][seed]["n_T"]`、S3）、主のrunと重なるshardの数max(0, n_T(0) − k)、A・b̄・再生の最終lossとS_A（A）。
- T5 時間の表（判定に使わない、決定6-3。S17）：
  - 時間の表に載せるのは数えるrunだけ。発散したrunと欠けたrunは、行を作り分け方だけを書く（時間の欄は「—」。E22、C2-14）。
  - 段階3の写しのrun：記述の道具の`run_time(role, x)`と`run_time8(role, x, t81, eight_consts())`（`t81`は同じrunの`run_time`の出力）をそのまま呼ぶ。roleは`adapt`で`adapt_up`、`ramp`・`bbar`・`replay`で`simple`（probeの部分なし）。xは記述の道具の`step_lists`と同じ形（`T`、`train_steps`＝`steps_done`、`rows`＝`s3_steps.jsonl`の行、`problems`・`marks`は空、`files`は空、`n_probes_ledger`＝ledgerの`copy_open.s3_summary.n_probes`、`dn`はnull）。
  - 段階2の写しのrun：1枚の時間＝S_A×`t_of(B)`の値、8枚の時間の下・上＝S_A×`t8_of(B, eight_consts())`。
  - 副：時計（段階3の写しは`s3_steps.jsonl`の最後の`clock_s`、段階2の写しは`metrics.jsonl`の最後の評価の行の`train_time_s`）、`adapt`のprobeの秒の和（`cbs_events.jsonl`の`probe_step`の行の`seconds`の和）、本番の経過秒（ledger）、評価と起動の合計（本番の経過−時計−保存の秒。本番は保存をしないので保存の秒は0）、jobの占有GPU時間（4-1の7のsacctの`ElapsedRaw`×1）、node（sacctの`NodeList`）、同じnodeで時間が重なったFigure Cのjob（sacctの`Start`・`End`）。
- T6 段階3の値（1本、seedなし）（C10、C3）：「段階3の値（1本、seedなし）」と表の上に書く。水準ごとに、`s3_out_summary.json`の`fixed`の鍵のうち`fixed_mu<ℓ>_B<b>`の形のものすべて（bの小さい順）の`state`とexp(`ln_kstar`)、`configs`の`adapt_up_mu<ℓ>`の`state`・exp(`ln_steps_star`)・exp(`ln_T_star`)、長沼らの指標exp(`ln_steps_star`)÷exp(`ln_kstar`(1/4×))（どちらかがnullならnull）。出どころのファイルとSHA-256。値は写すだけで計算し直さない（expだけ）。
- `tables.md`の注：判定は表で行うこと、W&Bの`deferred`の意味（10節）、σ_Aの出どころ、記録の書き直しの意味（todo14.md 改定2）。

## 8. 束`figc_bundle.json`（schema `"figc-open-bundle/1"`。S12）
- 判定の部分の鍵と形は、参考の値のJSONの`results.<世界>`と同じにする（自己照合とテストが同じ形で照らすため）。束はここに挙げた鍵をいつも持ち、当てはまらない欄はnullにする（JSONは当てはまらない鍵を持たない。照らすときはJSONにない鍵をnullとみなす。4-1の5）：
  - `sigma_A`・`sigma_source`。
  - `levels`：水準ごとに`L_A`・`L_A_first3`・`L_A_minus_3.28`・`S_bar`・`n_M`・`mean_bbar_first3`・`M2`・`big_batch`・`x1_side`。
  - `comps`：鍵`"<比べの番号>|<水準>"`ごとに`no`・`label`・`n`・`seeds`・`d`・`kind`（`word`・`missing`・`diverged`）・`word`、n'≧2なら`dbar`・`thr`・`sd`・`flag`・`var`、`kind`が`diverged`でn'≧2なら`descriptive_word`、Aを含む比べで`kind`が`word`なら`step`・`token`、比べ1〜3は`side`・`side_note`・`opposite`。
  - `level_summ`：鍵`"<比べの番号>"`ごとに`word`、検定したら`diff`・`thr`、語が違えば（検定なしを含む）`both`。
  - `order`：鍵`"<主の比べの番号>|<水準>"`（4・7・8）ごとに`word`、検定したら`diff`・`thr`。
  - `answer`：5-6の文の列。
- 判定の外の部分：
  - `meta`：`figc_open.json`のSHA-256（`open-fix`なら`figc_open_fix.json`のSHA-256も）、道具のcommitとSHA-256、入力のSHA-256、σ_C、T（水準ごと）。
  - `wandb_runs`：W&Bに送るrunの一覧（10節。`run_id`、分け方、job dir、ledgerのpath）。`open`のときに決め、`wandb`はこれだけを読む（S2-1）。
  - `runs`：計画した78本の鍵ごとに、分け方・理由・`run_id`・`status`・`steps`・`tokens`・batchの情報・`final_val_loss`・`nonfinite_step`・`recovered`（`finish_recovered`があるか）・`evals`（数えるrunで、図に描く条件〔主のデータの順の`adapt`・`q`・`x1`・`big`・`bbar`・`ramp`・`replay`〕だけ。`[[step, tokens, val_loss], …]`）・時間の欄。
  - `tables`：T1〜T6の行（`tables.md`と同じ中身を機械で読める形で）。
  - `figure_inputs`：9節が使う値（S̄_A、L_A、各runの`evals`へのkey）。

## 9. 図の道具（Mac、D8）
- 入力：`results/todo14_open/`の使う束（4-6）。使う束のファイルがなければ止まる。出力：2-5の図の名前と`todo14_captions.md`。すでにあれば上書きせずに止まる。見た目を直した版は`--suffix _v2`など、`open-fix`の束から作る版は`_fix<n>`を名前に足す（C7、C2-9）。
- 図C（F-1）：2行（上0.929、下0.975）×2列（左step、右token）。6条件（`adapt`・`q`・`x1`・`big`・`bbar`・`ramp`）。凡例は図の上に1つ。
- 縮め方（S9、J1・J2）：stepのパネルでは、各runのstep kを`(k / steps) * S_bar`（この順。`steps`はそのrunの`steps`）に置く。tokenのパネルでは、`q`・`x1`・`big`の点を`((k / steps) * S_bar) * B`に置き、`adapt`・`bbar`・`ramp`・`replay`のtokenは縮めない。図の道具は、`q`・`x1`・`big`の評価の行で`tokens == k * B`を確かめ、違えば止まる。【計算：`k * S_bar / steps`の順では、参考の値の60本のうち24本でk＝`steps`の点がS̄_Aと`==`にならなかった。`(k / steps) * S_bar`では0本。参考の値の文書の3節】
- 格子（J3）：stepのパネルは`numpy.linspace(0, S̄_A, 2001)`。tokenのパネルは、条件ごとに`numpy.geomspace(start, end, 2001)`（startはその条件のrunの縮めた後の0より大きい最初のtokenの最大、endは終わり〔`adapt`・`bbar`・`ramp`・`replay`はT、ほかは`S_bar * B`〕）。各runを評価の点の直線でつないで格子に移し（`numpy.interp`）、seedの平均（線）と最小・最大（帯）を取る。
- 横線（F-3）：3.28（実線）とL_A（点線）を4つのパネルに。
- 縦軸（F-5、J4）：上端＝各水準・各条件で、seedごとに縮めた曲線をx＝0.1×S̄_Aで`numpy.interp`した値の平均を取り、その6条件×2水準の最大。下端＝図に描くrunの評価の値の最小−0.02。4つのパネルで同じ。
- 横軸（J5）：stepのパネルは水準ごとに[0, S̄_A]。tokenのパネルは水準ごとに、そのパネルの各条件の平均の線（格子の上の値）が上端より小さくなる最初の格子の点のtokenの、条件のあいだの最小×0.8から、そのパネルの条件の終わりの最大×1.25まで（対数）。平均の線が格子のどの点でも上端より小さくならない条件は、左端の候補から外す。すべての条件で外れたら、左端はstartの最小×0.8（E11）。
- 印（F-2）：tokenのパネルに、条件ごとの終わり（Tか B×S̄_A）とseedの最終lossの平均に印。
- 線に入れるrun（J6）：その条件の主のデータの順の数えるrun。発散したrunと欠けたrunは入れない。条件ごと数えるrunがなければ、凡例に「（走らせなかった：<理由>）」と書く。
- 付録の図1（F-7）：同じ形で`adapt`・`replay`・`bbar`だけ。縦軸・横軸の規則はこの図の3条件のデータに当てる。
- 付録の図2（F-8、J7、C6）：左右のパネルが2水準、横軸の3つの位置が比べ4・7・8（主）と9・10・11（ずらし）の組。主の組のd(s)を塗った丸で位置の左に、ずらしの組を白い四角で右に、少しずらして描く。n'≧2なら平均を太い横線、閾値（±3.08×√((σ_X²＋σ_Y²)/n')）を点線の短い横線。描くのは組（n'の組）のd(s)だけ。発散の組と欠けは描かず、その位置の下に「発散k組」「欠けm」と小さく書く。n'＜2なら平均と閾値の線を描かない。差の向きはI1。
- ファイル（J8）：図ごとにPDFとPNG（300 dpi）。図Cの大きさは幅6.5 in（高さは見た目で決める。E9）。
- 注（J9）：`todo14_captions.md`に、F-6の下書き（S9・S7・F-7で直した英語の文）に条件ごとの組の数、発散・欠けの注、縦軸の上端の規則、付録の図への案内を入れる。
- 図の道具は束だけを読み、Anvilの記録を読まない。

## 10. W&B（D9、S16、C8）
- 命令`wandb`（Anvil、包みから）：使う束（4-6）がなければ拒む。束の`wandb_runs`（`open`が決めた一覧）のrunだけを送る。一覧は、数えるrun・発散したrun・3-1の途中の試みのうちledgerの`phase`が`production`のもの（本番が始まった試み。S2-2）。無効の試みは送らない（E21）。それぞれを、entity `hasegawa01-allegheny-college`、project `soap-cbs`、group `exp03-step8-figc`、`name`＝`id`＝`run_id`、`job_type`＝ledgerの`role`、`resume="allow"`で送る。
- config：ledgerの開いてよい欄（`cond`・`level`・`mult`・`seed`・`seed_role`・`start_shard`・`tokens`・`steps`・`batch_tokens`・b̄の値・`time`・環境・`code_sha256`）と`status`。鍵に`loss`を含む欄、初期重みのハッシュ、計画のファイルのSHA-256は入れない。
- history：段階3の写しのrunは、`s3_steps.jsonl`の行（`step`・`B_actual`・`read`）と`metrics.jsonl`の評価の行（`val_loss`・`tokens`・`train_time_s`）をstepの順に1つにまとめ、stepごとに1回`log(..., step=k)`。段階2の写しのrunは評価の行だけ。
- summary：数えるrunと発散したrunは束の`final_val_loss`・`status`・`steps_done`・`tokens_read`。途中の試みはledgerの`status`・`failure_reason`・`steps_done`・`tokens_read`（`final_val_loss`は送らない）。
- 送り直し：送る途中で失敗したrunは、`wandb_sent.jsonl`に`failed`を書く。次の`wandb`で、同じidで`resume="allow"`とし、W&Bが受け取った最後のstepより後の行だけを送る。W&Bのrunは消さない（CLAUDE.md 3節）。最後のstepの取り方（`resume`の後の`run.step`が最後のstepか次のstepか、公開APIのどの欄か）は【未確認】で、実装のときにwandb 0.30.0の文書と1本の試しで決め、報告に書く（C2-2、E17）。
- `open-fix`の後：`ok`のrunは送り直さない。W&Bに送るのは記録の値（config・history・summary）で、判定・表は送らないため、束を直しても送った中身は変わらない（4-7で分け方と送る一覧が変わらないことも確かめる）。W&Bの中身の誤りを直すときは、W&Bのrunを消さずに、notebookに書いてユーザーが決める（C2-8）。
- 記録：`R/open/wandb_sent.jsonl`（schema `"figc-wandb-sent/1"`）に1行ずつ（`run_id`・時刻・URLか誤りの名前・`ok`か`failed`）。`ok`の行があるrunは送らない。ledgerは書き換えない。ledgerの`wandb_status: "deferred"`の意味は「jobは送っていない。送った記録は`wandb_sent.jsonl`」（`tables.md`の注に書く）。
- 判定の表と図は送らない。
- 手順（13節）：ログインノードから外へ出られることと、W&Bの認証（`~/.netrc`か`WANDB_API_KEY`）を先に確かめる。最初は`--limit 1`で1本だけ送り、W&Bの画面でconfig・history・summaryを確かめてから残りを送る。

## 11. 結果の置き場所と記録（D10）
1. `open`の後、`R/open/`の`figc_open.json`・`figc_bundle.json`・`tables.md`をMacへscpし、SHA-256を照らして`results/todo14_open/`に入れ、1つのcommitにする（図より先）。`open-fix`の後は`fix<n>/`の3つのファイルを同じ形で足すcommit。
2. 図の道具で図と注を作り、次のcommitにする。最初に描くのは事前登録の形の図。
3. `wandb`の後、`wandb_sent.jsonl`を写し、同じフォルダに足すcommit。
4. 開いた日のnotebook：開いた記録の行、束のSHA-256、判定の要約、「結果が示すこと・示さないこと」（todo14.md 16節に沿って）。`open-fix`なら`figc-open-fix <n>: <理由>`の行と差分（4-6）。exp03のREADMEのTODO一覧のTODO14の行に結果の1行と参照。下書きはチャットのClaude。
5. 論文の図と表は、論文を書くときに束から作る（範囲外）。

## 12. CPUのテスト（D11、S15、S19、C9）
- 数の照らしは|x−y|≦10⁻¹²×|y|、y＝0ならx＝0（S15）。語・null・真偽は`==`。
- `tests/test_figc_open.py`：段0の78本の作り物の世界（16-4のテストの作り物を土台にしてよい）で、ledger・閉じた記録・`metrics.jsonl`・`s3_steps.jsonl`・`figc_lr.jsonl`・`figc_closed.json`・`figc_evals.json`・計画のファイル・jobファイル・`figc_inputs.json`・`figc_stage.json`・`s3_out_summary.json`・`s3_out_judge.json`・`figc_big_mu<ℓ>.json`を作る。lossには目印の値（3.14159265、2.71828182など）を入れる。
  1. verify：
     - V1〜V5のそれぞれで、わざと入れた食い違い（初期重みのハッシュ、b̄のbatchの1か所、再生の並びのずれ、単純な増加の並びのずれ、ずらしのk、計画のファイルのSHA-256、`read_bbar`の1か所、相手のjobファイルの`a_run_id`・`a_s3_steps_sha256`）を見つけ、終了コード1。LRの相対の違い10⁻¹³は通り、10⁻¹⁰は落ちる。
     - 失敗・`stopped_cap`・`invalid`の試み、無効の印のついた`running`の試み、ledgerのない`cancelled`・`no_ledger`の試み、`bbar`が欠けで`replay`が数えるrunの組があっても合格し、`open`の門が通る（M1・M2・M2-1・M2-2）。無効でない`running`の試みか、ledgerも行もない試みがあれば「飛ばした」が1以上で、`open`の門が止まる。分け方の表のどの行にも入らない試み（無効でない`complete`の試みが最後でない）でV0が落ちる。
     - `ramp`の`steps_done`と`submission.c_star`の違い、`big`の`big_file_sha256`の違いでV2・V5が落ちる。
     - n_T(k)とn_T(0)が違うずらしの世界で、V2が合格する（S3）。発散したrunの前置きの照らし、b̄が発散したときの再生のLRの照らし（`nonfinite_step`の前まで）、発散したq・x1・bigでV2を照らさないこと。
     - lossの目印、初期重みのハッシュ、計画のファイルのSHA-256がどの出力にも出ない。開いたファイルを集め、3-7の開かないファイルを開かない。誤りの経路（読めないファイル、壊れたJSON）でも中身が出ない。何も書かない。
  2. openの門：全部が終わっていない、squeueにFigure Cのjobがある、verifyに落ちた、飛ばしたがある、入力のSHA-256が違う、`todo14.md`のSHA-256が違う、`s3_out_judge.json`がない、`sigma.partial`の形が違う、段が0でない、`R/open/`がある、包みを通らない（`FIGC_OPEN_WRAPPER_SHA256`が違う）、cloneがcleanでない、HEADが`origin/main`にない、sacctが読めない、`DRY_RUN`を`open`以外で使う、のどれでも終了コード2で、閉じたファイルを開かない。自己照合は2つ（S2-6）：参考の値のJSONの1つの値を変える→SHA-256の照らしで拒む。JSONはそのままで判定の関数にわざと誤りを入れる→自己照合で拒み、閉じたファイルを開かない。σ_Aの3つの出どころ（`sigma_a`、`partial`が辞書、`partial`がnull）がそれぞれ正しく決まる。`figc_open.json`を閉じたファイルより先に書く（開いた順）。`tables.md`の後に束を書く。書く途中で止めても書きかけの本名のファイルが残らない（S2-4）。DRY_RUNが何も書かず閉じたファイルを開かない。4-3の確かめ（SHA-256の違い、`final_val_loss`と最後の評価の行の違い、評価のstepの違い）で終了コード1。
  3. 一度だけと直し（4-5・4-6・4-7）：`figc_open.json`だけがある（同じcommitなら通る、違えば拒む）、`tables.md`だけがある（移してから書く）、束がある（拒む）、`R/open/`だけがある（拒む）。`open-fix`：notebookの行がない・番号が違う・理由が`--reason`と違うと拒む、`fix1/`・`fix2/`の順に作る、元のファイルのバイト列が変わらない、`figc_open_fix.json`の欄（前と今のcommit、ファイルの一覧）がそろう。使う束：`fix2/`が書き終えていなければ、`wandb`と図の道具は`fix1/`の束を使わずに拒む（M2-3）。4-7：開いた後に`run-mark --invalid`を打つ、`figc_not_run.jsonl`に行を足す、のどちらでも`open`の続きと`open-fix`が拒む。
  4. 判定：参考の値の7つの世界（S-A〜S-G）で、`judge(world)`の結果と、ファイルから作った世界で`open`が書いた束の判定の部分が、参考の値のJSONの`results`と同じ（数・語・null）。境目は、判定の関数にd(s)の列を直接渡して確かめる（参考の値の文書の5節の16進の値で、d̄がちょうど閾値なら「低い」、ちょうど−閾値なら「高い」、1 ulp内側なら「区別できない」。標準偏差がちょうど倍率×√(σ_X²＋σ_Y²)なら印なし、1 ulp上なら印あり。2水準のまとめとデータの順の差がちょうど閾値なら「検出されなかった」、1 ulp上なら「違った」）。
  5. 判定の端（参考の世界にない場合。E）：|M|＝0、最初の3 seedのAがすべて欠け（平均・1×の側・反対の側がnull）、同じseedの両側の発散（X・Yのkに1ずつ）、発散と欠けが同じseedで重なる（5-3の順）、`sigma.partial`がnull、データの順の差は、主とずらしの語が同じでも検定し、差が閾値を超えれば「データの順で効果が違った」になる（2水準のまとめと違い、語が同じでも検定を飛ばさない。5-5）、S8の注の境目（`10 * S_A == 13 * ref_steps`・`13 * S_A == 10 * ref_steps`なら注なし）、E8の境目（`T == B * S_A`）。
  6. 倍率（C9）：5-3の5つの倍率を、テストの中で閉じた式（erfc・exp）の二分法で計算し直し、`==`で照らす（scipyを使わない）。
  7. 表：T1〜T6の欄と順がそろう。T5の時間が記述の道具の`run_time`・`run_time8`を同じ入力で呼んだ値と同じ。T6が作り物の`summary.json`の値のexpと同じ。記録を書き直したrun（`finish_recovered`あり）がT1・T3と束の`recovered`に出る。T5が数えるrunだけに時間を出す。計画のファイルのSHA-256と初期重みのハッシュが`figc_open.json`・束・`tables.md`に出ない。
  8. W&B：作り物の`wandb`（`sys.modules`に入れる）で、束がないと拒む、使う束が書き終えていないと拒む、`WANDB_MODE`・`WANDB_DISABLED`があると拒む、`wandb.init`に`mode="online"`を渡す、`wandb_runs`のrunだけを送る（本番の前に落ちた試みと無効の試みを送らない）、config・history（stepの順に1つ、stepごとに1回）・summaryの中身、configに初期重みのハッシュと計画のSHA-256が出ない、`wandb_sent.jsonl`の行、`ok`のrunを送らない、途中で失敗したrunは`run.step`より後だけを送る、ledgerのファイルのSHA-256が変わらない。
  9. 道具がtorchを読み込まない（`sys.modules`）。
- `tests/test_figc_figures.py`：作り物の束から3つの図（PDFとPNG）と注ができる。縮めた後にどのrunもS̄_Aで終わる（J2、単純な増加の`steps`がS_Aと違う場合を含む）。tokenのパネルでTで終わるrunを縮めない（J1）。縦軸・横軸の範囲が参考の値と同じ（J4・J5）。発散したrunを線に入れない（J6）。付録の図2で欠け・発散のある比べを5節どおりに描く（C6）。すでにある図を上書きしない。
- わざと入れる誤り（D11の3、S19。Claude Codeが1つずつ入れて落ちることを確かめ、元に戻して報告）：差の向きを逆、語の境目を＞、丸めた倍率（2.58など）、L_Aにずらしの組、Aのtokenの軸を縮める、verifyの前に閉じた記録を読む、n'の代わりに計画した組の数、Aを含まない比べにσ_A、1×の側の平均を6 seedで、ずらしのseedを主の比べに混ぜる、発散したAをL_Aに入れる、反対の側の数を`≦`で、縮め方を`k*S_bar/steps`の順で、単純な増加をS_Aで割る（J2の逆）、答えの文(1)の主とずらしの順を入れ替える、答えの文(2)の欠けと発散の順を入れ替える（S2-8）、1/4×の側を平均で決める（R1-S7の逆）、反対の側を最初の3 seedで数える（R1-S8の逆）、`sigma.partial`がnullのとき読み取りで落ちる（M2-6の逆）、3-1の分け方で「飛ばした」を無効より先に見る（M2-1の逆）。

## 13. Anvilでの手順（ユーザー。Terminal 3、S14、C5、C8）
1. 道具のclone（specのmergeとpushの後）：`git clone git@github-soapcbs:IsseiHasegawa/soap-cbs.git ~/soap-cbs-figctools`、HEADが期待のcommit、`git status`が空。
2. `judge.json`の写し（2-2、開く前ならいつでも。上書きしない形）：
   - Terminal 1（Mac）：送る前に`shasum -a 256 ~/s3_tstar/20261201T170011Z/out/judge.json`の値を正本の記録の`out/judge.json`の行と照らす（値は出さず、一致したかだけを出すコマンドを手順の文で書く）。そのうえで`scp -i ~/.ssh/id_ed25519_anvil ~/s3_tstar/20261201T170011Z/out/judge.json x-ihasegawa@anvil.rcac.purdue.edu:/anvil/projects/x-cis261753/runs/exp03/figc/inputs/s3_out_judge.json.part`
   - Terminal 3（Anvil）：`cd /anvil/projects/x-cis261753/runs/exp03/figc/inputs && chmod 600 s3_out_judge.json.part && test ! -e s3_out_judge.json && mv -n s3_out_judge.json.part s3_out_judge.json`の後、SHA-256を正本の記録の`out/judge.json`の行と照らす（値は出さない。C2-12）。
3. 走らせている間：状態を見るとき、新しく終わったrunがあれば`bash experiments/exp03_track3_baseline/todo14_anvil_open.sh verify`（`~/soap-cbs-figctools`で）。出力をチャットに貼る。
4. 全部終わったら：`DRY_RUN=1 … open`を走らせて貼る（閉じたファイルの数と大きさの合計が出る）→チャットで確かめる→tmuxの中で`… open`→出力（notebookの行）を貼る。
   - 時間の見込み【推論】：`open`は78本の閉じたファイルのすべてのSHA-256を計算する。改め3の`run-finish`は1本（約3,060ファイル）に109〜120秒かかった（job 22587451〜22587454のSlurmの標準出力）ので、78本で約2.5時間。途中で止まったら4-5で同じcommitで続ける。
   - ログインノードで約2.5時間の処理をしてよいかは【未確認】。開く前に、Anvilの決まりを確かめる。許されなければ、CPUのSlurm jobで走らせる（名前は`exp03-todo14-`で始めない。4-1の2の門がFigure Cのjobとみなすため）。どちらにするかは、確かめた後にユーザーが決める（C2-13）。
5. `R/open/`のファイルをMacへ写す（11節の1）。図（11節の2）。外へ出られることとW&Bの認証を確かめ、`… wandb --limit 1`で1本だけ送ってW&Bの画面で確かめてから、`… wandb`で残りを送る（11節の3、10節）。

## 14. 受け入れの条件と報告
- 12節のテストがすべて通る。既存のテスト（`tests/test_figc_submit.py`・`test_figc_ledger.py`・`test_figc_launch.py`・`test_figc_dcheck.py`・`test_muonh_s3.py`・`test_muonh_s3_describe.py`・`test_muonh_s3_judge.py`・`test_sweep37_adapt.py`・`test_sweep37.py`）が通る（C4）。
- 報告：テストの出力、わざと入れた誤りのそれぞれで落ちたテスト、参考の値との照らしの数、新しいファイルのSHA-256、commitのhash。

## 15. 限界
- verifyは開いてよい記録の中の食い違いを見つけるだけで、NaNにならない学習の誤り（全runのlossが少しずつずれるなど）は見つけない（決定の記録S4の弱点と同じ）。
- 自己照合は判定の関数だけを照らす。表の欄、図の入力、W&Bは参考の世界で照らさない（R1-M4の弱点）。
- 時間の表のt(B)・c(B)はBridges-2の1つのnodeの値で、AnvilのH100の時計とは違いうる（決定6-3の限界）。
- 図の格子と直線の内挿は近似（評価の点の間隔は125 step以下）。

## 16. このspecで決めないこと
- 論文の図と表の見た目（結果の後。todo14.md 15節）、言い回し（決定5-2、R2-M1）。
- 開いた後の分析（別に事前登録する。todo14.md 14節）。

## 17. このspecを書くときに決めたこと【決定：ユーザーが2026-12-08 14:30 ESTに承認】
- E1：包み`todo14_anvil_open.sh`の確かめは16-4の包みと同じ形。命令ごとの引数は2-3の表（S13）。
- E2（下書き1.2・1.3で改めた。M1、M2-1）：試みを3-1の表の上の行から順に分け、どの行にも入らなければV0の不合格。「飛ばした」は無効でない`running`の試みと、ledgerも行もない試みだけ。ledgerのない試みで`cancelled`・`no_ledger`の行があるものは「照らす物なし」とし、門を止めない。
- E3（下書き1.2・1.3で改めた。M2、M2-2）：照らす範囲を試みの分け方で決める（3-1の表）。V1は無効でない試みのうち`init_weights_sha256`がnullでないものすべてを照らす。数える試みと発散の試みでnullなら不合格（3-2）。再生のLRとb̄の照らしは、b̄が欠けならしないで別に数え、門を止めない。
- E4（下書き1.2で改めた。R1-M4）：`open`の途中の確かめ（4-3）に落ちたら終了コード1で止まり、それまでに書くのは`figc_open.json`だけ。開いたことは取り消さない（D3の2）。続きは`open-fix`（4-6）。
- E5：取り下げ（R1-S7）。
- E6（下書き1.2で改めた。C9）：揺れの印の倍率は5-3の小数の定数としてコードに置き、テストは閉じた式の二分法で計算し直して`==`で照らす（scipyを使わない）。
- E7：ある水準で主のデータの順のAが1本も数えるrunにならないとき、その水準のL_A・S̄_Aはnullで、図はその水準のパネルを描かず注に書く（判定はS5で欠け）。
- E8（下書き1.2で改めた。S10）：「gridのbatchと同じ」（C2）の注は、b̄(s)が131,072・524,288・1,048,576・2,097,152のどれかと等しいときだけ（`b_hi`は`b_lo`＋65,536なので`b_lo`＝`b_hi`は起きない）。
- E9：図の高さ、色、線の太さ、文字の大きさは見た目として図の道具の初めの値で決め、結果の後に変えてよい（todo14.md 15節）。
- E10：答えの文の(1)(2)に水準を括弧で足す（事前登録の文は水準を書いていないが、どの水準の話かを示すため）。ずらしの組は「別のデータの順」も足す（R1-S6）。
- E11：tokenのパネルの左端で、平均の線が上端より小さくならない条件を候補から外し、すべて外れたらstartの最小×0.8にする（J5はこの場合を書いていない。実際のlossでは起きないと見込む【推論】）。
- E12：判定の式の書き方を5-7の形に決める（境目のテストが実装の書き方で変わらないように）。
- E13：参考の値はmdとJSONと参考のコードの3つのファイルで`todo14_design/`に置き、テストと自己照合はJSONを読む（数の照らしを書き写しの誤りなしにするため）。
- E14（新）：判定をファイルを読まない関数`judge(world)`にし、自己照合・テスト・`open`が同じ関数を呼ぶ（5-0）。R1-M4の5の自己照合を、道具の作りとして実現するため。
- E15（新）：記録を書き直したrun（改め3）の印は、T3の欄「記録の書き直し」、T1の欄「記録を書き直したrunを含む組のseed」、束の`runs`の`recovered`の3か所（todo14.md 改定2の「判定の表で印をつけて示す」）。
- E16（新。S5、S2-4）：書く順は`figc_open.json`→`tables.md`→束。束があることを「書き終えた」の印にする。どのファイルも一時ファイルに書いてfsyncし、`os.link`で本名を作る（書きかけの本名のファイルが残らない）。同じcommitで続けるとき、前の`tables.md`は消さずに名前を変えて残す（4-5）。
- E17（新。S16、C2-2）：W&Bの送り直しは、同じidで`resume="allow"`とし、W&Bが受け取った最後のstepより後の行だけを送る。W&Bのrunは消さない。最後のstepの取り方は【未確認】で、実装のときに決めて報告する。最初は1本だけ送って画面で確かめる。
- E18（新。S9）：欠け・発散の比べの2つの観点の欄は束ではnull、表T1ではその比べの語をそのまま書く。
- E19（新。C1）：組の分け方の順（5-3の1〜4。Aの発散→Aでない側の発散→組→欠け）。同じseedで両側が発散したら、X・Yの両方のkに1を足す。参考のコード（版3）と同じ。
- E20（新。C2）：記述として並べる比べ（語が(a)）でも、n'≧2なら標準偏差と揺れの印を出す。参考のコード（版3）と同じ。
- E21（下書き1.3で新しく。S2-2）：W&Bに送る途中の試みは、ledgerの`phase`が`production`のもの（本番が始まった試み）だけ。無効の試みは送らない（印をつけて送る道もあるが、判定に使わないrunをW&Bのgroupに混ぜないため）。送る一覧は`open`のときに束の`wandb_runs`に決める。
- E22（下書き1.3で新しく。C2-14）：時間の表T5に時間を出すのは数えるrunだけ。発散・欠けのrunは分け方だけを書く（段階2の写しの発散したrunは`steps_done`がnullで、時間を決められないため）。
- E23（下書き1.3で新しく。S2-5）：開いた後に、runの分け方・入力・分け方を決める記録・送る一覧が変わっていないことを、4-5と4-6の門で確かめ、違えば止まる（4-7）。値を見た後の選び直しを仕組みで止めるため。
- E24（下書き1.3で新しく。C2-4）：S8の注とE8の「gridのbatchと同じ」を整数の比べで決める（浮動小数の割り算では境目が決まらないため）。

## 18. 改め
- 下書き1.1（2026-12-07、参考の値を計算した後、独立レビューの前）：
  1. 5-3の揺れの印の倍率を直した。下書き1の17桁の値は、n'＝4・5・6で正しい値と相対1.5×10⁻⁷・4.0×10⁻⁷・4.2×10⁻⁹違っていた（決めることの記録D5のI3の6桁の値は正しい）。直しても、参考の値の4つの場合の語・印・数は1つも変わらなかった【計算】。
  2. 9節の縮め方の式の順を決めた（`(k / steps) * S_bar`）。
  3. 5-7に式の形（E12）、9節に左端の例外（E11）、12節に境目のテストの仕方を足した。
  4. 参考の値の場合をS-A〜S-Fの6つにし（S-E・S-Fはtokenの観点の残りの枝、反対側のseed、「大」・1×が走らない、答えの文(2)の両方、両側の発散を通すために足した）、ファイルの置き場所を決めた（E13）。
- 下書き1.2（2026-12-08、独立レビュー1回目の後）：
  1. 決まったこと（ユーザーが承諾）：R1-M4で`open-fix`と自己照合（0節、4-1の5、4-6、E14）。R1-S6で答えの文(1)にずらしの組のAの発散（5-6、E10）。R1-S7で1/4×と「大」の側を固定し、平均が側にないときは注（5-4。E5を取り下げ）。R1-S8で反対の側を比べの組で数え、側なしならnull（5-4）。
  2. must-fix：M1（3-1、E2）、M2（3-1の表、3-6のV5、E3）、M3（3-4の`cfs`の出どころ）、M5（2-3の包みのSHA-256、4-1の1で道具が自分で確かめる）。
  3. should-fix：S1・S2（1節の場所と行番号。mainを`5b103bc`に読み直した）、S3（n_T(0)、3-3・T4）、S4（`judge.json`を門でいつも確かめる、2-2・4-1の4）、S5（書く順と続け方、4-4・4-5、E16）、S9（5-4、E18）、S10（T3、E8）、S11（2-6、4-1の4）、S12（8節の鍵を参考の値のJSONの形に、7節の欄の順）、S13（2-3の表）、S14（13節の2）、S15（12節の許容）、S16（10節、E17）、S17（T5）、S18（3-1の誤り）、S19（12節のテストとわざと入れる誤り）。
  4. consider：C1（5-3の順、E19）、C2（5-3、E20）、C3（T3の`ref_steps`、T6の鍵）、C4（14節）、C5（4-1の7、13節の4の時間の見込み）、C6（9節の付録の図2）、C7（3-3の最初の`read`、3-4の`read_bbar`）、C8（2-3の`WANDB_MODE`、10節の手順）、C9（12節の6、E6）。
  5. todo14.md 改定2・spec 16-3 改め3を受けた：事前登録のSHA-256とcommitを`c5dcb189…`・`25169e6`に（冒頭、4-2）。記録を書き直したrunの印（4-3、7節、8節、E15）。
  6. 参考の値を版3にした（R1-S6・S7・S8を入れた。S-Fにずらしの組のAの発散を足し、S-G〔1/4×の平均がB_Cと等しい、「大」の平均が側と反対で反対側2、1×の側が「少ない」〕を足した）。
- 版1.3（2026-12-08、独立レビュー2回目〔`review_spec16-5_r2.md`〕の後。チャットのClaudeが指摘をコードで確かめてから直した。E1〜E24はユーザーが14:30 ESTに承認）：
  1. must-fix：M2-1（3-1の表を上から順の分け方にし、受け皿V0を足した。E2）、M2-2（再生のLRの照らしを「相手の欠けで照らさない」として門から外した。E3）、M2-3（使う束を最後の`fix<m>/`の束に、なければ拒む。4-6・9・10節）、M2-4（自己照合を8節の鍵で、JSONにない鍵はnull。4-1の5・8節。版3のJSONに8節のほかの鍵がないことを確かめた）、M2-5（2-6に64桁の定数）、M2-6（`sigma.partial`がnullの形、σ_Aと段階3の値を門の中で読む。4-1の4b・4-3）。
  2. should-fix：S2-1（W&Bに送る一覧を束の`wandb_runs`に）、S2-2（本番が始まった途中の試みだけを送る、無効は送らない。E21）、S2-3（`DRY_RUN`を`open`以外で拒む、時刻の引数を拒む。2-3）、S2-4（一時ファイルと`os.link`。4-4、E16）、S2-5（4-7、E23）、S2-6（自己照合のテストを2つ）、S2-7（5-0に`M2`）、S2-8（わざと入れる誤りに答えの文(2)の順）。
  3. consider：C2-1〜C2-16（4-1のDRY_RUNの数え方、10節の送り直しと`WANDB_DISABLED`、T3の整数の境目〔E24〕、V2の`ramp`の並びと`c_star`と累積の`read`、1節の行番号と`submission.b_lo`・`copy_open.s3_summary.n_probes`、V5の「大」のファイル、`open-fix`の後のW&B、図の名前`_fix<n>`、`--reason`とnotebookの行、13節の`.part`の`chmod`とMacでの照らし、ログインノードの時間、T5〔E22〕、4-1の6を`R/open/`に、テスト）。C2-11は決めることの記録に注を足した。
- 改め1（2026-12-08、実装〔枝`feat/16-5-figc-open`、`569fc79`〕の後、チャットのClaudeの確かめ〔CLAUDE.md 2節の4〕で。ユーザーが承認）：
  1. 参考の値のJSON（版3、`a8d1110c…`）の`figure.curves`のうち`bbar|0975`の6本は、最終lossが世界S-DのLで書かれていた（参考の値を作ったチャットのClaudeの誤り。S-AとS-Dで違うのはこの6本の値だけ）。`figure_C`・`appendix_F7`の範囲の値はS-Aで計算されていて、参考の値の文書の3節（S-Aの世界）と合う。JSONは変えない（2-6の定数と、自己照合が照らす判定の部分には関わらない）。図の道具のテストは、この6本をS-AのLへ平行に動かして使う（`tests/test_figc_figures.py`の`moved_curves`）。動かした曲線で102値がすべて相対10⁻¹²以内で一致し、動かさなければ7値が合わないことを、チャットのClaudeが別のコードで確かめた【計算】。
  2. `tables.md`の空の欄（束でnullの欄）は、T5の時間の欄（E22）だけでなく、すべて「—」と書く。束ではnullのまま。
  3. `figc_big_mu<ℓ>.json`がない水準があれば、`open`は門の4で拒む（その水準の「大」が決まっていない）。
  4. verifyのV4は、3-7のとおり、run dirの`figc_closed.json`を`plan_sha256`を照らすためだけに読み、値を出さない。spec 16-3の`is_open`がこのファイルを開いてよいファイルに入れないのは、記録の道具が閉じたファイルのSHA-256を記録するためで、3-7の読み方とは食い違わない。4-1の`DRY_RUN`の「閉じたファイルを開かない」の閉じたファイルに、3-7で開いてよいファイルは含まない。
  5. ファイルから作るテストのS-Gの世界は、b̄がbatchの上限（2,097,152）を超える作り物なので、テストの中だけ`S3.betas(min(B, B_MAX))`で代える。道具は変えない（本番ではAの各stepのbatchが上限以下なので、b̄は上限を超えない）。
  6. W&Bの送り直し（E17）：`wandb.init(resume="allow")`の後の`run.step`（wandb 0.30.0の`sdk/wandb_run.py`の説明は「次の`log()`のstep」）を読み、stepがその値以上の行だけを送る。この値が実際に「受け取った最後のstep＋1」になるかは【未確認】のまま。送り直しが要るときは、送る前にW&Bの画面でそのrunの最後のstepを見て、道具の出力の`from step <first>`と照らし、送った後にstepの重なりがないことを画面で確かめる（13節の5の手順に足す）。
