# spec 14-6：TODO12 段階3-2・3-3をAnvil AIで走らせる実装（2026-11-16、比較実験のチャットのClaude）

- 決めたこと：`claude/spec14-6_decisions_r1_2026-11-16.md`（A0〜F。A2・B5・B7〔案a〕・D3・Eは2026-11-16 00:29 ESTユーザー承認。ほかはレビュー〔`claude/spec14-6_decisions_review1_2026-11-16.md`〕の直し方どおりの提案で、異論なし）。r1から変えた所は【r1から変更】と書く。
- 承認の記録：決めの一覧（2026-11-16 00:29 EST）。改訂1の要承認の2点（17節のcacheを消す、7節のW&Bの表示の名前）は2026-11-16 08:03 ESTにユーザーが推薦どおり承認した。
- 改訂3a（2026-11-16 15:05 ESTユーザー承認）：`resume-summary`の種類を21-3のとおりにした（21-1の2を替える）。
- 改訂3（2026-11-16 12:15 ESTユーザー承認の3点を含む）：コードのレビュー2（`claude/14-6_code_review2_2026-11-16.md`。must-fix 1、should-fix 1、検討13）を入れた。直しは21節にまとめ、21節は20節とほかの節より優先する。
- 改訂2（2026-11-16 09:53 ESTユーザー承認の3点を含む）：コードのレビュー1（`claude/14-6_code_review1_2026-11-16.md`。must-fix 1、should-fix 4、検討15）を入れた。直しは20節にまとめ、20節はほかの節より優先する。改定11の文（15節）も直した。
- 改訂1：下書きの独立レビュー（`claude/spec14-6_review1_2026-11-16.md`。must-fix 5、should-fix 14、検討11）を入れた。直した所に【改訂1：MF1】のように番号を付ける。主な指摘はチャットのClaudeがコードと事前登録の行で確かめた（todo12.mdの647行、`track3_cmp_ledger.py` 700〜703・1429〜1436行、`track3_sweep_ledger.py` 404〜413行、`Fraction("3.28000") > 3.28`が真）。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo12.md`の「段階3-2・3-3」の節（647〜965行）と改定10（merge `d8a8fce`）。以下の「todo12.md N行」は`d8a8fce`のtodo12.mdの行【改訂1：MF1。下書きは事前登録の文書の行で、626行ずれていた】。このspecは改定11を足す（15節）。
- このspecと事前登録が食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- 3-2・3-3のlossの値・Kの値・lossから作った判定を人に見せる道を作らない（19節）。流れM・流れKの結果を開かない。

## 0. 目的と範囲
- 事前登録の6本のjob（w1・h1・w2・h2・w3・h3、各GPU1枚・48時間、todo12.md 740〜753行）をAnvil AIで走らせるための実装。
- 作るもの（新しいファイルだけ）：
  1. `experiments/exp03_track3_baseline/todo12_s33_anvil_job.sbatch`：外側のjob（5節）。
  2. `experiments/exp03_track3_baseline/todo12_s33_anvil_run.sh`：1 run分の写し（4節）。
  3. `scripts/track3_cmp_ledger_t12s33.py`：ledgerの包み（6節）。
  4. `scripts/track3_cmp_t12s33_upload.py`：W&Bの包み（7節）。
  5. `scripts/track3_cmp_t12s33_plan.py`：計画のモジュール（8節）。解析のspecも使う。
  6. `scripts/track3_cmp_t12s33_driver.py`：driver（9節）。
  7. `scripts/track3_cmp_t12s33.py`：道具（10節）。
  8. `experiments/exp03_track3_baseline/todo12_s33_anvil_submit.sh`：投入（11節）。
  9. `experiments/exp03_track3_baseline/results/`の3つのJSON（13節）。
  10. CPUだけのテスト（14節）。
- 凍結する（最初の投入の前にcommitし、外側のjobと投入のたびに、最初の投入のcommitから変わっていないことを確かめる）【改訂1：SF5・K9】：1〜6・8、13節のJSON、加えてdriverが読み込む・走らせる既存のファイル`scripts/track3_sweep_plan.py`と`scripts/track3_cmp_s33_lr_match.py`。道具（7）は凍結しない（10節の第2段を投入の後に足すため。jobは道具を読み込まない）。
- 作らないもの：DeltaAIの実装（別のspec）、解析（K*・r(b)・比べ方・R14。別のspec、3-3のjobがqueueからなくなる前にcommit。todo12.md 780行の「TODO3・TODO8の解析のコードの判定の確かめ」もそちらへ、A0）、Q2の測り方（別の事前登録とspec）、jobの投入（CLAUDE.md 2節）、既存のテストのファイルとCLAUDE.mdの変更。

## 1. 前提とする事実【確認：`d8a8fce`と同じ中身の写し、2026-11-16】
### 1-1. 凍結した3-1のjob `todo12_anvil_train.sbatch`（435行）
- `#SBATCH`（2〜8行）：partition `ai`、アカウント`cis261753-ai`、GPU1枚、12 CPU、`--output=logs/%x-%j.out`、`--no-requeue`、`--signal=B:USR1@300`。
- 期待の値のまとまり（9〜26行）：`$PROJECT`、torch `2.14.0+cu130`、CUDA `13.0`、cuDNN `92400`、NCCL `2.30.7`、triton `3.8.0`、pip freeze `d14a0a46…`、manifest `a9c63e45…`、GPU `NVIDIA H100 80GB HBM3`、CPU 12。
- 先頭で`LD_LIBRARY_PATH`・`CC`・`CXX`をlogに書いてから外す（64〜80行）。`cd "$SLURM_SUBMIT_DIR"`（81行、`set -u`）。作業ツリーが`$HOME/soap-cbs-muoncmp`でなければ止まる（88〜92行）。
- 入力（95〜141行）、テスト名は1〜7文字（114行）。R7（144〜146行）。`SWEEP_*`・`PROBE_*`・`CMP_*`・`CUBLAS_WORKSPACE_CONFIG`は外す（147〜149行。`T12S33_*`は外さない）。
- `LEDGER_DIR=$PROJECT/ledger/runs`（165行）。job名の確かめ（168〜170行）。ledgerの命令`scripts/track3_cmp_ledger_anvil.py`（173行）。`WORK=$PROJECT/runs/exp03/${JOB_NAME}_j$JOB_ID`、`RUN=$WORK/run`（181〜182行）。
- 時間の上限：`squeue -h -j $JOB -o %l`の秒が`CAP_MIN×60`でなければ止まる（245〜253行）。`2-00:00:00`は239〜244行の式で172,800秒＝2,880×60なので、`CAP_MIN=2880`で通る。
- 保存点：`SAVE_DIR=$PROJECT/checkpoints/$RID`がないことと、`df`の空き（260〜270行）。
- USR1のtrap（367〜374行）は`train-start`（362行）の後。それより前のUSR1はbashの既定の動きでshellを終わらせる（`train-start`のpythonが走っていればledgerが`running`で残りうる【推論】）。
- 学習の後：HEADとtree、`run_check`、`train-finish`、W&Bの送信（347・429行）。exit 0はcomplete・記録の確認が通った・treeが変わっていない・torchrunがexit 0のとき（430〜435行）。
- 191行（`run $RID`）と`DRY_RUN`の表示（348〜359行）はKを出す。

### 1-2. 凍結したledger `track3_cmp_ledger.py`
- run_id＝`exp03-step6-muoncmp-s<段階>_<テスト>_<手法>_B<B>_K<K>_s<seed>_j<job id>`、64文字まで（98・169〜172・181〜188行）。
- `TrainId`（585〜597行）。`train_precheck`（904〜936行）：世代の中で同じ識別3本まで、走らせ直しは`--retry-of-job`で最新の有効なrunだけ、`retry_case`（874〜901行）を通るときだけ。`retry_case`は`running`のrunも、step Kがどこにもなく発散していなければ走らせ直せる形として扱い、元のjobがqueueにあると拒む。
- `train_generation`（983〜1000行）は（段階、テスト、手法）で世代を区切る。
- `train_start_record`（1155〜1236行）：`EXPECTED_CLUSTER`（1161行）、job名＝`train_job_name(stage, test)`（1165〜1167行）、runのフォルダ`<…>/<job名>_j<job id>/run`（1172〜1174行）。
- `train_code_files(copy)`（700〜703行）：ledgerの`code_sha256`は、7つのファイルに写し・`track3_probe.py`・`track3_probe_compare.py`・`track3_log.py`を足した10のファイル【改訂1：SF4】。
- `slurm_out(rec, repo)`（794〜796行）、`step_k_state`（821〜855行。849行で`slurm_out`を読む）、`log_state`（766〜792行。runのフォルダがない・logが読めないと`LedgerError`）。
- `train_list`（1429〜1436行）は1行ごとにrun_idを出す【改訂1：SF2】。
- `invalidate`（463〜523行）：job idで選び、`invalid=True`、`invalid_reason`、`invalidated_at=now_text()`を`.tmp`から置き換えて書き、`SL.add_wandb_tag`を呼ぶ。
- `SL.add_wandb_tag`（`track3_sweep_ledger.py` 384〜414行）は標準出力と警告にrun_idを出す（408・411・413行）【改訂1：MF3】。
- 差し替えが効く：`EXPECTED_CLUSTER`（1161・1587行）、`train_job_name`（1165行）、`slurm_out`（849行）、`train_start_record`（1571行）は、呼ぶ時に大域名で読まれる。ただし差し替えは包みの`main()`の中だけで効き、ほかのモジュールが直に呼ぶと元のまま【改訂1：SF1】。
- 3-1のテスト名は`S31_TEST`＝`lr(95|975|929)(c|n1|p1|n2|p2)`と`dref`（549〜550行）。

### 1-3. Kの計算 `track3_sweep_plan.py`（numpyを使う）
- 定数（52・58・59・84行）：`TARGET 3.28`、`SIGMA 0.0013`、`MARGIN 0.005`、`MARGIN2 0.010`、`Z 1.96`、`MAX_NEW 4`、`STEP 25`、`BETA1_TODO8 −0.151338259857905`。
- `next_k(...)`は（K、式の値、注）の3つ組（341行）。範囲を出ればKが`None`。`k_max(sizes, batch)`は（K_max、丸める前の和）の2つ組（156行）【改訂1：K2】。
- `decide(batch, points, kmax, beta1)`（344〜362行）：`points`は`{"K", "L", "new"}`、`beta1`は`{"value": …}`。点がなければTODO3の`k_first`を返す。

### 1-4. 3-1の`select`の出力（Anvilの`/anvil/projects/x-cis261753/todo12_s31_select/select.json`、SHA-256 `ba04135b845b038d5ab6e126a81d2ff287eb3d984e9a48c89685a518735ecb20`、68,428バイト、`complete: true`）
- `conditions[]`（`track3_cmp_s31_anvil.py` 1254〜1280行）：`method`、`batch`、`beta`（`"95"`・`"975"`・`"929"`の文字列）、`K`（`K_S31[batch]`：13,000・3,250・1,275）、`downstream_loss.value`（`final_val_loss_text`の文字列。案Cの8条件は選んだ点のAnvilの値）。
- `lr_table.entries[]`（60行）：`m`は`repr(float)`の文字列（3-1の`CMP_LR_MULT`と同じ形）。確かめはどれも要らない（`claude/todo12_s31_select_summary_2026-11-15.md`）。
- 照合のプログラム`scripts/track3_cmp_s33_lr_match.py <select出力>`は、todo12.mdの表を実行の時に読み、「一致」を出す（exit 0）【exit codeの約束は実装の時にコードで確かめる】。

### 1-5. W&B
- `upload_track3_cmp_wandb.py`：`ENTITY, PROJECT`（34行）を`wandb.init`（127行）が大域名で読む。`name=run_id, id=run_id`。

### 1-6. Anvilと流れM
- 1 job 48時間、1人12枚、積み上げの待ち4本（todo12.md 740・750・878行）。1 GPU・1時間で1 SU。
- 流れMの段階3は、Anvil用のclone・ledger・runの置き場所を流れMのspec 11-4cで決める（`claude/note_streamM_to_others_2026-11-15c.md`、2026-11-16 00:34 ESTユーザー許可で読んだ）。3節の名前と置き場所を流れMに伝える（18節）。

## 2. 変えてはいけないもの【決定】
- 27のファイル（`git diff --quiet c3e6025 <commit> -- <27>`）と凍結した4つのファイル（`git diff --quiet 53afcca <commit> -- <4>`）。
- 3-1のledger（`$PROJECT/ledger/runs`）、3-1のrunのフォルダ、`todo12_s31_select/`、写し（`bridges2_backup_2026-11/`、`bridges2_home_backup_2026-11/`）に書かない。
- 事前登録の規則。値によらない細部でこのspecが決めるものは改定11に記録する（15節）。
- 0節の凍結するファイルは最初の投入の後に変えない。

## 3. 名前と置き場所【決定：A3】
| もの | 本番（6本と再投入） | 確かめのjob（12節） |
|---|---|---|
| job名 | `t12s33-<label>`、再投入は`t12s33-<label>r<n>`（labelは`w1`・`h1`・`w2`・`h2`・`w3`・`h3`、n≧1） | `t12s33-check` |
| テスト名（`T12_TEST`） | β0.95は`q95`、β0.975は`q975`、β0.929は`q929`（3-2のseed 2・3も`q95`） | `chk` |
| ledger | `$PROJECT/ledger/runs_t12s33` | `$PROJECT/ledger/runs_t12s33_check` |
| driverの記録 | `$PROJECT/ledger/t12s33_plan/` | `$PROJECT/ledger/t12s33_check_plan/` |
| runの親 | `$PROJECT/runs/exp03/t12s33/<job名>_j<job id>_r<NNN>/` | `$PROJECT/runs/exp03/t12s33_check/…` |
| runのフォルダ | `<runの親>/<job名>_j<job id>/run` | 同じ形 |
| runごとの出力 | `<runの親>/copy.out` | 同じ形 |
| 保存点 | `$PROJECT/checkpoints/<run_id>`（凍結した既定） | 同じ |
| W&B | project `soap-cbs-t12s33`、group `exp03-step6-muoncmp-s33-anvil` | 同じproject、group `exp03-step6-muoncmp-s33-check` |
| 外側のjobのSlurmの出力 | `logs/<job名>-<job id>.out`（cloneの中） | 同じ形 |
- `<NNN>`はjobの中のrunの通し番号（001から）。runの親の名前はKを含まない。人がrunを指すときは「取っ手」＝（job id、通し番号）を使う（run_idを使わない）【改訂1：MF3】。
- run_idの最長【計算】：`exp03-step6-muoncmp-s3_q975_muonh_B2097152_K4800_s20_j12345678`は62文字（1/4×の`B131072_K78125`も同じ長さ）。9桁のjob idで63文字。
- job名・`--comment`・テスト名に`|`を入れない。job名を`exp03-todo12-`で始めない。3-1の20本のテスト名を使わない。`--comment`は`"<HEAD> t12s33 <label>"`。

## 4. 1 runの写し：`todo12_s33_anvil_run.sh`【決定：A1】
- `todo12_anvil_train.sbatch`の写しで、違いは下の表の行だけ。driverが`bash`で呼ぶ。

| 項目 | `todo12_anvil_train.sbatch` | `todo12_s33_anvil_run.sh` |
|---|---|---|
| `#SBATCH`の行（2〜8行） | あり | 消す。`T12S33_DRIVER=1`がなければ、何も作る前に止まる |
| 期待の値のまとまり | 9〜26行 | 同じ値。見出しを「spec 14-6 sec. 4」にし、`WANT_TREE=soap-cbs-t12s33`を足す |
| 作業ツリー（82・89〜91行） | `$HOME/soap-cbs-muoncmp` | `$HOME/$WANT_TREE` |
| 新しい入力 | なし | `T12S33_KIND`（`job`・`check`）、`T12S33_JOB_NAME`、`T12_RUN_SERIAL`（`^[0-9]{3}$`）。ない・形が違えば、何も作る前に止まる |
| テスト名（114行） | 1〜7文字 | 加えて、`job`は`q95`・`q975`・`q929`、`check`は`chk`のどれか |
| `LEDGER_DIR`（165行） | `$PROJECT/ledger/runs` | `job`は`…/runs_t12s33`、`check`は`…/runs_t12s33_check` |
| job名（168〜170行） | `exp03-todo12-s$STAGE-$TEST` | `T12S33_JOB_NAME`が、`job`なら`^t12s33-[wh][123](r[1-9][0-9]?)?$`、`check`なら`t12s33-check`。`SLURM_JOB_NAME`があれば同じであること |
| ledgerの命令（173行） | `scripts/track3_cmp_ledger_anvil.py` | `scripts/track3_cmp_ledger_t12s33.py` |
| `WORK`（181行） | `$PROJECT/runs/exp03/${JOB_NAME}_j$JOB_ID` | `$PROJECT/runs/exp03/<t12s33・t12s33_check>/${JOB_NAME}_j${JOB_ID}_r${T12_RUN_SERIAL}/${JOB_NAME}_j$JOB_ID` |
| W&Bの送信（347行） | `scripts/upload_track3_cmp_wandb.py` | `scripts/track3_cmp_t12s33_upload.py` |
| 頭の説明（27〜60行） | 3-1の説明 | 3-3の説明 |
- 標準出力と標準エラーは、driverが`<runの親>/copy.out`に向ける（写しの中は変えない）。191行と`DRY_RUN`の表示のKは`copy.out`にだけ出る。
- `CAP_MIN`：driverが外側のjobの上限の分（本番2,880、確かめ60）を渡す（K1）。
- 違いの確かめ：`diff`がこの表の行だけ（14節のJ1、16節）。

## 5. 外側のjob：`todo12_s33_anvil_job.sbatch`
- `#SBATCH`：`--partition=ai`、`--account=cis261753-ai`、`--gpus-per-node=1`、`--cpus-per-task=12`、`--output=logs/%x-%j.out`、`--no-requeue`、`--signal=B:USR1@300`。`--time`・`--job-name`・`--comment`は投入のスクリプトが渡す。
- 入力（`--export=ALL,…`）：`T12S33_MODE`（`all`・`resume`・`check`）、`T12S33_LABEL`（`w1`など、`check`では`check`）、`T12S33_RESUME_N`（`all`・`check`は0、`resume`はn）、`SUBMIT_COMMIT`【改訂1：SF3】。
- 順：
  1. 最初の行で`export JOB_T0=$(date +%s)`（47.5時間の起点）【改訂1：K3】。
  2. R7の変数、`T12_*`・`CMP_*`・`SWEEP_*`・`PROBE_*`・`RETRY_OF`・`CAP_MIN`・`CUBLAS_WORKSPACE_CONFIG`・`DRY_RUN`があれば止まる【改訂1：K3】。
  3. `cd "$SLURM_SUBMIT_DIR"`、作業ツリーが`$HOME/soap-cbs-t12s33`、clean、HEADが`SUBMIT_COMMIT`、27・4つのファイルが変わっていない、0節の凍結するファイルが最初の投入のcommit（最初の投入の前は確かめない。読み方は11節）から変わっていない、`SLURM_CLUSTER_NAME`が`anvil`、`$PROJECT`が`/anvil/projects/x-cis261753`、`SLURM_JOB_NAME`が`t12s33-<label>`（n＝0）か`t12s33-<label>r<n>`。どれかが違えば止まる。
  4. driverを背景で走らせる（`$PROJECT/envs/soap/bin/python scripts/track3_cmp_t12s33_driver.py &`、`PYTHONPATH`なし）。`DRIVER_PID=$!`。
  5. `trap 'kill -USR1 "$DRIVER_PID" 2> /dev/null || true' USR1`。`wait`がtrapで終わったら、もう一度`wait`してdriverの終わりのコードを取る（写しの379〜384行と同じ形）。
  6. driverの終わりのコードで終わる。
- 外側のSlurmの出力に出るのは、3の確かめの結果の行と、driverの始めと終わりの2行（9-8）だけ。それでも、3-3のjobがqueueからなくなるまで、本番の外側のSlurmの出力は開かない（todo12.md 866行。19節）。人が見るのは`status`の出力だけ【改訂1：MF2】。
- `check`モードでは、4の後に「USR1の確かめ」の子（12節）を背景で走らせる。

## 6. ledgerの包み：`scripts/track3_cmp_ledger_t12s33.py`【決定：A2】
- 標準ライブラリだけ。`track3_cmp_ledger`（CL）を読み込む。凍結した`track3_cmp_ledger_anvil.py`からは`in_replica`と写しのledgerの場所だけを読み込む（その`main`は呼ばない）。
- 差し替えは、1つの関数`patched()`（context manager）にまとめる【改訂1：SF1】。`main()`もdriverも計画のモジュールも道具も、凍結したledgerの関数をこの中でだけ呼ぶ。中身：
  1. `CL.EXPECTED_CLUSTER = "anvil"`。
  2. `CL.slurm_out = lambda rec, repo=None: Path(rec["work_dir"]).parent.parent / "copy.out"`。
  3. `CL.train_start_record`を包む：
     - (a)`job_name`とテスト名が3節の形（`T12S33_KIND`ごと）でなければ`LedgerError`。
     - (b)`CL.train_job_name`を「その`job_name`を返す関数」に一時に替えて元を呼ぶ（runのフォルダの確かめは元のまま）。
     - (c)`wandb_group`を3節のgroupにする。
     - (d)欄`t12s33`を足す：`kind`、`job_label`、`resume_n`、`run_serial`、`point`（手法、β、B）、`purpose`（`first`・`s32`・`krule`・`div_retry`・`fail_retry`・`check`）、`lr_table_commit`、`lr_table_sha256`、`sb_table_sha256`、`plan_log`（記録のファイルと行の番号）。値は写しが受け継いだ`T12S33_*`から読み、ない・形が違えば`LedgerError`。加えて`code_sha256_t12s33`：0節の凍結するファイル（道具を除く）のSHA-256を、包みがファイルから計算する【改訂1：K11】。
     - (e)写しのledgerの置き場所に同じrun_idがあれば`LedgerError`。
  4. 出るときにすべて元に戻す（例外でも）。
- `T12S33_KIND`がない・`job`と`check`のどちらでもなければ、どのsub-commandも拒む【改訂1：K7】。
- 受け付けるsub-command：`train-code-check`、`train-run-id`、`train-env`、`train-precheck`、`train-start`、`train-finish`、`train-cluster`。ほか（`train-list`、`invalidate`、`train-blocked`、段階1のもの）は拒む【改訂1：SF2・MF3】。
- `--ledger-dir`は、`job`なら`$PROJECT/ledger/runs_t12s33`、`check`なら`…_check`だけ（`resolve()`して比べる）。`train-finish`は`cluster`が`anvil`でないledgerを拒む。
- 無効の印と止めの解除は道具（10節）で行う（runごと、A2）。
- 世代の注【推論】：元の`train_generation`は（段階、テスト、手法）で区切るので、step Kに届いたrunに印を付けると、同じテスト・手法のほかの識別の本数も印の後から数え直す。3-3の識別はほぼ1本ずつなので、`train_precheck`の3本の上限にだけ効く。

## 7. W&Bの包み：`scripts/track3_cmp_t12s33_upload.py`【決定：A4】
- `upload_track3_cmp_wandb`（U）を読み込み、`U.PROJECT = "soap-cbs-t12s33"`にしてから`U.main(argv)`を呼び、戻す。
- 表示の名前【改訂1：SF2。決定：2026-11-16 08:03 EST】：`wandb.init`を一時に包み、`name`だけをKを含まない取っ手（`t12s33-<label>[r<n>]-j<job id>-r<NNN>`）にする。`id`はrun_idのまま（ledgerの`wandb_run_name`はrun_idのままで、違いはREADMEに書く）。
- 送るのはrunごと（写しの429行）。出力は`copy.out`にだけ出る。送れなかったrunは、3-3のjobがすべてqueueからなくなった後に同じ包みで送り直す。

## 8. 計画のモジュール：`scripts/track3_cmp_t12s33_plan.py`
- numpyと標準ライブラリ。`track3_sweep_plan`（P）、`track3_cmp_ledger`（CL）、包み（`patched()`）を読み込む。torchを読み込まない。
### 8-1. 点とjob（todo12.md 728〜750行）
- `JOBS`：w1＝(A: muonw β0.95, B: muon1 β0.95)、h1＝(muonh β0.95, muon2 β0.95)、w2＝(muonw β0.975, muonw β0.929)、h2＝(muonh β0.975, muonh β0.929)、w3＝(muon1 β0.975, muon1 β0.929)、h3＝(muon2 β0.975, muon2 β0.929)。組はw1〜w3がw、h1〜h3がh。
- バッチ：131072、262144、524288、1048576、2097152。
- `point_order(label)`：(A,1×)、(B,1×)、(B,1/4×)、(A,1/4×)、(A,1/2×)、(B,1/2×)、(B,2×)、(A,2×)、(A,4×)、(B,4×)（todo12.md 749行）。1つの点のrunは続けて走らせる（731行）。
- β0.95は`CMP_MU`を渡さない（673行）。β0.975・0.929は`"0.975"`・`"0.929"`。`CMP_SETTING=dang`、`CMP_RECORD_MATRIX=1`。
### 8-2. LRの表（B4）
- 13節の`todo12_s33_lr_table.json`を`git show <SUBMIT_COMMIT>:<パス>`で読む（`<ref>`は投入のcommitで固定）。60行、`select_sha256`が1-4の値、各行の`m`がselectのコピーの同じ行の`m`と文字列で同じ。`CMP_LR_MULT`は`m`の文字列をそのまま渡す。
- `check_status`は`not_needed`・`done`・`waiting`。`waiting`の点は飛ばしてjobの最後に回し、最後に読み直しても`waiting`なら走らせず「確かめ未了」（todo12.md 703行）。今は60点すべて`not_needed`。
### 8-3. 1本目のK（todo12.md 713〜716行、B3）
- 基準のβの1×（4手法）：3,250。
- 3-1に選んだ点があるとき（20点）：selectのコピーの`conditions[]`の同じ（手法、`beta`の文字列、バッチ）の1行から`K0=K`、`L0=float(downstream_loss.value)`。`L_aim`は`L0 > P.TARGET`なら3.275、そうでなければ3.285（`decide`の中と同じ比べ方。`Fraction(text) > 3.28`は`"3.28000"`で真になるので使わない）【改訂1：K1】。K1＝`P.next_k(K0, L0, L_aim, P.BETA1_TODO8, kmax(b), existing=())[0]`（`existing`が空なので`None`にならない【計算】）。
- 3-1にないとき：1/4× 13,000、1/2× 6,500、2× 1,625、4× 1,275。
- 当てはまる行が0か2以上なら止まる。
- β₁は`P.BETA1_TODO8`（todo12.md 714・718行の−0.15134はその丸め。「`track3_sweep_plan.py`と同じ計算」（712行）に合わせる。改定11）【改訂1：SF7】。
### 8-4. K_max
- `kmax(b)`＝`P.k_max(P.shard_tokens(data_dir), b)[0]`。todo12.md 719行の値（78,125、39,050、19,475、9,725、4,800）と違えば止まる。
### 8-5. 2本目からのK（B2）
- `points`＝その点の数えるrun（8-8）のうち`purpose`が`s32`でないもの。`{"K": train_steps, "L": float(final_val_loss_text), "new": True}`（3-1のrunは入れない、U8）。
- `P.decide(b, points, kmax(b), {"value": P.BETA1_TODO8})`。`next`なら次のK、ほかの状態は点を終え、状態と規則を記録する。`points`が空のときは`decide`を呼ばない。
### 8-6. seed（todo12.md 725〜726・771行）
- 1本目はseed 1。3-2はseed 2・3（基準のβの1×、K＝3,250）。Kの規則のrunと発散の走らせ直しは、その点で使っていない最も小さいseedを11〜20から順に使う。使ったseedは、その点のledgerのあるrun（無効・落ちた・発散を含む）から数える。20を使い切ったら点を「発散」で終える。
- 3-2のseed 2・3の発散の代わりは`purpose=s32`で、Kの規則に入れない。
- 組の2条件でseedの番号がずれたら、記録に「seedのずれ」と書く（726行）【改訂1：K6】。
### 8-7. 保存点（todo12.md 818〜821行）
- 各条件の1×の`purpose=first`のrun（とその`fail_retry`・`div_retry`）：`ceil(K×j/8)`、j＝1〜8。基準のβのMuonHの3-2のseed 2・3（とその代わり）も同じ。ほかは保存しない。
### 8-8. 数えるrun（todo12.md 775・764行）【改訂1：SF4】
- `counted(rec, planned)`：`planned`は記録の「前」の行（9-5）。真になるのは次のすべてが成り立つとき。
  - 3-3のledgerの置き場所にあり、無効の印がない。`stage==3`、`setting=dang`、`record_matrix`が真。
  - 識別（手法、テスト名とβの対応〔`q95`↔`mu`なし、`q975`↔0.975、`q929`↔0.929〕、B、`lr_mult`、K、seed、保存点）が`planned`と同じ。
  - `cluster=anvil`、`pip_freeze_sha256` `d14a0a46…`、`torch_version` `2.14.0+cu130`、`cuda_version` `13.0`、`triton_version` `3.8.0`、`software`のcuDNN `92400`・NCCL `"2.30.7"`（3-1のAnvilの数える条件と同じ。写しが学習の前に同じ値を確かめる）、`gpu_model` `NVIDIA H100 80GB HBM3`。
  - `code_sha256`の7つのファイル（`CL.TRAIN_CODE_SHA256_S3`のキー）が、ファイルごとにその値と同じ（10のファイルの辞書の等号では比べない）。`manifest_sha256`が改定7の(3)(iv)。
  - `status=complete`、`run_check_ok`が真、`code_in_log_matches`が真、72行列の記録がK行（3-1の使える点と同じ欄）、`tree_changed`が真でない、`diverged`が真でない、logにNaN・Infがない。
  - `end_time`が2026-11-26T04:59:00Z以下（764行「それまでに最後のstepまで終わったrunだけ」）。
- 戻り値は真偽と、偽のときの項目名（値を含まない）。driverと解析のspecが同じ関数を使う。
### 8-9. 時間の規則（todo12.md 760〜765行、B5）
- s(b)は13節の`todo12_s33_step_seconds.json`。r＝0.9987。cutoffは2026-11-26T04:59:00Z。
- `fits(K, b, now, t0)`：`now + K×s(b)×r×1.2 ≦ min(t0 + 47.5時間, cutoff)`。
- 偽のrunは始めない：Kの規則のrun（1本目を含む）なら点を「時間」で終える。3-2のseed 2・3なら「時間」と記録して、その点のKの規則のrunへ進む。その後、次の点へ（761行「始めず、次へ進む」。改定11）。
- 時間で始めなかったrun、上限・打ち切りで止まったrunは、新しいjobに出さない（763行。止まったrunは改定11の読み方）。
### 8-10. 組を止める条件（B6、todo12.md 770・772行）
- `group_stops(ledger_dir, pair, unstop)`：3-3のledgerの置き場所の、組`pair`の手法のrunで、`unstop`の記録にないもののうち：
  - D4：`run_check_ok`が偽、`final_step==train_steps`、かつ「`diverged`が真でない、または`tree_changed`が真」。
  - U9の例外：手法がmuonwかmuonh、`mu`がNone、`diverged`が真かlogにNaN・Inf（`tree_changed`によらない。3-2を含む）。
  - 読めない（`log_state`が`LedgerError`など）runは止めとして扱い、理由を記録する【改訂1：SF12】。
- 無効の印は止めを解かない（解くのは`unstop`の記録だけ）。
- `step_k_state`・`log_state`は`patched()`の中で呼ぶ（`copy.out`を読む）【改訂1：SF1】。

## 9. driver：`scripts/track3_cmp_t12s33_driver.py`
### 9-1. 始め（通らなければ何も始めずexit 2）
- 最初にSIGUSR1のhandlerを置く【改訂1：K3】。
- 環境：`T12S33_MODE`、`T12S33_LABEL`、`T12S33_RESUME_N`、`SUBMIT_COMMIT`、`JOB_T0`、`SLURM_JOB_ID`、`SLURM_JOB_NAME`。
- `git show <SUBMIT_COMMIT>:`で13節の3つのJSONを読みSHA-256を記録。LRの表（8-2）。照合のプログラムを、selectのコピーを書いたリポジトリの外の一時のファイルに走らせ、exit 0と「一致」を求める（K6）。
- K_max（8-4）、s(b)。`import numpy`。
- 今がcutoffを過ぎていれば何も始めずexit 0。
### 9-2. 計画
- `all`：labelの10点を8-1の順に。`resume`：9-6。`check`：12節。
- 各点：`waiting`なら最後に回す。点のlock（9-7）。runの順：1本目 → （基準のβの1×なら）3-2のseed 2・3 → Kの規則のrun。各runの前に9-3と時間の規則。
### 9-3. 各runの前
- 組の止め（8-10。`unstop`の記録を読み直す）に当たれば、新しいrunを始めずlockを外し、記録に書いてexit 1。
- cutoffと47.5時間。USR1を受けていれば始めない。
- `nvidia-smi --query-gpu=memory.used`を記録する（12節で使う）【改訂1：SF9】。
### 9-4. 1 runを走らせる
- runの親を作る。子の環境：`os.environ`から`T12_*`・`CMP_*`・`SWEEP_*`・`PROBE_*`・`T12S33_*`・`RETRY_OF`・`SUBMIT_COMMIT`・`CAP_MIN`・`CUBLAS_WORKSPACE_CONFIG`・`DRY_RUN`を除き、このrunの`T12_STAGE=3`、`T12_TEST`、`CMP_METHOD`、`CMP_SETTING=dang`、`CMP_SEED`、`CMP_RECORD_MATRIX=1`、`T12_B`、`T12_K`、`CAP_MIN`、`SUBMIT_COMMIT`、`RETRY_OF`（走らせ直しだけ）、`CMP_MU`、`CMP_LR_MULT`、`T12_SAVE_STEPS`、`T12_RUN_SERIAL`、`T12S33_KIND`、`T12S33_JOB_NAME`、`T12S33_DRIVER=1`、6節(d)の`T12S33_*`を足す。この環境を作る関数は1つで、投入のスクリプトの`DRY_RUN`も同じ関数を使う（11節）【改訂1：SF13】。
- `subprocess.Popen(["bash", <写し>], stdout=<copy.out>, stderr=STDOUT, env=子の環境, cwd=リポジトリの根)`。待つ間隔は`min(30秒, cutoff−今)`【改訂1：K8】。
- USR1かcutoff：写しのbashのPIDにだけ`SIGUSR1`を送る（プロセスグループには送らない）。学習の後なら写しのtrapがtorchrunの子を止め、ledgerは`stopped_cap`で終わる。学習の前ならbashの既定の動きで写しが終わる【r1から変更：A1の4は「学習の前なら渡さない」。渡さないと写しが学習を始め、上限でSIGKILLされてledgerが`running`で残るため】。その後は写しが終わるのを待ち、次のrunを始めない。
- driverの中で例外が起きたら、走っている写しの終わりを待ってから終わる（写しを孤児にしない）【改訂1：K3】。
- compileのcacheを消す【決定：2026-11-16 08:03 EST、17節】：下の表の分け方が3（発散。U9の例外を除く）か7（数える）のrunだけ、ledgerの`cache_dirs`の2つ（`<runのフォルダ>/inductor_cache`・`<runのフォルダ>/triton_cache`）を`shutil.rmtree`で消す。消す前に、2つの`resolve()`の親がそのrunの`work_dir`と同じことを確かめ、違えば消さずに記録する。ほかの分け方のrunは原因の確かめのために残す。消したことを記録（9-5）に書く。ledgerは変えない（`cache_dirs`は消したフォルダを指したままになる。READMEに書く）。
- 写しが終わったら、ledgerを読み（`patched()`の中で）、次の順に分ける（上から当てはめ、複数に当たれば当たったものの動きをすべて行う）【改訂1：SF12】：
  | 順 | 分け方 | 条件 | driverの動き |
  |---|---|---|---|
  | 1 | 学習の前に拒んだ | ledgerがない | jobを止める（exit 1） |
  | 2 | 読めない | `step_k_state`の`unreadable`があり`where`がない、か`log_state`が読めない | jobを止める |
  | 3 | 発散 | `diverged`が真か、logにNaN・Inf | U9の例外なら組の止め（次の9-3で止まる）。ほかは同じK・次のseedで走らせ直す（`div_retry`） |
  | 4 | D4 | 8-10のD4の形 | 組の止め |
  | 5 | treeが変わった | `tree_changed`が真 | jobを止める（区分Aを疑う） |
  | 6 | 止まった | `stopped_cap`が真 | 点を「時間」で終え、jobを終える |
  | 7 | 数える | `counted`が真 | 点に足す |
  | 8 | 落ちた | step Kがどこにもなく、発散でない | 点を「落ちた・走らせ直し待ち」で終え、次の点へ（B7、案a）。続けて2本落ちたらjobを止める |
  | 9 | そのほか | 上のどれでもない | jobを止め、`counted`の偽の項目名を記録する |
### 9-5. 記録（B10）
- `<plan dir>/<job名>_j<job id>.jsonl`に追記だけ（行ごとに`flush`と`fsync`）。jobの始め（`JOB_T0`、commit、3つのJSONのSHA-256、K_max、s(b)、r、cutoff）、各runの「前」の行（通し番号、点、purpose、K、seed、保存点、`RETRY_OF`、見積もりの終わる時刻、`decide`の出力、GPUメモリ）、各runの「後」の行（run_id、写しの終わりのコード、9-4の分け方、`counted`の項目）、点の終わり、始めなかったrunと理由、USR1・cutoffを受けた時刻、jobの終わり。
- Kとlossを含むので、値を開く時期まで人は開かない（19節）。
### 9-6. resume（B11）【改訂1：MF5・SF3・K10】
- 同じlabelのすべての記録（`t12s33-<label>`・`…r1`…）と3-3のledgerから、点ごとに続き方を作る。まず、「前」の行があって「後」の行がないrun（jobがrunの途中で終わった）を、ledger・`step_k_state`（`patched()`）・`sacct -j <job> -o State`で分ける：
  - そのjobの`State`が`TIMEOUT`、または記録にUSR1・cutoffの行がある → 「時間」（新しいjobに出さない）。
  - それ以外で、ledgerがない → 同じK・同じseedで新しく出す（seedは使っていない扱い）。
  - ledgerがあり、step Kがどこにもなく発散していない → 「落ちた」。
  - step Kが見える・読めないものがある・発散 → 9-4の表の2〜5で分け、jobを止める必要のあるものは`resume`を始めずexit 1。
- その後、点ごとに：
  - 終わった点（`decide`の終わりの状態、`cannot_plan`、「発散」、「未完了」、「時間」、「確かめ未了」）は飛ばす。
  - 「落ちた」の点：同じ識別で`RETRY_OF=<元のjob id>`（`purpose=fail_retry`）。凍結の`train_precheck`が拒めば（3本を超えた、`retry_case`）、点を「未完了」で終える（769行。拒みの理由によらない読み方は改定11）。その後Kの規則を続ける。
  - 止め・jobの止め・jobの終わりで始まらなかった点：数えるrunから続ける。3-2のseed 2・3がまだなら先に。
- 作り直した続き方は、始める前に記録に1行で書く。外側の出力には出さない（MF4）。
### 9-7. lock（B12）【改訂1：SF3】
- 点だけで名づける：`<plan dir>/locks/<手法>_<β>_<B>`（`mkdir`）。中に`owner`（job id、job名、時刻）。点を終えたら消す。
- すでにあれば、`owner`のjobがqueueにあるなら止まる（exit 1）。ないなら古いlockとして記録して取る。
### 9-8. 外側のSlurmの出力（MF7、【改訂1：MF2】）
- driverが書くのは2行だけ：始め（label、resume_n、mode、「始めた」）と終わり（終わりの理由の種類〔`done`・`time`・`cutoff`・`group_stop`・`job_stop`・`usr1`・`config`〕、終わったrunの数、発散の有無、組の止めの真偽）。runごとの行、時刻、点の番号、purpose、分け方、K、seed、run_id、`decide`の状態、見積もりは書かない（記録にだけ書く）。
- 例外は型の名前だけを出す（中身は記録へ）。

## 10. 道具：`scripts/track3_cmp_t12s33.py`
- 第1段（投入の前に要る）：
  - `lr-table --select <selectのコピー> --out <パス>`：8-2の表。`check_status`は、selectの`e4.dang_check_needed`・`needs_setting_check`・`needs_cluster_check`・`four[].check_needed`と、todo12.md 700行の待たせる範囲の規則で決める（今は60点`not_needed`）。
  - `sb-table --replica-ledger <写しのledger> --out <パス>`：13節のs(b)。写しは読むだけ。
  - `status`（C1）：label・job名ごとに、状態、待っているjobの`AccrueTime`（w3・h3は流れMへの条件(i)のため）、経過、終わったrunの数、走っているrunの有無、GPUメモリの最大（jobの中の最大）、発散の有無、組の止めの真偽、jobの終わりの理由の種類、第1波の4本が始まったか。止めに当たったrunと区分Aの候補は、取っ手（job id、通し番号）と種類（D4・U9）だけで出す【改訂1：MF3】。runごとのK・時間・run_id・lossは出さない。
  - `unstop --job <id> --serial <NNN> --reason <text>`：取っ手を記録からrun_idに直し、そのrunが8-10の止めに当たり、まだ`unstop`の記録がなければ、`<plan dir>/unstop.jsonl`に（run_id、理由、時刻、`$USER`）を足す。出力は「1件足した」か拒みの理由（run_idを含まない）。
  - `invalidate --job <id> --serial <NNN> --reason <text>`（A2、runごと）：頭が`[t12s33:A]`でなければ拒む。そのrunのjobがqueueにあれば拒む（走っているjobのrunは、jobを取り消してから。todo12.md 707行）。すでに`invalid`がある・`.tmp`がある・ledgerがない、で拒む。書く欄と書き方は`CL.invalidate`と同じ。その後`SL.add_wandb_tag([run_id], project="soap-cbs-t12s33")`を、標準出力と警告を捕まえて呼び、件数と成否だけを出す【改訂1：MF3】。
  - `dry-plan`：`all`の60点の1本目（label、点、手法、β、バッチ、K、seed、保存点、`CMP_LR_MULT`、見積もり時間）。1本目のKは3-1の値と規則だけで決まるので出してよい。
  - `count-runs`：3-3のledgerの置き場所のrunの数だけを出す（投入のスクリプトの`all`の拒みに使う）【改訂1：SF2】。
- 第2段（投入の後でもよい。11/20ごろまで、C2）：
  - `redact-log --job <id> --serial <NNN>`：`copy.out`とTrack 3のlogを、`val_loss`を含む行を除き、`step:\d+/\d+`の分母、`_K\d+`、`T12_K=`、`SWEEP_TRAIN_STEPS=`、`train_steps`、`--train-steps`、`step\d{6}\.pt`、`T12_SAVE_STEPS`を`<K>`に替えて出す。外側のSlurmの出力も同じ規則で出せる。
  - `plan-check --label <label>`：記録とledgerを照らし、識別・72行列の記録の行数・lr・SHA-256・版が計画どおりかを、真偽と食い違った項目の名前だけで出す。
- どの道具も、本当の時計を読むのは`main()`の1か所だけ。凍結したledgerの関数は`patched()`の中で呼ぶ。

## 11. 投入：`todo12_s33_anvil_submit.sh`（D1）
- 使い方（Terminal 4、Anvilのログインノード、`~/soap-cbs-t12s33`の根）：`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s33_anvil_submit.sh <all|resume <label>|check>`。
- `all`：w1、h1、w2、h2、w3、h3の順に6本：`sbatch --job-name=t12s33-<label> --time=48:00:00 --comment="<HEAD> t12s33 <label>" --export=ALL,T12S33_MODE=all,T12S33_LABEL=<label>,T12S33_RESUME_N=0,SUBMIT_COMMIT=<HEAD> experiments/exp03_track3_baseline/todo12_s33_anvil_job.sbatch`。
- `resume <label>`：n＝そのlabelの記録の最大のn＋1、job名`t12s33-<label>r<n>`。
- `check`：12節。`--time=01:00:00`。
- 最初の投入のcommit：Anvilの`sacct`で、`t12s33-`で始まる本番のjob（`check`を除く）のうち最も早く投入したjobのcommentの頭のHEAD（14-5と同じ読み方）。
- いつも拒むもの（`DRY_RUN`でも）：clusterが`anvil`でない。作業ツリーが`~/soap-cbs-t12s33`でない・cleanでない・`logs/`がない。27・4つのファイルが変わっている。0節の凍結するファイルが最初の投入のcommitから変わっている。R7の変数・`T12_*`・`CMP_*`などがshellにある。`$PROJECT/wandb`がない。`all`・`check`で`t12s33-`のjobがqueueにある。`resume`で`t12s33-<label>`か`t12s33-<label>r*`がqueueにある・そのlabelの記録がない・その組に解かれていない止めがある。`all`で`count-runs`が0でない。`|`を含む。今が2026-11-25 23:59 ESTを過ぎている。
- 投入の前に出すもの：HEAD、queue（使っているGPUの数）、`all`なら`dry-plan`、`resume`なら点の番号と続き方の種類（「落ちたrunの走らせ直し」「続き」「済み」）だけ【改訂1：MF4】、`myquota`、`mybalance`、`status`。その後`yes`を待ち、答えの後に時刻とqueueを読み直す。
- `DRY_RUN`：`sbatch`の命令を出す。`all`は、各jobの最初の点の写しを、driverの子の環境の関数（9-4）で作った環境と`SLURM_SUBMIT_DIR=$PWD`・`DRY_RUN=1`で走らせ、出力を見せる（1本目のKは出してよい）。`resume`は写しの出力を記録のフォルダのファイルに向け、exit 0と最後の行が`DRY_RUN: nothing was run`かだけを出す【改訂1：MF4・SF13】。

## 12. 確かめのjob（D3）
- `todo12_s33_anvil_submit.sh check`が、本物の外側のjobを`T12S33_MODE=check`で出す（`--time=01:00:00`、`CAP_MIN=60`）。
- `check`の計画（テスト`chk`）：
  1. muonw、B 524,288、K 50、seed 1、保存点`25,50`、`CMP_LR_MULT=1.0`。
  2. muonh、B 524,288、K 300、seed 1、保存なし。
- 外側のjobの背景の子：2本目のledgerが`running`になってから90秒待ち、`kill -USR1 $$`を送る。40分たっても2本目が`running`にならなければ何もせず終わる【改訂1：SF9】。
- driverは`check`では、USR1の後も最後の確かめを行い、通れば`CHECK PASSED`、通らなければ通らなかった項目を出す【改訂1：SF9】：
  - 1本目：`complete`、`run_check_ok`真、`counted`の各項目（識別を除く）が真、保存点2つが`$PROJECT/checkpoints/<run_id>/`にある（ファイルの名前は実装の時に`track3_sweep_common.py`で確かめる）、`wandb_status`が`ok`、W&Bの表示の名前が取っ手（7節）。
  - 2本目：`stopped_cap`真、`complete`でない。
  - `patched()`の`step_k_state`で、1本目の`where`に`<runの親>/copy.out`の行がある（差し替えが効いている）。2本目はstep Kがどこにもない【改訂1：SF1】。
  - 2本目の前のGPUメモリ（9-3）が1 GiB未満（1本目のGPUメモリが解放された）【改訂1：SF9】。
  - runごとの`copy.out`と`gpu_memory.csv`、lockが外れている、記録の行がそろう。1本目の2つのcacheのフォルダが消え、2本目（止まった）のcacheは残っている。
  - 外側のSlurmの出力が9-8の2行（と5節3の確かめの行）だけで、`/50`・`/300`・`_K`・`val_loss`を含まない。
  - `import numpy`、K_max（8-4）、LRの表と照合、s(b)の表が読める。
- 費用：1 SU以下【計算】。
- `sbatch --test-only --partition=ai --account=cis261753-ai --gpus-per-node=1 --cpus-per-task=12 --time=48:00:00 --job-name=t12s33-test --wrap="true"`をログインノードで（jobを作らない）。
- 出す時（D3）：コードのレビュー1の直しの後のbranchのcommitから。そのcommitからmergeまでの差分は、jobの動きに関わらないもの（文書、テスト、道具）に限る。関わる差分が出たら出し直す。
- 確かめないこと【推測】：本物の`--signal=B:USR1@300`の配送（3-1と同じ危うさ）。K＝50の学習で`run_check`が通るか（K＝50は走らせたことがない【未確認】。通らなければ確かめのjobの出力で分かる）。

## 13. results（`experiments/exp03_track3_baseline/results/`）
- `todo12_s31_select.json`：Anvilの`select.json`の写し（SHA-256 `ba04135b…`）。
- `todo12_s33_lr_table.json`：`lr-table`の出力。人が変えてよいのは`check_status`だけ。
- `todo12_s33_step_seconds.json`：`sb-table`の出力。作り方（B5）【改訂1：SF6】：
  - (i)写しの3-1のBridges-2のrun（段階3、テストが`S31_TEST`で`s31_beta=="95"`、`cluster=bridges2`、`complete`、無効でない）の`step_seconds`。(ii)段階2の同じ形のrunの`step_seconds`（1×）。(iii)TODO8のMuonW（`complete`、無効でない）の`final_train_time_s / final_step`。
  - 1/4×・1×・4×：(i)・(ii)の最大。(iii)は使わない。
  - 1/2×・2×：両隣nのそれぞれで`s(n) × T8(b) / T8(n)`（T8は(iii)のそのバッチの平均）を作り、大きい方。(iii)は比にだけ使う。
  - 出力：5バッチのs(b)、候補（run_id、値、ledgerのSHA-256）、規則の文、写しの一覧のSHA-256（`141d710b…`）。
  - `sb-table`が読むのは`step_seconds`・`final_train_time_s`・`final_step`と識別の欄だけ（lossを読まない）。
- 3つの持ち込み方【改訂1：SF10。CLAUDE.md 49行「Macで編集・commit・push、クラスタはpullだけ」に合わせた】：
  - selectのコピー：Anvil（Terminal 3）で`gzip -9c <select.json> | base64`を出し、ユーザーがMac（Terminal 1）で`pbpaste | base64 -d | gunzip > <作業ツリーの外>/todo12_s31_select.json`とし、`shasum -a 256`が`ba04135b…`であることを確かめる。
  - `lr-table`：Macでselectのコピーから作る（Anvilは要らない）。
  - `sb-table`：Anvilのtoolsのclone（branchをpullしたもの）で作り、同じく`gzip | base64`で写し、Anvilの`sha256sum`とMacの`shasum -a 256`が同じことを確かめる。
  - 3つをMacのbranchに置き、Claude Codeがcommit・pushする。Anvilの2つのcloneはpullだけ。

## 14. CPUだけのテスト（Mac、`--tb=no -rN`）
- 既存のテストのファイルは変えない。新しいテストは本当の時計を読まない。模したledgerは本物の`CL.train_start_record`（包みの`patched()`を通して）で作る。
- `tests/test_t12s33_plan.py`：
  - P1 8-1：6本×10点の順とA・Bの入れ替え（todo12.md 749行の文）。
  - P2 8-3：基準のβの1×は3,250。20点の式。`L0`が`"3.28000"`・`"3.28001"`・`"3.27999"`の境【改訂1：K1・SF14】。×2・÷2、K_max、25の倍数。3-1にない点の長さ。行が0・2以上で止まる。
  - P3 8-5：`points`の作り方（seed 2・3、無効・発散・数えないrunを除く、`new=True`）。手で計算した期待のK（例：TODO8の計画のJSONの1点を写した入力）と一致する【改訂1：SF14】。各状態で点が終わる。
  - P4 8-6：seedの順、使ったseedの数え方（落ちた・無効を含む）、発散の代わり、20の使い切り、ずれの記録。
  - P5 8-7：保存点（K＝3,250で407・813・1219・1625・2032・2438・2844・3250）と、どのrunに付くか。
  - P6 8-8：各項目で偽になり項目名が出る（`code_sha256`が10のファイルを持つledgerで真になること、7つの1つが違えば偽、K・seed・保存点・テスト名とβの食い違い、`end_time`の境）。値を出さない【改訂1：SF4】。
  - P7 8-9：境の上下、47.5時間とcutoff、3-2のrunの扱い。
  - P8 8-10：D4の形、U9の例外（3-2を含む、logのNaN、`tree_changed`でも）、ほかの手法の発散は止めない、`unstop`で解ける、無効の印では解けない、読めないrunは止め【改訂1：SF12】。
  - P9 3節：run_idの最長（9桁のjob idで64文字以下）。テスト名が`S31_TEST`に当たらない。
- `tests/test_t12s33_ledger.py`：
  - L1 包みの記録と、`EXPECTED_CLUSTER`と`train_job_name`を替えた元の記録の違いが、`wandb_group`と`t12s33`と`code_sha256_t12s33`だけ【改訂1：SF14】。
  - L2 `patched()`を出た後に差し替えがすべて戻る（例外でも）。読み込んだだけでは変わらない。
  - L3 job名・テスト名・`--ledger-dir`・`T12S33_KIND`の規則。`train-list`・`invalidate`・`train-blocked`を拒む。
  - L4 `patched()`の中の`step_k_state`が`copy.out`を読み、元の`logs/`を読まない。外では元のまま。
  - L5 `train-precheck`：同じ識別を2回は拒む。元のjobがqueueにある間の走らせ直しを拒み、ないときは通る（3本まで）。
- `tests/test_t12s33_driver.py`（模した写しと模したSlurmのコマンドで）：
  - D1 `all`：点の順、runの順、lock、記録の行。
  - D2 9-4の分け方の順と、複数に当たるとき（発散と`tree_changed`、D4と`tree_changed`、`unreadable`だけ）【改訂1：SF12】。落ちた2本、学習の前の拒み。
  - D3 組の止め：同じ組のほかのjobのD4で、次のrunの前に止まる。`unstop`の後は止まらない。
  - D4 USR1：学習の後・前のそれぞれで写しのbashのPIDにだけ届き、次のrunを始めない。cutoffでも同じ。driverの例外で写しの終わりを待つ。
  - D5 `resume`：落ちた点の`RETRY_OF`、止めの後の続き、時間で終えた点を出さない、seedの続き。runの途中でjobが終わった記録（`NODE_FAIL`・`TIMEOUT`・`CANCELLED`、ledgerなし・`running`のそれぞれ）【改訂1：MF5】。job名`t12s33-w1r1`、lockの名前が`w1`と`w1r1`で同じ【改訂1：SF3】。
  - D6 子の環境に前のrunの変数が残らない。`PYTHONPATH`・`DRY_RUN`を使わない。
  - D7 外側の出力が9-8の2行だけ（runごとの行・時刻・点の番号がない）。どの出力にもK・seed・run_id・`val_loss`・`decide`の状態の名前がない（模したledgerとlogにKとlossの目印を入れ、どの分け方・例外・`resume`でも）【改訂1：MF2・MF4】。
  - D8 `waiting`の点を最後に回し、読み直しても`waiting`なら「確かめ未了」。
  - D9 cacheを消すのは分け方3（U9の例外を除く）と7だけ。`cache_dirs`がrunの`work_dir`の外を指すledgerでは消さない。
- `tests/test_t12s33_jobs.py`（シェル。模した`squeue`・`sacct`・`sbatch`・`scontrol`・`nvidia-smi`・`myquota`・`mybalance`）：
  - J1 写しと元のjobの`diff`が4節の表の行だけ。
  - J2 写しの`DRY_RUN`が最後まで進む。新しい入力・テスト名・job名・`LEDGER_DIR`・`T12S33_DRIVER`の規則で止まる。
  - J3 外側のjobの確かめ（5節の2・3）のそれぞれ、`resume`のjob名、USR1のtrapがdriverに届く。
  - J4 投入のスクリプト：`all`の6行と順、`--time=48:00:00`、`--comment`、拒む条件のそれぞれ、`resume`の名前の番号と表示（Kを含まない）、`DRY_RUN`の環境がdriverの関数と同じ、`yes`の後の読み直し【改訂1：MF4・SF13】。
- `tests/test_t12s33_tools.py`：`lr-table`、`sb-table`（(i)・(ii)の最大、(iii)は比だけ、lossの欄を読まない）、`status`・`unstop`・`invalidate`・`count-runs`の出力（成功・拒み・W&Bの失敗）にK・run_id・lossの目印がない【改訂1：MF3】。

## 15. 文書（このbranchに含める）
- todo12.mdの「改定の記録」の先頭に改定11（文の案）：
  - 改定11（2026-11-16、3-1の`select`の後。値によらない細部。3-2・3-3の値はまだない）：spec 14-6で次を決めた。(1)時間の規則のs(b)の作り方（spec 14-6の13節）。(2)テスト名`q95`・`q975`・`q929`とjob名`t12s33-<label>`。(3)障害で落ちたrunは同じjobの中で走らせ直さず、再投入のjobで走らせる（凍結したledgerの`retry_case`が、元のjobがqueueにある間の走らせ直しを拒むため）。凍結の`train_precheck`が走らせ直しを拒めば、理由によらず点を「未完了」とする。(4)`decide`の状態での点の終わり方。3-2のseed 2・3の発散の代わり（seed 11〜）は3-2として扱いKの規則に入れない。β₁は`BETA1_TODO8`（−0.15134はその丸め）。(5)時間の規則で始められないrunの扱い（Kの規則のrunは点を終える、3-2のrunは飛ばしてKの規則へ）。上限・打ち切りで止まったrunとTIMEOUTのjobで止まったrunを新しいjobに出さない。jobがrunの途中で終わったときの分け方（spec 14-6の9-6）。(6)打ち切りはdriverが2026-11-25 23:59 ESTに行い、ユーザーの`scancel`は00:05 ESTに行う（todo12.md 764行の「同じ時刻」の読み方）。数えるrunは`end_time`が打ち切りの時刻以下のもの。(7)D4はledgerの欄（`run_check_ok`偽、`final_step==train_steps`、「発散でない、または`tree_changed`」）で決め、止めの解除は`unstop`の記録だけで行う（無効の印では解けない）。数えるrunにcuDNN・NCCLの版を入れる（3-1のAnvilの数える条件と同じ）。(8)確かめの済んだLRの表の`<ref>`は投入のcommit（60点すべて確かめ不要のため）。(9)todo12.md 780行の解析のコードの照合は解析のspecで行う。(10)Q2は原則DeltaAIで測る（`claude/todo12_decisions_after_select_2026-11-15.md`、2026-11-15 23:53 ESTユーザー承認）。(11)外側のjobのSlurmの出力も「Slurmの出力」（866行）として開かない。走っている間に人が見るのは`status`と、値を伏せる道具の出力だけ。(12)1本目・3-2のseed 2・3・Kの規則のrunが、発散でも落ちたでもなく数えられない（D4、treeが変わった、logが読めない、そのほか）とき、そのrunを`unstop`の記録で解いた後の`resume`で、その枠を同じK・次のseed（11〜20）・同じ保存点で走らせ直す（todo12.md 770行の「止めた組の残りの計画を新しいjobで出す」を、771行の発散の走らせ直しと同じ形で読む）。`unstop`はjobを止めたrun（logが読めない、treeが変わった、そのほか）にも使える。解いたrunは数えない。(13)USR1か打ち切りを受けた後に終わったrunは、ledgerの有無と状態によらず、step Kに届いていなければ「時間」とし、新しいjobに出さない。(14)改定11を改定の記録の先頭に足したので、改定10の(11)の「1036行」を1037行に、(12)の「1017行」を1018行に直した（2026-11-16 09:53 ESTユーザー承認）。
- README：「名前」の節に3節の表、取っ手、W&Bの表示の名前とledgerの`wandb_run_name`の違い（7節）、消したcacheと`cache_dirs`（9-4）。Anvilの`~/soap-cbs-t12s33`はjobがqueueにある間pullしない。3-3の無効の印と止めの解除は道具だけで行う。W&Bの送り直しの手順。
- notebook：commitの日の`notebook/2026-11-1x.md`に「TODO12 段階3-2・3-3（Anvil）: setup」の節（目的、6本、変える変数と固定する条件、指標、jobの形、時間の規則、止め、確かめのjob、投入の前の確かめのチェックボックス、`status`を走らせる時、todo12.mdの改定10・11へのリンク）。

## 16. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest tests/`の出力の全文と、同じMacで始めたcommitを走らせたときの失敗の名前の一覧。差（ないはず）。
3. 27・4つのファイルが変わっていないこと（2節のexit）。
4. 新しいファイルの全文と、todo12.md・README・notebookの差分。
5. `diff todo12_anvil_train.sbatch todo12_s33_anvil_run.sh`の全文。
6. Macで出せる範囲の`dry-plan`（13節のJSONはまだ模したもの）と`DRY_RUN`の表示。
7. specと違う実装にした点、spec外で判断した点（なければ「なし」）。照合のプログラムのexit codeと出力の形。保存点のファイルの名前。
8. CPUのテストで確かめられないこと（12節の確かめのjobで確かめるものと、確かめられないものを分ける）。
9. `git status`と`git diff --stat`。

## 17. 費用と容量【推測】
- 3-3：上限288 SU（6本×48時間）。見込みはtodo12.md 928〜936行。確かめのjob：1 SU以下。
- 保存点：約155 GB（todo12.md 821行）。runのフォルダ：各runに`inductor_cache`・`triton_cache`ができる（`track3_cmp_ledger.py` 696行）。3-3は約140〜250本【計算：60点×2.2〜4本＋3-2の8本】【改訂1：SF8】。
- 測った値【確認：2026-11-16 08:03 ESTのユーザーの出力】：numpy 2.5.3（`$PROJECT/envs/soap`）。3-1の1本のrunのフォルダ（`exp03-todo12-s3-anvrec_j22145731`、1×・K＝3,250）は`du -s` 373,680 KB（約365 MB）、1,156ファイル。`myquota`のprojectsは656.7 GB／5.0 TB（12.8%）、330.7K／1.0Mファイル（31.5%）。
- 見込み【計算・推測】：cacheを残したとして、250本×約365 MBで約91 GB（大きさがKに比例するなら、平均のKが1×の約1.6倍で約144 GB）、250本×1,156で約29万ファイル。保存点の約155 GBを足しても、容量は約0.9〜1.0 TB（5 TBの20%以下）、ファイルは約62万（上限の62%。流れMの分を除く）。
- compileのcacheを消す【決定：2026-11-16 08:03 EST、ユーザーが推薦を承認】：9-4のとおり、数えるrunと発散のrunの2つのcacheのフォルダを、runの後にdriverが消す。理由：3-3は3-1の約10倍のrunがあり、ファイルの数の上限を流れMと分け合う。cacheは記録（CLAUDE.md 3節）でなく、結果に使わない。退けた案：3-1と同じく残す。

## 18. 作業の順序と受け入れ条件
1. 実装の前の確かめ【改訂1：SF11・SF8。済み：2026-11-16 08:03 EST、17節の値】：numpyがある。容量とファイルの数は足りる。
2. Macの作業ツリー`~/Documents/soap-cbs-muoncmp`がcleanであることを確かめ、`git switch -c feat/14-6-muoncmp-s33-anvil origin/main`、`git branch --unset-upstream`。このspecを`specs/exp03/14-6_muoncmp_s33_anvil.md`として置く。
3. 8節→6・7節→4節→9節→5節→10節の第1段→11節→14節→15節の順。10節の第2段は後のcommitでよい。
4. 受け入れ：新しいテストがすべて通る。`pytest tests/`の失敗の名前の一覧が始めたcommitと同じ。27・4つのファイルが変わっていない。16節の報告。commit・push・mergeはしない（コードのレビュー1とユーザーの承認の後）。
5. コードのレビュー1の直しの後（ユーザー承認）：13節の3つのJSONをMacに持ち込む（13節）→ Claude Codeがbranchをcommit・pushする（mainにmergeしない）。
6. Anvil（Terminal 4）：`~/soap-cbs-t12s33`と`~/soap-cbs-t12tools`をcloneしてbranchのcommitにし、`mkdir -p ~/soap-cbs-t12s33/logs`。`check`の`DRY_RUN` → `check` → `sbatch --test-only`。
7. 確かめのjobを待つ間：コードのレビュー2 → 直し（jobの動きに関わらないものだけ）→ merge。流れMに3節の名前と置き場所を伝える（ユーザーを通して）。
8. 確かめのjobの出力をチャットのClaudeが読む。通れば、jobのcloneをmergeのcommitにし、確かめのjobのcommitからの差分が12節の範囲だけであることを`git diff --stat`で見る。
9. 投入の前の確かめ：CLAUDE.md 4.4、`claude/mentor_messages.md`、`myquota`・`mybalance`、W&Bのprojectと通知、流れM・流れKの予定、`all`の`DRY_RUN`、ユーザー自身の最後の確かめ → `all`。
10. 投入の後：`status`を、第1波が始まるまで約12時間ごと（11/19〜22は約6時間ごと）。10節の第2段を11/20ごろまでに足す。

## 19. 開かないもの（3-3のjobがすべてqueueからなくなるまで、todo12.md 866行）
- 3-3のledgerの置き場所（`runs_t12s33`）のファイルと一覧、driverの記録（`t12s33_plan/`）のファイルと一覧、runの親とrunのフォルダの中、`copy.out`、`$PROJECT/checkpoints/`の一覧、`$PROJECT/wandb/`の下の3-3のrunのフォルダの一覧と中身、本番の外側のjobのSlurmの出力（`logs/t12s33-*`）【改訂1：MF2・SF2】。
- W&Bのproject `soap-cbs-t12s33`（通知も切る）。W&Bの画面のproject以外の頁（ホーム、最近のrun）にも3-3のrunが出うるので、3-3のjobが走っている間は、ほかの流れの頁もURLで直接開く【改訂1：SF2】。
- 見るのは10節の道具の出力だけ。確かめのjobの出力は開いてよい（3-3の値ではない）。
- 流れM・流れKの結果、`todo9.md`・`todo10.md`、claude.aiのプロジェクトの`claude/streamM_*`・`claude/streamK_*`・`claude/note_streamM_*`（許可されたものを除く）・`claude/notes_from_streamM_*`。
- 実装とテストは模したデータだけを使う。写しのファイルの中身を開かない（`sb-table`がAnvilで読むのは時間と識別の欄だけ）。

## 20. 改訂2：コードのレビュー1の直し（ほかの節より優先する）
- 出所：`claude/14-6_code_review1_2026-11-16.md`。MF1・SF1〜SF3はチャットのClaudeがコードの行で確かめた（driver 76・148〜152・583〜595行、外側のjob 93〜98行、`track3_cmp_ledger.py` 923〜927行）。
### 20-1. 決めたこと【決定：2026-11-16 09:53 EST、ユーザーが推薦を承認】
1. 確かめのjobのseed（MF1）：`check`の2本のseedは、`$PROJECT/ledger/runs_t12s33_check`にすでにある同じ手法のrunの数＋1（12節の「seed 1」を替える）。同じ識別にならないので、出し直しても凍結の`train_precheck`が拒まない。人がAnvilでフォルダを移す手順は作らない。
2. 数えられないrunの後（SF3、報告の(3)(4)(6)、改定11の(12)）：
   - 9-4の分け方2（読めない）・4（D4）・5（treeが変わった）・9（そのほか）のrunは、`unstop`の記録で解けるまで、その組（D4・U9）かそのlabel（2・5・9）の`resume`を始めない（今の実装の(6)のとおり）。
   - `unstop`は8-10の止め（D4・U9）に加えて、分け方2・5・9のrunも受け付ける。記録の行に種類を書く。
   - 解いた後の`resume`は、そのrunの枠（1本目、3-2のS2・S3、Kの規則の枠）を同じK・次のseed（11〜20）・同じ保存点で走らせ直す（発散の走らせ直しと同じ形。`purpose`は新しい名前`stop_retry`とし、6節(d)の`purpose`の一覧に足す。枠〔`slot`〕は元のまま記録する）。解いたrunは数えない。`held`の状態はなくす。
   - 解いていないrunのある点は、`resume-summary`で「止めで終えた・解除待ち」と出し、「済み」と分ける。
3. 改定10の行番号（報告の(1)）：todo12.mdの改定10の(11)の「1036行」を「1037行」に、(12)の「1017行」を「1018行」に直す。改定11の(14)に記録する。
### 20-2. 直し（決めることはない）
- 5節（SF1）：外側のjobのtrapを`trap 'GOT=1; kill -USR1 "$DRIVER_PID" 2> /dev/null || true' USR1`とし、1回目の`wait`の後は`while [ "$GOT" = 1 ]; do GOT=0; code=0; wait "$DRIVER_PID" || code=$?; done`（`kill -0`を使わない。写しの379〜384行と同じ形）。
- 9-4（SF2、改定11の(13)）：USR1かcutoffを受けた後に終わったrunは、分け方が1（ledgerなし）でも8（落ちた）でも「時間」とし、点を「時間」で終える。`rebuild`も、記録に`signal`（USR1・cutoff）の行があるjobの、step Kに届いていないrunを「時間」とする。分け方6（止まった）と8（落ちた）は排他（`stopped_cap`が真なら8に当てない）。
- 9-4（K3）：写しを始めた直後に`usr1_at`・`cut_at`を見直し、受けていれば写しに送る。runの後に`self.proc=None`。
- 9-4（K5）：`cut`があるときは、`JOB_STOP_ROWS`より先に`cutoff`で終える。
- 9-1（K1・K2）：SIGUSR1のhandlerを、重い読み込み（numpyなど）より前に置く。読み込みに失敗したときに`LedgerError`などが未定義にならないよう、仮の例外の型を置く。
- 8-3：`L_aim`は`P.TARGET − P.MARGIN`・`P.TARGET + P.MARGIN`（`decide`の中と同じ値。specの3.275・3.285はその丸め）。
- 8-5：`points`に入れないのは「3-2の枠（S2・S3）のrun」（`purpose`が`s32`のものと、その`fail_retry`・`div_retry`・`stop_retry`）。解析のspecは、ledgerの`retry_of`をたどるか記録の`slot`で枠を知る。
- 8-9（K4）：時間の規則で飛ばしてKの規則へ進むのは、3-2の枠（`slot`がS2・S3）のrun。
- 8-10・9-2（K8）：ほかのjobが書いている途中のledgerを読んで`JSONDecodeError`になったら、5秒待って1回だけ読み直す。それでも読めなければ止め（8-10）として扱う。
- 10節（K11）：`invalidate`は、そのrunのjobに加え、同じlabelのjob（`t12s33-<label>`・`t12s33-<label>r*`）がqueueにある間も拒む（凍結の`invalidate`のR14と同じ向き）。
- 10節（K12）：`count-runs`・`pair-stop`の中身は計画のモジュール（凍結する）に置き、道具はそれを呼ぶだけにする。投入のスクリプトが呼ぶ道具の入り口（`count-runs`・`dry-plan`・`pair-stop`・`status`）は、第2段で変えない。
- 10節（K13）：`status`は、jobを止めたrun（分け方2・5・9）も、取っ手（job id、通し番号）と種類で出す。
- 10節・plan（K7）：`frozen-check`などが`OSError`を出すときは、型の名前だけを出す（パスにrun_idが入るため）。READMEの「W&Bの表示の名前」に、artifactの名前は`<run_id>-files`のまま（projectを開かなければ見えない）と書く。
- 12節（K9・K10・SF4）：
  - 外側の出力の確かめ：`t12s33 job:`・`t12s33 driver:`で始まらない行（Slurm・Anvilが足す行）は許し、一覧にして出す。禁止の文字列（`/50`・`/300`・`_K`・`val_loss`と、確かめのrunのK・seed）は、どの行にもあってはならない。driverの行は始めと終わりの2行だけ。
  - W&Bの表示の名前の確かめは、標準出力・標準エラーを捕まえた子のプロセスでW&BのAPIを読む。
  - 2本目のcacheの確かめは、「記録にcacheを消した行がない」で見る（フォルダがまだできていないことがあるため）。
- 14節（SF4）：
  - J1：変わった塊の中身をすべて（元と新の行の並び）期待の値と比べる。
  - D7：`resume`・`job_stop`・`group_stop`・例外・`dry-env`・`resume-summary`のエラーの文も見る。
  - W&Bの包み：偽の`wandb`（`init`の引数を記録するだけ）で、`name`が取っ手、`id`がrun_id、projectが`soap-cbs-t12s33`、戻した後に`U.PROJECT`と`wandb.init`が元に戻ることを確かめる。
  - 20-1と20-2のそれぞれに、テストを足す（確かめのjobのseed、`stop_retry`、`unstop`の新しい種類、`resume-summary`の「解除待ち」、外側の`wait`のコード〔trapの中に遅れを入れた形〕、USR1の後の`running`のrunが「時間」、`JSONDecodeError`の読み直し、`invalidate`の拒み）。
- 15節：改定11の文は、この改訂2で足した(12)〜(14)を含む文（15節の文）。todo12.mdの改定10の2つの行番号を直す（20-1の3）。
- notebook（K14）：`status`は`~/soap-cbs-t12tools`で走らせる、と書く。

## 21. 改訂3：コードのレビュー2の直し（20節とほかの節より優先する）
- 出所：`claude/14-6_code_review2_2026-11-16.md`（commit 4868472へのレビュー）。MF1・SF1はレビュー役が手元で再現した。確かめのjob 22250275（4868472）は、Anvilの保守で待っている間に取り消した（11:44 EST）。
### 21-1. 決めたこと【決定：2026-11-16 12:15 EST、ユーザーが推薦を承認】
1. 確かめのjobは、21-2の直しを入れた新しいcommitから出す。
2. `resume-summary`（9-6、11節）の種類：`decide`の終わりの状態（`identified`・`censored_above`・`censored_below`・`unidentified`・`unfittable`・`cannot_plan`）で終えた点と、Kの規則で続く点を、1つの種類「Kの規則（続き・済み）」にまとめて出す（lossから作った判定を点ごとに1ビット見せないため。todo12.md 866行）。ほかの種類（「落ちたrunの走らせ直し」「止めで終えた・解除待ち」「時間で終えた」「発散（seedを使い切った）」「未完了」「確かめ未了」）は今のまま。
3. `all`の6本の`sbatch`が途中で失敗したとき：投入のスクリプトは変えない。手順（READMEに書く）：(i)`all`の前に`DRY_RUN=1 … all`の出力をファイルに保存しておく（6本の`sbatch`の行が入る）。(ii)途中で失敗したら、`squeue`で出たjobを確かめ、チャットに諮る。(iii)諮った後に、(i)のファイルから残りのlabelの`sbatch`の行を、その順に手で出す（HEADが同じであることを`git log -1`で確かめてから）。
### 21-2. 直し
- MF1（jobの動きに関わる、確かめのjobだけ）：`check`のmodeでは、driverは9-3の組の止め（8-10）を見ない。`check`の置き場所の前の確かめのledgerで止まらないため。本番のmodeの動きは変えない。
- SF1（確かめのjobだけ）：`check`のmodeで`End`以外の例外が起きたら、確かめの失敗の一覧に「例外：<型の名前>」を入れ、`CHECK FAILED`とする。`CHECK PASSED`は、確かめの項目がすべて通り、jobの終わりの理由が`usr1`で、例外がなく、driverのexitが0のときだけ出す。
- K6（本番に関わる）：(i)計画のモジュールの`check_first_commit`が読むledgerの`JSONDecodeError`（`ValueError`）は、5秒待って1回だけ読み直す。それでも読めなければ、型の名前だけを出してexit 2。(ii)`read_unstop`も、読めない行があれば5秒待って1回だけ読み直す。それでも読めなければ`job_stop`（理由は型の名前だけ）。
- K7（本番に関わる、記録だけ）：driverは、USR1かcutoffに気づいた時（runとrunの間を含む）に、記録に`signal`の行（種類と時刻）を1回だけ書く。20-2・K1の`rebuild`の読み方（`signal`の行より後に終わったrunだけを「時間」とする）は変えない。
- K8（確かめのjobだけ）：W&Bの表示の名前の確かめは、子のプロセスの標準出力の最後の空でない行だけを比べる。
- K1（文書）：20-2の`rebuild`の文は「記録の`signal`の行より後に終わった（または『後』の行がない）runのうち、step Kに届いていないもの」と読む（実装どおり。改定11の(13)「受けた後に終わったrun」に合う）。分け方2・3・5・9のrunでも、この条件に当たれば「時間」とする。
- K4（道具）：`status`の「runs that stopped a job」は、`PL.classify`と同じ読み方で、`signal`の行より後に終わったstep K未満のrunを除く。
- K2・K5・K9・K11・K12（文書）：
  - README：`purpose`の行に`s32`・`stop_retry`と、3-2の枠は記録の「前」の行の`slot`で知る（`origin_purpose`は`stop_retry`をたどれない）と書く。`ended job_stop`で止めの一覧が`none`のときは、第2段の`redact-log`で`copy.out`の理由を見てから`resume`する、と書く。区分Aの無効の印の後の`unstop`は新しいseedの`stop_retry`になり、todo12.md 707行の「同じ計画で走らせ直し」とseedが違う点は、区分Aの改定のときに扱う、と書く。21-1の3の手順。
  - notebook：「Next」を「Anvilの保守（`claude/anvil_maintenance_2026-11-16.md`）の明けに、直しのcommitから確かめのjob」に直す。投入の前の確かめのチェックボックスに「確かめのjobの後、ログインノードで`sacct -X -n -P -j <確かめのjob id> -o JobID,JobName%40,Comment%80,Submit`のcommentが`<HEAD> t12s33 check`の形で出る（K9）」と「`sacctmgr -n -P show qos ai format=Name,MaxWall,MaxJobsAccruePA`で48時間のjobが受け付けられる」を足す。
- テスト：21-1の2と21-2の各項目（MF1：前の確かめのledgerにD4があっても`check`は止まらない、本番は止まる。SF1：例外で`CHECK FAILED`。K6：読み直し。K7：runとrunの間の`signal`の行。K8：最後の行。K4：`status`）。D7の文字列の確かめに、`resume-summary`の新しい種類を含める。

### 21-3. `resume-summary`の種類（21-1の2を替える）【決定：2026-11-16 15:05 EST、ユーザーが推薦を承認】
- 種類は次の5つだけにする：「落ちたrunの走らせ直し」「止めで終えた・解除待ち」「未完了」（障害で同じ識別の3本が落ちた・`train_precheck`が拒んだ）「確かめ未了」「そのほか（続き・済み）」。
- 「そのほか（続き・済み）」には、Kの規則で続く点、`decide`の終わりの状態で終えた点、時間で終えた点、発散（seedを使い切った）で終えた点、まだKの規則に入っていない点をまとめる。
- 理由：時間で終えたかどうかと、`decide`で終えたかどうかは、lossから作ったKや判定によるので、点ごとに見せない（todo12.md 866行）。`resume`を出すか決めるのに人が要るのは、止めの解除と障害の走らせ直しだけ。
- 表示だけの直しで、jobの動きは変わらない（確かめのjob 22253371〔`9050ea3`〕の出し直しは要らない。決め D3）。

## 22. 改訂4：道具の第2段の細部（2026-11-18）
- 出所：チャットのClaudeの決め（2026-11-18）。10節の第2段の規則を強くした。理由：10節の規則のままでは、最後の`step:K/K`の分子、保存点の名前、`train_time`と`step_avg`の比、時刻の差から、Kが分かる。22-1の消し方の4は、Claude Codeの指摘〔行の数からKが分かる〕を受けて、2026-11-18にチャットのClaudeが決めた。

### 22-1 `redact-log`
- 使い方：
  - `redact-log --job <id> --serial <NNN>`：そのrunの`<runの親>/copy.out`。runの親は、driverと同じ形（`<runs_root>/<job名>_j<job id>_r<NNN>`）で求める。
  - `redact-log --job <id> --serial <NNN> --track3`：そのrunの作業フォルダの`logs/<uuid>.txt`（Track 3のlog）。`copy.out`に出る`logs/….txt`の行で特定する。0本、または2本以上なら拒む。
  - `redact-log --outer --job <id>`：外側のSlurmの出力`$HOME/soap-cbs-t12s33/logs/<job名>-<id>.out`。job名は記録か`sacct`から求める。
- 消し方：
  1. 大文字小文字によらず、`loss`を含む行は、行ごと出さない。出さなかった行の数だけを、最後に出す。
  2. 残った行の数字は、すべて`<n>`に替える。整数・小数・指数表記（`3.2774`、`1e-10`、`02:51:13`、日付の各部分、パスの中の数字など）を含む。替えずに残すのは、Pythonのtracebackの`line <数字>`、`exit <数字>`・`exit code <数字>`・`returncode <数字>`・`signal <数字>`の数字だけ。
  3. 2の後、10節の名前（`_K`、`T12_K=`、`SWEEP_TRAIN_STEPS=`、`train_steps`、`--train-steps`、`step….pt`、`T12_SAVE_STEPS`、`SWEEP_SAVE_STEPS`、`--save-steps`）の後ろに数字が残っていないことを確かめる。残っていれば止まり、何も出力しない。
  4. 次の4つ：
     - 数字を<n>に替えた後、ファイル全体で2回目以後に出る行は出さない（順は最初に出た所のまま）。
     - ただし、Pythonのtracebackのまとまり（「Traceback (most recent call last):」の行から、字下げのない次の行〔例外の型の行〕まで）の中の行は、同じ行でもすべて出す。同じまとまり（数字を替えた後の行の並びが同じもの）が2回目以後に出たら、丸ごと出さない。
     - 最後は、lossの行の数ではなく「lossを含む行を除いた：あり／なし」と「2回目以後の同じ行を除いた：あり／なし」だけを出す。行の数・除いた数は、どこにも出さない。
     - テストに足す：毎stepの行と評価の行がK回くり返す模したcopy.outで、Kを変えても出力がまったく同じになること（K=50とK=3250で出力の文字列が一致する）。tracebackの中の同じ行が残ること。
- 出力は標準出力だけ。ファイルを書かない。読む前にファイルの大きさを確かめ、10 MBを超えるときは最後の10 MBだけを読む。
- 拒むもの：handleが記録にない、ファイルがない。拒む理由の文には、run_idとパスの数字を入れない。

### 22-2 `plan-check --label <label>`
- labelのすべてのjob（`t12s33-<label>`、`t12s33-<label>r<n>`）について、記録の「前」の行ごと（runごと）に、記録と、そのrunのledger（`runs_t12s33/<run_id>.json`）と、計画（計画のモジュール、13節のJSON）を照らす。
- 照らす項目（欄の名前はコードから決め、報告に一覧を書く）：
  - 識別：手法、β（`mu`）、バッチ、seed、test、K（記録の値とledgerの`train_steps`）、保存点、`CMP_LR_MULT`、purpose。
  - 72行列の記録：ledgerの`run_check`の結果のうち、行列の記録の行数がKと等しいことを示す欄（`track3_cmp_run_check.py`の欄から選ぶ）。
  - lr：`CMP_LR_MULT`が、LRの表（`todo12_s33_lr_table.json`）のその点の行の倍率と同じ。
  - SHA-256：
    - ledgerの`lr_table_sha256`と`sb_table_sha256`が、13節のJSONのSHA-256と同じ。
    - `code_sha256_t12s33`が、凍結するファイルの`SUBMIT_COMMIT`の版（道具のcloneの作業ツリーではない。`git show <commit>:<path>`で計算）のSHA-256と同じ。
  - 版：ledgerの版（cuda・cudnn・nccl・python・torch・triton）とpip freezeのSHA-256が、spec 14-5の4-1の期待の値と同じ。
  - pythonの版は、spec 14-5の4-1にないので、3.12.14と比べる（Anvilの`$PROJECT/envs/soap`を作った時の記録`notebook/2026-11-07.md` 61行。2026-11-18にユーザーが決めた）。
- 出力：
  - runごとに、handle（job id、通し番号）と、`ok`か`mismatch: <項目の名前>`か`ledger missing`（ledgerがまだない、またはrunが走っている）。
  - 最後に件数。
  - 値（K・loss・時間・run_id・SHA-256・パス）は出さない。
- ledgerは読むだけで、書かない。凍結したledgerの関数は`patched()`の中で呼ぶ（10節の最後）。

### 22-3 共通
- 本当の時計を読むのは`main()`の1か所だけ（10節）。
- 第1段のsub-commandの動きは変えない。

## 23. 改訂5：frozen-checkの基準（2026-11-21、3-3のrunの前。todo12.mdの改定15）
- 起きたこと：3-3の第1波の4本（2026-11-20 16:34〜16:46 EST）が、jobのスクリプトの`frozen-check`で止まった（driverの前、runは0本）。`frozen-check`は「最初の投入のcommit」をsacctのcommentから読むが、Anvilのsacctには、待っているjobと始まったばかりのjobのcommentが出ない。12節の確かめのjobは、本番のjobがない時に走ったので、この道を通らなかった。
- 直し：5節・11節の「0節のファイルが、最初の投入のcommitから変わっていない」を、「0節のファイルが、`$PROJECT/ledger/runs_t12s33`のrunの記録の`submit_commit`のそれぞれと同じ」とする。記録がなければ比べない。`PROJECT`がなければ止める。sacctは読まない。27のファイルと4つのファイルの確かめと、`--first`・`--no-first`は変えない。
- 変えたのは`scripts/track3_cmp_t12s33_plan.py`だけ（0節のファイル）。jobのスクリプトと投入のスクリプトの説明の文に残る「sacct」は、0節の差をplan moduleだけにするため直さない。
- 出し直し：todo12.mdの改定15の3・4のとおり。
- 14-7・14-8が書く「0節（`1ad7d1f`）」：14-8の道具が`1ad7d1f`から読むのは13節のJSON（LRの表とselectの写し）で、このcommitでも同じなので、読み方は変わらない。
