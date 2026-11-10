# spec 14-5：TODO12 段階3-1 案C（Anvil AI）の学習のjob、ledgerの包み、投入、判定（下書き、改訂5）

- 作成：2026-11-09（比較実験のチャットのClaude）。状態：改訂5（コードの独立レビュー2への対応、2026-11-10 09:3x EST）。改訂4はコードの独立レビュー1への対応（2026-11-10 01:xx EST）。specの独立レビューは改訂3まで（2026-11-09 23:25 ESTユーザー承認）。改訂3の実装（2026-11-10 00:27 EST報告）をコードの独立レビュー1（`claude/14-5_code_review1_2026-11-10.md`）が読み、その対応で改訂4にした。改訂4の直し（01:5x EST報告）をコードの独立レビュー2（`claude/14-5_code_review2_2026-11-10.md`）が読み、その対応で改訂5にした。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo12.md`の「段階3-1」と改定4〜7（改定7はcommit `4437186`、merge `7b9896f`）。このspecで改定8を足す（9節）。
- 決めたこと：`claude/14-5_decisions_2026-11-09.md`の決め1〜24（2026-11-09 12:01〜2026-11-10 09:23 EST、どれもユーザー承認）。決め11〜14は独立レビュー1（`claude/14-5_review1_2026-11-09.md`）への、決め15〜18は独立レビュー2（`claude/14-5_review2_2026-11-09.md`）への、決め19・20は独立レビュー3（`claude/14-5_review3_2026-11-09.md`）への、決め21〜23はコードの独立レビュー1への、決め24はコードの独立レビュー2への対応。決め15は決め11の一部を、決め16は決め14(a)の後半を取り下げた。
- 改訂1で直した所には【改訂1：M1】のようにレビュー1の指摘の番号を付ける（M＝must-fix、S＝should-fix、K＝検討）。改訂2で直した所には【改訂2：MF1】のようにレビュー2の番号を付ける（MF＝must-fix、SF＝should-fix、K-a〜K-g＝検討）。改訂3で直した所には【改訂3：MF-1】のようにレビュー3の番号を付ける（検討は【改訂3：検討】）。改訂4で直した所には【改訂4：M1】のようにコードのレビュー1の番号を付ける（検討は【改訂4：検討1】のように番号を付ける）。改訂5で直した所には【改訂5：SF-1】のようにコードのレビュー2の番号を付ける。
- このspecと改定7・8が食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- 流れM・流れKの結果と、3-1のlossの値を開かない（13節）。

## 0. 目的と範囲
- 改定7の20本をAnvil AIで走らせ、判定し、24条件のLRの表を作る。20本は、案Cの16本（8条件×A・O）と、偏りのない確かめの4本（MuonW・MuonHのrec 2本、dref 2本）。
- 作るもの（新しいファイルだけ）：
  1. `scripts/track3_cmp_ledger_anvil.py`：ledgerの包み（3節）。
  2. `experiments/exp03_track3_baseline/todo12_anvil_train.sbatch`：学習のjob。`todo12_train.sbatch`の最小差分の写しで、段階を問わない（4節）。
  3. `experiments/exp03_track3_baseline/todo12_s31_anvil_submit.sh`：20本の投入（6節）。
  4. `scripts/track3_cmp_s31_anvil.py`：案Cの点と状態、判定の順、印、差、偏りのない確かめ、締切、時間、24条件の表（5節・7節）。
  5. CPUだけのテスト：`tests/test_cmp_ledger_anvil.py`、`tests/test_cmp_s31_anvil.py`（8節）。
  6. 投入の前の確かめのjob：`checks/anvil_s31_job_check/anvil_job_check.sbatch`と`checks/anvil_s31_job_check/nccl_allreduce.py`（4-2、決め13）【改訂1：S1、改訂2：SF3】。
- 凍結するファイル（改定7の(7)。最初の投入の前にcommitし、投入のたびと判定を出すときに、最初の投入のcommitから変わっていないことを確かめる）：1〜4の4つ【改訂1：S2】。6は学習のjobに使わないので凍結しない。
- 変える文書：todo12.mdに改定8、README、notebook（9節）。
- 作らないもの：
  - 3-2・3-3の事前登録・投入・判定。
  - jobの投入（CLAUDE.md 2節）。
  - 既存のテストのファイルの変更（8-1、決め9）。
  - 3-2・3-3をAnvilで案Cのjobと並べて出すときのclone（K5）。このjobは`$HOME/soap-cbs-muoncmp`だけを受け付けるので、並べて出すなら3-2・3-3のspecで決める。
  - CLAUDE.mdの行（TODO12の名前の例外とAnvilの行）。spec 14-5のmergeの後に、別の小さなbranchで足す（決め10、2026-11-09 21:30 ESTユーザー承認）。それまで名前はREADMEの「名前」の節に記録する。理由：CLAUDE.mdはすべての流れが使い、流れM・Kのテストが中身を確かめる（止めていたテストは`16b7b31`までに緩められた見込み【推測：流れMの`eb9c387`〔「the CLAUDE.md test allows other streams' lines」〕がmainに入り、流れKはspec 12-2の改定4で自分の2行と目印の行だけを確かめる形にした〔ユーザー、2026-11-09 20:44 EST〕。テストの中身は開いていない】）。spec 14-5は最後の投入（2026-11-14 23:59 EST）に向けた急ぎの作業なので混ぜない。

## 1. 前提とする事実【確認】
### 1-1. リポジトリ（main `16b7b31`、2026-11-09 20:38 EST）
- `7b9896f`から`16b7b31`までに変わったのは、流れM・流れKの7ファイル（`experiments/exp03_track3_baseline/todo/todo9.md`、`specs/exp03/11-4a_muonh_s3_adapt.md`、`specs/exp03/12-2_klsoap_stage0.md`、`tests/test_muonh_s3.py`、`tests/test_todo10_s0.py`、`tests/test_todo9_s2.py`、`tests/test_todo9_time.py`）だけ（`git diff --name-status`、名前だけを見た。中身は開いていない）。CLAUDE.mdは変わっていない。
- 27のファイル：
  - `track3_cmp_s31.py` 129〜138行の`SWITCH_FILES`。
  - `c3e6025`から`16b7b31`までに変わっていない（`git diff --quiet`がexit 0、2026-11-09 20:4x EST）。下のコードの行の番号は`7b9896f`と同じ。
- テストの既知の失敗：handoffの1節（`7b9896f`で26件：`tests/test_cmp_s31.py`の日付の15件と、流れM・KのCLAUDE.mdのテストの11件）のうち、流れKの`tests/test_todo10_s0.py`の4件は、spec 12-2の改定4（merge `16b7b31`）で直った（ユーザー、2026-11-09 20:44 EST。原因は`aa4562e`でCLAUDE.mdの4行目が書き換えられたこと）。流れMの3つのテストのファイル（7件）も`c84e874`で変わったが、失敗が直ったかは【未確認】。
- `tests/test_cmp_s31.py`は`tests/test_cmp_s2.py`を読み込み、それが`scripts/track3_sweep_common.py`（37行で`import torch`）を読み込むので、torchのある環境（Mac）でしか走らない【確認：2026-11-09 21:1x EST、torchのない環境でimportが止まった】。時刻は、締切の前後を`BEFORE`・`AFTER`（32〜34行）で渡すテストと、本当の時計で投入のスクリプトなどを走らせるテスト（例：1283行の`consts`の「`DEADLINE_PASSED False`」）がある。
- `scripts/track3_cmp_ledger.py`：
  - `CLUSTER = "bridges2"`（97行）、`EXPECTED_CLUSTER = CLUSTER`（568行）。
  - `train_start_record`は、`SLURM_CLUSTER_NAME`が`EXPECTED_CLUSTER`でなければ止まる（1160〜1162行）。ledgerの`cluster`には環境の値を書く（1211行）。
  - 段階1の`start_record`は、`cluster`に定数`CLUSTER`を書く（344行）。
  - `seed_role`は、段階3で`is_s31_test`ならdevelopment、ほかはrepeat（1196行）。`is_s31_test`は`S31_TEST`か`dref`（727〜730行）。
  - `wandb_group`は`group(stage)`（1210行）。
  - テスト名は1〜7文字（553行）。run_idは64文字まで（98行）。
  - `train-cluster`は`EXPECTED_CLUSTER`を出す（1587行）。
  - `load_all`が読むのは`exp03-step6-muoncmp-s*_*.json`だけ（240〜246行）。`train_runs`（738〜741行）、`s31_runs`・`s31_generation`、`train_generation`は、どれも`load_all`を通してledgerを読む。
  - ledgerの置き場所は最初の`train-start`が作る（`track3_sweep_ledger.start` 241行の`mkdir`）。置き場所がないときの`glob`は空のリストを返す（Python 3.10と3.13で確かめた。環境の3.12は【推測】で同じ）。
  - `env_snapshot`に書く変数は、名前が`TORCH`、`PYTORCH`、`NVIDIA`、`CUDA`、`LD_`、`PYTHON`、`OMP_`、`WANDB_`、`SLURM_`で始まるものだけ（574行）。`PATH`、`CC`、`CXX`は入らない。
  - `step_k_state`（822行〜）は、ledgerの`work_dir`・`sweep_out`の中のTrack 3のlogと`metrics.jsonl`、`slurm_out(rec, repo)`＝`<repo>/logs/<job名>-<job id>.out`を読む（値は出さない）。runのフォルダがなければ止まる（`log_state`）。`logs/`がないのは「logなし」として扱う。
  - `step_seconds`は、`train-finish`が、step Kのval行と最初のval行（step 0の後）の`train_time`の差を、そのstep数で割った値（1355〜1366行）。
  - `train_start_record`は、版を`software`（jobの`VERSIONS_PY`が出すJSONをそのまま。torch、CUDA、cuDNN、NCCL、tritonなど）と`torch_version`・`cuda_version`・`triton_version`に、manifestのSHA-256を`manifest_sha256`に書く（1205〜1217行）【改訂1で確認】。`VERSIONS_PY`（`todo12_train.sbatch` 220〜236行）は、cuDNNを整数（`torch.backends.cudnn.version()`、例：`92400`）、NCCLを文字列（`".".join(...)`、例：`"2.30.7"`）で出す（232〜233行）【改訂2で確認：MF6】。
  - `train_precheck`（904行〜）：段階3-1の条件のrunは条件ごとの世代（`s31_generation`）で、ほか（drefと`anvrec`）は（段階、テスト、手法）ごとの世代（`train_generation`、983行〜）で、同じ識別のrunを`MAX_RETRIES`＋1本（3本）まで数える。走らせ直しは、同じ識別の最新の有効なrunだけ、`retry_case`（874〜903行）を通るときだけ。`retry_case`は、`complete`のrunと、step Kに届いたrunを拒む（884〜887行）【改訂1で確認】。
  - `invalidate`（463行〜）：ledgerに`invalid`、`invalid_reason`（`--reason`の文）、`invalidated_at`を書く（517行）。条件のrunは同じ条件のjobがqueueにないときだけ（`queue_jobs`、486行）、ほかのrunは同じ段階・テストのjobがqueueにないときだけ（`queue_names`、497〜507行）印を付ける。どちらのqueueの読み方も引数で渡せる（463行）【改訂2で確認：SF5】。世代は、無効の印のrunのうちstep Kに届いたか発散したもの（`counted_invalid`、971行〜）の、最も遅い`invalidated_at`の後に始まったrunで作る。step Kに届かず発散もしていないrunに印を付けても、世代は変わらず、そのrunは世代の本数に数える（`eval_point`の`same`、`train_precheck`の`generation`は無効のrunも数える）【改訂2で確認：MF1】。`s31_blocked`は、その印より前に始まった有効なrunが残る条件を、すべての点を新しく走らせるまで止める（D3）【改訂1で確認】。
- `experiments/exp03_track3_baseline/todo12_train.sbatch`：
  - `#SBATCH --partition=GPU-shared`・`--gpus=h100-80:1`（2・3行）。
  - 作業ツリーが`$HOME/soap-cbs-muoncmp`であることを確かめる（50〜52行）。
  - ledgerは`$PROJECT/ledger/runs`（115行）。run、W&B、dataのパスは`$PROJECT`から作る。
  - 学習のcacheはrunのフォルダの中（`train_env`）。dataのリンクはrunごとに作る。
  - 版（torch、CUDA、cuDNN、NCCL、triton）とpip freezeのSHA-256は、学習の前に出して記録するだけで、比べない（7）。
  - manifestは、あるかどうかだけを見る（154行）。SHA-256は比べない【改訂1で確認：S11】。期待の値は`a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28`（改定7の(3)(iv)の`a9c63e45…`の全桁。Bridges-2の値は`experiments/archive_2026-10/todo5.md` 90行。Anvilの`$PROJECT/data/track3/manifest_103.json`も同じ値で、104ファイルのSHA-256がmanifestと一致【確認：`claude/anvil_env_2026-11-07.md`のデータの節、2026-11-07】）。
  - `set -euo pipefail`（41行）。`export WANDB_DIR=$PROJECT/wandb`（122行）。`$PROJECT/wandb`があるかは確かめない【改訂1で確認：K8】。
  - `DRY_RUN`：`SLURM_JOB_ID`がなければ時間の上限を確かめず、GPUの名前などは`<nvidia-smi name>`のような置き字にし、ledgerもフォルダも作らずに`DRY_RUN: nothing was run`で終わる（196〜197行、238〜241行、267〜279行）。job名は`exp03-todo12-s<段階>-<テスト>`でなければ止まる（`SLURM_JOB_NAME`がなければその名前とみなす）。
- `scripts/track3_cmp_w.py`・`track3_cmp_h.py`：学習のstepの行`step:<step+1>/<K> train_time:<秒、小数3桁>s step_avg:<ms、小数2桁>ms`は、毎stepに`log=False`でSlurmの出力にだけ書かれる（w：415〜416行、h：465〜466行）。val行`step:<N>/<K> val_loss:… train_time:…s step_avg:…ms`はTrack 3のlogとSlurmの出力の両方に書かれる（w：379〜380行、h：424〜425行）。どちらの`train_time`も、valの時間を除いた学習の時間（`training_time`）から作る（w：378〜381行、414〜416行）【改訂1で確認】。
- `scripts/upload_track3_cmp_wandb.py`：groupは`rec["wandb_group"]`、idとnameはrun_id、`resume="allow"`（127〜129行）。
- `scripts/track3_cmp_s31.py`：
  - `THRESHOLD = 1/500`（112行）、`DEADLINE = "2026-11-07T23:59:00-05:00"`（116行）。
  - `check_counted`（465行〜、V9）は、`cluster`が`bridges2`でないか、`code_sha256`が段階3の表でなければ止まる。`eval_point`（493行〜）が数える点ごとに呼ぶ。
  - `evaluate(ledger_dir, pairs, queue, now, repo)`（664行〜）：点の状態、D4（数えるrun〔drefを含み、重複として外したrunも含む〕の`check_failed`で組を止める、678〜691行）とU9、締切の後の印（`now`が`DEADLINE`の後で、その条件のjobがqueueにないとき、694〜699行）。`select`（1031行〜）、`lr_table`（735行〜）は止めた組をまるごと外す。
  - 点の状態（`eval_point` 493〜545行、`run_state` 443〜462行。本数は世代の中だけで数える。drefは`eval_dref` 575〜582行が`generation_of` 546〜556行の世代を渡す）：`waiting`、`absent`（数えるrunもqueueのjobもない、519〜522行）、`usable`、`diverged`、`check_failed`（step Kに届き記録の確認が通らない）、`unusable`（step Kに届いたか、ツリーが変わって発散したが、使える点の条件を欠く）、`retryable`（step Kに届かず発散もせず、世代の中の本数が3本以下）、`exhausted`。
  - `parse_queue`（350〜372行）は、名前が`is_s31_test`に当たらないjobの`test`を`None`にする【改訂1で確認：S5】。
  - 印がそろう前の出力【改訂1で確認：M1】：`e4_checks`（782〜810行）は`complete`によらず各行に`check`（`dang_check_needed`か`within`）を入れ、値だけを`complete`のときに書く。`select`の表示（1087行）は`dang_check_needed`の一覧を出す。`lr_table`（753行）は`needs_setting_check`を付ける。元の`select`は、点の値と`recorded_only`（V8）を`complete`のときだけ書く（1052〜1056行）【改訂2で確認：MF3】。
  - 元の`plan_missing`はdrefに`CL.train_blocked`を当てる（836〜842行）。元の`status_lines`は`needs_rerun`の条件の`invalidate`の命令を出す（976〜987行）【改訂2で確認：SF4】。
- `experiments/exp03_track3_baseline/todo12_s31_submit.sh`：見張りを超えるときは`WARNING`を出し、そのまま`yes`を待つ（266〜269行。拒まない）【改訂2で確認：MF2】。
  - 点の`CMP_MU`と`CMP_LR_MULT`の文字列は`mu_text`（234〜235行、`repr`）と240行（`repr(float(…))`）で作る。中心と基準のβは`-`。

### 1-2. Anvil（`claude/anvil_env_2026-11-07.md`と、2026-11-09 13:5x・14:0x・21:0x ESTのユーザーの出力）
- Slurmの設定：`ClusterName = anvil`、`AccountingStoreFlags = job_comment,job_env,job_script`、`JobSubmitPlugins = lua`。
- `--comment`：`squeue`の`%k`と`scontrol`に、書いたまま残った。確かめに使ったのは`--hold`のjob 22113208で、結果は`CANCELLED`、`Elapsed 00:00:00`。
- 使用量と置き場所：
  - `mybalance`：`cis261753-ai`は上限415.0 SU、使用0.0。
  - `squeue -u $USER`：jobなし。
  - `myquota`：projectsは649.5 GB、30.73万ファイル（上限100万の29.3%）。
  - git 2.43.7。`squeue`と`sbatch`は`/usr/bin`。
  - `$PROJECT/ledger/runs`はまだない。
- 環境・データ・GPU・Slurmの枠：
  - 環境：`$PROJECT/envs/soap`（pip freeze `d14a0a46…`）。
  - データ：`$PROJECT/data/track3`（manifest `a9c63e45…`）。
  - GPU：H100 80GB HBM3、ドライバ615.71.09。
  - 枠：partition `ai`、アカウント`cis261753-ai`、1 job 48時間、1人12枚。
  - メモリと料金：メモリは既定でGPU1枚あたり240,000 MB。`billing`はGPUの枚数だけで決まる。
- ログインのshellの環境（既定のmodule：gmp、mpfr、mpc、zlib、gcc/11.2.0、libfabric、numactl、openmpi/4.0.6、xalt/2.10.45〔sticky〕、modtree/cpu）：
  - `LD_LIBRARY_PATH`：spackのopenmpi、numactl、libfabric、gcc 11.2.0の`lib64`と`lib`、zlib、mpc、mpfr、gmpの9か所。CUDAのライブラリの場所はない。
  - `LD_PRELOAD=/apps/anvil/external/apps/xalt2/xalt/xalt/lib64/libxalt_init.so`。
  - `CC=mpicc`、`CXX=mpiCC`。`gcc`はspackの11.2.0。`PYTHON*`・`TORCH*`・`OMP_*`・`WANDB_*`の変数はない。
- 11/7の環境の確かめのjob（22036421、`--cpus-per-task=8`、環境は投入したshellから引き継いだ）では、`gcc`はspackの11.2.0、`/usr/bin/cc`もあった。torchの読み込み、`torch.compile`、W&Bへの送信が通った（`checks/anvil_2026-11-07/env_check_22036421.out`）。12 CPUで、`LD_LIBRARY_PATH`・`CC`・`CXX`を外した状態は試していない【改訂1：S1】。jobの`date`は`EST`の時刻を出した（同じファイルの最後の行）。bf16の行列積は790 TFLOPS（node h009）。Bridges-2の同じ測り方の値はなく、比べられない。
- `sacct`【改訂2で確認：SF8・S6、2026-11-09 22:5x ESTのユーザーの出力】：`sacct -j 22113208 -X -n -P -o JobID,JobName%60,Comment%80,Submit,State`は`22113208|commentcheck|0000000 muonw B524288 lr95c|2026-11-09T13:53:11|CANCELLED by 8401905`。`--comment`の文字列はsacctのCommentに残る。Submitの時刻にタイムゾーンは付かない。job 22113208の名前は`commentcheck`で、`exp03-todo12-s3-*`の形でない。
- 優先度はAGEとPARTITIONで決まり、FAIRSHAREの列はない（`sprio`、11/7）。待ちの観測は2回だけ（11/7：15分のjobが2時間32分待ち、`ai`で536本待ち、`StartTime`の見込みは11/15と出た）。
- clone：Anvilの`~/soap-cbs`は`c3e6025`。`~/soap-cbs-muoncmp`はまだない。

### 1-3. Bridges-2（写しと投入の記録）
- 段階2の6本（job 50255262〜50255269）：
  - CPU：どれも`SLURM_CPUS_ON_NODE=12`、`SLURM_JOB_CPUS_PER_NODE=12`、partition `GPU-shared`（`SLURM_CPUS_PER_TASK`は記録にない）。
  - 環境（MuonW seed 0、job 50255262の`env_snapshot`のうち`SLURM_*`以外）：`CUDA_VISIBLE_DEVICES=0`と`WANDB_DIR`だけ。`LD_*`、`PYTHON*`、`TORCH*`、`OMP_*`はない。値を隠した変数もない。
  - Slurmの出力はhomeの写しの`soap-cbs-muoncmp/logs/`に6個（`exp03-todo12-s2-repro-<job id>.out`）。`exp03-todo12-s2-repro-50255262.out`で、`^step:[0-9]+/[0-9]+ train_time:[0-9.]+s step_avg:[0-9.]+ms$`に一致する行は3,250（接頭辞なし、1 stepに1行。行の中身は出していない）【改訂2で確認：K-f】。
  - 1 stepの時間は、MuonW 1.090〜1.098秒、MuonH 1.093〜1.136秒。1×の時間は1:03〜1:10（todo12.mdの段階3-1の「費用」）。
- 写しの場所：
  - Ocean→`/anvil/projects/x-cis261753/bridges2_backup_2026-11/`（2026-11-07 16:48〜17:19に写した）。ledgerは`…/bridges2_backup_2026-11/ledger/runs/`。
  - home→`/anvil/projects/x-cis261753/bridges2_home_backup_2026-11/`（2026-11-08 00:23〜00:24）。Slurmの出力は`…/bridges2_home_backup_2026-11/soap-cbs-muoncmp/logs/`。
  - runのフォルダの`data/fineweb10B`のリンクは写っていない（`claude/ocean_backup_2026-11-07.md`）。
  - 一覧（2026-11-09 21:0x ESTのユーザーの出力）：`_verify_2026-11-07/list_anvil.txt`はSHA-256 `141d710b713e77cda6b3f82a128cf9e8ade4a27857042420d151cfad3e458eb4`、206,261行。`~/list_home_anvil.txt`は`d8b13b816208a4ef6628595185389c5433df41aacf4aa662e7aacb64004e05f5`、7,625行。1行は「写しの根からの相対パス」TAB「大きさ（バイト）」。
- 3-1の記録（`claude/todo12_s31_submission_2026-11-05.md`）：
  - 74本（job 50281963〜50282050）は2026-11-07 12:01 ESTにすべて`COMPLETED`。そのときの`status`は、両組`going on`、16条件`inside`、8条件`needs_ext`、drefは2本とも`usable`。
  - job 50302846（条件1の外側の点`lr95p2`）は11/7 14:14:09にledgerを作った直後に止まり、14:21:47に`TIMEOUT`。Track 3のlogなし、`final_step`なし、`diverged`偽、`stopped_cap`真、`run_check_ok`偽（step Kに届いていないのでD4に当たらない）。ledgerは写しにある。
  - 15:3x ESTに外側の点7本（50331360〜50331366）、15:4x ESTに50302846の走らせ直し50331394を投入。8本はどれも走らず、ledgerはない。
  - 16条件の`inside`は、外側の点が1本も走っていない時点の印なので、選ばれた点はどれも中心（`c`）【推論：`mark_of`は端を選ぶと外側の点が決まるまで`needs_ext`にする】。
  - homeの写しの`soap-cbs-muoncmp/logs/`には、`exp03-todo12-s3-*`のSlurmの出力が75個（74本と50302846）。50302846のフォルダには`pip_freeze.txt`、`run_check.json`、`run/`があり、`run/`には空の`data/`と`gpu_memory.csv`だけ（`logs/`と`sweep/`はない）（2026-11-09 21:0x ESTのユーザーの出力）。

## 2. 変えてはいけないもの【決定】
- 27のファイル：
  - 投入のときと判定を出すときに、`git diff --quiet c3e6025 <そのcommit> -- <27のファイル>`で確かめる（改定7の(7)）。
- 改定7の規則：
  - 変えるなら改定の記録が要る（足すものは改定8、9節）。
  - 8条件のうち一部だけ扱いを変えない。
- 写し（`bridges2_backup_2026-11/`、`bridges2_home_backup_2026-11/`）：
  - 書き込まない。パスの読み替えはメモリの中だけで行う。
- 既存の記録（CLAUDE.md 3節）：
  - ledger、log、W&Bのrunを変えない・消さない。
- 既存のテストのファイル（決め9）とCLAUDE.md（決め10）。
- ledgerの置き場所：
  - Anvilのledger（`$PROJECT/ledger/runs`）と、写しやBridges-2のledgerを混ぜない。
- 凍結する4つのファイル（0節の1〜4）：
  - Anvilの最初の投入の前にcommitし、投入のたび（6-2）と判定を出すとき（7-9）に、最初の投入のcommitから変わっていないことを確かめる（改定7の(7)）【改訂1：S2】。
  - 最初の投入のcommit：7-7の読み方（20本の点のテスト名のjob）でAnvilの`sacct`を読み、最も早く投入したjobのcommentの頭のHEAD（commentは`<HEAD> <手法> B<B> <テスト>`）。そのjobがledgerを作っていれば、ledgerの`submit_commit`と一致することも確かめる【改訂3：SF-7】。
  - 後の手順の枝（7-5の発散・無効の印・走らせ直し）は、このspecで作る。最初の投入の後にコードを足さない（決め11）【改訂1：M3】。
  - 凍結したコードで先に進めない所（時間の規則で止めた種類〔6-5〕、180 SUの上限〔6-4〕）は、凍結したコードでは変えない。続けるときは、改定7の(7)の例外を決める改定（変えるファイルと行、レビューを含む）が要る（決め20、改定8の(8)）【改訂3：SF-4】。

## 3. ledgerの包み：`scripts/track3_cmp_ledger_anvil.py`（決め1・2）
- 標準ライブラリだけ（元と同じく、ログインノードでも動く）。`track3_cmp_ledger`（以下CL）を読み込んで使う。
- 読み込んだだけではCLを変えない。`main()`の中でだけ次の2つを差し替え、終わったら`try/finally`で元に戻す（同じプロセスで元のコードを使うテストや判定のスクリプトに影響させないため）：
  1. `CL.EXPECTED_CLUSTER`を`"anvil"`にする。これで`train-start`は`SLURM_CLUSTER_NAME`が`anvil`のときだけ通り、ledgerの`cluster`は`anvil`になる。`train-cluster`は`anvil`を出す。
  2. `CL.train_start_record`を包む。元の関数で記録を作った後に、次の4つだけを行う：
     - (a)`wandb_group`を`exp03-step6-muoncmp-s<stage>-anvil`にする。
     - (b)テスト名が`anvrec`なら`seed_role`を`check`にする。ほかの`seed_role`は元のまま。
     - (c)欄`anvil_code_sha256`を足す。中身は、包みと`todo12_anvil_train.sbatch`の、リポジトリの根からのパスとSHA-256。
     - (d)写しのledgerの置き場所（`/anvil/projects/x-cis261753/bridges2_backup_2026-11/ledger/runs`）に、同じrun_idのファイルがあれば止まる（`LedgerError`）。AとBのrun_idはjob idだけが違い、W&Bのrunのidはrun_idで`resume="allow"`のため。
- 受け付けるsub-command：
  - `train-code-check`、`train-run-id`、`train-env`、`train-precheck`、`train-start`、`train-finish`、`train-list`、`train-cluster`、`train-blocked`、`invalidate`。
  - 段階1のもの（`s1-plan`、`s1-env`、`s1-precheck`、`start`、`finish`、`run-id`、`cap-h`）は拒む。段階1の`start_record`は`cluster`に定数`bridges2`を書く（344行）ため。
- `--ledger-dir`が写し（`bridges2_backup_2026-11/`か`bridges2_home_backup_2026-11/`）の中なら、どのsub-commandも拒む（パスは`resolve()`してから比べる）。
- `train-finish`は、対象のledgerの`cluster`が`anvil`でなければ拒む。
- `invalidate`で`check_failed`のrunに戻せない印を付けない（決め22）【改訂4：S1】：印を付けるjobのledgerが、`run_check_ok`が偽、`final_step`が`train_steps`と同じ、かつ「`diverged`が真でない、または`tree_changed`が真」（`S.run_state`の`check_failed`と同じ形をledgerだけで見る。`S.run_state`は木が変わったrunの発散を発散として扱わない、`track3_cmp_s31.py` 452行）【改訂5：検討1】とき、頭が`[caseC:div]`か`[caseC:rerun]`なら拒み、「D4は`[caseC:D3a]`でだけ解ける」と出す。元の`CL.invalidate`は付け直しを拒む（508〜510行）ので、誤った印は戻せないため。
- `invalidate`【改訂1：M3、決め11】：対象が段階3で、テストが20本の点のテスト（8条件のA・Oのテスト、`dref`、`anvrec`）のledgerなら、`--reason`の頭が次の3つのどれかでなければ拒む（7-5-2）。ほかは元のまま。
  - `[caseC:D3a]`：誤りが見つかった（改定7の(2)(i)と(3)、D3の(a)）。
  - `[caseC:div]`：発散の後の確かめで誤りが見つからず、1回だけ新しく走らせる（改定7の(2)(i)）。
  - `[caseC:rerun]`：使えない点の走らせ直し（A・Oは改定7の(2)(ii)の①、(4)は改定7の(4)）。
  - 頭と状態の組み合わせ（例：`[caseC:div]`は発散したrunのある条件にだけ）は、包みでは確かめない。7節の`status`が印を付ける命令を頭と一緒に出し、7節の選び方のスクリプトが印と状態の食い違いを`status`の行に出し、`select`が止まる（7-5-2）【改訂2：K-a、改訂3：SF-1】。
  - 作り方【改訂3：SF-3】：元の`CL.main`は`invalidate(args.ledger_dir, args.job, args.reason)`を既定の引数で呼び（1547行）、既定の引数`queue_names=queue_job_names`は関数を定義した時に決まる（463行）ので、差し替えでは効かない。そこで包みは、`invalidate`のsub-commandを`CL.main`に渡さずに自分で受け、頭を確かめた後に`CL.invalidate(ledger_dir, job, reason, queue_names=<下の読み方>)`を直接呼ぶ。表示と終わりのコードは元の`main`の`invalidate`の分岐と同じにする。
  - dref・`anvrec`のrun（条件でないrun）に印を付けるときの`queue_names`【改訂2：SF5、改訂3：SF-3】：`squeue -u $USER -h -o "%j|%k"`を読み、job名が同じ（`exp03-todo12-s3-<テスト>`）で、commentの手法が、印を付けるjobのledgerの`cmp_method`と同じjobの名前だけを返す。commentが`<HEAD> <手法> B<B> <テスト>`の形で読めないjobは、同じ手法とみなして返す（拒む側に倒す）。印を付けるjobのledgerが1つでないか、`cmp_method`がないときは止まる。世代は（段階、テスト、手法）で区切る（`train_generation`、`generation_of`）ので、ほかの手法のjobはこの印の影響を受けない。条件のrunは元のまま（同じ条件のjob、`queue_jobs`）。
  - Anvilでは、無効の印はこの包みの`invalidate`だけで付ける（元の`scripts/track3_cmp_ledger.py invalidate`は頭を確かめないので使わない。READMEとnotebookに書く）【改訂3：検討】。
- `train-precheck`：元のまま（A・O・(4)のどれも世代ごとに3本まで、U12、改定7の(1)）【改訂2：MF1、決め15。改訂1の「(4)は世代をまたいで数える」は取り下げた】。
- 元のledgerとの違い（`EXPECTED_CLUSTER`だけを`anvil`にした元の`train_start_record`と比べて）：`wandb_group`、`seed_role`（`anvrec`だけ）、`anvil_code_sha256`（足す）。ほかの欄は同じ。この違いのほかが同じことを、8節のテストで確かめる。

## 4. 学習のjob：`experiments/exp03_track3_baseline/todo12_anvil_train.sbatch`（決め1・4・5）
### 4-1. 元のjobとの違い
- `todo12_train.sbatch`の写し。違いは下の表の行だけ。表にない行（入力の確かめ、R7で拒む変数、`SHA256SUMS`、7つのコードの確かめ、設定とshardの確かめ、時間の上限の確かめ、precheck、runのフォルダ、dataのリンク、学習、学習の後の確かめ、記録の確認、`train-finish`、W&B、`DRY_RUN`）は変えない。段階を問わない形は元のまま。

| 項目 | `todo12_train.sbatch`（Bridges-2） | `todo12_anvil_train.sbatch`（Anvil） |
|---|---|---|
| partitionとアカウント | `--partition=GPU-shared`（アカウントは既定） | `--partition=ai`、`--account=cis261753-ai` |
| GPU | `--gpus=h100-80:1` | `--gpus-per-node=1` |
| CPU | 書かない（段階2の6本は12） | `--cpus-per-task=12`。jobの中で`SLURM_CPUS_ON_NODE`が12でなければ、何も作る前に止まる（決め4）。`DRY_RUN`で`SLURM_JOB_ID`がなく、`SLURM_CPUS_ON_NODE`もない（ログインノード）ときだけ「確かめない」と出して進む（元の時間の上限の確かめ〔196〜199行〕と同じ形）。ほかの場合に`SLURM_CPUS_ON_NODE`がなければ止まる【改訂2：SF3、改訂3：検討】 |
| `--output`・`--no-requeue`・`--signal=B:USR1@300` | あり | 同じ |
| 環境の引き継ぎ | `--export=ALL,…`（投入のスクリプト） | 同じ（決め5） |
| 環境をそろえる | なし | jobの先頭（入力の確かめの前）で、`LD_LIBRARY_PATH`、`CC`、`CXX`の値をjobのlogに書いてから外す（`unset`）。`LD_PRELOAD`（XALT）は外さず、logに書く（決め5、案A'）。`DRY_RUN`でも同じ |
| ledgerのコマンド | `scripts/track3_cmp_ledger.py` | `scripts/track3_cmp_ledger_anvil.py`（3節） |
| 作業ツリー | `$HOME/soap-cbs-muoncmp` | 同じ（Anvilのhome） |
| `$PROJECT` | 引き継いだ値 | 引き継いだ値が`/anvil/projects/x-cis261753`でなければ止まる。期待の値は4-1の下の「期待の値のまとまり」に書く【改訂2：SF9、改訂3：SF-6】 |
| 版とpip freeze | 学習の前に出して記録するだけ | 記録に加え、学習の前に期待の値と比べ、違えば何も作る前に止まる。期待の値：torch `2.14.0+cu130`、CUDA `13.0`、cuDNN `92400`、NCCL `2.30.7`、triton `3.8.0`、pip freezeのSHA-256 `d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0`、GPUの名前`NVIDIA H100 80GB HBM3`。改定7の(3)(v)と(7)の数える条件を、SUを使う前に当てる。比べる値は`VERSIONS_PY`のJSONの型どおり（cuDNNは整数`92400`、NCCLは文字列`"2.30.7"`、ほかは文字列）【改訂2：MF6】。`DRY_RUN`では、GPUの名前を比べない。`DRY_RUN`で、GPUが見えない（`if nvidia-smi -L > /dev/null 2>&1`が偽。`set -e`で止まらないよう`if`の中で呼ぶ）ときに限り、cuDNNかNCCLの版が`unavailable`か`null`（cuDNNが読めないとき`torch.backends.cudnn.version()`は`None`を返しうる【推測】）なら、その旨を出して比べない（ほかの場合は比べ、`null`は違いとして止まる。4-2の確かめのjobは計算ノードなので比べる）【改訂1：K8、改訂2：SF3、改訂3：検討】 |
| manifest | あるかだけを見る | 加えて、SHA-256が`a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28`でなければ、何も作る前に止まる（改定7の(3)(iv)）。`DRY_RUN`でも同じ【改訂1：S11】 |
| W&Bの作業の場所 | `WANDB_DIR=$PROJECT/wandb`を書くだけ | 加えて、`$PROJECT/wandb`がフォルダでなければ、何も作る前に止まる【改訂1：K8】 |
| 環境の記録 | `env_snapshot`（ledger） | 同じ。加えてjobのlogに、`PATH`、`( set +u; module list ) 2>&1 \|\| true`の出力（`set -u`と失敗のどちらでも止まらず、終わりのコードをlogに書く）、`command -v gcc`と`gcc --version`の1行目、`LD_PRELOAD`を書く。外した後の変数と、ないことがある変数は`${CC-}`の形で読む。`scontrol show job`は`$JOB`（`SLURM_JOB_ID`）があるときだけ走らせる（下の「メモリ」の行も同じ）【改訂1：S1、改訂2：SF3】 |

- 決め5の理由（2026-11-09 14:05 ESTユーザー承認）：外す3つの変数は、Bridges-2の段階2のjobの記録にないもの（`LD_*`は1つもない）か、学習に要らないもの（MPIのwrapper）。外せばBridges-2の記録に近づく。3つは一緒に外す（`CC=mpicc`だけを残すと、作ったものがMPIのライブラリを見つけられないおそれがある【推測】）。`CC`を外すとTritonはPATHの`gcc`（spackの11.2.0）を使う見込み【推測】。XALTは計算に関わらないサイトの利用記録の仕組みと見て【推測】残し、「分かっている違い」として報告する。外した後もtorchが読めることは、`DRY_RUN`（ログインノードで版を出す）と最初のjobの版の確かめで分かる。
- 時間の上限：投入のスクリプトが`--time=03:00:00`と`CAP_MIN=180`を渡す（改定7の(6)）。jobの中の確かめは元と同じ。
- メモリ：`--mem`を書かない（既定でGPU1枚あたり240,000 MB）。`$JOB`があるときだけ、jobのlogに`scontrol show job "$JOB"`の`AllocTRES`を書く。
- 期待の値のまとまり【改訂3：SF-6】：`$PROJECT`（`/anvil/projects/x-cis261753`）、版（torch、CUDA、cuDNN、NCCL、triton）、pip freezeのSHA-256、manifestのSHA-256、GPUの名前、CPUの数（12）を、ファイルの先頭の`#SBATCH`の行のすぐ後の1つのまとまり（`# --- expected values (spec 14-5 sec. 4-1) ---`と`# --- end of expected values ---`の行で囲む）に変数として書き、ほかの所ではその変数だけを使う。テストはこのまとまりだけを書き換えた写しで走らせる（8-2の11）。元のjobとのdiffの確かめ（10節の5）では、このまとまりを除いた行が4-1の表の違いだけであることを見る。
- 新しい確かめの順【改訂3：SF-6】（どれも、止まるときに何が違ったかを1行で出す）：
  1. jobの先頭：環境の記録と、3つの変数を外す。
  2. 元の入力の確かめの後：`$PROJECT`、CPUの数、`$PROJECT/wandb`。
  3. 元の「2. third_party and the data」の所：manifestがあるか（元）の後に、manifestのSHA-256。
  4. 元の「7. what the run ran on」の所：版（`VERSIONS`を出した後に比べる）、pip freezeのSHA-256、GPUの名前（`DRY_RUN`でないとき）。

### 4-2. 投入の前の確かめのjob：`checks/anvil_s31_job_check/anvil_job_check.sbatch`（決め13、2026-11-09 22:11 ESTユーザー承認）【改訂1：S1】
- 目的：12 CPUで`LD_LIBRARY_PATH`・`CC`・`CXX`を外した状態で、学習のjobの学習の前までと`torch.compile`（Tritonのkernelを作る）が計算ノードで通ることを、最初の投入（凍結の始まり）の前に確かめる。20本を一度に出すので、学習の中で落ちると20点すべてで走らせ直しの枠を1つずつ使う。
- `#SBATCH`の行：`todo12_anvil_train.sbatch`と同じ。違いは、job名`exp03-todo12-anvil-check`、`--time=00:15:00`、`--output`（`logs/%x-%j.out`）だけ。`--signal`は書かない。
- 中身（順に。どれかが通らなければ、その旨を出してexit 1）：
  1. 記録：`SLURM_CLUSTER_NAME`（`anvil`でなければ通らない。包みの`train-start`が比べる値）【改訂2：SF3】、`SLURM_CPUS_ON_NODE`（12でなければ通らない）、`( set +u; module list ) 2>&1 || true`、`PATH`、`command -v gcc cc`、`gcc --version`の1行目、`${LD_LIBRARY_PATH-}`、`${CC-}`、`${CXX-}`、`${LD_PRELOAD-}`、`ls -ld "$PROJECT/wandb"`、`scontrol show job "$SLURM_JOB_ID"`の`AllocTRES`。
  2. 本物のjobのスクリプトを`DRY_RUN`で：`env -u SLURM_JOB_ID -u SLURM_JOB_NAME DRY_RUN=1 T12_STAGE=3 T12_TEST=anvrec CMP_METHOD=muonw CMP_SETTING=rec CMP_SEED=0 CMP_RECORD_MATRIX=1 T12_B=524288 T12_K=3250 CAP_MIN=180 SUBMIT_COMMIT=$(git rev-parse HEAD) RETRY_OF= bash experiments/exp03_track3_baseline/todo12_anvil_train.sbatch`。本物のファイルの環境の処理、CPUの数、`$PROJECT`、版、pip freeze、manifest、7つのコード、設定とshardの確かめが計算ノードで通り、最後の行が`DRY_RUN: nothing was run`でexit 0であること。ledgerとrunのフォルダは作られない。
  3. 2の後に、subshellの中で、同じ3つの変数を外し（4-1の表と同じ行）、cacheの変数（`TORCHINDUCTOR_CACHE_DIR`、`TRITON_CACHE_DIR`、置き場所は`/anvil/scratch/$USER/anvil_job_check_$SLURM_JOB_ID/`の下）をexportしてから（2より前にexportすると、本物のjobのR7が止める）：
     - `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`の名前が`NVIDIA H100 80GB HBM3`。
     - 11/7と同じ`torch.compile`の確かめ（bf16の1024×1024の行列で、`compile ok True`）。
     - `$PROJECT/envs/soap/bin/torchrun --standalone --nproc_per_node=1 checks/anvil_s31_job_check/nccl_allreduce.py`：NCCLのprocess groupを作り、GPUの上の1つのtensorを`all_reduce`し、値が変わらないことを確かめて`nccl ok`を出す（学習のjobは`torchrun --standalone --nproc_per_node=1`で走るため）【改訂2：SF3】。
  4. すべて通れば最後に`CHECK PASSED`。
- `--comment`がsacctに残ることは、job 22113208で確かめた（1-2）ので、このjobでは確かめない。
- ファイル：`checks/anvil_s31_job_check/anvil_job_check.sbatch`と`checks/anvil_s31_job_check/nccl_allreduce.py`（標準ライブラリとtorchだけ、20行ほど）。
- 使い方（Terminal 3、`~/soap-cbs-muoncmp`の根、投入するcommitで、R7の変数のないshell。12節の`mkdir`の後）：`sbatch checks/anvil_s31_job_check/anvil_job_check.sbatch`。費用は0.25 SU以下【計算：GPU1枚×15分】。
- ledgerを作らず、学習のjobにも使わないので、凍結しない。通らなければ、最初の投入の前に新しいbranchで直し、もう一度走らせる。出力はチャットのClaudeが読み、notebookに記録する。

## 5. 20本の点と名前（決め2・7、改定7の(1)・(7)）
- どの点も：段階3、seed 0、72行列の記録あり（`CMP_RECORD_MATRIX=1`）、保存なし、通常のモード。
- 投入の順（改定7の(7)：(4)の4本、続いてU16の順、条件の中ではAを先に）。(4)の4本の中は、rec MuonW、rec MuonH、dref MuonW、dref MuonHの順（決め7、2026-11-09 20:51 ESTユーザー承認：最初のjobが段階2と同じ設定になり、決め6のrを段階2の実測と比べられるため）。

| 順 | 役 | 手法 | B | K | テスト | 設定 | `CMP_MU` | `CMP_LR_MULT` |
|---|---|---|---|---|---|---|---|---|
| 1 | rec | muonw | 524288 | 3250 | `anvrec` | rec | − | − |
| 2 | rec | muonh | 524288 | 3250 | `anvrec` | rec | − | − |
| 3 | dref | muonw | 2097152 | 813 | `dref` | dang | − | − |
| 4 | dref | muonh | 2097152 | 813 | `dref` | dang | − | − |
| 5 | 条件1のA | muon2 | 524288 | 3250 | `lr95p1` | dang | − | `2.0` |
| 6 | 条件1のO | muon2 | 524288 | 3250 | `lr95p2` | dang | − | `4.0` |
| 7 | 条件2のA | muonh | 2097152 | 1275 | `lr95n1` | dang | − | `0.7071067811865476` |
| 8 | 条件2のO | muonh | 2097152 | 1275 | `lr95n2` | dang | − | `0.5` |
| 9 | 条件3のA | muonh | 524288 | 3250 | `lr975n1` | dang | `0.975` | `0.7071067811865476` |
| 10 | 条件3のO | muonh | 524288 | 3250 | `lr975n2` | dang | `0.975` | `0.5` |
| 11 | 条件4のA | muonh | 524288 | 3250 | `lr929p1` | dang | `0.929` | `1.4142135623730951` |
| 12 | 条件4のO | muonh | 524288 | 3250 | `lr929p2` | dang | `0.929` | `2.0` |
| 13 | 条件5のA | muonh | 2097152 | 1275 | `lr975n1` | dang | `0.975` | `0.7071067811865476` |
| 14 | 条件5のO | muonh | 2097152 | 1275 | `lr975n2` | dang | `0.975` | `0.5` |
| 15 | 条件6のA | muon1 | 524288 | 3250 | `lr975n1` | dang | `0.975` | `0.7071067811865476` |
| 16 | 条件6のO | muon1 | 524288 | 3250 | `lr975n2` | dang | `0.975` | `0.5` |
| 17 | 条件7のA | muon2 | 131072 | 13000 | `lr95p1` | dang | − | `2.0` |
| 18 | 条件7のO | muon2 | 131072 | 13000 | `lr95p2` | dang | − | `4.0` |
| 19 | 条件8のA | muon2 | 524288 | 3250 | `lr929p1` | dang | `0.929` | `2.0` |
| 20 | 条件8のO | muon2 | 524288 | 3250 | `lr929p2` | dang | `0.929` | `4.0` |

- 表の作り方：`track3_cmp_s31_anvil.py`は、8条件と各条件の選ばれた端を、写しから作り直した2026-11-07の`status`（7-3）から出し、`CMP_MU`と`CMP_LR_MULT`の文字列を`track3_cmp_s31`の関数（`mu_text`と240行の式）で作る。手で書き写さない。結果がこの表（改定7の表と同じ8条件・同じ端）と一致しなければ止まる。
- 名前：
  - job名`exp03-todo12-s3-<テスト>`、run_id `exp03-step6-muoncmp-s3_<テスト>_<手法>_B<B>_K<K>_s0_j<jobid>`（最長64文字【計算：`lr975n1`・muonh・B2097152・K1275・8桁のjob idで64】）、ledgerのroleと`job_type` `step6_muoncmp_s3_<テスト>`、ledgerのmethod `<手法>_dang`（recは`muonw_rec36`・`muonh_rec37`）、W&B group `exp03-step6-muoncmp-s3-anvil`。
  - `--comment`は元と同じ形`"<HEAD> <手法> B<B> <テスト>"`。
  - `seed_role`：`anvrec`は`check`、ほかはdevelopment（3節）。
- AとBは同じテスト名・同じ識別で、ledgerの`cluster`、ledgerの置き場所、job idで分かれる（決め2）。

## 6. 投入：`experiments/exp03_track3_baseline/todo12_s31_anvil_submit.sh`
### 6-1. 使い方（Terminal 3、Anvilのログインノード、`~/soap-cbs-muoncmp`の根で）
- `[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s31_anvil_submit.sh <mode> --s2-verdict experiments/exp03_track3_baseline/results/todo12_s2_check.json`
- `all`：5節の20本を5節の順に出す（決め6）。Anvilのledgerに案Cの有効なledgerがあるか、案Cのjobがqueueにあれば拒む。
- `missing`：20本のうち、`absent`（数えるrunもqueueのjobもない）の点を出す（7節の`plan-missing`）。次の点は出さない【改訂1：M3・M4・S5】：
  - 「止めた」条件の点と、D4（改定7の(2)(i)と改定8の(1)・(2)）で止めた組の点（その組の(4)を含む。改定7の(2)(i)「この組の点は出し直さない」）。
  - 「確かめ中」の間のA・O（両方の組）。(4)の点は出す（改定7の(2)(i)「(4)の4本は止めない」）。
  - `s31_blocked`の条件（無効の印の前の「走らせ直しが要る」など）と、`CL.train_blocked`のdref・`anvrec`の手法（元の`plan_missing`がdrefに当てるのと同じ。`anvrec`にも当てる）【改訂2：SF4】。
  - 時間の規則で止めた種類の点（6-5、決め12）。
  - `exhausted`の点（世代の中で3本、U12）。
- `retry <jobid>`：その点を同じ設定でもう一度出す（7節の`plan-retry`と`train-precheck --retry-of-job`。20本のどれも世代ごとに同じ点3本まで〔U12、改定7の(1)〕。Anvilで0本から数える）【改訂2：MF1、決め15】。`missing`が出さない点は、`retry`でも出さない。
- どのjobも：`sbatch --job-name=exp03-todo12-s3-<テスト> --time=03:00:00 --comment="<HEAD> <手法> B<B> <テスト>" --export=ALL,T12_STAGE=3,T12_TEST=…,CMP_METHOD=…,CMP_SETTING=…,CMP_SEED=0,CMP_RECORD_MATRIX=1,T12_B=…,T12_K=…,CAP_MIN=180,SUBMIT_COMMIT=<HEAD>,RETRY_OF=…[,CMP_MU=…][,CMP_LR_MULT=…] experiments/exp03_track3_baseline/todo12_anvil_train.sbatch`。

### 6-2. いつも拒むもの（`DRY_RUN`でも）
- `scontrol show config`の`ClusterName`が、包みの`train-cluster`（`anvil`）でない。
- 作業ツリーが`$HOME/soap-cbs-muoncmp`でない、cleanでない、`logs/`がない。
- このツリーから出したjobのうち、TODO12の段階3の学習のjob（`exp03-todo12-s3-*`で、commentがHEADで始まる）でないものがqueueにある。
- 元と同じR7の変数（`SWEEP_*`、`PROBE_*`、`CMP_*`、`T12_*`、`CUBLAS_WORKSPACE_CONFIG`、`TORCHDYNAMO_*`、`TORCH_COMPILE_*`、`TORCHINDUCTOR_*`、`NVIDIA_TF32_OVERRIDE`、`WANDB_MODE`、`PYTHONPATH`、`RETRY_OF`、`SUBMIT_COMMIT`、`CAP_MIN`）がshellにある。
- 27のファイルが`c3e6025`から変わっている（`git diff --quiet c3e6025 HEAD -- <27のファイル>`。一覧は`track3_cmp_s31.SWITCH_FILES`）。
- 凍結する4つのファイル（0節）が、最初の投入のcommit（2節）からHEADまで変わっている（最初の投入がまだなければ確かめない）【改訂1：S2】。
- `$PROJECT/wandb`がフォルダでない【改訂1：K8】。
- 段階2の判定（`--s2-verdict`）が追跡されていないか、HEADから変わっているか、`to_stage3`が真の組がない（U13・V5。`track3_cmp_s31`の`check-s2`と同じ確かめ）。
- `track3_cmp_s31.THRESHOLD_CONFIRMED`が真でない（V1）。
- 7-2の写しの確かめか、7-3の作り直しの照合が通らない（`rebuild-check`）。
- 最後の投入の時刻（7-7の`deadlines`が自動の延長を当てた後の時刻）を過ぎている。答えの後にもう一度確かめる。
- 6-4の上限を超える（見張りは拒まず、6-4の`WARNING`を出す）。

### 6-3. 投入の前に出すもの（lossの値は出さない）
- `git status`、HEAD、queue（`squeue -u $USER`。流れKのjobも含め、使っているGPUの枚数。1人12枚）、案Cのledgerの一覧、20本の状態（7節の`status`）、最後の投入と打ち切りの時刻と、自動の延長が当たったか、SU（6-4）、`myquota`の出力（`$PROJECT`のファイル数。改定7の(6)）【改訂1：S8】、時間の規則の状態（7-8の`timing`のr、使ったjob、止めた種類）、段階2の判定のSHA-256、`THRESHOLD`。その後に`yes`を待つ（`echo yes |`で答えられる）。
- 答えの後に、時刻、queue、ledgerを読み直し、点に数えるrunかqueueのjobができていたら、その点を出さない（元のR3・R20と同じ）。
- 残りのSUと控え（CLAUDE.md 4.4）はユーザーが比べる（このスクリプトは比べない）。

### 6-4. 見張りと上限（改定7の(6)）
- 実際の使用：Anvilの`sacct`で、2026-11-09以降に投入したjobのうち、20本の点のjob（名前が`exp03-todo12-s3-<20本の点のテスト>`で、commentの手法とBが20本の点のどれかに当たるもの。7-7と同じ読み方）の経過×GPU1枚×1 SU。job 22113208（名前`commentcheck`）と確かめのjob（4-2）は入らない【改訂2：SF8】。
- queueの残りの見込みと今回の投入の見込み：1本あたり、1×は1.1、4×（K＝1,275）は1.75、1/4×は1.25、recは1.1、drefは1.2（SU）。走っているjobは、見込みから経過を引いた値（0より小さければ0）。
- 見張り（決め17）：実際の使用＋queueの残りの見込み＋今回の投入の見込みが38 SUを超えるなら、元の`todo12_s31_submit.sh`（266〜269行）と同じく`WARNING`（見張りを超えうること、次の投入の前にユーザーに諮ること）を出し、そのまま6-3の`yes`を待つ。拒まない（改定7の(6)は「諮る」で、拒むことは求めていない）【改訂2：MF2】。
- 上限：実際の使用＋queueにある20本の点のjobの数×3 SU＋今回の投入の本数×3 SUが180 SUを超えるなら拒む（改定7の(6)の上限180 SU。決め14(d)で定数）。本数の上限（60本）は置かない（始まる前に取り消したjobを数えて、改定7が求める出し直しを拒まないため）【改訂2：SF7】。

### 6-5. 時間の規則（決め6〔20:51 EST〕と決め12〔22:11 EST〕、ユーザー承認。改定8の(4)）【改訂1：M4・K2・K3・S9】
- rの出し方は7-8。rを出すjobは一度決まったら変わらない（7-8）【改訂2：SF1】。
- 見込み＝改定7の(6)の1本あたりの時間（1×は1.1、4×〔K＝1,275〕は1.75、1/4×は1.25、recは1.1、drefは1.2時間）×r。
- 見込みが2時間50分（170分。上限3時間から、終わる前の止め300秒と後片づけの分を引いた値）を超える種類を「時間の規則で止めた種類」とする。比べるときはrを丸めず「1本あたりの時間（分）×r＞170」で比べる【改訂2：SF1】。rの境（参考、丸めた値）【計算】：4×（K＝1,275）は1.62、1/4×は2.27、drefは2.36、1×とrecは2.58。
- 止めた種類について：
  - 7-8の`timing`と`status`が、その種類の始まっていないjobの`scancel`の命令を出し、「諮る」と出す（時間の理由）。
  - `all`・`missing`・`retry`は、その種類の点を出さない。rを出すjobは一度決まると変わらないので、凍結したコードはユーザーの答えによらずその種類を出さない。続けるときは、改定7の(7)の例外を決める改定が要る（2節、決め20）【改訂3：SF-4】。
  - その点は、自動の延長の理由に数えない（7-7、決め14(c)）。
  - 走らなかった点は、打ち切りの後に7-5の③・④（「端（広げず）」）か、(4)の「確かめできず」になる（改定7の規則のまま）。
- rがまだ出ていない間（1,000 stepに届いたrecのjobがない）は、どの種類も止めない。
- `--hold`は使わない（決め12）。改定7の(6)の上限（1本3時間）は変えない。

## 7. 判定と表：`scripts/track3_cmp_s31_anvil.py`（改定7の(2)〜(7)、改定8）
### 7-1. 元のコードの使い方
- 標準ライブラリだけ。`track3_cmp_s31`（以下S）とCLを読み込み、閾値（`S.THRESHOLD`）、点の識別（`S.point_tid`・`S.dref_tid`）、点の状態（`S.evaluate`の中の`S.eval_point`・`S.run_facts`・`S.run_state`）、表（`S.lr_table`・`S.multiplier`・`S.e5_list`・`S.e4_checks`・`S.recorded_only`・`S.muon1_fixed`）を使う。書き直さない（改定7の(7)）。
- 使わない元の関数【改訂1：K9】：`S.plan_all`・`plan_missing`・`plan_ext`・`plan_retry`・`status_lines`・`select`・`switch_check`。これらは`S.DEADLINE`で決まる印と、はじめの3点がそろっていることを前提にするため。
- 元の関数の差し替えは、関数の中だけで行い`try/finally`で戻す（3節と同じ）。例外で終わったときも戻す。同じプロセスで7-3と7-4を続けて行っても、互いに影響しない【改訂1：S10】：
  - (a)写しを読むときだけ、`CL.load_all`を包む。読んだledgerの中の文字列で`/ocean/projects/cis260285p/ihasegaw/`で始まるものは、頭を`/anvil/projects/x-cis261753/bridges2_backup_2026-11/`に置き換える。メモリの中だけで、ファイルには書かない。Slurmの出力は、`repo`に`/anvil/projects/x-cis261753/bridges2_home_backup_2026-11/soap-cbs-muoncmp`を渡して読む。
  - (b)Anvilの点を読むときだけ、`S.check_counted`を7-4の数える条件に置き換える。
- gitの確かめ（V9、27のファイル、凍結する4つのファイル）は、Anvilのclone（`~/soap-cbs-muoncmp`）で行う。写しの下のパスは、gitを呼ぶ関数（`S.check_s2`、`S.check_script_unchanged`、`S.script_commit`など）に渡さない。写しの下のパスでgitを呼ぼうとしたら、呼ぶ前に止まる【改訂1：K7】。
- 時刻：どのsub-commandも、今の時刻を引数（テストでは固定の値）から受け取れる形にする。本当の時計を読むのは`main()`の中の1か所だけ【改訂1：S10】。

### 7-2. 写しの確かめ
- Ocean：`/anvil/projects/x-cis261753/bridges2_backup_2026-11/_verify_2026-11-07/list_anvil.txt`のSHA-256が`141d710b713e77cda6b3f82a128cf9e8ade4a27857042420d151cfad3e458eb4`で、今の写しの通常のファイル（`_verify_2026-11-07/`の中を除く）が、その一覧とパスと大きさで同じであること。
- home：`~/list_home_anvil.txt`のSHA-256が`d8b13b816208a4ef6628595185389c5433df41aacf4aa662e7aacb64004e05f5`で、`/anvil/projects/x-cis261753/bridges2_home_backup_2026-11/`の通常のファイルが、その一覧と同じであること【提案：改定7が求めるのはOceanの一覧だけだが、Slurmの出力をhomeの写しから読むので足す】。
- 一覧の形：1行が「写しの根からの相対パス」TAB「大きさ（バイト）」（1-3）。
- いつ：`rebuild-check`と`select`の前（20万ファイルの大きさを読むため、毎回のsub-commandではしない）。投入のスクリプトは、投入の前に`rebuild-check`を呼ぶ。`status`・`plan-*`・`deadlines`・`timing`は、2つの一覧のファイルのSHA-256だけを確かめる。
- 違えば何も出さずに止まる。

### 7-3. 11/7の`status`の作り直し（R4）
- `S.evaluate(<写しのledger>, ("w", "h"), queue=[], now=2026-11-07T15:30:00-05:00, repo=<homeの写し>/soap-cbs-muoncmp)`。Bridges-2の点の数える条件は元のV9（`check_counted`）のまま。
- `now`を締切（2026-11-07 23:59 EST）の前にするのは、締切の後の印（D1）を当てないため。15:30は外側の点7本を出した時刻（15:3x ESTで、50302846はすでに`TIMEOUT`）。queueを空にするのは、Bridges-2のqueueが読めないため（走らなかった8本にはledgerがない）。
- 照合（`claude/todo12_s31_submission_2026-11-05.md`の記録と改定7の表。比べる表をspecに書き、スクリプトに定数で持つ）：
  - 8条件（5節の表の条件1〜8）が`needs_ext`で、選ばれた端が5節の表のA。
  - 8条件の選ばれた端の点のrun（B）のjob idが、改定7の表のとおり（条件1〜8の順に50281983、50281996、50282007、50282011、50282019、50282031、50282041、50282050）【改訂1：K4】。
  - 残りの16条件が`inside`で、選ばれた点が`c`。
  - drefの2本が`usable`。
  - 止めた組がない。
- 1つでも違えば、何も出さずに止まる。この作り直しは値を出さない（V3）。
- 条件1の外側の点（`lr95p2`）の50302846は、元の規則で「retryable」（Track 3のlogなし、metricsなし、Slurmの出力あり、step Kに届かず、発散なし）になり、条件1の印は`needs_ext`のまま【推論：`step_k_state`と`eval_point`の規則と、1-3のフォルダの中身】。Anvilでは数えない（改定7の(1)）。

### 7-4. Anvilの点と数える条件
- `S.evaluate(<Anvilのledger>, ("w", "h"), <Anvilのqueue>, 今, repo=~/soap-cbs-muoncmp)`から、8条件のAとO、drefの点の状態、D4の止め（`stopped`）だけを使う。世代、走らせ直しの数、重複は元の規則のまま（Anvilで0本から、世代ごと）。この評価の`marks`は使わない（はじめの3点がAnvilにないので「待ち」になるため）。
- 8条件のAとO、dref、`anvrec`（5節の識別のもの）のほかにAnvilの3-1のrunがあれば（有効・無効を問わない）、止まって諮る【改訂3：検討】。テストが`anvrec`でも、識別（手法、設定`rec`、B、K、seed、記録あり）が5節の2本と違うrunはこれに当たる（`train_generation`は識別の違うrunを返さないため、このスクリプトがledgerを直接読んで確かめる）【改訂2：SF9】。
- Anvilのqueue【改訂1：S5】：`squeue -u $USER -h -o "%i|%j|%T|%k"`を`S.parse_queue`で読み、名前が`exp03-todo12-s3-anvrec`のjobは、このスクリプトがcommentから手法とBを読む（commentが`<HEAD> <手法> B524288 anvrec`の形で、手法がmuonwかmuonhでなければ止まる）。
- `anvrec`【改訂1：S5】：`S.eval_point`に、`anvrec`の識別（`CL.TrainId`）、`CL.train_generation`の世代、上のqueueを渡して状態を出す。数える条件（下）と、D4（重複として外したrunを含む、`S.evaluate`の678〜691行と同じ形）を`anvrec`にも当てる。本数は世代ごと（U12、決め15）。
- 数える条件（改定7の(7)。元の`check_counted`の代わり）：`cluster`が`anvil`、`code_sha256`の7つが`CL.TRAIN_CODE_SHA256_S3`、`pip_freeze_sha256`が`d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0`、`torch_version`・`cuda_version`・`triton_version`が文字列`"2.14.0+cu130"`・`"13.0"`・`"3.8.0"`、`gpu_name`が`"NVIDIA H100 80GB HBM3"`。加えて、改定7の(3)(iv)・(v)の誤りとして、`manifest_sha256`が`a9c63e45…cd28`（1-1）、`software["cudnn"]`が整数`92400`、`software["nccl"]`が文字列`"2.30.7"`であること（型も比べる。1-1の`VERSIONS_PY`の形）【改訂1：S11、改訂2：MF6】。1つでも違えば、何も出さずに止まって諮る。

### 7-5. 案Cの印（改定7の(2)、改定8）
#### 7-5-1. すぐに動くもの（ほかより先に見る）
- 当てる単位【改訂2：SF6】：1・2は組ごと、3は条件ごと（(4)は識別ごと）、4は全体。1〜4のどれにも当たる所は、1・2、3、4の順に当てる。D4で止めた組で起きたAか(4)の発散も、4に数える（改定7の(2)(i)の「Aか(4)の4本のどれかが発散したら」に、止めた組を除く文がないため）。
- D4の止めの続き方（決め19・決め21）【改訂3：SF-2、改訂4：M1】：1・2のD4は、20本の点のすべてのrun（世代によらない）のうち、有効なものと、頭が`[caseC:D3a]`でない印の無効のものの`check_failed`で見る。`S.evaluate`の`stopped`（今の世代の有効なrun）に加えて、前の世代に残った有効なrun（印を一部のrunにだけ付けた途中の状態で残るもの）と、`[caseC:D3a]`でない印の無効のrunを、`S.run_facts`・`S.run_state`で見る。このため、D4の止めは、その`check_failed`のrunに`[caseC:D3a]`の印（改定の記録で誤りを認めたとき）が付いたときにだけ解け、同じ条件・組のほかのrunに先に印を付けても解けない。元のコードでも、D4は印で解ける形（今の世代の有効なrunから作る）で、`[caseC:D3a]`の後の走らせ直しはD3の(a)の道（改定8の(3)）。
1. AかOが`check_failed`（step Kまで走り、記録の確認が通らない）：その組の案Cの条件を「止めた」にする。その組の始まっていないAnvilの3-1のjobの`scancel`の命令を出す。取り消す範囲には、その組の(4)のjobも入る（改定8の(2)）。この組の点は出し直さない（改定7の(2)(i)）。その組の(4)は、取り消したか打ち切りまでに終わらなかったrunの比較が「確かめできず」になり、すでに使えるrunの比較は出す（7-6、決め16）。
2. recかdrefが`check_failed`（改定8の(1)）：1と同じ扱い。そのrunの比較は「確かめできず」。
3. 2回目の発散（改定8の(3)、決め18）【改訂1：M3、改訂2：MF4】：「最も新しい`[caseC:D3a]`の印（その条件か(4)の識別のrunに付いたもの。なければ最初から）より後に始まった世代」に、`invalid_reason`の頭が`[caseC:div]`で発散したrun（条件ならA、(4)ならそのrun）があり、今の世代の同じ点がまた`diverged`のとき：
   - 条件のA：その条件を「止めた」で確定し、その条件と元にした値のLRを出さず、「諮る」と出す。
   - (4)のrun：その組の(4)の確かめを「発散」とし、「諮る」と出す。もう1本の(4)のrunが使えるときは、その比較も記録として出す（`complete`の後、7-9）。
   - どちらも、取り消しはせず、「確かめ中」にもしない（改定7の(2)(i)の後の文「その1回でもAが発散したら、その条件は『止めた』で確定し…ユーザーに諮る」が、前の文より先に当たる読み。改定8の(3)）。
4. 1回目の発散：Aか(4)のrun（今の世代のrun〔重複として外したrunを含む〕と、前の世代に残った有効なrun〔同じ識別で、まだ印のないもの〕）が`diverged`で、3に当たらない【改訂4：M1、決め21】：状態「確かめ中」（両方の組の8条件すべて）。両方の組の始まっていないAnvilの3-1のjob（(4)を除く）の`scancel`の命令を出す。走っているjobは最後まで走らせ、原因が分かるまで選び方に使わない（8条件の印を出さない）。スクリプトは「確かめ中」と、発散したrunと、改定7の(3)の誤りの定義での確かめが要ることを出す。印の命令は、頭を置き字にして出す（`[caseC:<div か D3a>]`。どちらかは確かめの結果と改定の記録で決まる）【改訂3：検討】。
- Oの発散は「確かめ中」にしない（②で「内側」）。

#### 7-5-2. 無効の印と世代（改定8の(3)）【改訂1：M3、決め11、改訂2：MF1・MF4・SF4・K-a】
- 確かめや走らせ直しの後の手順は、改定の記録の後に、ユーザーがAnvilのclone（Terminal 3）で包みの`invalidate --job <id> --reason "<印> <理由>"`を走らせて行う。印は3節の3つ。
  - `[caseC:D3a]`：改定7の(3)の誤りが見つかった。改定の記録が決める範囲（影響する条件、要れば(4)の識別）に付け、値によらずすべて走らせ直す（D3の(a)）。
  - `[caseC:div]`：誤りが見つからなかった。発散したAの条件（(4)なら発散したrunの識別）に付け、1回だけ新しく走らせる。
  - `[caseC:rerun]`：①の「走らせ直しが要る」の条件、または`unusable`の(4)のrunの識別。
- 印を付ける範囲【改訂2：SF4、改訂3：SF-1】：その条件（(4)は識別）のすべての有効なrun（世代によらない。前に時間切れで走らせ直したrunも含む。元の`status_lines`〔S 982行〕と同じ形）。`invalidate`は1回に1つのjobに印を付けるので、先に印を付けたrunで新しい世代が始まっても、まだ印のない前のrunは範囲に残る。1つでも残すと、元の`s31_blocked`（条件）か、元の`train_precheck`の「同じrunの有効なledgerがある」（(4)）が、新しいrunを止める。
- `status`は、印が要る条件と(4)の識別ごとに、付けるjob id（まだ印のない有効なrunのすべて）と、頭を入れた命令（`invalidate --job <id> --reason "[caseC:<…>] <改定の記録の名前と理由>"`）を出す。`check_failed`のrunには、どの場合も頭を`[caseC:D3a]`に固定した命令を出し、「D4は`[caseC:D3a]`でだけ解ける。`[caseC:div]`・`[caseC:rerun]`は包みが拒む」と出す（決め22）【改訂4：S1】。`s31_blocked`と`train_blocked`で止まっている条件と手法も出す（元の`status_lines`と同じ）【改訂2：SF4、改訂3：SF-1】。
- 印を付けると、元の規則で新しい世代が始まる（条件は`s31_generation`、drefと`anvrec`は`train_generation`）。ただし、印を付けたrunがどれもstep Kに届かず発散もしていなければ、世代は変わらず、そのrunは世代の本数に数える（元の規則、1-1）。
- 「確かめ中」は、1回目の発散のrunがどれも無効の印を持つまで続く。解けた後、取り消した点は`absent`になり、`missing`で、同じ締切の規則で出し直す（改定7の(2)(i)）。
- 本数：20本のどれも世代ごとに3本まで（改定7の(1)、U12、決め15）【改訂2：MF1】。(4)の世代の単位は、段階2と同じく（段階、テスト、手法）。`[caseC:rerun]`などの印の後は0本から数え直すので、同じ(4)の設定のrunは合計で3本を超えうる【改訂3：SF-5】。
- 印と状態の確かめ【改訂2：K-a、改訂3：SF-1・SF-2・検討】：選び方のスクリプトは、無効の印のAnvilの3-1のrunごとに次を確かめる。
  - 頭が3つのどれでもない：`status`のほかのどのsub-commandも止まる（元の`invalidate`を使ったなど、世代の意味が分からないため）。`status`はその行を出す。
  - 次の食い違いは、`status`の行に出し、`select`だけが止まる（`plan-*`・`deadlines`・`timing`は止まらない）：
    - `[caseC:div]`なのに、印を付けたときの世代に、発散したA（条件）か発散したrun（(4)）がない。
    - `[caseC:rerun]`なのに、印を付けたときの世代に、`unusable`のAかO（条件）か、`unusable`のrun（(4)）がない。
    - `[caseC:div]`か`[caseC:rerun]`の印が`check_failed`のrunに付いている（決め19。このときD4の止めは続く）。
    - `[caseC:rerun]`の印の`invalidated_at`がT1（7-7の、そのときの最後の投入の時刻）より後（T1の後の①は「端（広げず）」で走らせ直さないため）。
  - 印を一部のrunにだけ付けた途中の状態（範囲の有効なrunが残る）は食い違いとしない。`status`が残りのjob idの命令を出す（上）。

#### 7-5-3. 印（AとOがどちらも終わった状態になってから。それより前は「待ち」）
- 終わった状態：使える（`usable`）、発散（`diverged`）、使えない（`unusable`）、走らせ直しの上限に達した（`exhausted`）、打ち切りまでに終わらなかった（打ち切りの後で、その点のjobがqueueになく、ほかのどれでもないもの。元のD1と同じ形）【改訂1：S4】。
- 上から順に当てる：①AかOが使えない→最後の投入の前は「走らせ直しが要る」（`needs_rerun`）、後は「端（広げず）」。②Oが発散→「内側」（端の点を選ぶ）。③Aが走り終わらない→「端（広げず）」。④Oが走り終わらない→「端（広げず）」。⑤どちらも使える→OがAより`S.THRESHOLD`を超えて低ければOを選び「端」、そうでなければ（同じ値を含む）Aを選び「内側」。
- 7-5-1の「止めた」と「確かめ中」が、この印より先に当たる。
- 印の倍率mは、選んだ点の倍率（`S.mults`）。「内側」と「端（広げず）」は端の点、「端」は外側の点。
- 8条件の印には、注記「Anvilで広げた（案C）」を付ける。

### 7-6. 差と確かめ（改定7の(3)・(4)）
- (3)：8条件ごとにd＝A−B（Aが使える点のとき。ないときは「Aなし」）。Bは7-3の評価の、その端の点の値。｜d｜÷√2≧0.004（元のE4と同じ式`d*d/2 >= S.E4_BOUND`）なら「確かめが要る」。期限は、`complete`の`select`の出力を作った時刻（出力に書く）から48時間（改定8の(7)）【改訂1：S3】。表では、その条件と、それを元にした値に印を付ける（7-9）。8点のdの平均と幅は記録だけ。
- (4)：recの2本は、写しの段階2のseed 0のrun（`exp03-step6-muoncmp-s2_repro_<手法>_B524288_K3250_s0_j*`の有効なもの1本。2本以上か0本なら止まる）と比べる。drefの2本は、7-3の評価のBridges-2のdrefと比べる。組ごとに｜Anvil−Bridges-2｜÷√2≧0.004なら「3-2・3-3をAnvilに出す前に確かめが要る」。drefはDangらの値（表の`ref_val_loss`）とも並べる（記録だけ）。4組の差の平均と標準誤差も記録だけ。
- (4)の走らせ直し：`retryable`は`retry`で、`unusable`は`[caseC:rerun]`の印の後に`missing`で（世代ごとに3本まで〔決め15〕、最後の投入まで）【改訂1：M3、改訂2：MF1】。
- (4)のrunの終わった状態【改訂2：決め16】：
  - 使える：比べる。
  - 発散：1回目は7-5-1の4、2回目は7-5-1の3（組の(4)の確かめを「発散」）。
  - 「確かめできず」：そのrunが`check_failed`（7-5-1の1・2）。その識別が`exhausted`（世代の中で3本走り、どれもstep Kに届いていない。走らせ直す道がないので、その時点で終わった状態にする。改定7の(4)「同じrun 3本まで」）【改訂3：検討】。打ち切りの後に、そのrunの識別に使える点がなく、jobもqueueにない（取り消した〔D4〕、時間の規則で止めた種類、などを含む。改定7の(4)「打ち切りまでにそろわなければ『確かめできず』」）。
  - 組の(4)の確かめのうち、使えるrunの比較は、ほかのrunが「確かめできず」でも出す（決め16）。
- d、差、平均、要否（「確かめが要る」）は、7-9の`complete`のときだけ出力に書く（V3、改定7の(3)・(7)）【改訂1：M1】。

### 7-7. 締切と自動の延長（改定7の(6)、改定8の(5)、`deadlines`）【改訂1：M2・K10・S6、改訂2：SF2、改訂3：MF-1・SF-7】
- 既定：最後の投入T1＝2026-11-14 23:59 EST、打ち切りT2＝2026-11-16 23:59 EST。延長後：T1＝2026-11-19 23:59 EST、T2＝2026-11-21 23:59 EST（1回だけ）。2026年の夏時間は11/1に終わるので、どれもEST。
- 判定（値は使わない）：今がT1を過ぎていれば、T1の時点の状態を作る（下）。20本の点のうち、数えない点を除き、1本でも次のどれかに当たれば、両方の時刻を延ばす。
  - (a)まだ投入していない：T1に、その点が`absent`（その点の数えるrunもqueueのjobもない）。始まる前に取り消した点（「確かめ中」の取り消しなど）を含む。
  - (b)待っている：T1にPENDING（T1より前に投入し、T1より後に始まったか、まだ始まっていない。T1より前に取り消したものを除く）。
  - (c)走らせ直しが要り、上限に達していない：T1にその点のjobがqueueになく、次のどれか。(i)その点が`retryable`。(ii)(4)の点が`unusable`（`[caseC:rerun]`の印を付ければ、新しい世代で0本から走らせ直せる）。(iii)その条件の印が`needs_rerun`（T1の時点の①は「最後の投入の前」として当てる）【改訂2：SF2】。
  - (d)T1に「確かめ中」。
- 数えない点（どれもT1の時点の状態で決める）【改訂3：MF-1】：
  - T1の時点の状態で「止めた」条件の点と、D4で止めた組の点（その組の(4)を含む）。
  - 時間の規則で止めた種類の点（決め14(c)）。ただし、7-8の決め方をT1の時点の`sacct`とSlurmの出力に当てて、rを出すjobがT1までに終わっていた（End≦T1）ときだけ。そうでなければ、その種類の点も延長の理由に数える（延ばしすぎる側に倒す。Slurmの出力の行には時刻がなく、step 1,000の行がT1より前に出たかを決められないため）。
- T1で延ばしていなければ、今がT2を過ぎたときに、T2の時点で同じことを見る。
- `sacct`の読み方（6-4、7-8、2節の最初の投入も同じ）【改訂2：SF2、改訂3：SF-7】：`TZ=America/New_York sacct -X -n -P -u $USER -S 2026-11-09 -E 2026-11-21T23:59:00 -o JobID,JobName%60,Comment%120,Submit,Start,End,State`。名前が`exp03-todo12-s3-<20本の点のテスト>`（8条件のA・Oの8つのテスト名〔`lr95p1`・`lr95p2`・`lr95n1`・`lr95n2`・`lr975n1`・`lr975n2`・`lr929p1`・`lr929p2`〕、`dref`、`anvrec`）のjobをすべて読む。そのうち、commentが`<HEAD> <手法> B<B> <テスト>`の形で読めないか、（テスト、手法、B）が20本の点のどれにも当たらないjobがあれば止まる（黙って外さない）。ほかの名前のjob（`commentcheck`、4-2の確かめのjobなど）は読まない。点はcommentとjob名から見分ける（同じテスト名が複数の条件にあるため。例：`lr975n1`は条件3・5・6）。時刻はAnvilの東部時間として読む（1-2）。`Start`が`None`か`Unknown`のjobは始まっていない。`End`が`Unknown`のjobは終わっていない。3-2・3-3のjobは、2026-11-21 23:59 ESTまで、Anvilでこの20本のテスト名を使わない（notebookに書き、3-2・3-3の事前登録に渡す）。
- T1（T2）の時点の状態の作り方【改訂2：SF2、改訂3：MF-1】（どれもメモリの中だけで、ledgerのファイルには書かない）：
  - T1の時点のqueue：上で読んだjobのうち、Submit≦T1で、End＞T1か終わっていないもの（始まる前に取り消したjobは、その取り消しの時刻〔End〕で見る）。これを`S.QJob`の形にして`S.evaluate`に渡す。
  - T1の時点のledger：`CL.load_all`を包み（7-1の(a)と同じ形）、上で読んだjobのうちEnd≦T1のjobのledgerだけを残す（T1の時点にqueueにあったjob、T1より後に投入したjob、Endのないjobのledgerは外す）。残したledgerから、`invalidated_at`がT1より後の無効の印（`invalid`・`invalid_reason`・`invalidated_at`）を外す。`invalidated_at`が読めない印があれば止まる（今の状態の評価と同じ扱い）【改訂4：検討7】。Anvilのledgerのうち、job idが上で読んだjobのどれでもないものがあれば止まる。
  - その上で、7-4・7-5・7-6の規則で、T1の時点の点の状態、「止めた」、D4、「確かめ中」を出す。今の状態は使わない。
  - 同じ記録なら、T1の後のいつ`deadlines`を走らせても、同じ答えになる（8-2の8で確かめる）。
- 出すもの：今の2つの時刻、延ばしたか、延ばした理由（どの点が(a)〜(d)のどれに当たったか）。投入のスクリプトはこの時刻を使う。打ち切りを過ぎたら、始まっていないjobの`scancel`の命令を出す（時間の理由）。

### 7-8. 時間とメモリ（`timing`、決め6・決め12、改定8の(4)）【改訂1：M4・K3・S9、改訂2：SF1】
- rを出すjob（一度決まったら変わらない）：
  1. `anvrec`のMuonWのjobのうち、job idが最も小さいもの（`sacct`で読む。7-7と同じ読み方）を見る。そのjobのSlurmの出力（`~/soap-cbs-muoncmp/logs/exp03-todo12-s3-anvrec-<job id>.out`）に、step 500と1,000の学習の行があれば、そのjobに決まる。
  2. そのjobがまだqueueにあり、step 1,000の行がなければ、rは「まだない」（MuonHのjobは見ない）。
  3. そのjobがqueueになく、step 1,000の行がない（始まる前に取り消された、途中で止まったなど）ときは、`anvrec`のMuonHのjobのうち、job idが最も小さいもので1・2と同じことをする。それもなければrは「まだない」。
  4. `anvrec`のMuonWのjobがまだ1本もなければ、rは「まだない」。
  5. MuonHの最初のjobも、queueになくstep 1,000の行がないときは、rは「出せない」で確定する（後の走らせ直しのjobは見ない）。どの種類も止めない。`status`にその旨を出す【改訂3：検討】。
  6. 決まったjobに、step 1,000の行があってstep 500の行がないときは、止まって諮る（1 stepに1行出るので、起きないはず。1-3）【改訂3：検討】。
  7. 見ているjobがqueueになく、そのrunのledgerの`final_step`が1,000以上なのに、Slurmの出力に1-1の形の学習の行が1つもないときは、止まって諮る（行の形が違うと、rが黙って「まだない」「出せない」になるため）【改訂4：検討1】。止まる文は、Slurmの出力のファイルがない場合と、ファイルはあるが学習の行がない場合とで分ける【改訂5：検討2】。この止まりは`timing`を呼ぶ`status`・`plan-*`・`deadlines`も止める（6と同じ扱い）。
- rを出すjobのEnd（`sacct`）も出力に書く（7-7の数えない点で使う）【改訂3：MF-1】。
- `timing`は、`status`と同じく、止めた種類の始まっていないjobの`scancel`の命令と「諮る」の行も出す（6-5）【改訂4：S2】。
- 窓：学習の行（1-1の形の`step:<n>/<K> train_time:<t>s step_avg:<a>ms`に完全に一致する行。`val_loss`を含む行は読まない。段階2のSlurmの出力で、この形の行が接頭辞なしで1 stepに1行あることを確かめた、1-3）のうち、step 500の行と1,000の行。分子＝（1,000の行の`train_time`−500の行の`train_time`）÷500（秒/step）。
- rの分母：写しの段階2の、同じ手法の有効な3本（`exp03-step6-muoncmp-s2_repro_<手法>_B524288_K3250_s<0,1,2>_j*`）の`step_seconds`の平均。3本でなければ止まる。
- r＝分子÷分母。分母は「最初のval stepからstep Kまで」の平均で、分子の窓（step 500〜1,000）とは範囲が違う（どちらもvalの時間を除いた`train_time`から作る、1-1）。この違いを出力に書く。
- 出力：rと、使ったjob id、2つの行のstepと`train_time`、分母の3本のrun_idと値、6-5の種類ごとの見込み（分）と170分との比べ、止めた種類、その種類の始まっていないjobの`scancel`の命令。rを出すjobが決まった後は、同じ記録を読めば、いつ走らせても同じ値になる。
- Slurmの出力は少し遅れて書かれることがある【推測：Pythonの標準出力のバッファ】。step 1,000の行が出るまでrは「まだない」のままになる（K-g）。
- GPUメモリは、runの`gpu_memory.csv`の最大値。
- `val_loss`を含む行、Track 3のlog、ledgerのlossの欄は読まない。止まるときの文（標準エラー）にも、Slurmの出力の行をそのまま入れない（V3）。

### 7-9. 24条件の表と出力（`select`、V3）
- 印：16条件は7-3のBridges-2の印、8条件は7-5の印。これらを1つの`S.Evaluation`にまとめて`S.lr_table`で表を作る。`stopped`は空にし、案Cの「止めた」は条件の印として渡す（元の`lr_table`は止めた組をまるごと外すが、改定7の(2)(i)と改定8が止めるのはその組の案Cの条件だけのため）。止めた条件と決まっていない条件を元にした値は、`lr_table`が出さない。
- 足す欄：
  - `case_c`：`sources`に8条件のどれかがあれば真。注記「Anvilで広げた（案C）」。
  - `needs_cluster_check`：(3)で「確かめが要る」条件を元にした値（確かめが終わるまで3-2・3-3で使わない）。
  - `downstream_loss`：8条件は、選んだ点のAnvilの値（AかO）、Aがない条件はB。出所（クラスタ、job id）を添える。16条件は元のまま。
- E4（Dangらとの照合）は7-3の評価で`S.e4_checks`（元のまま）。E5は`S.e5_list`、Muon1のLR固定は`S.muon1_fixed`（まとめた印で）。
- V8：16条件は`S.recorded_only`（Bridges-2の点）。8条件は、Bridges-2の3点の中の順位（`S.recorded_only`）と、AとOのどちらが低かったかを分けて出す（クラスタを混ぜて順位を付けない）。
- `complete`：8条件の印がすべて決まり（内側・端・端（広げず）・止めた）、「確かめ中」がなく、案Cの16本のjobがqueueになく、(4)の4本がそれぞれ終わった状態（7-6）になり、無効の印を付ける途中の状態（7-5-2の、印の後に残った有効なrun。`s31_blocked`・`train_blocked`の残り）がない。ただし、残った有効なrunがすべて`check_failed`（D4を保つrun）である条件・設定は、この途中の状態に数えない（その条件は「止めた」で、表に値は入らないため。決め24）【改訂1：K6、決め14(b)、改訂4：M1、決め21、改訂5：SF-1】。(4)を走らせ直していると、`complete`は打ち切り（T2）まで来ないことがある（K-c）。
- `complete`の前の出力と表示【改訂1：M1、改訂2：MF3】：
  - 出すのは、点と条件の状態、印、選んだ点、すぐに動くものの命令、無効の印の命令だけ。
  - lossの値（16条件・dref・A・O・(4)・d）を出さない。
  - lossから作った判定も出さない：V8（16条件と8条件の`recorded_only`、8条件の「AとOのどちらが低かったか」）、E4の`check`（`dang_check_needed`か`within`）とその一覧、`lr_table`の`needs_setting_check`、`needs_cluster_check`、(3)・(4)の要否。`S.e4_checks`と`S.recorded_only`は`complete`のときだけ呼ぶ。`lr_table`の`needs_setting_check`は`null`にし、`withheld_until_complete`と書く。
  - 「⑤でAかOを選んだ」ことは選んだ点として出す（改定7のV3の「選ばれた点」）。
- `complete`の出力：上のすべてと値。出力の時刻（(3)の48時間の起点、7-6）を書く。
- 出力は上書きしない。出力には、凍結する4つのファイルのcommitとSHA-256、使ったrunのledgerのSHA-256（写しとAnvil）、写しの一覧のSHA-256を書く。
- `select`の前の確かめ（1つでも違えば止まる）：
  - 7-2、7-3の照合。
  - 27のファイルが`c3e6025`からAnvilのcloneのHEADまで変わっていない。
  - 凍結する4つのファイルが、最初の投入のcommit（2節）からHEADまで変わっていない。作業ツリーに未commitの変更がない（`git status --porcelain`が空。元のV9と同じ）【改訂1：S2】。
  - runごとの凍結（決め23）【改訂4：検討10】：使ったAnvilのrun（有効なものすべて）ごとに、(i)ledgerの`anvil_code_sha256`の2つのファイル（包みとjobのスクリプト）のSHA-256が、最初の投入のcommitのそのファイルのSHA-256と同じ。(ii)runの`submit_commit`と最初の投入のcommitの間で、凍結する4つのファイルと27のファイルが変わっていない（`git diff --quiet <最初の投入のcommit> <submit_commit> -- <ファイル>`）。1つでも違えば止まる。
  - `track3_cmp_s31.py`が、Bridges-2の使ったrunのcommitからHEADまで変わっていない（元のV9、`S.check_script_unchanged`）。

### 7-10. sub-command
- `rebuild-check`（7-2と7-3。値は出さない）。
- `status`（20本の状態、8条件の状態か印、すぐに動くものの命令、無効の印の命令と`s31_blocked`・`train_blocked`、時間の規則の状態。値も、lossから作った判定も出さない）。
- `plan-all`、`plan-missing`、`plan-retry --job <id>`（投入のスクリプトのため。5節の形で1行1本。6-1の除くものを当てる）。
- `deadlines`（7-7）、`timing`（7-8）、`select --out <path>`（7-9）、`consts`（閾値、時刻、上限、`CAP_MIN`、`TIME`、無効の印の3つの頭）。
- 使う時（手順、K-b）：`status`（`timing`を含む）は、投入のたびの前と、最初のjobが始まってから30〜60分の間に1回走らせる。値によらない時刻で決める。

## 8. CPUだけのテスト（Mac、`--tb=no -rN`）
### 8-1. 既存のテスト（決め9、2026-11-09 21:19 ESTユーザー承認）
- 既存のテストのファイルは変えない。`tests/test_cmp_s31.py`の日付で落ちる15件は、既知の失敗として扱う。新しいスクリプトが使う元の関数（`evaluate`、`mark_of`、`lr_table`など）は、8-2のテストで時刻を固定して確かめ直す。
- 退けた案：`tests/test_cmp_s31.py`を直して時計を固定する（本当の時計で投入のスクリプトを走らせるテストは、期待の文字列〔例：1283行の「`DEADLINE_PASSED False`」〕まで変えることになり、確かめる中身が変わる）。15件をskipにする（何が落ちているかが記録から見えにくくなる）。

### 8-2. 新しいテスト
- どの新しいテストも本当の時計を読まない（今の時刻は引数で固定する）。T1・T2を過ぎた後に走らせても、結果が変わらない【改訂1：S10】。
- 模したledgerは、手で書かずに、本物の`CL.train_start_record`（包みを通して）に、11/7の確かめのjobの値を`VERSIONS_PY`の形（cuDNNは整数`92400`、NCCLは文字列`"2.30.7"`）にしたJSONを渡して作る。終わりの欄は本物の`train-finish`の形で足す【改訂2：MF6】。
- `tests/test_cmp_ledger_anvil.py`：
  1. 同じ入力で、包みの`train-start`の記録と、`EXPECTED_CLUSTER`だけを`anvil`にした元の`train_start_record`の記録が、`wandb_group`、`seed_role`（`anvrec`だけ）、`anvil_code_sha256`のほかで同じ（時刻の欄は固定する）。
  2. `main()`の後に、`CL.EXPECTED_CLUSTER`と`CL.train_start_record`が元に戻っている（例外で終わったときも）。読み込んだだけでは変わらない。
  3. `SLURM_CLUSTER_NAME`が`bridges2`なら`train-start`が拒む。`train-cluster`が`anvil`を出す。
  4. 段階1のsub-command 7つを拒む。
  5. `--ledger-dir`が写しの中（シンボリックリンクを通した場合も）なら拒む。
  6. 写しのledgerの置き場所に同じrun_idがあれば`train-start`が拒む（テストでは写しの置き場所を一時のフォルダに差し替える）。
  7. `train-finish`が、`cluster`が`anvil`でないledgerを拒む。
  8. `anvrec`は`seed_role=check`、A・O・drefのテスト名はdevelopment。
  9. `invalidate`：20本の点のテストのledgerで、`--reason`の頭が3つの印のどれでもなければ拒む。3つのそれぞれは通る【改訂1：M3】。drefのMuonWのrunに印を付けるとき、drefのMuonHのjobがqueueにあっても通り、drefのMuonWのjobか、commentの読めない`exp03-todo12-s3-dref`のjobがあれば拒む（模したqueue）。条件のrunは元のまま（同じ条件のjobで拒む）【改訂2：SF5】。包みの`invalidate`は`CL.main`を通らず`CL.invalidate`を`queue_names`付きで呼ぶ（模した`CL.invalidate`で引数を確かめる）。表示と終わりのコードが元の`main`の`invalidate`の分岐と同じ【改訂3：SF-3】。
  10. `train-precheck`：元のままであること（A・O・`anvrec`・drefのどれも、それぞれ世代ごとに3本まで。4つの種類のそれぞれで確かめる）【改訂2：MF1、改訂4：S3】。
  11. `invalidate`：ledgerで`check_failed`の形のrunに`[caseC:div]`・`[caseC:rerun]`を付けようとすると拒み、`[caseC:D3a]`は通る【改訂4：S1、決め22】。`diverged`と`tree_changed`がどちらも真で`run_check_ok`が偽のstep Kに届いたrunも`check_failed`の形として拒む【改訂5：検討1】。
- `tests/test_cmp_s31_anvil.py`（一時のフォルダに、写しとAnvilのledger・log・Slurmの出力を模したものを作る）：
  1. 7-2：一覧のSHA-256が違う、ファイルが1つ増えた・減った・大きさが違う、で止まる。`_verify_2026-11-07/`の中は比べない。
  2. 7-3：Oceanのパスを持つ模擬のledgerから、記録どおりの印（16 inside・8 needs_ext・dref usable）が出る。1つ変えると止まる。Bのjob idが1つ違うと止まる【改訂1：K4】。写しの木（模したもの）の中のファイルの一覧（パス、大きさ、SHA-256、更新時刻）が、どのsub-commandの前後でも同じで、新しいファイルもできない（書き込まない）【改訂1：S10】。写しの下のパスでgitが呼ばれない（`subprocess`を模して確かめる）【改訂1：K7】。
  3. 5節：20本の行（順、テスト、`CMP_MU`・`CMP_LR_MULT`の文字列）が5節の表と一致。
  4. 7-4：数える条件のそれぞれ（manifest、cuDNN、NCCLを含む）が違うと止まる。cuDNNが文字列`"92400"`でも止まる（型）【改訂2：MF6】。8条件のAとO・dref・`anvrec`のほかのAnvilの3-1のrunがあると止まる（無効のrunでも）。識別の違う`anvrec`のrunがあると止まる【改訂2：SF9、改訂3：検討】。`anvrec`のjobがqueueにあるとき、その点は`waiting`で、`missing`が二重に出さない。`anvrec`の`check_failed`（重複として外したrunを含む）が7-5-1の2に当たる【改訂1：S5】。7-3と7-4を同じプロセスで続けて（片方が例外で終わった場合も）走らせても、`CL.load_all`と`S.check_counted`が元に戻る【改訂1：S10】。
  5. 7-5：すぐに動くもの4つ（当てる単位と順、取り消す範囲を含む）、①〜⑤の各行、終わる前の「待ち」、最後の投入の前と後の①、`exhausted`、打ち切りの後にjobがqueueにある点は「打ち切りまでに終わらなかった」にならない【改訂1：S4】。D4で止めた組のAの発散も「確かめ中」になる【改訂2：SF6】。`check_failed`のrunに`[caseC:div]`か`[caseC:rerun]`の印を付けてもD4の止めは続き、`status`に食い違いの行が出て`select`が止まる。`[caseC:D3a]`の印を付けると解ける【改訂3：SF-2、決め19】。1回目の発散の命令の頭が置き字【改訂3：検討】。
  6. 途中の印の状態（決め21）【改訂4：M1・S3】：条件2で、(1)Aが発散・Oが`check_failed`のとき、印の前、Aにだけ`[caseC:div]`を付けた後、Oにも`[caseC:D3a]`を付けた後、のそれぞれで、D4の止め・「確かめ中」・`plan-missing`の行が7-5-1のとおり（Aにだけ印を付けた後もD4は続き、組hの点は出ない）。(2)Aが発散・Oが使える点のとき、Oにだけ先に印を付けた後も「確かめ中」が続き、Aに印を付けないまま打ち切りを過ぎても`complete`にならない。(4)でも同じ形を1つ。(3)Aが発散・Oが`check_failed`で、確かめで誤りがなくAにだけ`[caseC:div]`を付けたとき、Oが残っていても（残ったrunがすべて`check_failed`なので）打ち切りの後に`complete`になり、その前の出力に値がない。M1の(2)の場面（発散したAが残る）と、Aに`[caseC:D3a]`を付けOを使える点のまま残した場面では`complete`にならない【改訂5：SF-1、決め24】。途中の状態のテストは、現実の手順（包みの`invalidate`で一部のrunにだけ印を付け、走らせ直さない）で作る【改訂5：検討5】。前の世代に残った発散のrunだけがあるとき（例：A1に`[caseC:div]`の印を付け、重複したA1'が残る）は1回目（「確かめ中」）と数える【改訂5：検討5】。`check_failed`のrunに対する`status`の命令の頭が`[caseC:D3a]`で、包みの`invalidate`がそのrunへの`[caseC:div]`・`[caseC:rerun]`を拒む（ledgerを上書きして作り直すのではなく、現実の手順で）【改訂4：S1】。
  6'. 7-5-2：`[caseC:div]`の後の2回目のAの発散が「止めた」で、取り消しの命令も「確かめ中」も出ない。(4)の2回目の発散が「発散」で、もう1本の(4)の比較は残る。「`[caseC:div]`の印の世代 → `[caseC:D3a]` → 発散」は1回目（「確かめ中」）。「`[caseC:D3a]` → `[caseC:div]`の印の世代 → 発散」は2回目【改訂2：MF4】。「確かめ中」は印が付くまで続き、付いた後に取り消した点が`plan-missing`に出る。「確かめ中」の間も(4)の点は`plan-missing`に出る。(4)の`unusable`は`[caseC:rerun]`の後に出る。前の世代2本＋今の世代1本の(4)で、今の世代の本数で`retryable`になる。条件のAにだけ先に印を付けた途中の状態（Aで新しい世代が始まり、Oは前の世代の有効なrunとして残る）で、`s31_blocked`が条件を止め、`status`はOのjob idの命令を出し、どのsub-commandも止まらない。(4)でも同じ【改訂2：MF1・SF4、改訂3：SF-1】。印と状態が合わない（`[caseC:div]`なのに発散がない、T1の後の`[caseC:rerun]`、など）と、`status`に行が出て`select`だけが止まる。頭が3つの印でない`invalid_reason`では、`status`のほかが止まる【改訂1：M3、改訂2：K-a、改訂3：SF-1・検討】。
  7. 7-6：dの境（0.004のちょうど上下）、「Aなし」、(4)の比べる相手が2本以上・0本で止まる。A・Oの`check_failed`のとき、その組の取り消した(4)は打ち切りの後に「確かめできず」、すでに使える(4)は比べる。recの`check_failed`のとき、そのrunだけが「確かめできず」で、同じ組のdrefが使えれば比べる【改訂2：決め16】。(4)の`exhausted`は、打ち切りの前でもその時点で「確かめできず」【改訂3：検討】。
  8. 7-7：T1・T2で(a)〜(d)のそれぞれが延長を起こす。T1に走らせ直しのjobが走っている点では延ばさない。数えない点（止めた条件・止めた組・時間の規則で止めた種類）では延ばさない。始まる前に取り消した点は(a)に当たる。T1より後に付いた無効の印と、T1より後に終わったjob・T1より後に投入して走っているjob・Endのないjobのledgerは、T1の時点の状態に入らない。同じ記録を、T1の後の2つの時刻（例：延長の直後と、延長の後に3本目の走らせ直しが走っている時）で評価して、答えが同じ。rを出すjobがT1の後に終わったときは、時間の規則の種類の点も延長の理由に数える。D4がT1の後に終わったjobで起きたときは、T1の時点の状態に入らない。Anvilのledgerで、読んだjobにないjob idのものがあると止まる【改訂3：MF-1】。20本のテスト名のjobでcommentが読めないか20点に当たらないものがあると止まる【改訂3：SF-7】。T1の時点の①は`needs_rerun`として(c)(iii)に当たる。20本の点のテスト名でないjob（例：`commentcheck`、3-2の模したjob）は読まず、止まらない。延長は1回だけ。T2を過ぎた後は延ばさない。T1で延ばさず、T2の時点で(a)〜(d)のそれぞれと(c)(ii)（(4)の`unusable`）で延ばす【改訂4：S3】。読めない`invalidated_at`で止まる【改訂4：検討7】。23:59ちょうどの前後。同じテスト名の複数の条件のjobを、commentで見分ける。`Start`が`None`・`Unknown`のjob【改訂1：M2・K10・S6、改訂2：SF2・SF8】。
  9. 7-8：出力と標準エラーに`val_loss`の行の値の文字列が1つもない（模したSlurmの出力のval行に目印の値を入れて確かめる）。rの式、窓（step 500と1,000の行）。rを出すjobの決め方：MuonWの最初のjobがqueueにあって1,000に届いていなければ「まだない」（MuonHが先に届いていても）。MuonWの最初のjobが1,000に届かずに終わったらMuonH。一度決まったjobは、後でほかのjobが届いても変わらない【改訂2：SF1】。MuonHの最初のjobも届かずに終わると「出せない」で確定し、どの種類も止めない。step 1,000の行があってstep 500の行がないと止まる。出力にrを出すjobのEndがある【改訂3：検討・MF-1】。同じ記録で2回走らせて同じr。種類ごとの170分の境（丸めずに比べる）。止めた種類が`plan-missing`・`plan-retry`に出ない【改訂1：M4・S9】。`timing`の出力に、止めた種類の`scancel`の命令と「諮る」の行、rを出すjobの`gpu_memory.csv`の最大値がある【改訂4：S2】。rを出すjobが終わり、ledgerの`final_step`が1,000以上で学習の行が1つもないと止まり、Slurmの出力のファイルがない場合と行がない場合とで文が違う【改訂4：検討1、改訂5：検討2】。
  10. 7-9：`complete`の前は、すべてのsub-command（`status`、`plan-*`、`deadlines`、`timing`、`select`、`consts`）の標準出力と標準エラーに、lossの値の文字列も、V8（`recorded_only`、AとOのどちらが低かったか）、E4の`check`・一覧、`needs_setting_check`・`needs_cluster_check`の真偽、(3)・(4)の要否もない（V3。模したledgerのlossに目印の値を入れて確かめる。A・O・16条件・dref・(4)のどの値にも目印を入れ、待ち・D4・「確かめ中」・2回目の発散・⑤の「端」・途中の印のそれぞれの状態で確かめる）【改訂1：M1、改訂2：MF3・SF9、改訂4：S3】。印を付ける途中の状態では`complete`にならない【改訂4：M1】。runごとの凍結（7-9）で、`anvil_code_sha256`が違うrun、`submit_commit`との間で凍結する4つのファイルか27のファイルが変わったrunがあると止まる【改訂4：検討10】。(4)が終わっていなければ`complete`にならない【改訂1：K6】。案Cの「止めた」は、その条件を元にした値だけを外す。`case_c`と`needs_cluster_check`の引き継ぎ。出力を上書きしない。凍結する4つのファイルが最初の投入のcommitから変わっていたら、未commitの変更があったら止まる【改訂1：S2】。
  11. jobのスクリプト（模したSlurmのコマンドで`DRY_RUN`。4-1の「期待の値のまとまり」だけを、模した`$PROJECT`・manifest・pip freeze・版に合わせて書き換えた写しで走らせ、`DRY_RUN: nothing was run`まで進むことを確かめる。止まる場合は、止まったときの1行の文で原因を確かめる【改訂2：SF9、改訂3：SF-6】）：4-1の表の違いのほかの行が元と同じ。`LD_LIBRARY_PATH`・`CC`・`CXX`を外してlogに書く。`module`が定義されていなくても、`set -u`のもとでも止まらない。`SLURM_JOB_ID`がなくても`scontrol`の行で止まらない。`DRY_RUN`で`SLURM_JOB_ID`も`SLURM_CPUS_ON_NODE`もないときは確かめずに進み、`SLURM_JOB_ID`があって`SLURM_CPUS_ON_NODE`がないときと、12でないときは止まる【改訂3：検討】。`$PROJECT`が違う、版が違う（型を含む）、manifestのSHA-256が違う、`$PROJECT/wandb`がない、で止まり、止まるときの文がそれぞれの原因を表す（照合の文を原因ごとに具体的にする）。`DRY_RUN`でない道で、GPUの名前が違うと止まる【改訂4：S3】。GPUが見えないときだけcuDNN・NCCLの`unavailable`・`null`を比べない。GPUが見えるときの`null`は止まる。`nvidia-smi`がないとき`set -e`で止まらない【改訂1：S1・S11・K8、改訂2：SF3・MF6、改訂3：検討】。元のjobとのdiffは、期待の値のまとまりを除いて4-1の表の違いだけ【改訂3：SF-6】。
  12. 投入のスクリプト（模した`squeue`・`sacct`・`scontrol`・`myquota`）：`all`の20行と順、6-2の拒む条件のそれぞれ（凍結する4つのファイルの変更を含む）、`--comment`の形、見張りを超えるときは`WARNING`を出して`yes`を待ち、拒まない【改訂2：MF2】、作業ツリーが`$HOME/soap-cbs-muoncmp`でないと拒む、`yes`の後に締切を過ぎていれば拒む【改訂4：S3】、180 SUの上限で拒む、始まる前に取り消したjobが多くても本数では拒まない【改訂2：SF7】、`myquota`の表示【改訂1：S2・S8】。
  13. 確かめのjob（4-2）：`#SBATCH`の行が`todo12_anvil_train.sbatch`と、job名・`--time`・`--output`・`--signal`のほかで同じ。外す3つの変数の行が同じ文。cacheの変数をexportする行が、本物のjobを`DRY_RUN`で呼ぶ行より後で、subshellの中にある【改訂1：S1、改訂2：SF3】。

### 8-3. 受け入れ
- spec 14-5のブランチで`pytest tests/`（Mac、`--tb=no -rN`）を走らせる。失敗の名前の一覧が、同じMacで`16b7b31`を走らせたときの失敗の名前の一覧と同じ。新しいテストはすべて通る。両方の一覧と数を報告する。

## 9. 文書（このブランチに含める）
- todo12.mdの「改定の記録」の先頭に、改定8を足す（「段階3-1」の節の本文と改定7は変えない）。文（案）【改訂2：MF5・SF10、改訂3：SF-3・SF-4・SF-5・MF-1】：
  - 改定8（2026-11-09 21:06〜23:25 EST、ユーザー承認。案CのGPUのrunの前・3-1のlossの値を見る前。ユーザーもチャットのClaudeも、3-1で見たのは`status`の印と選ばれた点だけ）：改定7を動かすspec 14-5を書くときと、その独立レビュー（経緯を渡さない。3回。記録：claude.aiのプロジェクトの`claude/14-5_review1_2026-11-09.md`〜`claude/14-5_review3_2026-11-09.md`、`claude/14-5_decisions_2026-11-09.md`）で、改定7が書いていない場合と、読み方が分かれる所が見つかった。改定7の(7)で案Cのコードは最初の投入の後に変えられないので、起きる前に次のとおりに決める。各項目に、改定7との関係を【読み方】（改定7の文の読み方を決めるだけ）、【追加】（改定7が書いていない場合を足す）、【変更】（改定7の規則を変える。変える前の文と理由を添える）で示す。この改定の中の番号は「改定8の(1)」のように書き、改定7の番号（「改定7の(4)」）と分ける。
    - (1)確かめの4本の記録の確認：recかdrefがstep Kまで走って記録の確認（`run_check_ok`）が通らなければ、D4と同じ扱いにする。その組の案Cの条件を「止めた」とし、その組の始まっていないAnvilの3-1のjobを`scancel`する。そのrunの比較は「確かめできず」とし、その組の3-2・3-3の扱いはその事前登録で決める。
      - drefについては【読み方】：改定7の(9)はD4をAnvilの点に当て、元のD4はdrefを含む（`track3_cmp_s31.py`の`evaluate`）。改定7の(4)の「使えない…ときは走らせ直す」より、(9)のD4が先に当たると読む。
      - recについては【変更】：変える前の文は改定7の(4)「使えない・走り終わらないときは同じ設定で走らせ直す」。変える理由：記録の確認が通らないのは実装の食い違いで、protocol 13.3のすぐに止める条件に当たる。recとdrefは同じ学習のファイルを使うので、drefと扱いを分けない。退けた案：「使えない」として走らせ直す（同じ食い違いのまま走らせ直すことになる見込み）、起きたときに諮る（状態を見た後に裁量が残る）。
    - (2)取り消す範囲【読み方】：改定7の(2)(i)の「その組の始まっていないAnvilの3-1のjob」には、その組の(4)のjobも入る（改定7の(2)(i)が「(4)の4本は止めない」と書くのは発散のときだけのため）。取り消した(4)は出し直さず（改定7の(2)(i)「この組の点は出し直さない」）、改定7の(4)の「打ち切りまでにそろわなければ『確かめできず』」に当たる。すでに使える(4)のrunの比較は出す。
    - (3)無効の印、世代、2回目の発散：
      - 【追加】改定7の(2)(i)の「前の2点は理由を付けて無効にする」、(2)(ii)①の「2点とも無効にして新しく走らせる」、(3)のD3の(a)、(4)の使えないrunの走らせ直しは、ledgerの無効の印で行う。理由の頭に、`[caseC:D3a]`（誤りが見つかった）、`[caseC:div]`（発散の後の確かめで誤りが見つからず、1回だけ新しく走らせる）、`[caseC:rerun]`（(2)(ii)①の走らせ直しか、(4)の使えないrun。最後の投入の時刻より前だけ）を付ける。印は、その条件（(4)はそのrunの設定）のすべての有効なrun（前の世代に残ったものも含む）に付ける。Anvilでは、頭を確かめる包みのコマンドだけで印を付ける。
      - 【読み方】「確かめ中」は、1回目の発散のrunに無効の印が付くまで続き、その後に取り消した点を出し直す。走らせ直しの本数は、改定7の(1)のとおり20本のどれも世代ごとに3本まで（U12）。(4)の世代の単位は、段階2と同じく（段階、テスト、手法）。印の後は0本から数え直すので、同じ(4)の設定のrunは合計で3本を超えうる。(4)のrunが世代の中で3本走ってどれもstep Kに届かなければ、その時点で「確かめできず」とする（走らせ直す道がないため）。
      - 【読み方】(4)のrunに無効の印を付けるときの「その段階・テストのjobがqueueにない」（段階2の規則、todo12.mdの段階2）は、同じテスト・同じ手法のjobについて見る（世代の単位と同じ）。
      - 【追加】D4の止めの解け方：改定7の(2)(i)と改定8の(1)で「止めた」組は、`[caseC:D3a]`の印（改定の記録で誤りを認め、D3の(a)で走らせ直すとき）でだけ再開できる。ほかの印では解けない。理由：元のコードでもD4は無効の印で解ける形で、誤りを直した後の道を、コードを変えずに残すため。
      - 【追加】2回目の発散：最も新しい`[caseC:D3a]`の印より後に始まった世代に、同じ条件のA（(4)は同じ設定のrun）で`[caseC:div]`の印の付いた発散したrunがあり、今の世代で同じ点（条件ではA、(4)ではそのrun）がまた発散したときを、改定7の(2)(i)の「その1回でも発散したら」に当たる2回目とする。Oの発散は数えない。`[caseC:D3a]`より前の発散は数えない（誤りを直す前の結果のため）。
      - 【変更】2回目の発散では、取り消しも「確かめ中」もしない。変える前の文は改定7の(2)(i)「Aか(4)の4本のどれかが発散したら、両方の組の始まっていないAnvilの3-1のjobを`scancel`し…(3)の誤りの定義で確かめる」（2回目を除く言葉がない）。変える理由：改定7の(2)(i)の後の文（「その1回でもAが発散したら、その条件は『止めた』で確定し…ユーザーに諮る」「その1回でも発散したら、その組の(4)の確かめを『発散』としてユーザーに諮る」）が2回目の扱いを決めており、確かめはすでに1回目で行ったため。確定した条件のためにほかの条件を止めない。(4)の「発散」はその組の(4)の確かめに付け、もう1本が使えるときはその比較も記録として出す。
    - (4)時間の規則【追加】：1 jobの上限3時間（改定7の(6)）に収まらない種類のjobを出さないため、遅さの比rを出す。rを出すjobは、recのMuonWのjobのうちjob idが最も小さいもの（そのjobがstep 1,000に届かずに終わったときだけ、recのMuonHのjobのうちjob idが最も小さいもの）とし、一度決まったら変えない。r＝（そのjobのSlurmの出力の学習の行のstep 1,000とstep 500の`train_time`の差÷500）÷（段階2の同じ手法の3本の`step_seconds`の平均）。改定7の(6)の1本あたりの時間×rが170分（上限から終わる前の止め300秒と後片づけの分を引いた値）を超える種類（丸めた境：4×〔K＝1,275〕はr＝1.62、1/4×は2.27、drefは2.36、1×とrecは2.58）は、始まっていないjobを時間の理由で`scancel`してユーザーに諮り、答えと改定の記録まで出さない。rが出るまでは止めない。recのMuonHの最初のjobもstep 1,000に届かずに終わったら、rは出せないとし、どの種類も止めない。走らなかった点は、打ち切りの後に改定7の(2)(ii)の③・④か、改定7の(4)の「確かめできず」になる。退けた案：4×のjobを`--hold`で出す（最悪約12 SUを避けるが、手順と待ちが増える。GPUの名前とCPUの数は段階2と同じ）、確かめのjobで短く学習させてrを先に測る（ledgerの外で学習のコードを走らせる道ができる）。
    - (5)自動の延長（改定7の(6)）：
      - 【読み方】「その時点で」の状態は、その時刻までに終わったjobの記録と、その時刻までに付いた無効の印だけから作る（その時刻より後に投入したjobや、その時刻に走っていたjobの記録は使わない）。こうすると、その時刻の後のいつ判定しても同じ答えになる。
      - 【読み方】「まだ投入していない」は、その時刻にその点の数えるrunもqueueのjobもないこと（始まる前に取り消した点を含む）。「走らせ直しが要り、走らせ直しの上限に達していない」は、その時刻にその点のjobがqueueになく、(i)step Kに届かず発散もしておらず世代の中で上限未満、(ii)改定7の(4)の使えないrun、(iii)改定7の(2)(ii)①の「走らせ直しが要る」の条件の点、のどれかであること（走らせ直しのjobが走っている点は当たらない。その時刻の①は「最後の投入の前」として当てる）。
      - 【変更（広げる）】その時刻に「確かめ中」なら延ばす。変える前の文は改定7の(6)の3つの列挙（「まだ投入していない」「待っている」「走らせ直しが要り…」）。変える理由：確かめの後に出し直す点が残るため。
      - 【変更（狭める）】数えない点：その時刻の状態で「止めた」条件の点とD4で止めた組の点（その組の(4)を含む）、この改定の(4)の時間の規則で止めた種類の点（rを出すjobがその時刻までに終わっていたときだけ）。変える前の文は改定7の(6)「20本のうち1本でも」。変える理由：これらの点は日を延ばしても走らないため。rを出すjobがその時刻までに終わっていなければ、その種類の点は数える（延ばしすぎる側に倒す）。
    - (6)「打ち切りまでに終わらなかった」【読み方】：打ち切りの後で、その点のjobがqueueになく、ほかの終わった状態でないもの（元のD1と同じ形）。打ち切りの時刻に走っていたjobは、最後まで走らせて使う（改定7の(6)）。
    - (7)値と判定を出す時刻：
      - 【読み方】Dangらとの照合（E4）の要否と、記録だけの値（V8。8条件の「AとOのどちらが低かったか」を含む）も、改定7の(3)・(4)の値と要否と同じく、値をまとめて出す出力にだけ出す。改定7の(3)の「差が出てから48時間以内」は、その出力を作った時刻から数える（それより前には要否が見えないため）。
      - 【変更（厳しくする）】値をまとめて出すのは、8条件の印がそろい、「確かめ中」がなく、案Cの16本のjobがqueueになく、改定7の(4)の4本が終わった状態（使える、発散、「確かめできず」）になり、無効の印を付ける途中の状態（印の後に、同じ条件・設定の有効なrunが残っている状態。残った有効なrunがすべて記録の確認が通らないrun〔D4を保つrun〕である場合を除く）がない後とする。変える前の文は改定7の(7)「lossの値（16条件、dref、(3)・(4)の比較を含む）は、8条件の印がそろった後の出力にだけ出し」と(4)「値と比較は、8条件の印がそろった後にまとめて出す」。変える理由：(4)の比較を値と一緒に出し、48時間の起点をそろえる。印を付け忘れたまま値を出さない。(4)を走らせ直していると、出力は打ち切りまで遅れることがある。
    - (8)凍結したコードで先に進めない所【追加】：この改定の(4)の時間の規則で止めた種類と、改定7の(6)の上限180 SUは、凍結したコード（改定7の(7)）では変えない。rを出すjobは一度決まると変わらないので、止めた種類はユーザーの答えによらず出ない。続けるとき、または上限を増やすとき（改定7の(6)の「世代を作り直す分は改定の記録で数える」を含む）は、改定7の(7)の例外を決める改定（変えるファイルと行、レビューを含む）が要る。理由：どちらも起きる見込みは低く、例外を決める時点でlossの値は見えていない（V3）。
- `experiments/exp03_track3_baseline/README.md`：「名前」の節に、案Cの名前（W&B group `exp03-step6-muoncmp-s3-anvil`、テスト`anvrec`、AはBと同じテスト名でクラスタで分けること、無効の印の3つの頭）を足す。TODOの一覧の12の行に、改定8へのリンクを足す。Anvilの注意【改訂1：K5】：AnvilではGPU1枚・1時間で1 SU（CLAUDE.md 4.2節の「H100は経過×2」はBridges-2の値）。Anvilの`~/soap-cbs-muoncmp`では、jobがqueueにある間はpullしない。Anvilの3-1のrunの無効の印は、包み（`scripts/track3_cmp_ledger_anvil.py invalidate`）だけで付ける【改訂3：検討】。Bridges-2に残った8本の扱い（改定7の(8)）。
- notebook：commitの日の`notebook/YYYY-MM-DD.md`に「TODO12 段階3-1 案C（Anvil）: setup」の節（目的、20本、変える変数と固定する条件、指標、判定の順の要点、無効の印、締切と自動の延長、時間の規則、費用と上限、投入の前の確かめのjob〔4-2〕と投入の前の確かめのチェックボックス、`status`を走らせる時（7-10）、Bridges-2に残った8本の扱い〔改定7の(8)〕、todo12.mdの改定7・8へのリンク）。その日のファイルがあれば、節を足す（既存の節は変えない）。記録の注【改訂2：K-c・K-e、改訂3：SF-4・SF-7】：(4)を走らせ直すと24条件の表が打ち切りまで出ないことがある。時間の規則で止めた種類と180 SUの上限は凍結したコードでは変えず、続けるには改定7の(7)の例外を決める改定が要る（改定8の(8)）。1つの条件（(4)は設定）の無効の印はまとめて付け、`[caseC:rerun]`は最後の投入の前に付け終える（7-5-2の食い違いと途中の状態を避けるため）【改訂5：検討4】。3-1のjobは投入のスクリプトだけで出し、手で`sbatch`しない（世代の境と凍結の確かめを保つため）【改訂5：検討4】。3-2・3-3のjobは、2026-11-21 23:59 ESTまで、Anvilで20本のテスト名（`lr95p1`・`lr95p2`・`lr95n1`・`lr95n2`・`lr975n1`・`lr975n2`・`lr929p1`・`lr929p2`・`dref`・`anvrec`）を使わない（7-7の`sacct`の読み方が止まるため）。
- CLAUDE.md：変えない（決め10）。

## 10. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest tests/`の出力の全文（`--tb=no -rN`）と、同じMacで`16b7b31`を走らせたときの失敗の名前の一覧。2つの一覧の差（ないはず）。
3. 27のファイルが`c3e6025`から変わっていないこと（`git diff --quiet c3e6025 HEAD -- <27のファイル>`のexit）。
4. 新しいファイルの全文（0節の1〜4と6の2つ、テスト2つ）と、todo12.md・README・notebookの`git diff 16b7b31`の全文。
5. `diff experiments/exp03_track3_baseline/todo12_train.sbatch experiments/exp03_track3_baseline/todo12_anvil_train.sbatch`の全文（4-1の表の行だけであること）と、確かめのjob（4-2）と`todo12_anvil_train.sbatch`の`#SBATCH`の行の差。
6. Macで出せる範囲の`DRY_RUN`の表示（模したSlurmのコマンドと模した写しで）と、`plan-all`の20行（5節の表との照合）。
7. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
8. CPUのテストでは確かめられないこと（Anvilの`sacct`の出力の形とタイムゾーン、`module list`、XALTのもとでの動き、`CC`を外した後のTritonのcompile、写しの全体の照合にかかる時間、1 stepの時間など）。4-2の確かめのjobで確かめるものと、確かめられないものを分けて書く。
9. `git status`と`git diff --stat 16b7b31`。

## 11. 費用【推測】
- 実装はGPUを使わない。
- runの費用は改定7の(6)：見込み約25 SU、見張り約38 SU、上限180 SU（改定7の(6)。20点×3本×3時間から導いた値。定数のまま、決め14(d)。本数の上限は置かない、6-4）。Anvilの`cis261753-ai`は上限415.0 SU・使用0.0（2026-11-09、流れKと共有）。
- 確かめのjob（4-2）：0.25 SU以下【計算】。
- 時間の規則（6-5）でrが1.62を超えたとき、すでに始まった4×（K＝1,275）のjobは時間切れになりうる。最大4本×3時間＝12 SU【計算】（決め12）。

## 12. 作業の順序と受け入れ条件
1. Macの作業ツリー`~/Documents/soap-cbs-muoncmp`（今は`feat/14-4-muoncmp-s31`の`7bc57f3`、clean）で、`git switch -c feat/14-5-muoncmp-s31-anvil origin/main`（mainは`16b7b31`）の後に`git branch --unset-upstream`。このspec（`specs/exp03/14-5_muoncmp_s31_anvil.md`）は、依頼文で渡す場所から作業ツリーに置き、このbranchに含める。
2. 3節（包み）→4-1（job）→4-2（確かめのjob）→7節（判定）→6節（投入）→8節（テスト）→9節（文書）の順に実装する。
3. 受け入れ条件：新しいテストがすべて通る。`pytest tests/`の失敗の名前の一覧が`16b7b31`と同じ。27のファイルが変わっていない。10節の報告。
4. commit・merge・pushはしない（チャットのClaudeのコードのレビューとユーザーの承認の後に行う。CLAUDE.md 2節の4）。
5. Anvilでのclone（`~/soap-cbs-muoncmp`）、確かめのjob（4-2）、`DRY_RUN`、投入の前の確かめ、投入は、このspecの作業に含まない（mergeの後の手順。順はclone→`mkdir -p ~/soap-cbs-muoncmp/logs /anvil/projects/x-cis261753/wandb`（どちらもgitの外。`logs/`は`.gitignore`、`$PROJECT/wandb`は今あるかが【未確認】で、あればそのまま）【改訂2：SF3】→確かめのjob→`DRY_RUN`→投入の前の確かめ〔CLAUDE.md 4.4、mentor_messages、ユーザーの最後の確かめ〕→投入）。確かめのjobが通らなければ、最初の投入の前に新しいbranchで直す。

## 13. 開かないもの
- spec 14-4の14節と同じ：`scripts/track3_muonh_hparams.py`の値、`notebook/`の流れM・流れKの節、`todo/todo9.md`・`todo/todo10.md`の結果の節、流れM・流れKのledger・W&B・`logs/`・`results/`、claude.aiのプロジェクトの`claude/streamM_*`・`claude/streamK_*`・`claude/note_streamM_*`・`claude/notes_from_streamM_*`。
- 3-1のlossの値：写しの3-1のledger・Track 3のlog・`metrics.jsonl`・Slurmの出力のval行・W&B（Bridges-2のgroupと、案CのW&B group `exp03-step6-muoncmp-s3-anvil`。Anvilのrunは終わるたびにval lossをW&Bに送るので、`complete`の前は開かない【改訂2：K-d】）。実装とテストは模したデータだけを使う。写しのファイルを開いて中身を見ない（コードが値を読むのは、Anvilでユーザーが走らせたときだけ）。
- `todo9_*`・`todo10_*`のjobのスクリプトは参考にしない。
