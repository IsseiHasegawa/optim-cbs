# spec 16-4：TODO14（Figure C）の投入の道具・包み・Anvilでの手順（2026-12-06）

- 状態：承認（ユーザー、2026-12-06 18:56 EST）。決めることの記録は`experiments/exp03_track3_baseline/todo/todo14_design/spec16-4_decisions_2026-12-06.md`（D1〜D12。2026-12-06 15:02〜18:39 ESTにユーザーが承認）。参考の値は`experiments/exp03_track3_baseline/todo/todo14_design/16-4_reference_values_2026-12-06.md`（D12の2）。17節の項目（E1〜E15）は、このspecを書くときにチャットのClaudeが決め、specの承認とともにユーザーが承認した【決定】。承認版で足したのは、1節の最後の項（正本の`out/summary.json`のMacの場所とSHA-256の照らし、2026-12-06 18:55 EST）と、13節の3のその参照だけ（承認の前にユーザーに伝えた）。改め1（19節。pathと`--now`の上書きの拒み、`ramp`の計画のファイルの再利用、`record-noledger`のsacct、最初の投入の後のsqueueの確かめ）はユーザーが2026-12-06 22:26 ESTに承認した。改め2（19節。`inputs`で段階3の較正のrunを外し、数えるrunの計画の値の文字列を照らす。事前登録todo14.md 改定1に合わせる）は、ユーザーが2026-12-06 23:20 ESTに改め方を承認し、2026-12-06 23:24 ESTにこの文を承認した。
- 背景：TODO14（Figure C）の事前登録（`experiments/exp03_track3_baseline/todo/todo14.md`、commit `1d6c1c2`）20節は、投入の道具をspec 16-xで作るとした。spec 16-3（2026-12-06 14:40 EST承認、改め1は18:20 EST承認）は、jobファイルの形（`figc-job/1`）、名前の関数、時間の式、記録の道具（`track3_figc_ledger.py`）と状態の道具、Anvilの本番のjob（`todo14_anvil_run.sbatch`）を決めた。このspecは、段階3の記録からTとAの計画を読み、最初の予算の確かめで段を決め、jobファイルを書いて`sbatch`を呼び、計画したrunがすべて終わったことを規則で判定する側を作る。
- 前提：spec 16-3の実装（枝`feat/16-3-figc-anvil`、改め1を含む）が手順4を通ってmainにmergeされ、pushされた後のmainから枝を切る。
- 読者：Claude Code（実装）、チャットのClaude（コードのレビュー、CLAUDE.md 2節の手順4）、ユーザー（Anvilでの操作と`yes`）。
- 使われる場面：Anvilの`~/soap-cbs-figc`で、段階3の記録からTとAの計画を読み（`inputs`）、段を決め（`stage`）、Aを出し、Aが終わるたびに相手を出し（`next`・`submit`）、走らせ直しと止めを規則どおりに扱い、計画したrunがすべて終わるまで続ける（`plan-status`）。
- 避けたい失敗：
  1. 段階3の値のうち、決めた規則で使うもの（T、Aの計画の場所、LRの倍率）以外を開くこと。θ・計画のファイルのSHA-256・`ln_T_star`・`sigma_a`・lossを、画面や開いてよいファイルに出すこと（todo14.md 5節・10節）。
  2. 予算の確かめが通らないまま出すこと。取り置き（Figure Cの費用の上限）を超えて出すこと（13節）。
  3. 事前登録の順（12節）・「大」の規則・t0の選び方・再生の並び・ずらしの式と違うrunを出すこと。
  4. 値を見てrunを足したり、外したり、走らせ直したりすること（14節）。
  5. 同じrunを2回出すこと。走らせ直しを規則（基盤の理由で1回）より多く出すこと（9節）。
  6. 止める条件（CLAUDE.md 8節）に当たったのに、同じcondの次のjobを出すこと。
  7. 投入の記録が実際のSlurmのjobと食い違うこと。
- ラベル：【決定】事前登録・決めることの記録・spec 16-1〜16-3で決まっている、【確認】コード・記録で確かめた事実、【計算】、【推論】、【推測】、【未確認】、【提案】。

## 0. 作るもの（D1）
1. `scripts/track3_figc_submit.py`：投入の道具（3〜11節）。
2. `experiments/exp03_track3_baseline/todo14_anvil_submit.sh`：包み（12節）。`sbatch`を呼ぶのはこの包みから起動した`submit`だけ。
3. `tests/test_figc_submit.py`：CPUだけのテスト（14節）。
4. このspec（`specs/exp03/16-4_figc_submit.md`）。
5. 決めることの記録と参考の値（チャットのClaudeが渡す2つのファイルをそのまま入れる）：`experiments/exp03_track3_baseline/todo/todo14_design/spec16-4_decisions_2026-12-06.md`、`experiments/exp03_track3_baseline/todo/todo14_design/16-4_reference_values_2026-12-06.md`。
- 既存のファイルは1つも変えない（CLAUDE.mdも変えない）。spec 16-1〜16-3の道具（`track3_figc_launch.py`・`track3_figc_common.py`・`track3_figc_plain.py`・`track3_figc_dcheck.py`・`track3_figc_ledger.py`・`todo14_anvil_run.sbatch`）は、読み込むか呼ぶだけで、写さない。新しい関数が要れば1に置く。
- 作業の場所：Macの`/Users/issei/Documents/soap-cbs-figc`。枝は`feat/16-4-figc-submit`（16-3のmergeの後のmainから）。mainへの`--no-ff`のmergeは、手順4が通った後に別の依頼で行う。
- GPUでは走らせない。jobを出さない（Anvilでの操作はユーザーが13節の手順で行う）。

## 1. 前提（確かめた事実）
- spec 16-3（承認版と改め1）【決定】：
  - jobファイル`figc-job/1`（3節）：欄は`schema`・`unit`・`rerun`・`retry_of`・`retry_reason`（`infrastructure`か`our_setting`）・`run`・`short_check`・`time`・`submission`（`commit`を含む。ほかの欄は16-4が決める）。置き場所は`$PROJECT/runs/exp03/figc/jobs/<unit>.json`、新しいファイルにだけ書く。loss・計画の値・計画のファイルのSHA-256を含まない。
  - `names(run, rerun, job_id=None)`（2節）：`unit`・`job_name`・`run_stem`・`run_id`。`unit`＝`<cond>-mu<level>-s<seed>[-k<shift>][-r<rerun>]`、job名＝`exp03-todo14-<unit>`。
  - `job-check`（7-2）：jobファイルの規則・名前・N・相手・時間の式を確かめる。16-4もこの関数を呼ぶ。
  - 時間の式（6節）と、予算の確かめでは`limit_s`をrunの上限として数えること。
  - ledger（8節）：`$PROJECT/ledger/runs/<run_id>.json`、状態`running`・`complete`・`diverged`・`stopped_cap`・`failed`と`failure_reason`、`run-mark`の`failure_class`・`invalid`。`steps_done`（AのS_A）。改め1：`adapt`と`ramp`の「決まった値」は`summary.json`の`train_steps`、`ramp`は`steps_minus_target`。
  - 状態の道具の関数`status_rows(...)`（7-9）。
  - jobのscript（11節）：`--export=ALL,FIGC_JOB_FILE,FIGC_JOB_SHA256,SUBMIT_COMMIT`で渡す。`DRY_RUN=1`で、GPUとSlurmの要らない確かめを行う。
  - 16-3の実装のmainで、上の関数がspecどおりの形で読み込めることを、実装の最初に確かめる。違えば止めて報告する（写して直さない）。
- 共通の道具（`track3_figc_common.py`、F）【確認：コード】：`bbar_int`・`bbar_values`（119〜130行）、`replay_points(rows)`（154行。行は`step`・`read`・`B_sched`を持つ）、`replay_check(points, T, S_A)`（177行）、`shard_count(T, files)`（206行）、`shift_k(j, n_T)`（217行）、`start_shard_check(T, k)`（224行。今のフォルダの`data/fineweb10B/fineweb_train_*.bin`を読む）、`dumps_guarded`（365行。名前に`loss`を含む鍵と`plan_sha256`を拒む）、`ADAPT_PLAN_KEY`＝`theta_muonh_up`（45行）、`FIRST_RESERVED`＝95。
- 段階3の写しの規則（`track3_muonh_s3.py`）【確認：コード】：`B_MIN`＝131,072、`D_SIMPLE`＝0.192、`DOUBLINGS`＝4、`simple_schedule(t0_text, T)`（166行）、`simple_next(read, T, done, taus)`（173行）。単純な増加のrunは、B＝131,072・`done`＝(0, False)で始め、各stepの境目（read＜T）で`simple_next`の数だけ倍にし、B_actual＝min(B, T−read)を読む（664〜666・766〜769行）。どの関数もtorchを読み込まない。
- 段階3のledger（`track3_muonh_s3_ledger.py`）【確認：コード】：`load_runs(ledger_dir)`（807行。標準ライブラリだけを読み込む）、roleは`role_name`、欄`level`・`lr_mult`・`plan_path`・`plan_key`・`sweep_out`、`MULT_OF`＝{"0929": "1000", "0975": "0707"}（494行）。各runの`<sweep_out>/s3_plan_ref.json`（閉じるファイル）に`plan_path`・`plan_key`・`plan_sha256`。
- 段階3のledgerの較正のrunと版（改め2）【確認：コード、main `50b0771`】：`plan_version`は`adapt_up`・`adapt_s1`・`rep_up`のrunで整数（`track3_muonh_s3_ledger.py` 879行）。`calibration_run`は作るときnullで（880行）、`record --calibration-run`が`{"path": …, "sha256": …}`を1回だけ書く。書く前に、そのrunの推定量の確かめが外れて新しい版kを作ったことと、runの`plan_version`がkより小さいことを確かめる（`calibration_check`、1050〜1068行。1090〜1093行）。段階3の適応runが計画のファイルから読むのは`plan_key`の値1つだけ（`track3_muonh_s3.py` 662行、`float(plan_value(cfg.plan, cfg.plan_key))`）。
- 段階3の`adapt_up`のrunの今の記録（改め2）【確認：2026-12-06 23:08〜23:14 ESTのAnvilの出力。値は出していない】：0929・0975のそれぞれに無効の印のないrunが3本ある。版1（`s3_plan_v1.json`、job 22365875）のrunには`calibration_run`があり、版2（`s3_plan_v2.json`）・版3（`s3_plan_v3.json`）のrunにはない。3つのファイルのSHA-256は互いに違い、`theta_muonh_up`の文字列は版2と版3で同じ。改め1までの4節の3・4（全runで`plan_path`が同じ）で、`inputs`は何も書かずに止まった。
- 段階3の正本の記録【確認：repo】：`experiments/exp03_track3_baseline/results/todo9_s3_canon_sha256.txt`（commit `0e254a7`）の`out/summary.json`の行のSHA-256は`15d68711194492423ab85ebe9a7ce3afc544d8eaa9a9dcbd864e7fa0be52c245`。`configs["adapt_up_mu0929"]`・`configs["adapt_up_mu0975"]`に`state`と`ln_T_star`がある（spec 11-4d-2a 付録A.2）。
- Anvil【確認：`claude/anvil_env_2026-11-07.md`、2026-12-06 18:35 ESTのユーザーの出力】：account `cis261753-ai`、partition `ai`、GPU 1枚1時間で1 SU、1 job 48時間、`$PROJECT`＝`/anvil/projects/x-cis261753`、Slurmのクラスタ名`anvil`、予約`Dec04Outage`はない。`AccountingStoreFlags`に`job_comment`があり、`sbatch --comment`はsacctに残る（`claude/14-5_decisions_2026-11-09.md`、2026-11-09のユーザーの出力）。`mybalance`の行の形は、先頭の語が`cis261753-ai`、空白で分けて6語、2語目が`AI`、3〜6語目が数（SU Limit・SU Usage〔account〕・SU Usage〔user〕・SU Balance）（spec 11-4c 7節の7）。
- 段階3の正本の`out/summary.json`のMacの場所【確認：2026-12-06 18:55 EST、ユーザーのTerminal 1】：`~/s3_tstar/20261201T170011Z/out/summary.json`のSHA-256が`15d68711194492423ab85ebe9a7ce3afc544d8eaa9a9dcbd864e7fa0be52c245`で、正本の記録と同じ。13節の3でAnvilへ写すのはこのファイル。

## 2. 置き場所とファイル
- 根`R`は`--root`で渡す（Anvilでは`$PROJECT/runs/exp03/figc`、`figc/`は700）。道具の中に既定のpathを持たない（包みが渡す。12節）。
- どのファイルも、新しく作るときは`"x"`（すでにあれば止まる）、追記は1行のJSONを`O_APPEND`で足して`fsync`する。中身は`F.dumps_guarded`を通す。書き換え・消しはしない（`record-orphan`の移しだけは11-5）。

| path（Rから） | 書く命令 | 形 | `yes` | 中身 |
|---|---|---|---|---|
| `inputs/s3_out_summary.json` | ユーザー（`scp`） | 600 | ― | 段階3の正本の`out/summary.json`の写し。道具は読むだけ（4節） |
| `inputs/figc_inputs.json` | `inputs` | 新しいファイル | 要る | 4節 |
| `inputs/mybalance_<UTC>.txt` | ユーザー（`mybalance > …`） | ― | ― | `stage`が読む（5節） |
| `inputs/figc_stage.json` | `stage` | 新しいファイル | 要る | 5節 |
| `inputs/figc_removed.jsonl` | `remove` | 追記 | 要る | 9-3 |
| `inputs/figc_big_mu<level>.json` | `settle` | 新しいファイル | 要る | 6-3 |
| `inputs/figc_not_run.jsonl` | `settle`・`remove` | 追記 | 要る | 6-4 |
| `inputs/figc_holds.jsonl` | `release` | 追記 | 要る | 10-4 |
| `inputs/figc_submissions.jsonl` | `submit`・`record-*` | 追記 | 11節 | 11節 |
| `jobs/<unit>.json` | `submit` | 新しいファイル（`O_EXCL`） | `submit`の`yes` | spec 16-3の3節、8節 |
| `jobs_unused/<unit>_<UTC>.json` | `record-orphan` | 移し | 要る | 11-5 |
| `plans/ramp_mu<level>_s<seed>.json` | `submit` | 新しいファイル | `submit`の`yes` | 8-3 |

- 読むだけのもの：`--ledger-dir`（`$PROJECT/ledger/runs`。Figure Cと段階3のledger）、`--data`（`$PROJECT/data/track3/fineweb10B`。shardのヘッダだけ）、repoの`todo9_s3_canon_sha256.txt`、Figure Cのjob dirの`run/sweep/s3_steps.jsonl`（開いてよいファイル）。
- 開かないもの：Figure Cの閉じた記録（`$PROJECT/ledger/figc_closed/`）、job dirの中の閉じるファイル（`summary.json`・`metrics.jsonl`・`console.txt`・`figc_closed.json`・`s3_alg1.jsonl`など）、段階3の`out/`の`summary.json`以外。`s3_plan_ref.json`とAの計画のファイルは`inputs`だけが開き、値を出さない（4節、E13）。

## 3. 共通
### 3-1. 読み込み
- 標準ライブラリと、`track3_figc_common`（F）・`track3_muonh_s3`（S3。`B_MIN`・`simple_schedule`・`simple_next`・`T_STEP`）・`track3_figc_ledger`（16-3の関数）・`track3_muonh_s3_ledger`（`load_runs`・`MULT_OF`）・`track3_sweep_ledger`（`is_invalid`）だけを読み込む。torchと`track3_sweep_common`を読み込まない。`wandb`の語を書かない。

### 3-2. 命令と終了コード
- 命令：`inputs`（4節）、`stage`（5節）、`plan-status`（6-5）、`next`（7節）、`settle`（6-6）、`remove`（9-3）、`release`（10-4）、`submit`（11節）、`record-cancel`・`record-recover`・`record-orphan`・`record-noledger`（11-5）。
- どの命令も、pathを引数で受け取る：`--root R`、`--ledger-dir L`、`--data D`（使う命令だけ）、`--repo`は持たない（`F.REPO`を使う）。試験用に`--now <ISO 8601 UTC>`（既定は今の時刻）。
- 引数の名前の省略（`--ro`を`--root`と読むなど）を受け付けない（argparseの`allow_abbrev=False`）。`--root`・`--ledger-dir`・`--data`・`--canon`のどれかが2回あれば、終了コード2で拒む（改め1）。
- 終了コード：0 成功、1 規則に当たって止まった（その時点までに書いた記録のほかは何も変えない）、2 拒んだ（入力・環境・記録の形が違う。何も書かない）。

### 3-3. 計画したrun
- 鍵：(cond, level, seed, shift)。condは`adapt`・`q`・`x1`・`big`・`bbar`・`ramp`・`replay`（`big`は6-3の決めで`big2`か`big4`になる）。levelは`0929`・`0975`。shiftは、ずらしのseedではk、ほかは0。
- seedの組：主211・307・419、足す503・607・701、ずらし809・907・1009（j＝1・2・3）（todo14.md 4節）。
- 段ごとの計画（水準ごと。todo14.md 4節）：
  - 段3：主のseedの`adapt`・`q`・`x1`・`big`・`bbar`・`ramp`・`replay`。
  - 段2：段3＋足すseedの`adapt`・`bbar`。
  - 段1：段2＋足すseedの`replay`。
  - 段0：段1＋ずらしのseedの`adapt`・`bbar`・`replay`。
  - 段4-1〜4-6：段3から`q`→`x1`→`big`→`ramp`→`replay`→`bbar`の順に、1〜6個のcondを外した形（4-6はAだけ）。
  - `a_first`：段4-6でも通らないとき。Aだけを出す（決定7-2の3。後の決め方はこのspecの外。E6）。
- 計画したrun＝決めた段の計画−`figc_removed.jsonl`で外したrun（todo14.md 14節）。

### 3-4. `yes`
- 書く前に、書くものをすべて画面に出し、標準入力から1行を読む。`yes`（前後の空白を除いて、ちょうどこの3文字）のときだけ書く。ほかの答え・入力の終わりでは何も書かずに終了コード1（`submit`だけは`listed`の行を書く。11-2）。`--yes`のような引数は作らない。

### 3-5. Slurmの読み方
- 命令（決まった形だけ。違う形の出力なら終了コード2で止まる）：
  - `squeue -h -u $USER -O "JobID:20,Name:100,State:20,TimeLimit:20,tres-alloc:300"`
  - `sacct -X -P -n -a -A cis261753-ai -S <段を決めた時刻、Anvilの現地時刻> --format=JobID,JobName%100,User,State,Elapsed,AllocTRES,Start,End`
  - `scontrol show config`（`ClusterName`だけ。包み）
- GPUの数：`tres-alloc`・`AllocTRES`の`gres/gpu=N`。`gres/gpu=`がない行は、`AllocTRES`が空（始まらずに終わったjob）なら0、ほかは止まる（推測で0と読まない）。
- 時間：`TimeLimit`・`Elapsed`は`[D-]HH:MM:SS`（`MM:SS`も読む）。ほかの形なら止まる。
- 時刻の換算：`figc_stage.json`の時刻（UTC）を、ログインnodeの現地時刻に直して`-S`に渡す。画面に両方を出す。
- 他の人のjobが`sacct -a`で見えるかは【未確認】。`stage`と`submit`の`DRY_RUN`は、見えた`User`の一覧を出す（E10）。

### 3-6. 出してよいもの
- 画面と開いてよいファイルに出すのは、todo14.md 10節の見てよいもの（status、job id、条件・seed・水準、exit code、batch、step数、読んだtoken数、S_A、b̄、t0、経過時間、SU、発散の印、確かめの合否、SHA-256）と、T・倍率・`plan_path`・`plan_key`・段・予算の各項だけ。
- 出さない：θ、計画のファイルの中身とSHA-256、`ln_T_star`、`sigma_a`、段階3の`summary.json`のほかの欄、loss。

## 4. `inputs`（D2）
- 引数：`--root R --ledger-dir L --canon <repoの todo9_s3_canon_sha256.txt>`。
- 手順：
  1. `R/inputs/s3_out_summary.json`のSHA-256が、`--canon`の`out/summary.json`の行（その行がちょうど1つ）と同じことを確かめる。違えば終了コード2。
  2. `configs["adapt_up_mu0929"]`・`configs["adapt_up_mu0975"]`の`state`と`ln_T_star`だけを読む。T＝13,107,200×ceil(exp(ln_T_star)÷13,107,200−10⁻⁹)（`state`が`identified`で`ln_T_star`がnullでないとき）、上限5,439,488,000を超えたら上限。ほかの状態・nullならT＝1,703,936,000（todo14.md 5節、S10）。Tの決め方（`identified`・`cap`・`default`）を記録する。
  3. 段階3の適応run（改め2。todo14.md 改定1）：`load_runs(L)`のうち`role_name`が`adapt_up`で無効の印のないものを、水準ごとに集める（1本もなければ止まる）。`calibration_run`がnullでないrunを「較正のrun」として外し、残りを「数えるrun」とする（`calibration_run`がnullでもなく、`path`と`sha256`を持つdictでもなければ止まる。数えるrunが1本もなければ止まる）。水準ごとに、数えるrunについて：`plan_key`・`lr_mult`が全runで同じこと、`plan_key`が`F.ADAPT_PLAN_KEY`、`lr_mult`が`MULT_OF[level]`と同じこと、`plan_version`が整数であること、`plan_path`が絶対pathであること。数えるrunのうち`plan_version`が最も大きいものの版を「Aの版」、その`plan_path`を「Aのファイル」とする（その版のrunが2本以上なら、`plan_path`が全部同じこと）。較正のrunの`plan_version`が、どれも整数でAの版より小さいこと。較正のrunの計画のファイルと`s3_plan_ref.json`は開かない。
  4. 計画のファイル（改め2）：数えるrunの`plan_path`のファイルを、違うpathごとに1回ずつ開く。どれも絶対pathで開けて、JSONとして読め、`plan_key`の鍵があり、その値が文字列であること。数えるrunのそれぞれについて、そのrun自身の`plan_path`のファイルの今のSHA-256が、そのrunの`<sweep_out>/s3_plan_ref.json`の`plan_sha256`と同じで、`s3_plan_ref.json`の`plan_path`・`plan_key`がledgerと同じこと（runごとにファイルが違ってよい）。各ファイルの`plan_key`の値の文字列が、数えるrunのすべてで同じこと（文字列のちょうどの一致。数として比べない）。値と計画のファイルのSHA-256は、照らすためにだけ記憶に置き、画面にも記録にも出さない。画面には水準ごとに、`adapt_up`のrunの数、外した較正のrunの数、数えるrunの数、`s3_plan_ref.json`と同じ・違うrunの数、開いた計画のファイルの数、`plan_key`の値が同じか違うか（`same`か`differ`だけ。どのrunが違うかも出さない）、Aの版の番号を出す。どれかが違えば終了コード1で止まり、ユーザーに聞く（R2-S2）。
  5. 画面に、水準ごとのT・Tの決め方・倍率・Aのファイルの`plan_path`・`plan_key`・Aの版・数えるrunの数・外した較正のrunの数・確かめの合否を出し、`yes`で`R/inputs/figc_inputs.json`（新しいファイル）を書く。
- `figc_inputs.json`（`schema` `"figc-inputs/1"`）：`made_utc`、道具のcommitとSHA-256、`levels`（水準ごとに`tokens`・`tokens_rule`・`mult`・`plan_path`〔Aのファイル〕・`plan_key`・`plan_version`〔Aの版、改め2〕・`n_runs_compared`〔数えるrunの数〕・`n_calibration_runs_excluded`〔外した較正のrunの数、改め2〕・`n_plan_files`〔開いた計画のファイルの数、改め2〕）、`s3_out_summary_sha256`、`canon_file`とそのSHA-256、比べたledgerの`run_id`の一覧（`runs_compared`、数えるrunだけ）と外した較正のrunの`run_id`の一覧（`calibration_runs_excluded`、改め2）。θ・計画のファイルのSHA-256・`ln_T_star`・`sigma_a`を書かない。`schema`は`"figc-inputs/1"`のまま（改め1までの形のファイルは書かれていない。以後の命令が読む欄は変わらない）。
- 以後の命令は、Tと計画を`figc_inputs.json`からだけ読む。

## 5. `stage`（D3）
### 5-1. 引数と手順
- 引数：`--root R --ledger-dir L --mybalance-file M --balance X [--plan2-su 0]`。
- 1回だけ（`figc_stage.json`があれば終了コード2）。Figure Cのjob（`exp03-todo14-`で始まる名前）が、squeueか、`figc_inputs.json`の`made_utc`から後のsacctにあれば終了コード2（Figure Cのjobを1本も出す前）。
- 残り：`M`の中に、1節の形の`cis261753-ai`の行がちょうど1つあり、そのSU Balanceの数が`X`と同じこと（2つの出どころの照らし）。違えば終了コード2。
- 確かめの式（段ごと）：使った量＋走っている・待っているjobの上限＋計画したrunの上限の合計＋走らせ直しの分＋予備20＋案2の分≦X。
  - 使った量：Figure Cのjobのsacctの経過×GPU（最初は0）。
  - 走っている・待っているjob：squeue（`-u $USER`）のすべてのjobの`TimeLimit`×GPU。
  - 案2の分：`--plan2-su`（既定0。ユーザーは「Figure Cの間にAnvilを使わない」と答えた。D3）。
- 段0→1→2→3→4-1→…→4-6の順に確かめ、最初に通った段に決める。どれも通らなければ`a_first`。
### 5-2. 最悪の上限（D3の3・4）
- 1本の上限は、spec 16-3の6節の式による`limit_s`（秒）。GPU時間＝`limit_s`÷3600。
- 水準ごとに、S_Aの範囲[L, U]＝[ceil(T÷(1.23×524,288)), floor(T÷131,072)]（1.23は分数）。
- seedごとに別のS_Aを許し、合計が最大になる値を取る：
  - Aの上限はS_Aに依らない。
  - 主のseedの相手：S＝S_A(s)で、`q`・`bbar`・`ramp`・`replay`、`x1`（S≦18,050のときだけ）、「大」。「大」のbatchは主の3 seedのS_Aの最大M2で決まる：`big4`（M2≦4,450）・`big2`（4,450＜M2≦9,025）・なし（M2＞9,025）。3つの分け方それぞれで、3 seedの合計の最大を取り（分け方の条件を満たすS_Aの組の中で）、その最大を使う。
  - 足すseed・ずらしのseed：その段の相手（`bbar`、段1以下と段0のずらしは`replay`も）の合計の最大。
  - 最大は、範囲のすべての整数のS_Aで数えて求める（`bbar`の短い確かめの時間はS_Aで変わるので、端だけを見ない）。
- 走らせ直しの分：その段の計画にあるrunの種類のうち、許したS_Aの範囲（`x1`はS≦18,050、`big4`はS≦4,450、`big2`はS≦9,025）で`limit_s`がいちばん大きいjob 1本。
### 5-3. 書くもの
- 画面：段ごとの合計・走らせ直しの分・式の各項・判定、決めた段、取り置き。
- `yes`で`R/inputs/figc_stage.json`（`schema` `"figc-stage/1"`）：`made_utc`、道具のcommitとSHA-256、`stage`（`"0"`〜`"3"`、`"4-1"`〜`"4-6"`、`"a_first"`）、計画したrunの`unit`（rerun 0の形。ずらしのkは`next`と同じ計算。8-4）の一覧、各runの最悪の`limit_s`、段ごとの式の各項と合計と判定、`balance`（X）、`mybalance_file`とそのSHA-256、`figc_inputs.json`のSHA-256、`reservation_s`（取り置き＝決めた段の計画したrunの上限の合計＋走らせ直しの分。Figure Cの費用の上限R）、`B0`（＝X）、使った量・走っている待っているjobの上限（その時点）、`plan2_su`、見えたsacctの`User`の一覧。
### 5-4. 参考の値（期待する値。`16-4_reference_values_2026-12-06.md`の2節）
- R1（2水準ともT＝2,621,440,000）：段0 354.00、段1 274.50、段2 249.00、段3 195.00、段4-1 181.50、4-2 151.50、4-3 105.00、4-4 79.50、4-5 54.00、4-6 28.50（GPU時間）。走らせ直しの分は段0〜4-2で9.25、4-3〜4-6で4.75。
- R2（0.929はT＝1,703,936,000、0.975はT＝5,439,488,000）：段0 428.25、段1 324.75、段2 291.75、段3 221.25、段4-1 207.75、4-2 177.75、4-3 136.50、4-4 103.50、4-5 70.50、4-6 37.50。走らせ直しの分は段0〜4-2で9.25、4-3〜4-6で9.00。
- D3の表（両水準が同じT）：T＝1,703,936,000で段0〜3が285.0・228.0・210.0・171.0、3,407,872,000で415.5・316.5・285.0・217.5、5,439,488,000で571.5・421.5・373.5・271.5、走らせ直しの分はどれも9.25。
- テストでは、使った量0・走っているjob 0・案2 0・予備20として、Xを「ある段の合計＋走らせ直し＋20」ちょうどにするとその段に決まり、0.25少なくすると次の段に決まることを確かめる（R1の段0・段1の境、R2の段3・段4-1の境）。

## 6. 計画したrunの状態（D8・D9）
### 6-1. 試み
- 計画したrunの試み：`R/jobs/`のjobファイルのうち、`run`から作った鍵（`big2`・`big4`は`big`）がそのrunのもの。`rerun`の順に並べる。
- 試みごとに：jobファイル、投入の記録の行（`submitted`か`recovered`。11節）、`cancelled`の行、`no_ledger`の行、ledger（`names(run, rerun, job_id)["run_id"]`の`L/<run_id>.json`）、`figc_holds.jsonl`の行。
### 6-2. 分け方（`plan-status`と`next`が使う）
| 分け | 条件 |
|---|---|
| `finished` | 最新の試みのledgerが`complete`で無効の印がない。または`diverged`で無効の印がなく、そのrunの`release`の行が`genuine_divergence`（10-4、E8） |
| `not_run` | `figc_not_run.jsonl`にある（外したrunを含む） |
| `failed_final` | `failure_class`が`infrastructure`（ledgerの印か`no_ledger`の行）で無効でない試みが2つある（todo14.md 9節。Aも相手も） |
| 待ち（理由つき） | ほかのすべて。理由：`not_submitted`、`waiting_a`（Aがまだ`finished`でない）、`waiting_big`（「大」の決めがまだ）、`queued`・`running`（squeue）、`no_ledger`（jobがsqueueになく、ledgerもない）、`needs_mark`（`failed`・`stopped_cap`で印がない）、`rerun_ready`（10-1の候補）、`hold`（そのcondが止まっている）、`diverged_unreleased`、`cancelled`（11-5） |
### 6-3. 「大」の決め（D8の1）
- 水準ごとに、主の3 seedのAが、どれも`finished`か`failed_final`か（`diverged`で`release`が`genuine_divergence`）になったら、決めてよい。
- M2＝`complete`のA（無効でない）のS_A（ledgerの`steps_done`）の最大。≦4,450なら`big4`、≦9,025なら`big2`、それより上か`complete`のAが1つもなければ`none`。
- `R/inputs/figc_big_mu<level>.json`（`schema` `"figc-big/1"`）：`level`、主の3 seedそれぞれの`state`（`complete`・`diverged`・`failed_final`）・`run_id`・S_A（`complete`だけ）、M2、`result`、`made_utc`。1回だけ書き、以後の「大」の3本はこのファイルの`result`だけで作る。
### 6-4. 走らせないrun（D8の2）
- `R/inputs/figc_not_run.jsonl`の行（`schema` `"figc-not-run/1"`）：`made_utc`、鍵（cond・level・seed・shift。「大」はcond `big`。E9）、`unit`（rerun 0の形）、`reason`、根拠（下）。
- 理由と根拠：`x1_over_kmax`（そのseedのAの`run_id`とS_A）、`big_none`（`figc_big_mu<level>.json`のSHA-256）、`a_diverged`（Aの`run_id`と`release`の行の時刻）、`a_failed_twice`（Aの2つの試みの`run_id`）、`partner_failed_twice`（その相手の2つの試みの`run_id`）、`removed_budget`（`figc_removed.jsonl`の行の時刻）。
- 同じ鍵の行が2つになるときは止まる。
### 6-5. `plan-status`（D8の3）
- 読むだけ。計画したrunごとに1行：`unit`、分け、待ちの理由、最新の試みの`run_id`・job id・状態、S_A（Aは`steps_done`）。まとめ：分けごとの本数。
- 計画したrunがすべて`finished`・`not_run`・`failed_final`のどれかなら、最後の行に`ALL PLANNED RUNS ARE DONE`と出す（todo14.md 10節・14節の開く門）。そうでなければ`NOT DONE: <待ちの本数>`。
### 6-6. `settle`
- `next`が見つけた「決めてよいこと」（6-3の「大」の決め、6-4の`x1_over_kmax`・`big_none`・`a_diverged`・`a_failed_twice`・`partner_failed_twice`の行）をすべて出し、1回の`yes`で書く。何もなければ何も書かずに終了コード0。

## 7. `next`（D5）
- 読むだけ（何も書かない）。読むもの：`figc_inputs.json`、`figc_stage.json`、`R/inputs/`の記録、`R/jobs/`、ledger、squeue、sacct。lossを読まない。
- 出すもの：(1) 出せるjobの一覧（新しいrunと走らせ直し。順は下）、(2) `settle`で決めてよいこと、(3) 待ちのrunと理由、(4) 止まっているcondと、その元のrun。
- 新しいrun（試みがない）を出せる条件：計画したrunで、`not_run`でなく、そのcondが止まっていない（10-3）。さらに：
  - `adapt`：ほかの条件はない（始めから出せる）。
  - 相手：同じ水準・seed・shiftのAが`finished`で`complete`（無効でない）。`x1`はそのS_A≦18,050（でなければ`settle`の`x1_over_kmax`）。`big`は`figc_big_mu<level>.json`があり、`result`が`big4`か`big2`（`none`なら`settle`の`big_none`）。
  - Aが`diverged`（`release`が`genuine_divergence`）か`failed_final`のseedの相手は出さない（`settle`の`a_diverged`・`a_failed_twice`）。
- 走らせ直し：10-1の候補。
- 一覧の順（E1）：
  1. `adapt`：seedの組（主→足す→ずらし）→水準（0929→0975）→seedの小さい順。
  2. 相手：condの順`bbar`→`replay`→`ramp`→`big`（`big2`・`big4`）→`x1`→`q`、その中は水準（0929→0975）→seedの小さい順。
  3. 走らせ直しは、そのrunの鍵の位置に置く（`rerun`の番号と理由を付ける）。
- 参考の値（期待する値。参考の値の4節）：N1（段1、何も出していない）は12本のAが、`adapt-mu0929-s211`・`s307`・`s419`、`adapt-mu0975-s211`・`s307`・`s419`、`adapt-mu0929-s503`・`s607`・`s701`、`adapt-mu0975-s503`・`s607`・`s701`の順。N2（段0、18本のAをすべて出し、0.929のs211〔S_A 6,000〕・s307〔4,400〕・s419〔4,450〕・s503〔7,000〕と0.975のs211〔19,000〕が`complete`、`figc_big_mu0929.json`が`big2`）は、`bbar`5本（0929のs211・s307・s419・s503、0975のs211）→`replay`5本（同じ）→`ramp`4本（0929の主の3本、0975のs211）→`big2`3本（0929の主）→`x1`3本（0929の主）→`q`4本（0929の主の3本、0975のs211）の24本で、`settle`に`x1`の0975・s211（`x1_over_kmax`）。

## 8. jobファイルの中身（D6・D7）
### 8-1. `run`（spec 16-1のrun file。`purpose` `production`、`run_id`・`run_dir`・`check`はnull）
| cond | `steps` | `batch_tokens` | `plan_path`・`plan_key` | `replay_points` | `start_shard` |
|---|---|---|---|---|---|
| `adapt` | null | null | `figc_inputs.json`の水準の`plan_path`・`plan_key`（`theta_muonh_up`） | null | 主・足すseedは0、ずらしのseedはk_j |
| `ramp` | S_A | null | 8-3の計画のファイル、`t0` | null | 0 |
| `bbar` | S_A | null | null | null | Aと同じ |
| `replay` | S_A | null | null | 8-2 | Aと同じ |
| `q`・`x1`・`big2`・`big4` | S_A | 131,072・524,288・1,048,576・2,097,152 | null | null | 0 |
- どのcondでも：`schema` `figc-run/1`、`cond`、`level`、`mult`（`figc_inputs.json`の水準の倍率）、`seed`、`tokens`（`figc_inputs.json`の水準のT）。
- S_A：同じ水準・seed・shiftのAで、ledgerが`complete`（無効でない）の試みがちょうど1つ（2つ以上なら終了コード1で止めて聞く）。その`steps_done`が、ledgerの`job_dir`の`run/sweep/s3_steps.jsonl`の行の数と同じこと、Aのledgerの`tokens`が今の`figc_inputs.json`のTと同じこと（違えば止まる）。
### 8-2. 再生の点の列
- 上の`s3_steps.jsonl`の行から`F.replay_points(rows)`で作り、`F.replay_check(points, T, S_A)`が通ること（違えば止まる）。
### 8-3. 単純な増加のt0と計画のファイル（D7）
- c(m)：t0の文字列`f"{m // 10**6}.{m % 10**6:06d}"`で、1節の写しの規則（`S3.simple_schedule`・`S3.simple_next`を呼ぶ）でstepを進め、readがTになるまでのstep数。
- 二分探索で、c(m)≧S_Aの最小のm（m＝0〜999,999）と、その1つ前のmを見る。S_Aに最も近いstep数をc*とする（差が同じなら少ない方。c(999,999)＜S_Aならc*＝c(999,999)）。t0は、c(m)＝c*となる最小のm。
- 確かめ：選んだmでc＝c*、1つ前のm（m＞0のとき）でc＜c*。違えば止まる（c(m)がmについて減らないという前提が崩れた）。
- 計画のファイル：`R/plans/ramp_mu<level>_s<seed>.json`（`ramp`は主のseedだけ）、中身は`{"t0": "<小数6桁>"}`だけ。rerun 0のときに新しいファイルとして書く。rerun 0でファイルがすでにあるとき（前の投入で計画のファイルを書いた後に`job-check`か`sbatch`で落ち、jobファイルを`record-orphan`で移した場合）は、中身が今解いたt0とちょうど同じならそのファイルを使い（書き直さない）、違えば止まる（改め1）。走らせ直しでは同じファイルを使い（中身がt0と同じことを確かめる）、解き直さない。
- jobファイルの`submission`と画面：t0、c*、S_A、c*−S_A。
- 参考の値（T＝2,621,440,000）：S_A 9,000→t0 `"0.272451"`・c* 9,000、13,690→`"0.516001"`・13,701、10,028（差が同じ）→`"0.323901"`・9,965、3,800→`"0.000000"`・3,890。
### 8-4. ずらしのk
- n_T＝`F.shard_count(T, sorted(Path(D).glob("fineweb_train_*.bin")))`（`--data`のshardのヘッダだけ）。k_j＝`F.shift_k(j, n_T)`（seed 809・907・1009がj＝1・2・3）。
- `F.start_shard_check(T, k)`を、`data/fineweb10B`が`--data`へのsymlinkである一時フォルダを今のフォルダにして呼ぶ（違えば止まる）。一時フォルダは最後に消す。
### 8-5. `submission`（16-4が決める欄。E12）
- どのjobでも：`commit`（HEAD、40桁）、`made_utc`、`submit_tool_sha256`、`inputs_sha256`（`figc_inputs.json`）、`stage_sha256`（`figc_stage.json`）、`budget`（9-1の2つの確かめの各項・合計・判定）、`list_id`。
- 相手：`a_run_id`、`a_s3_steps_sha256`、`S_A`。`bbar`・`replay`：`bbar_values(T, S_A)`の`b_lo`・`b_hi`・`n_hi`・`bbar_int`。
- ずらし：`shift_j`、`n_T`、`k`。
- 「大」：`big_file_sha256`、`big_result`、`big_m2`。
- `ramp`：`t0`、`c_star`、`c_star_minus_S_A`。
- 走らせ直し：`fix_note`と`fix_commit`（`our_setting`のとき。10-2）。
- 計画のファイルのSHA-256は書かない（spec 16-3の3節）。
### 8-6. 確かめ
- 書いた後、16-3の`job-check`（`--job-name`と`--limit-s`つき）を通す。通らなければ`sbatch`しない（11-3）。

## 9. 予算の確かめ（D4）
### 9-1. 出すたび（1本ごと）
- 基準：`figc_stage.json`の`B0`と`reservation_s`（R）。`mybalance`は読まない。
- 量（E5）：
  - 使った量（全体）：`figc_stage.json`の時刻から後のsacct（3-5）のうち、今のsqueueにないjobの経過×GPU。Figure Cの使った量は、そのうち名前が`exp03-todo14-`で始まるもの。
  - 走っている・待っているjob：squeueのすべてのjobの`TimeLimit`×GPU。Figure Cの分は名前で選ぶ。
  - このjob：jobファイルの`limit_s`。
  - まだ出していないrun（このjobを除く）：計画したrunのうち、試みがなく、`not_run`でないもの。AのS_Aは、Aが`finished`・`complete`ならledgerの値、ほかは5-2の最悪。「大」は、`figc_big_mu<level>.json`があればその`result`、なければ、主の3 seedのうち`complete`のAは実際のS_A・ほかは範囲で、5-2の分け方の最大。
  - 走らせ直しの分（E11）：まだ`finished`・`not_run`・`failed_final`でない計画したrunの上限（出したものはjobファイルの`limit_s`、出していないものは上と同じ取り方）の最大。
- 確かめ1：Figure Cの使った量＋Figure Cの走っている・待っているjob＋このjob≦R。通らなければ止め（`stopped`の`budget_r`）、ユーザーに聞く。自動で外さない。
- 確かめ2：使った量（全体）＋走っている・待っているjob（全体）＋このjob＋まだ出していないrun＋走らせ直しの分＋予備20＋案2の分≦B0。通らなければ止める（`stopped`の`budget_b0`）。
### 9-2. 画面と記録
- 2つの確かめの各項・合計・判定を画面に出し、`submitted`の行とjobファイルの`submission.budget`に書く。
### 9-3. `remove`（D4の5）
- 確かめ2が通らないとき、次に出すjob（`next`の一覧の最初）で確かめ2が通るまで、まだ出していないrunだけを、次の順に1かたまりずつ外す案を作る：(1) ずらしの組（`adapt`・`bbar`・`replay`×3 seed×2水準）、(2) 足すseedの`replay`、(3) 足すseedの`adapt`・`bbar`、(4) 主のseedの`q`→`x1`→`big`→`ramp`→`replay`→`bbar`（condごとに2水準・3 seed）。かたまりの中で、すでに出したrunは外さない。
- 案を出し、`yes`で`figc_removed.jsonl`に1かたまり1行（`made_utc`、`block`、外した鍵の一覧、その時点の確かめ2の各項）を書き、同じ`yes`で外したrunを`figc_not_run.jsonl`に`removed_budget`で書く。外すことは値に依らない（lossは閉じている）。

## 10. 走らせ直しと止め（D9）
### 10-1. 走らせ直しの候補
- 計画したrunの最新の試みが、(a) `failed`か`stopped_cap`で`failure_class`の印がある、(b) 無効の印がある（状態によらない）、(c) `cancelled`の行があり、ledgerがない（E7）、(d) `no_ledger`の行がある（11-5、E14）、のどれかのときだけ。印のない`complete`・`diverged`は走らせ直さない。
- 候補でも、そのcondが止まっていれば出さない。
### 10-2. `retry_reason`と回数
- `retry_reason`は道具が決める：(a)は`failure_class`、(b)と(c)は`our_setting`、(d)は`no_ledger`の行の`failure_class`。
- 番号とつながり：新しい`rerun`＝最新＋1、`retry_of`＝最新の試みの`run_id`。番号の飛び、同じ番号のjobファイルが2つ、`retry_of`のつながりの切れ、出したのに最新の試みの行がない、のどれかで終了コード2。
- 基盤の回数：`failure_class`が`infrastructure`（ledgerか`no_ledger`の行）で無効でない試みの数。1なら`infrastructure`の走らせ直しを出せる。2なら出さず、`failed_final`（6-2）。`our_setting`は数えない。
- `our_setting`の走らせ直しには`submit --fix-note TEXT`が要る（短い文。lossの値を書かない）。前の試みと同じcommitなら画面にそう出す（止めない）。
- 中身：走らせ直しのjobファイルの`run`は、道具が作り直し、前の試みの`run`とすべての欄で同じであること（違えば止まる）。`time`は今の式で計算し直し、前と違えば両方を出す。`ramp`は同じ計画のファイル。
### 10-3. condの止め（CLAUDE.md 8節）
- あるcondのrunの最新の試みが`diverged`、または`failure_reason`が`short_check_mismatch`・`mismatch`・`steps_differ`・`record_mismatch`なら、そのcond（両水準）の新しいrunと走らせ直しを出さない。止めを解くのは、そのrunの`release`の行だけ。
### 10-4. `release --run-id RID --finding F --note TEXT [--fix-commit C]`
- 許す組：
  - `diverged`のrun：`genuine_divergence`か`implementation_error`。
  - ほかの4つの理由のrun：`implementation_error`か`infrastructure`（`infrastructure`は、そのrunに`run-mark --failure-class infrastructure`が付いていること）。
  - `implementation_error`は`--fix-commit`（40桁）が要る。
- `yes`で`figc_holds.jsonl`に1行（`made_utc`、`run_id`、`cond`、止めた理由、`finding`、`note`、`fix_commit`）。同じ`run_id`の2回目は終了コード2。
- 後の扱い：`genuine_divergence`のAは、`settle`がその相手に`a_diverged`を書く。`genuine_divergence`の相手は結果に残す。`implementation_error`では、影響するrunをユーザーが決め、`run-mark --invalid`を付ける（道具は決めない）。印のあるrunは10-1の(b)の候補になる。

## 11. `submit`と投入の記録（D5・D10）
### 11-1. 拒む（`DRY_RUN`でも。終了コード2、何も書かない）
- 包みから起動していない（環境変数`FIGC_SUBMIT_WRAPPER_SHA256`が、repoの`todo14_anvil_submit.sh`のSHA-256と違う。E15）。
- `figc_inputs.json`・`figc_stage.json`がない、形が違う。
- 投入の記録の行が読めない・`schema`が違う。
- Slurm（squeueと、`figc_stage.json`の時刻から後のsacct）に、`exp03-todo14-`で始まるjobで、`submitted`・`recovered`の行にないものがある（11-5の`record-recover`で直す）。
- `R/jobs/`に、`submitted`・`recovered`の行がなく、`jobs_unused/`へも移していないjobファイルがある（11-5の`record-orphan`で直す）。
### 11-2. 一覧と`yes`
- `next`と同じ一覧を作る。`--limit N`なら最初のN本だけを出す（E3）。
- 画面：HEAD、段・R・B0、一覧（jobごとに、`unit`・job名・cond・水準・seed・shift、走らせ直しなら番号と`retry_reason`、見てよい値〔batch・S_A・b̄_int・t0・k〕、`--time`、上限のGPU時間）、一覧を全部出したときの9-1の2つの確かめ、一覧に出なかった計画のrunと理由、`settle`で決めてよいこと。
- `yes`を求める。答えによらず`listed`の行を書く（`list_id`、出した一覧の`unit`、`--limit`で外したもの〔理由`limit`〕、一覧に出なかったrunと理由、答え）。
- `yes`の後、squeue・ledger・記録を読み直して一覧を作り直す。答えの前と違えば、何も出さずに`stopped`（`changed`）を書いて終了コード1。
### 11-3. 1本ごと
1. 9-1の2つの確かめ（squeueは毎回読み直す）。通らなければ`stopped`（`budget_r`・`budget_b0`）。jobファイルは書かない。
2. `ramp`でrerun 0なら計画のファイルを書く（8-3。すでにあり中身が同じなら使う。改め1）。jobファイルを`O_EXCL`で書く。
3. `job-check`（8-6）。通らなければ`stopped`（`job_check`）。
4. 包みの根（clone）を今のフォルダにして`sbatch --parsable --job-name=<job名> --time=<H:MM:SS> --comment="<HEAD> figc <unit>" --export=ALL,FIGC_JOB_FILE=<絶対path>,FIGC_JOB_SHA256=<SHA-256>,SUBMIT_COMMIT=<HEAD> experiments/exp03_track3_baseline/todo14_anvil_run.sbatch`。partition・account・GPU・CPUはjobのscriptの`#SBATCH`の行のまま（ここでは渡さない）。終了コードが0でない、またはjob idが読めなければ`stopped`（`sbatch_failed`、標準エラーの最後の10行）。
5. `submitted`の行を書く。
- 3か4で止まったとき、書いたjobファイルは残る（次の`submit`は11-1で拒み、`record-orphan`で移す）。
- 終了コード：一覧をすべて出したら0、途中で止まったら1。
### 11-4. 行の形（`R/inputs/figc_submissions.jsonl`、`schema` `"figc-submission/1"`）
- どの行も：`kind`、`time_utc`・`time_est`、`head`、`submit_tool_sha256`、`list_id`（`submit`以外はnull）。
- `listed`：11-2。
- `submitted`：`unit`、job名、job id、jobファイルのpathとSHA-256、`rerun`・`retry_of`・`retry_reason`、`fix_note`・`fix_commit`、`time_limit`、`budget`、`sbatch_args`。
- `stopped`：`unit`、`reason`（`budget_r`・`budget_b0`・`job_check`・`sbatch_failed`・`changed`）、詳細、出さなかった残りの`unit`。
- `cancelled`・`recovered`・`orphan`・`no_ledger`：11-5。
### 11-5. 記録を直す命令（どれも`yes`の後で1行書く）
- `record-cancel --job-id J`：`submitted`・`recovered`の行にあるjobで、squeueにないこと。`cancelled`の行（job id、`unit`、sacctの`State`・`Start`）。
- `record-recover --job-id J`：Slurmにあって記録にないjob。sacctの`Comment`（`<HEAD> figc <unit>`）とjob名から`unit`を取り、`R/jobs/<unit>.json`のSHA-256を求め、`recovered`の行（`submitted`と同じ欄、`budget`はnull）を書く。jobファイルがない・`Comment`が読めなければ終了コード2。sacctの命令は`sacct -X -P -n -j J --format=JobID,JobName%100,Comment%200,State`。
- `record-orphan --unit U`：`R/jobs/<U>.json`に記録の行がなく、そのjob名のjobがsqueueにも、`figc_stage.json`の時刻から後のsacctにもないこと。jobファイルを`R/jobs_unused/<U>_<UTC>.json`へ移し（消さない。`os.rename`、同じファイルシステム）、`orphan`の行（元と先のpath、SHA-256）を書く。
- `record-noledger --job-id J --failure-class infrastructure|our_setting --note TEXT`（E14）：`submitted`・`recovered`の行にあるjobで、squeueになく、ledgerがない（job が`run-start`の前に止まった）こと。`no_ledger`の行（job id、`unit`、sacctの`State`・`ExitCode`、`failure_class`、`note`）。これがその試みの印になる（10-1の(d)）。sacctの命令は`sacct -X -P -n -j J --format=JobID,JobName%100,State,ExitCode`（改め1）。
### 11-6. `DRY_RUN`（`submit --dry-run`。包みが`DRY_RUN=1`のときに付ける）
- 11-1の拒みと11-2の画面まで行い、`yes`を求めない。
- 一覧のすべてのjobファイル（`ramp`の計画のファイルを含む）を一時フォルダ（`tempfile.mkdtemp`）に書いて`job-check`を通し、最初のjobについて`DRY_RUN=1 bash experiments/exp03_track3_baseline/todo14_anvil_run.sbatch`を、そのjobファイルの`FIGC_JOB_FILE`・`FIGC_JOB_SHA256`・`SUBMIT_COMMIT`で走らせ、出力をそのまま出す。`sbatch`のコマンドを出す。
- 記録・`jobs/`・`jobs_unused/`・`plans/`・`inputs/`に何も書かない。一時フォルダは最後に消す。

## 12. 包み（`experiments/exp03_track3_baseline/todo14_anvil_submit.sh`、D1・D10）
- 呼び方：Anvilのログインnodeで、`~/soap-cbs-figc`の根から`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh <命令> [引数]`。命令は3-2のどれでも。`DRY_RUN=1`は`submit`とだけ使える（ほかの命令では拒む）。ユーザーの引数に`--now`・`--now=…`・`--dry-run`・`--dry-run=…`があれば拒む（`--now`は試験用で、記録に偽の時刻が入るため。`--dry-run`は`DRY_RUN=1`で渡す。改め1）。
- 拒む（何もせずに終了コード2）：
  1. `scontrol show config`の`ClusterName`が`anvil`でない。
  2. 今のフォルダが`$HOME/soap-cbs-figc`の根でない、`git status --porcelain`が空でない、`git merge-base --is-ancestor HEAD origin/main`が通らない。
  3. `PROJECT`が`/anvil/projects/x-cis261753`でない、`$PROJECT/envs/soap/bin/python`がない。
  4. 端末に拒む変数がある：`SWEEP_*`・`MUONH_*`・`PROBE_*`・`CMP_*`・`S3_*`・`DCHECK_*`・`FIGC_*`・`CUBLAS_WORKSPACE_CONFIG`・`TORCHINDUCTOR_*`・`TORCHDYNAMO_*`・`TORCH_COMPILE_*`・`TRITON_CACHE_DIR`・`PYTHONPATH`・`SUBMIT_COMMIT`・`WANDB_MODE`。
  5. jobのscriptの`--output`の置き場所（16-3の実装の`#SBATCH --output`の行から読む）のフォルダがない。
- 渡すpath：`--root "$PROJECT/runs/exp03/figc"`、`--ledger-dir "$PROJECT/ledger/runs"`、`--data "$PROJECT/data/track3/fineweb10B"`（`submit`・`next`・`stage`・`plan-status`・`settle`・`remove`）、`--canon experiments/exp03_track3_baseline/results/todo9_s3_canon_sha256.txt`（`inputs`）。ユーザーの引数はその後に足す。
- `FIGC_SUBMIT_WRAPPER_SHA256`に自分のSHA-256を入れて、`env -u PYTHONPATH "$PROJECT/envs/soap/bin/python" -B scripts/track3_figc_submit.py <命令> …`を走らせ、その終了コードで終わる。

## 13. Anvilでの手順（D11）
- 各段は、前の段の出力をチャットで照らして通ったら次へ進む。日時の門は置かない（CLAUDE.md 4.6）。Terminal 1＝Mac、Terminal 3＝Anvil（`ssh -i ~/.ssh/id_ed25519_anvil x-ihasegawa@anvil.rcac.purdue.edu`）。
0. 前提：16-3と16-4がmainにmergeされ、pushされている。
1. 使えることの確かめ（Terminal 3）：`date; scontrol show reservation; sinfo -p ai; squeue -u $USER; myquota`。期待：partition `ai`のnode（h000〜h020）を含む今の予約がない、`ai`が`up`で`idle`・`mix`・`alloc`のどれかのnodeがある、自分のjobがない、projectsのファイル数が80%未満。
2. clone（Terminal 3）：`git clone git@github-soapcbs:IsseiHasegawa/soap-cbs.git ~/soap-cbs-figc && cd ~/soap-cbs-figc && git rev-parse HEAD && git status --porcelain && sha256sum -c third_party/modded_nanogpt/SHA256SUMS | grep -vc ': OK$'`。期待：HEADが16-4のmergeのcommit、`git status`の出力なし、最後の数が0。jobの出力の置き場所（12節の5）を作る。直しが要るのにFigure Cのjobが走る・待つときは、pullせずに止めて諮る（待つ、待つjobを取り消す、新しいcloneの規則を改めで決める、のどれか）。
3. 入力（D2）：
   - Terminal 3：`mkdir -p $PROJECT/runs/exp03/figc/inputs && chmod 700 $PROJECT/runs/exp03/figc`。
   - Terminal 1：`shasum -a 256 ~/s3_tstar/20261201T170011Z/out/summary.json`（期待：`15d68711…c245`。2026-12-06 18:55 ESTに一致を確かめた。1節）、`scp -i ~/.ssh/id_ed25519_anvil ~/s3_tstar/20261201T170011Z/out/summary.json x-ihasegawa@anvil.rcac.purdue.edu:/anvil/projects/x-cis261753/runs/exp03/figc/inputs/s3_out_summary.json`。
   - Terminal 3：`chmod 600 $PROJECT/runs/exp03/figc/inputs/s3_out_summary.json && sha256sum $PROJECT/runs/exp03/figc/inputs/s3_out_summary.json`（期待：同じSHA-256）、`cd ~/soap-cbs-figc && bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh inputs`（画面を確かめて`yes`）。
   - 改め2：改め1までの`inputs`は、2026-12-06 23:08 ESTに4節の3で止まり、何も書かなかった（1節）。改め2がmainにmergeされpushされた後、Figure Cのjobがないことを確かめてから`~/soap-cbs-figc`で`git pull --ff-only`し、HEADが改め2のmergeのcommitであることを確かめて、`inputs`だけをもう一度走らせる（`s3_out_summary.json`は写し直さない）。期待（今の記録で）：水準ごとに、`adapt_up`のrun 3、外した較正のrun 1、数えるrun 2、`s3_plan_ref.json`と同じ2・違う0、計画のファイル2、`plan_key`の値`same`、Aの版3。
4. 段（D3、Terminal 3）：`F=$PROJECT/runs/exp03/figc/inputs/mybalance_$(date -u +%Y%m%dT%H%M%SZ).txt && mybalance > "$F" && cat "$F"`、`bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh stage --mybalance-file "$F" --balance <cis261753-aiのBalance>`。段・R・B0をチャットに貼り、照らしてから`yes`。
5. `DRY_RUN`（Terminal 3）：`DRY_RUN=1 bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh submit`。出力をすべてチャットに貼る。チャットのClaudeが照らす：拒みに当たらない、一覧の順が7節どおり、`job-check`とjobのscriptの`DRY_RUN`が通る、`sbatch`の引数、見えたsacctの`User`。
6. 最初の投入：`bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh submit --limit 4`。最初の4本は、0.929のs211・s307・s419と0.975のs211のA。
6-2. squeueの確かめ（改め1）：最初の4本のうち少なくとも1本が待ち（PENDING）のうちに、`bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh plan-status`を走らせ、終了コード0で、4本が`queued`か`running`と出ることを確かめる（道具が待ちのjobの`tres-alloc`を読めること）。拒まれたら、残りを出さずに止め、出力をチャットに貼る。
7. 残りのA：6-2が通り、最初に始まったjobの短い確かめが`pass`で本番が始まった（16-3の状態の道具で`phase production`）ら、`submit`で残りのAを出す。最初に終わったjobで、job dirのファイルの数（`find <job dir> | wc -l`）と、経過時間とe_runの比を記録する。ファイルの数から見て100万の上限に届きうるなら、止めて諮る。
8. 相手：Aが`complete`になるたびに、状態の道具→`next`→（`settle`）→`submit`。
9. 記録：その日のnotebookに、cloneのHEAD、`s3_out_summary.json`・`figc_inputs.json`・`figc_stage.json`・`mybalance`の保存のpathとSHA-256、`DRY_RUN`の照らしの結果、最初の4本のjob idを書く。段階3の値とTは書かない。

## 14. CPUのテスト（`tests/test_figc_submit.py`、D12）
- GPUを使わない。作り物のファイルと偽のコマンド（`sbatch`・`squeue`・`sacct`・`scontrol`・`mybalance`・`git`。`tests/test_figc_dcheck.py`と同じ作り方）を使う。作り物の段階3の記録・ledger・計画のファイル・Figure Cのledger・`s3_steps.jsonl`・shardのヘッダを作る。
1. 入力（4節）：正式な記録とSHA-256が違えば止まる。決めた欄だけを読み、Tが手で計算した例（`identified`、上限を超える、`next`などの状態、null）と同じ。段階3のAの計画の食い違い（数えるrunの`plan_key`・`lr_mult`、計画のファイルのSHA-256とそのrun自身の`s3_plan_ref.json`）で止まる。`yes`の後だけ書き、上書きしない。改め2：(a) 較正のrun（別のファイル・別の値）と、数えるrun 2本（別のファイルで、ほかの鍵だけが違い、`plan_key`の値の文字列が同じ）があるとき通り、Aのファイルが`plan_version`の最も大きいrunの`plan_path`で、`plan_version`・`n_runs_compared`・`n_calibration_runs_excluded`・`n_plan_files`・`runs_compared`・`calibration_runs_excluded`が正しい。(b) 数えるrunの`plan_key`の値の文字列が違えば止まる（数としては同じ`"0.5"`と`"0.50"`でも止まる）。(c) 数えるrunのファイルのSHA-256が、そのrun自身の`s3_plan_ref.json`と違えば止まる。(d) runがすべて較正のrunなら止まる。(e) 較正のrunの`plan_version`がAの版以上なら止まる。(f) Aの版のrunが2本で`plan_path`が違えば止まる。(g) `plan_version`が整数でない、`plan_key`の値が文字列でない、`calibration_run`がdictでない（または`path`・`sha256`がない）ときに止まる。(h) 較正のrunの計画のファイルと`s3_plan_ref.json`を開かない（開くファイルを集めて確かめる）。(i) わざと入れた誤り（較正のrunを外さない、値を照らさずファイルのSHA-256だけを照らす、Aの版に最も小さい`plan_version`を選ぶ）のそれぞれで、改め2のテストのどれかが落ちる（Claude Codeが入れて確かめ、元に戻して報告する）。
2. 段（5節）：5-4の参考の値（R1・R2・D3の表）と同じ合計・走らせ直しの分。5-4の境の確かめ。`mybalance`の行の読み方（正しい行、語の数・2語目・数の崩れ、行が2つ）、`--balance`の食い違い、Figure Cのjobがあるときの拒み、`a_first`。
3. 予算（9節）：確かめ1が落ちれば`budget_r`で止まり外さない。確かめ2が落ちれば`budget_b0`で止まり、`remove`が9-3の順で外す案を出し、`yes`で2つのファイルに書く。使った量は全体のjob（Figure C以外も）、squeueにあるjobを二重に数えない。`complete`のAは実際のS_A。「大」の決めがあればその`result`。
4. `next`（7節）：7節の参考の値（N1・N2）と同じ一覧と`settle`の項目。x1の境（18,050と18,051）、「大」の境（4,450・4,451・9,025・9,026、`complete`のAがない）、Aが`diverged`（`release`あり・なし）・`failed_final`のseed、出した・外した・走らせないrunを出さない。
5. jobファイル（8節）：8つのcondの`run`と`submission`。S_Aの出どころの食い違い（`complete`が2本、行の数、`tokens`）で止まる。再生の点の列と`replay_check`、ずらしのkと`start_shard_check`。どのcondも`job-check`を通る。
6. t0（8-3）：8-3の参考の値。小さな作り物のTで、すべてのmを数えた総当たりと二分探索が同じ答え。1つ前のmの確かめ。計画のファイルは新しいファイルだけ、走らせ直しでは同じファイル。
7. 状態（6節）：「大」のファイルは1回だけ。`not_run`の各理由と同じ鍵の2行で止まる。`plan-status`の分けと、計画したrunが1本でも待ちなら`ALL PLANNED RUNS ARE DONE`を出さないこと。
8. 走らせ直しと止め（10節）：候補(a)〜(d)、印のない`complete`・`diverged`を出さない、`retry_reason`の決め方、つながりの誤りで拒む、基盤の回数（1なら出す、2なら`failed_final`と`settle`の行）、`our_setting`に`--fix-note`が要る、`run`の食い違いで止まる、condの止め（発散と4つの理由）は止めたcondだけ、`release`の許す組と`--fix-commit`。
9. 記録と`yes`（11節）：行の種類と欄。`listed`は答えによらず書く。`stopped`の理由。予算で落ちればjobファイルを書かない。`job-check`・`sbatch`で落ちたらjobファイルが残り、次の`submit`が拒み、`record-orphan`がSlurmを確かめてから移す（消さない）。`record-recover`（`Comment`とSHA-256、jobファイルがなければ止まる）。記録にないSlurmのjobで拒む。`yes`は標準入力だけ。答えの後に状態が変われば`changed`。`--limit`。`DRY_RUN`は何も書かず、jobのscriptの`DRY_RUN`を走らせる。`record-cancel`・`record-noledger`（sacctの命令の引数）。`ramp`のrerun 0で計画のファイルがすでにあるとき、中身が同じなら使って先へ進み、違えば止まる（改め1）。
10. 包み（12節）：拒む1〜5のそれぞれで何もせずに止まる。`DRY_RUN=1`を`submit`以外で拒む。包みを通さない`submit`を道具が拒む。ユーザーの引数の`--now`・`--now=…`・`--dry-run`・`--dry-run=…`を拒む。道具が、pathの引数の2回目と、名前の省略を拒む（改め1）。
11. 閉じる：作り物の閉じるファイル・段階3の`summary.json`のほかの欄・`s3_plan_ref.json`・計画のファイルに目印の値（lossに3.14159265と2.71828182、偽の計画のSHA-256、偽のθ、`ln_T_star`と`sigma_a`の目印。改め2：数えるrunの2つのファイルの同じ偽のθ、較正のrunのファイルの別の偽のθ、ほかの鍵の偽の値）を入れる。画面・記録・jobファイル・`figc_inputs.json`・`figc_stage.json`のどこにも出ないこと。道具が開くファイルを集め（`open`と`Path.read_text`・`read_bytes`を包む）、開いてよいファイル（ledger、jobファイル、2節の記録、Aの`s3_steps.jsonl`、`s3_out_summary.json`、shardのヘッダ）と、`inputs`だけが開く`s3_plan_ref.json`・計画のファイルのほかを開かないこと。
12. 読み込み：投入の道具がtorchと`track3_sweep_common`を読み込まない（別のprocessで`sys.modules`を見る）。道具と包みに`wandb`の語がない。
- 既存のテスト（`tests/test_figc_launch.py`・`tests/test_figc_dcheck.py`・`tests/test_figc_ledger.py`・`tests/test_muonh_s3.py`・`tests/test_sweep37_adapt.py`・`tests/test_sweep37.py`）がすべて通ること。

## 15. 受け入れの条件と報告
- Claude Codeが報告し、チャットのClaudeが手順4で確かめる：
  1. 14節のテストの出力（件数・通った数・所要時間）と、既存のテストの出力。
  2. `git diff --stat main`：変わったのが0節の新しいファイル（spec・決めることの記録・参考の値を含む）だけ。spec 16-1〜16-3の道具のSHA-256が、16-3のmergeのcommitと同じ。
  3. specの節（2〜12節）ごとの、実装の場所（関数名か行）の表。
  4. 実装のときに決めた細部の一覧（specが決めていないこと）。
  5. 枝のcommitの一覧。pushは枝まで。mainへのmergeは、手順4の後の別の依頼で行う。
- 本物の環境での受け入れ：13節の5（Anvilでの`DRY_RUN`の照らし）が通るまで、最初の投入をしない。

## 16. 限界
- 時間の表はBridges-2のH100の値で、AnvilのH100の速さは【未確認】（13節の7で、最初に終わったjobで比べる）。
- `sacct -a`で同じaccountの他の人のjobが見えるかは【未確認】（見えなければ、確かめ2の使った量は自分のjobだけになる）。
- アカウント全体で年齢を積めるのが4本（MaxJobsAccruePA）であることは、2026-11-19のsprioからの【推論】。
- 最悪の上限は、短い確かめの時間を見込みの式で数える（spec 16-3の6節）。実際の短い確かめの時間は【未確認】。

## 17. このspecを書くときに決めたこと【決定】（2026-12-06 18:56 EST、specの承認とともにユーザーが承認）
- E1（D5の1と2の食い違い）：Aの順は、seedの組→水準→seed（D5の1。D11の最初の4本と同じ）。相手の順は、condの順→水準→seed（D5の2）。
- E2（D5の3とD10の5の順）：1本ごとの順はD10の5（予算→jobファイル→`job-check`→`sbatch`→記録）。予算で落ちたときにjobファイルを残さないため。
- E3（D11の6）：`submit --limit N`を足す。外したものは`listed`の行に理由`limit`で書く。
- E4（D4の5・D8の2の書き手）：命令`settle`（「大」の決めと走らせないrunの行を1回の`yes`で書く）と`remove`（予算で外すrunを書く）を作る。`next`は何も書かない。
- E5（D4の4の数え方）：使った量は、squeueにない（終わった）jobのsacctの経過だけを数え、squeueにあるjobは`TimeLimit`で数える（二重に数えない。spec 11-4c 7節の6と同じ）。
- E6（D3の5）：`a_first`のときは、Aだけを計画にする。Aがそろった後の段の決め直しは、このspecの外（specの改めで決める）。
- E7（取り消し）：ユーザーが取り消し、ledgerがない試みは、`our_setting`の走らせ直しの候補にする（`--fix-note`が要る。回数に数えない）。
- E8（D8の3とD9の8）：`diverged`のrunが「終わった」になるのは、`release`の`genuine_divergence`の後。`implementation_error`なら無効の印と走らせ直しで扱う。
- E9（D8の2）：「大」が`none`のときの`not_run`の行は、cond `big`で書く（batchが決まらないため）。
- E10（D4の4の「このaccountのjobすべて」）：`sacct -a -A cis261753-ai`で読む。見えた`User`の一覧を出す。
- E11（D4の4の走らせ直しの分）：まだ終わっていない計画したrunの上限の最大（出したものはjobファイルの`limit_s`）。
- E12（D6の6）：jobファイルの`submission`の欄を8-5のとおりに決める。計画のファイルのSHA-256は書かない（spec 16-3の3節）。
- E13（D12の1の11と D2の1）：開いてよいファイルの一覧に、`inputs`だけが開く`s3_plan_ref.json`と計画のファイルを足す（D2がSHA-256の照らしを決めているため）。値は出さない。改め2：開くのは数えるrunのものだけ（較正のrunのものは開かない）。
- E14（ledgerのない失敗）：jobが`run-start`の前に止まりledgerがないときのために、`record-noledger`（`failure_class`をユーザーが付ける）を足す。D9の(a)の印の代わりになる。
- E15（D1の「`sbatch`を呼ぶ唯一の入り口」）：道具の`submit`は、包みが入れる`FIGC_SUBMIT_WRAPPER_SHA256`が包みのSHA-256と同じときだけ動く。

## 18. このspecで決めないこと
- 値を開く手順、走らせた後の照らし合わせ、判定、図と表、W&Bへの送信（16-5）。
- `a_first`の後の段の決め直し（E6）。
- Figure Cのjobが待っている間に直しが要るときの、新しいcloneの規則（13節の2。起きたらspecの改めで決める）。

## 19. 改め
- 改め1（ユーザーの承認 2026-12-06 22:26 EST）：実装の確かめ（手順4）でチャットのClaudeが見つけたことと、Claude Codeの問い3つへの答え。
  1. pathと`--now`の上書き（3-2、12節、14節の10）：包みが渡すpathの後にユーザーの引数が続くので、同じ名前を書くと後の値が勝つ。argparseは名前の省略も受け付ける。試験用の`--now`をAnvilで付けると、記録に偽の時刻が入る。道具は名前の省略を受け付けず、pathの引数の2回目を拒む。包みは`--now`と`--dry-run`を拒む。
  2. `ramp`の計画のファイル（8-3、11-3の2、14節の9）：`ramp`のrerun 0で計画のファイルを書いた後に`job-check`か`sbatch`で落ちると、jobファイルは`record-orphan`で移せるが計画のファイルは残り、出し直すたびに止まって先へ進めない。中身が今解いたt0とちょうど同じなら、そのファイルを使う。
  3. `record-noledger`のsacct（11-5）：specに命令がなかったので、Claude Codeが決めた`sacct -X -P -n -j J --format=JobID,JobName%100,State,ExitCode`を書く。
  4. squeueの確かめ（13節の6-2）：道具は`squeue -O`の固定幅を切り出して読む。段階3の道具は、同じ`tres-alloc`の欄を、待ちのjobがある間もAnvilで読めた【推論：2026-11の段階3の投入の記録】。読めない形なら道具は何も書かずに止まる。最初の4本を出した後、待ちのjobがあるうちに`plan-status`で確かめてから、残りを出す。
- 改め2（ユーザーが2026-12-06 23:20 ESTに改め方を承認し、2026-12-06 23:24 ESTにこの文を承認した。事前登録todo14.md 改定1と同じ時点。Figure Cのrunを1本も出す前、θを誰も見ていない時点）：13節の3の`inputs`が、4節の3の「全runで`plan_path`が同じ」で止まった（1節の「改め2」の2項）。段階3の`adapt_up`のrunは、版1（較正のrun）・版2・版3の3つの計画のファイルを指し、`theta_muonh_up`の文字列は版2と版3で同じだった。
  1. 4節の3・4・5と`figc_inputs.json`の欄を、todo14.md 改定1のとおりにする：較正のrun（ledgerの`calibration_run`がnullでない）を外し、数えるrunについて、runごとに自分のファイルと`s3_plan_ref.json`を照らし、`plan_key`の値の文字列が全runで同じことを照らす。Aのファイルは、数えるrunのうち`plan_version`の最も大きいrunの`plan_path`。
  2. 14節の1にテスト(a)〜(i)を、11に目印を足す。E13に、較正のrunのファイルを開かないことを足す。
  3. 13節の3に、pullと`inputs`の再実行と期待する画面を足す。
  4. 変えないもの：`inputs`のほかの手順（T・正本の照らし）、ほかの命令、jobファイル、`figc_inputs.json`の`schema`と、以後の命令が読む欄。
  5. 理由・選ばなかった道：todo14.md 改定1。
