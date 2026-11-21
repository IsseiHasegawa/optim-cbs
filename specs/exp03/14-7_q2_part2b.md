# spec 14-7（2部b）：Q2の本番 ― 最後の選び、保存点の運び、driverの3-9の分かれ道、本番の投入

- 版：2部bの改訂0（2026-11-21、比較実験のチャットのClaude）。
- 決めの記録と独立レビュー：`specs/exp03/14-7_q2_part2b_decisions.md`（このspecと同じcommitに入れる。元は`~/Downloads/todo12_s32s33/spec14-7_part2b_aggregate_decisions_draft_2026-11-20.md`。claude.aiのprojectのdocの数が上限のため）。その7節が2節より優先し、このspecは7節に合わせてある。
- 上位の文書：todo12.mdの改定12（Q2の事前登録）・改定13、spec 14-7の1部（改訂1）と2部a（改訂1）。このspecとそれらが食い違えば、改定12・13、1部、2部aの順に優先する。食い違いを見つけたら、実装を止めて報告する。
- 1部の改訂2：driverの3-9（1部の3-9）を6節のとおり変える。
- 1部の追加（`aggregate`・`upload`）は別のspec（改定14の承認の後に書く）で行う。このspecでは作らない。ただし、8-3の`measurement_sequence`と8-5の`settled`・`closed`の行は、`aggregate`も使う。

## 0. 範囲と、変えないもの
- 変えるファイル：
  1. `scripts/track3_cmp_q2.py`：命令`select --final`（2節）、`stage-transfer`（3節）、`localize`（4節）、`submit-plan`・`submit-log`（8節）と、関数`final_chain`（5節）・`measurement_sequence`（8-3）を足す。既存の命令（`select`〔`--final`なし〕・`check-groups`・`status`・`check-report`）の動きは変えない。
  2. `scripts/track3_cmp_q2_probe.py`（driver）：6節の2か所だけ。
  3. `experiments/exp03_track3_baseline/todo12_q2_job.sbatch`：mode `run`・`check3`（7節）。
  4. `experiments/exp03_track3_baseline/todo12_q2_submit.sh`：mode `check3`・`run`（8節）。
  5. README：足した命令とmodeの行を足すだけ。
- 新しいファイル：`tests/test_q2_part2b.py`、このspec（`specs/exp03/14-7_q2_part2b.md`）、決めの記録（`specs/exp03/14-7_q2_part2b_decisions.md`）。
- 変えないもの：
  - driverの測る経路（`read_save`、`measure_point`、`probe_data`の読み方、点の記録の欄、画面の行）。6節の2か所のほかは変えない。
  - spec 14-6の0節の凍結するファイルと13節の3つのJSON（`1ad7d1f`）、27のファイル（`c3e6025`）、4つのファイル（`53afcca`）
  - 共有のコード（`scripts/track3_cbs_probe.py`、`scripts/track3_cbs_estimators.py`、`scripts/track3_muonh_composite.py`）
  - CLAUDE.md、todo12.md、1部と2部aのspec、14-8の道具（`scripts/track3_cmp_t12s33_fit.py`。関数を読み込んで使うのはよい）
  - 既存のテスト：10-2節で許すものだけ変えてよい。

## 1. 置き場所
| 何 | どこ | 書くもの |
|---|---|---|
| 最後の選び | Anvil `$PROJECT/q2/select/_final.json` | `select --final` |
| 運ぶもの | Anvil `$PROJECT/q2_transfer/`（`select/`、`checkpoints/<run_id>/`、`manifest.json`、止まったときは`folders.txt`） | `stage-transfer` |
| 受け取ったもの | DeltaAI `$PROJECT/q2_transfer/`（同じ形） | Globus（ユーザー） |
| 読み替えた中身 | DeltaAI `$PROJECT/q2/select/<組>.json`と`_final.json` | `localize` |
| 投入の記録 | 投入したクラスタの`$PROJECT/q2/submit_log.jsonl` | `submit-log` |
| 戻した記録 | Anvil `$PROJECT/q2_deltaai/q2/`と`$PROJECT/q2_deltaai/ledger/runs_q2/` | Globus（ユーザー） |
- 書く命令は、すでにあるファイルを上書きしない（今の`write_new`と同じ排他的な作り方。hard linkも排他的）。`submit_log.jsonl`だけは1行ずつ足す。
- `q2_transfer`を`q2/`の外に置く理由：DeltaAIの`q2/`を丸ごとAnvilへ戻すとき（9節）、約155 GBの保存点を一緒に戻さないため。

## 2. `select --final`（Anvil）
### 2-1 門
- `main()`が時計（UTC）とsqueue（14-8の`squeue_text()`。`squeue -h -u <user> -o "%i|%j|%k"`）を1回ずつ読み、関数に渡す。関数の引数だけが置き換える（テスト）。
- 拒む（何も書かずにexit 2、理由の1行）：今の時刻が`PL.CUTOFF`（2026-11-26T04:59Z）以前、squeueの失敗、14-8の`queue_has_t12s33`がNoneか真。時計かsqueueを置き換えたときに、`$PROJECT`が本番の場所（`/anvil/projects/x-cis261753`、`/work/hdd/bjyc/ihasegawa`。resolveして比べる）なら拒む（14-8と同じ）。
### 2-2 動き
1. 14組を順にすべて見る（最初の食い違いで止まらない。今の`select`の止まり方は`--final`では使わない）。組ごとに`select_one`で選び：
   - 中身のファイルがなく選べる→今と同じく書き、`selected: true`。
   - 中身のファイルがあり、選んだrunが同じ→`selected: true`。
   - 中身のファイルがあり、選んだrunが違うか選べない→ファイルを変えず`selected: false`、`reason: "the run chosen now is not the one in its file"`。
   - 中身のファイルがなく選べない→`selected: false`、`reason: "no counted complete run"`。
   - `selected: true`の組には`run_id`と`select_sha256`（中身のファイルのSHA-256）を書く。
2. `q2/select/_final.json`を排他的に書く。中身：`spec`（"14-7 part 2b sec. 2"）、`final: true`、`written_at`（現地の時刻）、`now_utc`、`cutoff_utc`、`squeue`（{`command`, `t12s33_jobs`: 0}）、`groups`（14組すべて。組の名前→1の辞書）、`n_selected`。
3. すでにあれば：`groups`が1と同じならexit 0（「final: already written, the same」）。違えばexit 1（「final: refused: …」）。
### 2-3 画面
- 組ごとに「<組> selected」か「<組> not selected: <理由>」、最後に「final: written, <n> of 14 selected」か2-2の3の行。`selected: false`の組があってもexit 0（その組はQ2で「出ない」）。

## 3. `stage-transfer`（Anvil、`select --final`の後）
- 前提：`q2/select/_final.json`があり`final`が真。選ばれた組の中身のファイルのSHA-256が`select_sha256`と同じ（違えばexit 1）。
- 選ばれた組の各点：元＝中身の`path`。元の親フォルダの名前が中身の`run_id`で、ファイル名が`step[0-9]{6}\.pt`でなければ拒む（exit 1）。先＝`$PROJECT/q2_transfer/checkpoints/<run_id>/<ファイル名>`。先がなければ`os.link(元, 先)`。先があれば`os.path.samefile(元, 先)`が真でなければ拒む。先の大きさが中身の`bytes`（整数のとき）と同じでなければ拒む。SHA-256はここでは計算しない（4節とdriverが照らす）。
- `os.link`が`OSError`を出したら：それ以上作らず、`$PROJECT/q2_transfer/folders.txt`（選ばれたrunのフォルダを1行に1つ。すでにあれば書かない）を書き、「stage-transfer: hard link refused (<errno名>); folders.txt written」でexit 1。そのときは、Globusのweb画面でそのフォルダを選んで1つのtaskで写し、DeltaAIで`localize --ckpt-dir $PROJECT/checkpoints`とする。
- 選ばれた組の中身のファイルと`_final.json`を、`$PROJECT/q2_transfer/select/`へバイトのまま写す（排他的。先があれば同じバイトか照らし、違えば拒む）。
- `$PROJECT/q2_transfer/manifest.json`（排他的。あれば同じ中身か照らす）：`spec`、`final_sha256`、`groups`（組→{`run_id`, `select_sha256`, `files`＝[{`j`, `name`, `bytes`, `sha256`}]}）、`n_files`、`linked: true`。
- 画面：「<組> staged」「<組> not selected」、最後に「stage-transfer: <n> files, <GB> GB」。exit 0。何度走らせても同じ結果になる（すでに作ったものは照らすだけ）。

## 4. `localize`（DeltaAI）
- 引数：`localize --from <dir> [--ckpt-dir <dir>]`（既定は`<from>/checkpoints`）。拒む（exit 2）：今の時刻が`PL.CUTOFF`以前、`uname -m`がaarch64でない、`<from>/select/_final.json`の`final`が真でない。
- `_final.json`を`$PROJECT/q2/select/_final.json`へバイトのまま写す（組より前。すでにあれば同じバイトか照らし、違えば全体を拒む）。
- `_final.json`で選ばれた組ごとに（ほかの組は「not selected」）：
  1. `$PROJECT/q2/select/<組>.json`がすでにあれば：`run_id`、各点の`path`と`sha256`、`localized.from_sha256`が、`<from>`の中身とこの命令の読み替えで作るものと同じなら「already」（SHA-256を計算し直さない）、違えば「refused」。どちらでも次の組へ。
  2. `<from>/select/<組>.json`のSHA-256が`_final.json`の`select_sha256`と同じ。
  3. 各点のファイル＝`<ckpt-dir>/<run_id>/<中身のpathのファイル名>`があり、大きさが`bytes`（整数のとき）と同じで、SHA-256が中身の`sha256`と同じ（全部読む）。
  4. 書く中身＝`<from>`の中身の写しに、各点の`path`を3のファイルの絶対パスへ、`ledger_path`に元の`path`を入れ、`localized`＝{`from_sha256`（2のSHA-256）、`final_sha256`（`<from>/select/_final.json`のSHA-256）、`from_dir`、`ckpt_dir`（どちらも絶対パス）、`at`}を足したもの。`$PROJECT/q2/select/<組>.json`へ排他的に書く。
  5. 書いた後、`final_chain`（5節）で照らす。
  - 2〜5のどれかが満たされなければ「refused: <理由>」とし、次の組へ進む。組ごとに書くので、途中で止められても、もう一度走らせれば続きから行える。
- 画面：組ごとに「localized」「already」「refused: <理由>」「not selected」。拒んだ組があればexit 1、なければ0。

## 5. 照らしの関数`final_chain`（道具の中。driver・`localize`・`submit-plan`が呼ぶ）
- `final_chain(group_name, content, select_dir)`：中身に`localized`があれば、`select_dir/_final.json`があり、そのSHA-256が`localized.final_sha256`と同じ、`final`が真、`groups[<組>]`の`selected`が真で、`run_id`が中身の`run_id`、`select_sha256`が`localized.from_sha256`と同じ。すべて満たせば`_final.json`のSHA-256を返し、1つでも満たさなければ理由つきの`ToolError`。`localized`がなければNoneを返す。

## 6. driver（1部の改訂2）
1. 3-9の分かれ道（今の659〜660行）：kindが`q2`のとき、`Q.final_chain`を呼ぶ。
   - SHA-256が返り、`args.cluster`が`deltaai`なら：選び直しを行わず、ledgerに`reselect: "skipped (final)"`と`final_sha256`を書く。
   - SHA-256が返り、`args.cluster`が`deltaai`でなければ：`Stop("check", …)`。
   - `ToolError`なら：`Stop("check", <理由>)`。
   - Noneなら（`localized`なし。Anvilで測るとき）：今の`reselect`を行い、ledgerに`reselect: "done"`を書く。
   - kindが`q2chk`のときは今と同じ（選び直しをしない。`reselect`の欄は書かない）。
2. `BLOCK0_SHA256 = "6cbab44df787c399571f346f4d0d4e689ff21607050622405541c9a61c3e1702"`（確かめのjobの4組で同じ値）。`MEASURE_HALVES = True`のまま（304.2秒×112点÷3,600＝9.5 GPU時間≦25、1部の6-3）。
- docstringと3-9の説明の文は、この分かれ道に合わせて直してよい。

## 7. jobのスクリプト（`todo12_q2_job.sbatch`）
- mode `run`：`Q2_GROUP`（1組）と`Q2_SKIP_J`（空か`[1-8]`の1文字）を読む。jobの中で照らす（満たさなければ、2aの手順2と同じく測らずにexit 2）：`Q2_GROUP`が`^q2_(muonw|muon1|muonh|muon2)_(95|975|929)_s1$`か`^q2_muonh_95_s[23]$`に合う、`SLURM_JOB_NAME`が`Q2_GROUP`と同じ、`Q2_SKIP_J`が空か`^[1-8]$`。測る組は`Q2_GROUP`だけ。driverに`--group "$Q2_GROUP"`と、`Q2_SKIP_J`が空でなければ`--skip-j "$Q2_SKIP_J"`を渡す。
- mode `check3`：job名`q2-check3`、組は`q2chk_muonh`（driverが次の`_r<n>`に書く）。
- `check`・`check2`・`check3`では、`Q2_GROUP`と`Q2_SKIP_J`が空でなければ拒む。
- ほかの手順（1〜8）、torchrunの呼び方、出力の行は今と同じ。冒頭の説明を直す。

## 8. 投入：投入のスクリプト、`submit-plan`、`measurement_sequence`、`submit-log`
### 8-1 投入のスクリプトのmode
- `todo12_q2_submit.sh <cluster> check | check2 <job id> | check3 | run`。今の手順1・2・4・5（tree、`uname -m`、Python、拒む変数）はすべてのmodeで行う。手順3（組の中身）は、`check3`では`q2chk_muonh`、`run`では`submit-plan`が見る。
- `check3`：job名`q2-check3`、`--time=00:30:00`。門をかけない（`submit-plan`を通さない）。出した後に`submit-log --submitted`で記録する（組は`q2chk_muonh`）。
- `run`：
  1. `PROJECT=<表のPROJECT> <表のPython> scripts/track3_cmp_q2.py submit-plan <cluster>`を走らせる。exitが0でなければ、標準エラーの1行を出してexit 2。標準出力の「`submit <組> <skip>`」（skipは`-`か1文字）の行が出す組、「`state settled`」「`state closed`」「`state open`」の行が全体の状態、ほかの行（「q2 plan: …」）はそのまま画面に出す。
  2. 出す組があれば、組ごとのsbatchの行を出す：表のaccount・partition・GPU・CPU・メモリ、`--parsable`、`--job-name=<組>`、`--time=01:31:00`、`--comment="<HEAD> q2 run"`、`--export=ALL,Q2_MODE=run,Q2_CLUSTER=<cluster>,SUBMIT_COMMIT=<HEAD>,Q2_GROUP=<組>,Q2_SKIP_J=<skipか空>`、`--output=logs/%x-%j.out`。
  3. `DRY_RUN=1`なら、ここで止まる（何も出さず、何も書かない）。
  4. 出す組があれば、1行を読み（`yes`だけが出す）、組を順に出す。sbatchが成功するごとに、出たjob id（`--parsable`の出力の`;`の前）で`submit-log --submitted`を呼ぶ。sbatchが失敗したら残りを出さずにexit 2。
  5. 1の状態が`settled`か`closed`なら、`submit-log --settle <cluster>`を呼ぶ（8-5）。
- `--time=01:31:00`の根拠：8×t×1.5＋30分、t＝304.2秒（確かめのjobの1点の最大）、分に切り上げ（5-2のP8）。
### 8-2 `submit-plan <cluster>`（読むだけ。何も書かない）
- `main()`が時計（UTC）と、`sacct -X -n -P -u <user> -S 2026-11-19 -o JobID,JobName,State,ElapsedRaw,AllocTRES`の出力を1回ずつ読み、関数に渡す（テストは引数で置き換える）。
- 拒む（exit 2）：今の時刻が`PL.CUTOFF`以前、`q2/select/_final.json`がない、sacctの失敗か読めない行。
- 組の順：①`q2_muonh_95_s1`、`q2_muonh_975_s1`、`q2_muonh_929_s1`、②`q2_muonh_95_s2`、`q2_muonh_95_s3`、③`q2_muonw_95_s1`、`q2_muonw_975_s1`、`q2_muonw_929_s1`、`q2_muon1_95_s1`、`q2_muon1_975_s1`、`q2_muon1_929_s1`、`q2_muon2_95_s1`、`q2_muon2_975_s1`、`q2_muon2_929_s1`（改定12の15、5-2のP8）。
- 組ごとに：
  - `_final.json`で選ばれていない→「not selected」（出さない）。
  - 中身のファイルがない→「no content」。`final_chain`が`ToolError`→「chain: <理由>」。DeltaAIで`final_chain`がNone（`localized`なし）、またはAnvilでSHA-256が返る→「not localized」「localized on anvil」。どれも出さない。
  - それ以外は`measurement_sequence`（8-3）の`next`に従う。
- 時期：今の時刻が2026-12-01T04:59Z（11/30 23:59 EST）より後なら、何も出さず状態は`closed`。投入の記録に`settled`か`closed`の行がすでにあれば、何も出さず、その状態を出す。
- 予算（30 GPU時間、使った時間で数える。改定12の15、5-2のP8）：
  - sacctの行のうち、名前が`q2-check`・`q2-check2`・`q2-check3`か14組の名前のjob。
  - 状態が`PENDING`・`RUNNING`・`REQUEUED`・`RESIZING`・`SUSPENDED`・`CONFIGURING`・`COMPLETING`なら「走っている」：max(ElapsedRaw, 8t)×GPUの数。ほかは「終わった」：ElapsedRaw×GPUの数。GPUの数はAllocTRESの`gres/gpu=<n>`、なければ`gres/gpu:<型>=<n>`（両方あれば前だけ。足さない）、どちらもなければ1。t＝304.2秒、8t＝2,433.6秒。
  - `next`が出す組を順に並べ、8tを足していき、終わった＋走っている＋足した分が30 GPU時間（108,000 GPU秒）を超える最初の組から後は「not submitted: GPU hours cap」。
- 状態：今の時刻が期限の後なら`closed`。そうでなく、どの組も出す組でなく（`next`が`none`、または予算で出せない）、sacctに上の名前の「走っている」jobがなければ`settled`。ほかは`open`。
- 標準出力：「q2 plan: GPU hours: over <x>, running <y>, this <z>, cap 30」、組ごとに「q2 plan: <組> <next> <短い理由>」、出す組は「submit <組> <skip>」、最後に「state <settled|closed|open>」。値・K・step・パスは出さない。
### 8-3 `measurement_sequence(group, …)`（道具の中。`submit-plan`・`submit-log --settle`・のちの`aggregate`が呼ぶ）
- 入力：組の測り（`points_dirs`のnの順と、それぞれの`ledger_of_points`）、投入の記録のその組の`submitted`の行（job id）、jobが終わったかを返すもの（`submit-plan`ではsacct、`aggregate`では`settled`・`closed`の行の一覧）。
- 測りごとの状態：ledgerの`status`が`complete`→complete、`stopped`→stopped、`running`でjobが終わった→ended-running、`running`でjobが走っている→running、ledgerがない→no-ledger。
- 規則（1部のD8。外れたら`ok: false`と理由、`next: none`）：
  1. どの測りもledgerがあり、そのjob idが投入の記録の`submitted`にある。
  2. 最後でない測りは、stoppedかended-running。`complete`は最後の1つだけ。
  3. 1つ目と2つ目の測りの`skip_j`は空。3つ目の`skip_j`は[j]で、1つ目と2つ目がともにstoppedで`stop.code`が`nan`、`stop.j`が同じj（nullでない）。4つ目の測りはない。
- `next`：
  - その組のjob（投入の記録のjob idか、sacctで組の名前のjob）が走っている→`wait`。投入の記録にないjobが走っていれば、理由に「a job not in the submit record」。
  - 測りがない：投入の記録がなければ`submit`（skipなし）。投入したjobがすべて測らずに終わっていて、その数が3未満なら`submit`（skipなし）、3なら`none`（「jobs ended without measuring」）。
  - 最後の測りがcomplete→`none`（「complete」）。
  - 最後の測りがstoppedかended-running：1つ目なら`again`（skipなし）。2つ目で、1つ目と2つ目が規則3の条件を満たせば`again`（skip＝そのj）、満たさなければ`none`（「no more measurements (spec 14-7 part 1 D8)」）。3つ目なら`none`（同じ理由）。
  - 測りのある組で、最後の測りの後に投入したjobが測らずに終わったときは、その数を上と同じく3未満まで数え、`next`は直前の`next`を繰り返す。
- 返すもの：{`ok`, `why`, `next`, `skip`, `measurements`＝[{`dir`, `n`, `job_id`, `state`, `stop_code`, `stop_j`, `skip_j`, `end_time`}], `jobs_without_measurement`}。
### 8-4 `submit-log --submitted`
- `submit-log --submitted --cluster <c> --mode <m> --group <組> --job-id <id> --commit <hash> --time-limit <t> --skip <skipか->`：{`at`, `cluster`, `mode`, `group`, `job_id`, `commit`, `time_limit`, `skip`, `outcome`: "submitted"}を1行足す。
### 8-5 `submit-log --settle <cluster>`
- `submit-plan`と同じ読み方（時計とsacctを1回ずつ）で状態を出し直し、`settled`か`closed`のときだけ、1行足す：{`at`, `cluster`, `outcome`: "settled"か"closed", `commit`（HEAD）, `groups`（14組。組→{`selected`, `ok`, `why`, `next`, `reason`, `measurements`, `jobs_without_measurement`}）, `gpu_hours`（終わった・走っている）}。`open`なら書かずにexit 1。投入の記録に`settled`か`closed`の行がすでにあれば、書かずにexit 0（「already」）。
- `closed`の行の一覧では、走っている測りはrunningのまま書く（その測りは期限の後に終わるので、`aggregate`では使わない）。

## 9. 本番の前の確かめと本番の流れ（参考。コマンドはそのときにチャットのClaudeが書く）
1. 2部bのmergeの後、11/25 23:59 ESTまでに：
   - DeltaAIの`~/soap-cbs-q2`をmergeのcommitにし、`check3`を1本。合格：torchrun exit 0、「q2 q2chk_muonh end」、ledgerの`status`がcomplete、`block0_sha256_constant`と`block.sha256`が6節の値、`commit`がmergeのcommit。通らなければ、原因を切り分けて直し、mergeしてcheck3をやり直す（通るまで本番を出さない）。このcloneは、check3から11/30まで動かさない。
   - Anvilで、`$PROJECT/checkpoints`と`$PROJECT`の装置番号を`stat`で比べ、`$PROJECT`の中の小さなファイルでhard linkを試す（3-3のファイルには触れない）。
   - 普通の`select`は、11/26の`select --final`まで走らせない。
2. 11/26 00:00 EST以後：Anvil（道具のclone）で`select --final`、`stage-transfer`。Globusで`q2_transfer`をDeltaAIへ。DeltaAIで`localize`、投入のスクリプトの`run`。jobの後に、`state settled`が出るまで`run`を繰り返す（測り直しは道具が決める）。
3. `settled`か`closed`の行が書かれたら、Globusで、DeltaAIの`$PROJECT/q2/`をAnvilの`$PROJECT/q2_deltaai/q2/`へ、DeltaAIの`$PROJECT/ledger/runs_q2/`をAnvilの`$PROJECT/q2_deltaai/ledger/runs_q2/`へ写す。
4. Q2の点の記録（`q2/points`）は、`aggregate`の前に開かない（改定14の3。承認待ち）。

## 10. テスト
### 10-1 新しいテスト（`tests/test_q2_part2b.py`、CPUだけ）
- `select --final`：門（CUTOFF以前、squeueの失敗、3-3のjobがある、置き換えた時計と本番の場所）、14組を最後まで見ること（1組のrunが変わってもほかの組は`selected: true`、その組は`selected: false`と理由）、中身の欄、すでにある（同じ・違う）。
- `stage-transfer`：hard link（同じinode）、すでにある同じファイル、親フォルダ名・ファイル名・大きさの拒み、`os.link`の`OSError`で`folders.txt`とexit 1、`select/`の写しと`manifest.json`、2回走らせても同じ。
- `localize`：通る道、SHA-256・大きさ・ファイルのなさ・`select_sha256`の拒み、すでにある組はハッシュを計算しない（`sha256_file`が呼ばれない）、違う中身の拒み、選ばれていない組、`_final.json`の写し、CUTOFF以前とaarch64でないときの拒み。
- `final_chain`と driver：定数の値。分かれ道の道（飛ばす、`_final.json`がない、SHA-256が違う、`final`が偽、`selected`が偽、run_idか`select_sha256`が違う、`--cluster`がdeltaaiでない、`localized`なしで`reselect`が呼ばれ`reselect: "done"`）。
- つなぎのテスト：本物の出力でつなぐ。模した3-3の記録（`choose`が選べる形）→`select --final`→`stage-transfer`→`localize`→driverの`run()`（小さなモデル、`--cluster deltaai`）がcompleteになり、ledgerに`reselect: "skipped (final)"`と`final_sha256`、点の記録の`save.sha256`が中身と同じ。
- jobのスクリプト：`run`（job名、組の形、skipの渡し方）、`check3`、`check`での`Q2_GROUP`の拒み。
- 投入のスクリプト：`check3`・`run`の`DRY_RUN`の行、`submit-plan`の失敗での拒み、`yes`とそれ以外、`--parsable`のjob idの読み方、sbatchの失敗、`submit-log`の行、`state settled`のときの`--settle`。
- `submit-plan`と`measurement_sequence`：予算（終わった・走っている・待っている、GPUの数の読み方〔両方あるときに足さない〕、sacctの失敗、上限で切る位置）、順、時期（CUTOFF以前の拒み、期限の後の`closed`）、選ばれていない組、`final_chain`の照らし、`next`のすべての道（submit、測らずに終わったjobの3回目、wait、投入の記録にないjob、complete、1回目のagain、nanの同じjでのskipつきagain、`stop.j`がnull、使い切り、規則1〜3の外れ）、`settled`・`closed`の判定。
- `submit-log --settle`：`open`で書かない、`settled`・`closed`の行の中身、2回目は書かない。
- 画面：新しい命令の出力に、K・step・推定の値・パスが出ないこと（2aの`refused`と同じ形の確かめ）。
### 10-2 既存のテストで変えてよいもの
- `BLOCK0_SHA256`：小さなデータの区画0のSHA-256は6節の値と違うので、既存のdriverのテストが止まる。既存のQ2のテストのファイルに、`BLOCK0_SHA256`をNoneに置き換えるautouseのfixtureを足してよい。`tests/test_q2_job.py`の`measured`（module scope、562〜577行）は、その`mp`で同じ置き換えをしてよい。値を照らすテスト（test_q2_probe 455〜461行）は、今どおり自分で置き換える。
- 3-9の今の動きを確かめるテスト（`reselect`が呼ばれること）：`localized`なしの道として残す。直す必要があれば、直したテストの名前と理由を報告に書く。
- それ以外の既存のテストは変えない。

## 11. 受け入れと報告
- `pytest tests/ --tb=no -rN`：新しいテストがすべて通り、失敗は前と同じ（`tests/test_cmp_s31.py`の15本）だけ。
- 報告（日本語）：
  1. branchとcommit、変えたファイルのSHA-256。
  2. driverの`git diff`（6節の2か所だけであること）。
  3. 変えた既存のテストの一覧と理由。
  4. 自分で決めたこと（番号付き）。
  5. pytestの最後の行と失敗の一覧。
  6. このspecの文で実装できなかったこと・食い違い。
## 12. 改訂1：コードのレビュー1の直し（2026-11-21。ほかの節より優先する）
1. 8-2の状態：期限の前は、`_final.json`で選ばれた組のうち、理由が「no content」「not localized」「localized on anvil」「chain: …」の組が1つでもあれば、状態は`open`とする（`settled`にしない）。これらは`localize`のやり直しなどで直せるので、人の操作の順でその組をQ2から落とさないため。期限の後は今と同じく`closed`。
2. 8-3の規則3：測りのledgerの`skip_j`がnull（driverがまだ書いていない）のときは、投入の記録のそのjobの行の`skip`で照らす。どちらにもなければ、その測りがrunningなら`next`は`wait`、終わっていれば規則3の外れとする。
3. 8-1の`check3`：`--export`に`Q2_GROUP=`と`Q2_SKIP_J=`（どちらも空）を足す。シェルに残った値のせいで、jobが待った後に止まる道を閉じる。`check`・`check2`は変えない。
4. 8-1の`run`と`check3`（DRY_RUNでないとき）：投入のスクリプトの始めに`mkdir "$PROJECT/q2/submit.lock"`で鍵を取り、終わるときに外す（trap）。鍵がすでにあれば、何も出さずにexit 2（「another submission is in progress; if none is, remove $PROJECT/q2/submit.lock」）。2つの端末で同時に走らせて、同じ組を2本出すことや`settled`を2行書くことを防ぐ。
5. 8-2：sacctを読むときに60秒の時間の上限を付け、超えたら失敗として拒む。
6. 8-1：`yes`の後、組ごとのsbatchの前に期限（2026-12-01T04:59Z）を照らし、過ぎていれば残りを出さずにexit 2。
7. 8-1・8-2：`run`と`check3`は、clusterが`deltaai`でなければ拒む（改定12の14：確かめのjobはDeltaAIで通ったので、Q2の場所はDeltaAI。2026-11-23 12:00 ESTに記録する）。driverのAnvilの道（`reselect: "done"`）は変えない。
