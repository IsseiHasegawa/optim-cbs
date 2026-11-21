# spec 14-7の2b（本番の投入まで）と1部の追加（aggregate・upload）の決め（下書き、2026-11-20 22:xx EST、比較実験のチャットのClaude）

## 0. 背景・読者・場面・避けたい失敗
- 背景：Q2の確かめのjob（DeltaAI、11/20）は、2aの合格の定義(1)〜(5)を満たした。残りは、3-3の保存点を選んでDeltaAIへ運び、本番の14組を測り、記録をAnvilへ戻して集めること。事前登録（todo12.md 改定12の1〜19、比べ方2・3〔829〜837行〕、改定13の9）は決まっている。ここでは、値によらない実装の細部を決める。判定の文を変えうる読み方と変更は、改定14としてユーザーの承認を受ける（7-2のS1）。1部の3-9の変更は「1部の改訂2」として記録する（5-2のとおり）。
- 読者：ユーザー、独立レビューのagent、Claude Code（spec経由）。
- 場面：11/25 23:59 ESTまでに2つのspec（2b、aggregate・upload）を実装・レビュー・mergeする。11/26 00:00以後に、Anvil→DeltaAI→Anvilの手順を、ユーザーが少ないloginで行う。
- 避けたい失敗：
  1. 値を見た後に、使う測り・点・集め方・判定の規則を選べる余地が残ること（すべてここで決める）。
  2. 3-3の別のrunの保存点や、運ぶ途中で壊れた保存点を測ること。
  3. 11/26以後にコードを直す必要が出ること。
  4. 30 GPU時間・期限・測り直しの規則を、人の判断で運用すること。
  5. 1部・2aで決めたこと（凍結したファイル、測る経路）を黙って変えること。

## 1. 事実【確認：コードと記録】
- F1 `select`（`track3_cmp_q2.py` 240〜259行）：`q2/select/<組>.json`を排他的に書く。選び直してrunが変われば止まる（exit 1）。中身：run_id、K_run、`points`＝[{j, s, path, sha256, bytes}]、code・commonのSHA-256、`ledger_sha256`ほか。
- F2 `choose`（188〜208行）：計画の記録（`ledger/t12s33_plan`）、3-3のledger（`ledger/runs_t12s33`）と、`PL.counted`を通して学習のlogを読む。Anvilでしか走らない（5-1のF11）。
- F3 3-3の保存点：`$PROJECT/checkpoints/<run_id>/step{s:06d}.pt`（`track3_cmp_t12s33_driver.py` 755〜757行）。中身の`path`はledgerのパス。
- F4 driver：3-9は`reselect`（`track3_cmp_q2_probe.py` 563〜572行、659〜660行でkindが`q2`のとき）で、DeltaAIでは必ず`stop: check`になる。`read_save`は保存点のSHA-256を照らす（461〜465行）。`read_content`は余分なキーを許す（540〜560行）。
- F5 `BLOCK0_SHA256 = None`（75行）。`probe_data`は値があるときだけ照らす（398〜399行）。確かめのjobの区画0のSHA-256は4組で同じ`6cbab44df787c399571f346f4d0d4e689ff21607050622405541c9a61c3e1702`。既存のテストは3か所で`BLOCK0_SHA256`を置き換える（test_q2_probe 455〜461行）。ほかのdriverのテストは既定のNoneで小さなデータを読むので、定数を入れると区画のSHA-256が違って止まる【推論】。
- F6 driverのledger：`ledger/runs_q2/<組>_j<job id>.json`（排他的）、jobごとに測りのフォルダ（`<組>`、`<組>_r<n>`）、`status`（running・complete・stopped）、`stop`{code, j, detail}、`select_sha256`、`run_id`、`block`、`cooldown_frac`、`cluster`、`commit`、`driver_sha256`、`block0_sha256_constant`、`end_time`。
- F7 点の記録`j<j>.json`：`invalid`、`skipped`、`null_forms`、`lr_mult`、`estimates`{whole, first_half, second_half}（各々に`muonh_up`{N, D, n, m, b_seq, b_tokens…}、`s1`{d0, di：{b_s1_seq, n, m…}}、`muonh`{up, lo, d0t0, dit0：{b_muonh_seq…}}、`simple`、`radial`、`width`、`invalid`、`null_forms`）、`measured_at`、`cluster`、`gpu_name`。`--skip-j`で飛ばした点には`lr_mult`と`estimates`がない（688〜695行）。
- F8 `muonh_up`と`s1`のbはn/m（系列の単位。probe 316〜323行、共有のコード258行のN_s1²/D²）。tokens＝系列×1,024。
- F9 共有の`level_mean(points, form, eta_min=0.1)`（`track3_cbs_probe.py` 561〜579行）：点に`lr_mult`、`status`（`"invalid"`で無効）、`estimates[group][key][field]`（`LEVEL_FORMS`のup・lo・s1_d0・s1_di）を求め、LR→無効→nullの順に除いて数え、算術平均を返す。`muonh_up`は`LEVEL_FORMS`にない。`level_ratio`は共通のjに限らない。
- F10 14-8のJSON（`t12s33_q2_input.json`）：`conditions`＝[{method, beta（"95"・"975"・"929"）, cbs{case, status, pair, straddle, no_interval, missing, text, pair_tokens＝[b, 2b]（tokens）}, marks, r14, b_hat{value, tokens, unit_tokens＝524,288, reason, interval…}, b_c, rho_measとb_c_ratio（β0.975・0.929だけ）{value（数か"出ない"か"範囲の外"）, reason, interval, includes_1…}, points}]。＋∞は`"+inf"`。check inputsのときは`{value: "出ない", reason: "check inputs"}`で`conditions`がない（fit 1470〜1475行）。
- F11 2aのjobと投入のスクリプト：modeは`check`・`check2`だけ。jobの中でmodeのjob名を照らす。1つのtorchrunに1組。出力は「q2 job:」の行、driverの行、「torchrun exit」の行だけ。
- F12 確かめのjob：1点の最大t＝304.2秒（前半・後半あり、読み込みを含む）。使ったGPU時間0.44。304.2×112÷3,600＝9.5≦25なので`MEASURE_HALVES = True`。
- F13 `PL.CUTOFF`＝2026-11-26T04:59Z。14-8の門：`squeue -h -u <user> -o "%i|%j|%k"`と`queue_has_t12s33`。
- F14 1部の決め：D5（組ごとに最後に`complete`になった1つを使う）、D8（止めた組だけを同じクラスタで1回測り直す。同じjでNaN・Infが2回なら、次からそのjを飛ばす）、D4の直し（集める時に選び直す）。比べ方2・3の判定は、改定13の9により、Q2の`aggregate`が14-8のJSONだけを読んで行う。

## 2. 決め：2b【決定：推薦】
### B1 `select --final`（Anvil、11/26 00:00 EST以後）
- 門：(a) 今の時刻＞`PL.CUTOFF`、(b) squeueが成功し、14-8の`queue_has_t12s33`と同じ規則で3-3のjobがない。満たさなければ何も書かずにexit 2。時計とsqueueは`main()`が1回ずつ読み、関数の引数だけが置き換える（置き換えたときに本物の`$PROJECT`なら拒む。14-8と同じ）。
- 門の後、普通の`select`と同じ処理をする（書いていない組を書く。runが変わる組があれば止まる）。その後、`q2/select/_final.json`を排他的に書く：`final: true`、時刻、CUTOFF、squeueの結果、組ごとに`selected`、`run_id`、`select_sha256`（中身のファイルのSHA-256）、選べない組は`reason`。
- すでにあれば、組ごとのrun_idとSHA-256が同じならexit 0（「already」）、違えば拒む。
- 理由：5-2のP7のとおり。CUTOFFの後は新しいrunは数えられない。

### B2 `stage-transfer`（Anvil、`select --final`の後）【5-2からの変更】
- `_final.json`で選ばれた組ごとに、8点の`path`を`$PROJECT/q2_transfer/checkpoints/<run_id>/<ファイル名>`へhard link（`os.link`）する。元の親フォルダ名がrun_idでなければ拒む。先がすでにあり同じファイル（`os.path.samefile`）ならよい。大きさを中身の`bytes`と照らす（SHA-256はここでは計算しない。DeltaAIの`localize`とdriverが照らす）。
- 14の中身と`_final.json`を`$PROJECT/q2_transfer/select/`へバイトのまま写す（排他的）。`$PROJECT/q2_transfer/manifest.json`に組・run_id・ファイル名・bytes・SHA-256（中身の値）・`final_sha256`を書く。
- `os.link`が拒まれたら（EXDEV・EPERMなど）、止まり（exit 1）、`$PROJECT/q2_transfer/folders.txt`に14のrunフォルダを書く。そのときは、Globusのweb画面でその14のフォルダを選んで1つのtaskで写し、DeltaAIで`localize --ckpt-dir $PROJECT/checkpoints`とする（5-2の元の案）。
- 変更の理由：5-2は「web画面でrunフォルダごとに写す」だった。3-3の多くのrunフォルダから14を探して選ぶと取り違えの道がある。hard linkは場所を取らず、3-3のファイル（中身・パス）を変えない。置き場所を`q2/`の外にするのは、B9で`q2/`を丸ごと戻すため（約155 GBを戻さない）。

### B3 Globus（ユーザー）
- 前に、DeltaAIの`/work/hdd/bjyc`に約160 GBの空きがあるかを確かめる【未確認】。
- Anvil `$PROJECT/q2_transfer/` → DeltaAI `$PROJECT/q2_transfer/`、1つのtask。整合性の確かめは既定のまま。

### B4 `localize`（DeltaAI）
- `localize --from $PROJECT/q2_transfer [--ckpt-dir <dir>]`（既定は`<from>/checkpoints`）。
- 照らす：`_final.json`の`final`が真。組ごとに、中身のSHA-256が`_final.json`の`select_sha256`と同じ。8点のファイル`<ckpt>/<run_id>/<ファイル名>`があり、大きさとSHA-256が中身と同じ（全ファイルを読む。数分〜十数分【推測】）。
- 書く：DeltaAIの`$PROJECT/q2/select/<組>.json`＝Anvilの中身で、各点の`path`を新しい絶対パスに、`ledger_path`に元のパスを入れ、`localized`＝{from_sha256, final_sha256, from_dir, ckpt_dir, at}を足したもの。排他的。すでにあり、run_id・各点のパスとSHA-256・`from_sha256`が同じなら「already」、違えば拒む。`_final.json`もバイトのまま`$PROJECT/q2/select/`へ写す（すでにあれば同じバイトか照らす）。
- 選ばれていない組は「not selected」と出して書かない。画面は組の名前と「localized」「already」「refused: <理由>」「not selected」だけ。

### B5 driver（1部の改訂2）
- 3-9の分かれ道：kindが`q2`のとき、
  - 中身に`localized`があれば：`pl["select"]/_final.json`があり、そのSHA-256が`localized.final_sha256`と同じ、`final`が真、`groups[<組>]`の`run_id`が中身のrun_id、`select_sha256`が`localized.from_sha256`と同じ。すべて満たせば選び直しを飛ばし、ledgerに`reselect: "skipped (final)"`と`final_sha256`を書く。1つでも満たさなければ`stop: check`。
  - `localized`がなければ：今の`reselect`を行い、ledgerに`reselect: "done"`（Anvilで測るとき）。
- `BLOCK0_SHA256 = "6cbab44d…1702"`（全桁）。`MEASURE_HALVES = True`のまま。
- ほかは変えない（測る経路、画面の行、ledgerのほかの欄）。
- テスト：既存のQ2のテストは、`BLOCK0_SHA256`をNoneに置き換えるautouseのfixtureを1つ足すことと、3-9の分かれ道に要る変更だけを許す。変えたテストは報告に一覧で書く。新しいテスト：定数の値、分かれ道（飛ばす、`_final.json`がない、SHA-256が違う、run_idが違う、`localized`なしで`reselect`が呼ばれる）。

### B6 jobのスクリプト
- 新しいmode：`run`（`Q2_GROUP`に1組、`Q2_SKIP_J`に飛ばすj。なければ空）と`check3`（B8）。
- `run`のjob名は組の名前（`q2_<手法>_<β>_s<seed>`）。jobの中で、`SLURM_JOB_NAME`＝`Q2_GROUP`、組が14組のどれか、`Q2_SKIP_J`が空か`[1-8](,[1-8])*`を照らす。driverに`--group "$Q2_GROUP"`と、空でなければ`--skip-j "$Q2_SKIP_J"`を渡す。
- `check3`のjob名は`q2-check3`、組は`q2chk_muonh`（driverが次の`_r<n>`に書く）。
- 手順1〜8と出力の行は今と同じ。

### B7 投入のスクリプトと道具の`submit-plan`・`submit-log`
- mode：
  - `check3`：`--time=00:30:00`。
  - `run`：本番の14組を事前登録の順で、まだ投入の記録のない組をまとめて出す（1組に1本のjob、`yes`は1回）。順は、①`q2_muonh_95_s1`・`q2_muonh_975_s1`・`q2_muonh_929_s1`、②`q2_muonh_95_s2`・`q2_muonh_95_s3`、③`q2_muonw_{95,975,929}_s1`・`q2_muon1_{…}_s1`・`q2_muon2_{…}_s1`（5-2のP8）。
  - `again <組>`：測り直し。
- `run`・`again`の`--time`＝8×t×1.5＋30分＝`01:31:00`（t＝304.2秒。分に切り上げ）。
- 規則はPythonの`track3_cmp_q2.py submit-plan <cluster> <mode> [<組>]`が決め、出してよい組（とskip）を1行ずつ出す。bashはそれをsbatchに渡し、成功したら`submit-log`で`$PROJECT/q2/submit_log.jsonl`に1行足す（時刻、mode、組、job id、commit、`--time`、skip、GPU時間の数）。出さない組も理由とともに1行足す。
- `submit-plan`の規則：
  1. 時期：今の時刻＞CUTOFF、`q2/select/_final.json`がある、今の時刻≦2026-11-30 23:59 EST。
  2. 中身：組の中身が`q2/select/`にある。DeltaAIでは`localized`があり、Anvilではない。`_final.json`で選ばれていない組は出さない（「not selected」）。
  3. 予算（30 GPU時間、使った時間で数える）：`sacct -X -n -P -u $USER -S 2026-11-19 -o JobID,JobName,State,ElapsedRaw,AllocTRES`で、名前が`q2-check`・`q2-check2`・`q2-check3`か14組の名前のjobを集める。終わったjobはElapsedRaw×GPUの数（AllocTRESの`gres/gpu`、なければ1）、待ち・走っているjobはmax(ElapsedRaw, 8t)×GPUの数。これに出す組の8tを順に足し、30 GPU時間を超える最初の組から後は出さない（「not submitted: GPU時間の上限」。改定12の15と5-2のP8）。sacctが失敗したら何も出さない。
  4. 測り直し（`again`、1部のD8）。組の測り（フォルダとledger）と投入の記録から：
     - 測りがなく、投入の記録のjobが終わっている→出してよい（測らずに終わったjob。測り直しに数えない）。
     - 測りが1つで、`stopped`か、`running`のままjobが終わっている→1回目の測り直し（skipなし）。
     - 測りが2つで、2つとも`stopped`の`nan`で同じj→2回目の測り直し（skip＝そのj）。
     - それ以外（最後の測りが`complete`、使い切ったなど）→拒む。
  5. 画面：組の名前、yes/no、短い理由、GPU時間の数だけ（値・K・パスは出さない）。

### B8 本番の前の小さな確かめ（check3）
- 2bのmergeの後、11/25 23:59までに、DeltaAIで`check3`を1本。合格：torchrun exit 0、`q2 q2chk_muonh end`、ledgerの`status`がcomplete、`block0_sha256_constant`と`block.sha256`が定数と同じ、`commit`がmergeのcommit。
- 理由：定数の誤り（`stop: sha256`）や環境の変化を11/26の前に見つける。11/26以後にコードを直すとmergeが要る。費用は約0.1 GPU時間【推測】で、30 GPU時間に数える。

### B9 記録の戻し（DeltaAI→Anvil）
- 14組のjobがすべて終わり、`status`で各組の最後の測りがcompleteか、測り直しを使い切った後に、Globusで2つのtask：DeltaAI `$PROJECT/q2/` → Anvil `$PROJECT/q2_deltaai/q2/`、DeltaAI `$PROJECT/ledger/runs_q2/` → Anvil `$PROJECT/q2_deltaai/ledger/runs_q2/`。
- `$PROJECT/q2_deltaai`はDeltaAIの`$PROJECT`と同じ形なので、道具の`places()`をそのまま使える。DeltaAIの`q2/`には保存点がない（B2）ので小さい。

## 3. 決め：1部の追加（aggregate・upload）【決定：推薦】
### A1 置き場所・入口・門・出力
- 新しいファイル`scripts/track3_cmp_q2_aggregate.py`（命令`aggregate`・`upload`）とテスト`tests/test_q2_aggregate.py`。`track3_cmp_q2.py`の関数、共有の`level_mean`、driverの`lr_mult`、14-8の`squeue_text`・`queue_has_t12s33`、`PL.CUTOFF`を読み込んで使う（変えない）。
- 走らせる場所：Anvilのloginノード、道具のclone（clean、mainのmergeのcommit）。
- 門：B1と同じ。
- 入力：`--measured <dir>`（測ったクラスタの`$PROJECT`の形。DeltaAIなら`$PROJECT/q2_deltaai`）、`--q2-input <path>`（14-8の`t12s33_q2_input.json`）、Anvilの`$PROJECT`（中身、`_final.json`、3-3の記録）。
- 出力（`--out-dir`、新しいフォルダ、gitの外、排他的）：`q2_aggregate.json`（すべて）、`q2_points.csv`（組×j×半分×形の長い表）、`q2_levels.csv`（組×形×集め方）、`q2_comparisons.csv`（比べ方2・3の行）、`q2_summary.txt`（画面の行）、`manifest.json`（入力と出力のSHA-256）。＋∞は`"+inf"`、`allow_nan=False`。
- 14-8のJSONは、`conditions`があり、12の(手法, β)がそろうことを照らす（check inputsのJSONは拒む）。SHA-256と`head`を記録する。

### A2 記録の鎖（組ごと。合わない組は「使わない」として理由を書き、ほかの組は続ける）
1. Anvilの`q2/select/<組>.json`がある（なければ「選べない」）。
2. 選び直し：`Q.choose`のrunが中身のrun_idと同じ（D4の直し）。
3. Anvilの`_final.json`で`selected`が真、run_idとSHA-256が同じ。
4. 測ったクラスタの`q2/select/<組>.json`の`localized.from_sha256`がAnvilの中身のSHA-256、run_idと8点のSHA-256が同じ（Anvilで測ったときは同じファイル）。
5. 使う測り（A3）のledgerの`select_sha256`が4のファイルのSHA-256、`run_id`が同じ、`reselect`が`skipped (final)`で`final_sha256`がAnvilの`_final.json`のSHA-256（Anvilで測ったときは`done`）、`block.sha256`と`block0_sha256_constant`が定数、`measure_halves`が真。
6. 8点の記録の`j`、`s`、`run_id`、`save.sha256`が中身と同じ。
- driverのSHA-256が組で違えば、すべての比べ方に印（改定12の8「コードの版は本番のcommitで固定」）。

### A3 使う測りと期限
- 組ごとに、ledgerが`complete`の最後の測り（D5）。なければ「測り終えた測りがない」。
- 期限：その測りのledgerの`end_time`≦2026-11-30 23:59 EST（2026-12-01T04:59Z）。後なら「12/5までに行えなかった（期限の後）」とし、判定に使わず値は記録として並べる。理由：改定12の17「期限は値が出た時刻にかける」。平均は8点がそろって初めて出るので、測りの終わりで見る。

### A4 点の扱いと`level_mean`
- 値は`whole`。点ごとに、`invalid`が真（飛ばした点を含む）→無効、形の値がnull→null。LRの倍率は点の`lr_mult`、飛ばした点はledgerの`cooldown_frac`と中身のs・K_runからdriverの`lr_mult`で出す。
- 主（A0）：共有の`level_mean`をそのまま呼ぶ。点を`{lr_mult, status: "invalid"か"ok", estimates: {"muonh": {"up": {"b_muonh_seq": その形の値}}}}`に移して`level_mean(…, "up")`を呼ぶ（どの形も同じ移し方。`muonh_up`が`LEVEL_FORMS`にないため）。
- 主の形：MuonHの組は`muonh_up`と`s1_d0`、ほかの組は`s1_d0`。記録の形（`s1_di`、c_lの4つ、simple、半径方向の項、probeの区画のloss）は点の表と`level_mean`の記録だけ。MuonH以外の組の`muonh_up`は点の表だけ（改定12の3）。

### A5 記録の集め方（改定12の10）。点はことわりのない限り主と同じ（LR≧0.1、無効でもnullでもない）
- A1 単純な平均：無効でもnullでもない点（LRで除かない。「8点の単純な平均」の読み方）。
- A2 重みつき：w_j＝1/(1＋b_j/B)、B＝その組のバッチの系列数（batch_tokens÷1,024、1×は512）。
- A3 Σn/Σm：その形の`n`・`m`の和の比。
- A4 中央値。
- A5 共通のjごとの比の幾何平均（比のときだけ）。
- 記録：1点の寄与の最大の割合＝max b_j÷Σb_j（主の点）。
- どの集め方の比も、2つの組の両方でその集め方の点に入るj（共通のj）だけで作る。共通のjが4未満なら「出ない」。

### A6 前半の注記（改定12の6）
- 組ごと、主の形ごとに、点が無効でなく、全体と前半の値がnullでなく、前半の`invalid`が偽の点で、前半÷全体の中央値。｜中央値−1｜＞0.10なら「probeの大きさに敏感（偏りの恐れ）」。点がなければ「出ない」。LRでは除かない。後半は記録だけ。

### A7 比べ方1
- 組ごとに8点の値（全体・前半・後半、形ごと、系列とtokens）、j、s、進み、LRの倍率、無効・null・飛ばしの印、測った時刻、クラスタ、GPU。

### A8 比べ方2（副）
- seed 1の12条件。推定量はMuonHが`muonh_up`と`s1_d0`、ほかが`s1_d0`。推定＝主の平均×1,024（tokens）。B̂＝14-8の`b_hat.tokens`（区間は`b_hat.interval`×524,288）。
- 推定÷B̂が[1/10, 10]なら「桁が合う」、外なら「桁が合わない」と値。B̂が「出ない」「範囲の外」なら判定なしで理由。主の平均に入る点が4未満なら「出ない」。
- 記録：基準でないβで、基準のβとの共通のjだけの平均。実測CBSの組(b, 2b)があれば（`cbs.pair_tokens`）、[推定÷2b, 推定÷b]と推定÷(√2×b)。組がなければ「組がない」。

### A9 比べ方3の行
- 行＝手法×β（0.975・0.929）×予測（MuonHは`muonh_up`と`s1_d0`、ほかは`s1_d0`、全手法でκの比）×実測（主：ρ_meas、副：b_cの比）。
- ρ_est＝A0の共通のjの平均の比。κの行はκ^Nes_β÷κ^Nes_0.95（κ^Nes_β＝(1−β²)²＋(1−β)β⁴/(1+β)。0.929で1.5193、0.975で0.4566【計算】。式で出し、テストで値を照らす）。
- 実測が「出ない」「範囲の外」→判定なし、理由。区間がない→「実測の向きが決まらない（区間がない）」。
- 向き：区間[lo, hi]でlo≦1≦hiなら「実測の向きが決まらない」。lo＞1かつρ_est＞1、またはhi＜1かつρ_est＜1なら「向きが合う」。それ以外は「向きが逆」（ρ_est＝1もここに入れ、印を付ける）。
- 倍率：ρ_est÷実測の点推定が[1/2, 2]なら「2倍以内で合う」、外なら「2倍を超えてずれる」と値。
- ρ_estが出ない（共通のj＜4、組を使わない、期限の後、平均が0以下）→判定なし、理由。

### A10 主の判定（836行）
- 入力：MuonH×{0.975, 0.929}×`muonh_up`×ρ_measの2行。
- どちらかが判定なし（ρ_measが「出ない」「範囲の外」、ρ_estが出ない、クラスタが混ざる）→「出ない」と理由。
- 2行とも「向きが合う」→「𝔅_MuonHは、βを変えたときの実測（ρ_meas）の向きを予測した」。さらに2行とも「2倍以内で合う」→「倍率も2倍以内で予測した」。それ以外→2行の向きと倍率、それぞれの数。
- 2行のどちらかに頑健でない印（A12）があれば、「集め方によって判定が変わる（頑健でない）」を添える。

### A11 𝔅_MuonHとS1の比べ（副、837行）
- 2水準それぞれで、2つの推定量の｜log₂(ρ_est÷ρ_meas)｜と小さい方。2水準とも同じ推定量が小さく、その推定量の向きが2水準とも「向きが合う」で、ρ_measの区間が2水準とも√(ρ_est(𝔅)×ρ_est(S1))を含まないときだけ「〜の方がβの変化をよく表した」。それ以外は値を並べるだけ。ρ_measが「出ない」「範囲の外」の水準があれば書かない。

### A12 頑健さ（改定12の11）
- 比べ方3の推定量の行（κの行を除く。ρ_measとb_cの比の両方）ごとに、A1〜A5のρ_estで向きと倍率を出し直す。1つでも主と違うか、主で出るのに出ない集め方があれば「集め方によって判定が変わる（頑健でない）」の印。外れ値は除かない。

### A13 seed 2・3とクラスタ
- 基準のβのMuonHのseed 1〜3：主の集め方の`muonh_up`・`s1_d0`の値と、最小〜最大（「推定値の幅」）。判定に使わない。出ないseedは書いて除く。
- クラスタ：使う測りのledgerと点の`cluster`。比べ方3の行は2つの組が同じクラスタのときだけ判定する（違えば「出ない（クラスタが混ざる）」）。14組のクラスタの一覧を書く。

### A14 端の決め
- どの集め方でも平均が0以下なら、それを使う比・判定は「出ない（平均が0以下）」。A5で比が0以下のjがあればA5は出ない。比べ方2で推定が0以下なら「出ない」。
- 区間の端の`"+inf"`は∞として読む。

### A15 画面
- 門の後：入力のSHA-256、使わない組と理由、比べ方3の行（推定量、β、ρ_est、ρ_meas、判定）、主の判定、書いたファイル。約30行。

### U1 upload
- `track3_cmp_q2_aggregate.py upload --from <aggregateの出力フォルダ>`（Anvilのloginノード、`WANDB_DIR=$PROJECT/wandb_q2`）。門はB1と同じ。`manifest.json`のSHA-256で出力と入力を照らし、違えば拒む。
- W&Bのproject `soap-cbs-t12q2`。runは、使った測りごとに1つ（名前は組の名前、測り直しなら`_r<n>`。id＝`<組>-<aggregateのJSONのSHA-256の先頭8>`）と、まとめのrun 1つ（`q2-aggregate-<同じ8>`）。`resume="never"`（同じidがあれば送らずに止まる）。
- 組のrun：configは中身（3-3のrun_id、手法、β、seed、K_run、batch_tokens）と測り（job id、クラスタ、GPU、commit、driverのSHA-256、区画のSHA-256）。step＝jで、s、進み、LRの倍率、形と半分ごとのb（系列・tokens、nullは送らない）、無効の印、秒。
- まとめのrun：主の判定、比べ方2・3の表（`wandb.Table`）、出力の6ファイル（artifact、type `q2-aggregate`）。

## 4. 手の作業の順と期限（案）
| 時期 | 作業 | 誰 |
|---|---|---|
| 11/21 | 2bのspec→Claude Code→レビュー→直し | チャットのClaude、Claude Code |
| 11/21 12:00 | 3-3の第1波が始まったか（事前登録737行） | ユーザー（`status`） |
| 11/22〜23 | aggregate・uploadのspec→Claude Code→レビュー→直し、2bのmerge | チャットのClaude、Claude Code |
| 11/23 12:00 | Q2の場所をDeltaAIと記録（改定12の14。確かめのjobは11/20に通った） | チャットのClaude |
| 11/23〜25 | DeltaAIでcheck3（B8）、aggregate・uploadのmerge、DeltaAIの空き、Duoのbackup code | ユーザー、チャットのClaude |
| 11/26 00:00以後 | Anvil：3-3のqueueが空、14-8の本番、`select --final`、`stage-transfer`→Globus→DeltaAI：`localize`、`run`→`status`、要れば`again`→Globusで戻す→Anvil：`aggregate`、`upload`→Macでcommit | ユーザー、チャットのClaude、Claude Code |
| 11/30 23:59 EST | 値の期限（改定12の17） | — |

- 改定12の17の11/25 12:00の門は、確かめのjobが11/20に通ったので、本番は①②③のすべて。

## 5. 言えないこと・未確認
- DeltaAIの空き（約160 GB要る）。転送の時間（155 GBで1時間前後【推測】）。
- Anvilの`checkpoints`と`q2_transfer`が同じfilesystemか（hard linkできるか）【未確認】。`stage-transfer`が試して分かり、だめならB2の代わりの道。
- DeltaAIのloginノードで約155 GBのSHA-256を計算して止められないか【未確認】。
- DeltaAIの`sacct`のAllocTRESの書き方【未確認】。check3の後に1行で確かめる。
- 30 GPU時間の見込み：0.44＋check3約0.1＋14組×0.68＝約10.0 GPU時間【計算・推測】。上限に届かない見込み。

## 6. 次
1. 独立レビュー（agent 1回）→直し→ユーザーに要点。
2. 2bのspecとClaude Codeへの依頼。
3. aggregate・uploadのspecと依頼。

## 7. 独立レビュー（条件付き賛成）と、直した決め（2026-11-21 00:xx EST。7節が2〜3節より優先する）
### 7-1 レビューの要点
- must-fix：
  - M1：門の後は`aggregate`を何度でも走らせられ、途中の値を見てから、出す出力や測り直し（D8）を人が選べる。
  - M2：使う測りの並びと`--skip-j`を照らしていない（手で足した測りや根拠のないskipを黙って使う）。
  - M3：今の`select`は最初の食い違いで止まり、14組とも`_final.json`が書けない（q2.py 248〜252）。
  - M4：806行の印（Muon1・Muon2のβの大・小の4×のLR）と、816行のσ̂の表（`t12s33_result.json`の`sigma_hat_tables`にしかない）の扱いが抜けている。
- should-fix：S1（判定の文を変えうる読み方は改定14として承認を受ける）、S2（3-9の照らしを道具の1つの関数にし、driver・`localize`・`submit-plan`が呼ぶ。check3は3-9を通らない）、S3（test_q2_job.pyの`measured`はmodule scope）、S4（AllocTRESの二重、`sbatch --parsable`、測らずに終わったjobの出し直しの上限、`stop.j`がnull、check3に門をかけない、`run`と`again`を1つに）、S5（「行えなかった」の書き分け、UTC）、S6（14-8のJSONはresults/にcommitした本番の出力、「出ない」のときのキーの欠け、`includes_1`を正とする、場合2の決まらないときの`pair_tokens`）、S7（非有限の値は`write_ledger`がnullにして`nonfinite_fields`に書く）、S8（集め方の記号、重み、中央値）、S9（driverのSHA-256・`tree_clean`・commitの照らし）、S10（hard linkの前試し、`localize`の続きから、x86_64での拒み、3-9を飛ばすのは`--cluster deltaai`だけ）、S11（使わない測りとq2chkもW&Bへ、check3が通らないとき、改定12の19）。
- 確かめた事実：F1〜F14は合う（F5はtest_q2_job.pyの`measured`が抜け、F10は「出ない」ときのキーの欠けが抜け）。S3とS7はチャットのClaudeもコードで確かめた（test_q2_job 562〜577行、track3_ledger 102〜107行）。

### 7-2 直した決め
- M1・S4(f)：
  - 投入のmodeは`run`1つにする（組を引数に取らない）。`run`は、まだ出していない組の最初の投入と、D8の測り直しを、規則だけで決めて出す（人が選ばない）。
  - 道具が「出せる組がなく、Q2のjobもqueueにない」と判断したら`settled`を、期限（2026-12-01T04:59Z）の後なら`closed`を、`submit_log.jsonl`に1回だけ書く。その時の組ごとの測りの一覧（フォルダ、job id、状態、止まった理由とj、skip、終わりの時刻）を入れる。その後は何も出さない。
  - `aggregate`は、戻した`submit_log.jsonl`に`settled`か`closed`の行がちょうど1つあり、戻した記録がその一覧と合うときだけ値を出す。使う測りはその一覧のものだけ。出力のJSONに時刻を入れない（同じ入力なら同じSHA-256、W&Bのidも同じ）。`upload`は`aggregate`の出力だけを受ける。
  - Q2の点の記録は、`aggregate`の前に人が開かない（改定14の変更）。
- M2：道具に、組の測りの並びを照らす関数を1つ置き、`submit-plan`・`settle`・`aggregate`が呼ぶ。測りは`points_dir`のnの順。各測りのjob idが投入の記録にある。最後でない測りは`stopped`か、`running`のままjobが終わったもの。`complete`は最後の1つだけ。skipは、直前の2つの測りがともに`stopped`の`nan`で同じj（nullでない）のときだけ、そのjだけ。測り直しは、1回目（skipなし）と、その条件での2回目（skipあり）まで。外れた組は「使わない（測り直しの規則と合わない）」。
- M3：`select --final`は14組を最後まで見る。runが変わった組は`selected: false`と理由を書き、ほかの組は進める（その組はQ2では「出ない」）。普通の`select`は11/26の`--final`まで走らせない（今、Anvilの`$PROJECT/q2/select/`に`q2_*.json`がないことをユーザーに確かめてもらう）。
- M4：(a) 14-8の印（条件の`marks`、1×・4×の点の状態と印、bootstrapの`failed_mark`、`undefined_counted_as_1`）を比べ方2・3の行と主の判定に並べる。(b) 案1：`t12s33_result.json`の`sigma_hat_tables`（Noneでなければ）のR14の行のρ_meas・b_cの比で、比べ方3の判定を出し直し、変わる行に「σ̂で判定が変わる」の印を付ける（主の判定はσ＝0.0013のまま）。改定13の9の「このJSONだけ」の読み方として改定14に書く。理由：816行の目的（σの感度）は、ρ_measの区間を使うQ2の主の判定にこそ要る。
- S1：判定の文を変えうる読み方と、点の記録を開かない変更は、改定14としてtodo12.mdに入れ、ユーザーの承認を受ける（0節の「承認は要らない」を外す）。2部bの実装（判定に触れない）は承認を待たずに進め、1部の追加（aggregate・upload）のspecは改定14の承認の後に書く。
- S2：照らしの関数`final_chain`を道具に置き、driver（3-9）、`localize`（書いた後）、`submit-plan`（出す前）が呼ぶ。テストは`select --final`→`stage-transfer`→`localize`→driverの`run()`を本物の出力でつなぐ（aggregateまでのつなぎは1部の追加のテスト）。
- S3：`measured`のfixtureの`mp`にも`BLOCK0_SHA256=None`を入れてよい。
- S4：(a) AllocTRESは`gres/gpu=<n>`を使い、なければ`gres/gpu:<型>=<n>`（足さない）、どちらもなければ1。(b) job idは`sbatch --parsable`で取る。投入済みかは、投入の記録とsacctのjob名の両方で見る。(c) 測らずに終わったjobの出し直しは、組ごとに2回まで。(d) `stop.j`がnullなら「同じj」としない。(e) `check3`には門をかけない（`submit-plan`を通さない）。
- S5：値が出なかった組は、期限なら「12/5までに行えなかった（期限）」、上限なら「12/5までに行えなかった（GPU時間の上限）」（投入の記録で決める）。時刻はUTCに直して比べる。
- S6：(a) 14-8のJSON（`t12s33_q2_input.json`と`t12s33_result.json`）は、repoの`results/`にcommitした本番の出力を、cleanなHEADで読む。(b) `b_hat`・`rho_meas`は`value`で分けて読む（「出ない」のときは`tokens`・`interval`・`includes_1`がない）。`b_hat.interval`は1×の単位。(c) 向きの「区間が1を含むか」は`includes_1`を正とし、区間から出した結果と違えば止める。`"-inf"`は拒む。(d) 比べ方2の組の倍率には`cbs.status`を並べる。
- S7：使う形の値のパスが点の記録の`nonfinite_fields`にあれば「無効（非有限）」。飛ばした点は`cluster`がないので、クラスタはledgerと飛ばしていない点で見る。
- S8：集め方の記号をG0（主）・G1〜G5にする。重みのb_jはその形の値。中央値は偶数個なら中の2つの平均。
- S9：使う測りのdriverのSHA-256がaggregateのHEADのdriverと同じで14組で同じ（違えば使わない）、`tree_clean`が真（偽なら使わない）、commitが14組で同じ（違えば印）。DeltaAIのcloneは、check3から11/30まで動かさない。
- S10：hard linkは11/26の前に試す（`stat`で`$PROJECT/checkpoints`と`$PROJECT`の装置番号、`$PROJECT`の中で小さなファイルのlink）。`localize`は組ごとに書き、すでに書いた組はハッシュを計算し直さない（止められても続きから）。`localize`は`uname -m`がaarch64でなければ拒む。driverが3-9を飛ばすのは`--cluster deltaai`のときだけ（`localized`があり`--cluster`がdeltaaiでなければ`stop: check`）。
- S11：`upload`は使わない測りとq2chkの測りも、印を付けて送る。check3が通らなければ、原因を切り分けて直し、mergeしてcheck3をやり直す（通るまで本番を出さない）。改定12の19は結果の読み方の文で行い、道具では行わない。
