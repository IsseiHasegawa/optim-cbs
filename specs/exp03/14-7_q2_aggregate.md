# spec 14-7（1部の追加）：Q2の集計（`aggregate`）と送り（`upload`）

- 版：改訂0（2026-11-23、比較実験のチャットのClaude）。
- 事前登録：todo12.mdの改定12（「Q2の事前登録」の節）、改定13の9、改定14（「Q2の集計の読み方と細部」の節。2026-11-23 02:41 ESTユーザー承認。このspecと同じcommitでtodo12.mdに入れる）。このspecと事前登録が食い違えば、事前登録が優先する。食い違いを見つけたら、実装を止めて報告する。
- 決めの記録：`specs/exp03/14-7_q2_part2b_decisions.md`の3節（A1〜A15、U1）と7節（7節が3節より優先する）。決めの記録と改定14が違う所は、改定14が優先する（改定14の位置づけ）。
- 前のspec：1部（`specs/exp03/14-7_q2_part1.md`）、2部a、2部b（`specs/exp03/14-7_q2_part2b.md`。8-3の`measurement_sequence`、8-5の`settled`・`closed`の行、12節の改訂1）。
- Q2の場所（改定12の14、2部bの12節の7）：DeltaAI。改定12の14は「2026-11-23 12:00 ESTの時点で決める。DeltaAIでQ2の確かめのjobが通っていればDeltaAI」。DeltaAIの確かめのjob（`q2-check` 3631023、`q2-check2` 3631026、本番の前の`q2-check3` 3662103。どれもCOMPLETED、exit 0）は12:00 ESTより前に通っているので、12:00 ESTの時点の答えはDeltaAIで決まっている（この文は2026-11-23 03時台ESTに書いた）。改定12の17の11/25 12:00 ESTの門も通っているので、本番は①②③のすべて。
- 値：このspecを書いた時点で、3-2・3-3のloss・K、Q2の推定の値は、誰も見ていない。`aggregate`は、改定14の3のとおり、`settled`か`closed`の行が書かれた後に、門（2節）を通ってから初めて、3-3の14組の点の記録と測りのledgerを読む。

## 0. 範囲と変えないもの
- 新しいファイル：
  1. `scripts/track3_cmp_q2_aggregate.py`（命令`aggregate`・`upload`）
  2. `tests/test_q2_aggregate.py`
  3. このspec：`specs/exp03/14-7_q2_aggregate.md`
- 変えるファイル：
  - `experiments/exp03_track3_baseline/todo/todo12.md`：改定14を入れる（依頼の文の手順のとおり。(A)と(B)の文を変えない）。
  - README：道具の行を足すだけ。
- 変えないもの：
  - `scripts/track3_cmp_q2.py`、`scripts/track3_cmp_q2_probe.py`、`experiments/exp03_track3_baseline/todo12_q2_job.sbatch`、`experiments/exp03_track3_baseline/todo12_q2_submit.sh`（DeltaAIのcloneは`6160c90`のまま11/30まで動かさない。driverのSHA-256は`aggregate`が照らす）。
  - 14-8の道具（`scripts/track3_cmp_t12s33_fit.py`）と14-8のspec。
  - spec 14-6の0節の12のファイル（`track3_cmp_ledger_t12s33.FROZEN`。`6160c90`と同じ）、27のファイル（`track3_cmp_s31.SWITCH_FILES`、`c3e6025`）、4つのファイル（`53afcca`）。
  - 共有のコード（`scripts/track3_cbs_probe.py`、`scripts/track3_cbs_estimators.py`、`scripts/track3_muonh_composite.py`）、既存のテスト、CLAUDE.md。
- 読み込んで使うもの（変えない）：
  - `track3_cmp_q2`（以下Q）：`places`、`points_dirs`、`measured`、`measurements_of`、`ledger_of_points`、`measurement_sequence`、`final_chain`、`read_final`、`read_submit_log`、`submit_log_path`、`choose`、`sha256_of`、`is_production`、`GROUPS`、`CHECK_GROUPS`、`ORDER`、`DEADLINE`、`FIXABLE`、`FINAL_NAME`、`Refused`、`ToolError`。
  - 共有の`track3_cbs_probe.level_mean`。
  - driver（`track3_cmp_q2_probe`）の`lr_mult`と`BLOCK0_SHA256`。
  - 14-8の道具（`track3_cmp_t12s33_fit`）の`squeue_text`、`queue_has_t12s33`、`check_out_dir`。
  - `track3_cmp_t12s33_plan.CUTOFF`。

## 1. 起動
- Anvilのloginノード、道具のclone（clean。14-8の本番の出力をcommitした後のmainのcommit）で：
  - `PROJECT=<AnvilのPROJECT> python scripts/track3_cmp_q2_aggregate.py aggregate --measured <dir> --t12s33 <dir> --out-dir <dir>`
  - `PROJECT=<AnvilのPROJECT> WANDB_DIR=<dir> python scripts/track3_cmp_q2_aggregate.py upload --from <dir>`
- `--measured`：測ったクラスタの`$PROJECT`と同じ形の写し。DeltaAIの`$PROJECT/q2/`と`$PROJECT/ledger/runs_q2/`をGlobusでAnvilの`$PROJECT/q2_deltaai/`に戻したもの（2部bの9節の3）。`Q.places(<dir>)`で読む。
- `--t12s33`：repoの中のフォルダで、14-8の本番の出力`t12s33_q2_input.json`と`t12s33_result.json`を持つもの（`experiments/exp03_track3_baseline/results/`の下）。
- exit：0（書いた）、2（門で拒んだ。何も書かず、点の記録を開いていない）、1（門の後の失敗。何も書かない）。拒みと失敗の文は1行で、jのほかの数、パス、値を出さない（2部bと同じ。門の後の思いがけない例外は型の名前だけ）。

## 2. 門（`aggregate`。上から順に照らし、最初に外れたもので拒む）
- ここまで、3-3の14組の点の記録、driverのlog、測りのledgerを開かない（改定14の3）。
1. `PROJECT`がある。
2. 時計とsqueue：`main()`が時計（UTC）を1回、14-8の`squeue_text()`を1回読み、関数に渡す（関数の引数だけをテストが置き換える）。今の時刻＞`PL.CUTOFF`。squeueが成功し、`queue_has_t12s33`が偽（Noneは失敗）。置き換えたときに、`PROJECT`か`--measured`が本番の場所（`Q.is_production`）なら拒む。
3. 作業ツリー：repoの`git status --porcelain`が空で、HEADが40桁（repoのパスは、14-8と同じく関数の引数でテストが置き換えられる）。
4. 14-8の出力の置き場所：`--t12s33`の2つのファイルがあり、`experiments/exp03_track3_baseline/results/`の下にあり、HEADで追跡されていて（`git ls-files --error-unmatch`）、中身が`git show HEAD:<path>`のバイトと同じ。
5. 14-8の出力の中身（改定14の1、決めの記録7-2のS6）：
   - `t12s33_q2_input.json`：`conditions`がリストで、`(method, beta)`が4手法×3つのβ（`95`・`975`・`929`）をちょうど1回ずつ持つ。`check inputs`の出力（`value`が「出ない」）は拒む。
   - `t12s33_result.json`：`sigma_hat_tables`の鍵があり、Noneか、`r14`が12行（`(method, beta)`が4手法×3つのβ）のリストを持つ表。
   - どちらにも文字列`"-inf"`があれば拒む。`"+inf"`は∞として読む。
   - `rho_meas`と`b_c_ratio`（Q2の入力の各条件と、σ̂の表のR14の行）で、`interval`があるのに、`includes_1`が`interval[0] ≤ 1 ≤ interval[1]`と違えば拒む。
6. `--out-dir`：14-8の`check_out_dir`と同じ（gitの作業ツリーの外で、ないか空のフォルダ）。
7. Anvilの`$PROJECT/q2/select/_final.json`が最後の選び（`Q.read_final`）。
8. `--measured`の`q2/submit_log.jsonl`（`Q.read_submit_log`）：`outcome`が`settled`か`closed`の行がちょうど1つあり、その行の`cluster`が`deltaai`で、`groups`が14組（`Q.ORDER`）をすべて持つ。その行より後に`submitted`の行がない。
9. `--measured`の`q2/select/_final.json`のバイトが、Anvilの`_final.json`と同じ。
- 門を通った後で初めて、3-3の14組の点の記録と測りのledgerを読む。

## 3. 組ごとの使う測り（改定14の4・5、2部bの8-3・8-5、決めの記録のA2・A3と7-2のS9）
- 14組を`Q.ORDER`の順に照らす。外れた組は「使わない」とし、理由（値なし）を書いて、ほかの組を続ける。settledかclosedの行の、その組の項目を以下「行の組」と呼ぶ。
1. 選び：行の組の`selected`が真。偽なら、理由は「選ばれていない」と、Anvilの`_final.json`のその組の`reason`。
2. 測りの並びを照らし直す：`Q.measurement_sequence(組, Q.measurements_of(Q.places(--measured), 組), <その組のsubmittedの行のjob id>, ended, (), <その組のsubmittedの行のjob id→skip>)`。`ended(job)`は、行の組の`measurements`でそのjobの`state`が`running`なら偽、ほかは真。返った`measurements`を行の組の`measurements`と比べる：
   - 数と、各測りの`dir`・`n`・`job_id`が同じ。
   - 行で`running`でない測りは、`state`・`stop_code`・`stop_j`・`skip_j`・`end_time`も同じ。
   - 行で`running`の測り（`closed`の行にだけある）は比べず、使わない。
   - 合わなければ「使わない（記録が測りの一覧と合わない）」。
3. 使う測り：行の組の`ok`が真で、行の組の`measurements`の最後の`state`が`complete`なら、その測り。そうでなければ「使わない」。理由：
   - 行の組の`reason`が`not submitted: GPU hours cap`：「12/5までに行えなかった（GPU時間の上限）」。
   - 次のどれか：「12/5までに行えなかった（期限）」と、行の組の`reason`。
     - 行の組の`reason`が`not submitted: after the deadline`。
     - `closed`の行で、最後の測りが`running`。
     - `closed`の行で、行の組の`reason`が`Q.FIXABLE`のどれかか`chain: `で始まる（期限までに直されなかった組）。
   - `ok`が偽：「測り直しの規則と合わない：」と行の組の`why`。
   - そのほか：行の組の`reason`（例：`jobs ended without measuring`、`no more measurements (spec 14-7 part 1 D8)`）。
4. 期限（改定14の2・5）：使う測りのledgerの`end_time`（offset付き）をUTCに直し、`Q.DEADLINE`（2026-12-01T04:59Z）より後なら「12/5までに行えなかった（期限）」。その測りの値は計算せず、並べない。
5. 記録の鎖：
   - Anvilの`q2/select/<組>.json`がある。そのSHA-256と`run_id`が、Anvilの`_final.json`の組の`select_sha256`・`run_id`と同じで、`selected`が真。
   - 選び直し：`Q.choose(組, Anvilのplan, Anvilのruns)`のrunの`run_id`が、中身の`run_id`と同じ。
   - `--measured`の`q2/select/<組>.json`：`localized`があり、`localized.from_sha256`がAnvilの中身のSHA-256、`localized.final_sha256`がAnvilの`_final.json`のSHA-256。`run_id`が同じ。8点の`j`・`s`・`sha256`（両方に`bytes`があれば`bytes`も）が、Anvilの中身の8点と同じ（`from_sha256`は`localize`が書いた値なので、中身そのものを比べる）。`Q.final_chain(組, その中身, --measuredのselect)`が通る。
   - 使う測りのledger（`Q.ledger_of_points`）：`status`が`complete`。`select_sha256`が`--measured`の中身のSHA-256。`run_id`が同じ。`reselect`が`skipped (final)`で、`final_sha256`がAnvilの`_final.json`のSHA-256。`block.sha256`と`block0_sha256_constant`がdriverの`BLOCK0_SHA256`。`measure_halves`が真。`tree_clean`が真。`cluster`が`deltaai`。`driver_sha256`が、`aggregate`のHEADの`scripts/track3_cmp_q2_probe.py`のSHA-256。
   - 点の記録：使う測りのフォルダの記録が`j1`〜`j8`のちょうど8つ（`Q.measured`）。各記録の`group`・`run_id`・`j`・`s`・`save.sha256`がAnvilの中身と同じ。`job_id`・`driver_sha256`・`commit`が使う測りのledgerと同じ。飛ばしていない点の`cluster`が、ledgerの`cluster`と同じ（飛ばした点は`cluster`を持たない。決めの記録7-2のS7）。
   - どれかが外れたら「使わない」。理由は外れた照らしの名前（例：「記録の鎖：測ったクラスタの中身の8点がAnvilの中身と違う」）。
- 使う測りのある組の`commit`（ledger）が全部同じでなければ、すべての比べ方に「測りのcommitが組で違う」の印を付ける。

## 4. 点と値（改定12の9・12、改定14の6、決めの記録のA4）
- 形と値の場所（`<部>`は`whole`・`first_half`・`second_half`。単位は系列、tokensは×1,024）：
  - `muonh_up`：`estimates.<部>.muonh_up.b_seq`（n・mは同じ所の`n`・`m`）。
  - `s1_d0`：`estimates.<部>.s1.d0.b_s1_seq`（n・mは`estimates.<部>.s1.d0.n`・`m`）。
  - `s1_di`：`estimates.<部>.s1.di.b_s1_seq`。
  - `muonh.up`・`muonh.lo`・`muonh.d0t0`・`muonh.dit0`：`estimates.<部>.muonh.<形>.b_muonh_seq`。
- 主の形：MuonHの組は`muonh_up`と`s1_d0`、ほかの組は`s1_d0`。ほかの形と、MuonH以外の組の`muonh_up`は、点の表（比べ方1）だけに並べる。
- 点の状態（形ごと、部ごと）：
  - 無効：全体では、記録の`invalid`が真（`--skip-j`で飛ばした点を含む）か、その形の値の場所が記録の`nonfinite_fields`にある。前半・後半では、`estimates.<部>.invalid`が真か、値の場所が`nonfinite_fields`にある（全体が無効なら前半・後半も無効）。
  - null：無効でなく、値がnull。
  - そのほか：値あり。
- LRの倍率：記録の`lr_mult`。飛ばした点（記録に`lr_mult`がない）は、driverの`lr_mult(s, K_run, cf)`で出す。cfは使う測りのledgerの`cooldown_frac`。
- 主（G0）：共有の`level_mean`をそのまま呼ぶ。点を`{"lr_mult": η, "status": 無効なら"invalid"ほかは"ok", "estimates": {"muonh": {"up": {"b_muonh_seq": 値かNone}}}}`に移し、`level_mean(点, "up")`を呼ぶ（どの形も同じ移し方。`muonh_up`が`LEVEL_FORMS`にないため）。除く理由は、LRの倍率→無効→nullの順に1回だけ数える（`level_mean`のとおり）。

## 5. 記録の集め方（改定12の10・11、改定14の7、決めの記録のA5と7-2のS8）
- 点の集まり：G0の点＝LRの倍率≧0.1で、無効でもnullでもない点。G1の点＝無効でもnullでもない点（LRの倍率では除かない）。
- G1：単純な平均（G1の点）。
- G2：重みつきの平均Σw_j b_j÷Σw_j、w_j＝1÷(1＋b_j÷B)。Bはその組のバッチの系列数（中身の`batch_tokens`÷1,024。1×は512）。G0の点。
- G3：Σn_j÷Σm_j（その形の`n`・`m`）。G0の点。
- G4：中央値（偶数個なら中の2つの平均）。G0の点。
- G5：比の幾何平均（比のときだけ）。共通のjごとの比b_j(x)÷b_j(基準)の対数の平均のexp。G0の点。比が0以下のjがあれば「出ない」。
- 記録：1点の寄与の最大の割合＝max b_j÷Σb_j（G0の点）。
- 比（比べ方3と、比べ方2の記録）：
  - どの集め方も、2つの組の両方でその集め方の点に入るj（共通のj）だけで作る。共通のjが4未満なら「出ない（共通のjが4未満）」。
  - G0〜G4は、共通のjでのその集め方の値の比。G0の値は、共通のjの点だけを`level_mean`に渡して出す。
  - 分子か分母が0以下なら「出ない（平均が0以下）」。
- 組の値（比べ方2）：G0の点が4未満なら「出ない（入る点が4未満）」。値が0以下なら「出ない（平均が0以下）」。

## 6. 前半の注記（改定12の6、改定14の8、決めの記録のA6）
- 組ごと、主の形ごとに、全体が無効でない点のうち、全体と前半の値がどちらもnullでなく、前半が無効でない点で、「前半÷全体」の中央値を取る。LRの倍率では除かない。
- ｜中央値−1｜＞0.10なら「probeの大きさに敏感（偏りの恐れ）」と注記する。点がなければ注記は「出ない」。判定は変えない。
- 後半は記録だけ（同じ作り方の「後半÷全体」の中央値を並べる）。

## 7. 比べ方1（決めの記録のA7）
- 測りごと（使う測り、使わない測り、確かめの組`q2chk_*`）に、点ごとの次の項目を並べる：j、s、進み（`progress`）、LRの倍率、無効・null・飛ばしの印、形と部ごとの値（系列とtokens）、probeのlossの平均、測った時刻（`measured_at`）、クラスタ、GPU。
- 使わない測りには理由、確かめの組には「確かめの組（段階1のB6）」の印を付ける。比べ方2・3と判定には使わない。
- 期限の後の測り（ledgerの`end_time`が`Q.DEADLINE`より後、または`closed`の行で`running`だった測り）は、点の値を計算せず、並べない（改定14の5）。その測りは、フォルダ名・job id・「期限の後の測り」の印だけを並べる。
- `q2_aggregate.json`の点には、記録の`estimates.<部>`の`simple`・`radial`・`width`・`kappa_w`・`kappa_stationary`もそのまま並べる（記録だけ。CSVには入れない。決めの記録のA4）。

## 8. 比べ方2（副。todo12.mdの830行、改定14の11、決めの記録のA8）
- 行：seed 1の12条件×推定量（MuonHは`muonh_up`と`s1_d0`、ほかは`s1_d0`）。
- 推定（tokens）＝G0の値×1,024。B̂＝14-8の`b_hat.tokens`（区間は`b_hat.interval`×`b_hat.unit_tokens`。`unit_tokens`が524,288であることを照らす）。
- 判定：
  - 推定÷B̂の点推定が[1/10, 10]なら「桁が合う」、外なら「桁が合わない」とし、値を書く。
  - B̂が「出ない」「範囲の外」なら判定を出さず、そう書く（14-8の`reason`も並べる）。
  - 組を使わない、組の値が出ないときも、判定を出さずに理由を書く。
- 記録：
  - 基準でないβの行に、基準のβの組との共通のjだけで作ったG0の値。
  - 実測CBSの組（`cbs.pair_tokens`＝[b, 2b]）があれば、[推定÷2b, 推定÷b]と推定÷(√2×b)。なければ「組がない」。`cbs.status`を並べる。
- 印（改定14の11）：14-8の行の`marks`、1×・4×の点の状態と印、`b_hat`の`failed_mark`・`undefined_counted_as_1`・`mark`。

## 9. 比べ方3（主の比べ方。todo12.mdの831〜835行、改定14の9・11、決めの記録のA9・A12）
- 行：手法×β（`975`・`929`）×予測×実測。
  - 予測：MuonHは`muonh_up`・`s1_d0`・κの比、ほかの手法は`s1_d0`・κの比。
  - 実測：主はρ_meas（`rho_meas`）、副はb_cの比（`b_c_ratio`）。
- ρ_est：G0の比（5節）。組は、その手法・βのseed 1の組と、その手法の基準のβ（`95`）のseed 1の組。
- κの比：κ^Nes_β÷κ^Nes_0.95。κ^Nes_β＝(1−β²)²＋(1−β)β⁴÷(1＋β)。式で出す（0.929で1.5193、0.975で0.4566【計算】。テストで4桁を照らす）。κの行は測りに依らない（組を使わなくても出る）。
- 判定を出さないとき（理由を書く）：
  - 実測が「出ない」「範囲の外」（14-8の`reason`も並べる）。
  - ρ_estが出ない（2つの組のどちらかを使わない、共通のjが4未満、平均が0以下）。
  - 2つの組を測ったクラスタが違う：「出ない（クラスタが混ざる）」（todo12.mdの840行）。
- 向き（改定14の9）：
  - 実測の`includes_1`がnullかない：「実測の向きが決まらない（区間がない）」。
  - `includes_1`が真：「実測の向きが決まらない」。
  - そうでなくρ_est＝1：「推定の向きがない」（「向きが合う」にも「向きが逆」にも数えない）。
  - `interval[0]`＞1でρ_est＞1、または`interval[1]`＜1でρ_est＜1：「向きが合う」。それ以外：「向きが逆」。
- 倍率：ρ_est÷実測の点推定が[1/2, 2]なら「2倍以内で合う」、外なら「2倍を超えてずれる」とし、値を書く。実測の区間も並べる。
- 頑健さ（改定12の11、改定14の7）：κの行を除く推定量の行で、実測の2つともについて、G1〜G5のρ_estで向きと倍率を出し直す。1つでもG0と違うか、G0で判定が出るのにどれかで出なければ、「集め方によって判定が変わる（頑健でない）」の印を付ける。外れ値は除かない。
- σ̂（改定14の1・11）：`t12s33_result.json`の`sigma_hat_tables`がNoneでなければ、その`r14`の同じ手法・βの行の`rho_meas`・`b_c_ratio`で、同じ規則で判定を出し直す。向き・倍率・判定の有無のどれかが変われば「σ̂で判定が変わる」の印を付け、σ̂での判定も並べる。主の表と主の判定は、σ＝0.0013のまま。σ̂の表にその行がなければ「σ̂の表に行がない」の印。
- 印（改定14の11）：14-8の行の`marks`（806行の「4×のLRがβから移した値」など）、1×・4×の点の状態と印（その手法・βと基準のβ）、実測の`failed_mark`・`undefined_counted_as_1`・`mark`（「点推定が区間の外」）。

## 10. 主の判定（todo12.mdの836行、改定14の10、決めの記録のA10）
- 入力：MuonH×{`975`, `929`}×`muonh_up`×ρ_measの2行。
- どちらかの行が判定を出さなければ、主の判定は「出ない」とし、行ごとの理由を書く。
- 2行とも「向きが合う」なら「𝔅_MuonHは、βを変えたときの実測（ρ_meas）の向きを予測した」。さらに2行とも「2倍以内で合う」なら、「倍率も2倍以内で予測した」を足す。
- それ以外は、2行の向き（合う・逆・決まらない・推定の向きがない）と倍率の判定を並べ、それぞれの数を書く。
- 2行のどちらかに頑健でない印があれば、「集め方によって判定が変わる（頑健でない）」を添える。σ̂の印と、commitの印も添える（主の判定の文は変えない）。
- S1、κの比、ほかの手法、b_cの比は副で、主の判定に使わない。

## 11. 𝔅_MuonHとS1の比べ（副。todo12.mdの837行、決めの記録のA11）
- 2水準（`975`・`929`）のそれぞれで、`muonh_up`と`s1_d0`の｜log₂(ρ_est÷ρ_meas)｜と、その小さい方を書く。
- 次をすべて満たすときだけ、「〜の方がβの変化をよく表した」と書く：2水準とも同じ推定量が小さい、その推定量の向きが2水準とも「向きが合う」、ρ_measの区間が2水準とも√(ρ_est(`muonh_up`)×ρ_est(`s1_d0`))を含まない。それ以外は値を並べるだけ。
- ρ_measが「出ない」「範囲の外」の水準があるか、どちらかのρ_estが出なければ、この比べは書かない（理由を記録する）。

## 12. seed 2・3とクラスタ（todo12.mdの835行、改定12の13、決めの記録のA13）
- MuonHの基準のβのseed 1〜3（`q2_muonh_95_s1`・`_s2`・`_s3`）：G0の`muonh_up`・`s1_d0`の値と、出た値の最小〜最大（「推定値の幅」）。判定に使わない。出ないseedは理由を書いて除く。
- クラスタ：14組の使う測りのクラスタ（ledgerの`cluster`）の一覧。

## 13. 出力（決めの記録のA1と7-2のM1、改定14の13）
- `--out-dir`に6つを、すべて計算し終えた後に、排他的に（`open(…, "x")`）書く：
  1. `q2_aggregate.json`：すべて（入力、settled・closedの行の要約、組と使う測りと理由、点、集め方、注記、比べ方1〜3、主の判定、S1との比べ、seed、クラスタ、印）。
  2. `q2_points.csv`：測り×j×部×形の長い表（7節の項目）。
  3. `q2_levels.csv`：組×形×集め方（値〔系列・tokens〕、点の数、除いた理由ごとの数、出ないときの理由、1点の寄与の最大の割合、前半の注記）。
  4. `q2_comparisons.csv`：比べ方2・3の行（値、区間、判定、理由、印、頑健さ、σ̂）。
  5. `q2_summary.txt`：画面の行（14節）。
  6. `manifest.json`：入力（パスとSHA-256）、1〜5のSHA-256、HEAD、spec。
- 時刻を入れない（同じ入力なら同じバイト。テストで照らす）。JSONは`allow_nan=False`、＋∞は`"+inf"`、`ensure_ascii=False`、`indent=1`。並びは`Q.ORDER`、測りのn、j、決まった形・部・集め方の順。
- 入力として記録するもの：14-8の2つのファイル、Anvilの`_final.json`、14組のAnvilの中身、`--measured`の`_final.json`と中身、`submit_log.jsonl`、読んだすべてのledgerと点の記録、HEADの`scripts/track3_cmp_q2_probe.py`。
- `aggregate`が最初に出力を書き終えたら、その出力をrepoの`experiments/exp03_track3_baseline/results/todo12_q2/`にcommitする（改定14の13。道具の外の手順、18節）。

## 14. 画面（決めの記録のA15）
- 門で拒むとき：`aggregate: refused: <理由>`の1行だけ。
- 書いた後（約30行）：入力の主なSHA-256（14-8の2つ、Anvilの`_final.json`、`submit_log.jsonl`）、settledかclosedか、使わない組と理由、比べ方3の行（推定量、β、ρ_est、実測、向き、倍率、印の有無）、主の判定、書いた6つのファイルのSHA-256。

## 15. `upload`（決めの記録のU1と7-2のS11）
- 門：2節の2（時計とsqueue）と同じ。`WANDB_DIR`がある。`--from`の`manifest.json`のSHA-256で1〜5の出力を照らし、違えば拒む。`upload`は`--from`のファイルだけを読む。
- W&Bのproject `soap-cbs-t12q2`。runは次の2種類で、どれも`resume="never"`（同じidがあれば送らずに止まる）：
  - 点の表の測りごとに1つ。名前は測りのフォルダ名（組、測り直しなら`_r<n>`、確かめの組）。id＝`<フォルダ名>-<q2_aggregate.jsonのSHA-256の先頭8>`。
  - まとめのrun 1つ。名前とid＝`q2-aggregate-<同じ8>`。
- 測りのrun：
  - 期限の後の測り（7節）は、値を送らない（configと印だけ）。
  - config：中身（3-3のrun_id、手法、β、seed、K_run、batch_tokens）、測り（job id、クラスタ、GPU、commit、driverのSHA-256、区画のSHA-256）、使ったか・使わない理由・確かめの組の印。
  - step＝jで、s、進み、LRの倍率、形と部ごとのb（系列・tokens。nullは送らない）、無効の印、秒。
- まとめのrun：主の判定、比べ方2・3の表（`wandb.Table`）、6つのファイル（artifact、type `q2-aggregate`）。

## 16. テスト（`tests/test_q2_aggregate.py`。CPUだけ。ネットワーク、本物の`$PROJECT`、W&Bの通信なし。W&Bは模す）
1. 門：2節の1〜9のそれぞれで拒む（exit 2、何も書かない、文にjのほかの数・パスがない）。拒むとき点の記録を開かないこと（3-3の組の点の記録を読む関数が呼ばれない）。
2. 使う測り：
   - settledで最後が`complete`→使う。
   - closedで最後が`running`→「期限」。closedで`complete`でも`end_time`が期限の後→「期限」。どちらも、その測りの点の値が6つの出力にもuploadにも出ないこと（印だけ）。
   - `reason`がGPU時間の上限→「GPU時間の上限」。closedで`reason`が`not localized`→「期限」。選ばれていない組（`_final.json`の理由が並ぶ）。`ok`が偽。
   - 行の後にledgerが変わった（例：`end_time`）、測りのフォルダが行より多い→「記録が測りの一覧と合わない」。
   - nanで2回止まった後の3つ目（skipあり）→使い、飛ばしたjが無効。
3. 記録の鎖：3節の5の照らしのそれぞれを1つずつ外し、その組だけが使わないになり、理由が書かれ、ほかの組は使われること。とくに、`from_sha256`は合っているのに8点の`s`か`sha256`が違う中身。commitが組で違うときの印。
4. 値：形ごとの値の場所。無効（`invalid`、飛ばした点、`nonfinite_fields`）、null、前半・後半の無効。飛ばした点のLRの倍率（ledgerの`cooldown_frac`とdriverの`lr_mult`）。G0が、同じ点で直に呼んだ`level_mean`と同じ値と数を返すこと。
5. 集め方：G1〜G5と1点の寄与の最大の割合を手で計算した値と照らす。共通のjが4未満、平均が0以下、G5で比が0以下のj。
6. 前半の注記：0.10の境（0.11で付く、0.09で付かない）、前半が無効の点を除く、点がない。
7. 比べ方2：[1/10, 10]の内と外、B̂の「出ない」「範囲の外」、組の倍率、「組がない」、点が4未満、推定が0以下。
8. 比べ方3：
   - 向き：`includes_1`が真・偽・null・ない、ρ_est＝1、区間が1の上・下。
   - 倍率：境（ちょうど2と1/2は「2倍以内で合う」）。
   - 実測の「出ない」「範囲の外」、クラスタが混ざる、κの比の値（1.5193、0.4566）。
   - 頑健さ：G1〜G5の1つで向きが変わる、1つで出ない。
   - σ̂：Noneのとき印がない、あって判定が変わるとき印、行がないとき印。
   - 14-8の印がそのまま並ぶこと。
9. 主の判定：「向きを予測した」「倍率も2倍以内で予測した」、どちらでもない（数を書く）、「出ない」（行ごとの理由）、頑健でない印を添える。
10. 𝔅_MuonHとS1の比べ：すべての条件を満たすときだけ書くこと。条件を1つずつ外すと書かないこと。ρ_measが出ない水準があると書かないこと。
11. seedの幅：出ないseedを除くこと。
12. 出力：6つのファイル。2回走らせて同じバイト（時刻がない）。`manifest.json`のSHA-256。`"+inf"`。NaNがない。
13. 画面：門で拒むときの1行。書いた後の行に、14節の項目があること。
14. `upload`：`manifest.json`と合わないと拒む。runの名前・id・`resume="never"`。同じidがあれば止まる。使わない測りと確かめの組の印。
15. つなぎ：2部bのつなぎのテストと同じ作り（模した3-3の記録→`select --final`→`stage-transfer`→`localize`→driverの`run()`、小さなモデル、`--cluster deltaai`）に、投入の記録の`submitted`の行と`submit-log --settle`（模したsacct）を足し、`aggregate`まで通す。組が使われ、値が点の記録から出ること（直に呼んだ`level_mean`と同じ）。

## 17. 受け入れ
- `pytest tests/`：新しいテストがすべて通り、失敗は前と同じ（`tests/test_cmp_s31.py`の15本）だけ。
- `git diff --name-only <mergeの前のmain> HEAD`が、0節の新しいファイルの3つと、todo12.md、READMEだけ。
- 0節の変えないものが、`6160c90`（12のファイル、`track3_cmp_q2.py`、driver、jobと投入のスクリプト、14-8の道具）、`c3e6025`（27のファイル）、`53afcca`（4つのファイル）と同じ。

## 18. 走らせ方（11/26以後。参考。コマンドはそのときにチャットのClaudeが書く）
1. 14-8の本番の出力をcommitしたmainに、Anvilの道具のclone（`~/soap-cbs-t12tools`）を合わせる（jobのclone `~/soap-cbs-t12s33`には触れない）。
2. DeltaAIで`settled`か`closed`の行が書かれた後、Globusで記録を戻す（2部bの9節の3）。
3. `aggregate`を走らせる（`--out-dir`は作業ツリーの外）。拒まれたら、点の記録を開かずに原因を切り分ける（改定14の3）。
4. 出力の6つをMacに写し、SHA-256を照らして、Claude Codeが`experiments/exp03_track3_baseline/results/todo12_q2/`にcommitする（改定14の13）。
5. `upload`を走らせる。

## 19. 改訂1：飛ばした点の照らし（2026-11-23、実装中の問いへの答え。3節の5より優先する）
- 起きたこと：driver（`6160c90`の`scripts/track3_cmp_q2_probe.py` 703〜706行）は、`--skip-j`で飛ばした点の記録に、`driver_sha256`・`commit`・`cluster`・`lr_mult`・`estimates`を書かない。3節の5の文のとおりに照らすと、飛ばした点のある組（改定14の5で使える、nanで2回止まった後の3つ目の測り）が、いつも「記録の鎖」で使わないになる。
- 直し（3節の5の「点の記録」）：
  1. 飛ばしていない点：`group`・`run_id`・`j`・`s`・`save.sha256`がAnvilの中身と、`job_id`・`driver_sha256`・`commit`・`cluster`が使う測りのledgerと同じ。
  2. 飛ばした点（`skipped`が真）：`group`・`run_id`・`j`・`s`・`save.sha256`がAnvilの中身と、`job_id`が使う測りのledgerと同じ。`invalid`が真。`driver_sha256`・`commit`・`cluster`は求めない（あれば、ledgerと同じ）。
  3. 飛ばした点のjの集まりが、使う測りのledgerの`skip_j`とちょうど同じ。
- テスト（16節の2・3に足す）：nanで2回止まった後の3つ目（skipあり）の組が使われ、飛ばしたjが無効になること。飛ばした点のjの集まりが`skip_j`と違う組と、飛ばしていない点の`commit`がledgerと違う組が、使わないになること。

## 20. 改訂2：コードレビュー1の直し（2026-11-23。ほかの節より優先する）
1. closedの行で待っていた組（3節の2・3）：
   - 理由（3節の3）：`closed`の行で、行の組の`next`が`wait`で、`why`が`a job is waiting or running`か`a submitted job is not in sacct`なら、「12/5までに行えなかった（期限）」と`why`。`why`が`a job not in the submit record`のときも、使うかどうかは今のとおり行の組の`ok`と最後の測りで決める（`ok`が真で最後が`complete`なら使う）。その組には「投入の記録にないjobがあった（そのjobの測りは使わない）」の印を付ける。使う測りがなく`closed`の行なら、理由は「12/5までに行えなかった（期限）」と`why`。`closed`の行で`next`が`wait`でも、行の組の`ok`が真で最後の測りが`complete`なら、3節の3・4のとおり使う（期限は使う測りのledgerの`end_time`で見る。改定14の2）。この項目の理由は、使う測りがないときだけに当てる。
   - 並び（3節の2）：`closed`の行で、行の測りの一覧より後に増えた測りのフォルダは、行が書かれた後（期限の後）にできたものなので、「記録が測りの一覧と合わない」にしない。照らすのは行の一覧にある測りまでとし、増えた測りは「期限の後の測り」として、値を計算せず、並べず、送らない（7節・15節）。増えた測りのjobが、その組の`submitted`の行にないときも、増えた測りは「期限の後の測り」として扱い、組には「投入の記録にないjobがあった（そのjobの測りは使わない）」の印を付ける（使う測りは今のとおり行の一覧から決める）。`settled`の行で測りが増えていれば、今のとおり「記録が測りの一覧と合わない」。
   - 理由：行の一覧の外の手のjobは、改定14の5の使う測りの条件に関わらず、値を見て出したものでもない（改定14の3）。そのjobで組を使わないにすると、手のjobで正しく測れた組を落とせる道になるので、印だけを付ける。行の一覧の中に手のjobの測りがあれば、2部bの8-3の規則1で`ok`が偽になり、今のとおり使わない。
2. 戻した記録の欠け（門の後、点の値を計算する前）：行の各組の測りの一覧の各測りについて、`--measured`に、その測りのフォルダと、そのjobのledger（`<組>_j<job_id>.json`）があること。行で`complete`の測りは、写しのledgerの`status`も`complete`で、フォルダの点の記録（`Q.measured`）がj1〜j8のちょうど8つ（`Q.N_POINTS`。飛ばした点の記録も数える）であること（行の各測りの`n`は測りの番号〔`<組>`が0、`<組>_r<n>`がn〕で、点の数ではない）。欠けていれば、何も書かずにexit 1（`aggregate: failed: the returned records are incomplete: <組>`）。ledgerやフォルダがあって中身が違うときは、今のとおり、その組を使わない（「記録が測りの一覧と合わない」など）。行で`state`が`no-ledger`（`job_id`がnull）の測りは、写しにその測りのフォルダがあることだけを照らす（ledgerは求めない。その組は2部bの8-3の規則1で`ok`が偽なので、今のとおり「測り直しの規則と合わない」で使わない）。
3. 18節の2の後に足す手順：`aggregate`の前に、`scripts/track3_cmp_q2.py status`を2か所で走らせ、2つの出力が同じことを照らす。1つはDeltaAIの`~/soap-cbs-q2`で、`PROJECT`はDeltaAIの`$PROJECT`。もう1つはAnvilの道具のcloneで、`PROJECT`はAnvilの`$PROJECT/q2_deltaai`。`status`は組の名前と点の数だけを出し、値を出さないので、改定14の3で許される。
4. `upload`のやり直し（15節）：送り終えたrun（`run.finish()`が返った後）のidを、`$WANDB_DIR/q2_upload_<8>.jsonl`に1行ずつ足す（`<8>`は`q2_aggregate.json`のSHA-256の先頭8）。走らせ直すと、そのファイルにあるidのrunは送らずに飛ばし、画面に`already sent`と書く。そのファイルにないidで`wandb.init`が例外を出したら（同じidのrunがW&Bにある場合を含む）、今のとおり止まる（exit 1）。このファイルは6つの出力ではない。
5. `"-inf"`の照らし（2節の5）：`t12s33_q2_input.json`の全体と、`t12s33_result.json`の`sigma_hat_tables`だけを照らす（`aggregate`が読むのはそこだけ。改定14の1）。`t12s33_result.json`のほかの欄（`r_difference`など）の`"-inf"`では拒まない。
6. LRの倍率が出せない点（報告の7）：使う測りの点のLRの倍率が出せない（記録に`lr_mult`がなく、ledgerに`cooldown_frac`がない）ときは、exit 1にせず、その組を「記録の鎖：LRの倍率が出せない点がある」で使わない（ほかの組は続ける。決めの記録のA2）。
7. 境の比べ方：浮動小数の誤差で境が動かないよう、境の値とのちがいが相対で1e-9以内のものは、境と等しいとする。端を含む範囲（比べ方2の[1/10, 10]、比べ方3の[1/2, 2]）は境と等しい値を内に、前半の注記の「10%を超えて」（｜中央値−1｜＞0.10）は、境と等しい値を超えないとする（ちょうど1.1と0.9では付かない）。
8. 細部：
   - 記録する入力（13節）：`--measured`の中身は、あるものをすべて（14組と確かめの組）記録する（鎖まで進んだ組の分だけにしない）。
   - 書き出しの途中で失敗したら、その実行で書いたファイルを消し、exit 1（`--out-dir`に一部のファイルを残さない）。
- テスト（16節に足す）：
  - 1：closedの行で`wait`の組の理由。closedの行の後に増えた測り（値が出ないこと、submittedにないjobなら使わない）。
  - 2：ledgerかフォルダが欠けている、行で`complete`の測りが写しで`complete`でない、点の数が違う→exit 1で何も書かない。中身が違う→その組だけ使わない。
  - 4：途中で止まったuploadを走らせ直すと、送ったrunを飛ばして続きから送る。
  - 5：`r_difference`の`"-inf"`では拒まない。`sigma_hat_tables`の`"-inf"`では拒む。
  - 6：LRの倍率が出せない点の組だけが使わないになる。
  - 7：ちょうどの境（10、1/10、2、1/2、1.1、0.9）を、計算で作った値（誤差を含む）でも照らす。
  - 8：書き出しの途中の失敗で、ファイルが残らない。
  - レビューで弱いとされた所：門の外れを2つ同時に作り、先の方で拒むこと。期限のちょうど1秒前と1秒後。cooldownの途中（例：進み0.9、cf 0.2でLRの倍率0.5）の飛ばした点。期限の後の測りの値の目印を、すべての形と部で照らす。
