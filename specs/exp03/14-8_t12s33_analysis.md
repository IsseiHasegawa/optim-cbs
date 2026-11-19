# spec 14-8：TODO12 段階3-2・3-3の解析 ― K*・r(b)・実測CBS・比べ方・R14・3-2の揺れ

- 版：改訂0（2026-11-19、比較実験のチャットのClaude）。
- 決めの記録と独立レビュー（2回）：`claude/spec14-8_decisions_draft_2026-11-19.md`（6-2節・7節・8節が3節より優先する）。
- 事前登録：todo12.mdの「段階3-2・3-3」の節（647〜965行）と改定13（このspecの実装の前にmainに入れる）。このspecと事前登録が食い違えば、事前登録が優先する。食い違いを見つけたら、実装を止めて報告する。
- 行番号：このspecが指すtodo12.mdの行は、どれも966行より前（改定13で動かない）。
- 状態：3-2・3-3のloss・K、Q2の推定の値は、誰も見ていない。このspecは値によらない。

## 0. 範囲と、変えないもの
- 新しいファイル：
  1. `scripts/track3_cmp_t12s33_fit.py`（解析の道具）
  2. `tests/test_t12s33_fit.py`
  3. `experiments/exp03_track3_baseline/results/todo12_s33_marks.json`（中身は`{"marks": []}`。形は9節）
  4. このspec：`specs/exp03/14-8_t12s33_analysis.md`
- READMEは道具の行を足すだけ。
- 読み込むもの（写さない）：
  - `track3_sweep_plan`（P）：`ols`、`Fit`の`fieller`・`se_ln_kstar`・`at`・`kstar`、`TARGET`・`SIGMA`・`FINAL`・`BETA1_TODO8`。
  - `track3_cmp_t12s33_plan`（PL）：`counted`・`classify`・`Point`・`point_of`・`point_order`・`JOBS`・`METHODS`・`BETAS`・`BATCHES`・`X1`・`BASE_BETA`・`KMAX`・`CUTOFF`・`SELECT_SHA256`・`SELECT_COPY`・`LR_TABLE`・`ledgers`・`read_unstop`・`group_stops`・`check_lr_table`・`load_json`・`sha256_bytes`。
  - `track3_sweep_fit`：`fit_batch`・`chi2_sf`・`border_fit`・`border_values`・`r_name`（`quantiles`は家族Dに使わない）。
  - `track3_cmp_hparams`：Dangらの値（9節）。
  - numpyと標準ライブラリだけ（torch・scipyなし）。driverのモジュールは読み込まない（記録の形はこのspecの2・3節で決める）。
- 変えないもの：todo12.md、spec 14-6の0節の凍結するファイルと13節の3つのJSON（`1ad7d1f`）、27のファイル（`c3e6025`）、4つのファイル（`53afcca`）、共有のコード3つ、Q2のdriverと道具、既存のテスト、CLAUDE.md。

## 1. 起動と拒み
- 起動：`PROJECT=<dir> python scripts/track3_cmp_t12s33_fit.py --out-dir <dir> [--check-inputs]`。
- 本番（`--check-inputs`なし）：`main()`で今の時刻を1回だけ読み、`squeue -h -u <user> -o "%i|%j|%k"`を1回だけ呼び、本番の入力を開く関数に渡す。その関数は、入力のファイルを1つも開く前に次を確かめ、どれかなら`t12s33 fit: refused: <理由>`の1行でexit 2（理由に数字・パスを入れない）：
  1. 今の時刻が`PL.CUTOFF`（2026-11-26T04:59Z）以前（理由：`before the cutoff`）。
  2. 名前が`t12s33-`で始まるjob、またはcommentの2語目が`t12s33`のjobがある（`a 3-3 job is in the queue`）。
  3. `squeue`が失敗した（`squeue failed`）。
- 時刻と`squeue`の出力を差し替えられるのは、テストが呼ぶ関数の引数だけ。CLIにも環境変数にも置かない。差し替えの引数が渡され、かつ読む置き場所のどれかが本番の置き場所（`$PROJECT/ledger/runs_t12s33`、`$PROJECT/ledger/t12s33_plan`、`$PROJECT/runs/exp03/t12s33`）と`resolve()`で同じなら拒む。
- `--check-inputs`：確かめのjobの入力（`$PROJECT/ledger/runs_t12s33_check`、`$PROJECT/ledger/t12s33_check_plan`、`$PROJECT/runs/exp03/t12s33_check`。値を開いてよい）を読み、拒みを外す。読む置き場所のどれかが本番の置き場所と`resolve()`で同じなら拒む。記録はlabel `check`の`t12s33-check_j<job id>.jsonl`（`point_end`の行はない）。`counted`は`identity=False`（driverの確かめのjobと同じ）。2節のすべて（結び方・照らし・LRの表の照らし）を通す。runのある点だけを扱い、60点の表・3-2・比べ方・R14などは「出ない」でよい。出力の頭に`check inputs`と書く。
- `--out-dir`は、gitの作業ツリーの外で、ないか空のフォルダ（そうでなければ拒む。上書きしない）。

## 2. 入力、run、点
- 入力（本番）：
  - ledger：`$PROJECT/ledger/runs_t12s33/`（`PL.ledgers`。無効の印のあるものも読む）。
  - 計画の記録：`$PROJECT/ledger/t12s33_plan/`の`t12s33-<label>(r<n>)?_j<job id>.jsonl`（labelは`PL.JOBS`の6つ）。labelごとに(n, job id)の順に並べる（driverの`records_of_label`と同じ）。「後」「最後」は（labelの記録の順、行の番号）で決める。同じフォルダの`unstop.jsonl`（`PL.read_unstop`）。行の種類は`job_start`・`before`・`after`・`skip`・`point_end`・`group_stop`・`signal`・`resume_plan`・`exception`・`stale_lock`・`job_end`。知らない種類の行は読み飛ばし、種類ごとの数を出力に書く。
  - runのフォルダ：`$PROJECT/runs/exp03/t12s33/`（`counted`がlogを読む）。
  - LRの表と選択の写し：spec 14-6で凍結した版（`git show 1ad7d1ff43a63476437a7a994165fd18069e3a72:<PL.LR_TABLE>`、`…:<PL.SELECT_COPY>`）。選択の写しのSHA-256が`PL.SELECT_SHA256`と同じこと（違えば止める）。LRの表は`PL.check_lr_table`を通す。すべての`job_start`の`sha256["select"]`・`sha256["lr_table"]`と、すべてのledgerの`t12s33.lr_table_sha256`を、この版のSHA-256と照らし、違うものには印「LRの表の版が違う」を付ける（止めない）。
  - K_max：`PL.KMAX`。`job_start`の`k_max`（JSONでは文字列のキー、`k_max[str(batch)]`）が同じことを照らし、違えば印。
  - 印の一覧：作業ツリーの`experiments/exp03_track3_baseline/results/todo12_s33_marks.json`。作業ツリーがcleanであることを確かめ（違えば拒む）、HEADのcommitを出力に書く。
  - すべての入力（`git show`の中身を含む）のSHA-256を出力に書く。
- 各ledgerの`planned`：ledgerの`t12s33.plan_log`の`file`（走った時の絶対パスの文字列）と`line`（int、1から数える）で計画の記録の行を引く。`file`はファイル名で入力の計画のフォルダのファイルに結び、`Path(file).parent`が入力の計画のフォルダと`resolve()`で同じことを確かめる。行は、ファイルの中身を`splitlines()`した`lines[line-1]`。その行が`kind=before`で、`run_id`がledgerと同じで、ledgerの`t12s33.run_serial`（3桁の文字列）が`f"{serial:03d}"`と同じこと（`serial`はint）。どれかが違えば、値を計算する前にexit 2（取っ手〔job id、通し番号〕だけ）。
- 計画の記録の`before`の行のうちledgerのないrunも、runの表に入れる（数えない。理由「ledgerがない」）。
- 数えるrun：`PL.counted(rec, planned, ledger_dir, identity=True)`が真。L＝`float(rec["final_val_loss_text"])`。
- 照らし：同じ記録に同じ`serial`の`after`の行があるrunは、`after`の`outcome`が`counted`かと解析の`counted`を比べる。食い違えば（解析の偽の項目が`invalid`だけのときを除く）、値を計算する前にexit 2（取っ手と項目名だけ）。`after`の行がないrunは照らさず、印「afterの行がない」。
- 点：`planned`の`point`（`PL.point_of`）。3-2のrun：基準のβの1×の点で、`planned`の`slot`がF・S2・S3の数えるrun（K＝3,250。走らせ直しを含む）。
- 使わないrunの一覧：数えないすべてのrunに、取っ手、run_id、点、slot、purpose、`classify`の分け方（ledgerのあるrun）、`counted`の偽の項目名、`after`の`outcome`。

## 3. 点の状態と当てはめ（改定13の4）
- 数えるrunのある点（`P.decide`と同じ分け方。L＞3.28を上側、L≦3.28を下側）：
  1. 違うKが1つ（側はLの平均で決める）、または違うKが2つ以上ですべてのrunが同じ側：「はさめず」。上側で、K_maxのrunがあれば「はさめず（届かず）」。側を欄に書く。違うKが2つ以上なら、外挿のK*は記録だけ。
  2. 両側（違うKが2つ以上）：`P.ols`。β̂≧0なら「当てはめ不能」、Fieller区間（σ＝`P.SIGMA`）が有界なら「同定」、有界でなければ「未同定」。
- 数えるrunが0本の点：driverの記録から、上の行から順に、最初に当たる行で決める。「その点の最後の`point_end`」は、その点に`before`の行があれば最後の`before`の行より後の`point_end`のうち最後のもの（なければ「ない」）、`before`の行がなければその点の`point_end`のうち最後のもの。「labelの最後の記録」は、そのlabelの計画の記録を2節の順に並べた最後のファイル。

  | driverの記録 | 状態 |
  |---|---|
  | `counted`の偽の項目が`invalid`だけのrunが1本以上ある（無効の印がなければ数えるrunがある） | 誤りで無効 |
  | その点の最後の`point_end`の`state`が`time` | 時間で走らず |
  | 〃 `diverged_out` | 発散 |
  | 〃 `check_pending` | 確かめ未了 |
  | 〃 `incomplete`・`failed_wait` | 未完了 |
  | 〃 `stopped_wait`で、その点の最後のrunのrun_idが`unstop.jsonl`にない | 止めた組の点 |
  | （上のどれでもない。`stopped_wait`で止めが解かれた点も）そのlabelの計画の記録が1つもない（jobが始まらなかった） | 時間で走らず |
  | labelの最後の記録の`job_end`の`reason`が`time`・`cutoff`・`usr1` | 時間で走らず |
  | 〃 `group_stop`で、`PL.group_stops(ledger_dir, その組, unstop)`が空でない | 止めた組の点 |
  | 〃 `group_stop`で、空（止めが解かれた後に走らなかった） | 時間で走らず |
  | 〃 `job_stop`・`config` | 未完了 |
  | labelの最後の記録に`job_end`の行がなく、`signal`の行がある | 時間で走らず |
  | labelの最後の記録に`job_end`の行も`signal`の行もない（落ちた） | 未完了（印「job_endの行がない」） |
  | 上のどれでもない（最後の`point_end`の`state`が`decide`の状態、`job_end`が`done`など） | 未完了（印「表にない組み合わせ：<種類>」。止めない） |
- 根拠（driver `f0e477d`）：1本目が時間の規則で始められない点と、確かめ未了の点は、`before`の行なしで`point_end`（`time`・`check_pending`）が書かれ、jobは次の点へ進む。`decide`の状態の`point_end`は数えるrunがある点にしか書かれない（`k_rule`は点なしで呼ばない）。`group_stop`・USR1・打ち切りで止まるときと、分け方1・2・5・9でjobが止まるときは、その点の`point_end`は書かれない。同定でない点は、5〜7節でどれも「出ていない」と同じに扱われるので、この表は状態の名前だけを決め、判定を変えない。実装の前にdriverのコードで対応を確かめ、報告に書く。
- 印：数えるrunのある点にも、その点の最後の`point_end`の`state`（`why`が文字列ならその文、辞書なら`state`と`rule`だけ）、labelの`group_stop`の行、labelの最後の`job_end`の`reason`を並べる。最後の`point_end`の`state`が`P.FINAL`か`cannot_plan`で、主の状態と違えば並べる（driverの`decide`は3-2の枠を入れない）。
- 記録だけ（違うKが2つ以上の点）：`fit_batch`の出力（残差、残差のσ〔n≧3〕、3σを超える残差、K*の窓の当てはめ、3.29・3.27のK*）。

## 4. bootstrap（改定13の7）
- 家族：A（r(b)、BcritとB*の記録だけの区間、seed 20261025）、B（WD・Hyperball、20261026）、C（momentum、20261027）、D（R14・B̂・ρ_meas・b_c、20261028）。どれも10,000回。
- 家族ごとに`np.random.default_rng(seed).normal(0, σ, size=(10000, N))`を1回だけ作る。列は全条件の数えるrun（N本）を「手法（muonw、muon1、muonh、muon2）→β（95、975、929）→バッチの小さい順→K→run_id」に並べた順（runの表の数えるrunの順と同じ）。その家族のすべての量は、この1つの行列から作る。
- 各引きで、同定の点だけ、各runのlossを「その点の当てはめの値＋その列の雑音」にして当てはめ直す（TODO3の`bootstrap`と同じ式）。β̂≧0、またはK*が有限でない引きでは、その点のK*が「ない」。量（比・差・R14など）は、要るK*がすべてある引きだけで作る。要るK*がない引きを量ごとに数え、割合が2.5%を超えたら印（判定は変えない）。
- 区間：2.5%・97.5%点。すべて有限なら`np.percentile`（線形。TODO3と同じ）。±∞を含むときは、並べた値で`np.percentile`の線形と同じ位置を取り、補間する隣の2つの片方が±∞なら外側の値（下限は小さい方、上限は大きい方）を取る。区間を作れる引きがなければ「区間なし」。
- 割り算は改定13の7の表（「有限」は正の有限）。
- 「区間が0.6をまたぐ」は下端≦0.6≦上端。「1〔0〕を含む」も両端を含む。

## 5. r(b)と実測CBS（条件ごと）
- r(b)＝K*(2b)÷K*(b)。組は小さいbで呼ぶ（`r_name`。例：r(1/4x)＝K*(1/2×)÷K*(1/4×)）。区間は家族A。
- 組が「出ていない」：どちらかのバッチの点が「同定」でない。
- 主の結果（778〜782行、改定13の1）：組を小さい順に見る。
  1. r(1/4x)の組が出ていない：「決まらない（小さいバッチの組が欠けている）」。欠けた組と理由。参考：出ている組の中で、点推定が0.6を超えた最初の組。
  2. 最も小さい組から途切れずに出ている範囲の中に、点推定が0.6を超える組がある：その最初の組。最も小さい組からその組までのどれかの区間が0.6をまたぐ（または区間なし）なら「誤差の範囲で決まらない」とし、その組を書く。
  3. その範囲に0.6を超える組がなく、その後に出ていない組がある：「決まらない（<組>より上の組が欠けている）」と「<組>までの組は0.6以下」。その範囲の組で区間が0.6をまたぐ（または区間なし）ものを書き添える。欠けた組より後の出ている組で0.6を超えたものを、参考としてすべて並べる。
  4. 4つの組がすべて出て、どれも0.6以下：「測った範囲（4×まで）で0.6を超えない」。どれかの区間が0.6をまたぐ（または区間なし）なら「誤差の範囲で決まらない」とし、その組を書く。
- 副：区間の下端＞0.5の組。S6：区間の上端＜0.5の組。S6の組には、todo8 76行の(1)（2つのbのK*÷Dangらの長さ。表にあるバッチだけ）と(4)（区間の幅）を出し、(2)・(3)は「値を開いた後に人が確かめる」としてその2つのバッチのrunの取っ手を並べる。
- 記録だけ：TODO8の形の印（区間が0.6をまたぐすべての組）と、それが主の結果と違うときの1文。

## 6. 比べ方
- WD（Muon1÷MuonW）・Hyperball（Muon2÷MuonH）、基準のβ（家族B）：バッチごとのK*の比、組ごとのr(b)の差（Muon1−MuonW、Muon2−MuonH）。点推定と区間。どちらかの点が同定でなければ「出ない」と理由。
- 状態（790行）：区間が1〔差は0〕を含めば「区別できない」。含まず、点推定が帯の内（両端を含む）なら「区別できるが格子の偏りの範囲」。帯の外なら「区別できる」（帯の上か下かも書く）。帯（792〜796行）：

  | 比較 | K*の比 | r(b)の差（rは2手法のr(b)の点推定の平均） |
  |---|---|---|
  | Hyperball | 0.993〜1.028 | r×(−0.034〜＋0.035) |
  | WD | 0.993〜1.007 | r×(−0.014〜＋0.014) |
- 効果の文（791行）：試したLRのバッチ（1/4×・1×・4×。LRの表の`how`が両手法とも`tested`であることを確かめ、違えば止める。11節のテストで今の表について確かめる）のうち2つ以上で、K*の比が同じ向き（帯の上、または帯の下）に「区別できる」で、残りの試したバッチが逆の向きに「区別できる」でないとき、「WDの効果（向き）」「Hyperballの効果（向き）」。2つ以上が同じ向きで1つが逆の向きなら「バッチによって向きが変わる」。それ以外は状態を並べるだけ。r(b)の差はこの数に入れない。
- 比べる項目の数（K*の比5、r(b)の差4の9項目）、実際に比べた項目の数、多重比較の見込み（799行：WD約27〜52%、Hyperball約17〜37%）を書く。2手法の実測CBSの主の結果を並べる。
- momentum（家族C）：手法ごとに、各βのK*÷基準のβのK*（バッチごと、区間）、r(b)（家族A）、実測CBS。「区間が1を含む／含まない」は記述で、判定ではないと書く。

## 7. R14・B̂・ρ_meas・b_c（家族D）
- 手法・βごと：R14＝K*(4×)÷K*(1×)。B̂＝(1−R14)÷(R14−1/4)（1×のバッチ＝524,288 tokensが単位。tokensも並べる）。ρ_meas＝B̂(β)÷B̂(0.95)（同じ手法）。
- 1×か4×の点が同定でなければ「出ない」と理由。R14の点推定が(1/4, 1)の外なら、B̂は「範囲の外」。Muon1・Muon2のβ0.975・0.929は「4×のLRがβから移した値」の印。
- 引き：R14≦1/4ならB̂＝＋∞、R14≧1ならB̂＝0。割り算は改定13の7の表。定まらない引き（＋∞÷＋∞、0÷0）は1として数え、その数を書く。
- b_c：点推定は、r(b)の点推定（主の当てはめのK*の比）で最初に0.6を超えた組のbと、その前の組のb/2の間で、log₂ bについて線形に補間したr＝0.6のb（tokens）。実測CBSの主の結果が場合1・3なら「出ない」、r(1/4x)の点推定が0.6を超えれば「範囲の外（下）」、場合4（すべて0.6以下）なら「範囲の外（上）」。区間は家族Dの引きで同じ規則：最も小さい組から出ている範囲を見て、r(1/4x)＞0.6ならb_c＝0、最初に超えた組で補間、4つの組がすべて出ていてどれも0.6以下ならb_c＝＋∞。欠けた組の手前まで0.6を超えない引きと、要るr(b)がない引きは失敗に数える。
- 比（ρ_meas、b_c(β)÷b_c(0.95)）の点推定：どちらかが「出ない」なら「出ない」、そうでなくどちらかが「範囲の外」なら「範囲の外」、どちらでもなければ値。区間は引きで作り、定まらない引きは1として数える。
- 「出ない」でないかぎり、「範囲の外」でも区間は記録として出す。点推定が区間の外にあれば印。ρ_measとb_cの比は、区間が1を含むかの真偽も書く（Q2が使う）。

## 8. 3-2とσの感度（改定13の5・6）
- 手法ごと：n、平均、標準偏差（n≧2のとき。n−1で割る）、runの取っ手。nが3でなければ印、n＝0は「出ない」。
- WD・Hyperball：｜平均の差｜÷√(1/n₁＋1/n₂)と、それが0.004以上なら「区別できる」。
- σの感度：平方和＝3-2の手法ごとの偏差の平方和＋（違うKが2つ以上で3本以上の数えるrunのある点〔状態によらない。基準のβの1×を除く〕の当てはめの残差の平方和）。自由度は改定13の6。σ̂＝√(平方和÷自由度)。χ²₀.₀₂₅は`chi2_sf(x, 自由度)`＝0.975になるx、χ²₀.₉₇₅は＝0.025になるx（二分法）。95%区間：[√(平方和÷χ²₀.₉₇₅), √(平方和÷χ²₀.₀₂₅)]。自由度が0なら「出ない」。
- 下端が0.0013を超えたら、σ̂で3〜7節をすべて計算し直した表（同じseed・同じ並び）を並べ、主の表と違う所（点の状態、実測CBSの場合と組、比べ方の状態と効果の文、R14・B̂・ρ_meas・b_cの「出ない」「範囲の外」と区間）に印。主の表はσ＝0.0013。

## 9. 印と記録だけ
- 点の印：
  - LRの元（LRの表の`how`：`tested`＝試した、`interpolated`＝補間、`from_beta`＝βから移した。`sources`も並べる。694行の規則と照らし、違えば止める。11節のテストで今の表について確かめる）。
  - 案Cの注記（LRの表の`case_c`が真）。
  - `check_status`（`waiting`なら確かめ未了の印）。
  - 印の一覧の印、区分A（ledgerの`invalid`と`invalid_reason`）、seedのずれ（`before`の行の`seed_shift`）、「LRの表の版が違う」。クラスタはすべてAnvil。
- 印の一覧の形：`{"marks": [{"kind": <種類>, "points": ["<method>_<beta>_<batch>", ...], "text": <短い文>, "source": <改定の番号>}]}`。種類は「区分B」「再現しなかった」「誤りで走らせ直した（3-1の誤り）」「誤りで走らせ直した（3-2・3-3の誤り）」の4つ。知らない種類・点の名前があれば止める（作業ツリーのファイルなので、11/26より前に人が直せる）。
- 記録だけ：
  - 条件ごとのBcrit・B*（`border_fit`・`border_values`。家族Aの引きで区間。失敗の数え方はTODO3と同じ。主にしない）。
  - 3-1の条件（選択の写しの選んだ点）のK̂*/K＝exp((3.28−L)/`P.BETA1_TODO8`)と、[0.77, 1.3]の外の印、案Cの条件の出所（クラスタ、job id）。
  - Dangらとの照合（801行）：基準のβのMuonW・MuonHの1×の枠Fの数えるrunのL（seedが1でなければ印）と、3-2の平均を、Dangらの値と並べ、｜差｜÷√2と、それが0.004より小さいかを添える。ほかのバッチは、違うKが2つ以上の点の直線の、DangらのKでの値。Dangらの値は`track3_cmp_hparams`の`TABLE_W`・`TABLE_H`の`("dang", b)`の行の`ref_steps`・`ref_val_loss`（`None`なら「表にない」）。3-3のLは`final_val_loss_text`（5桁）、TODO3・TODO8の照合は`final_val_loss_full`と書く。

## 10. 出力と画面
- `--out-dir`に4つ：`t12s33_runs.csv`（全run：取っ手、run_id、点、slot、purpose、K、seed、L、数えたか、使わない理由）、`t12s33_kstar.csv`（60点：状態、側、n、違うKの数、α、β̂、K*、区間、se(ln K*)、記録だけの欄、印）、`t12s33_result.json`（3〜9節のすべて、bootstrapの家族ごとのseed・本数・失敗、記録の行の種類ごとの数、入力のSHA-256、作業ツリーのHEAD、時刻）、`t12s33_q2_input.json`（改定13の9）。JSONは`allow_nan=False`で書き、＋∞は文字列`"+inf"`。
- 画面（拒みが解けた後）：条件ごとに実測CBSの主の文の1行、4つのファイルの名前とSHA-256。`--check-inputs`では頭に`check inputs`。
- 値を計算する前に止まるときの文は、取っ手・項目名・点の名前だけ。

## 11. テスト（CPU、模したデータ。GPU・ネットワーク・本物の`$PROJECT`なし）
- 模したledgerと計画の記録は、driverの本当の形と型で作る（`serial`はint、`run_serial`は`"001"`の形の文字列、`plan_log.line`は1から数えるint、`plan_log.file`は絶対パスの文字列、`k_max`は文字列のキー）。
1. 拒み：時刻がCUTOFF以前、queueに`t12s33`のjob（名前・comment）、`squeue`の失敗で、exit 2、1行、数字なし、入力を1つも開かない（開くと例外になる置き場所で確かめる）。CLIと環境変数に差し替えがない。差し替えの引数で本番の置き場所を指すと拒む。`--check-inputs`で本番の置き場所を指すと拒む。`--out-dir`が作業ツリーの中か空でないと拒む。作業ツリーがcleanでないと拒む。
2. `planned`の結び方（`file`の親のフォルダ・`line`・`run_id`・`run_serial`のずれで止まる）、`counted`と`after`の`outcome`の食い違いで止まる（`invalid`だけのときは止まらない）、`after`の行がないrunの印、LRの表の版の違いの印、知らない種類の行（`stale_lock`など）を読み飛ばす。
3. 3-2のrun：枠F・S2・S3で、S2の`stop_retry`とFの`div_retry`を含む。Kの規則のrunを含まない。
4. 点の状態：3節の数えるrunのある場合のすべて（1つのKで両側のrunの平均、K_maxでの届かず）と、0本の表のすべての行。とくに：1本目が時間の規則で始まらない点（`before`なし、`point_end` `time`、`job_end` `done`）→「時間で走らず」、`before`なしの`check_pending`→「確かめ未了」、記録のないlabel（w3・h3が始まらない）→「時間で走らず」、数えたrunが後から無効になった点→「誤りで無効」、`stopped_wait`で止めが解かれ`job_end`が`group_stop`で組がまだ止まっている点→「止めた組の点」、表にない組み合わせ→「未完了」と印（止まらない）。driverの`decide`の状態と違うときの印。
5. Fiellerと記録だけの欄が`fit_batch`と同じ。
6. bootstrap：家族ごとにseedと列の並びで再現する。同じ家族の中で1つのrunが同じ雑音を使う。失敗の数え方。±∞を含む区間の取り方。区間なし。
7. 実測CBSの場合1〜4。780行の照らしの例（最初に超えた組より後の組だけがまたぐとき、主は「決まる」、TODO8の形の印は「またぐ」）。副とS6の不等号の向き。
8. WD・Hyperballの3つの状態、帯の境（両端を含む）、効果の文（2つ同じ向き、1つ逆、出ない項目）、`how`が`tested`でないときに止まる。
9. B̂の±∞・0、ρ_measとb_cの比の定まらない引きの数と「出ない」「範囲の外」の順、b_cの補間と「範囲の外」「出ない」と、欠けた組の手前で止まる引きの失敗。
10. 3-2の式（n＝3、2、1、0）、χ²の点（自由度8で2.1797・17.5345、ほか2つ以上の自由度で表の値）、σ̂の区間、作り直しの表の引き金と違いの印。
11. 印の一覧（知らない種類・点の名前で止まる）。出力の4つのファイルの形、`"+inf"`、`allow_nan=False`。
12. 今のLRの表（repoの`experiments/exp03_track3_baseline/results/todo12_s33_lr_table.json`。値はLRの倍率だけ）で、60行の`how`が694行の規則と合い、基準のβのMuonW・Muon1・MuonH・Muon2の1/4×・1×・4×がどれも`tested`であること（11/26にこの2つで止まる道がないことを今確かめる）。
13. 既存のテストが変わらず通る。

## 12. 受け入れ
- 11のテストがすべて通る。`pytest tests/`の失敗の名前の一覧が、始めたcommit（origin/main）と同じ。
- 0節の「変えないもの」が変わっていない（`git diff --quiet`でexit 0）。
- 報告（チャットのClaudeとユーザーが読む）。

## 13. 走らせ方（11/26以後。このspecの実装の範囲の外）
1. Anvil（Terminal 4）の道具のclone `~/soap-cbs-t12tools`をmergeのcommitにする（jobのclone `~/soap-cbs-t12s33`には触れない）。
2. 先に`--check-inputs`で動くことを確かめる（11/26より前でもよい）。
3. 11/26 04:59Z（11/25 23:59 EST）の後、Anvil（Terminal 4）とDeltaAI（Terminal 5）の`squeue -u $USER`に`t12s33`のjobがないことを見て、本番を走らせる。出力は作業ツリーの外。
4. 4つのファイルを、spec 14-6の13節と同じ形（`gzip -9c | base64`）でMacに写し、SHA-256を照らして、Claude Codeが`results/`にcommitする（886行）。
