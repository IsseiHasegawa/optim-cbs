# spec 14-9：TODO12の図と付録の表 ― 14-8と`aggregate`の出力から描く

- 版：改訂0（2026-11-24、比較実験の流れの図のチャットのClaude。2026-11-24ユーザー承認。下書き1〜5の経緯は末尾の「経緯」）。
- 背景：TODO12（MuonW・MuonH・Muon1・Muon2の比較）の問いQ1・Q2・Q4に答える図と付録の表を、本物の値を開く前に、描き方を決めてcommitする。図の形は、メンターのイメージ図（A〜Dの4面）を手本に、このチャットでユーザーと詰めた（14節の決めの記録）。試作は仮の数字で作った（Macの`~/Downloads/todo12_s32s33/t12_figmock_2026-11-24_*`）。**試作の図とコードの文字列は写さない。文字列と規則は、このspecだけから取る。**
- 読者：Claude Code（実装）、比較実験の図のチャットのClaude（実装の依頼とレビュー、本物の値での描画）、本番のチャットのClaude（14-8・`aggregate`の出力のcommit）、ユーザー。
- 場面：
  - このspecは、改定16（照らし）と照らしの記録と同じ、文書だけの1つのcommitで、**2026-11-25 23:59 ESTより前に**mainへ入れる（12節）。
  - 実装は2段（12節）。本物の値で描くのは、門（1節）を過ぎた後。
- 避けたい失敗：
  1. 値を見てから、何を描き何を描かないか、どの出力で描くか、どう訳すかを選ぶこと（protocol sec. 6の趣旨、改定14の13と同じ形）。
  2. 図のコードが3-2・3-3・Q2の量を計算し直し、14-8・`aggregate`の判定と違う絵を描くこと。
  3. 事前登録にない読み方を誘うこと（Muon1対Muon2、組の外のoptimizerどうしの比べ、学習中の推定値と学習全体の到達step数の同一視、βの効果をLRと切り離して読むことなど）。
  4. 値の出ない点の値を描くこと、外挿の値を描くこと。
  5. 文字が点・線・ほかの文字に重なった図、論文の大きさで読めない図を渡すこと。
  6. AとDで、別の版の14-8の出力をまぜて描くこと。
- 事前登録：todo12.mdの「段階3-2・3-3」の節（647〜965行）、改定12〜15と、改定16（𝔅_MuonHの照らし。このspecと同じcommitで入れる。照らしの記録は`experiments/exp03_track3_baseline/todo/todo12_muonh_up_check.md`）。このspecが引くtodo12.mdの版は、このspecと同じcommitの版（改定16を入れた後）。行番号は改定16より前の番号（改定16は末尾に足すので変わらない）。このspecと事前登録が食い違えば、事前登録が優先する。食い違いを見つけたら、実装を止めて報告する。
- 値：このspecを書いた時点で、3-2・3-3・Q2の値は、誰も見ていない。

## 0. 範囲と変えないもの
- 新しいファイル：
  1. `scripts/track3_cmp_t12_figures.py`（図と表の道具）
  2. `scripts/track3_fig_overlap.py`（重なりの確かめ。8節）
  3. `scripts/track3_cmp_t12_strings.py`（日本語の文字列から英語への対応表。3節）
  4. `tests/test_t12_figures.py`
  5. このspec：`specs/exp03/14-9_t12_figures.md`
- READMEは道具の行を足すだけ。
- 読み込むもの（変えない）：matplotlib、numpy、標準ライブラリ。`track3_cmp_q2`は定数（`BETA_VALUE`など）だけ。14-8の道具と`aggregate`は、状態の文字列の定数を読むときと、テストの模したデータを作るとき（9節）だけ読み込む。本番の描画は、出力のファイルだけを読む。
- 変えないもの：14-8と`aggregate`のコードとspec、凍結したファイル（27のファイル〔`c3e6025`〕、4つのファイル〔`53afcca`〕、spec 14-6の0節の12のファイル）、共有のコード3つ、既存のテスト、todo12.md（改定16は文書のcommitで入れる）、CLAUDE.md、既存の図と`results/`の中のファイル。
- 環境：図のclone（`~/Documents/soap-cbs-figs`）に専用のvenv（`.venv-figs`）を作り、Bridges-2の`$PROJECT/envs/soap`と同じ版を入れる（matplotlib 3.11.2、numpy 2.5.3、Python 3.12）。流れMの作業ツリー（`~/Documents/soap-cbs`）の`.venv`には何も入れない。テストは、このvenvと、既存の`~/Documents/soap-cbs/.venv/bin/python`（読むだけ）の両方で通ること。

## 1. 起動、入力の置き場所、門
- 起動：`python scripts/track3_cmp_t12_figures.py <part> --out-dir <dir> [--s33-run <n>] [--q2-run <n>]`。
  - `<part>`：`t12s33`（14-8の出力だけで描ける図と表：`t12_fig_A`、F1〜F4、T1〜T4）、`all`（すべての図と表）。
  - `--s33-run`・`--q2-run`：出し直しの番号（10節）。既定は最初の出力。
- 入力の置き場所【決定：2026-11-24 16:49 EST。spec 14-8の13節の4と本番の引き継ぎ書4-2の1に合わせる】：
  - 14-8の出力（最初）：`experiments/exp03_track3_baseline/results/`の直下の4つ（`t12s33_runs.csv`、`t12s33_kstar.csv`、`t12s33_result.json`、`t12s33_q2_input.json`）。出し直し：`results/t12s33_r<n>/`。
  - `aggregate`の出力（最初）：`results/todo12_q2/`の6つ。出し直し：`results/todo12_q2_r<n>/`。
- 門（入力のファイルの中身を使う前に照らす。どれかに当たれば`t12 figures: refused: <理由>`の1行でexit 2。理由に数字・パスを入れない）：
  1. 作業ツリーがcleanでない（`not clean`）。
  2. 入力のファイルが、HEADの`git ls-tree --name-only`にない（`input not committed`）。
  3. 作業ツリーの入力のファイルとHEADの中身のSHA-256が違う（`input differs from HEAD`）。
  4. `t12s33_result.json`の`mode`が本番の値でない（`check inputs output`。値は14-8のコードの定数で照らす）。
  5. `all`だけ：`manifest.json`の`inputs`のうち、`what`が`14-8 t12s33_q2_input.json`と`14-8 t12s33_result.json`の2行のパスとSHA-256が、図の道具が読む14-8の2つのファイルと同じ。`manifest.json`の`outputs`が、読む`aggregate`の5つのファイルのSHA-256と同じ。違えば拒む（`inputs disagree`）。
- 読んではいけないもの：Q2の点の記録・driverのlog・測りのledger（`q2/points/q2_*`、`q2/logs/q2_*`、`ledger/runs_q2/q2_*`）、3-3のledger・計画の記録・runのフォルダ。道具はこれらのパスを組み立てず、`PROJECT`も`os.environ`も読まない（テストで確かめる）。
- `--out-dir`は、作業ツリーの外で、ないか空のフォルダ。
- テストだけが、関数の引数で入力の置き場所とrepoを差し替えられる（CLIにも環境変数にも置かない）。

## 2. 入力
- 列とキーの名前は、14-8のコード（`KSTAR_COLS`、`RUN_COLS`、`q2_condition`、`result`の組み立て）と`aggregate`のコード（`POINT_COLS`、`LEVEL_COLS`、`COMP_COLS`、`doc`の組み立て）から取る。出力のファイルを開いて名前を調べない。主に使う列とキー【確認：origin/main `1a558bd`のコード】：
  - `t12s33_kstar.csv`：`point`、`method`、`beta`、`batch`、`state`、`kstar`、`kstar_low`、`kstar_high`、`kstar_extrapolated`、`lr_how`、`lr_sources`、`case_c`、`check_status`、`marks`、記録だけの欄（`kstar_window`など）。
  - `t12s33_runs.csv`：`point`、`slot`、`K`、`seed`、`L`、`counted`、`unused_reason`、`marks`（F2と表）。
  - `t12s33_q2_input.json`：`conditions[]`の各条件の`method`、`beta`、`cbs`（`case`、`status`、`pair`、`straddle`、`no_interval`、`missing`、`text`、`pair_tokens`）、`r14`、`b_hat`、`b_c`、`rho_meas`（`value`、`interval`、`includes_1`、`reason`、`mark`。β0.975・0.929の行だけ）、`b_c_ratio`、`marks`、`points`（1×と4×の`state`と`marks`）。
  - `t12s33_result.json`：`mode`、`conditions`（r(b)の行、副、S6）、`comparisons`（比と差、`band`、`tested`、`effect`、`items`、`items_compared`、`multiple_comparison`）、`momentum`（バッチごとのK*の比と区間）、`r14`、`s32`、`sigma`、`sigma_hat_tables`、`khat`、`dang`、`marks_list`、`unused_runs`。
  - `q2_points.csv`：`group`、`role`、`reason`、`j`、`progress`、`lr_mult`、`skipped`、`invalid`、`part`、`form`、`state`、`b_tokens`、`marks`。
  - `q2_levels.csv`：`group`、`used`、`reason_not_used`、`form`、`aggregation`、`value_tokens`、`n`、`n_below_eta_min`、`n_invalid`、`n_null`、`reason`、`max_share`、`half_note`。
  - `q2_comparisons.csv`：`COMP_COLS`のすべて。
  - `q2_aggregate.json`：`main_judgment`（`text`、`notes`、`rows`、`counts`）、`seeds`（`muonh_up`・`s1_d0`ごとに`seeds`と`range_tokens`）、`s1_comparison`。
  - `manifest.json`：`inputs`、`outputs`。
- 値の形【確認：コード】：
  - `lr_how`は「`tested（試した）`」の形。全角の「（」より前の語で判定する。
  - 真偽の文字は、14-8のCSVが`True`・`False`、`aggregate`のCSVが`true`・`false`。それ以外の文字なら止める。
  - βは文字列`"95"`・`"975"`・`"929"`。数には`track3_cmp_q2.BETA_VALUE`で直す。1−βは0.05・0.025・0.071。
  - `cbs.pair`は`r(1/4x)`の形の名前。帯のバッチの値は`cbs.pair_tokens`を使う。
  - 手法の名前はコードでは小文字。図と表ではMuonW・Muon1・MuonH・Muon2と書く。
- 入力のすべてのファイルのSHA-256と、HEADのcommitを、図と表の記録（4節の4）に書く。

## 3. 日本語の文字列から英語への対応表（`scripts/track3_cmp_t12_strings.py`）
- 出力の状態・理由・印・判定の文字列は日本語。図と表は英語。訳は値を見る前に、この節の表で決める。値を見た後に訳を足したり変えたりしない。
- 対応表は、文字列の型（差し込みのある形）から英語の型への辞書。差し込みの値（組の名前、job id、手法、数）は変えずに入れる。組の名前`r(1/4x)`は「¼×→½×」の形に直す。
- 表にない文字列：図と表には「other (see record)」と書き、元の文を記録のJSONにだけ書く。記録に「unmapped」の一覧を書く。表を後から足すことはしない（足すときは改定とし、足す前と後の図を並べる）。
- 「Not drawn」（値の欠け）と、規則の結果（場合4「測った範囲（4×まで）で0.6を超えない」、効果の文、判定の文）は分けて書く。後者は「Rule result」の見出しの下に置く。
- 対応表【確認：origin/main `1a558bd`の定数と文】：

| 日本語（コード） | 英語 |
|---|---|
| 同定 | identified |
| 未同定 | unidentified (unbounded CI) |
| 当てはめ不能 | fit not possible (slope ≥ 0) |
| はさめず | not bracketed |
| はさめず（届かず） | not bracketed (did not reach 3.28) |
| 誤りで無効 | invalid (error) |
| 時間で走らず | not run (time) |
| 発散 | diverged |
| 確かめ未了 | check pending |
| 止めた組の点 | pair stopped |
| 未完了 | incomplete |
| 出ない | not available |
| 範囲の外 | out of range |
| 決まる | decided |
| 決まらない（小さいバッチの組が欠けている） | undetermined (smallest-batch pair missing) |
| 決まらない（{X}より上の組が欠けている） | undetermined (pairs above {X} missing) |
| 誤差の範囲で決まらない | undetermined within error (a CI crosses 0.6) |
| 誤差の範囲で決まらない（区間が作れない組がある） | undetermined within error (a pair has no CI) |
| 測った範囲（4×まで）で0.6を超えない | no pair above 0.6 up to 4× (rule result) |
| {X}までの組は0.6以下 | pairs up to {X} are ≤ 0.6 |
| 区別できない / 区別できない（区間なし） | not distinguishable / not distinguishable (no CI) |
| 区別できるが格子の偏りの範囲 | distinguishable, within LR-grid band |
| 区別できる（帯の上／帯の下） | distinguishable (above band / below band) |
| {name}の効果（帯の上／帯の下） | {name} effect (above band / below band) |
| バッチによって向きが変わる | direction changes with batch |
| 点推定が区間の外 | point estimate outside its CI |
| seedのずれ / afterの行がない / LRの表の版が違う | seed shifted / no 'after' record / LR table version differs |
| K*のexpが溢れた（…） / Fiellerの区間の端が溢れた | K* overflow / Fieller CI end overflow |
| 区分B / 再現しなかった / 誤りで走らせ直した（3-1の誤り） / 誤りで走らせ直した（3-2・3-3の誤り） | category B / not reproduced / rerun after an error (3-1) / rerun after an error (3-2/3-3) |
| 無効 / null / 値あり | invalid / null / value |
| 使う / 使わない / 確かめの組（段階1のB6） | used / not used / check group (stage 1, B6) |
| 12/5までに行えなかった（GPU時間の上限） / （期限） | not done by 12/5 (GPU-hour cap) / (deadline) |
| 期限の後の測り / 使う測りの前の測り / 選ばれていない | measured after the deadline / earlier measurement / not selected |
| 記録が測りの一覧と合わない / 測り直しの規則と合わない：… / 記録の鎖：… | records disagree with the list / rerun rule not met: … / record chain: … |
| 出ない（入る点が4未満） / （共通のjが4未満） / （平均が0以下） / （比が0以下のjがある） / （比が定まらないjがある） / （nかmのない点がある） / （クラスタが混ざる） | not available (fewer than 4 points) / (fewer than 4 common checkpoints) / (mean ≤ 0) / (a ratio ≤ 0) / (an undefined ratio) / (a point without n or m) / (clusters mixed) |
| 集め方によって判定が変わる（頑健でない） | verdict depends on aggregation (not robust) |
| σ̂で判定が変わる / σ̂の表に行がない | verdict changes with σ̂ / no σ̂ row |
| 測りのcommitが組で違う / 投入の記録にないjobがあった（…） / LRの倍率が出せない点がある | measurement commits differ / a job outside the submission record / a point without an LR multiplier |
| probeの大きさに敏感（偏りの恐れ） | sensitive to probe size (possible bias) |
| 向きが合う / 向きが逆 / 実測の向きが決まらない / 実測の向きが決まらない（区間がない） / 推定の向きがない | direction agrees / direction opposite / measured direction undetermined / measured direction undetermined (no CI) / no estimated direction |
| 2倍以内で合う / 2倍を超えてずれる | within 2× / off by more than 2× |
| 桁が合う / 桁が合わない / 組がない | within 10× / off by more than 10× / no pair |
| 𝔅_MuonHは、βを変えたときの実測（ρ_meas）の向きを予測した / 倍率も2倍以内で予測した | 𝔅_MuonH predicted the direction of the measured change with β / and the factor within 2× |
| 𝔅_MuonH（muonh_up）の方がβの変化をよく表した / S1（s1_d0）の方が… | 𝔅_MuonH (muonh_up) tracked the β change better / S1 GNS (s1_d0) tracked … better |
- Claude Codeは、実装のはじめに、14-8と`aggregate`のコードから、図と表に出る欄に入りうる日本語の文字列（定数と、f文字列の型）をすべて抜き出し、この表で覆えないものの一覧を報告する（値は開かない）。覆えないものの訳は、チャットのClaudeがspecの改訂として決め、値を開く前に入れる。値を開いた後に見つかったものは「other (see record)」のまま。

## 4. どの図と表にも当てる決まり
1. 値と印は2節の入力だけから読む。判定・区間・状態・印は出力のものを使い、作り直さない。例外（道具が作るもの）は次の3つだけ：Bの除いた点の印（`lr_mult`＜0.1を読むだけ）、Dのκの比の線（`aggregate`の`kappa`と同じ式）、§の印（4節の9の§の規則）。
2. 値の出ない点（状態が「同定」でない点、「出ない」「範囲の外」、`state`が「値あり」でない点、使わない測り・組、期限の後の測り、正でない値）は、値を描かない。外挿の値（`kstar_extrapolated`）は描かない。値の出ない点はすべて、表T8（6節）に名前・状態・理由（3節の訳と元の文）を書く。図の枠の外には「Not drawn: n (caption)」と数だけを書き（0なら「none」）、名前と理由（訳）は図の説明の文（4節の5の`_caption.tex`）に書く。
3. 文字は英語（3節の訳）。凡例・注記・「Not drawn」・印の説明は、すべてグラフの枠の外。グラフの枠の中に文字を置かない。
4. 出力：図ごとにPDF（`pdf.fonttype`＝42）とPNG（300 dpi）と、図の説明の文（`<図の名前>_caption.tex`。4節の11の注記、「Not drawn」の一覧、印の一覧、入力の出所）と記録のJSON（入力のSHA-256、HEAD、門の結果、描いた点と描かなかった点と理由〔元の文と訳〕、付けた印、軸の範囲、重なりの確かめの結果、unmappedの一覧、道具の版）。PDFは`metadata={"CreationDate": None}`で、同じ入力から同じバイトにする。表はCSVとLaTeX（`booktabs`）。
5. 大きさ：論文の本文の幅で作る。本文の4面の図は5.5×8.2 in（2×2。試作v8で8 ptの字と重なり0件を確かめた形）、`t12_fig_A`は5.5×3.6 in、付録の図は幅5.5 in。字はその大きさで、軸・目盛り・凡例・注記が8 pt、見出しが9.5 pt。図の中の注記は1面に1行までとし、それより長い注記・一覧は図の説明の文に書く。縮めて載せない（頁が足りなければ図を2頁に分けるか、表と説明の文に移す。描くものは変えない）【確認：`paper/paper_en.tex`は`iclr2027_conference`の体裁。CPALの体裁と頁の上限は【未確認】。体裁が分かったら幅だけを変える】。
6. 色と形（1つの意味に1つの印）：
   - 色＝比べる組。橙`#eb6834`＝WDの組（MuonW・Muon1）、青`#2a78d6`＝Hyperballの組（MuonH・Muon2）。
   - 組の中：MuonW・MuonHは実線と丸、Muon1・Muon2は破線と四角。
   - LRの元（A、F1、F3のK*の点）：試した（`tested`）＝塗り、補間（`interpolated`）＝白抜き、βから移した（`from_beta`）＝左半分の塗り（`fillstyle="left"`）。この3つは、LRの元の印にだけ使う。
   - 推定量：𝔅_MuonHは三角。S1 GNSは、B・Cでは各optimizerの形、Dでは×。
   - Bの`lr_mult`＜0.1の点（`level_mean`から除く点）：小さな＋。
   - Dの実測：太い横棒の印（`_`）と区間。
   - 紫`#6250d6`はDのドラフトの式の線だけ（F5・F6を除く）。灰色`#9a9a9a`は2つの組がまざる帯と「1」の線。
   - 例外：F5・F6は色＝β（β0.95：黒`#111111`、β0.975：緑`#1baf7a`、β0.929：紫`#6250d6`）。
   - 字体はSTIX（`STIXGeneral`、mathtextは`stix`）。
7. 名前：推定量は「𝔅_MuonH as implemented (muonh_up)」「S1 GNS (baseline; no κ)」（「proposed estimator」とは書かない）。Aの帯は「first pair (b, 2b) with K*(2b)/K*(b) > 0.6」。Cの横軸は「B̂ (tokens): two-point conversion from K* at 1× and 4× (not a measurement of B_noise)」。Bの縦軸は「Estimated noise scale (tokens)」、Cの縦軸は「Estimated noise scale, level mean (tokens)」。Dの縦軸は「Ratio to β = 0.95」、線は「Draft formula: κ ratio (other factors fixed)」、灰色の線は「1 (no change)」。
8. 本文の図の一番上：4つのoptimizerと塗り（LRの元の3つ）の凡例の1行と、「Compared: WD pair (orange) and Hyperball pair (blue) only.」の1行。
9. 印：
   - 一般の規則：入力の印の欄（`marks`、`marks_14_8`、`mark`、`failed_mark`、`undefined_counted_as_1`、`robust`、`sigma_hat_*`、`half_note`、`check_status`、`case_c`、`marks_list`、`unused_reason`）にある文字列は、すべて表T8と記録に出す。図には、次の記号だけを点か行に付け、枠の外に記号の説明と数を書く。
   - †：案Cの注記（`case_c`が真）。
   - ‡：4×のLRがβから移した値（14-8の`marks`の文）。
   - §：比べ方3の行で、nullの点を除いた【決定：2026-11-24 16:06 EST、照らしの記録3節の6】。規則：`q2_comparisons.csv`の比べ方3、`aggregation`＝G0、`estimator`が`muonh_up`か`s1_d0`の行について、`q2_levels.csv`の（`group`、`form`＝その`estimator`、G0）の行と（`base_group`、同じ形、G0）の行のどちらかで`n_null`≧1なら付ける。κの行には付けない。Dでは推定の点に外側の輪を付け、主の判定の行なら主の注記に「(§)」を添える。説明の文：「§ null points (bound vacuous) excluded: <行>: <数> points」。
   - ¶：そのほかの印がある（表T8を見よ）。
10. 軸の範囲の規則（値を見る前に決める）：
    - 範囲は、その面に描く点の点推定と、区間の端のうち正で有限のものだけから作る。区間の端が0なら下へ、＋∞なら上へ、点から枠の端までの矢印を描く。正で有限の端がなければ点推定だけで作る。描く点がなければ、枠の外に「No value to draw」と書き、既定の範囲（A・B：10³〜10⁷、C：10⁵〜10⁷、D：1/4〜4）。
    - A・Bの縦軸：最小÷1.5〜最大×1.5（log）。
    - Cの横軸：Cに描く点の最小÷2〜最大×2。縦軸：横軸の範囲を、Cに描く推定値とseedの幅が入るよう、最小÷2・最大×2まで広げる。
    - Dの縦軸：最小÷1.2〜最大×1.2を2のべき乗の区切りに広げ、少なくとも1/4〜4。Dの横軸：1−β＝0.0125〜0.1（log₂）、目盛り0.0125・0.025・0.05・0.071・0.1の下にβ。
11. 「言えないこと」の注記（todo12 894〜913行から）。図の説明の文（`_caption.tex`）に、面ごとに次の文を書く。図の中には、Cの問いの「secondary」と、Dの「Bold: main test (MuonH)」だけを書く：
    - A：「Across-pair differences are not tested; WD/Hyperball states: Fig. F1.」
    - B：「Across-optimizer differences are not tested. Per-checkpoint estimates ≠ whole-run steps.」
    - C：問いの行に「secondary」。「Order-of-magnitude check only; chosen after 3-1 values were seen (todo12). B̂ is not a measurement of B_noise. S1 GNS has no κ factor.」
    - D：「Effects of β include the LR chosen for each β (same LR as β 0.95 only: MuonW, Muon1/2 β 0.929). One seed per estimate (MuonH β 0.95: seeds 1–3).」と、`s1_comparison`の結果（3節の訳。「書かない」ときは「𝔅 vs S1: not stated (rule not met)」）。
    - F1：「Effective LR not matched; band is an assumption, not a measurement. No multiple-comparison correction.」
    - F3・F4・F7：Dと同じLRの1行。
12. 本物の値で描いた図と表のcommitは、門を過ぎた後に、図のチャットのClaude Codeが`experiments/exp03_track3_baseline/figures/`と`…/results/todo12_tables/`に行う（12節）。

## 5. 本文の図（4面、`t12_fig_main`）と、Aだけの図（`t12_fig_A`）
メンターのイメージ図の形：2×2の面、各面に色の帯の見出し（A：青、B：橙、C：緑、D：紫）、問いの1行、面の間に細い区切り線。

### A. Observation of Critical Batch Size（Q1。β＝0.95）
- 問い：How much can we reduce the number of steps by increasing batch size? (β = 0.95)
- 1面に4つのoptimizer。横軸：バッチ（tokens、log₂、2¹⁷〜2²¹と¼×〜4×）。縦軸：K*（log）。
- 点：`state`が「同定」の点だけ、K*とFieller 95%区間。LRの元の塗り（4節の6）。4つのoptimizerは横にずらす（×0.955、0.985、1.015、1.045）。
- 線：各optimizerの1×のK*を通る完全なscalingの細い点線（1×が同定でなければ描かない）。
- 実測CBSの帯：`cbs.status`が「決まる」のoptimizerだけ、`cbs.pair_tokens`の範囲を背面の薄い帯で塗る。同じ範囲の帯は1本にまとめ、帯の上（枠の外）に名前を書く。色は、同じ比べる組だけならその色、まざれば灰色。「決まる」でないoptimizerは、帯を描かず、「Rule result」（場合4）か「Not drawn」（ほか）に訳を書く。参考の組（場合1・3）は描かない。
- 描かないもの：β0.975・0.929（付録F3）、CBSより右をすべて塗る帯。

### B. Evolution of Estimated Critical Batch Size（Q2の比べ方1。β＝0.95）
- 問い：How does the estimated noise scale change during training? (β = 0.95)
- 横軸：学習の進み（`progress`、1/8〜8/8）。縦軸：推定（tokens、log）。
- 点：`q2_points.csv`の、`group`＝`q2_<m>_95_s1`、`role`＝「使う」、`part`＝`whole`、`form`がMuonHでは`muonh_up`と`s1_d0`・ほかでは`s1_d0`、`state`＝「値あり」、`b_tokens`＞0の行。jの順につなぎ、描かない点で線を切る。`lr_mult`＜0.1の点は小さな＋で描き、点線でつなぐ。MuonHの`muonh_up`は三角・太線。
- 描かないもの：実測のCBS、ほかのβ（F5）、seed 2・3。

### C. Estimated vs. Measured Critical Batch Size（Q2の比べ方2、副。β＝0.95）
- 問い：Is the estimate within an order of magnitude of the two-point conversion? (β = 0.95, secondary)
- 横軸：B̂（`b_hat.value`×`unit_tokens`）と区間（横棒）。縦軸：G0の`value_tokens`（`used`が真）。
- 点：4つのoptimizerの`s1_d0`と、MuonHの`muonh_up`。MuonHの`muonh_up`に、`seeds.muonh_up.range_tokens`を縦棒で付け、値のあるseedの数を凡例に書く（判定に使わない）。
- y＝xの線と、[1/10, 10]の帯。
- 図の説明の文：「β = 0.975 / 0.929: Fig. F6」、「Adaptive batch size (Q3): reported separately」と、4節の11のC。

### D. Effect of Momentum Parameter (β)（Q4・主な貢献の判定。比べ方3）
- 問い：Does the estimate predict how the CBS changes with β? (ratio to β = 0.95)
- 1面に4つのoptimizer。横軸：1−β（4節の10、軸の名前の後に「← larger β」）。縦軸：β0.95に対する比（log₂）。
- ドラフトの式の線：κ^Nes_β÷κ^Nes_0.95（紫、1−β＝0.0125〜0.1で連続）。「1 (no change)」の灰色の点線。β0.95の基準の星。
- 実測：`rho_meas.value`と`interval`（14-8）。太い横棒の印。値がなければ描かず、`reason`の訳を書く。
- 推定：`q2_comparisons.csv`の比べ方3、`measured`＝`rho_meas`、G0、`estimator`が`muonh_up`か`s1_d0`の行の`value`。κの行は線と同じなので点を描かない。
- 主と副：主の判定の2行（MuonHの`muonh_up`とMuonHの実測）を太く・前に、ほかは薄く・細く。MuonHの実測の点推定の周り[ρ_meas/2, 2ρ_meas]に「2倍以内」の帯。4つのoptimizerは横にずらす（×0.90、0.95、1.05、1.10）。
- 図の中（1行）：「Bold: main test (MuonH)」、§が当たれば「, § applies」、「Not drawn: n (caption)」。
- 図の説明の文：`main_judgment.notes`の訳、「Draft: smaller CBS at larger β」、4節の11のD、§の行と数、「Not drawn」の一覧。
- 主の判定の文そのもの（`main_judgment.text`）は図に書かない。本文で書く。

### `t12_fig_A`
- Aの面だけを1枚にした図。14-8の出力がmainに入った後に描け、メンターへの「測定」の報告に使う。

## 6. 付録の図と表
本文は4面の図だけとし、付録の図F1〜F7（F7は条件つき）と表T1〜T8をすべて載せる。頁の上限で減らすときは、図や表を選ばずに、大きさと分け方を変える【決定：2026-11-24 16:40 ESTユーザー承認】。付録にも4節のすべてを当てる。

### 図
- F1（WD・Hyperballの比べ、S3）：2列（WD、Hyperball）×2段。上の段：バッチごとのK*の比と区間、1の線、格子の偏りの帯（`band`）。下の段：r(b)の差と区間、帯（rの平均×係数）。状態の訳と効果の文・比べた項目の数・多重比較の見込みは枠の外の表に。LRの元の塗り。σ̂で状態が変わる所は¶。
- F2（3-2の揺れ、S5）：手法ごとに、K＝3,250の最終val lossのseed 1〜3の点と平均（`s32`）。WD・Hyperballの判定の訳。「Same tokens (K = 3,250); a different question from F1」。
- F3（momentumの実測、S4）：手法ごとの小さい4面。上の段：βの3水準のK*（Aと同じ描き方。βは線の太さと形：β0.95は太い実線、0.975は細い破線、0.929は細い点線）と実測CBSの帯（「決まる」のときだけ）。下の段：バッチごとのK*の比（各β÷β0.95、`momentum`）と区間、1の線。
- F4（r(b)）：12条件のr(b)と区間、0.5・0.6の線、主の結果の訳。12の小さい面。S6の組には¶。
- F5（Q2の比べ方1の全β）：手法ごと（MuonHは2つの推定量）の小さい5面、色はβ。
- F6（Q2の比べ方2の全条件）：Cと同じ描き方で、手法ごとの小さい4面、色はβ。
- F7：`sigma_hat_tables`がNoneでないときだけ。Dと同じ形を、σ̂で作り直した表で描いた図。Noneなら作らず、記録に「not drawn: sigma_hat_tables is None」。

### 表（CSVとLaTeX。`t12_table_T<n>`）
| 表 | 中身 | 出所 |
|---|---|---|
| T1 | 60点のK*と区間、状態、本数、LRの元、案C、確かめ、印 | `t12s33_kstar.csv` |
| T2 | 12条件のr(b)と区間、実測CBSの主の結果（場合・状態・組・文）、副、S6 | `t12s33_result.json`の`conditions` |
| T3 | WD・Hyperballの比べ（K*の比、r(b)の差、状態、帯、効果の文）と、momentumのバッチごとのK*の比 | `comparisons`、`momentum` |
| T4 | 手法・βごとのR14・B̂・ρ_meas・b_c・b_cの比（点推定、区間、「出ない」「範囲の外」と理由、`includes_1`、印） | `t12s33_q2_input.json`、`r14` |
| T5 | 3-2（手法ごとのn・平均・標準偏差、WD・Hyperballの式と判定）、σ̂と区間、σ̂の表を作ったか | `s32`、`sigma` |
| T6 | 記録だけ：Dangらとの照合（801行）、K̂*/K（786行）、Bcrit・B* | `dang`、`khat`、`conditions` |
| T7 | Q2：比べ方2・3のすべての行（G0〜G5、頑健さ、σ̂、印）、主の判定の行、S1との比べ、seed 1〜3の値、前半の注記、組の値と点の数・除いた理由の数 | `q2_comparisons.csv`、`q2_levels.csv`、`q2_aggregate.json` |
| T8 | 値の出ない点と、すべての印（元の文と訳） | すべての入力 |
- T1〜T6は`t12s33`で、T7・T8は`all`で作る（T8は`t12s33`でも14-8の分を作る）。

## 7. 走らせる順
- 14-8の出力がmainに入った後：`t12s33`で、`t12_fig_A`、F1〜F4、T1〜T6、T8（14-8の分）。
- `aggregate`の出力がmainに入った後：`all`で、すべての図と表。
- 1つの条件だけの図は作らない（本文の図のB・Cが、MuonHのβ0.95の推定と実測を並べる）。

## 8. 重なりの確かめと、値を見た後に変えてよいこと
- `scripts/track3_fig_overlap.py`の`find_overlaps(fig)`が、描いた後に次を調べる：文字と文字（見出し、軸の名前、表示範囲の中の目盛り、凡例、注記）。文字と、点・線・誤差の棒（枠の中に見えるもの）と、面の区切り線。文字が図の外にはみ出すこと。字の大きさが8 pt未満（見出しを除く）。
- 1件でもあれば、図の記録に場所を書き、exit 1で終わる（図のファイルは書く）。
- 値を見た後に直してよいのは置き方だけ：凡例・注記の位置、改行の位置、図の高さ（幅は4節の5のまま）、「Not drawn」を表T8に回すこと（4節の2の規則の範囲で）。字は8 pt未満にしない。何を描くか、軸の範囲の規則、面の分け方、印の規則、ずらし幅、訳は変えない。直したときは、理由と直す前と後の図を、notebookと図の記録に残す。
- 重なりの確かめが誤って重なりを見つけ、置き方の直しで消えないとき：人が図を開いて判断し、判断と理由を図の記録とnotebookに残す（図は使ってよい）。
- 点どうしの重なりは値なので、ずらさない。値は表で読めるようにする。
- 最後に人が図を開いて確かめてから使う。

## 9. 模したデータ（テストと試し描き）
- 手で書いたCSV・JSONではなく、14-8と`aggregate`を、既存のテストの道具で走らせて作る【確認：独立レビュー2がテストのコードで確かめた】：
  1. 14-8：`tests/test_t12s33_fit.py`の`full(tmp_path, monkeypatch, scenario=…)`と`fit(w, repo, n_boot=NB)`（fixtureの`frozen_files`と`repo`、`run()`の引数`places`・`now`〔CUTOFFの後〕・`queue=""`・`repo`・`git_show`・`n_boot`、NB＝300）。
  2. `aggregate`：`tests/test_q2_aggregate.py`の`World(tmp, monkeypatch, q2=<14-8のq2_input>, res=<14-8のresult>, scale=…)`。14-8のJSONは14-8の`write`と同じ書式で渡す。集計のテストの`SUB`を、14-8の出力のパス（1節。`results/`の直下）に合わせてmonkeypatchする。
  3. 14-8の4つと`aggregate`の6つを、1節のパスに置いた3つ目のrepoにcommitする。出し直しの形（`_r1`）も1つ作る。
- 少なくとも3つの組：普通の場合、欠けの多い場合（「決まらない」「誤差の範囲で決まらない」「はさめず」「範囲の外」「出ない」、場合4、nullの点、期限の後の測り、使わない組、σ̂の表あり、unmappedの文字列）、極端な場合（推定がB̂の100倍・1/100、ρ_measの区間の上端が＋∞・下端が0、K*が10倍違う手法）。driverの筋書きだけで作れなければ、14-8のJSONを、`aggregate`と図の両方に渡す前に同じ形で直してよい。直した所をテストに書く。
- 模したデータの図と表は作業ツリーの外に出す（テストは`tmp_path`）。

## 10. 出し直しの規則（改定14の13、todo12の誤りの表）
- `aggregate`か14-8の出力が出し直されたとき、最初の出力を消さない。出し直しは1節の`_r<n>`のフォルダに入る（置くのは本番のチャット）。
- 図と表は、最初の出力と出し直しの出力の両方で描き、ファイルの名前に`_r<n>`を付ける。古い図と表は消さない。
- 論文に使うのは、改定の「どちらで読むか」で決めた方。図の道具は選ばない。
- 本物の値で道具が落ちたときのコードの直しは、描くもの・規則・訳・ずらし幅を変えないものだけ。直す前と後のテストと図を、notebookに残す。描くものや規則を変える必要があれば、改定として諮る。

## 11. テスト（`tests/test_t12_figures.py`。CPUだけ。ネットワーク、本物の`$PROJECT`なし）
1. 門：作業ツリーがcleanでない、入力がHEADにない、中身がHEADと違う、14-8の確かめの出力、`manifest.json`の照らしの食い違い、`--out-dir`が作業ツリーの中か空でない、で拒む（exit 2、1行、数字・パスなし）。
2. 読んではいけないもの：道具のソースに`q2/points`・`q2/logs`・`runs_q2`・`runs_t12s33`・`t12s33_plan`・`PROJECT`・`os.environ`の文字列がない。描画の間に読み込みのモードで開いたファイルが2節の入力だけ（`MPLCONFIGDIR`を`tmp_path`にし、一度描いて字体のcacheを作ってから、matplotlibのパッケージのフォルダと`MPLCONFIGDIR`の外で開いたファイルを記録する）。
3. 9節の組のそれぞれで、`t12s33`と`all`が、すべての図（PDF・PNG・`_caption.tex`・JSON）と表（CSV・LaTeX）を書き、重なりが0件、字が8 pt以上。
4. 値の出ない点が図に描かれず、図の説明の文と表T8に出る。図の中の「Not drawn: n (caption)」の数が合う。外挿の値が描かれない。「Rule result」と「Not drawn」の書き分け（場合4）。
5. Aの帯：「決まる」のときだけ`pair_tokens`の範囲に描かれる。同じ範囲の帯が1本。色の規則。
6. 印：†・‡・§・¶が条件どおりに出る。§は`group`か`base_group`の（形、G0）の`n_null`≧1の比べ方3の行だけ、κの行に出ない、主の判定の行で「(§)」。入力の印の欄にあるすべての文字列が、表T8と記録に出る。
7. 名前と注記：凡例に「as implemented (muonh_up)」「baseline; no κ」「1 (no change)」があり、「proposed estimator」がない。4節の11の注記が図の説明の文に出る。Cの問いに「secondary」。
8. 訳：3節の表のすべての行が訳される。差し込みのある型（「{X}より上の組が欠けている」など）が正しく差し込まれる。表にない文字列は「other (see record)」になり、記録のunmappedに出る。
9. Dのκの線：β0.929で1.5193、β0.975で0.4566（4桁）。
10. 軸の範囲：4節の10の規則。＋∞で上向き、0で下向きの矢印。描く点のない面で「No value to draw」。
11. 値の形：`lr_how`、真偽の文字（14-8と`aggregate`の違い、知らない文字で止まる）、β、`pair_tokens`。
12. LRの元の塗り（塗り・白抜き・左半分）と、Bの＋、Dの横棒が、それぞれの意味だけに使われる。
13. 出し直し：`--q2-run 1`で`_r1`の入力を読み、図の名前に`_r1`が付く。最初の図が消えない。
14. 再現：同じ入力で2回描くと、PDF・JSON・CSV・LaTeXのバイトが同じ。
15. 記録のJSON：4節の4の項目がすべてある。
16. 重なりの確かめ：わざと重ねた小さな図（文字と点、文字と文字、文字と区切り線、図の外、8 pt未満の字）で、それぞれ見つける。重ならない図で0件。
17. 既存のテストが変わらず通る。

## 12. 手順、分担、日程
- 分担【決定：2026-11-24 16:49 EST】：図のチャットのClaude Code（Macの`~/Documents/soap-cbs-figs`、GitHubからの新しいclone）が、文書のcommit、実装、本物の値での図と表のcommitを行う。本番のチャット（14-8・`aggregate`の本番と出力のcommit）には、ユーザーを通して知らせる。
- mainへのmerge（本番の引き継ぎ書1-4と同じ）：branchは`origin/main`から切る（`feat/14-9-…`）。mergeは切り離したHEADで`git merge --no-ff`。mainが動いていたら、関わるファイルが変わっていないことをファイルの名前で照らしてから入れる。pushが拒まれたときのやり直しは2回まで。本番のチャットの作業ツリー・cloneには触れない。
- 段と日程（EST）：
  1. 文書のcommit（改定16、照らしの記録、このspec）：11/25の昼ごろまで。遅くとも11/25 23:59。
  2. 実装1（門、`t12s33`の図と表、訳、重なりの確かめ、テスト）：11/26の朝を目標（メンターへの「測定」の報告、T5Tは11/27）。
  3. 実装2（`all`、Q2の図と表）：11/28を目標。`aggregate`の出力は早くて11/26の夜、遅くて12/1。
  4. 本物の値での描画：それぞれの出力がmainに入った後。
- 11/26は感謝祭。人の手の空きは【未確認】。

## 13. 走らせ方（参考。コマンドはそのときにチャットのClaudeが書く）
- Mac（Terminal 1）で、図のclone（mainの、14-8か`aggregate`の出力を入れたcommit）から、`.venv-figs`のpythonで走らせる。クラスタは要らない。
- 出力は作業ツリーの外。人が開いて確かめた後、図のチャットのClaude Codeが`figures/`と`results/todo12_tables/`にcommitする（12節のmergeの規則）。

## 14. 決めの記録（このチャット、2026-11-24。時刻はEST）
| 時刻 | 決め | 出所 |
|---|---|---|
| 13:49 | Bの横軸は学習の進み（step÷K） | ユーザー（仮決定） |
| 14:13 | 色を付ける。Cの横軸は値から決める範囲 | ユーザーの指摘 |
| 14:18〜14:30 | 4つのoptimizerをすべて入れる。Aは1面。Dは1面 | ユーザーの指摘、承認 |
| 14:30 | 重なりの確かめと、値を見た後に変えてよいこと | ユーザー承認 |
| 14:36 | Aの実測CBSは背面の薄い帯 | ユーザーの指摘 |
| 15:14 | 独立レビュー1の指摘を入れる | ユーザー承認 |
| 15:30 | 𝔅_MuonHの照らしは案A（違いの表、測り方は変えない） | ユーザー承認 |
| 16:06 | nullの点の印§（判定は変えない） | ユーザー承認 |
| 16:19 | 試作v7の形 | ユーザー承認 |
| 16:40 | Bの点ごとのseedの帯をやめる。本文は4面の図だけ、付録はすべて | ユーザー承認 |
| 16:49 | 独立レビュー3の指摘1〜12を入れる。14-8の出力は`results/`の直下（16:40の`todo12_s33/`を取り消す）。文書のcommitと実装は図のチャットのClaude Code。照らしの記録の3節を承認 | ユーザー承認 |
- 未決：Q3の図とほかの図の並べ方（11/30の後）。3-3の曲線と流れMの曲線を同じ図に並べるか（11/30の後）。CPALの体裁と頁の上限（幅だけを変える）。

## 経緯：下書き4・5の変更（独立レビュー3の指摘。2026-11-24 16:49 ESTユーザー承認）
1. 出し直しの規則（10節、1節の`--s33-run`・`--q2-run`）。
2. commitの順と分担と日程（12節）。todo12.mdの版は改定16の後。
3. 14-8の出力の置き場所を`results/`の直下に戻した（spec 14-8と本番の引き継ぎ書に合わせる）。
4. 日本語の文字列から英語への対応表（3節）。「Rule result」と「Not drawn」を分けた。
5. 付録の表T1〜T8（6節）。事前登録が「並べる」とした項目を表に入れた。
6. 印を一般の規則にした（4節の9）。¶を足した。
7. 面ごとの「言えないこと」の注記（4節の11）。Cは副と明記。Dに`s1_comparison`の結果。
8. 1つの意味に1つの印（4節の6）：LRの元の3つ、Bの＋、Dの横棒。
9. 論文の幅で作る（4節の5）。`pdf.fonttype`＝42、300 dpi。下書き5で、試作v8（5.5×8.2 in、8 pt、重なり0件）に合わせ、長い注記と一覧を図の説明の文（`_caption.tex`）へ移した。
10. 実装を2段に分けた（12節）。図のcloneに専用のvenv（0節）。重なりの誤検出の扱い（8節）。
11. 照らしの記録の細部は、照らしの記録の最終版で直した。
12. 試作の文字列を写さないこと（冒頭）。commitの期限の書き方（冒頭）。
