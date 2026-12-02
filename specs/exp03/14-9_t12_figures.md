# spec 14-9：TODO12の図と付録の表 ― 14-8と`aggregate`の出力から描く

- 版：改訂2.1（2026-11-25 13:1x EST、比較実験の流れの図のチャットのClaude。ユーザー承認：2026-11-25 13:01 EST）。改訂2（mainの`5c104ed`。2026-11-25 07:48 ESTユーザー承認）からの変更は、末尾の「改訂2.1の変更」（実装2〔branch `feat/14-9-t12-figures-all`〕のレビュー）。改訂2までの変更は「改訂2の変更」「改訂1.1の変更」「改訂1の変更」、下書き1〜5の経緯は「経緯」。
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
- 事前登録：todo12.mdの「段階3-2・3-3」の節（647〜965行）、改定12〜15と、改定16（𝔅_MuonHの照らし。照らしの記録は`experiments/exp03_track3_baseline/todo/todo12_muonh_up_check.md`）、改定17（Q3の期限と載せる条件。mainの`244f502`）。このspecが引くtodo12.mdの版は、改訂0はmainの`6d81c20`の版、改訂1はmainの`244f502`の版（改定17を入れた後）。行番号は改定16より前の番号（改定16・17は末尾に足したので変わらない）。このspecと事前登録が食い違えば、事前登録が優先する。食い違いを見つけたら、実装を止めて報告する。
- 値：このspecを書いた時点で、3-2・3-3・Q2の値は、誰も見ていない。

## 0. 範囲と変えないもの
- 新しいファイル：
  1. `scripts/track3_cmp_t12_figures.py`（図と表の道具）
  2. `scripts/track3_fig_overlap.py`（重なりの確かめ。8節）
  3. `scripts/track3_cmp_t12_strings.py`（日本語の文字列から英語への対応表。3節）
  4. `tests/test_t12_figures.py`（`t12s33`のテスト）と、【改訂2】`tests/test_t12_figures_all.py`（`all`のテスト。15節の1の5）
  5. このspec：`specs/exp03/14-9_t12_figures.md`
- READMEは道具の行を足すだけ。
- 読み込むもの（変えない）：matplotlib、numpy、標準ライブラリ。`track3_cmp_q2`は定数（`BETA_VALUE`など）だけ。14-8の道具と`aggregate`は、状態の文字列の定数を読むときと、テストの模したデータを作るとき（9節）だけ読み込む。本番の描画は、出力のファイルだけを読む。
- 変えないもの：14-8と`aggregate`のコードとspec、凍結したファイル（27のファイル〔`c3e6025`〕、4つのファイル〔`53afcca`〕、spec 14-6の0節の12のファイル）、共有のコード3つ、既存のテスト、todo12.md（改定16は文書のcommitで入れる）、CLAUDE.md、既存の図と`results/`の中のファイル。
- 環境：図のclone（`~/Documents/soap-cbs-figs`）に専用のvenv（`.venv-figs`）を作り、Bridges-2の`$PROJECT/envs/soap`と同じ版を入れる（matplotlib 3.11.2、numpy 2.5.3、Python 3.12）。【改訂1】Pythonはuvの3.12.13（Bridges-2は3.12.14。パッチ版だけ違う。図はMacでだけ描く）。matplotlibが引く版も、CLAUDE.mdの記録に固定する（fonttools 4.67.0、pillow 12.3.0、contourpy 1.4.0、cycler 0.12.1、kiwisolver 1.5.1、pyparsing 3.3.3）。torchは入れない：`aggregate`は、part `t12s33`の道具とテストでは読み込まない（モジュールの最上位でも読み込まない）。part `all`の扱いは15節の1【改訂2】。流れMの作業ツリー（`~/Documents/soap-cbs`）の`.venv`には何も入れない。テストは、既存の`~/Documents/soap-cbs/.venv/bin/python`（読むだけ）ではすべて通ること。【改訂2】`.venv-figs`では`tests/test_t12_figures.py`が通り、`tests/test_t12_figures_all.py`は飛ぶ（飛んだ数を報告する。15節の1の5）。

## 1. 起動、入力の置き場所、門
- 起動：`python scripts/track3_cmp_t12_figures.py <part> --out-dir <dir> [--s33-run <n>] [--q2-run <n>]`。
  - `<part>`：`t12s33`（14-8の出力だけで描ける図と表：`t12_fig_A`、F1〜F4、T1〜T6、T8の14-8の分。改訂1で7節に合わせて直した）、`all`（すべての図と表）。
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
  6. 【改訂2】`all`だけ：`aggregate`の定数の照らし（15節の1の3。理由は`aggregate constants differ`か`aggregate constants unknown`）。
- 読んではいけないもの：Q2の点の記録・driverのlog・測りのledger（`q2/points/q2_*`、`q2/logs/q2_*`、`ledger/runs_q2/q2_*`）、3-3のledger・計画の記録・runのフォルダ。道具はこれらのパスを組み立てず、`PROJECT`も`os.environ`も読まない（テストで確かめる）。
- `--out-dir`は、作業ツリーの外で、ないか空のフォルダ。
- 【改訂1】門を過ぎた後、入力の形が2節と違う（知らない真偽の文字、欠けたキー、数でない値など）ときは、`t12 figures: stopped: <理由>`の1行でexit 2にする（理由に数字・パスを入れない）。part `t12s33`では`--q2-run`を使わず、記録に`null`と書く。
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
  - `cbs.pair`は`r(1/4x)`の形の名前。帯のバッチの値は`cbs.pair_tokens`を使う。【改訂1：実装1で分かった】14-8のコードは組の名前を`r(1/4)`（xなし）と書く。道具は`r(1/4)`と`r(1/4x)`の両方を読む。
  - 【改訂1】`t12s33_result.json`の`mode`の本番の値は、14-8のコードに名前つきの定数がなく、文字`production`を直に書く。案Cの印の文（「案Cの注記（Anvilで広げた）」）、‡の文（「4×のLRがβから移した値」）、場合4の文も同じ。道具の側に定数として置き、テストで14-8の出力と照らす。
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
| 12/5までに行えなかった（GPU時間の上限） / （期限） | not done (30 GPU-hour cap) / not done (deadline 2026-11-30) 【改訂1：改定17の8。「12/5までに」の部分は訳さず、括弧の理由を残す】 |
| 期限の後の測り / 使う測りの前の測り / 選ばれていない | measured after the deadline / earlier measurement / not selected |
| 記録が測りの一覧と合わない / 測り直しの規則と合わない：… / 記録の鎖：… | records disagree with the list / rerun rule not met: … / record chain: …【改訂2】記録の鎖の「…」は訳す（3-3節の`{tr}`） |
| 出ない（入る点が4未満） / （共通のjが4未満） / （平均が0以下） / （比が0以下のjがある） / （比が定まらないjがある） / （nかmのない点がある） / （クラスタが混ざる） | not available (fewer than 4 points) / (fewer than 4 common checkpoints) / (mean ≤ 0) / (a ratio ≤ 0) / (an undefined ratio) / (a point without n or m) / (clusters mixed) |
| 集め方によって判定が変わる（頑健でない） | verdict depends on aggregation (not robust) |
| σ̂で判定が変わる / σ̂の表に行がない | verdict changes with σ̂ / no σ̂ row |
| 測りのcommitが組で違う / 投入の記録にないjobがあった（…） / LRの倍率が出せない点がある | measurement commits differ / a job outside the submission record / a point without an LR multiplier。【改訂2】「投入の記録にないjobがあった（…）」の型の行は、「投入の記録にないjobがあった（そのjobの測りは使わない）」そのものの行（3-3節の付表1）に置き換える |
| probeの大きさに敏感（偏りの恐れ） | sensitive to probe size (possible bias) |
| 向きが合う / 向きが逆 / 実測の向きが決まらない / 実測の向きが決まらない（区間がない） / 推定の向きがない | direction agrees / direction opposite / measured direction undetermined / measured direction undetermined (no CI) / no estimated direction |
| 2倍以内で合う / 2倍を超えてずれる | within 2× / off by more than 2× |
| 桁が合う / 桁が合わない / 組がない | within 10× / off by more than 10× / no pair |
| 𝔅_MuonHは、βを変えたときの実測（ρ_meas）の向きを予測した / 倍率も2倍以内で予測した | 𝔅_MuonH predicted the direction of the measured change with β / and the factor within 2× |
| 𝔅_MuonH（muonh_up）の方がβの変化をよく表した / S1（s1_d0）の方が… | 𝔅_MuonH (muonh_up) tracked the β change better / S1 GNS (s1_d0) tracked … better |
- Claude Codeは、実装のはじめに、14-8と`aggregate`のコードから、図と表に出る欄に入りうる日本語の文字列（定数と、f文字列の型）をすべて抜き出し、この表で覆えないものの一覧を報告する（値は開かない）。覆えないものの訳は、チャットのClaudeがspecの改訂として決め、値を開く前に入れる。値を開いた後に見つかったものは「other (see record)」のまま。

### 3-2. 14-8の文字列の追加の対応表【改訂1。実装1が報告した、表で覆えない75件（`3508d21`の`strings_not_covered.json`）から。値は開いていない】
- 差し込みの記号：`{X}`＝組の名前1つ（「¼×→½×」に直す）、`{pairs}`＝「, 」で区切った組の名前（それぞれ直す。空なら「none」）、`{n}`＝整数、`{job}`＝job id、`{q}`＝量の名前（`r14`・`b_hat`・`rho_meas`・`b_c`・`b_c_ratio`。そのまま）、`{m}`＝手法（MuonW・Muon1・MuonH・Muon2に直す）、`{b}`＝βの数字（`975`なら「0.975」）、`{s}`・`{slot}`＝英語の名前（そのまま）、`{rest}`＝そのまま残す文字列、`{tr}`＝この節と3節の表で訳す文字列（訳せなければ全体を「other (see record)」）。
- 読み方の規則（実装1が足した4つを採る。2つを足す）：
  1. 日本語のない文字列は、そのまま残す。
  2. 組の名前だけの文字列は「¼×→½×」の形に直す。
  3. 先頭のrunの取っ手「(job <id>, serial <n>) 」は値として残し、残りを訳す。
  4. 「。」で区切った文は1文ずつ訳し、「; 」でつなぐ。1文でも訳せなければ全体を「other (see record)」にする。
  5. 【改訂1で足す】「; 」で区切った文（14-8の`sides_of`）も、1つずつ訳して「; 」でつなぐ。
  6. 【改訂1で足す】点の名前を含む理由「`<batch>x <状態>`」（例「1/4x 発散」）は「¼× diverged」、「`<手法>_<β>_<tokens>` <状態>」（例「muonw_975_131072 発散」）は「MuonW β 0.975 ¼× diverged」（tokensを1×＝524,288 tokensで割った倍率）。状態は3節の表で訳す。
  7. 【改訂1、2026-11-24 19:42 ESTユーザー承認】規則6の形の理由が「, 」で並ぶとき（例「1/4x 未同定, 1/2x 発散」）は、すべてが規則6の形なら1つずつ訳して「, 」でつなぐ（例「¼× unidentified (unbounded CI), ½× diverged」）。1つでもその形でなければ、全体を「other (see record)」にする。
- 単語と短い文：

| 日本語（14-8のコード） | 英語 |
|---|---|
| 上側 / 下側 / 両側 | upper side / lower side / both sides |
| 上 / 下（`b_c`の`side`） | above / below |
| 試した / 補間 / βから移した | tested / interpolated / from β |
| `{s}`（試した）などの`lr_how`の形 | LR tested / LR interpolated / LR from β（「（」より前の語で決める） |
| 約27〜52% / 約17〜37% | about 27–52% / about 17–37% |
| なし | none |
| 値 | value |
| 区別できる（単独。3-2の判定） | distinguishable |
| 帯の上 / 帯の下（単独の`direction`） | above band / below band |
| 表にない | not in the table |
| 収束しない | did not converge |
| 自由度が0 | zero degrees of freedom |
| (読めない最後の行) | (unreadable last line) |
| anvil（すべて） | anvil (all) |
| ledgerがない | no ledger |
| seedが1でない | seed is not 1 |
| job_endの行がない | no job_end record |
| 案Cの注記（Anvilで広げた） | extended on Anvil (case C) |
| 確かめ未了（LRの表のcheck_status） | check pending (LR table check_status) |
| 4×のLRがβから移した値 | 4× LR taken from another β |
| R14の点推定が(1/4, 1)の外 | R14 point estimate outside (1/4, 1) |
| r(1/4)の点推定が0.6を超える | r(¼×→½×) point estimate above 0.6 |
| 4つの組がすべて0.6以下 / 4つの組はすべて0.6以下 | all four pairs ≤ 0.6 |
| このバッチのref_stepsはDangらの表の値でなく計画の値 | ref_steps at this batch is the planned value, not Dang et al.'s |
| このバッチの長さはDangらの表の値でない（計画の値） | length at this batch is not Dang et al.'s (planned value) |
| nが3でない手法がある（式は√(1/n₁＋1/n₂)） | a method has n ≠ 3 (formula √(1/n₁ + 1/n₂)) |
| 区間が1を含む・含まないは記述で、判定ではない（todo12.md 798） | whether the CI contains 1 is descriptive, not a test (todo12.md 798) |
| 3-3のLは`final_val_loss_text`（5桁） | L of 3-3 is final_val_loss_text (5 digits) |
| TODO3・TODO8の照合は`final_val_loss_full` | TODO3/TODO8 matched on final_val_loss_full |
| (2)・(3)は値を開いた後に人が確かめる（上のrunの取っ手） | (2) and (3) are checked by a person after the values are open (run handles above) |
| fit_batchのexpが溢れたので、この道具で作った | made by this tool (fit_batch exp overflow) |
| driverのdecideは3-2の枠を入れない | driver's decide excludes the 3-2 slots |
| driverの最後の状態ではない | not the driver's final state |
| 点の状態 / 実測CBSの場合・状態・組 / 副の組 / S6の組 / 比べ方の状態 / 効果の文（σ̂の違いの`what`） | point state / measured CBS case, state, pair / secondary pairs / S6 pairs / comparison state / effect sentence |

- 差し込みのある型：

| 日本語の型 | 英語の型 |
|---|---|
| 区分A：{rest} | category A: {rest} |
| 表にない組み合わせ：point_end {s}, job_end {s} | unlisted combination: point_end {s}, job_end {s}（「なし」は「none」） |
| 欠けた組：{X}（{tr}）, {X}（{tr}）… | missing pairs: {X} ({tr}), … |
| またいだ組：{pairs} / 区間が0.6をまたぐ組：{pairs} | pairs whose CI crosses 0.6: {pairs} |
| 区間が作れない組：{pairs} | pairs without a CI: {pairs} |
| 最初に超えた組：{X} | first pair above 0.6: {X} |
| 参考：{pairs} | reference: {pairs} |
| TODO8の形の印（すべての組）は{pairs}がまたぐ | TODO8-style mark (all pairs): CI crosses 0.6 at {pairs} |
| 主の結果は場合{n}の範囲の組だけを見る（改定13の1） | the main result uses only the pairs of case {n} (revision 13 (1)) |
| 差がなくても9項目のどれかが「区別できる」になる見込みは{tr}（todo12.md 799） | chance that one of the 9 items is "distinguishable" with no true difference: {tr} (todo12.md 799) |
| βの側（0.{b}）：{tr} | β side ({b}): {tr} |
| 基準のβの側（0.{b}）：{tr} | base β side ({b}): {tr} |
| 実測CBSの主の結果が場合{n}（{tr}） | main measured-CBS result is case {n} ({tr}) |
| 範囲の外（{tr}） | out of range ({tr}) |
| nが3でない（{n}） | n ≠ 3 ({n}) |
| {m}のnが0（「, 」で並ぶ） | n = 0 for {m} |
| {q}の「出ない」「範囲の外」 | {q}: not available / out of range |
| {q}の区間が1を含むか | {q}: whether the CI contains 1 |
| 同定のバッチが{n}つ | {n} identified batches |
| 枠Fの数えるrunが{n}本ある（記録で最も早いものを使う） | {n} counted runs in slot F (the earliest in the records is used) |
| 記録の最後の行が読めない（job {job}） | last record line unreadable (job {job}) |
| LRの表の版が違う（job {job}のjob_start） | LR table version differs (job_start of job {job}) |
| K_maxが違う（job {job}のjob_start） | K_max differs (job_start of job {job}) |
| 始めなかった枠：{slot}（{rest}） | slot not started: {slot} ({rest}) |
| {tr}：{rest}（{rest}）（`marks_list`の`kind`・`text`・`source`） | {tr}: {rest} ({rest})（`kind`は3節の表の区分の訳。`text`は訳さず残す） |
| driverのdecideの状態 {s} が主の状態と違う（{tr}） | driver's decide state {s} differs from the main state ({tr}) |

- 覆わないもの：`{m} β0.{b}: 出ない（check inputs）`（check inputsの出力は門で拒むので出ない）。`aggregate`の分は3-3節【改訂2】。
- この節の訳を足した後も、図と表に「other (see record)」が出たら、記録の`unmapped`に出し、訳は足さない（3節の規則）。値を開く前に見つかったものだけ、改訂として足す。

### 3-3. `aggregate`の文字列の追加の対応表【改訂2。実装1が数えた59件と、独立レビューが見つけた1件（626行）。値は開いていない】
- 対象：実装1が機械的に数えた59件と、レビューが見つけた1件（626行「選ばれていない：{理由}」）。spec改訂1の「60件」は見積もりだったので、改訂2で「59件＋1件」と書き直す。`q2_summary.txt`だけの文（1383・1387行）とW&Bだけの文（1556行）は、道具が読まないので訳さない。`manifest.json`に日本語はない。
- 差し込みの記号（3-2節に足す）：
  - `{g}`＝組の名前。形は`q2_(muonw|muon1|muonh|muon2)_(95|975|929)_s([1-3])`（`track3_cmp_q2.py` 118〜119行の14組）。訳では「<手法> β 0.<β> seed <n>」（例「MuonH β 0.975 seed 1」）。表のCSVには元の名前の列も残す。
  - `{dir}`＝向きの5語だけ（向きが合う、向きが逆、実測の向きが決まらない、実測の向きが決まらない（区間がない）、推定の向きがない）。`{mag}`＝倍率の2語だけ（2倍以内で合う、2倍を超えてずれる）。`.+`にしない（全角の括弧を含む語で切り違えるため）。
  - `{k}`＝向き・倍率の数の括弧の中の数（1か2）。3-2節の`{n}`（整数）とは別の名前にする。
- 並びの読み方（3-2節の規則に足す）：
  - 規則8：「出ない（」と「）」の間の並びは、「、」のすぐ後に「q2_」が来る所でだけ区切る（理由の中の「、」で切らないため）。項目は1つか2つ。各項目は「{g}を使わない：{tr}」。
  - 規則9：向き・倍率の括弧の中の数の並びは1つか2つ（出た語だけを数えるため。1083〜1085行）。
- 単語と短い文・型は、下の付表1・2のとおり。

- 付表1：単語と短い文（`aggregate`の行番号は`bd6eda7`）
| 日本語 | 英語 |
|---|---|
| 確かめの組（`role`、93・1218行） | check group |
| 読めない（`q2_points.csv`の`state`、1294行） | unreadable |
| 終わりの時刻が期限の前と分からない測り（値を並べない）（102行） | measurement whose end time is not known to be before the deadline (values not listed) |
| 出ない（バッチの系列数がない）（744行） | not available (no batch size in sequences) |
| 出ない（組を使わない）（995行） | not available (group not used) |
| 実測がない（860行。実測の記録がない） | no measured record |
| 実測の値がない（866行。値が正で有限でない） | measured value not positive and finite |
| B̂の値がない（965行。値が正で有限でない） | B̂ not positive and finite |
| Anvilの中身がない | Anvil selection record missing |
| Anvilの中身が_final.jsonと合わない | Anvil selection record does not match _final.json |
| 選び直しができない | re-selection failed |
| 選び直したrunが中身のrunと違う | re-selected run differs from the selection record's run |
| 測ったクラスタの中身がない | measured cluster's selection record missing |
| 測ったクラスタの中身にlocalizedがない | measured cluster's selection record has no localized entry |
| 測ったクラスタの中身のlocalizedがAnvilの中身・_final.jsonと合わない | measured cluster's localized entry does not match Anvil's selection record or _final.json |
| 測ったクラスタの中身のrunがAnvilの中身と違う | measured cluster's selection record has a different run from Anvil's |
| 測ったクラスタの中身の8点がAnvilの中身と違う | measured cluster's selection record has different 8 points from Anvil's |
| 使う測りのledgerがcompleteでない | ledger of the measurement used is not complete |
| ledgerの中身のSHA-256が測ったクラスタの中身と違う | ledger's selection-record SHA-256 differs from the measured cluster's selection record |
| ledgerのrunがAnvilの中身と違う | ledger's run differs from Anvil's selection record |
| ledgerの選び直しの記録が_final.jsonと合わない | ledger's re-selection entry does not match _final.json |
| ledgerの区画0のSHA-256がdriverの定数と違う | ledger's block-0 SHA-256 differs from the driver constant |
| ledgerのmeasure_halvesが真でない | ledger's measure_halves is not true |
| ledgerのtree_cleanが真でない | ledger's tree_clean is not true |
| ledgerのクラスタがdeltaaiでない | ledger's cluster is not deltaai |
| ledgerのdriverのSHA-256がHEADのdriverと違う | ledger's driver SHA-256 differs from HEAD's driver |
| 点の記録がj1〜j8の8つでない | point records are not exactly j1–j8 |
| 点の記録が読めない | point records unreadable |
| 点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う | point records' group, run, j, s or checkpoint SHA-256 differ from Anvil's selection record |
| 点の記録のjob idがledgerと違う | point records' job id differs from the ledger |
| 飛ばした点の記録が無効でない | a skipped point's record is not marked invalid |
| 飛ばした点の記録のdriver・commit・クラスタがledgerと違う | a skipped point's driver, commit or cluster differs from the ledger |
| 点の記録のdriver・commit・クラスタがledgerと違う | point records' driver, commit or cluster differ from the ledger |
| 飛ばした点のjがledgerのskip_jと違う | skipped js differ from the ledger's skip_j |
| 使う測りのledgerがない | no ledger for the measurement used |
| 使う測りの終わりの時刻が読めない | end time of the measurement used unreadable |
| 投入の記録にないjobがあった（そのjobの測りは使わない）（既存の行「投入の記録にないjobがあった（{rest}）」を、この文そのものの行に置き換える。足すと既存の行が先に当たるため） | a job not in the submission record (its measurements are not used) |

- 付表2：差し込みのある型
| 日本語の型 | 英語の型 |
|---|---|
| 選ばれていない：{rest}（626行。`{rest}`は英語） | not selected: {rest} |
| 記録の鎖：{tr}（3節の既存の行「{rest}」を直す） | record chain: {tr} |
| 12/5までに行えなかった（期限）：{rest}（452・455行。`{rest}`は英語） | not done (deadline 2026-11-30): {rest} |
| 測ったクラスタの中身の_final.jsonへの鎖が通らない（{rest}）（512行。`{rest}`は英語） | measured cluster's selection record does not chain to _final.json ({rest}) |
| 出ない（{g}を使わない：{tr}）／出ない（{g}を使わない：{tr}、{g}を使わない：{tr}）（923行。規則8） | not available ({g} not used: {tr}) ／ not available ({g} not used: {tr}; {g} not used: {tr}) |
| 実測が出ない：{tr} | measured value not available: {tr} |
| 実測が範囲の外：{tr} | measured value out of range: {tr} |
| 組を使わない：{tr} | group not used: {tr} |
| B̂が出ない：{tr} | B̂ not available: {tr} |
| B̂が範囲の外：{tr} | B̂ out of range: {tr} |
| 向き：β0.{b} {dir}、β0.{b} {dir}（{dir} {k}）／（{dir} {k}、{dir} {k}）（規則9） | direction: β {b} {dir}, β {b} {dir} ({dir} {k}) ／ ({dir} {k}, {dir} {k}) |
| 倍率：β0.{b} {mag}、β0.{b} {mag}（{mag} {k}）／（{mag} {k}、{mag} {k}）（規則9） | factor: β {b} {mag}, β {b} {mag} ({mag} {k}) ／ ({mag} {k}, {mag} {k}) |
| β0.{b}：ρ_measが出ない／範囲の外／ない | β {b}: ρ_meas not available ／ out of range ／ missing |
| β0.{b}：ρ_estが出ない | β {b}: ρ_est not available |
| β0.{b}：{tr} | β {b}: {tr} |
- `{dir}`・`{mag}`の訳は、3節の既存の行（向きが合う＝direction agrees など）。
- 主の判定の文（`main_judgment.text`）は「。」で区切り（3-2節の規則4）、各文を`MAIN_DIRECTION`・`MAIN_FACTOR`の訳か、上の「向き：」「倍率：」の型で訳す（表T7cに出る。図には書かない）。


## 4. どの図と表にも当てる決まり
1. 値と印は2節の入力だけから読む。判定・区間・状態・印は出力のものを使い、作り直さない。例外（道具が作るもの）は次の3つだけ：Bの除いた点の印（`lr_mult`＜0.1を読むだけ）、Dのκの比の線（`aggregate`の`kappa`と同じ式）、§の印（4節の9の§の規則）。
2. 値の出ない点（状態が「同定」でない点、「出ない」「範囲の外」、`state`が「値あり」でない点、使わない測り・組、期限の後の測り、正でない値）は、値を描かない。外挿の値（`kstar_extrapolated`）は描かない。値の出ない点はすべて、表T8（6節）に名前・状態・理由（3節の訳と元の文）を書く。図の枠の外には「Not drawn: n (caption)」と数だけを書き（0なら「none」）、名前と理由（訳）は図の説明の文（4節の5の`_caption.tex`）に書く。
   - 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】説明の文の「Not drawn」の一覧で、理由の文が状態の語（例「not available」「out of range」）で始まるときは、前に付ける状態の語を省く（「not available: not available (…)」としない）。数が1なら「1 point」と単数で書く。
3. 文字は英語（3節の訳）。凡例・注記・「Not drawn」・印の説明は、すべてグラフの枠の外。グラフの枠の中に文字を置かない。
   - 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】図の中の記号つきの文字（B̂、σ̂、𝔅など）は、組み合わせの文字（U+0302など）でなく、mathtext（`$\hat{B}$`、`$\hat{\sigma}$`、`$\mathfrak{B}$`）で描く。組み合わせの文字は、matplotlibで帽子が描かれないことがある（実装2の試し描きで、Cの横軸とF6の「B̂」の帽子が消えた）。
4. 出力：図ごとにPDF（`pdf.fonttype`＝42）とPNG（300 dpi）と、図の説明の文（`<図の名前>_caption.tex`。4節の11の注記、「Not drawn」の一覧、印の一覧、入力の出所）と記録のJSON（入力のSHA-256、HEAD、門の結果、描いた点と描かなかった点と理由〔元の文と訳〕、付けた印、軸の範囲、重なりの確かめの結果、unmappedの一覧、道具の版）。【改訂2】記録の項目に、`caption_notes`（説明の文の行）、`note_lines`（図の中の注記の行）、`rule_results`（「Rule result」の行）、Python・matplotlib・numpyの版と`platform`を足す。part全体の記録`t12_record_<part>[_r<n>].json`も書く（15節の2）。PDFは`metadata={"CreationDate": None}`で、同じ入力から同じバイトにする。表はCSVとLaTeX（`booktabs`）。
5. 大きさ：論文の本文の幅で作る。本文の4面の図は5.5×8.2 in（2×2。試作v8で8 ptの字と重なり0件を確かめた形）、`t12_fig_A`は5.5×3.75 in（【改訂1.1、2026-11-24 21:57 ESTユーザー承認】帯の凡例の1行を足したため。改訂1までは5.5×3.6 in）、付録の図は幅5.5 in。字はその大きさで、軸・目盛り・凡例・注記が8 pt、見出しが9.5 pt。図の中の注記は1面に1行までとし、それより長い注記・一覧は図の説明の文に書く。縮めて載せない（頁が足りなければ図を2頁に分けるか、表と説明の文に移す。描くものは変えない）【確認：`paper/paper_en.tex`は`iclr2027_conference`の体裁】。【改訂1：改定17】CPAL 2027への投稿はやめた（2026-11-24）。出す先と体裁は未定なので、幅5.5 inのまま作り、体裁が決まったら幅だけを変える。描くものは変えない。
   - 【改訂1】図の中の注記の「1行」は、枠の外の「Not drawn: n (caption)」と記号の説明を、1つの行にまとめたもの（例「Not drawn: none · † extended on Anvil (case C) (6)」）。入りきらないときは、記号の説明を説明の文に回し、図の行には記号と数だけを書く（例「† (6) · ‡ (4), see caption」）。
   - 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】注記の1行に入らないときの段（実装2〔`feat/14-9-t12-figures-all`〕の決めを採り、最後の段を足す）：(1) 記号の説明を書く。(2) 記号と数だけを書く（改訂1）。(3) 記号を並べて「see caption」とする（例「†‡ see caption」）。(4) 記号を書かず、説明の文だけに回す。(5) それでも入らなければ、注記を2行にし、面の下の余白を広げる（図の高さを変える。8節で許した置き方の直し）。どの段でも、図に必ず残すのは「Bold: main test (MuonH)」（Dだけ）、「, § applies」（当たるとき）、「Not drawn: n (caption)」の順。記号の説明から先に、説明の文へ回す。
6. 色と形（1つの意味に1つの印）：
   - 色＝比べる組。橙`#eb6834`＝WDの組（MuonW・Muon1）、青`#2a78d6`＝Hyperballの組（MuonH・Muon2）。
   - 組の中：MuonW・MuonHは実線と丸、Muon1・Muon2は破線と四角。
   - LRの元（A、F1、F3のK*の点）：試した（`tested`）＝塗り、補間（`interpolated`）＝白抜き、βから移した（`from_beta`）＝左半分の塗り（`fillstyle="left"`）。この3つは、LRの元の印にだけ使う。
   - 推定量：𝔅_MuonHは三角。S1 GNSは、B・Cでは各optimizerの形、Dでは×。
   - Bの`lr_mult`＜0.1の点（`level_mean`から除く点）：小さな＋。
   - Dの実測：太い横棒の印（`_`）と区間。
   - 紫`#6250d6`はDのドラフトの式の線だけ（F5・F6を除く）。灰色`#9a9a9a`は2つの組がまざる帯と「1」の線（【改訂2】Cのy＝xと×1/10・×10の線も）。【改訂1.1、2026-11-24 21:57 ESTユーザー承認】灰色の帯の名前の字だけは、読めるよう濃い灰色`#6b6b6b`にする（帯の塗りは変えない）。
   - 例外：F5・F6は色＝β（β0.95：黒`#111111`、β0.975：緑`#1baf7a`、β0.929：紫`#6250d6`）。
   - 字体はSTIX（`STIXGeneral`、mathtextは`stix`）。
7. 名前：推定量は「𝔅_MuonH as implemented (muonh_up)」「S1 GNS (baseline; no κ)」（「proposed estimator」とは書かない）。Aの帯は「first pair (b, 2b) with K*(2b)/K*(b) > 0.6」。【改訂1.1、2026-11-24 21:57 ESTユーザー承認】AとF3の上の段の縦軸は「Steps to val loss 3.28, K*」（F3は、改訂1の「実装1の軸の名前を採る」の例外）。A・F1・F3・F4の横軸の名前は「Batch size (tokens)」に揃える（F4・F1の下の段の組の軸「Pair (b, 2b)」はそのまま。F4は実装1のとおり横軸の名前を書かず、組の目盛りだけ）。Cの横軸は「B̂ (tokens): two-point conversion from K* at 1× and 4× (not a measurement of B_noise)」。Bの縦軸は「Estimated noise scale (tokens)」、【改訂2】Bの横軸は「Training progress (fraction of K)」（目盛りは1/8〜1。15節の4）、Cの縦軸は「Estimated noise scale, level mean (tokens)」。Dの縦軸は「Ratio to β = 0.95」、線は「Draft formula: κ ratio (other factors fixed)」、灰色の線は「1 (no change)」。
8. 本文の図の一番上：4つのoptimizerと塗り（LRの元の3つ）の凡例の1行と、「Compared: WD pair (orange) and Hyperball pair (blue) only.」の1行。
9. 印：
   - 一般の規則：入力の印の欄（`marks`、`marks_14_8`、`mark`、`failed_mark`、`undefined_counted_as_1`、`robust`、`sigma_hat_*`、`half_note`、`check_status`、`case_c`、`marks_list`、`unused_reason`）にある文字列は、すべて表T8と記録に出す。図には、次の記号だけを点か行に付け、枠の外に記号の説明と数を書く。
   - †：案Cの注記（`case_c`が真）。説明の文は「† extended on Anvil (case C)」【改訂1】。
   - ‡：4×のLRがβから移した値（14-8の`marks`の文）。説明の文は「‡ 4× LR taken from another β」【改訂1】。
   - §：比べ方3の行で、nullの点を除いた【決定：2026-11-24 16:06 EST、照らしの記録3節の6】。規則：`q2_comparisons.csv`の比べ方3、`aggregation`＝G0、`estimator`が`muonh_up`か`s1_d0`の行について、`q2_levels.csv`の（`group`、`form`＝その`estimator`、G0）の行と（`base_group`、同じ形、G0）の行のどちらかで`n_null`≧1なら付ける。κの行には付けない。Dでは推定の点に外側の輪を付け、主の判定の行なら主の注記に「(§)」を添える。説明の文：「§ null points (bound vacuous) excluded: <行>: <数> points」。
   - ¶：そのほかの印がある（表T8を見よ）。説明の文は「¶ other marks, see Table T8」。
   - 【改訂1】同じ位置に重なる同じ色の点に付く記号は、1つにまとめる（数は点ごとに数える）。
   - 【改訂1.1、2026-11-24 23:5x ESTユーザー承認。実装〔`69e2ba6`〕が足した規則を採る】記号の置き場所（AとF3）：候補の位置のうち、記号の箱の中心が自分の点に、ほかのどの点よりも近く、ほかと重ならない所に置く。候補で見つからなければ、自分の点のまわりの輪の上（粗い輪、次に0.5 pt・3°刻みの細かい輪）を探す。それでも見つからなければ、重なっても自分の点に最も近い所に置き、重なりの確かめ（exit 1）で人が開いて判断する（8節）。どの点の記号かは、説明の文の点の名前つきの一覧で確かめられる。F1・F4と本文の4面の図（B〜D）とF5〜F7にも当てる【改訂2】。記号を付ける点と印の欄の読み方は15節の3。
10. 軸の範囲の規則（値を見る前に決める）：
    - 範囲は、その面に描く点の点推定と、区間の端のうち正で有限のものだけから作る。区間の端が0なら下へ、＋∞なら上へ、点から枠の端までの矢印を描く。正で有限の端がなければ点推定だけで作る。描く点がなければ、枠の外に「No value to draw」と書き、既定の範囲（A・B：10³〜10⁷、C：10⁵〜10⁷、D：1/4〜4）。
    - A・Bの縦軸：最小÷1.5〜最大×1.5（log）。
    - Cの横軸：Cに描く点の最小÷2〜最大×2。縦軸：横軸の範囲を、Cに描く推定値とseedの幅が入るよう、最小÷2・最大×2まで広げる。
    - 【改訂2】tokensの軸（B・C・F5・F6）の目盛りは15節の6。
    - Dの縦軸：最小÷1.2〜最大×1.2を2のべき乗の区切りに広げ、少なくとも1/4〜4。Dの横軸：1−β＝0.0125〜0.1（log₂）、目盛り0.0125・0.025・0.05・0.071・0.1の下にβ。
    - 【改訂1：実装1の仮の決めを採る】付録の図：比の軸（log₂。F1の上の段、F3の下の段）は、点・区間の端・1・帯の端を含めて最小÷1.2〜最大×1.2。差・損失・r(b)の軸（線形。F1の下の段、F2、F4）は、点・区間の端・基準の線（0、0.5、0.6）・帯の端を含めて、幅の15%を両側に足す。F3の上の段はAと同じ。同じ段の面は縦軸の範囲を共有する。
    - 【改訂1、2026-11-24 20:00 ESTユーザー承認】比の軸の目盛り：候補{1/4、1/2、2/3、0.8、0.9、1、1.1、1.25、1.5、2、4}から、次の順で選び、小数で書く（「2⁰」の形にしない）。(1) 範囲に入れば1を置く。(2) 範囲に入る候補を、下の端に近いもの、上の端に近いもの、の順に試し、置いた目盛りの字と重ならなければ置く。(3) 残りを1に近い順に同じく試す。結果が3つ未満でもよい。描くものと範囲は変えない。
11. 「言えないこと」の注記（todo12 894〜913行から）。図の説明の文（`_caption.tex`）に、面ごとに次の文を書く。図の中には、Cの問いの「secondary」と、Dの「Bold: main test (MuonH)」だけを書く：
    - A：「Across-pair differences are not tested; WD/Hyperball states: Fig. F1.」
    - B：「Across-optimizer differences are not tested. Per-checkpoint estimates ≠ whole-run steps.」
    - C：問いの行に「secondary」。「Order-of-magnitude check only; chosen after 3-1 values were seen (todo12). B̂ is not a measurement of B_noise. S1 GNS has no κ factor.」
    - D：「Effects of β include the LR chosen for each β (same LR as β 0.95 only: MuonW, Muon1/2 β 0.929). One seed per estimate (MuonH β 0.95: seeds 1–3).」と、`s1_comparison`の結果（【改訂2】`written`が偽なら「𝔅 vs S1: not compared (conditions not met)」、真で`text`がNoneなら「𝔅 vs S1: compared, no statement (rule not met)」、真で`text`があればその訳）。
    - F1：「Effective LR not matched; band is an assumption, not a measurement. No multiple-comparison correction.」
    - F3・F4：Dと同じLRの1行。
    - 【改訂2】F5：Bの文とDのLRの1行。F6：Cの文とDのLRの1行。F7：Dの文とLRの1行と、15節の5の感度の文。
12. 本物の値で描いた図と表のcommitは、門を過ぎた後に、図のチャットのClaude Codeが`experiments/exp03_track3_baseline/figures/`と`…/results/todo12_tables/`に行う（12節）。

## 5. 本文の図（4面、`t12_fig_main`）と、Aだけの図（`t12_fig_A`）
メンターのイメージ図の形：2×2の面、各面に色の帯の見出し（A：青、B：橙、C：緑、D：紫）、問いの1行、面の間に細い区切り線。【改訂2】各面の凡例の中身と置き場所は15節の4。

### A. Observation of Critical Batch Size（Q1。β＝0.95）
- 問い：How much can we reduce the number of steps by increasing batch size? (β = 0.95)
- 1面に4つのoptimizer。横軸：バッチ（tokens、log₂、2¹⁷〜2²¹と¼×〜4×）。縦軸：K*（log。名前は4節の7）。
- 点：`state`が「同定」の点だけ、K*とFieller 95%区間。LRの元の塗り（4節の6）。4つのoptimizerは横にずらす（×0.955、0.985、1.015、1.045）。
- 線：各optimizerの1×のK*を通る完全なscalingの細い点線（1×が同定でなければ描かない）。【改訂1】説明の文に「Dotted lines: perfect scaling through each optimizer's 1× K*.」を書く（図の中には書かない）。
- 実測CBSの帯：`cbs.status`が「決まる」のoptimizerだけ、`cbs.pair_tokens`の範囲を背面の薄い帯で塗る。同じ範囲の帯は1本にまとめ、帯の上（枠の外）に名前を書く。色は、同じ比べる組だけならその色、まざれば灰色。「決まる」でないoptimizerは、帯を描かず、「Rule result」（場合4）か「Not drawn」（ほか）に訳を書く。参考の組（場合1・3）は描かない。
- 描かないもの：β0.975・0.929（付録F3）、CBSより右をすべて塗る帯。
- 【改訂1.1、2026-11-24 21:57 ESTユーザー承認】結ぶ線（根拠：4節の6の線の形、6節のF3の「Aと同じ描き方」、試作v8）：
  1. 同じoptimizerの描いた点を、バッチの順に、ずらした位置どうしで結ぶ。形は4節の6（MuonW・MuonHは実線、Muon1・Muon2は破線）、色は組の色。
  2. 描かない点（4節の2）で切り、またがない。両隣が描かれない点は点だけ。切れ目は「Not drawn」に別に数えない（描かない点そのものは数える）。
  3. 太さ：結ぶ線1.0 pt、完全なscalingの点線0.6 pt。凡例の線は1.0 pt（描いた結ぶ線と同じ）。
  4. 重ねの順：帯＜完全なscalingの点線・結ぶ線＜区間＜点。白抜きの点の中に線が見えないようにする。
  5. 完全なscalingの点線は、点と同じ倍率でずらす（描いた1×の点を通る）。
  6. 結ぶ線を記録のJSONの描いたもの（`what`＝`line`、結んだ点の一覧）に書く。
- 【改訂1.1、2026-11-24 21:57 ESTユーザー承認】帯の凡例：枠の外の、x軸の名前と「Not drawn」の行の間に、凡例の1行を置く。帯の見本（中が白、縁が灰色の四角。灰色の塗りは「組がまざる帯」の意味に使っているので使わない）と、4節の7の帯の名前。これは凡例で、4節の5の注記の1行には数えない。本文の4面の図では、Aの面の下に置く。
- 【改訂1.1、2026-11-24 21:57 ESTユーザー承認】説明の文に足す：「Band: first pair (b, 2b) with K*(2b)/K*(b) > 0.6; band color is the pair color, gray when the pairs are mixed.」と「K*: fitted steps to reach val loss 3.28, with 95% Fieller CI.」。

### B. Evolution of Estimated Critical Batch Size（Q2の比べ方1。β＝0.95）
- 問い：How does the estimated noise scale change during training? (β = 0.95)
- 横軸：学習の進み（`progress`、1/8〜8/8）。縦軸：推定（tokens、log）。
- 点：`q2_points.csv`の、`group`＝`q2_<m>_95_s1`、`role`＝「使う」、`part`＝`whole`、`form`がMuonHでは`muonh_up`と`s1_d0`・ほかでは`s1_d0`、`state`＝「値あり」、`b_tokens`＞0の行。jの順につなぎ、描かない点で線を切る。`lr_mult`＜0.1の点は小さな＋で描き、点線でつなぐ。MuonHの`muonh_up`は三角・太線。
- 描かないもの：実測のCBS、ほかのβ（F5）、seed 2・3。

### C. Estimated vs. Measured Critical Batch Size（Q2の比べ方2、副。β＝0.95）
- 問い：Is the estimate within an order of magnitude of the two-point conversion? (β = 0.95, secondary)
- 横軸：B̂（`b_hat.value`×`unit_tokens`）と区間（横棒）。縦軸：G0の`value_tokens`（`used`が真）。
- 点：4つのoptimizerの`s1_d0`と、MuonHの`muonh_up`。MuonHの`muonh_up`に、`seeds.muonh_up.range_tokens`を縦棒で付け、値のあるseedの数を凡例に書く（判定に使わない）。
- y＝xの線と、[1/10, 10]を示す灰色の破線2本（【改訂2】塗らない。灰色の塗りは「組がまざる帯」の意味なので）。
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
  - 【改訂1】縦軸の名前は、14-8の`ratio_of`・`difference_of`（「muon1÷muonw」の形）から作る：上の段「K*(Muon1) / K*(MuonW)」、下の段「r(Muon1) − r(MuonW)」（Hyperballの列はMuon2とMuonH）。点の形は菱形（どのoptimizerの形とも違う）、色は組の色。2つ以上の点から作る値の塗りは、元の点のLRの元のうち最も弱いもの（試した＞補間＞βから移した）。
- F2（3-2の揺れ、S5）：手法ごとに、K＝3,250の最終val lossのseed 1〜3の点と平均（`s32`）。WD・Hyperballの判定の訳。「Same tokens (K = 3,250); a different question from F1」。
  - 【改訂1、2026-11-24 19:40 ESTユーザー承認】seedの点は、枠で決まった横のずらし（枠F：−0.12、S2：0、S3：＋0.12。手法の位置からの差）で置く。走らせ直し（seedが1〜3でないrun）は元の枠の位置に置き、説明の文に「Slot <枠>: seed <n> (rerun)」と書く。見出しは「(β = 0.95, 1×, slots F, S2, S3)」。値は変えない。平均は横棒。【改訂2】説明の文は「<手法>: Slot <枠>: seed <n> (rerun).」（手法名を付ける）と、同じ枠に2本以上のときの「<手法>: Slot <枠>: <k> counted runs.」。
- F3（momentumの実測、S4）：手法ごとの小さい4面。上の段：βの3水準のK*（Aと同じ描き方。βは線の太さと形：β0.95は太い実線、0.975は細い破線、0.929は細い点線）と実測CBSの帯（「決まる」のときだけ）。下の段：バッチごとのK*の比（各β÷β0.95、`momentum`）と区間、1の線。
  - 【改訂1.1、2026-11-24 21:57 ESTユーザー承認】「Aと同じ描き方」は、点・区間・塗り・帯・結ぶ線の切り方（5節のAの結ぶ線の2・4）を指し、線の形と太さは、Aの4節の6の形でなくβで決める（上の文）。帯の説明の文（5節のAの「Band: …」）をF3の説明の文にも書く。
  - 【改訂1】完全なscalingの線は引かない（3つのβで線が増えて点が読めなくなるため。βごとの比は下の段にある）。βで横にずらす（β0.95：×1.0、0.975：×1.03、0.929：×0.97。上と下の段で同じ）。帯の名前は帯の上（枠の外）に、その帯のβを書く。同じ面で隣り合う帯の間には、細い白い隙間（2 pt）を入れる。
- F4（r(b)）：12条件のr(b)と区間、0.5・0.6の線、主の結果の訳。12の小さい面。S6の組には¶。
  - 【改訂1】0.6の線は黒の破線、0.5の線は黒の点線（凡例に書く）。
- 【改訂1】付録の図の名前：`t12_fig_F1`〜`t12_fig_F7`。見出しと軸の名前の言い回しは、実装1のもの（`3508d21`）を採る。
- F5（Q2の比べ方1の全β）：手法ごと（MuonHは2つの推定量）の小さい5面、色はβ。【改訂2】細部は15節の5。
- F6（Q2の比べ方2の全条件）：Cと同じ描き方で、手法ごとの小さい4面、色はβ。【改訂2】細部は15節の5。
- F7：`sigma_hat_tables`がNoneでないときだけ。Dと同じ形を、σ̂で作り直した表で描いた図。Noneなら作らず、記録に「not drawn: sigma_hat_tables is None」。【改訂2】実測の出どころと説明の文は15節の5。

### 表（CSVとLaTeX。`t12_table_T<n>`）
| 表 | 中身 | 出所 |
|---|---|---|
| T1 | 60点のK*と区間、状態、本数、LRの元、案C、確かめ、印 | `t12s33_kstar.csv` |
| T2 | 12条件のr(b)と区間、実測CBSの主の結果（場合・状態・組・文）、副、S6 | `t12s33_result.json`の`conditions` |
| T3 | WD・Hyperballの比べ（K*の比、r(b)の差、状態、帯、効果の文）と、momentumのバッチごとのK*の比 | `comparisons`、`momentum` |
| T4 | 手法・βごとのR14・B̂・ρ_meas・b_c・b_cの比（点推定、区間、「出ない」「範囲の外」と理由、`includes_1`、印） | `t12s33_q2_input.json`、`r14` |
| T5 | 3-2（手法ごとのn・平均・標準偏差、WD・Hyperballの式と判定）、σ̂と区間、σ̂の表を作ったか | `s32`、`sigma` |
| T6 | 記録だけ：Dangらとの照合（801行）、K̂*/K（786行）、Bcrit・B* | `dang`、`khat`、`conditions` |
| T7a〜T7d【改訂2】 | Q2：比べ方2・3のすべての行（G0〜G5、頑健さ、σ̂、印）、主の判定の行、S1との比べ、seed 1〜3の値、前半の注記、組の値と点の数・除いた理由の数 | `q2_comparisons.csv`、`q2_levels.csv`、`q2_aggregate.json` |
| T8 | 値の出ない点と、すべての印（元の文と訳） | すべての入力 |
- T1〜T6は`t12s33`で、T7a〜T7d【改訂2】・T8は`all`で作る（T8は`t12s33`でも14-8の分を作る）。
- 【改訂2】T7a〜T7dの欄と、T8のQ2の範囲は15節の5。
- 【改訂1】T5・T6は「項目・欄・値」の3列の形。値の出ない量は、値と区間の欄を空にし、状態と理由の欄に訳を書く。T8のLaTeXには日本語の元の文の列を入れない（元の文はCSVと記録のJSONに残す）。
- 【改訂1、2026-11-24 19:38 ESTユーザー承認】訳さず残す差し込み（3-2節の`{rest}`）に日本語があるとき、LaTeXの表のセルは「see CSV (Japanese text)」、図の説明の文（`_caption.tex`）の項目は「see record (Japanese text)」に置き換える。CSVと記録のJSONには元のまま残す。道具が書くどの`.tex`にも日本語の文字を入れない。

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
- 少なくとも3つの組：普通の場合、欠けの多い場合（「決まらない」「誤差の範囲で決まらない」「はさめず」「範囲の外」「出ない」、場合4、nullの点、期限の後の測り、使わない組、σ̂の表あり、unmappedの文字列）、極端な場合（推定がB̂の100倍・1/100、ρ_measの区間の上端が＋∞・下端が0、K*が10倍違う手法）。【改訂1.1、2026-11-24 21:57 ESTユーザー承認】欠けの多い場合に、Aのβ0.95の中ほどの点（例：Muon1の½×）が値の出ない点になる形を含める（結ぶ線が切れることを試すため）。driverの筋書きだけで作れなければ、14-8のJSONを、`aggregate`と図の両方に渡す前に同じ形で直してよい。直した所をテストに書く。
- 模したデータの図と表は作業ツリーの外に出す（テストは`tmp_path`）。

## 10. 出し直しの規則（改定14の13、todo12の誤りの表）
- `aggregate`か14-8の出力が出し直されたとき、最初の出力を消さない。出し直しは1節の`_r<n>`のフォルダに入る（置くのは本番のチャット）。
- 図と表は、最初の出力と出し直しの出力の両方で描き、ファイルの名前に`_r<n>`を付ける。古い図と表は消さない。
- 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】part `all`の名前は、`--s33-run <n>`なら`_s33r<n>`、`--q2-run <m>`なら`_q2r<m>`を付ける（両方なら`_s33r<n>_q2r<m>`）。どちらの出し直しかを名前で読めるようにするため。part `t12s33`は`_r<n>`のまま（`--s33-run`しかないため）。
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
13. 出し直し：`--q2-run 1`で`_r1`の入力を読み、図の名前に`_r1`が付く。最初の図が消えない。 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】part `all`では`_s33r<n>`・`_q2r<m>`（10節）。
14. 再現：同じ入力で2回描くと、PDF・JSON・CSV・LaTeXのバイトが同じ。
15. 記録のJSON：4節の4の項目がすべてある。
16. 重なりの確かめ：わざと重ねた小さな図（文字と点、文字と文字、文字と区切り線、図の外、8 pt未満の字）で、それぞれ見つける。重ならない図で0件。
17. 既存のテストが変わらず通る。
18. 【改訂1.1、2026-11-24 21:57 ESTユーザー承認】Aの結ぶ線：描かない点で線が切れる（またがない）。線の形がoptimizerごとに4節の6のとおり。凡例の線の太さが描いた結ぶ線と同じ。完全なscalingの点線が描いた1×の点を通る。結ぶ線が記録に出る。帯の凡例の1行と、説明の文の帯とK*の2文が出る。
19. 【改訂1.1、2026-11-24 21:57 ESTユーザー承認。【改訂2】すべての図に広げる】記号の置き場所：A・F3（【改訂2】と、記号を付けるすべての図）で、各記号（†・‡・¶）の箱の中心が、その記号の点に、ほかのどの点よりも近い。
20. 【改訂2】`aggregate`の定数：道具の側の定数が、`aggregate`のソースを`ast`で読んだ定数と同じ（読み込まない。両方のvenvで走る）。門6が、定数の違う`aggregate`と、cloneにない`head`で拒む。
21. 【改訂2】`tests/test_t12_figures_all.py`はtorchがなければ飛び、`tests/test_t12_figures.py`は飛ばない。
22. 【改訂2】印の欄：`marks`は「; 」で区切って読み、空の欄は印なし。`marks_14_8`はJSONで、キー`marks`・`mark`・`failed_mark`・`undefined_counted_as_1`の下の文字列だけが印になり、`state`（「同定」など）は印にならない。
23. 【改訂2】tokensの軸の目盛り：15節の6の候補・書き方・選ぶ順。範囲が狭いときの代わりの目盛り、丸めた端の位置。
24. 【改訂2】F7の説明の文のσが`track3_sweep_plan.SIGMA`（0.0013）で、`t12s33_result.json`の`sigma`（σ̂）でない。「Bold: main test」がない。
25. 【改訂2】3-3節のすべての行と型が訳される。規則8・9（1項目と2項目の並び、全角の括弧を含む向きの語）。「投入の記録にないjobがあった（そのjobの測りは使わない）」が新しい訳になる。
26. 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】`marks_14_8`の読み方：比べ方2の`condition`のlistの文字列が印になる（C・F6の‡）。`failed_mark`が真・偽、`undefined_counted_as_1`が0・1以上で、印の有無と文が規則どおり。
27. 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】注記の段：(1)〜(5)の順に落ち、必ず残す3つが残る。(5)で2行になったとき、重なりが0件。
28. 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】D・F7の記号：主の判定の2行の点にだけ†‡¶が付き、ほかの点の印は説明の文とT8に出る。§の輪はすべての推定の点。
29. 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】説明の文の「Not drawn」：状態の語の重なりがない。「1 point」。
30. 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】図の中のB̂・σ̂・𝔅がmathtextで描かれる（組み合わせの文字U+0302が図の文字にない）。

## 12. 手順、分担、日程
- 分担【決定：2026-11-24 16:49 EST】：図のチャットのClaude Code（Macの`~/Documents/soap-cbs-figs`、GitHubからの新しいclone）が、文書のcommit、実装、本物の値での図と表のcommitを行う。本番のチャット（14-8・`aggregate`の本番と出力のcommit）には、ユーザーを通して知らせる。
- mainへのmerge（本番の引き継ぎ書1-4と同じ）：branchは`origin/main`から切る（`feat/14-9-…`）。mergeは切り離したHEADで`git merge --no-ff`。mainが動いていたら、関わるファイルが変わっていないことをファイルの名前で照らしてから入れる。pushが拒まれたときのやり直しは2回まで。本番のチャットの作業ツリー・cloneには触れない。
- 段と日程（EST）：
  1. 文書のcommit（改定16、照らしの記録、このspec）：11/25の昼ごろまで。遅くとも11/25 23:59。
  2. 実装1（門、`t12s33`の図と表、訳、重なりの確かめ、テスト）：11/26の朝を目標（メンターへの「測定」の報告、T5Tは11/27）。【改訂1】1回目は`3508d21`（branch `feat/14-9-t12-figures`、2026-11-24 19:17 EST、mainに入れていない）。改訂1の直しを同じbranchに足し、レビューの後にmainへ入れる。改訂1は、直しと同じbranchの1つ目のcommitで入れる（specを先にcommitし、その後にコードの直し）。
  3. 実装2（`all`、Q2の図と表）：11/28を目標。【改訂2】試し描きの合格の基準と、本番の前の全テストの記録は15節の1の6。`aggregate`の出力は早くて11/26の夜、遅くて12/1。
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
| 19:24 | 改訂1（実装1のレビュー：14-8の訳75件、図の直し7つ、実装1の仮の決めの採用、改定17の2点） | ユーザー承認 |
| 21:57 | 改訂1.1（図Aのずれの直し：結ぶ線、帯の凡例、縦軸の名前ほか。独立レビュー1回の指摘をすべて採る） | ユーザー承認 |
| 23:5x | 改訂1.1に追記（実装〔`69e2ba6`〕が足した記号の置き場所の規則をAとF3に採る。F4の横軸の名前の読み方） | ユーザー承認 |
| 07:48（11/25） | 改訂2（`aggregate`の訳、torchの扱い、記録の項目、記号の規則をすべての図に、凡例、F5〜F7・T7a〜T7d・T8・Not drawn・S1の文、tokensの軸の目盛り。独立レビュー2回） | ユーザー承認 |
| 13:01（11/25） | 改訂2.1（実装2のレビュー：`marks_14_8`の読み方、注記の段、D・F7の記号、説明の文、出し直しの名前、記号つきの文字の描き方。実装2の仮の決めの採用） | ユーザー承認 |
- 未決：Q3の図とほかの図の並べ方（11/30の後）。3-3の曲線と流れMの曲線を同じ図に並べるか（改定17の9：両方の値を見た後の決めなので、見せ方だけを決め、主張と判定は変えない）。出す先の体裁と頁の上限（幅だけを変える。CPALはやめた）。（`aggregate`の訳とtorchの扱いは改訂2で決めた。）

## 15. 改訂2の細部（実装2の前の決め。2026-11-25 07:48 ESTユーザー承認。値は開いていない）

### 1. torchの扱い（0節、1節の門6、11節）
- 道具は`aggregate`を読み込まない。次のとおりにする：
  1. 道具の側に置く定数の範囲：状態の語（`値あり`、`null`、`無効`、`使う`、`使わない`、`確かめの組`、`出ない`、`範囲の外`、比べ方の判定の語、主の判定の語、S1の比べの語）、列の名前（`POINT_COLS`、`LEVEL_COLS`、`COMP_COLS`）、出力の名前（`OUT_FILES`）、`KAPPA`、`AGGS`、主の形（`muonh_up`、`s1_d0`）、`MEASURED`、`BASE`・`LEVELS`、`SEQ`・`X1`、組の名前の形（`track3_cmp_q2.GROUPS`はtorchなしで読める）。
  2. 一致の確かめ：`aggregate`のソースを読み込まずに`ast`で読み、上の定数が道具の側と同じかをテストで照らす。torchが要らないので、`.venv-figs`と`.venv`の両方で走る。
  3. 門6（`all`だけ）：`manifest.json`の`head`の時点の`aggregate`のソース（`git show <head>:scripts/track3_cmp_q2_aggregate.py`）を`ast`で読み、上の定数が道具の側と同じでなければ拒む（`t12 figures: refused: aggregate constants differ`）。出し直しで`aggregate`のコードが変わっても、古い出力を違う定数で読まないため。`git show`が失敗したとき（そのcommitがcloneにない）は`t12 figures: refused: aggregate constants unknown`。`ast`で照らせるのはモジュールの最上位の定数だけで、関数の中の文字列（「向き：」「出ない（」や鎖の文）のずれは見えない。見えないずれは「other (see record)」に落ちるだけなので、安全側に倒れる。
  4. 図と表の記録に、Python・matplotlib・numpyの版と`platform`を書く。
  5. `all`の模したデータを作るテストは、別のファイル`tests/test_t12_figures_all.py`に置き、ファイルの最上位で`pytest.importorskip("torch")`。`tests/test_t12_figures.py`（`t12s33`のテスト）は飛ばさない。
  6. 試し描きの合格の基準（12節の手順に書く）：`.venv`で作った模したrepoの4つの組（9節の普通・欠けの多い・極端と、`_r1`）を、`.venv-figs`の道具で`all`で描き、(1) exit 0、(2) 重なり0件、(3) 2回描いてPDF・JSON・CSV・LaTeXのバイトが同じ、(4) unmappedが、模したデータにわざと入れた文字列だけ。本番の`all`の描画の前に、同じcommitで`.venv`の全テストが通ったことをnotebookに書く。失敗は`tests/test_cmp_s31.py`の既知の15件だけで、その名前を列挙し、どれも`tests/test_t12_figures.py`・`tests/test_t12_figures_all.py`にないことを書く。


### 2. 記録の項目とF2の説明の文（4節の4、6節のF2）
- 実装（`bd6eda7`）のとおりに書く：
  - 図の記録の項目に`caption_notes`（説明の文の行）、`note_lines`（図の中の注記の行）、`rule_results`（「Rule result」の行）と、決め2の4の版を足す。part全体の記録`t12_record_<part>[_r<n>].json`も書く。
  - F2の説明の文：「<手法>: Slot <枠>: seed <n> (rerun).」と「<手法>: Slot <枠>: <k> counted runs.」（同じ枠に2本以上のとき）。


### 3. 記号の置き場所の規則の範囲と、記号を付ける点（4節の9）
- 改訂1.1の規則を、記号を付けるすべての図（A、F1、F3、F4、B〜D、F5〜F7）に当てる。テスト19をすべての図に広げる。F1・F4は本物の値でまだ描いていない【確認：14-8の出力はmainにない、11/25 05:43】ので、前後の図を残す必要はない。
- 記号を付ける点：
  - B・F5：組の印（`q2_points.csv`の`marks`）は、その系列の最後に描いた点に付ける。
  - C・F6：推定の点に付ける。印の出所は`q2_comparisons.csv`の行の`marks`と`marks_14_8`。
  - D・F7：推定の点には、行の`marks`（`aggregate`の印）と§。実測の横棒には、`marks_14_8`（14-8の印）。β0.95の基準の星には付けない。
  - 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】D・F7では、図の中の†‡¶を、主の判定の2行の点（MuonHの`muonh_up`の推定とMuonHの実測）にだけ付ける。ほかのoptimizerの点の印は、説明の文の記号の一覧と表T8にだけ書く（図には付けない）。§の輪はすべての推定の点に付ける。理由：Dは主な貢献の判定の図で、ほかの点は薄く・細く描く副の点。0.975と0.929の所に記号が集まり、どの点の記号か読めなくなるため（実装2の試し描き）。
- 印の欄の読み方：
  - `marks`の欄（`q2_points.csv`・`q2_levels.csv`・`q2_comparisons.csv`）は、`aggregate`がlistを「; 」でつないだ文字列（`cell`、1256〜1257行）。「; 」で区切って1つずつ印とする。空の欄は印なし。
  - `marks_14_8`の欄（`q2_comparisons.csv`）だけが、dictをJSONで書いたもの（`cell`、1258〜1259行）。JSONとして読み、印として取るのは、キー`marks`・`mark`・`failed_mark`・`undefined_counted_as_1`の下にある文字列だけ（入れ子も）。キーそのもの、`state`など、ほかのキーの下の文字列は印にしない（`condition_marks`〔901〜903行〕は1×・4×の点の`state`も入れるため。「同定」などを印にしない）。JSONとして読めなければ止める（`stopped`）。
  - 【改訂2.1、2026-11-25 13:01 ESTユーザー承認】`marks_14_8`の読み方を足す（`aggregate` 1338行、893〜898行で確かめた）：(a) キー`condition`の下が直接の文字列のlist（比べ方2の形）なら、その文字列も印にする。比べ方3の形（`condition`の下がdict）は、上の4つのキーの規則で読む。(b) `failed_mark`が真なら、印「bootstrap failures above the limit (failed_mark)」（¶）。偽なら印なし。(c) `undefined_counted_as_1`が1以上の整数なら、印「undefined draws counted as 1: <n>」（¶）。0なら印なし。(b)(c)の文は道具が作る英語の固定の文で、元の文の欄には「failed_mark: true」「undefined_counted_as_1: <n>」と書く。
  - 印の文が案Cの文なら†、「4×のLRがβから移した値」なら‡、ほかは¶。


### 4. 凡例と軸の名前（4節の7、5節）
- 凡例は、どの面も枠の外、その面のx軸の名前の下、注記の1行の上に置く（4節の5の注記の1行に数えない）。本文の4面の図では、AとB、CとDの凡例の行の高さを揃える。
  - A：帯の見本と「first pair (b, 2b) with K*(2b)/K*(b) > 0.6」（5節のA）。
  - B：「▲ 𝔅_MuonH as implemented (muonh_up)」、各optimizerの形「S1 GNS (baseline; no κ)」、「+ excluded from level mean (LR mult < 0.1)」（点線の見本つき）。
  - C：「y = x」（灰色の点線0.8 pt）、「×1/10 and ×10」（灰色の破線0.6 pt。帯を塗らない。灰色の塗りは「組がまざる帯」の意味なので）。5節のCの「[1/10, 10]の帯」を「[1/10, 10]を示す灰色の破線2本」に、4節の6の灰色の意味に「Cのy＝xと×1/10・×10の線」を足す、「MuonH seeds 1–3 range (n = <値のあるseedの数>)」（縦棒）。
  - D：「Draft formula: κ ratio (other factors fixed)」（紫の線）、「1 (no change)」（灰色の点線）、「β = 0.95 (reference)」（星）、「Measured (95% CI)」（横棒）、推定量の形、「Within 2× of MuonH measured」（青の薄い帯。MuonHの組の色）。
- Bの横軸の名前は「Training progress (fraction of K)」、目盛りは1/8、2/8〜1（「1/8」「1/4」「3/8」「1/2」「5/8」「3/4」「7/8」「1」と書く）。F5も同じ。


### 5. F5〜F7、表T7a〜T7d、T8、Not drawn、S1の文（4節の11、6節）
- F5：seed 1の組だけ（`q2_<m>_<β>_s1`）。面は2段（上：MuonW、Muon1、Muon2、下：MuonHの`muonh_up`、MuonHの`s1_d0`）。描き方はB。色＝β（4節の6の例外。β0.95：黒、0.975：緑、0.929：紫）、線はすべて実線、βは色と凡例で示す。`progress`のない点は描かない（Not drawnに数える）。縦軸はBの規則で5面に1つの範囲。
- F6：4面（手法ごと）。描き方はC。色＝β。MuonHの面の推定量は、`muonh_up`の三角と`s1_d0`の丸。seedの幅の棒は付けない（Cだけ）。y＝xは灰色の点線（黒はβ0.95の色なので使わない）。軸はCの規則で4面に1つの範囲。
- F7：Dと同じ描き方と軸の規則。推定の点はDと同じ値（`q2_comparisons.csv`の比べ方3のG0の行の`value`。ρ_estはσに依らない）。実測は`t12s33_result.json`の`sigma_hat_tables.r14`の、`aggregate`が使ったのと同じ行（手法・β）のρ_measの値と区間。判定の語は行の`sigma_hat_direction`・`sigma_hat_magnification`。「Bold: main test」は書かず、主の判定の行も太くしない。説明の文の最初に「Sensitivity figure: measured ratios recomputed with σ̂. The main test uses σ = 0.0013 (Fig. D).」。0.0013は`track3_sweep_plan.SIGMA`（52行。14-8が主の解析に使う値）から読む。`t12s33_result.json`の`sigma`はσ̂の推定（14-8 1488〜1489行で上書きされる）なので、ここに使わない。`sigma_hat_tables`がNoneなら作らない（6節のまま）。
- 「言えないこと」の注記（4節の11に足した）：F5＝Bの文とLRの1行、F6＝Cの文とLRの1行、F7＝Dの文とLRの1行と上の感度の文。
- 表T7をT7a〜T7dに分ける：
  - T7a：比べ方2・3のすべての行。LaTeXは`longtable`を使うので、論文のpreambleに`\usepackage{longtable}`が要る（いまのpreambleにあるかは【未確認】。記録と説明の文に書く）。CSVは`COMP_COLS`のすべての欄と訳の欄。LaTeXは`longtable`で、比べ方・手法・β・推定量・実測の量・集め方・値・基準・倍率（比べ方2は比）・判定（比べ方2）・向き・倍率の判定・頑健さ・σ̂の向き・記号（†‡§¶だけ。文はT8）。
  - T7b：組の値。`group`（と訳）、`used`、`reason_not_used`、`form`、`aggregation`、`value_tokens`、`n`、`n_below_eta_min`、`n_invalid`、`n_null`、`reason`、`max_share`、`half_note`。
  - T7c：主の判定とS1との比べ（「項目・欄・値」の形）。
  - T7d：seed 1〜3（`muonh_up`・`s1_d0`ごとの値、`range_tokens`、`reason`）。
- T8のQ2の範囲：使わない組と測り（`role`と理由）、期限の後の測り、描かない点（`state`が「値あり」でない点、`lr_mult`が出ない点）、`lr_mult`＜0.1で`level_mean`から除いた点（描くが表に出す）、値のない比べ方の行、すべての印の文。
- Bの「Not drawn」の数え方：系列（組×推定量）ごとにj1〜j8の8点を数え、描かない点の数を「Not drawn: n points (caption)」と書く。使わない組は、その組の系列の8点をすべて数える。F5も同じ。
- S1の文（4節の11のD）：`s1_comparison.written`が偽なら「𝔅 vs S1: not compared (conditions not met)」、真で`text`がNoneなら「𝔅 vs S1: compared, no statement (rule not met)」、真で`text`があればその訳。


### 6. tokensの軸の目盛り（4節の10）
- 当てる軸：Bの縦、Cの縦と横、F5の縦、F6の縦と横（tokensの軸だけ）。バッチの軸（A・F1・F3・F4の横）と、AとF3のK*の軸（10ᵏの形のまま。stepsの軸なので、tokensの軸と書き方が違うことを承知で分ける）には当てない。
- 目盛りの候補と書き方：c×10ᵏ（c＝1、2、3、5）。1000未満は整数（「500」）、1000以上100万未満は「K」（「300K」）、100万以上10億未満は「M」（「2M」）、10億以上は「×10⁹」の形（「2×10⁹」。「B」はバッチと紛れるので使わない）。
- 選ぶ順：(1) 範囲に入る10ᵏ。(2) 範囲に入る3×10ᵏ。(3) ここまでで字のある目盛りが2つ未満なら、2×10ᵏと5×10ᵏ。(4) それでも2つ未満なら、範囲の両端の値を有効数字2桁に丸め、丸めた値の位置に置く（字と位置をずらさない。丸めた値が範囲の外なら内側に丸める）。字が重なれば、後に足したものから外す（1の基準はないので、10ᵏを最も残す）。
- 補助目盛り：字のない小さな目盛りを、1×10ᵏ〜9×10ᵏに置く（matplotlibのlogの既定）。

## 16. 改訂3の細部（図の言葉を平易にする。2026-11-30 18:09 ESTユーザー承認。3-2・3-3・Q2の値を見た後。メンターの指示による言葉だけの改訂）

- 理由：メンターの指示（2026-11-30）「図は、軸や凡例を見れば何を比較しているか分かるように、略語を減らして、必要な用語だけキャプションで一言説明してもらえると助かります。」
- 8節の例外：8節（値を見た後に直してよいのは置き方だけ、訳は変えない）と5節Aの点線の決め（改訂1「図の中には書かない」）の例外として、ユーザーが承認した（2026-11-30 18:09 EST）。言葉は値に左右されない（同じ言葉を、値を見る前の模した図にも当てられる）。
- 例外の範囲：図の面の文字と説明の文（`_caption.tex`）と、その言葉を入れるための置き方（凡例の行の数、図の高さ、改行）だけ。訳の表（`track3_cmp_t12_strings.py`の訳）、表（T1〜T8のCSVとLaTeX）、記録のJSONのkeyと訳した文、データ、点、線、帯、色、形、印のある・なし、軸の範囲と尺度、ずらし幅、面の分け方は変えない。
- 決めの記録：`spec14-9_rev3_wording_draft2_2026-11-30.md`（図のチャット。独立レビュー1回、条件付き賛成。must-fix 9・should-fix 12・nits 6をすべて入れた）。

### 1. 仕組み

- 訳の表の後ろに、図の面と説明の文にだけ当てる「図の言葉の表」（`FIG_WORDS`：旧の英語→新の英語）を、`track3_cmp_t12_strings.py`の中の別の表として置く。訳の表そのものは変えない。表（T1〜T8）と記録の訳した文は、今の訳のまま。
- 図の面の文字（パネルの題・問い・軸の名前・凡例・図の中の注記の行・図の題）と説明の文を組み立てるときに、`FIG_WORDS`を当てる。当てた旧→新の対応を、各図の記録のJSONの`figure_words`（新しいkey）に一覧で書く。
- 図の面に、次の語が残ったら誤りとする（テスト31）：`WD`、`LR`（「learning rate」の略として）、`val loss`、`CI`、`CBS`、`GNS`、`muonh_up`、`s1_d0`、`case C`、`Anvil`、`slots`、`level mean`、`LR mult`、`todo12.md`、`G0`、`3-1`、`3-2`。説明の文では、`muonh_up`・`s1_d0`は用語の一言の「code name」の中だけ、`Anvil`は†の一言の中だけ、`3-1`は「stage 3-1」の形だけ、を許す。

### 2. 原則

- P1 図の面には略語を置かない。残すのは、単位と数の略（tokens、K、M）、β、×、4つのoptimizerの名前（MuonW・Muon1・MuonH・Muon2）、凡例か説明の文で定義する記号（K*、r(b)、B̂、𝔅_MuonH、κ）。
- P2 内部の名前は図の面から外す（1の一覧）。記録（JSON・CSV）には残す。
- P3 軸の名前は「量（単位）」を平易な語で書く。記号は、ほかの図の式とつなぐときだけ後ろに括弧で置く。
- P4 4つのoptimizerは、凡例で何であるかを一言で書き、2つの組が凡例だけで分かるようにする。
- P5 説明の文は3つの部分：(i) 図が何を比べるかの1文、(ii) 「Terms:」と、その図に出る用語だけの一言の定義（4）、(iii) 開示（5の一覧の各文を、意味を変えずに残す）。入力は「Inputs: outputs at commit <head>; file hashes in the figure's record (JSON).」の1文にし、ファイルごとのSHA-256は記録のJSONの`inputs_sha256`に任せる（`<head>`は記録のhead、先頭7桁）。
- P6 凡例と注記は8 pt以上。本文の図の一番上の凡例は3行まで。入らないときは3の「短い形」を使う。

### 3. 図の言葉（旧→新）

#### 3.1 どの図にも出るもの

| 旧 | 新 | 短い形（入らないとき） |
|---|---|---|
| MuonW | MuonW (with weight decay) | なし |
| Muon1 | Muon1 (MuonW without matrix weight decay) | Muon1 (no matrix weight decay) |
| MuonH | MuonH (with Hyperball) | なし |
| Muon2 | Muon2 (MuonH without Hyperball) | Muon2 (no Hyperball) |
| LR tested / LR interpolated / LR from β | 凡例の見出し「Learning rate:」の後に「searched at this batch size」「interpolated between searched batch sizes」「carried over from β = 0.95」 | 「searched」「interpolated」「from β = 0.95」 |
| Compared: WD pair (orange) and Hyperball pair (blue) only. | Pairs compared: weight decay (orange: Muon1 vs MuonW) and Hyperball (blue: Muon2 vs MuonH) only. | なし |
| Steps to val loss 3.28, K* | Steps to reach validation loss 3.28 (K*) | なし |
| † extended on Anvil (case C) | † learning-rate search widened on a second cluster | なし |
| ‡ 4× LR taken from another β | ‡ learning rate at 4× carried over from β = 0.95 | なし |
| Not drawn: n (caption) | Not drawn: n (see caption) | なし |

- 横軸「Batch size (tokens)」と2行目の¼×〜4×は変えない。説明の文に「1× = 2^19 = 524,288 tokens, the batch size of the record」。
- 凡例は「with Hyperball」だけを書き、MuonHのweight decayの有無を読ませない（確かめていない）。

#### 3.2 本文の図

- A：帯の凡例「first pair (b, 2b) with K*(2b)/K*(b) > 0.6」→「Measured critical batch size: first doubling (b → 2b) needing more than 20% more steps than perfect scaling」。点線に凡例を足す「perfect scaling (steps halve when the batch doubles)」（5節Aの改訂1を覆す）。問い・題は変えない。
- B：横軸「Training progress (fraction of K)」→「Training progress (fraction of total steps)」。「𝔅MuonH as implemented (muonh_up)」→「𝔅_MuonH as implemented」。「S1 GNS (baseline; no κ)」→「spectral noise scale (baseline; no momentum factor κ)」。「excluded from level mean (LR mult < 0.1)」→「excluded from the average (learning rate below 10% of its peak)」。
- C：題「C. Estimated vs. Measured Critical Batch Size」→「C. Estimated Noise Scale vs. Two-Point Conversion」（ユーザー承認。todo12.md 810行の読み方に合わせ、Aの帯と同じ名前の量が2つになるのを避ける）。問いは変えない。縦軸→「Estimated noise scale, average over checkpoints (tokens)」。横軸→「B̂: two-point conversion from steps at 1× and 4× (tokens; not a direct measurement)」。「y = x」→「estimate = B̂」。「×1/10 and ×10」→「10 times larger or smaller」。「MuonH seeds 1–3 range (n = 3)」→「MuonH: range over seeds 1–3 (n = 3)」（nは値のあるseedの数のまま）。横棒の凡例を足す「horizontal bar: 95% interval of B̂」。
- D：問いの「the CBS」→「the critical batch size」（ほかは変えない）。横軸「1 − β ← larger β」→「1 − β (larger momentum β to the left)」。「Draft formula: κ ratio (other factors fixed)」→「draft formula: ratio of the momentum factor κ (other factors fixed)」。「1 (no change)」→「no change (ratio 1)」。「Measured (95% CI)」→「measured: ratio of B̂ (95% confidence interval)」。「Within 2× of MuonH measured」→「within a factor of 2 of MuonH's measured ratio」。「Bold: main test (MuonH).」→「Bold: MuonH, the pre-registered main test.」。推定の点の凡例はBと同じ。

#### 3.3 付録の図

- F1：題→「Weight decay and Hyperball comparisons (β = 0.95)」。パネルの題「WD: K* ratio」→「Weight decay: steps ratio Muon1 ÷ MuonW」、「WD: r(b) difference」→「Weight decay: difference in batch-doubling ratio r(b)」（Hyperballは「steps ratio Muon2 ÷ MuonH」と同じ形）。判定の行の「K* ratio ¼×」→「Steps ratio at ¼×」、「r(b) difference ¼×→½×」→「r(b) difference at ¼×→½×」、「within LR-grid band」→「within the learning-rate-grid band」、「Effect: WD effect (above band)」→「Rule result: weight-decay effect (above band)」（Hyperballも同じ形）。格子の偏りの帯に凡例を足す「band: difference expected from the coarse learning-rate grid (assumed)」。「(todo12.md 799)」を外し、説明の文に「pre-registered estimate」と書く。
- F2：題→「Run-to-run spread: final validation loss after 3,250 steps (β = 0.95, 1× batch, three repeated runs)」（「seeds 1–3」とは書かない。走らせ直しがあると誤りになるため）。縦軸→「Final validation loss after 3,250 steps」。「WD: distinguishable」→「Weight decay: distinguishable」。下の行→「All runs see the same tokens (3,250 steps); this asks a different question from F1.」。
- F3：題→「Momentum: steps to reach validation loss 3.28 (K*) at β = 0.95, 0.975 and 0.929」。上の段の縦軸はAと同じ。下の段「Ratio to β = 0.95」→「Steps ratio to β = 0.95」。
- F4：題→「Batch-doubling ratio r(b) = K*(2b) ÷ K*(b), for each optimizer and β」。凡例「0.6」→「0.6 (more than 20% above perfect scaling)」、「0.5」→「0.5 (perfect scaling)」。パネルの下「Main: decided (X)」→「Measured critical batch size: X」、「Main: undetermined within error (a CI crosses 0.6)」→「Measured critical batch size: not determined (an interval crosses 0.6)」。説明の文に「main analysis (σ = 0.0013)」。
- F5：パネルの題「<optimizer> s1_d0」→「<optimizer>: spectral noise scale」、「MuonH muonh_up」→「MuonH: 𝔅_MuonH as implemented」。凡例と横軸はBと同じ。
- F6：題→「Estimated noise scale vs. two-point conversion B̂, every optimizer and β (seed 1)」。縦軸・横軸・横棒の凡例はCと同じ。
- F7：Dと同じ言葉。
- 表にない文字列の「other (see record)」と、Not drawnの理由の文は、訳の表のまま（変えない）。

### 4. 説明の文の用語の一言（「Terms:」。その図に出る用語だけ）

| 用語 | 一言 |
|---|---|
| MuonW, MuonH | Track 3 record optimizers: MuonW uses weight decay (record #36); MuonH uses Hyperball normalization (record #37). |
| Muon1, Muon2 | Muon1 is MuonW without the matrix weight decay. Muon2 is MuonH without the Hyperball step, with its own learning rate. |
| Steps to reach validation loss 3.28 (K*) | The run length at which the final validation loss, fitted across runs of different lengths (L = α + β ln K), equals 3.28; 95% Fieller interval. |
| Batch-doubling ratio r(b) | K*(2b) ÷ K*(b): 0.5 means doubling the batch halves the steps (perfect scaling); 1 means no benefit. |
| Measured critical batch size | The first doubling b → 2b with r(b) > 0.6, i.e. more than 20% more steps than perfect scaling (a pairwise version of Zhang et al.'s definition). |
| Learning rate searched / interpolated / carried over | Searched: chosen by a learning-rate search at that batch size. Interpolated: between searched batch sizes. Carried over: the β = 0.95 learning rate at that batch size, rescaled by the ratio of the two β's learning rates at 1×. |
| † | The learning-rate search of this setting, or of a setting its learning rate was interpolated or carried over from, was widened with extra runs on a second cluster (Anvil), because the first choice was at the edge of the grid. |
| ‡ | The learning rate at 4× was carried over from β = 0.95. |
| Noise scale | A batch size estimated from gradient statistics at a checkpoint; it is plotted as estimated, not converted to the bound-based critical batch size 𝔅/(1−√τ)². |
| 𝔅_MuonH as implemented | The draft's noise-scale quantity for MuonH, in the form implemented in our code (code name `muonh_up`); it includes the momentum factor κ. Differences from the draft's theorem are listed in the methods. |
| Spectral noise scale (baseline) | The noise scale in the spectral (nuclear) norm, 𝔅_S1, computed without optimizer state, so it has no momentum factor κ (code name `s1_d0`). It is not McCandlish et al.'s B_simple. |
| κ | The momentum factor in the draft formula; it depends on β. |
| Average over checkpoints | Arithmetic mean of the checkpoint estimates, leaving out checkpoints where the learning rate is below 10% of its peak, invalid points and points without a value. |
| B̂ | Two-point conversion: McCandlish et al.'s relation K*(b) = S_min(1 + B/b) applied to the steps at 1× and 4×. It is read as a conversion, not as a measurement of B_noise. Bar: 95% bootstrap interval. |
| Ratio to β = 0.95 (D, F7) | For the same optimizer: measured = B̂(β) ÷ B̂(0.95); estimates = average(β) ÷ average(0.95) of each estimator; line = κ(β) ÷ κ(0.95). |

- 用語の一言はLaTeXの説明の文に入るので、`_`・`#`・`%`は今の説明の文と同じ規則で逃がす。日本語は入れない（改訂1の規則のまま）。

### 5. 残す開示（今の説明の文と図の中の文。意味を変えずに残す）

| 開示 | 図 | 改訂3の言い方（言い換えるものだけ） |
|---|---|---|
| Across-pair differences are not tested | A | 変えない |
| Across-optimizer differences are not tested | B、F5 | 変えない |
| Per-checkpoint estimates ≠ whole-run steps | B、F5 | 変えない |
| Order-of-magnitude check only; chosen after 3-1 values were seen (todo12) | C、F6 | 「Order-of-magnitude check only; this comparison was chosen after the values of the learning-rate search (stage 3-1) were seen.」（いつ決めたかは今の文と同じにし、ほかの時点は足さない） |
| B̂ is not a measurement of B_noise | C、F6 | 変えない（B_noiseは下付きの文字） |
| S1 GNS has no κ factor | C、F6 | 「The spectral noise scale has no κ factor.」 |
| Effects of β include the LR chosen for each β (same LR as β 0.95 only: …) | D、F3、F5、F6、F7 | LRをlearning rateにするだけ |
| One seed per estimate (MuonH β 0.95: seeds 1–3) | D | 変えない |
| 𝔅 vs S1: …（4節の11のD） | D | 「𝔅_MuonH vs spectral noise scale: …」（後ろの文は変えない） |
| 主の判定の注記（例：verdict depends on aggregation (not robust)） | D | 注記の訳は変えず、Termsに「average over checkpoints」を置く |
| Draft: smaller CBS at larger β | D | CBSを「critical batch size」にする |
| Adaptive batch size (Q3): reported separately | C | 変えない |
| 有効LRをそろえていない・帯は仮定・多重比較の補正なし | F1 | LRを書き下す |
| Not drawn の一覧（理由つき） | 各図 | 訳は変えない |
| †‡¶§ の一覧と数 | 各図 | 記号の一言（4）を前に置き、一覧は今のまま |
| Inputs | 各図 | P5の1文 |

### 6. 15節の1の6（本番の前の全体のテスト）の足し

- 既知の失敗に、時刻に依る失敗を足す：`tests/test_t12s33_jobs.py`のJ4の試験のうち、本物の時計を読み、3-3の提出の締め切り（2026-11-25 23:59 EST）より前を見込むもの（2026-11-29の全体のテストで14件）。条件：(a) 落ちる文が締め切りの拒否の文（`it is after 2026-11-25 23:59 EST`）であること、(b) 名前を列挙し、どれも`tests/test_t12_figures.py`・`tests/test_t12_figures_all.py`にないこと。この2つを満たさない失敗が1つでもあれば描かない。
- 確かめの記録（2026-11-29）：時計を締め切りの1日前に戻すと、14件のうち13件が通り、残る1件は自分の偽のdateで本物の時計を読む試験で、見込みどおり落ちた（J3が落ちたのは確かめのための補助のファイルによる）。

### 7. 直す前と後の図（8節の「直す前と後の図を残す」）

- 直す前：2026-11-29 01:36 ESTの出力（`b50623a`、part all、55ファイル）を、`experiments/archive_2026-11/t12_figures_before_rev3_2026-11-29/`にcommitする。
- 直した後：改訂3の道具で、同じ入力（14-8の4つとaggregateの6つ）からpart allで描き直す。記録のJSON（`t12_record_all.json`）に`before_rev3`として、直す前の出力のフォルダと、55ファイルのSHA-256を書く（記録の外から渡す：道具の引数`--before-dir <dir>`。与えなければ書かない）。
- mainにあるpart t12s33の版のうち、描き直しで置き換わるものは`experiments/archive_2026-11/t12_figures_t12s33_c054240/`に移す（CLAUDE.md 3節）。表T1〜T8は、訳を変えないので中身が同じ見込み。バイトが違えば、それも移す。

### 8. テスト（11節に足す。CPUだけ）

31. 図の面の文字（matplotlibのすべてのText。凡例・軸・題・注記）に、1の一覧の語が残らない。説明の文では、1の許しの形のほかに残らない。
32. 訳の表は改訂2.1と同じ：`track3_cmp_t12_strings.py`の訳の表のハッシュ（または中身）が、改訂2.1の時点と同じ。表T1〜T8のCSVとLaTeXが、同じ模した入力について改訂2.1の道具の出力とバイトで同じ。
33. 描くものは同じ：同じ模した入力について、各図の記録の`drawn`の点・線・帯の座標と形・色・印が、改訂2.1の道具の出力と同じ（ラベルの文字だけ違ってよい）。
34. 図の言葉の表：`figure_words`が記録に出る。3の表の旧の文字列が図の面に1つも残らない。短い形を使ったときは、記録の`figure_words`に「short」と書く。
35. 説明の文：3つの部分（比べるものの1文、「Terms:」、開示）がある。5の一覧の各開示が、その図の説明の文に出る（決めた文字列で確かめる）。「Terms:」の用語は、その図に出るものだけ。日本語の文字がない。
36. 置き方：本文の図の一番上の凡例が3行以内。凡例と注記の文字が8 pt以上。重なりの検査が0件（今の検査のまま）。
37. `--before-dir`：与えたときに記録の`before_rev3`が書かれ、与えないときに書かれない。

### 9. 改訂3.1の細部（実装の前の決め。2026-11-30 ユーザー承認。Claude Codeが実装の前に挙げた8つの点への答え）

1. 説明の文の(i)（図が何を比べるかの1文）は、次の文とする。F7は、今の感度の文を(i)とみなす（テスト24のとおり先頭に置く。下の2の言い換えは当てる）。
   - 本文の図：「Four Muon variants on Track 3: steps to reach validation loss 3.28 across batch sizes at β = 0.95 (A), noise-scale estimates during training (B), the estimates against a two-point conversion of the measured steps at β = 0.95 (C), and the change of both with momentum β as a ratio to β = 0.95 (D).」
   - A：「Steps to reach validation loss 3.28 against batch size for four Muon variants at β = 0.95, with each optimizer's measured critical batch size where it is determined.」
   - F1：「Weight decay (Muon1 vs MuonW) and Hyperball (Muon2 vs MuonH) comparisons at β = 0.95: the steps ratio at each batch size and the difference in the batch-doubling ratio r(b).」
   - F2：「Final validation loss of three repeated runs per optimizer at one setting (β = 0.95, 1× batch, 3,250 steps).」
   - F3：「Steps to reach validation loss 3.28 against batch size at β = 0.95, 0.975 and 0.929 for each optimizer, and the steps ratio to β = 0.95.」
   - F4：「Batch-doubling ratio r(b) for each optimizer and β, with the 0.6 threshold that defines the measured critical batch size.」
   - F5：「Noise-scale estimates at each checkpoint for each optimizer and β.」
   - F6：「Estimated noise scale against the two-point conversion B̂ for every optimizer and β (seed 1).」
2. 言葉の置き換えの2つ目の段（`FIG_WORDS`の中の語の段）：3の表（文字列ごとの置き換え）を当てた後に、図の面と説明の文に入る訳した文と項目名（Not drawnの一覧、Rule result、印の一覧、注記）へ、次の置き換えをこの順に、語の境界で当てる。訳の表・表T1〜T8・記録の訳した文は変えない（16節の1のまま）。当てた規則と回数を記録の`figure_words`に書く。
   1. 「measured CBS band」→「measured critical batch size」、「measured CBS」→「measured critical batch size」、ほかの「CBS」→「critical batch size」。
   2. 「WD effect」→「weight-decay effect」、ほかの「WD」→「weight decay」。
   3. 「K* ratio」→「steps ratio」。
   4. 「LR-grid」→「learning-rate-grid」、「LR mult」→「learning-rate multiplier」、ほかの「LR」→「learning rate」。
   5. 「95% CI」→「95% confidence interval」、「(no CI)」→「(no interval)」、「a CI crosses」→「an interval crosses」、ほかの「CI」→「interval」。
   6. 「val loss」→「validation loss」。
   7. 「S1 GNS」→「spectral noise scale」、「𝔅 vs S1」→「𝔅_MuonH vs spectral noise scale」、ほかの語としての「S1」→「spectral noise scale」。
   8. 「s1_d0」→「spectral noise scale」、「muonh_up」→「𝔅_MuonH as implemented」（Termsの「code name」の句の中は除く）。
   9. 項目名の「j<n>」（語としての`j`と数字）→「checkpoint <n>」。
   10. 「level mean」→「average over checkpoints」。
   11. 「(todo12)」「(todo12.md <n>)」を外す。
   - 改訂2.1の模した出力の一覧（Claude Codeのscan）にある語が、この段ですべて消えることをテスト31で確かめる。消えない語があれば、実装せずに止めて報告する。
   - 説明の文の項目名は、表T8の項目名（code nameのまま）と違ってよい。Termsの「code name」の句が両者をつなぐ。
3. 16節の5の一覧にない今の説明の文の扱い：
   - Termsと意味が重なる文は外す：「K*: fitted steps to reach val loss 3.28, with 95% Fieller CI.」、「Band: first pair (b, 2b) with K*(2b)/K*(b) > 0.6;」の前半。
   - 重ならない事実は残す（2の言い換えを当てる）：Aの「WD/Hyperball states: Fig. F1.」→「Weight decay and Hyperball comparisons: Fig. F1.」、「Dotted lines: perfect scaling through each optimizer's 1× K*.」→「Dotted lines: perfect scaling through each optimizer's K* at 1×.」、帯の色の文「band color is the pair color, gray when the pairs are mixed」、Cの「β = 0.975 / 0.929: Fig. F6」、F2の「Slot … (rerun)」の文（今の形のまま）、F7の感度の文。
4. 図の面の3の表にない語：F1の凡例「WD: Muon1 vs MuonW」→「Weight decay: Muon1 vs MuonW」（Hyperballは今のまま）。F1の状態「not distinguishable (no CI)」→「not distinguishable (no interval)」。F4のパネルの下の行は、どの状態も前置きを「Measured critical batch size: 」に揃え、「undetermined」→「not determined」、「(a CI crosses 0.6)」→「(an interval crosses 0.6)」、「no CI」→「no interval」。「Rule result: n (caption)」→「Rule result: n (see caption)」。
5. †と‡の一言（16節の4）は、Termsには置かず、説明の文の印の一覧の頭に置く：「† <4の一言>: <項目>; …」「‡ <4の一言>: <項目>; …」。¶・§の一覧の頭は今の訳のまま（2の言い換えは当てる）。
6. 本文の図の(i)とTermsは図全体で1つ。開示は今のとおり面ごと（A〜D）。付録の図も図ごとに1つ。
7. 本文の図の一番上の凡例の「3行まで」は、4つのoptimizerとLearning rateの行を数え、「Pairs compared」の行は数えない。付録の図の題は、番号（「F1. 」など）を残し、後ろの言葉だけを替える。
8. Termsの選び方：16節の4の各用語に、図の面または説明の文（(i)、開示、一覧）に出る名前か記号（例：「K*」「r(b)」「B̂」「κ」「𝔅_MuonH」「spectral noise scale」「noise scale」「measured critical batch size」「Learning rate:」の3語、4つのoptimizerの名前、「Ratio to β = 0.95」）を決め、それが出る図にだけ、道具が機械的に入れる。本文の図には「Average over checkpoints」を必ず入れる（Dの主の判定の注記のため）。決めた名前と記号の対応を、`FIG_WORDS`のそばに表として置き、テスト35で確かめる。
- 既存のテストのうち旧の言葉を確かめるもの（テスト6・7・27など）は、新しい言葉に直す。確かめる中身（その文や語が出ること、出ないこと）は弱めない。直したテストと、旧→新の確かめの文字列を報告する。

### 10. 順番

1. この節と、todo12.mdの改定19（図の面での𝔅_MuonHの呼び方）と、7の直す前の図を、mainにcommitする。
2. 実装（branch `feat/14-9-rev3-figure-words`）。模した図で描き、テスト31〜37と既存のテストを走らせる。図のチャットが模した図を開いて確かめる。
3. mainにmergeした後、同じcommitで全体のテスト（6の扱い）を走らせ、part allで本物の図を描き直す（`--before-dir`つき）。
4. 図のチャットとユーザーが開いて確かめた後に、図と表をcommitする（7の移し替えを含む）。

### 11. 改訂3.2の細部（本文の図を4枚に分け、TMLRの幅にする。2026-11-30 22:23 ESTユーザー承認。3-2・3-3・Q2の値を見た後。置き方と言葉だけ）

- 理由：改訂3・3.1の模した図で、本文の図（`t12_fig_main`、幅5.5 in）の高さが9.79 inになり、説明の文は約4,100字（6.5 inの幅で約5〜6.5 inの高さの見込み）になった。投稿先のTMLRのテンプレートは、本文を幅6.5 in・高さ9 inの枠に収めると決めている。1枚の4面の図と説明の文は1ページに入らない。ユーザーは、A〜Dを1枚にしなくてよいとし、4枚に分ける案を承認した。
- 範囲：図の分け方、図の幅と高さ、説明の文の組み立て（図ごと）、語の段の直し。データ、点、線、帯、色、形、印のある・なし、印を付ける点の規則（D・F7は主の判定の点だけ）、軸の範囲と尺度は変えない。Cは本文の図のまま残す（値を見る前に本文の図と決めた。値を見た後に付録に回すと、結果を後ろに下げたように見えるため）。

1. 図の分け方：`t12_fig_main`を作らない。代わりに、`t12_fig_A`（今の1枚のAと同じ）・`t12_fig_B`・`t12_fig_C`・`t12_fig_D`を、それぞれ1枚の図として作る。B・C・Dの中身は、改訂2.1の`t12_fig_main`のB・C・Dの面と同じ（データ、点、線、帯、色、形、印、軸）。各図の題の帯と問いの行は、今の面の題（「B. Evolution of Estimated Critical Batch Size」など。Cは改訂3の題）と問いのまま。
   - 各図の一番上に、4つのoptimizerの凡例と「Pairs compared」の行を置く。「Learning rate:」の行は、LRの元の印（塗り・白抜き・左半分）を使う図（A、F1、F3、F4）にだけ置く。
   - part `t12s33`は今のまま（A、F1〜F4、T1〜T6・T8）。part `all`は、A・B・C・D・F1〜F7と表を作る。出し直しの名前の規則（`_s33r<n>`・`_q2r<m>`）は、B・C・Dにも同じに当てる。
2. 幅：すべての図（A〜D、F1〜F7）の幅を6.5 inにする（4節の5の「論文の本文の幅で作る」を、TMLRの本文の幅に当てる）。高さは、置き方の結果として道具が決める。文字の大きさ（8 pt以上、見出し9 pt）は変えない。
3. 説明の文：図ごとに、(i) 何を比べるかの1文、Terms（その図に出る用語だけ。9の8の機械的な選び方。DとCには「Average over checkpoints」を必ず入れる）、その図の開示（16節の5のうち、その面の分）、印と描かなかったものの一覧（9の2・5のとおり）、Inputsの1文。(i)の文：
   - A：9の1のAの文のまま。
   - B：「Noise-scale estimates at each checkpoint during training at β = 0.95: 𝔅_MuonH as implemented for MuonH, and the spectral noise scale for each of the four Muon variants.」
   - C：「Estimated noise scale, averaged over checkpoints, against the two-point conversion B̂ of the measured steps at β = 0.95: the spectral noise scale for each Muon variant and 𝔅_MuonH as implemented for MuonH.」
   - D：「How the estimates and the measured two-point conversion change with momentum β, as a ratio to β = 0.95, together with the draft formula's ratio of the momentum factor κ.」
4. ページに入るかの確かめ：各図について、道具が記録の`page_fit`に次を書く：図の高さ（in）、説明の文の字数（LaTeXの命令と`$`・`{}`を除いた字数）、説明の文の高さの見積もり（字数÷95字を1行とし、1行12 pt）、合計＝図の高さ＋見積もり＋0.3 in、`fits`（合計が9.0 in以下）。見積もりは粗い（10 ptの本文の字で、幅6.5 inに約95字とした）。本物の値で描いたときに`fits`が偽の図があれば、commitせずに図のチャットに報告する。
5. 語の段の直し（9の2に足す。この順に当てる）：
   - 規則4の前に：「an LR multiplier」→「a learning-rate multiplier」、ほかの「an LR」→「a learning rate」。
   - 規則9の前に：「j<a>–j<b>」→「checkpoints <a>–<b>」。
   - 規則12（新）：「undetermined within error」→「not determined」（どの理由の文でも。F4の行と説明の文の両方）。
   - 規則13（新）：「3-2 runs」→「repeated runs」、「3-2 verdict」→「repeated-run verdict」。ほかの「3-2」が残れば、テスト31で止める。
6. テスト：
   - 本文の図を確かめていたテストは、B・C・Dの図を確かめるように直す。確かめる中身は弱めない。
   - テスト33（描くものは同じ）：A・B・C・Dの記録の`drawn`を合わせた多重集合（基準と同じ欄を除く）が、改訂2.1の`t12_fig_main`の`drawn`の多重集合と同じ。Aだけの図の`drawn`は、改訂2.1の`t12_fig_A`と同じ。この前提（改訂2.1でmainのAの面と`t12_fig_A`の`drawn`が同じ）が成り立たなければ、実装せずに報告する。
   - テスト38（新）：すべての図の幅が6.5 in。記録に`page_fit`があり、模した4つの組のすべての図で`fits`が真。
   - テスト39（新）：part `all`の出力に`t12_fig_main`がなく、`t12_fig_B`・`t12_fig_C`・`t12_fig_D`がある。

### 12. 改訂3.3の細部（説明の文を短くし、付録の図の並べ方を変える。2026-11-30 ユーザー承認。3-2・3-3・Q2の値を見た後。言葉と置き方だけ）

- 理由：改訂3.2の模した図で、テスト38（図と説明の文が9 inに入る）が、D（欠けの多い組）、F1、F3、F4、F6、F7で満たせなかった。原因は、(1) 説明の文のTermsが用語ごとに複数の文で長い（メンターの指示は「必要な用語だけ」「一言」）、(2) 印の一覧とNot drawnの一覧が長い、(3) F4の6段×2列の並べ方で、図だけで9 inを超える、の3つ。
- 範囲：説明の文の組み立て、新しい表T9（用語の表）、付録の図の面の並べ方と枠の高さ。データ、点、線、帯、色、形、印のある・なし、軸の範囲と尺度、表T1〜T8は変えない。用語の長い一言（16節の4。独立レビュー済み）は、そのままT9に移す。

1. 説明の文のTerms：16節の4の長い一言をやめ、次の短い句を使う。選び方は9の8のとおり機械的（その図の面か説明の文に、名前か記号が出る図にだけ入れる。CとDには「Average over checkpoints」を必ず入れる）。4つのoptimizerの名前とLearning rateの3語は、凡例が言葉で示すので、説明の文のTermsに入れない（T9にある）。Termsの最後に「Full definitions: Table T9.」と書く。
   | 用語（名前か記号） | 短い句 |
   |---|---|
   | K* | K*: steps at which the final validation loss, fitted across run lengths, reaches 3.28 (95% Fieller interval). |
   | r(b) | r(b) = K*(2b) ÷ K*(b); 0.5 is perfect scaling. |
   | Measured critical batch size（F3・F4だけ。Aは凡例が示す） | Measured critical batch size: the first doubling with r(b) > 0.6. |
   | Noise scale | Noise scale: a batch size estimated from gradient statistics at a checkpoint, plotted as estimated (not converted to the bound-based critical batch size). |
   | 𝔅_MuonH as implemented | 𝔅_MuonH as implemented: the draft's noise-scale quantity for MuonH as coded (code name muonh_up); includes κ. |
   | Spectral noise scale | Spectral noise scale: the noise scale in the spectral norm without optimizer state, so no κ (code name s1_d0); not McCandlish et al.'s B_simple. |
   | κ | κ: the draft formula's momentum factor; depends on β. |
   | Average over checkpoints | Average over checkpoints: mean of the checkpoint estimates with learning rate at least 10% of its peak. |
   | B̂ | B̂: two-point conversion of the steps at 1× and 4× via K*(b) = S_min(1 + B/b), not a measurement of B_noise; bar: 95% bootstrap interval. |
   | Ratio to β = 0.95 | Ratio to β = 0.95: for the same optimizer, the measured B̂, each estimator's average and κ, each divided by its value at β = 0.95. |
2. 新しい表T9（`t12_table_T9.csv`・`.tex`。part `t12s33`と`all`の両方）：16節の4の長い一言をそのまま（表の行：用語、一言）。code nameの対応（`muonh_up`、`s1_d0`）と、表T8の項目名の語（`j<n>`＝checkpoint n）を、T9の最後の行に書く。日本語は入れない。
3. 印の一覧：説明の文では、記号ごとに「† learning-rate search widened on a second cluster (n; list in Table T8).」の形にする（‡は「learning rate at 4× carried over from β = 0.95」、¶・§は今の訳の頭）。項目の一覧は書かない（表T8にある。spec 11節のテスト6）。D・F7で主の判定の点だけに記号を付ける規則は変えない。
4. Not drawnの一覧：項目が3つ以下なら、今のとおり説明の文に一覧を書く（語の段を当てる）。4つ以上なら「Not drawn: n (list with reasons in Table T8).」とする（8節が許す「Not drawnを表T8に回す」）。
5. 付録の図の並べ方：
   - F4：12の面を、行＝optimizer（MuonW、Muon1、MuonH、Muon2）、列＝β（0.95、0.975、0.929）の4段×3列にする。
   - どの図も、`fits`を満たすために、面の枠の高さを100 ptまで下げてよい（本文の図の最小と同じ）。下げた図と高さを記録の`layout`に書く。
6. テスト38：模した4つの組のすべての図で`fits`が真。1〜5を入れても満たせない図があれば、実装を止めて、図と合計の高さを報告する。
7. テストの足し：40（新）説明の文に16節の4の長い一言が出ない、Termsの各項目が1の短い句と同じ、「Full definitions: Table T9.」がある。41（新）表T9があり、16節の4の15の一言と同じ文字列を持つ。42（新）印の一覧の形（3）と、Not drawnの3つ以下・4つ以上の分かれ（4）。
- 開示（16節の5）は1つも外さない（テスト35のまま）。

### 13. 改訂3.4の細部（F1を2枚に分け、ページの確かめの範囲を決める。2026-11-30 ユーザー承認。3-2・3-3・Q2の値を見た後。置き方だけ）

- 理由：改訂3.3の1〜4とF4の並べ替えの後も、F1（4つの組すべて。合計9.61〜10.11 in）と、欠けの多い組のF4（9.57 in）が9 inを超えた。F1の枠はもとから100 ptで、F4の枠は48 ptなので、12の5（枠を100 ptまで下げてよい）は効かない。F1の下の判定の行（13行）は、事前登録の判定そのもので、図から外すと図の意味がなくなる。
- 範囲：F1の分け方、テスト38の範囲、説明の文の1つの文。データ、点、線、帯、色、形、印、判定の行の中身、軸は変えない。

1. F1を2枚に分ける：`t12_fig_F1a`（weight decay：Muon1 vs MuonW）と`t12_fig_F1b`（Hyperball：Muon2 vs MuonH）。各図は、今のF1のその組の2つの面（steps ratio と r(b) の差）を横に並べ、その組の判定の行と多重比較の文を下に置く。凡例は、その組の分と「Learning rate:」の行。`t12_fig_F1`は作らない。題は「F1a. Weight decay comparison (β = 0.95)」「F1b. Hyperball comparison (β = 0.95)」。説明の文は図ごと（F1の開示は両方に書く）。出し直しの名前の規則（`_s33r<n>`・`_q2r<m>`）も同じに当てる。Aの説明の文の「Weight decay and Hyperball comparisons: Fig. F1.」は「Weight decay and Hyperball comparisons: Figs. F1a and F1b.」にする。
2. テスト38の範囲：`fits`が真であることを求めるのは、模した組のうち普通・極端・`_r1`の3つの、すべての図とする。欠けの多い組は、欠けたときに描けるかを確かめるための組なので、`page_fit`を計算して記録に書くことだけを確かめる（`fits`は求めない）。本物の値で描いたときに`fits`が偽の図があれば、commitせずに図のチャットに報告する（11の4のまま）。
3. 12の5の2つ目（枠の高さを100 ptまで下げてよい）は、効く図がないので実装しない。本物の値で`fits`が偽になったときに、改めて決める。
4. Termsに当たる用語が1つもない図の説明の文は、「Terms:」を書かず、「Full definitions of terms: Table T9.」とだけ書く。
5. テスト33：F1aとF1bの記録の`drawn`を合わせた多重集合が、改訂2.1の`t12_fig_F1`の`drawn`の多重集合と同じ。テスト39：part `all`と`t12s33`の出力に`t12_fig_F1`がなく、`t12_fig_F1a`・`t12_fig_F1b`がある。

### 14. 改訂4の細部（図Dを3つの面に作り直す。2026-12-02 13:13 ESTユーザー承認。3-2・3-3・Q2の値を見た後。置き方と言葉だけ）

- 理由：ユーザーが図Dの作り直しの依頼文（「Figure Redesign: Effect of Momentum Parameter (β)」、2026-12-02 12:54 EST）を渡した。図のチャットが計画を作り（`figD_redesign_plan_draft2_2026-12-02.md`、独立レビュー1回、条件付き賛成、指摘をすべて入れた）、ユーザーが計画の6節の1〜7を承認した。6節の8（題の色の帯をA〜Dすべてで外す）は承認していないので、この改訂は図D（とF7）だけを変える。
- 8節の例外：値を見た後の改訂で、8節（置き方だけ）の例外として、ユーザーが承認した。例外の範囲は下の1〜10。データ、判定、印の中身、表T1〜T9、訳の表、記録の訳した文、図D・F7のほかの図は変えない。

1. 面の構成：図D（`t12_fig_D`）を3つの面にする。上に(a)を図の幅いっぱいに置き、下に(b)と(c)を同じ大きさで並べる。図Dの題の色の帯を外し、白い背景と最小のグリッドにする（ほかの図の帯は今のまま）。面の題：
   - (a)「(a) MuonH: measured change with β not resolved (95% intervals include 1)」
   - (b)「(b) Measured ratio for the four Muon variants」
   - (c)「(c) MuonH: predicted ratio ÷ measured ratio」
   - 図の題（帯の代わりの1行）は今の「D. Effect of Momentum Parameter (β)」のまま。
   - (a)の題の文は、表T7cの主の判定が「2水準とも実測の向きが決まらない」のときだけ使う。そのほかの判定では、判定を言わない題「(a) MuonH: measured and predicted change with β」にする（模したデータのほかの判定でも描けるようにし、判定に合わない題を出さないため）。
2. 横軸（3つの面とも）：β（線形）。(a)・(b)は範囲0.90〜0.99、目盛り0.90・0.929・0.95・0.975・0.99。(c)は0.975と0.929の2列で、範囲0.915〜0.99、目盛り0.929・0.975（β＝0.95は正規化で常に1なので描かない）。軸の名前「Momentum parameter β」。
3. 縦軸（対数）：
   - (a)：「Ratio to β = 0.95」、範囲0.2〜4.5、目盛り0.25×・0.5×・1×・2×・4×（下端を0.2にするのは、κの線がβ 0.9875で0.217まで下がるため）。
   - (b)：「Ratio to β = 0.95」、範囲0.5〜2、目盛り0.5×・1×・2×（事前登録の2倍の境と同じ幅。今の「少なくとも1/4〜4」の規則を(b)だけ外す）。
   - (c)：「Predicted ratio ÷ measured ratio」、範囲0.25〜4、目盛り0.25×〜4×。
4. (a)の系列（MuonHだけ）：実測の比（`rho_meas.value`、95%区間。青い丸と区間、いちばん太く）、𝔅_MuonH as implementedの比（比べ方3のG0の`muonh_up`の`value`。青い三角）、ドラフトの式（κの比の線。今のDと同じ式とβの範囲0.9〜0.9875。紫の実線）、β＝0.95の基準の星、1の灰色の細い点線。ほかのoptimizer、spectral noise scale、2倍の帯は描かない。
5. (b)の系列：4つのoptimizerの実測の比と95%区間（MuonW オレンジ丸、Muon1 オレンジ四角、MuonH 青丸、Muon2 青四角）、β＝0.95の星、1の点線。横のずらし（βの単位）：MuonW −0.0035、Muon1 −0.0015、MuonH ＋0.0015、Muon2 ＋0.0035（weight decayの組を左、Hyperballの組を右）。目盛りはβの値の位置だけ。推定量・式・2倍の帯は描かない。今のDの5節の×0.90〜1.10のずらしは、図Dでは使わない。
6. (c)の系列（MuonHだけ）：𝔅_MuonH as implemented（青い三角、ずらし−0.0015）とspectral noise scale（青い×、ずらし＋0.0015）。値は比べ方3の行の`factor`のうち、`measured`が`rho_meas`の行（G0）のもの。幅：推定の比÷実測の比の95%区間の上端 〜 推定の比÷下端（推定は固定。spec 283行の道具が作る量に、この1つを足す）。1の灰色の点線と、0.5〜2の薄い灰色の帯。ドラフトの式の倍率は描かない（説明の文に値を書く）。
7. 実測の印：今のDの`_`（太い横棒）を、○・□と縦の区間に替える。
8. ラベル：凡例の箱をやめ、各面の枠の右の外に、系列の名前を印の見本と一緒に置く（枠の中には文字を置かない。286行のまま）。(b)は左から MuonW、Muon1、MuonH、Muon2 の順（ずらしの順と同じ）。系列の名前：
   - 「measured: ratio of B̂ (two-point conversion), 95% interval」
   - 「𝔅_MuonH as implemented: ratio of averages」
   - 「draft formula: ratio of κ (other factors fixed)」
   - 「spectral noise scale (baseline): ratio of averages」（(c)だけ）
   - 「β = 0.95 (reference)」「no change (ratio 1)」「factor-of-2 range (pre-registered; not a confidence interval)」（(c)）
   - 「measured-side 95% interval (estimate held fixed)」（(c)の幅）
   - (b)の4つのoptimizerは、改訂3の名前（例「MuonW (with weight decay)」）。
9. 印：(a)と(c)は表T7aの`symbols`の欄のとおり（今のDの主の判定の点の印と同じ）。(b)は、記号のあるすべての実測の点のそばに†・‡を描く（530行の「主の判定の点だけ」は(a)・(c)に残す）。各面の下の注記の1行は「Not drawn: n」と記号の数（「Bold: main test」は書かない）。
10. 説明の文（`t12_fig_D_caption.tex`）は次の順。`<…>`は道具が記録の値から書く（手で書かない）。数は小数2桁、区間は［a, b］。
    - (i)：「How the estimates and the measured two-point conversion change with momentum β, as a ratio to β = 0.95 (each series is normalized within one optimizer and equals 1 at β = 0.95 by construction), together with the draft formula's ratio of the momentum factor κ.」
    - 面：「(a) MuonH, the pre-registered main test. (b) Measured ratio for the four Muon variants; points in a β column are offset horizontally (weight-decay pair left, Hyperball pair right). (c) MuonH: predicted ratio ÷ measured ratio; 1 is perfect agreement; shaded: factor-of-2 range used by the pre-registered test (not a confidence interval); bars: measured-side 95% interval with the estimate held fixed (it excludes variation from how checkpoints are averaged and from seeds; the test used the point values); absolute values: Fig. C.」
    - Terms：改訂3.3の短い句のうち、Noise scale、𝔅_MuonH as implemented、Spectral noise scale（後ろに「in (c) it is a baseline, not part of the main test.」を足す）、κ、Average over checkpoints、B̂。そのあと「Full definitions: Table T9.」。
    - 主の判定：「Pre-registered result (MuonH): <主の判定の向きと倍率を、表T7cから訳して書く。倍率の値を添える>. Main-test notes: <表T7cの注記の訳>.」。2水準とも「実測の向きが決まらない」なら、続けて「the measured direction is undetermined at both β, so the test does not support the statement that 𝔅_MuonH predicted the direction of the change.」。
    - 「Draft formula ÷ measured: <β0.975の値> at β = 0.975, <β0.929の値> at β = 0.929 (Table T7a).」
    - 記述の文：「Descriptive, not part of the pre-registered test: 」の後に、βごとに、𝔅_MuonH・ドラフトの式・spectral noise scaleの比が、実測の95%区間の外か中かを書く（例：「at β = 0.975, 𝔅_MuonH (0.53), the draft formula (0.46) and the spectral noise scale (1.21) lie outside the measured 95% interval [0.93, 1.07]」）。外か中かは道具が値と区間から決める（区間の端を含めて中）。
    - 「𝔅_MuonH vs spectral noise scale: compared, no statement (rule not met: the measured direction is undetermined).」（`s1_comparison`が「書かない」で、理由が向きのとき。ほかの場合は今の訳のまま）
    - 今のDの開示（言い換えは改訂3のまま）：「Draft: smaller critical batch size at larger β.」、学習率の文、「Differences between optimizers and between pairs in the change with β are not tested.」、「One seed per estimate (MuonH β 0.95: seeds 1–3).」、Not drawnの一覧、†‡¶の数と表T8への指し（(a)・(c)は「drawn only on MuonH's points」、(b)は全部）、「Marks on the β = 0.95 reference settings: Fig. A and Table T8.」、Inputsの1文。
11. 出力：図Dは`.pdf`・`.png`（300 dpi以上）・`.svg`・`_caption.tex`・`.json`。ほかの図の出力は今のまま。
12. F7（σ̂の版のD）：描かれるときは、図Dと同じ3つの面にする。(a)の題に判定の文を書かず「(a) MuonH (σ̂ sensitivity)」とし、「main test」と書かず、太字にもしない（15節の5）。
13. ページ：`page_fit`（図と説明の文で9 in以内）は今の規則のまま。図Dが満たさなければ、本物の値ではcommitせずに報告する。模した組の普通・極端・`_r1`では満たすこと。
14. テスト（11節に足す。CPUだけ）：
    43. 図D・F7以外の図（A、B、C、F1a、F1b、F2〜F6）と表T1〜T9の`.pdf`・`.png`と記録の`drawn`が、改訂3.4の道具の出力と同じ。`_caption.tex`は、Inputsの1文のcommitを除いて同じ（模した4つの組。記録のhead・道具のSHA-256・日時の欄は比べない）。
    44. 図Dの(a)・(b)の点と区間と線の値、(c)の点の値が、改訂3.4の図Dの記録の値、表T7aの値と同じ。(c)の幅が6の定義どおり。
    45. 軸の変数・範囲・目盛り（2・3）、ずらし（5・6）、面の題（1）。(a)の題は、主の判定が2水準とも「実測の向きが決まらない」のときに判定の題、そのほかのときに判定を言わない題になる（両方の場合を確かめる）。
    46. 印（9）：(a)・(c)は`symbols`のとおり、(b)は記号のあるすべての実測の点。
    47. 説明の文（10）：決めた文字列がすべてある。記述の文の外・中が、値と区間から正しく決まる。「proposed」「Measured CBS」「Relative critical batch size」「accuracy」が図Dの面と説明の文にない。
    48. 図Dの`.svg`が出る。普通・極端・`_r1`の組で図Dの`page_fit`の`fits`が真。

### 15. 改訂4.1の細部（実装の前の決め。2026-12-02 ユーザー承認。図のチャットが、Claude Codeの挙げた2つの決めと5つの読み方に答えたもの）

1. 縦軸の範囲の外の点：14の3の固定の範囲は、すべての点と有限の区間の端が入るときに使う。入らない面だけ、4節の10の規則（÷1.2・×1.2を2のべき乗に広げる）で、固定の範囲より狭くならないように広げ、目盛りは今の`power2_ticks`を使う。区間の端が0か＋∞のときは、今の矢印の規則のまま。広げた面は、記録の`layout`に「range widened」と元の範囲・広げた範囲を書く。
   - 理由：値のある点を隠さず、承認済みの規則だけを使う。本物の値（`d284d38`の図Dの記録）では、(a)〜(c)のすべての点と区間が固定の範囲に入る【計算：(a) 点0.526〜1.539、区間0.927〜1.091、κの線はβ 0.9875で0.217、β 0.90で約2.3（今の図Dから読んだ概数）。(b) 区間0.802〜1.091。(c) 幅の端0.491〜1.613】ので、本物の図は14の3の範囲で描かれる。
2. F7：14の12を取り下げ、F7は改訂3.4の作り（1つの面）のまま変えない。
   - 理由：本物の入力の14-8の出力は`sigma_hat_tables`がNoneで、F7は描かれない。σ̂を実測とする倍率は入力になく、3つの面にすると道具が新しい量を作ることになるが、模した組でもその値を試せない（欠けの多い組のσ̂の行に`rho_meas`がない）。試せない描き方を足さない。σ̂の表が出るときに、改めて決める。
   - これにより、テスト43の「同じ」の図にF7を入れる（欠けの多い組のF7が改訂3.4と同じ）。
3. 読み方（Claude Codeの提案をそのまま採る）：
   1. (a)の判定の題は、2水準とも「実測の向きが決まらない」とちょうど同じ語のときだけ使う。「（区間がない）」の付く語は含めない。
   2. 「𝔅_MuonH vs spectral noise scale: compared, no statement (rule not met: the measured direction is undetermined).」は、`s1_comparison`の`written`が真、`text`がNone、2水準とも向きが「実測の向きが決まらない」の3つがそろうときだけ書く。そのほかは今の訳のまま。
   3. 「the measured direction is undetermined at both β, …」は、Pre-registered resultの文に「; 」でつなぎ、その後にMain-test notesを置く。
   4. 記号：(a)の実測の点は今のDの実測の棒と同じ印、三角は今のDの三角と同じ印。(c)の2点は、それぞれ表T7aの行の`symbols`（spectralの点にも付く）。(b)は†と‡だけを、記号のあるすべての実測の点に付ける（¶は付けない）。
   5. 記述の文で値のない系列は書かない。実測の区間がないβは、そのβごと書かない。

### 16. 改訂4.2の細部（改訂4の模した図Dの確かめで見つけた2つの問題を直す。2026-12-02 ユーザー承認。3-2・3-3・Q2の値を見た後。置き方と言葉だけ）

- 理由：
  1. (b)の印の重なり：改訂4の模した組（普通）の図Dの`.svg`で、(b)の枠は幅106 pt、横軸0.90〜0.99で、βの0.001あたり1.18 pt。同じβの列の4つの印の中心の間は2.4 pt・3.5 pt・2.4 pt、印の幅（大きさ4 pt＋線0.8 pt）は4.8 ptで、隣どうしが重なる【計算】。本物の(b)の区間は0.802〜1.091（15の1）で、4つの点が近い高さに来るので、本物の図でも重なる【推論】。
  2. ページ：改訂4の模した組（普通）の説明の文は3,030字・32行で、図と合わせて8.85 in。本物の値では、主の判定の文（2水準とも実測の向きが決まらない）、記述の文（外と中が混じる）、¶の数の文が入り、約3,290字・35行・9.35 inになり、14の13（9 in以内）を満たさない【推測：模した組の説明の文の該当する部分を、`d284d38`の図Dの記録の値と表T7cの判定で置き換えて数えた。字数は模した組の比（`page_fit`の3,030字／`.tex`の3,415字）で換算した】。下の2〜7で削ると、約2,950字・32行・8.85 inになる【推測：同じ数え方】。
- 8節との関係：1は置き方（8節の中）。2〜7は言葉の変更で、8節の例外としてユーザーが承認した。意味・数・判定・印の中身・表T1〜T9・訳の表・図D以外の図は変えない。

1. 横軸と横のずらし（置き方）：
   - (b)の横軸の範囲を0.915〜0.99、目盛りを0.929・0.95・0.975にする（(c)と同じ範囲。0.90と0.99の目盛りはやめる）。(a)は今のまま。
   - (b)のずらし（βの単位）：MuonW −0.009、Muon1 −0.003、MuonH ＋0.003、Muon2 ＋0.009（並びは今のまま）。
   - (c)のずらし：𝔅_MuonH as implemented −0.003、spectral noise scale ＋0.003。
   - 理由：βの0.001あたり1.41 ptになり、(b)の中心の間は8.5 pt、印の幅4.8 ptとの間に約3.7 ptあく。列の端の印の中心（0.920と0.984）に印の半分を足しても（0.918と0.986）、枠の中に入る【計算】。(c)の中心の間も8.5 ptになる。下の2つの面の横軸がそろい、「0.975」と「0.99」の目盛りの字が近すぎる問題もなくなる。
2. (i)の文：「as a ratio to β = 0.95 (each series is normalized within one optimizer and equals 1 at β = 0.95 by construction),」を「as a ratio to β = 0.95 within each optimizer (1 at β = 0.95 by construction),」にする。
3. 面の文：(b)と(c)で、面の題と同じ句を消し、(c)の幅の句を短くする。
   - 「(b) Measured ratio for the four Muon variants; points in a β column are offset horizontally (weight-decay pair left, Hyperball pair right).」を「(b) Points in a β column are offset horizontally (weight-decay pair left, Hyperball pair right).」にする。
   - 「(c) MuonH: predicted ratio ÷ measured ratio; 1 is perfect agreement;」を「(c) 1 is perfect agreement;」にする。
   - 「bars: measured-side 95% interval with the estimate held fixed (it excludes variation from how checkpoints are averaged and from seeds; the test used the point values)」を「bars: measured-side 95% interval, estimate held fixed (excludes checkpoint-averaging and seed variation; the test used point values)」にする。
   - (a)の文「(a) MuonH, the pre-registered main test.」と「absolute values: Fig. C.」は今のまま。
4. Terms（図Dだけ）：Noise scaleの句の「plotted as estimated (not converted to the bound-based critical batch size)」を「not converted to the bound-based critical batch size」にする。ほかの図のTermsは今のまま。
5. 主の判定の文（14の10の主の判定）：表T7cから訳す向きと倍率の句で、
   - 数を数えた括弧（例「(measured direction undetermined 2)」「(within 2× 2)」「(direction opposite 1, measured direction undetermined 1)」）を書かない。
   - 2水準の語が同じときは、βごとに並べず「<語> at both β」と1回書く（例「direction: measured direction undetermined at both β」「factor: within 2× at both β」）。語が違うときは、今のとおりβごとに書く。
   - 「predicted ÷ measured: <値> at β = 0.975, <値> at β = 0.929」と「Main-test notes: <…>.」は今のまま。
6. 2水準とも実測の向きが決まらないときの句（15の3の3）：今の「; the measured direction is undetermined at both β, so the test does not support the statement that 𝔅_MuonH predicted the direction of the change」をやめ、5の「direction: measured direction undetermined at both β」の直後に「, so the test does not support the statement that 𝔅_MuonH predicted the direction of the change」を置く（「the measured direction is undetermined at both β」の繰り返しを消す）。書く条件は15の3の1のまま。
   - 結果の形：「Pre-registered result (MuonH): direction: measured direction undetermined at both β, so the test does not support the statement that 𝔅_MuonH predicted the direction of the change; factor: within 2× at both β; predicted ÷ measured: <値> at β = 0.975, <値> at β = 0.929. Main-test notes: <…>.」
7. 𝔅とspectralの文（15の3の2）：「(rule not met: the measured direction is undetermined)」を「(rule not met: direction undetermined)」にする。書く条件は今のまま。
8. 記録と定数：
   - すべての図と表の記録の`spec`の欄を「14-9 revision 4.2」にする（今は「14-9 revision 3.1, implementation 3」のまま）。
   - 使われていない定数（FIG_WORDSの「[D's marks drawn]」、MAIN_TEST、note_lineの古いdocstring）を消す。テスト43が通り、図D以外の記録の`figure_words`が変わらないときだけ消す。変わるときは消さずに報告する。
9. テスト（11節に足す・直す。CPUだけ）：
   - 45（直す）：(b)の範囲・目盛り・ずらしと(c)のずらしが1のとおり。
   - 47（直す）：2〜7の新しい文字列があり、消した文字列（2〜7の「を」の前の文字列）が図Dの説明の文にない。主の判定の句は、2水準が同じ語の場合と違う語の場合の両方を確かめる。図D以外の説明の文が改訂3.4と同じ（43のとおり）。
   - 49（足す）：模した4つの組で、図Dの(b)と(c)の同じβの列の隣り合う印の中心の横の間が、印の幅（大きさ＋線の太さ）＋1 pt以上。図の座標をptで測る（縦の値によらない、いちばん悪い場合）。
   - 50（足す）：テスト45の「2水準とも実測の向きが決まらない」の場合の図Dで、`page_fit`の`fits`が真。
   - 43・44・46・48は今のまま。

### 17. 改訂4.3の細部（図Bの題の帯を、縦軸の量に合わせる。2026-12-02 18:37 ESTユーザー承認。3-2・3-3・Q2の値を見た後。言葉だけ）

- 理由：図Bの題の帯「B. Evolution of Estimated Critical Batch Size」は、メンターのイメージ図の題を使ったもの。図Bが描くのはnoise scaleで、critical batch sizeに換算していない（縦軸「Estimated noise scale (tokens)」、問いの行「How does the estimated noise scale change during training?」、説明の文「not converted to the bound-based critical batch size」）。題だけがcritical batch sizeと言い、縦軸・問いの行・説明の文と食い違う。図Cの題を改訂3で「C. Estimated Noise Scale vs. Two-Point Conversion」にしたのと同じ扱いにする。
- 8節との関係：値を見た後の言葉の変更で、8節の例外としてユーザーが承認した。範囲は下の1と2だけ。データ、点、線、色、印、軸、凡例、問いの行、説明の文、記録の訳した文、表T1〜T9、図B以外の図は変えない。図Aの題「A. Observation of Critical Batch Size」は、実測のcritical batch sizeを描くので変えない。

1. 図Bの題の帯の文を「B. Evolution of Estimated Noise Scale」にする。図Cの題と同じ形で、FIG_WORDSに1つの項目（元の文「B. Evolution of Estimated Critical Batch Size」から新しい文へ）を足す。道具の`TITLE`の元の文と、specの過去の節の見出しは変えない。
2. 記録の`spec`の欄を「14-9 revision 4.3」にする。
3. テスト（11節に足す・直す。CPUだけ）：
   - 43（直す）：「改訂3.4の道具の出力と同じ」図から、図Bの`.pdf`・`.png`を外す。図Bの記録の`drawn`は、今のまま改訂3.4と同じであること。
   - 51（足す）：模した4つの組で、図Bの記録の`figure_words`に新しい題があり、元の題「B. Evolution of Estimated Critical Batch Size」が図Bに描かれる文字にない。図A・C・Dの題は今のまま。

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

## 改訂1の変更（2026-11-24 19:24 ESTユーザー承認。実装1〔`3508d21`〕のレビューとtodo12.mdの改定17から。値は開いていない）
1. 事前登録の版に改定17（mainの`244f502`）を足した。改定17が図に触れるのは2点：(a) 「12/5までに行えなかった」の訳（改定17の8。3節の表）。(b) CPALをやめたこと（4節の5）。ほかの項目（Q3の期限・正本、848・948行を見せ方に限ること）は、このspecの規則を変えない。
2. 環境（0節）：Python 3.12.13（uv）、matplotlibが引く版の固定、torchを入れないこと。
3. 起動と形の誤り（1節）、part `t12s33`の図と表の一覧の食い違いを直した（1節と7節）。
4. 実装1で分かったspecとコードの違い（2節）：組の名前`r(1/4)`、`mode`と印の文が定数でないこと。
5. 14-8の文字列の訳75件と、読み方の規則2つ（3-2節）。
6. 図の注記を1行にまとめる規則、†・‡の説明の文、同じ位置の記号をまとめること（4節の5・9）。
7. 付録の図の軸の範囲と、比の軸の目盛り（4節の10）。
8. Aの点線の説明（5節）、F1の軸の名前と菱形と塗り、F2のseedのずらし、F3のβのずらしと帯の隙間と点線を引かないこと、F4の線、付録の図の名前、T5・T6・T8の形（6節）。
9. 実装1を採った所（言い回し、配置）は、実装1のコードをそのまま正とする。

## 改訂1.1の変更（2026-11-24 21:57 ESTユーザー承認。値は開いていない）
- きっかけ：mainの`dd37830`の道具が模したデータで描いた図Aを、承認した試作v8と並べて比べ、3つのずれを見つけた（点を結ぶ線がない〔凡例には線がある〕、帯の定義がない、縦軸の名前）。直し方の案を独立レビュー（1回、経緯を渡さず、spec・コード・画像だけを読ませた）にかけ、条件付き賛成と、must-fix 4つ・should-fix 6つを受けた。すべて採った。
1. 5節のA：結ぶ線の決まり（ずらした位置どうしを結ぶ、描かない点で切る、太さ、重ねの順、点線もずらす、記録）。must-fix 1、should-fix 3・4。
2. 5節のA・4節の5：帯の凡例の1行を枠の外に置き、`t12_fig_A`の高さを3.75 inにした。説明の文に帯の色の意味とK*の定義を足した。must-fix 2、should-fix 1・5。
3. 4節の7：AとF3の上の段の縦軸の名前、横軸の名前を揃えること。F3は改訂1の例外と明記した。must-fix 3、should-fix 6。
4. 4節の6：灰色の帯の名前の字の色。should-fix 6。
5. 6節のF3：「Aと同じ描き方」の範囲と、帯の説明の文。
6. 9節・11節：Aのβ0.95に値の出ない点を含む模したデータと、テスト18・19。must-fix 4、should-fix 2。
- 番号：`aggregate`の訳を足す改訂2とは別のものとして、改訂1.1とした。
7. 追記（2026-11-24 23:5x EST）：4節の9に記号の置き場所の規則（AとF3。実装が足したもの）、4節の7にF4の横軸の名前の読み方を足した。

## 改訂2の変更（2026-11-25 07:48 ESTユーザー承認。値は開いていない）
- きっかけ：実装2（part `all`）の前に、値によらず決められることを決めた。決めの下書き1〜3（`spec14-9_rev2_decisions_draft*_2026-11-25.md`、ユーザーのMac）。独立レビュー2回（1回目：条件付き賛成、must-fix 5・should-fix 6。2回目：下書き2の確かめ、must-fix 3〔N1：F7のσの出どころ、N2：`marks`の欄はJSONでない、N3：`marks_14_8`の`state`を印にしない〕・should-fix 7）。すべて採った。
1. 3-3節：`aggregate`の文字列の訳（59件と1件）、差し込みの記号`{g}`・`{dir}`・`{mag}`・`{k}`、読み方の規則8・9。3節の2つの行の直し（記録の鎖の中を訳す、投入の記録の行の置き換え）。
2. 0節・1節・11節・15節の1：torchの扱い（道具は`aggregate`を読み込まない、定数の`ast`での照らし、門6、版の記録、テストのファイルを分ける、試し描きの合格の基準）。
3. 4節の4・6節のF2・15節の2：記録の項目、F2の説明の文。
4. 4節の9・15節の3：記号の置き場所の規則をすべての図に、記号を付ける点、印の欄の読み方。
5. 4節の6・7、5節・15節の4：凡例の中身と置き場所、Bの横軸の名前、Cの線。
6. 4節の11、6節・15節の5：F5〜F7の細部（F7の実測は`sigma_hat_tables.r14`、σは`track3_sweep_plan.SIGMA`）、「言えないこと」の注記、T7をT7a〜T7dに、T8のQ2の範囲、Bの「Not drawn」の数え方、S1の文。
7. 4節の10・15節の6：tokensの軸の目盛り。
8. 11節：テスト19を広げ、20〜25を足した。

## 改訂2.1の変更（2026-11-25 13:01 ESTユーザー承認。値は開いていない）
- きっかけ：実装2（branch `feat/14-9-t12-figures-all`）の報告と試し描き（`~/Downloads/todo12_s32s33/t12fig_impl2_mock/`）を、図のチャットが確かめた。
1. 15節の3：`marks_14_8`の読み方を足した（比べ方2の`condition`のlist、`failed_mark`、`undefined_counted_as_1`）。specの読み方が足りず、C・F6に‡が付かなかったため。
2. 4節の5：注記の段（実装2が足した(3)(4)を採り、(5) 2行を足した。必ず残す3つの順）。
3. 15節の3：D・F7の図の中の記号は、主の判定の2行の点にだけ付ける。
4. 4節の2：説明の文の「Not drawn」の書き方（状態の語の重なり、単数）。
5. 10節・11節の13：part `all`の出し直しの名前`_s33r<n>`・`_q2r<m>`。
6. 4節の3：記号つきの文字はmathtextで描く（描き方の誤りの直し）。
7. 実装2が仮に決めたことのうち、次を採る（実装のコードを正とする）：F7に判定の語を書かない、「主の注記に(§)」は説明の文の`main_judgment.notes`、Dの縦の目盛り（2のべき乗、1/8〜8は小数、その外は2^k）、Dの横の2行目のβは最初の目盛りにだけ、Bの横軸の範囲1/16〜17/16、本文の図の面の高さと折り返し、F5〜F7の凡例は図の下、seedの幅の棒はMuonHの`muonh_up`のx、2倍の帯の幅は×/1.025、K*でない点は塗りつぶし、`progress`のない点の理由「no progress」、門の細部（manifestが読めなければ`inputs disagree`、照らす定数の一覧、`head`のソースがastで読めなければ`aggregate constants unknown`）、T7aの`longtable`の注釈、T8の区分（not used、excluded from level mean、no value）、重なりの確かめで`_`・`|`の印を線として扱うこと。
8. 11節：テスト26〜30を足した。

## 改訂3の変更（2026-11-30 18:09 ESTユーザー承認。3-2・3-3・Q2の値を見た後。メンターの指示による言葉だけの改訂）

1. 16節を足した：図の面の文字と説明の文の言葉を平易にする（8節と5節Aの点線の決めの例外。範囲は16節の冒頭）。
2. 15節の1の6に、時刻に依る失敗の扱いを足した（16節の6）。
3. 8節の「直す前と後の図を残す」の置き場所を決めた（16節の7）。
4. 11節にテスト31〜37を足した（16節の8）。

## 改訂3.1の変更（2026-11-30 ユーザー承認。3-2・3-3・Q2の値を見た後。言葉だけ）

1. 16節に9（改訂3.1の細部）を足した：説明の文の(i)の文、語の段の置き換え、残す文と外す文、図の面の残りの語、†‡の一言の置き場所、(i)とTermsの単位、凡例の行の数え方と題の番号、Termsの選び方。

## 改訂3.2の変更（2026-11-30 22:23 ESTユーザー承認。3-2・3-3・Q2の値を見た後。置き方と言葉だけ）

1. 16節に11（改訂3.2の細部）を足した：本文の図を4枚（A〜D）に分ける、すべての図の幅を6.5 in（TMLRの本文の幅）にする、説明の文を図ごとにする、ページに入るかの記録、語の段の直し、テスト38・39。
2. 4節の5の図の大きさ（本文の図5.5×8.2 in、`t12_fig_A` 5.5×3.75 in、付録の図の幅5.5 in）は、16節の11の2に置き換わる。

## 改訂3.3の変更（2026-11-30 ユーザー承認。3-2・3-3・Q2の値を見た後。言葉と置き方だけ）

1. 16節に12（改訂3.3の細部）を足した：Termsを短い句にし、長い一言を新しい表T9に移す。印の一覧を数と表T8への指しにする。Not drawnは4つ以上で表T8に回す。F4を4段×3列にする。枠の高さを100 ptまで下げてよい。テスト40〜42。

## 改訂3.4の変更（2026-11-30 ユーザー承認。3-2・3-3・Q2の値を見た後。置き方だけ）

1. 16節に13（改訂3.4の細部）を足した：F1をF1a（weight decay）とF1b（Hyperball）の2枚に分ける。テスト38の`fits`は、模した組の普通・極端・`_r1`に求め、欠けの多い組には求めない。12の5の枠を下げる仕組みは実装しない。Termsのない図の文。

## 改訂4の変更（2026-12-02 13:13 ESTユーザー承認。3-2・3-3・Q2の値を見た後。置き方と言葉だけ）

1. 16節に14（改訂4の細部）を足した：図Dを(a) MuonH、(b) 4つのoptimizerの実測、(c) 予測の比÷実測の比の3つの面に作り直す。横軸をβの線形にし、縦軸の範囲を面ごとに決め、(c)に実測の側の幅を足し、図Dの題の色の帯を外す。F7は描かれるときに同じ作りにする。テスト43〜48。

## 改訂4.1の変更（2026-12-02 ユーザー承認。3-2・3-3・Q2の値を見た後。置き方と言葉だけ）

1. 16節に15（改訂4.1の細部）を足した：縦軸の範囲の外の点は、入らない面だけ4節の10の規則で広げる。F7は改訂3.4の作りのまま（14の12を取り下げ）。(a)の題・𝔅とspectralの文・記号・記述の文の読み方。

## 改訂4.2の変更（2026-12-02 ユーザー承認。3-2・3-3・Q2の値を見た後。置き方と言葉だけ）

1. 16節に16（改訂4.2の細部）を足した：図Dの(b)の横軸を0.915〜0.99にし、(b)と(c)の横のずらしを広げる（同じβの印の重なりをなくす）。図Dの説明の文を、意味を変えずに短くする（本物の値で9 inに入るように）。記録の`spec`の欄を4.2にし、使われていない定数を消す。テスト45と47を直し、49と50を足す。

## 改訂4.3の変更（2026-12-02 18:37 ESTユーザー承認。3-2・3-3・Q2の値を見た後。言葉だけ）

1. 16節に17（改訂4.3の細部）を足した：図Bの題の帯を「B. Evolution of Estimated Noise Scale」にし、縦軸・問いの行・説明の文と合わせる。記録の`spec`の欄を4.3にする。テスト43を直し、51を足す。
