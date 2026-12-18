# spec 16-6：Figure Cを、メンターの見本の形で描き直す（結果の後、TODO14）

- 作成：2026-12-18（Figure CのチャットのClaude）。決めたことは、ユーザーがチャットで承認した（2026-12-18 09:32〜09:53 EST。下の1節）。最後に、09:53 ESTの「これでいい」で、チャットの見本の版（`figC_v2_mockup_b0929.png`・`_b0975.png`の3つ目の版）を承認した。
- 位置づけ：spec 16-5で作った図C（`figures/todo14_figC.*`、事前登録の形）を、値を開いた後にメンターの見本の図（「C. Training Curves with Adaptive Batch Size」）の形で描き直す。見た目と、描くものの一部を変える。判定は`results/todo14_open/tables.md`の表で行ったので、この図で変わらない（todo14.md 15節）。
- 入力：spec 16-5の使う束（4-6。今は`results/todo14_open/figc_bundle.json`、SHA-256 `3f54556856e7f1f1f5b5729a1c21f0523ebed0e0febbb1d8400cabf06d2d9862`）。
- 正の実装：`scripts/track3_figc_figures_v2.py`（チャットのClaudeが書いて、下の束で出力を確かめた）。テスト：`tests/test_figc_figures_v2.py`。

## 1. 決めたこと【決定：ユーザーが2026-12-18にチャットで承認】
1. 水準ごとに1枚の図にする（09:38）。上に題の帯（「C. Training Curves with Adaptive Batch Size」）と問いの1文（「Can adaptive batch size reduce total steps without hurting validation loss?」、左にそろえる。09:50）。
2. 横軸はstepだけ。縦軸と横軸は、どちらも対数（見本の形、09:32）。
3. 一定のbatchは破線、Aは赤の実線、単純な増加は一点鎖線。凡例はパネルの右上の枠の中（見本の形、09:32）。
4. 凡例の名前（09:32の「推薦を承認する」と、見本の形）：
   - `Constant batch (B = 1/4×)`、`Constant batch (B = 1×)`
   - 「大」：`Constant batch (B = 4×)`（0.929）、`Constant batch (B = 2×)`（0.975）。束の`big_batch`から書く
   - b̄：`Constant batch (B = A's mean batch)`
   - 単純な増加：`Fixed doubling schedule`
   - A：`Adaptive batch (from noise estimates)`（「(ours)」にはしない。09:53の承認の版）
   - 凡例の題：`1× = 524,288 tokens per step`
5. 横線は3.28だけ。L_Aの点線は3.28と重なって見えないので、凡例の文「Target 3.28 (A's mean final loss: <L_A, 小数3桁>)」に入れる。
6. 判定の注と矢印は描かない（09:50）。見本の注「Fewer steps with no loss degradation」は、結果（検出されなかった）と食い違うので使わない。
7. 横軸の範囲は水準ごと（100〜1.06×S̄_A）。2枚でそろえない（推薦の案1。09:53の承認の版）。
8. 線と帯の作り方はspec 16-5 9節と同じ（各runのstepをS̄_Aで終わるように縮め、格子に移し、seedの平均と最小〜最大）。各線は、その条件のrunの「step 0の後の最初の評価」（runのあいだの最大）と100の大きい方から描く（step 0は対数の軸に置けない）。

## 2. todo14.md 15節との関係
- 変えたもの：(a) 2行×2列の1枚を、水準ごとの1枚に。(b) tokenの軸のパネルをやめた。(c) 縦軸と横軸を対数に。(d) L_Aの点線を凡例の文に。(e) 縦軸の上端を固定の5.7に（描く値がすべてその下にあることを確かめる）。(f) step 100より前を描かない。
- 15節の規則で：変えた点と理由をnotebookに記録する。事前登録の形の図（`todo14_figC.*`）はそのまま残し、論文では付録に置く。変えた図を本文に使うときは、説明文に「結果の後に変えた。事前登録した形は付録」と書く（道具の説明文に入れてある）。
- 判定と表は変わらない。

## 3. 道具
- `scripts/track3_figc_figures_v2.py`：spec 16-5の`scripts/track3_figc_figures.py`をimportして、データの側（`bundle_in_use`・`level_runs`・`ranges`ほか）をそのまま使う。spec 16-5の道具は変えない。
- 出力（`--out`の既定は`experiments/exp03_track3_baseline/figures`）：`todo14_figC_v2_b0929.{pdf,png}`、`todo14_figC_v2_b0975.{pdf,png}`、`todo14_captions_v2.md`。PNGは300 dpi、`bbox_inches="tight"`。大きさは6.5×4.4 in。文字はmatplotlibに入っているSTIXGeneral。
- 使う束が`fix<m>/`なら、名前に`_fix<m>`を`_v2`の前に足す。5つのどれかがあれば、何も書かずに止まる（終了コード2）。
- 止まる条件：spec 16-5の道具の止まる条件、`big_batch`が2×でも4×でもない、描く値が縦軸の範囲の外、片方の水準のS̄_Aがnull。

## 4. 受け入れの条件
- `tests/test_figc_figures_v2.py`と`tests/test_figc_figures.py`がすべて通る（チャットのClaudeの環境：24 passed）。
- Macで道具を走らせ、5つのファイルができる。PNGの見た目は、チャットで承認した見本（09:53 ESTに承認した版）と同じ（チャットのClaudeがcommitの後に照らす）。

## 5. 範囲外
- 論文の説明文の最後の言い回し、図の番号（C(a)・C(b)など）、付録の図（`todo14_figS_replay`・`todo14_figS_dataorder`）。
