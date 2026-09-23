# SOAP 中心の再改訂：判断と再現記録

2026-09-15。論文本文に含めない運用メモ。3担当の合意は正しさや採択を保証するものではなく、独立に反証・留保を探すための手順。

## 決定の第2ラウンド

| 判断 | 文献担当 | 理論担当 | 実験担当 | 採用条件 |
|---|---|---|---|---|
| D1 SOAP/KL の joint learned state と CBS を主題にする | 賛成 | 賛成 | 賛成 | fixed-basis Adam の再命名を主貢献にしない |
| D2 Hyperball は更新長と方向の paired comparison | 賛成 | 賛成 | 賛成 | fixed-state 結果と全 trajectory を区別する |
| D3 現段階を feasibility と明記 | 賛成 | 賛成 | 賛成 | learned basis の差・training CBS は未検証 |
| D4 OT 1×/8×を modifier として組み込む | 条件付き賛成 | 賛成 | 条件付き賛成 | 既知 memory 効果と分離、予算内に限定 |
| D5 sign/spectral を主貢献から対照へ移す | 賛成 | 賛成 | 賛成 | matched momentum の強い対照も隠さない |

第1ラウンドは各担当の `positioning_soap_hyperball.md`、`soap_theory.md`、会話記録に残した。最終原稿も3担当が read-only で別途審査した。

## 独立監査で変えた点

- SOAP 原論文 §6.3 の CBS 実験を導入の先頭に置いた。指定二論文に加え、basis/noise と batch-invariant Adam の先行も追加した。
- current-v だけでなく、同じ履歴を使う m/v の共分散を含めた係数を導出し、finite-history 補正も追加。定理は固定基底・固定符号・有界・ゼロから離れる標本座標に限定した。
- default の QR 精度に壊された参照を成功結果として数えず、元結果と二つの安定性対照を全部保存した。`default` は epsilon/refresh の基準設定であり、著者の全標準設定ではない。
- zero-signal の floor は sign にも生じるため、SOAP 固有とする説明を撤回した。近零の非零平均 control も保存した。
- Hyperball の初期 MC の threshold 8/16 は採用しない。別担当と root が独立に binomial 全 support を計算し、全整数で4/11を得た。LR 最大化は数値探索なので閉形式の厳密最適値とは呼ばない。
- Hyperball の amplitude 条件は LR 選択用65536標本と3 seeds×32768評価標本を分離し、test seedごとの再最適化をやめた。
- Hyperball の incoming v は per-sample calibration state を全Bで固定していること、等しい接方向成分を使うことを明記した。
- token-memory の式には tokens/update を使い、sample/sequence batch と混同しないよう修正した。
- 最終実証監査で history calls と実 moment updates の数え方、HB confidence の beta1=.9 を明記した。3担当の原稿査読では、修正後に残る blocking error は報告されなかった（査読者による採択保証ではない）。

## 実行内容

著者実装・各 control のコマンドと設定は [soap_experiment.md](soap_experiment.md) を参照。主要実行合計は約131 CPU秒。高MC計算は閉形式の scalar/fixed-state reduction として、著者 step の部分照合と区別した。

Hyperball 最終版は約6.7 CPU秒。全3条件×2beta×3seeds、初期MC・全support oracle・独立LR評価を保存。

```sh
python3 experiments/hyperball_state_probe.py
env MPLCONFIGDIR=/private/tmp/cbs-matplotlib XDG_CACHE_HOME=/private/tmp/cbs-font-cache python3 experiments/plot_stateful_results.py
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf archive/research_drafts/research_soap_hyperball.tex
bibtex output/pdf/research_soap_hyperball
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf archive/research_drafts/research_soap_hyperball.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf archive/research_drafts/research_soap_hyperball.tex
```

図は保存済みJSONから生成し、訓練結果と呼ばない。error bars は3 MC seeds の標準偏差で、training seedsのCIではない。

出力原稿は現在 `archive/research_drafts/research_soap_hyperball.tex` に保管している。追加文献は `references_stateful.bib`。原稿本文に詳細な作業段階や投票は記載していない。旧 `main` / `submission` / `sections` と最初の改訂稿は `archive/` に保持している。リモートジョブ、git push、外部投稿は実行していない。

最終確認：PDF 8ページを全ページPNGへ変換して目視し、数式・図・引用・参考文献の表示を確認した。最終LaTeXログに未定義引用・参照、Overfull/Underfullの警告なし。実験スクリプト3本はAST構文検査を通過し、`git diff --check`も通過。通常のPythonキャッシュへ書く構文検査は承認待ちで中断されたため、再開後はファイルを書き込まないAST検査を実施した。実験を再実行したという意味ではない。

## 未解決事項

実学習基底の中間batchでの予測、SOAP/KL差を作る非分離・非可換構成、訓練軌道での因果介入、共通品質へのtraining CBS。GPUの機種・環境・データの確定も残る。新規性の優先権は文献調査の範囲内で暫定的であり、TMLR採択を保証しない。
