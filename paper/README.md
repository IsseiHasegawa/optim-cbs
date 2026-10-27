# Optimizer Memory and the Benefit of Larger Batches

このディレクトリは Overleaf プロジェクトのルートです。現行原稿はルートの2本だけです。旧稿は削除せず `archive/` に移し、誤って Main document に選ばない構成にしました。

## 研究概要

この研究は、SOAPやKL-SOAPのような過去の勾配を記憶するオプティマイザーで、バッチサイズを大きくすると学習更新がどう改善するかを調べたものです。

主な発見は、バッチサイズの効果が現在の勾配ノイズだけでは決まらず、一次・二次モーメントの履歴によって生じる更新のばらつきと、平均更新方向のずれにも左右されることです。また、更新の長さを正規化すると、単なる大きさのノイズは除去できますが、更新の長さが方向の信頼性を表している場合は、かえって性能を悪化させることがあります。

これらを使って、大きなバッチが有効な範囲を低コストで予測する方法も提案しています。ただし、検証対象は固定したパラメータ上での1ステップの局所的な改善です。実際の大規模学習におけるクリティカルバッチサイズや、学習中に変化するSOAPの基底まで説明できたわけではありません。

## 現行原稿

- [英語原稿](paper_en.tex): ICLR 2027 書式の主原稿。
- [日本語解説](paper_ja_explained.tex): 英語稿の問い、理論、実験、限界を日本語で説明した文書。

取得済みの結果は固定パラメータでの局所検証です。学習基底による SOAP 対 KL-SOAP の差、実訓練 CBS、overtraining の優位性は未検証です。投稿前には、著者による内容確認と未実行の訓練実験が別途必要です。

## ディレクトリ構成

```text
.
├── paper_en.tex                  # 現行英語稿
├── paper_ja_explained.tex        # 現行日本語解説
├── paper_parts/                  # 英語稿の分割本文
├── figures/                      # 現行稿で使う図
├── experiments/                  # 再現用コードと保存済み結果
├── notes/                        # 理論・実験・監査メモ
├── research/                     # 研究計画・状態・実験ログ（v2 は research/v2/）
├── reviews/                      # 各パート・実験・スライドの独立レビューと修正応答
├── slides/                       # 日本語 Beamer 発表スライド（15分＋Q&A）
├── archive/
│   ├── displacement_law/         # 旧 main / submission 系
│   │   ├── sections/
│   │   └── figures/
│   └── research_drafts/          # 現行稿以前の統合ドラフト
└── output/pdf/                   # ローカル確認用PDF（Git管理外）
```

`archive/` は履歴参照用です。通常の執筆と Overleaf の Main document 選択では、ルートの現行2稿だけを使ってください。

## コンパイラ対応表

すべてプロジェクトルートからコンパイルします。参考文献処理は全稿とも BibTeX で、`latexmk` または Overleaf が自動実行します。

| 状態 | Main document | 用途 | Compiler | 参考文献 |
|---|---|---|---|---|
| 現行 | `paper_en.tex` | ICLR形式の英語主原稿 | **LuaLaTeX** | BibTeX |
| 現行 | `paper_ja_explained.tex` | 日本語解説 | **LuaLaTeX** | BibTeX |
| 現行 | `slides/talk_ja.tex` | 日本語発表スライド（Beamer） | **LuaLaTeX** | なし |
| 保管 | `archive/displacement_law/main.tex` | 分割構成の旧長稿 | **pdfLaTeX** | BibTeX |
| 保管 | `archive/displacement_law/submission.tex` | 旧英語投稿稿 | **pdfLaTeX** | BibTeX |
| 保管 | `archive/displacement_law/submissionJA.tex` | 旧日本語投稿稿 | **XeLaTeX** | BibTeX |
| 保管 | `archive/research_drafts/research_reframed.tex` | 初期の sign / spectral 中心稿 | **pdfLaTeX** | BibTeX |
| 保管 | `archive/research_drafts/research_soap_hyperball.tex` | SOAP / Hyperball 統合前稿 | **pdfLaTeX** | BibTeX |

`submissionJA.tex` だけは `xeCJK` を使うため XeLaTeX が必要です。現行日本語稿は `luatexja` と TeX Live 同梱の原ノ味フォントを使うため LuaLaTeX を選びます。ルートの `latexmkrc` はコンパイラを固定していません。文書ごとに必要なエンジンが異なるためです。

## Overleaf でのコンパイル

1. この `overleaf/` ディレクトリの内容をプロジェクトとして同期またはアップロードする。
2. **Menu / Settings → Main document** で上表のパスを選ぶ。
3. **Compiler** で同じ行のエンジンを選ぶ。現行稿はどちらも **LuaLaTeX**。
4. TeX Live は利用可能な新しい版を選び、**Recompile** を実行する。
5. 文書またはエンジンを切り替えた後に古い補助ファイル由来のエラーが出た場合は **Recompile from scratch** を実行する。

先頭の `% !TeX program` はローカルエディタ向けの補助指定です。Overleaf の Compiler 設定は自動では切り替わりません。

## ローカルビルド

TeX Live と `latexmk` がある環境では次のコマンドを使えます。

```bash
# 現行稿
latexmk -lualatex -interaction=nonstopmode -halt-on-error paper_en.tex
latexmk -lualatex -interaction=nonstopmode -halt-on-error paper_ja_explained.tex

# 保管稿
latexmk -pdf      -interaction=nonstopmode -halt-on-error archive/displacement_law/main.tex
latexmk -pdf      -interaction=nonstopmode -halt-on-error archive/displacement_law/submission.tex
latexmk -xelatex  -interaction=nonstopmode -halt-on-error archive/displacement_law/submissionJA.tex
latexmk -pdf      -interaction=nonstopmode -halt-on-error archive/research_drafts/research_reframed.tex
latexmk -pdf      -interaction=nonstopmode -halt-on-error archive/research_drafts/research_soap_hyperball.tex
```

生成される `.aux`、`.bbl`、`.blg`、`.log`、`.out`、`.toc`、`.fdb_latexmk`、`.fls`、`.synctex.gz`、本文 PDF は `.gitignore` の対象です。これらを Overleaf にアップロードする必要はありません。`figures/` と `archive/**/figures/` にある図版 PDF は原稿入力なので Git 管理します。

## v2（2026-10-02）

`paper_en.tex` は v2 に置き換わりました。題目は *Critical Batch Sizes of Stateful Non-Euclidean Optimizers* で、本文は `paper_parts/v2/`、数値検証と固定 checkpoint 実験は `experiments/v2/`、図は `figures/v2/` にあります。v1 原稿は `archive/paper_en_v1_2026-09-15.tex` に保管しています。現状と残課題は [research/v2/STATUS.md](research/v2/STATUS.md)、理論の設計書は [research/v2/THEORY_BLUEPRINT.md](research/v2/THEORY_BLUEPRINT.md)（既知の誤り4点は STATUS に記載）を参照してください。スライドはローカルでは `bash slides/build.sh`、Overleaf では Main document に `slides/talk_ja.tex` を選び LuaLaTeX でコンパイルします。

## 実験と背景資料

- [現在の位置づけ](RESEARCH_DIRECTION_SOAP.md)
- [GPU 実験指示書](GPU_EXPERIMENT_PROTOCOL_JA.md)
- [執筆設計](MANUSCRIPT_DESIGN_JA.md)
- [原稿レビュー・再生成記録](notes/manuscript_review_log.md)
- [SOAP/KL 理論](notes/soap_theory.md)
- [著者実装の実験手順](notes/soap_experiment.md)
- [一般曲率の理論](notes/general_curvature_theory.md)
- [Hyperball 理論と有限ステップ実験](notes/hyperball_theory_experiment.md)
- [関連文献・新規性監査](notes/positioning_soap_hyperball.md)

旧稿の位置づけと依存関係は [archive/README.md](archive/README.md) にまとめています。

参考: [Overleaf のコンパイラ設定](https://docs.overleaf.com/getting-started/recompiling-your-project/selecting-a-tex-live-version-and-latex-compiler)、[latexmkrc の役割](https://docs.overleaf.com/managing-projects-and-files/the-latexmkrc-file)。
