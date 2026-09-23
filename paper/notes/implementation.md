# 実装・再現メモ

論文本文に入れない実行手順と制約。2026-09-15。

## 新しい局所実験

`experiments/local_geometry_check.py` は NumPy/SciPy によるCPU実験。旧研究のCSVや作者の実optimizer実装には依存しない。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 experiments/local_geometry_check.py
MPLCONFIGDIR=/private/tmp/cbs-matplotlib XDG_CACHE_HOME=/private/tmp/cbs-font-cache python3 experiments/plot_local_geometry.py
```

出力は `experiments/results/local_geometry.json` と `archive/research_drafts/figures/local_geometry.png`。

- sign/spectral反転: seeds 17,29,43,71。各65,536 Monte Carlo replicate、B=1..16,24,32。
- uniform per-sample noiseの累積平均をbatchとし、手法間・batch間はcommon random numbersを使用。seed間は独立。
- 各条件で平均alignmentと平均二乗update normを推定して、一つの共通学習率の最適値を評価。各標本で別々の最適値を取って平均する実装ではない。
- spectral係数: G=diag(4,1,0.5)、同じGaussian noise energyをweak/strong skew pairへ置く。Gaussian sample meanの分布を直接 `Z/sqrt(B)` として生成し、B個の標本をmaterializeしない。
- 直接SVD計算に加えて1次元の数値積分を独立に計算。
- exact B=1の値との照合、およびSVDと積分の差の確認をスクリプト内で実施。
- 保存物にsource SHA256、Python/NumPy version、OS、seed、標本数、全条件の値、elapsedを記録。
- 図のerror barは4 Monte Carlo seedの標準偏差。95%CIでもtraining-seed uncertaintyでもない。
- 固定Pの二次問題は解析式の評価。Monte Carloによる実学習とは記述しない。
- 三つのGNS一致は構成からの解析結果であり、JSON中で三つを推定した値ではない。

最終runはmacOS arm64、約14.3 CPU秒。追加のGPU・クラウドジョブは実行していない。広い候補探索の後に都合のよい例だけを選んだ実験ではなく、証明から指定した構成を数値検証した。

## PDFビルド

TeX LiveのpdfLaTeXとBibTeXを使う。現在の `latexmkrc` はengineを固定しないため、コマンドでpdfLaTeXを明示する。

```sh
mkdir -p output/pdf
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf archive/research_drafts/research_reframed.tex
bibtex output/pdf/research_reframed
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf archive/research_drafts/research_reframed.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf archive/research_drafts/research_reframed.tex
```

`pdftoppm` でページ画像へ変換し、数式・図・表・参考文献を目視する。古い `references.bib` の未確認placeholderを新稿に持ち込まないため、新稿は確認済み文献を `references_reframed.bib` に分けている。

PDFは既存の `.gitignore` に従って未追跡。ソース・データ・図から再生成できる。

最終PDFは9ページ。未定義引用・参照、Overfull boxがないことをログで確認し、全ページをPNGへレンダリングして数式・図・表・参考文献の表示を確認した。画像化した作業ファイルは `tmp/pdfs/` にまとめ、Git対象から除外した。

## 旧資産の扱い

旧 `archive/displacement_law/figures/make_figures.py` は親リポジトリの `experiments/` を想定し、現在の配置でそのデータは存在しない。このパスを新実験に向けて書き換えると旧図の意味が変わるため、変更していない。

`archive/displacement_law/submission.tex` / `submissionJA.tex` / `main.tex` / `sections/` は保存し、現行原稿からは入力しない。旧理論の修正対象は `notes/theory_audit.md`、実験の解釈と再利用候補は `notes/experiment_plan.md` に記録した。

## GPU実験へ移る前に確定する情報

GPU機種・台数と利用環境、データ取得元とtokenizer、主モデルconfig、optimizerのcommitとparameter routing、token budgetとbatch範囲。機種はユーザーに質問済みで、未回答の場合は未定としている。「MION」は原稿と文脈からMuonとして作業したが、別手法を意図する場合は対象を修正する。

この情報が揃う前に1500 GPU時間の大規模runを投入しない。今回の依頼で行った計算はMacの局所検証に限る。
