# 原稿作成とレビュー記録

2026-09-15。論文本文には含めない。設計は本文の執筆前に `MANUSCRIPT_DESIGN_JA.md` へ固定した。

## 独立設計と担当

論旨担当、理論担当、実証担当が独立に設計票を提出し、主RQ、joint-history理論、正規化の位置づけ、一般曲率の最小追加検証、GPU未実行部分の分離を合意した。論旨担当は日本語解説、理論担当は証明と追加Mac実験、実証担当はGPU指示書、主担当は英文と統合・組版を担当した。

強い主張に見せるためのタイトルや未実行の肯定結果は使わない。一方、英語本文は作業監査ノートのように『新規性ではない』『今後必要』を繰り返さず、仮定・related work・discussionに境界を明示して結果を論証する。

## 追加実験の採用理由

既存のpositive-amplitude実験では、相対進歩のmean-shift寄与が消える。従って一般曲率でその寄与の正負を検証する実験だけを追加した。条件は結果を見る前に固定し、同じsignal・noise・historyで曲率のcross termだけ変更。K=3の全binomial support計算を実行し、60桁Decimal別実装と照合した。詳細は `notes/general_curvature_theory.md`。learned basisやtraining CBSの実験には数えない。

## テンプレートと規定

公式ICLRリポジトリ `ICLR/Master-Template` のcommit `46ed6f4c6cef5b175dde23639e77d44c3463b230` から、2027のsty/bstを取得した。内容は変更していない。

- sty SHA256: `797deef41724e93761426ac0cbcca46279a91cc650dd1f0ce76a4f08d2098ea6`
- bst SHA256: `2d67552db7ed38ccfccb5957b52f95656e25c249724761d3cf5f7922ad1844c5`
- [ICLR 2027 Author Guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines)：初回本文9ページ、referencesとappendixは別、AI利用節は必須。
- [AI Policy for Authors](https://iclr.cc/Conferences/2027/AIPolicyForAuthors)：理論・実験設計・実装・解釈・翻訳等への利用を開示。

`paper_en.tex` の `cbsdrafttrue` は、未投稿の作業原稿をunder reviewと表示しないための文言だけの切替。公式ファイルや本文の余白・font sizeを変更してページ数を詰めていない。実際に投稿するときのみ、人間の検証と投稿準備後にfalseへ変更する。日本語版は投稿用ではなく読解用である。

## 未実施の人間レビューについて

複数AI担当の相互点検は、人間の独立査読・著者検証を代替しない。AI利用開示に、実施していない著者による検証が完了したと記載しない。実際の投稿判断、研究内容と出典の検証、コード配布権限の確認は人間著者に残る。

## 再生成

```sh
lualatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf paper_en.tex
bibtex output/pdf/paper_en
lualatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf paper_en.tex
lualatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf paper_en.tex
lualatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf paper_ja_explained.tex
bibtex output/pdf/paper_ja_explained
lualatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf paper_ja_explained.tex
lualatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf paper_ja_explained.tex
```

Overleaf対応時に `latexmkrc` のXeLaTeX固定指定を外し、現在の二原稿はLuaLaTeXに統一した。上記は更新後の再生成コマンドである。外部へ投稿・push・GPUジョブ投入はしていない。

このMacのBasicTeXでは標準Helvetica/Courierの一部が未導入だったため、公式CTANの `helvetic.tar.xz` と `courier.tar.xz` を取得し、`tmp/texmf/` に展開した。公式ICLR styleを改変して代替fontへ置き換えていない。このローカル英語ビルドでは、上記の英語用 `lualatex` の前に `env TEXMFHOME="$PWD/tmp/texmf"` を付ける。完全なTeX Live/Overleafでは通常この一時設定は不要で、`tmp/texmf/` のアップロードも不要である。LuaLaTeXのfont cacheへのアクセスがsandboxで拒否される場合は許可を求める。

## 最終査読による修正

- 論旨担当：日英の主張を照合。current-batch導出の付録間重複を削減した。
- 実証担当：新実験を別計算で再現し、B=1/2/4/16の相対進歩の最大差は4.44×10⁻¹⁶。主要本文値も保存JSONと照合した。振幅定理はactive diagonal座標への適用であることを日英に明記した。
- 理論担当：一般Hの定理・証明の符号を再点検。Cov(u)の係数と実際の共分散を区別する表示へ修正した。正規化命題は強い負相関も許す片側条件なので、「無相関でないと有利にならない」と読める記述を削除した。
- confidence分布の状態対照：m=gでも正規化はわずかに不利（B1の比率 .99454 対 .98769）。従って、状態が効果の符号を逆転させたとの解釈を撤回し、効果量とfirst crossingの変化に限定した。
- 二次モデルの正規化命題と、sphere上の真の有限step実験の射程をabstractでも区別した。

数学の整合性点検は新規性や採択の保証ではない。未取得のlearned-basis / training結果は本文の肯定的主張へ加えていない。

## 初回原稿のビルドと表示確認

- 英語：pdfLaTeX + BibTeX、全12ページ。IntroductionからDiscussionまでは7ページ内。公式sty/bstと本文の寸法は変更していない。
- 日本語：LuaLaTeX + BibTeX、全12ページ。参考文献のみ小さめの字を使い、主RQの引用ブロックを改ページで分断しないようにした。
- 両PDFの全ページを110 dpiでPNG化して目視。最終修正後は変更ページを再確認し、それ以外は既確認PNGとのバイト一致を確認した。図・表・数式・参照に欠落、重なり、はみ出しはない。
- 最終ログに未解決引用・未解決参照・overfull boxはない。英文の参考文献に軽微なunderfull警告2件、日本語の小さい参考文献に4.5ptから5ptへの数式font代替警告がある。いずれも表示確認で文字欠落はない。
- 一般曲率スクリプトを主担当から再実行し、全assert、全support確率検査、Decimal照合を通過。主要係数と本文値は変わらなかった。
- 当時の `git diff --check` を通過。旧 `main.tex` / `submission.tex` / `submissionJA.tex` / `sections/` の本文は変更しなかった。これらは後に内容を保ったまま `archive/displacement_law/` へ移動した。

最終PDFは `output/pdf/paper_en.pdf` と `output/pdf/paper_ja_explained.pdf`。作業用PNG・フォントは `tmp/` 配下に置き、Git対象から除外している。人間による確認・GPU実験・投稿は未実行である。

## Overleaf向けLuaLaTeX対応

ユーザーの指定により、現在の二原稿の推奨engineをLuaLaTeXに統一した。

- `latexmkrc` の `$pdf_mode=5` を外し、Overleaf側で選択するcompilerを妨げない設定にした。Perl構文検査を通過。
- 英語は公式Timesを維持し、`fontenc` のT1指定を追加。LuaLaTeX既定のTU encodingによる太字・斜体の代替を解消した。公式sty/bstは変更していない。
- 日本語は `luatexja-preset` の `haranoaji,nfssonly` を指定し、TeX Live同梱フォントで元の組版を保つ。
- 両方をLuaLaTeX + BibTeX + LuaLaTeX 2回で再生成。各12ページで、未解決引用・参照・overfullはない。日本語のサイズ調整通知と小さい数式fontの0.5pt代替、英語参考文献のunderfullは表示上の欠落を生じない。
- 英語は全12ページの再renderを目視確認。日本語は全12ページを110 dpiで再renderし、前回目視確認済み画像とのバイト一致を確認した。全fontのPDF埋込みも確認。
- `README.md` にOverleafの設定手順とアップロード対象を記載。原稿の研究内容は変更していない。Overleafサーバー上では実行しておらず、ここでの検証はローカルTeX Live 2026によるもの。
