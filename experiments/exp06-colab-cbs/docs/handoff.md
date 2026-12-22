# exp06-colab-cbs を別のAIで再開する

最初に [prompt.md](prompt.md) の本文を新しいAIへ送る。GitHubを読めない環境では、このディレクトリと親の [protocol.md](../protocol.md) をまとめて渡す。資料の共有権限を確認し、必要な論文は別途添付する。

## 現在地

研究題目は Critical Batch Sizes of Stateful Optimizers in Language-Model Training。目的は小規模GPTを用いてMuonHのFigure A〜Dを測定すること。2026-12-21時点で設計とレビューを経て、正式版への統合が承認された。保存障害後に復元したv0.9は照合中。ここでの作業は文書のみ。今回の実験結果はない。

- リポジトリは [optim-cbs](https://github.com/IsseiHasegawa/optim-cbs)、対象は feat/exp06-colab-cbs。文書追加前の基準は 16533d3ea3cfa5e6989ee1792124492feeffcf78。再開時の先頭コミットも記録する。
- [protocol.md](../protocol.md) は実行条件の統合先。[design.md](design.md) は旧 exp06-design.md の保存版。[decisions.md](decisions.md) は根拠と変更点。[review.md](review.md) は再査読用。旧資料の版番号で優先順位を決めない。
- 競合があれば両記載と出典を示す。実測値、承認記録、復元、今回の提案を分ける。v1.0承認後の実行条件はprotocol.mdに一本化する。

## メンターの要望の要約

8層・幅384、約33.5Mを目安に3〜4億tokens。短い試走でtokens/sとValidation込み時間を測る。A100で15〜30分は見込み。収まるGPUを利用可。Track 3 MuonWのフル再現は必要時に最大1本。まずMuonH β=.95。共通目標を固定し約6.6万〜52万tokensの4点、必要なら片側1点追加、境界周辺にSeed追加。軽ければLR約8候補。容量を見積もり重みを最低5点程度保存。倍率回帰は低優先。本人は重み共有なし52.87Mを選択。図の予想形状は検証結果の条件にしない。

## 再開に必要な資料

1. ICLR2027_CBS_EmergingOptimizers.pdf と ICLR2027_CBS_EmergingOptimizers (3).zip。論文① Theorem 3、Eq.(17)、証明、ZIPのLaTeX・実験・結果を照合。パスはプロトコル§12。
2. Adaptive Batch Sizes Using Non-Euclidean Gradient Noise Scales for Stochastic Sign and Spectral Descent.pdf。論文② Eq.(21)、Algorithm 1、実験条件を確認。
3. [Track 3の参照コード](https://github.com/IsseiHasegawa/optim-cbs/blob/16533d3ea3cfa5e6989ee1792124492feeffcf78/scripts/track3_cmp_h.py) と対象ブランチ最新版。参照モデルの値を小規模モデルへ無条件にコピーしない。
4. 入手できる場合はD1〜D8とレビュー回答の会話書き出し。原文がなければ検証可能な範囲を示し、不足分は新規提案としてまとめて本人に確認する。

## 最初の成果物

プロトコル§15とレビュー30項目の差分表を作る。目標設定用LRの選択、Dの評価独立性、数値条件、500 CUの実現性を優先する。Pilot前に固定すべき規則とPilot後に埋める値を区別する。まず読み取り専用で報告し、文書修正・実装・学習はそれぞれ本人の指示を待つ。
