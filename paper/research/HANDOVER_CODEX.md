# 引き継ぎコンテキスト（Claude Code → Codex）　2026-09-24 21:10 JST 時点

## 0. タスクの全体像
プロジェクト `~/hiroki/workspace/WIP/cbs_emerging_opt/` を ICLR 2027 / TMLR 向けに最強の論文へ育てる「自律研究ループ」の第1イテレーション（偵察・多役割批評・優先度付き計画・最優先実験基盤の実装）。
元の依頼の制約（必ず守る）:
- **sbatch / srun 等のクラスタ投入は絶対に行わない**（ユーザーが自分で `bash exp-submit.sh <suite>` を実行する）。ドライラン `--dry-run` で正確なコマンドを出す。
- 結果を捏造しない。既存結果 / notes からの推定 / 計画中 / ジョブ準備済み未実行 を明確に区別。数値主張を仮想結果で書き換えない。
- W&B を実験追跡に使う（entity `hasegawa01-allegheny-college`、user `hiroki11x`、DRAC 系は offline → login node で `wandb sync`）。
- 原稿の元状態を保全（済: overleaf に tag `pre-research-loop-2026-09-24`、両 repo に branch `research-loop`）。
- 維持すべきファイル: `research_plan.md`, `EXPERIMENT_STATUS.md`, `VENUE_ASSESSMENT.md`, `REVIEW_NOTES.md`, `exp-submit.sh`, `analysis/{fetch_wandb,summarize_runs,make_figures}.py`。
- git commit / push はユーザーが明示するまで行わない（現状: **一切コミットしていない**。作業ツリーに新規ファイルのみ）。

## 1. リポジトリ地図（詳細は `research/REPO_MAP.md` を読むこと）
- `overleaf/paper_en.tex`（+ `paper_parts/*.tex`）: 現行 ICLR 形式原稿「Optimizer Memory and the Benefit of Larger Batches」。LuaLaTeX + BibTeX。**原稿は未編集**。
- `overleaf/notes/*.md`, `GPU_EXPERIMENT_PROTOCOL_JA.md`（未実行 GPU 計画、H1/H2/H3、1500 GPUh 上限）, `RESEARCH_DIRECTION_SOAP.md`。
- `overleaf/experiments/*.py` + `results/*.json`: 既存の CPU 合成実験（2×2、固定基底）。`results/soap_sources.json` = pinned SOAP(a1e55353, MIT) / KL-SOAP(a02e6221, LICENSE 無し) の原文+SHA。
- `code/cluster_info.md`: アカウント。クラスタ慣習は sibling repo `~/hiroki/workspace/DONE/gns_muon/{mila_torchtitan,cbs_adaptive_bs}/slurm/` の実働スクリプトから抽出済（REPO_MAP.md の表）。
- `code/cbs_emerging_opt/`: 元は空 repo（`git@github.com:Pro-Place/cbs_emerging_opt.git`）。**今回ここに実験基盤を新規実装**（下記）。

## 2. 論文の科学的状態（私の理解）
- 主定理: 固定直交基底・固定重み・iid バッチ・座標ごと固定符号で 0 から離れた標本・K 回 EMA・ε=0 のもとで D(B)/D∞ = 1 − c_K/B + o(1/B)、c_K = C_K·tr(HAΣA)/q + M_K{…}、C_K=Σ_k(w1k−w2k)²（β1=β2 で消える分散項）、M_K=−1+3κ2−2κ12（符号不定の平均シフト項）。
- 証拠は全て 2×2 合成・固定基底・固定重み（author 実装ステップ、スカラー MC、有限 support 厳密和、球面 loss での正規化テスト）。**実 NN・学習基底・訓練は一切無い**。
- 全 notes が合意する最低条件: 実 learned Kronecker 基底の実モデル checkpoint で、中間 B の予測と介入を示すこと。
- 私が重要と考える未解決の科学的論点（批評エージェントにも検証させている）: 実 NN では回転座標の大半が |μ_i| ≲ σ_i/√B の**ノイズ支配領域**で定理の仮定を満たさない。信号支配座標が一段階進歩のどれだけを担うかを測る実験が、理論の実用的射程を決める（二領域の物語への再構成の可能性）。
- 最有力の実験候補（計画確定前の私見。ワークフロー結果で上書きされうる）:
  1. 実 checkpoint での state-rebuild（固定重み・実データ履歴 K 回）で B(1−R) を測り、joint-history 予測 vs population-denominator 予測 vs raw GNS を比較（H1）。
  2. 同じ履歴で β2 を掃引（β1=β2 の null を含む）し、history-variance share が C_K=Σ(w1−w2)² に従うか（frozen-denominator なら κ1 で β2 非依存）。両結果とも情報量あり。
  3. 基底介入: checkpoint 基底固定 vs B ごとに再推定 vs SOAP/KL-SOAP 基底の差（H2）。
  4. 共通 checkpoint からの短い分岐訓練（B 小/大、同 token 予算）で局所予測と実効率の対応（H3）。
  5. 正規化命題: 実 checkpoint で Cov(‖u‖, gᵀu/‖u‖) を測り normalize-only の paired 進歩と照合。
  - 33M モデル・OT=1（0.67B tokens）は H100 で ~40 分/run 見込み（未実測）。主比較 4 手法×5 B×3 seeds でも ~50 GPUh 程度。

## 3. 実装済み（`code/cbs_emerging_opt/`、全て CPU で動作確認済）
```
cbs_opt/config.py     dataclass 設定 + YAML + `--section.key=value` 上書き（typing.get_type_hints で別モジュールの nested config も解決）
cbs_opt/model.py      decoder LM: 8×384, 6 heads, SwiGLU 1024, param-free RMSNorm, RoPE, QK-norm, tied emb, GPT-2 vocab 50304 → 33.47M params（非埋め込み 14.16M）。block 内パラメータは全て行列。
cbs_opt/data.py       uint16 shard + manifest。WindowStream = seed 固定の window 順列。同 seed なら全 B で同じ token prefix（検証済）。DDP rank 分割一致（検証済）。independent_batches（probe 用）。
cbs_opt/optimizers/   pinned.py（third_party/pinned_optimizer_sources.json を SHA 検証して exec、KL の @torch.compile は除去）、muon.py（ユーザー自身の実装を移植、ns_dtype 切替）、signum.py、__init__.py（CompositeOptimizer: 行列→main、埋め込み→aux AdamW；token-fixed memory β^(tokens/ref)；optimizer_manifest）。6 手法 step + state_dict 往復 OK。
cbs_opt/train.py      1 global batch = 1 step（累積 + DDP no_sync）、bf16 autocast、warmup+cosine/wsd/constant、clip率記録、|Δw|、固定 token 間隔 eval、targets 初到達（右打ち切り null）、frac checkpoint（重み+全 optimizer state+RNG+data cursor+config+git）、resume、`--train.init_from` で分岐（親の消費 window をスキップし未使用データ継続、検証済）、summary.json/manifest.json/DONE、W&B offline 自動判定。
cbs_opt/wandb_utils.py cluster 判定（DRAC→offline）、run 名、tags。
cbs_opt/theory.py     κ_{j,K}, κ_{12,K}, C_K, M_K, c_K（joint/population/frozen/variance_only）、regime_split。論文保存値と 1e-12 で一致（K=96: 80.19·C=2.1280186、K=3: C=.00160632813, M=−.66733898192, c(H±)=∓.0105/.0107）。
cbs_opt/probe.py      **書き上げたが未完成・要デバッグ**（§4 参照）。
scripts/prepare_data.py  FineWeb-Edu sample-10BT（既定）/ C4 を tiktoken GPT-2 で uint16 shard 化、doc-hash split（dev/test/probe/train）、manifest。構文チェックのみ（実行はインターネット必要）。
scripts/expand_suite.py  suite YAML → runs.jsonl（grid × lookup × resources）。
exp-submit.sh            `bash exp-submit.sh <suite> [--cluster C] [--dry-run] [--limit N] [--max-parallel K]` → submissions/<suite>_<stamp>/{runs.jsonl, job.sbatch, submission.json}。`--dry-run` は sbatch コマンドと job script を印字のみ。rorqual でドライラン検証済。
configs/clusters.yaml    実働スクリプト由来の設定のみ（mila: partition long, gres gpu:l40s:N；narval/fir/rorqual: account def-bengioy, gres gpu:N / gpu:h100:N, cpus 16, mem 64G, log dir /scratch/...）。
slurm/env/{mila,narval,fir,rorqual}.sh  module/venv/HF cache/WANDB_MODE/CBS_DATA_DIR/CBS_RUNS_DIR。venv は CBS_VENV で上書き可。
slurm/job_array.sbatch.template, slurm/sync_wandb.sh
configs/model/base_33m.yaml, configs/suites/{_train_defaults,_probe_defaults,pilot,smoke_cpu}.yaml
analysis/fetch_wandb.py（W&B API or ローカル run dir 取込 → results/wandb_cache/*.json）, analysis/summarize_runs.py（seed 集約、打ち切り、S(B)=S∞(1+Bcrit/B) fit + bootstrap、異常検出 → results/current_results.{json,md}）。**analysis/make_figures.py は未作成**。
tests/make_toy_data.py, tests/test_smoke.py（`python3 -m pytest -q tests` → 9 passed）
README.md, requirements.txt, .gitignore, third_party/pinned_optimizer_sources.json
```
ローカル検証コマンド: `cd code/cbs_emerging_opt && python3 tests/make_toy_data.py data/toy && WANDB_MODE=disabled python3 -m cbs_opt.train --config configs/suites/smoke_cpu.yaml && python3 -m pytest -q tests && bash exp-submit.sh pilot --cluster rorqual --dry-run`
（ローカルは /usr/bin/python3 = 3.9.6、torch 2.8.0、numpy 2.0.2、wandb 0.25.0、pyyaml あり。tiktoken 無し。`uv` あり。）

## 4. 作業中断点 — `cbs_opt/probe.py`（最優先で直す箇所）
設計: 固定重み w0・固定 eval set で、条件別に独立 current batch から applied update u_B（nominal lr=1、group LR 比保持、wd=0）を取り、共通 η での真の loss 減少 Δ(η;B)=E[L(w0)−L(w0−ηu)] を η グリッド + 放物線補正で最大化（選択半分/評価半分に分割）。条件: `clone`（checkpoint state 固定、current B のみ変化）、`rebuild_native`（moments と基底統計を 0 から K 回の実履歴で再構築、refresh は author スケジュール）、`rebuild_basis_fixed`（Q/GG 保持・refresh 停止、m/v のみ再構築 = 定理の介入）、`reference`（ĝ による無雑音履歴 anchor D0）。付随統計: alignment gᵀE u、energy、between/within-history variance（history_share）、‖u‖ と gᵀu/‖u‖ の共分散（Prop.1 判定）、panel 層の回転基底 μ̂・Σ̂・regime split・c_K 各モデル予測（H=I proxy）、raw GNS、split-half ‖g‖²。
**既知バグ**（最初の CPU スモークで停止）: `update_statistics()` 内で `tensor.std(ddof=1)` を使用しているが torch は `ddof` 非対応 → `std(unbiased=True)`（または `correction=1`）に置換（同関数内の他の `.std(ddof=1)` も全て）。修正後に未検証: rebuild 条件のループ、`zero_moments`（SOAP/KL state の key 名 `exp_avg`/`exp_avg_sq`/`GG`/`Q`/`eigen_sqrt_inv`/`step`/`precondition_frequency` を前提）、`panel_statistics`/`rotate`、W&B ログ、`set_betas`（Muon/Signum の momentum を β1 で上書きする挙動が意図通りか要確認）。
スモーク実行コマンド:
```
CK=$(ls runs/smoke/soap_B8*/ckpt_step0000020_frac1.00.pt | head -1)
WANDB_MODE=disabled python3 -m cbs_opt.probe --config configs/suites/_probe_defaults.yaml --data.data_dir=data/toy --wandb.enable=false \
  --probe.checkpoint="$CK" --probe.batch_grid='[4,16]' --probe.history_length=6 --probe.n_histories=3 --probe.n_current=2 \
  --probe.eval_sequences=8 --probe.ref_batch=64 --probe.micro_batch=8 --probe.eta_grid_points=5 --probe.panel_microbatches=8 \
  --probe.panel_layers='[blocks.1.attn.wq.weight, blocks.1.mlp.w2.weight]'
```
設計上の未決事項: 大 B_hist の再構築コスト（n_hist×K×B_hist 系列の fwd+bwd）。K=48, n_hist=8, B_hist∈{16,64,256} なら checkpoint×手法あたり ~15–20 分/H100 見込み。β2 掃引は panel 層の回転勾配履歴を保存して事後計算する方が安い（未実装）。author step との一致検証（自前の対角更新再実装 → denominator-fixed / joint-vs-independent 介入に必要）も未実装。

## 5. バックグラウンドで実行中の批評ワークフロー（結果はまだ未着）
Workflow run `wf_e4357f2d-2fa`（6 役割 A–F の並列批評 → G 統合 → P0/P1 争点と上位実験の 3 レンズ敵対検証 → research_plan / REVIEW_NOTES / VENUE_ASSESSMENT の 3 文書生成）。
- transcript dir: `~/.claude/projects/-Users-naganumafam111-hiroki-workspace-WIP-cbs-emerging-opt/59a934f1-971a-463d-b63e-4676f7c70a38/subagents/workflows/wf_e4357f2d-2fa/`
- `journal.jsonl` に各エージェントの実際の返り値（structured JSON）が記録される。21:10 時点で Critique 6 体が実行中、完了ゼロ。
- スクリプト: `~/.claude/projects/-Users-naganumafam111-hiroki-workspace-WIP-cbs-emerging-opt-code-cbs-emerging-opt/59a934f1-971a-463d-b63e-4676f7c70a38/workflows/scripts/paper-critique-and-plan-wf_e4357f2d-2fa.js`
- 完了したら `docs.research_plan / review_notes / venue_assessment` の markdown を `research/research_plan.md`, `research/REVIEW_NOTES.md`, `research/VENUE_ASSESSMENT.md` として保存する予定だった（未保存）。Codex 側で待てない場合は、journal.jsonl の各 `result` を読んで自分で統合するか、批評を改めて実施。

## 6. 未着手（優先順）
1. probe.py のバグ修正・スモーク通過・author step 一致検証。
2. `research/research_plan.md`（P0–P3、全実験の完全スペック、上位 3–5 実験、実行順）、`research/EXPERIMENT_STATUS.md`（Experiment ID / 問い / 優先度 / 実装状態 / 投入コマンド / W&B group / 状態 / 結果 / 解釈 / 論文アクション）、`VENUE_ASSESSMENT.md`（注: リポジトリ内に "CPAR" の言及は無い。ICLR 2027 と TMLR のみ）、`REVIEW_NOTES.md`。
3. suites: `pretrain_ot1`（4 手法×5 B×3 seeds、LR lookup は pilot 後に埋める）、`lr_tune`、`probe_*`（checkpoint パスを lookup で）、`branch`、`memory_ablation`（β2 掃引 / token-fixed）。pilot は既存（12 runs, 1 GPU, 1.5h）。
4. `analysis/make_figures.py`（R(B) 曲線 vs 各モデル予測、β2 掃引の history_share vs C_K、regime split、正規化判定、訓練 CBS fit）。
5. 原稿改訂は計画確定後（現時点で paper_en.tex は無変更）。
6. クラスタ側で要確認: 各 venv に torch/pyyaml/wandb があるか、tiktoken/datasets（データ準備のみ）、`$CBS_DATA_DIR` へのシャード配置、KL-Methods のライセンス無し（公開再配布不可）。

## 7. 参照
- `research/REPO_MAP.md`（リポジトリ地図・クラスタ慣習・論文要約）
- `code/cbs_emerging_opt/README.md`（使い方・規約）
- `overleaf/GPU_EXPERIMENT_PROTOCOL_JA.md`（実験プロトコルの原典）
