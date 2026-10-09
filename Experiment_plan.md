# Experiment_plan.md — SOAP/KL-SOAP の batch 応答を実訓練で検証する実験計画

## 0. 文書の状態

- 版：v0.2（第1段：0〜3章と実験0〜2）。2026-10-09 作成、同日改訂。
- 作成者：長谷川（実行・判断）、Claude（下書き・解析補助）。
- 根拠文書：`paper/GPU_EXPERIMENT_PROTOCOL_JA.md`（以下「指示書」、2026-09-15）、`paper/MANUSCRIPT_DESIGN_JA.md`（設計書）、原稿の日本語解説（PDF）、10/8〜10/9 の決定記録（`claude/decisions_2026-10-09_experiment_plan.md`）。
- 用途：この文書だけを見て、何を実装し、どの設定で何を走らせ、何が出たら合格・停止・改訂かが分かるようにする。Mac の Claude Code は会話の文脈を持たないので、実装の指示はこの文書と `CLAUDE.md` から出す。
- ラベルの意味（文中のすべての設定値に付ける）：
  - 【決定】決定済み。変更には改訂記録が必要。
  - 【pilotで確定】実験2（pilot）の実測で値を決める。開始案を併記する。
  - 【提案】Claude の提案。承認されるまで仮。
  - 【未確認】確かめていない事実・推測。
  - 【参考値】旧版のコード・設定で測った値。合格判定には使わない。
- 改訂の規則：設定・基準・順序を変えるときは、この節の改訂履歴に「日付・変更点・理由・影響する実験」を1行ずつ追記し、`protocol_revision`（git commit）を台帳に記録する。結果を見た後の変更は、必ず「結果を見た後の変更」と明記し、確認用 seed の結果には適用しない。

### 0.1 改訂履歴
- 2026-10-09 v0.1：初版（第1段）。
- 2026-10-09 v0.2：§6.3 の「上端を下げる」閾値（総 step 数 ≥ 300）、warmup の規則（max(2% tokens, 50 step)）、P4 を 4 点に、G1 で補助端点を事前登録、を追加。影響：2.5、P3、P4、G1。

### 0.2 指示書（9/15）からの変更一覧
| 項目 | 指示書 | 本計画 | 理由 |
|---|---|---|---|
| 仮説の構造 | H1〜H3 | RQ1〜RQ5 と H1, H2a/H2b, H3a/H3b, H4, H5 の二層 | 問いと仮説の範囲のずれを明示（10/9） |
| H2 | SOAP/KL 差に限定 | H2a（基底の効果）＋H2b（SOAP/KL 差） | 基底は効くが差は立たない結果でも RQ2 に答える |
| H3 | 短い分岐＋training CBS を一体 | H3a（分岐）＋H3b（training CBS） | 証拠の種類が違う |
| 記憶の扱い | native／matched／token-fixed の3種（範囲未定） | native 全条件＋matched（AdamW–SOAP 比較）＋token-fixed（RQ5、SOAP/KL、1×） | 10/9 の決定 |
| 対照 optimizer | Signum 等を slice に置く | sign・Signum の更新を RQ1 の局所対照に加える。訓練 run はしない | 10/9 の決定 |
| Hyperball | 一方を起点 | SOAP を起点に固定 | 原稿 §5 の人工例が SOAP |
| 予算の単位 | 1500 GPUh | SU 建て（上限 2,457 SU、H100 = 2 SU/GPU時間） | 実際の課金単位 |
| LR schedule | 形は未指定（tokens 基準） | WSD（warmup→一定→末尾20%線形減衰、tokens 基準） | Q-B（10/9） |
| Parameter routing | 方法ごとに記録 | 4手法とも embedding と norm gain を補助 AdamW で更新 | KL-SOAP に次元上限がない。routing を全手法で統一（Q-C） |
| Gradient clipping | 「clipping を含む実訓練比較」 | clipping なし。grad norm を記録 | batch 依存の発火が S(B) を歪める（Q-D） |
| 実行順 | 確認用 seed → checkpoint 実験 | development seed の checkpoint で checkpoint 実験を先に始め、確認用 seed の1つで繰り返す | 論文の中心を遅れから守る（10/9） |
| 実験期限 | ― | 未定（pilot 後に逆算） | 10/9 |
| AI 利用開示 | ICLR 2027 規定 | CPAL 2027 規定に差し替え（内容【未確認】） | 投稿先変更 |

## 1. RQ と仮説

### 1.1 中心 RQ【決定】
実際に訓練された Transformer の SOAP/KL-SOAP において、batch 拡大への局所応答は、(i) m/v の joint 履歴理論でどこまで予測でき、(ii) 学習される基底は応答をどう変えるか。そして局所応答は、同一 checkpoint からの短い訓練分岐の loss 変化、および共通 target への steps-to-target と整合するか。

### 1.2 RQ・仮説・反証条件【決定】
| RQ | 仮説（事前登録） | 必要な観測（実験） | 反証・主張を狭める条件 |
|---|---|---|---|
| RQ1：checkpoint における batch 拡大への局所応答を、一次モーメント m と二次モーメント v の履歴共有を考慮した理論（joint 履歴理論）はどこまで予測できるか | H1：joint 履歴理論は、v を平均値に固定する説明（母集団 v 近似・分母固定）や単純な update variance より局所曲線をよく予測する | 実験5（§9A state 固定、§9B state 再構築、§10 moment 介入、§12.1 predictor 比較） | ①共分散だけを変える介入で予測方向へ動かない。②update variance か一定比 baseline で同程度に説明できる。③被覆率が低い場合は主張をその座標集合に限定 |
| RQ2：学習される基底は局所応答に影響するか | H2a（主）：記憶と勾配履歴を同一に保ち基底だけ変えると応答が変わり、null 対照で説明できない。H2b（強、H2a 支持時のみ）：その変化が SOAP/KL-SOAP の batch 差を生む | 実験6（§10 basis 介入＋null 対照） | H2a：差が列順・符号・数値精度・momentum で説明される、または再現しない。H2b：基底をそろえても差が残る |
| RQ3a：局所予測は短い分岐の loss 変化と整合するか | H3a：事前保存した予測（符号と順番）が分岐（+5% tokens）の loss 変化と一致 | 実験7（§9C） | 符号が系統的に食い違う |
| RQ3b：局所量は training CBS を部分的に予測するか | H3b：局所量（c_K、B90、D∞）が共通 target への steps-to-target と Bcrit の変化を部分的に予測する | 実験4（主比較、§2.2・§12.2） | 局所量は動くが実 loss や steps-to-target は動かない。局所 B90 と Bcrit を同一視しない |
| RQ4：更新長の正規化（Hyperball）が得・損になる条件（命題1）は実訓練 checkpoint でも成り立つか | H4：命題1の判定量 Cov(T,Ag) − E[Ag](√E[T²] − E[T]) の符号が、正規化した更新と元の更新の paired 比較の得・損の符号を予測する | 実験8（§11、SOAP 起点） | 符号が一致しない。normalize-only と retraction の効果を分離できない場合は主張を原稿 §5 に限定 |
| RQ5：記憶の長さを token 単位で固定（token-fixed）すると、SOAP 系の batch 応答と training CBS は変わるか | H5：token-fixed の training CBS は native と異なる | 実験3（調整）、実験4b | 差が seed 間のばらつきの範囲に収まる |

### 1.3 付随報告（仮説なし）
- RQ1 の必須報告：被覆率（定理1の仮定＝固定符号・零から離れる、を満たす座標の割合）、damping 感度。
- c_K < 0（R(B) > 1）の観察：§12.1 の符号評価の中で探索的に報告。確証的主張はせず、結果を見た後に仮説へ昇格しない。
- 局所対照：stateless sign と Signum の更新を同じ checkpoint・同じ勾配標本で計算し、batch 応答を SOAP 系と並べて報告（RQ1 の中の対照。新しい RQ にしない）。

### 1.4 スコープ外（本文に明記）
局所 B90 と training knee の普遍的同一性、overtraining 一般の法則（OT 1×/8× は変調条件）、SOAP vs KL-SOAP の全モデルでの優劣、Hyperball 一般の評価、規模による法則（第二規模は再現確認のみ）。固定基底の RQ1 の結果は Adam 型更新一般に当てはまることを隠さない（設計書 D2）。

## 2. 共通設定

### 2.1 モデル【決定】
- `soapcbs`（train.py 由来）の decoder-only Transformer：8 blocks、d_model 384、6 heads、SwiGLU d_ff 1024、RMSNorm（eps 1e-6）、RoPE、bias なし、input/output embedding 共有、dropout 0、系列長 L = 1024。
- 実測 P = 33,460,992（embedding 19,298,688 = 58%、本体 14,162,304）。20P の定義は embedding を含む P を使う（論文に明記）。
- パラメータ名：`embed.weight`（50257×384）、`blocks.{i}.qkv.weight`（1152×384）、`blocks.{i}.proj.weight`（384×384）、`blocks.{i}.w1.weight`・`w3.weight`（1024×384）、`blocks.{i}.w2.weight`（384×1024）、`blocks.{i}.norm1.weight`・`norm2.weight`、`norm.weight`。

### 2.2 データ【決定】
- FineWeb-Edu `sample-10BT`、revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`、tokenizer GPT-2（tiktoken 0.14.0、語彙 50,257、各文書末に EOT 50256）。`$PROJECT/data/fineweb_edu_gpt2/{train,dev,test}.bin` と `manifest.json`。
- 分割：文書 id の md5 % 100 で bucket 0 → dev、1 → test、他 → train。dev/test は目標 1,200 万 tokens に達した時点で受付を止めるため、データの流れの最初の約 120 万文書から取られている（論文の実験設定に明記）。
- 実測：train 5,500,000,114 tokens（5,370,876 文書）、dev 12,000,727（11,741 文書）、test 12,012,214（11,404 文書）。train.bin sha256 `124c623a…`、dev.bin `63dcdb4f…`（確認3で manifest と一致）。
- 読み方：固定長 1024 の系列を seed で並べ替えて順に消費（`TokenStream`、in-memory）。同じ seed なら全手法・全 batch が同じ token 列を見る。周回しない。
- test は探索・target 選択に使わない。最終の汎化確認のみ。

### 2.3 Horizon【決定】
- OT = T/(20P)。1× = 669,219,840 tokens、8× = 5,353,758,720 tokens（train の 97.3%。余裕 2.7%。データを作り直す場合は 8× が足りなくなる）。
- 1× と 8× は独立の run（独立の LR schedule、独立の調整）。peak LR と全設定が同一なら一定区間の prefix を共有してよいが、台帳は1回だけ計上する（指示書 §4.3）。

### 2.4 Optimizer と parameter routing【決定】
- 主比較の4手法：AdamW（torch）、Muon（KellerJordan/Muon @ f98f1ca、MIT）、SOAP（nikhilvyas/SOAP @ a1e5535、MIT、`third_party/soap.py`、sha256 照合）、KL-SOAP（yorkerlin/KL-Methods @ a02e622 の `optim/kl_opt.py`、クラス `KLOpt`、`using_klsoap=True`。LICENSE なし。メンターの許可で使用。再配布せず、論文にコードを添付しない）。
- routing（4手法共通）：`blocks.*` の 2 次元行列（qkv, proj, w1, w3, w2）を各手法で更新。`embed.weight` と全 norm gain（1 次元）は補助 AdamW で更新。
- 補助 AdamW の設定【提案】：betas (0.9, 0.95)、eps 1e-8。LR は AdamW・SOAP・KL-SOAP では本体と同じ LR、Muon では同じ batch・horizon で調整済みの AdamW の LR を流用。weight decay は embedding に本体と同じ値、norm gain に 0。
- weight decay（開始値、§7 で記憶候補と一緒に扱う）：AdamW 0.1、Muon 0.01、SOAP 0.01、KL-SOAP 0.01（各 upstream 既定）【pilotで確定】。
- β（開始値）：AdamW (0.9, 0.95)、SOAP (0.95, 0.95)、KL-SOAP (0.9, 0.98)（コードの既定。docstring は (0.95, 0.95)）、Muon momentum 0.95【pilotで確定】。`shampoo_beta` は SOAP・KL-SOAP とも既定 −1（= β2 に連動）なので、常に明示的に指定し記録する。
- 数値精度：モデルの forward/backward は bf16 autocast＋`torch.compile`。optimizer state の計算は SOAP・KL-SOAP とも FP32（KL-SOAP は `cast_dtype=torch.float32`）。QR/固有分解は FP32。局所 probe は FP32・決定的設定で照合する。
- gradient clipping：なし。grad norm を毎 step 記録。発散（NaN/Inf）は `diverged` として記録し、事後に clipping を足さない。

### 2.5 LR schedule（WSD、tokens 基準）【決定、数値は pilot で確定】
- 形：warmup（線形 0→peak）→ 一定（peak）→ 減衰（線形 peak→0）。すべて消費 tokens で定義し、batch に依存しない。
- warmup【決定（10/9）】：max(horizon の 2% の tokens, 50 step)。資料に規定がないので本計画で定める。tokens 基準を保ちつつ、大 batch で warmup が数 step に消えるのを防ぐ。P4 で B=2048・4096 の安定性を確認し、不安定なら改訂として記録する。
- 減衰【提案・pilotで確定】：horizon の末尾 20%。
- grid の上端【決定（10/9）、指示書 §6.3 の閾値】：各 horizon の grid の上端は「総 step 数 ≥ 300」を満たす最大の候補（2 のべき）。1×（669M tokens）では 2048（327 step）、4096（163 step）は外す。8×（5.35B tokens）では 4096（1,307 step）、8192（653）、16384（327）が条件を満たす。
- grid の形【決定、指示書 §6】：原則 5 点。1× と 8× で knee の位置が違えば、共通の中心 3 点（開始案 64, 256, 1024）＋horizon ごとの補助端点（1×：16 と 2048。8×：G1 で事前登録）とし、全点・費用を残す。
- 主 target（§6.4）は「全手法・全 batch が一定区間内で到達する」ことを条件に選ぶ。減衰区間でしか到達しない batch がある場合は、その cell を `reached_in_decay` と記録し、S(B) fit から除く理由を事前に固定する。
- 短い screen（§7.2）は一定区間だけの短い run で行い、full-horizon 確認とは別の実験として扱う。

### 2.6 seed【決定】
- development seed 101（調整・target 選択・checkpoint 実験の第一段）。確認用 seed 211, 307, 419。
- seed は初期重みと文書順の両方を決める。
- 確認用を 5（+523, 631）に増やす基準【決定】：pilot で、target 到達 step の seed 間標準偏差が、隣り合う batch 点の到達 step の差の半分を超える。判断は実験2の終了時に記録する。

### 2.7 評価【pilotで確定】
- 間隔：tokens 基準で horizon/200（指示書 §12.2）。step も同時記録。
- 評価集合：現状は dev.bin の先頭 256 系列（約 2% の文書）。実験2で、(a) 256 系列、(b) 2,048 系列、(c) dev 全体から固定の無作為部分集合（文書単位）を比べ、評価の標準誤差と費用（9/25 参考値：1.34 ms/系列、非 compile）から決める。開始案は (c) で 2,048 系列。
- 評価は compile なしのモデルで行う現状を維持するか、compile した評価関数を使うかを実験2で決める（peak memory は最終評価の fp32 logits が原因という仮説【未確認】）。

### 2.8 checkpoint【決定】
- 保存時点：各 horizon の 25%・50%・90% tokens。加えて減衰開始点（80%）【提案】。
- 内容：重み、optimizer state（m, v, Gram/KL factor, Q, step）、LR scheduler の状態、`tokens_seen`、data cursor、RNG（python, numpy, torch, cuda）、args、git commit。
- 大きさ参考値：AdamW 0.40 GB、SOAP 0.75 GB、Muon 0.35 GB（9/25、旧 routing）。KL-SOAP【未確認】。保存先 `$PROJECT/checkpoints/<run_id>/`。
- 分岐（§9C）と probe は `--resume` で親 checkpoint を読む。親を共有する分岐を独立 seed と数えない。

### 2.9 台帳（SU 建て）【決定】
- `$PROJECT/ledger/runs.jsonl`。1 run 1 record。既存の項目（指示書 §13.2 の schema＋`slurm_job_id`, `host`, `su_per_gpu_hour`, `actual_su`）を維持し、次を追加：`experiment`（exp00〜exp10）、`memory_treatment`（native / matched / token_fixed）、`routing_version`、`schedule_hash` に warmup・decay の tokens を含める、`parent_run_id`、`curvature_kind`（probe のみ）。
- 上限：2,457 SU（2026-10-09 時点の残量。他者と共有しない割当）。投入前に `消費済み＋実行中の上限＋投入予定の上限＋予備（360 SU）≤ 2,457` を確認する。超えそうなら教授に追加を依頼する（10/9 の確認：追加可能）。
- 毎日の終わりか段階の区切りで、台帳と Slurm ログの控えを W&B artifact（`run-ledger:vN`）に保存する（9/25 の運用）。

### 2.10 W&B の命名【提案】
- entity `hasegawa01-allegheny-college`、project `soap-cbs`。
- group：`exp{NN}-{短い名前}-r{改訂番号}`（例 `exp02-pilot-correctness-r1`）。run 名：`{group}_{method}_B{batch}_ot{ot}_s{seed}`（probe は `_ckpt{pct}_{probe種別}` を付ける）。`job_type` に台帳の role。
- 集計 run：各実験の終わりに `exp{NN}-summary` を1つ作り、判定・費用・決定を記録する（9/25 の `pilot-a1-6.2-summary` と同じ）。

### 2.11 最小ログ（指示書 §14）
step、累積 tokens、train loss、val loss、LR、grad norm、applied-update norm、moment norm、basis refresh 時刻、step 時間、GPU 時間、SU。probe では sample ID、history ID、reference 種別、curve、absolute 進歩、推定誤差、予測不能理由。

### 2.12 環境
- Bridges-2：`$PROJECT=/ocean/projects/cis260285p/ihasegaw`、Python `$PROJECT/envs/soap/bin/python`、リポジトリ `~/soap-cbs`（main を pull。ジョブ実行中は pull しない）。GPU-shared、`--gpus=h100-80:1`、`--time` 必須（省略時 1 時間で打ち切り、上限 48 時間）。
- Mac：編集・テスト・解析（`~/venvs/soap-analysis`）。commit → push → Bridges-2 で pull。
- 課金：H100 2 SU/GPU時間。SU は `sacct` の elapsed × 2 で追跡（`projects` の表示は遅れる）。

## 3. 実験の順番と依存関係

| 順 | 実験 | 対応 RQ | 前提 | 並行できる相手 |
|---|---|---|---|---|
| 0 | 準備（実装） | 全部 | ― | 1 |
| 1 | 近重複の監査（Mac） | ― | データ | 0 |
| 2 | pilot | 全部 | 0 の 0-1〜0-8（P1・P2）、0-9（P2b） | 1 |
| 3 | LR・記憶の調整（development seed、checkpoint 保存を含む） | RQ3b, RQ5 | 2 の判定 G1 | ― |
| 4 | 主比較（確認用 seed、1×/8×）→ S(B) fit | RQ3b | 3 | 5〜7 |
| 4b | token-fixed（確認用 seed、1×） | RQ5 | 3 | 5〜7 |
| 5 | 局所応答の予測＋sign/Signum 対照（dev-seed checkpoint） | RQ1 | 3、0-9 | 4 |
| 6 | 基底の介入 | RQ2 | 5 | 4 |
| 7 | 短い分岐 | RQ3a | 5・6 の予測を封印 | 4 |
| 7' | 5〜7 を確認用 seed の1つの checkpoint で繰り返す | RQ1〜3a | 4 | 8 |
| 8 | Hyperball | RQ4 | 7'（5〜7 が確認 seed に到達） | 9 |
| 9 | 第二規模 | 再現 | 4〜7 の結果で事前登録 | 8 |
| 10 | 監査（各実験の直後に一次、最後に最終） | ― | 各実験 | ― |

トラック：訓練（3→4→4b）、checkpoint（5→6→7→7'→8）、Mac（1、各実験の解析と図）。

## 4. 実験

---

### 実験0：準備（実装と受け入れテスト）

- 対応する RQ・仮説：全部（前提）。
- 目的：以降の実験が同じコード・同じ設定で動くように、`soapcbs` ライブラリ、入口スクリプト、テスト、`CLAUDE.md` を整える。
- 変更する変数／固定する条件／測定する指標：該当なし（実装）。受け入れテストは CPU・FP32・決定的設定・`test_small` データで行う。
- 依存：なし。1 と並行。2 の P1・P2 は 0-1〜0-8、P2b は 0-9〜0-10 の完了が前提。
- 費用：GPU 0（smoke test に最大 2 SU）。

#### 作業項目（番号＝ブランチ名の接尾。1 項目 1 ブランチ 1 PR）
| 番号 | 作業 | 内容 | 受け入れ基準（CPU テスト） |
|---|---|---|---|
| 0-1 | `soapcbs/` への分割 | train.py の model（GPT, Block, Rotary）、data（TokenStream, manifest）、checkpoint（save/load, RNG）、ledger（record, SU 計算）、wandb_utils を `soapcbs/` に移し、`scripts/train.py` は引数解析と訓練ループだけにする | 分割前後で、FP32・決定的・`test_small`・20 step の重みと optimizer state が完全一致（既存 `check_correctness.py` の diff 関数で 0.0） |
| 0-2 | WSD schedule（tokens 基準） | `soapcbs/schedule.py`：`lr_multiplier(tokens_seen, horizon_tokens, warmup_tokens, warmup_min_steps, decay_frac)`。`--schedule wsd`、`--horizon-tokens`、`--warmup-frac`、`--warmup-min-steps`、`--decay-frac`。scheduler 状態を checkpoint に含める。`lr_schedule_hash` に全値を含める | 単体テスト：warmup 終端・減衰開始・終端の値、B を変えても同じ tokens で同じ倍率、resume 前後で倍率が連続 |
| 0-3 | routing の統一 | 4手法とも `embed.weight` と norm gain を補助 AdamW へ。routing 表（name, shape, optimizer, lr, wd）を W&B と台帳へ。`routing_version=2` | routing 表に `embed.weight`→`aux_adamw` が全手法で出る。SOAP/KL の param group に 1 次元が含まれない |
| 0-4 | KL-SOAP の組み込み | `scripts/fetch_klsoap.py`：固定 commit から `kl_opt.py` を `third_party/kl_opt.py`（gitignore）へ取得し sha256 `442d743e…` を照合。`--optimizer klsoap`：`using_klsoap=True, cast_dtype=torch.float32, using_clamping=True, using_damping=False, init_factor=0.1, precondition_frequency=10, shampoo_beta` 明示。`soap_refreshed` 相当の refresh 検出。optimizer_config に全引数 | 20 step の学習で loss が有限・減少。checkpoint の save→load→continue が決定的設定で完全一致（0-1 の diff 0.0）。`torch.compile` デコレータの扱いを記録 |
| 0-5 | 評価の再設計 | `--eval-tokens-every`（tokens 基準）、`--eval-set {head256, head2048, random2048}`（random は文書単位・固定 seed・dev 全体から）、評価の標準誤差を summary に記録、評価関数の compile 可否のフラグ | 3 つの eval-set が同じモデルで有限の loss を返し、random2048 の選択が seed 固定で再現 |
| 0-6 | checkpoint の保存時点 | `--save-at-fracs 0.25,0.5,0.8,0.9`（tokens 基準）と `--save-final`。保存物に scheduler 状態・commit・routing_version | 指定 tokens を初めて越えた step で保存され、resume で `tokens_seen` が連続 |
| 0-7 | 台帳の SU 建て | 2.9 の追加項目、`--cap-su`、投入前チェック用 `scripts/ledger_check.py`（消費済み＋実行中＋予定＋予備 ≤ 上限を表示） | `ledger_check.py` が既存 74 行の台帳を読んで合計を出す。cap 到達時に checkpoint 保存→停止→`status=censored` |
| 0-8 | token-fixed の β | `--memory-treatment {native,matched,token_fixed}`、`--b-ref 256`、β1・β2・shampoo_beta を `β(B)=β_ref^(B/B_ref)` で換算、refresh 間隔を tokens 基準（`precondition_frequency × B_ref × L` tokens）に換算。換算後の値を台帳・W&B に記録 | 単体テスト：B=B_ref で native と一致、B=16 と 4096 で手計算と一致、refresh 間隔が tokens で一定 |
| 0-9 | probe・介入ライブラリ | `soapcbs/probes.py`：(a) checkpoint の state 複製と「current gradient だけ変える 1 step」（§9A）、(b) 固定重みでの state 再構築（§9B、履歴 batch × 現在 batch）、(c) 実 loss probe（有限変位）と HVP（Pearlmutter）、`curvature_kind` 記録、(d) §10 の介入：basis refresh 停止、current-v 停止、分母固定、joint/independent 履歴、basis 再推定（同じ勾配列を新基底へ射影して m/v を再構築）、同一 state null、列順・符号 null、(e) sign・Signum の更新、(f) 命題1の判定量 T, V, gᵀV, Cov(T, Ag) の計算。対象行列は block 3 の `proj.weight`・`w2.weight`（副：block 6）と全モデル probe | CPU・FP32 で：(a) B を変えない複製が元の 1 step と完全一致、(b) 履歴長→∞ で定常 state に収束、(c) HVP と有限差分の二次形式が相対 1e-4 以内、(d) 同一 state null で SOAP/KL の更新が一致、列順 null で差が 0、(e) sign 更新のノルムが一定、(f) Mac 実験（`paper/experiments/hyperball_state_probe.py`）の既知値を再現 |
| 0-10 | 分岐スクリプト | `scripts/branch.py`：親 checkpoint から `--global-batch` を変えて `+5% tokens` 訓練。同 token slice と同 update 数 slice を保存。親の run_id を `parent_run_id` に | resume 後 0 step の loss が親の最終 loss と一致。2 つの分岐が同じ親 hash を記録 |
| 0-11 | `CLAUDE.md` と README | 作業規則（正確さ優先、未確認の明示、実験前に目的・仮説・変数・固定条件・指標、1 条件ずつ変更、Terminal の明記、破壊的操作の明示、commit→pull の順）、`@Experiment_plan.md` の参照、フォルダ構成。README のフォルダ説明更新 | Claude Code で `/context` に Memory files として表示される（長谷川が確認） |
| 0-12 | テスト基盤 | `tests/`（pytest、CPU）。0-1〜0-10 の受け入れテストを集約。`experiments/exp00_setup/smoke.sbatch`（GPU、各 optimizer 20 step、bf16+compile） | Mac で `pytest` が通る。smoke が H100 で 4 手法とも完走（≤ 2 SU） |

- 手順：0-1 → 0-2 → 0-3 → 0-4 → 0-5 → 0-6 → 0-7 → 0-8 → 0-12（smoke）→ 実験2 の P1・P2 へ。0-9 → 0-10 → 実験2 の P2b へ。0-11 は 0-1 と同時。
- 記録：各 PR に受け入れテストの出力を貼る。smoke は W&B group `exp00-smoke-r1`、台帳 role `test`。
- 停止条件：0-4 で KL-SOAP が block 行列（最大 1152×384）で動かない場合は原因を切り分けてから進む。`embed` を KL に渡さない前提なので、次元上限の追加はしない。

---

### 実験1：近重複の監査（Mac）

- 対応する RQ・仮説：なし（汎化の主張の限界を決める）。
- 目的：dev の文章が train に含まれる割合を推定し、dev loss の解釈の限界を論文に書く。
- 変更する変数／固定する条件／測定する指標：なし／データは 2.2 のまま／(a) FineWeb-Edu 公式の重複除去の範囲（データセットカードの記述）、(b) dev の 13-gram のうち train 標本に出現する割合、(c) 重複 13-gram を 1 つ以上含む dev 文書の割合。
- 手順：
  1. データセットカード（HuggingFaceFW/fineweb-edu、revision 固定）で重複除去の単位（クロール内／クロール間）を確認し、引用を `experiments/exp01_dedup/README.md` に記録。
  2. `experiments/exp01_dedup/dedup_13gram.py`：dev.bin（12.0M tokens）の全 13-gram を集合に。train.bin から 5% の系列を seed 固定で無作為抽出（約 268,000 系列 = 2.75 億 tokens）し、13-gram の一致を数える。dev 文書単位（EOT 区切り）の重複率も出す。
  3. 結果 JSON を `experiments/exp01_dedup/results/` に commit。W&B run `exp01-dedup-summary` に記録。
- 合格基準：なし（記述統計）。報告の書き方を先に固定：「train の 5% 標本に対する推定値」と明記し、全体への外挿は「推定」と書く。
- 費用：GPU 0。Mac で数十分【推測】。
- 依存：なし。

---

### 実験2：pilot（実行可否と設定の確定）

- 対応する RQ・仮説：全部（前提）。pilot の結果は仮説の検証に使わない。
- 目的：全4手法で正しさを確認し、速度・メモリ・費用、batch の範囲、target、8× の安定性、評価集合、seed のばらつき、probe 経路の費用、token-fixed の大 batch の安定性を実測して、実験3以降の設定と期限を確定する。
- 固定する条件：2.1〜2.5（routing v2、WSD、clipping なし、FP32 state）。development seed 101 のみ。
- 上限：120 SU（指示書 60 GPUh）。超える見込みが出た時点で縮約順（5 章）を適用。
- 記録：W&B group `exp02-pilot-{P番号}-r1`、台帳 role `pilot`、`experiment=exp02`。終了時に `exp02-summary` run と、`experiments/exp02_pilot/results/decisions.json`（G1 の判定）を作る。

#### P1：正しさ（指示書 §6.1）
- 設定：FP32、`--deterministic`、compile なし、`test_small`、B=16、micro-batch 16 と 4（累積照合）、k=10、各手法 LR（AdamW 1e-3、SOAP 3e-3、KL-SOAP 3e-3、Muon 0.02）、WSD（warmup 5 step 相当、減衰なしの範囲）。既存 `check_correctness.py` を 4 手法・routing v2 に合わせて改修。
- 測定：(i) resume diff（重み＋optimizer state）、(ii) 累積勾配の相対差、(iii) optimizer step counter と refresh 回数、(iv) loss の有限性と減少。
- 合格基準【決定、9/25 と同じ】：noise floor（同一設定 2 回の差）= 0.0、resume diff = 0.0、累積勾配の相対差 ≤ 1e-5、step counter 一致、SOAP/KL の refresh が resume の後で 1 回起きることをログで確認。4 手法すべて合格で P1 完了。
- 費用：約 1 SU（9/25 参考値 0.2 SU/3 手法）。`--time 00:40:00`。
- 失敗時：原因を切り分ける（決定性の警告、RNG の復元、KL の cast_dtype）。合格基準を緩めない。

#### P2：時間・メモリ・費用（指示書 §6.2）
- 設定：bf16＋compile、in-memory、4 手法 × B ∈ {16, 64, 256, 1024, 4096}、micro-batch min(B, 32)、220 step（最初の 20 を除外）、評価 1 回＋checkpoint 保存 1 回、seed 101。
- 測定：tokens/s、step 時間の中央値と 90% 点、refresh 時間と回数、peak allocated/reserved、評価時間（eval-set 3 種）、checkpoint 保存時間とサイズ、起動時間。
- 合格基準【決定】：20 run 全完走、各 200 測定 step、SOAP/KL で refresh 20 回、評価・checkpoint 時間が記録される。
- 費用：約 4 SU（9/25 参考値 2.52 SU/3 手法）。1 手法 1 ジョブ（array 0-3）、`--time 01:30:00`。
- 産出物：費用式（指示書 §13.2 の Ĉ_r）の入力表。1 run の推定 SU を method × B × horizon で出し、実験3・4 の見積もりを更新する。
- 参考値（旧 routing、9/25、job 47066180）：tokens/s B=16/64/256/1024/4096 で AdamW 975K/1,078K/1,085K/1,086K/1,085K、SOAP 340K/715K/970K/1,057K/1,081K、Muon 543K/889K/1,037K/1,074K/1,085K。SOAP の refresh 0.23 s/回。peak reserved ≤ 26 GB。checkpoint AdamW 0.40 GB、SOAP 0.75 GB。

#### P2b：probe 経路の費用と数値（本計画で追加）
- 設定：P2 の SOAP B=256 の最終 checkpoint（220 step）を親に、(a) §9A の 1 step probe を B ∈ {16, 256, 4096} × 8 probe、(b) §9B の state 再構築を 1 cell（履歴 B=256、16 履歴 × 4 probe）、(c) 全モデル実 loss probe と HVP を 1 回ずつ、(d) basis 再推定を 1 回。すべて FP32。
- 測定：各 probe の GPU 時間、メモリ、HVP と有限差分の一致する LR 範囲、FP32 と bf16 の更新の差。
- 合格基準【決定】：(a)〜(d) が完走し、HVP と有限差分の二次形式が相対 1e-3 以内で一致する LR 範囲が存在する。費用から実験5〜7 の見積もりを出せる。
- 費用：≤ 4 SU【推測】。

#### P3：batch の範囲（指示書 §6.3）
- 設定：探索用候補 {16, 64, 256, 1024, 4096} に、2.5 の上端規則（総 step 数 ≥ 300）を適用する。1× は B=4096 が 163 step なので規則により外れ、上端は 2048。8× は 4096 以上も可。
- 判定（実測で記録するもの）：P4 の B=4096・2048 の run で、warmup と減衰を除いた一定区間の step 数と、loss の挙動（発散・跳ね）を記録し、規則を適用した結果を `decisions.json` に書く。
- 1× の開始案 grid：{16, 64, 256, 1024, 2048}。8× の grid は G1 で決める（共通の中心 3 点＋補助端点）。
- 費用：追加 0（P4 の結果で判定）。

#### P4：target と knee の可観測性（指示書 §6.4）
- 設定：4 手法 × B ∈ {16, 256, 2048, 4096}（小・中・大・規則で外す候補）× 1× full run（WSD、P2 の中心 LR：AdamW 1e-3、SOAP 3e-3、KL-SOAP 3e-3、Muon 0.02 を開始値）、seed 101、評価 horizon/200、checkpoint 25/50/80/90%。
- 測定：学習曲線（val loss vs tokens, vs steps）、一定区間での到達 loss、減衰区間での到達 loss、評価の標準誤差。
- 判定：
  1. 主 target ℓ*【pilotで確定】：全 12 run が一定区間（warmup 後〜80%）で到達する loss のうち最も低い値から、評価の標準誤差の 3 倍だけ上の値。感度用に ℓ* ± 0.05【提案】。
  2. knee の可観測性：B=16 と B=2048 の steps-to-target の比が、全域 linear scaling（比 ≈ 128）でも全域 saturation（比 ≈ 1）でもないこと（指示書 §6.4）。
  3. LR の安定性：発散や loss の跳ねがあれば LR を 1/2 にして当該 cell だけ再実行（1 回まで）。
- 費用：16 run。参考値から 1× 1 run は 0.2〜0.6 SU、評価込みで最大 1 SU。合計 ≤ 20 SU【推測】。B=4096 の 4 run は grid には入れないが、§6.3 の規則で外した根拠（一定区間の step 数、安定性）を実測で残すために走らせる。
- 産出物：development run の checkpoint（実験5 の試走にも使える。ただし LR が確定する前なので、実験5 の本番には実験3 の checkpoint を使う）。

#### P5：8× の確認（指示書 §6.5）
- 設定：SOAP と KL-SOAP、B=256、8× full run（WSD）、seed 101。AdamW は B=256 のみ【提案：費用節約】。
- 測定：後半（50%〜100%）の val loss の変化、数値安定性（NaN/Inf、grad norm の急増）、refresh 時間の変化、総時間。
- 判定基準【決定】：3 run 完走、後半で val loss が単調に近く減少（評価の標準誤差を超える上昇が 3 回以上続かない）。
- 費用：8× 1 run は 1× の 8 倍。SOAP B=256 で約 1.5〜3 SU【推測】。合計 ≤ 10 SU。
- 産出物：8× の checkpoint（25/50/80/90%）。

#### P6：評価集合・seed ばらつき・token-fixed の安定性（本計画で追加）
- 評価集合：P4 の SOAP B=256 の最終 checkpoint で eval-set 3 種（head256, head2048, random2048）を各 5 回（部分集合の seed を変えて）評価し、標準誤差を出す。判定：標準誤差が主 target の感度幅（0.05）の 1/5 以下になる最小の集合を採用【提案】。
- seed ばらつき：AdamW B=256 1× を seed 211, 307 で追加実行（計 3 seed）。target 到達 step の標準偏差を出し、2.6 の基準で確認用 seed 数を決める。費用 ≤ 2 SU。
- token-fixed の安定性：SOAP B=4096 1× を token-fixed（B_ref=256）で 1 run。β の換算値（β1 = 0.95^16 ≈ 0.44 など）で発散・loss の跳ねが起きないか。起きる場合は B_ref を 1024 に変えて 1 回だけ再実行し、変更を記録（確認用 seed を見る前の変更として許容）。費用 ≤ 1 SU。

#### G1：実行判定（指示書 §6.6・§13.3）
pilot 終了時に次を `decisions.json` と notebook に記録し、`exp02-summary` に載せる。
1. 費用台帳の展開：P2 の費用式で実験3〜9 の見積もり（SU）を出し、`消費済み＋見積もり＋予備 360 ≤ 2,457` を確認。超える場合は縮約順（5 章）のどれを適用するか。
2. batch grid（P3。8× は共通の中心 3 点＋補助端点を事前登録し、P5 の B=256 の到達 step から Bcrit の桁を見積もって端点を選ぶ）、主 target と感度 target（P4）、評価集合と間隔（P6）、確認用 seed 数（P6）、token-fixed の B_ref（P6）、warmup の最低 step 数（P4 の B=4096 の安定性）。
3. 8× の継続（P5）。
4. 実験期限：費用と並列投入の実績（キュー待ち時間を P2〜P5 で記録）から、実験4 と 7' の完了見込み日を逆算し、abstract 登録 11/23 との整合を確認。
5. 縮約の選択（指示書 §13.3 の 1〜5）。第二規模と Hyperball を続けるか。

G1 の後に設定を変える場合は、新しい改訂として記録し、変更前の結果を探索扱いにする。

---

（第2段以降：実験3〜4b、実験5〜8、実験9〜10、付録 A〜C）
