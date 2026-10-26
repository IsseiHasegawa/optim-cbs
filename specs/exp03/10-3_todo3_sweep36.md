# spec 10-3：TODO3 MuonW（Track 3 #36）のbatch別の到達step数K*：ジョブ、計画、当てはめ

- 作成：2026-10-25（チャットのClaude、ユーザー承認の決めること1〜7による）
- 事前登録：`experiments/exp03_track3_baseline/todo/todo3.md`（このspecと同じcommitで入る）
- 決めたこと：`claude/todo3_decisions_2026-10-25.md`（claude.aiのプロジェクトの資料）。設計の元は`claude/step4_decisions_2026-10-25.md`の2〜6
- このspecとtodo3.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）

## 0. 目的と範囲
- TODO2で確かめた`scripts/track3_sweep36.py`（#36の写し）を、bとKを変えて1 runずつ走らせるジョブ、各bの次のKを規則どおりに計算する計画のスクリプト、K*と境目を当てはめるスクリプト、投入のスクリプトを作る。
- 学習のコード（`scripts/track3_sweep36.py`、`scripts/track3_sweep_common.py`）は1文字も変えない（2節）。
- ジョブは投入しない（投入はユーザーがBridges-2で行う、CLAUDE.md 2節）。

## 1. 前提とする事実【照合済】
- `scripts/track3_sweep36.py`と`scripts/track3_sweep_common.py`はcommit `8f0e6e6`以降変わっていない（`git log`で確かめ、SHA-256を11節の報告に書く）。設定は環境変数（`SWEEP_BATCH_TOKENS`〔65,536の倍数〕、`SWEEP_TRAIN_STEPS`、`SWEEP_RECORD`など）。引数は渡さない。
- `track3_sweep_common.shard_plan(pattern, B, K)`はshardのheaderだけから、#36の46行の規則でshardの計画を数え、足りなければ`SystemExit`。
- `scripts/track3_sweep_ledger.py`の40行は`EXPERIMENT, ROLE, GROUP, METHOD = "exp03", "step4_verify", "exp03-step4-todo2", "muon_track3_36"`で、`CHECKS`・`STAGES`・`RUN_ID`もTODO2用に固定されている。
- ledgerの`final_val_loss`はTrack 3のlogの値（5桁）。全桁の値は各runの`<SWEEP_OUT>/summary.json`の`final_val_loss`。
- `scripts/track3_sweep_check.py <SWEEP_OUT>`はlr・評価点・有限・消費tokenを確かめ、exit 0／1。
- `todo2_full.sbatch`（215行）・`todo2_submit.sh`（203行）がTODO3のジョブと投入の元になる。
- 1×・K＝3,250の既存の4本（TODO3の点として使う、todo3.md）：

| 名前 | job | 最終val loss | 出典 |
|---|---|---|---|
| TODO1 r1（元の#36） | 49795101 | 3.27927 | `experiments/exp03_track3_baseline/results/todo1_runs.csv` |
| TODO1 r2（元の#36） | 49796706 | 3.27869 | 同 |
| TODO1 r3（元の#36） | 49796709 | 3.27898 | 同 |
| B_full（新しいコード） | 49826830 | 3.2804603576660156 | ledger `exp03-step4-todo2_muon36_full_prod_B524288_K3250_j49826830`の`work_dir`の`sweep/summary.json` |

## 2. 変えてはいけないもの【決定】
- `scripts/track3_sweep36.py`、`scripts/track3_sweep_common.py`、`third_party/`、data loader、LR・β・WD・初期化・lossの和・optimizer。
- TODO2の動作：`todo2_*.sbatch`、`todo2_submit.sh`、`todo2_check.py`、TODO2のledgerの読み書きとrun_id。`tests/test_todo2_sweep.py`は変えずに全部通ること。
- 既存のledger・W&Bのrun・結果のファイル（CLAUDE.md 3節）。

## 3. ledger（`scripts/track3_sweep_ledger.py`、標準ライブラリだけ）
TODO3のrunを書けるようにする。TODO2の値と挙動は変えない（実装の形は任せる。例：TODO2とTODO3の設定の組を辞書で持ち、`--todo todo3`で選ぶ。既定はtodo2）。TODO3の値【決定 5-c】：
- `experiment=exp03`、`role=step4_sweep`、`method=muon_track3_36`、`wandb_group=exp03-step4-todo3`、`seed_role=sweep`、`seed=torch_default`、`code_file=scripts/track3_sweep36.py`。
- run_id：`exp03-step4-todo3_muon36_B<batch tokens>_K<K>_j<jobid>`（64文字以内を確かめる）。
- 設定の確かめ：batch tokensは65,536の倍数、K≥25、`SWEEP_EVAL_TOKENS`＝65,536,000、`SWEEP_RECORD_TOKENS`＝13,107,200、`SWEEP_RECORD`＝1、保存なし（`save_steps`・`save_dir`は空）、probeなし、通常のモード。
- 記録に足すもの：`batch_multiple`（b＝batch tokens/524,288、分数で正確に、例`"1/4"`）、`code_sha256`（2つのコード）、`manifest_sha256`、`pip_freeze_sha256`、`final_val_loss_full`（`summary.json`の全桁の値。`finish`で読む）、`discarded_tokens`（`summary.json`のshard計画）、`cap_h`、`hostname`、`retry_of`。
- `latest`・`invalidate`はTODO3のledgerでも使えるようにする（無効のledgerは計画・当てはめから除く。TODO2の改定2と同じ）。

## 4. ジョブ：`experiments/exp03_track3_baseline/todo3_run.sbatch`【決定 5-a・5-d・5-e】
`todo2_full.sbatch`を元にし、違いは次だけ。
- 受け取る値：`--export=ALL,TODO3_B=<batch tokens>,TODO3_K=<K>,CAP_H=<h>,RETRY_OF=<job id or empty>`。B・K・CAP_Hの形を確かめ、CAP_Hが7節の式の値と一致しなければ止める。
- 保存なし（`SWEEP_SAVE_STEPS`・`SWEEP_SAVE_DIR`を渡さない）。`SWEEP_RECORD=1`。
- job名：`exp03-todo3-B<batch tokens>`（投入スクリプトがbごとにキューを調べるため）。
- 作業ディレクトリ：`$PROJECT/runs/exp03/<job名>_j<jobid>/sweep_prod/`、cacheはその中（`TORCHINDUCTOR_CACHE_DIR`、`TRITON_CACHE_DIR`）。
- 走らせる前の確かめ（足りなければ何も作らずに止める）：ツリーがきれい、`third_party/modded_nanogpt/SHA256SUMS`、manifestがある、2つのコードのSHA-256が「TODO3の最初の有効なledger」と同じ（最初のrunのときは記録するだけ）、同じ(B,K)の有効なledgerがない（retryを除く）、時間の上限がCAP_Hと一致。
- 学習の後：ledgerの`finish`、`track3_sweep_check.py`（`$WORK/sweep_check.json`）、W&Bへの書き出し（`upload_track3_sweep_wandb.py`、失敗してもjobは失敗にしない）。exit 0はrunが完了しcheckが`pass`のときだけ。
- `DRY_RUN=1`：確かめとコマンドを表示し、何も作らない（TODO2と同じ）。

## 5. 計画：`scripts/track3_sweep_plan.py`【決定 1、2-d、3-c】
`python scripts/track3_sweep_plan.py --ledger-dir <dir> --data-dir <fineweb10B> [--queue <squeueの出力のファイル>] --out <json>`。numpyは使ってよい（`$PROJECT/envs/soap`）。torchは使わない。出力はJSON（bごとの状態と次のK、全体の注意）で、投入スクリプトはこの出力のKだけを投入する。
### 5.1 入力
- TODO3の有効なledger（無効は除く）で`status=complete`かつ`sweep_check.json`が`pass`のrunの(b, K, `final_val_loss_full`)。1×には1節の既存4本を足す。
- 完了していないrun（running、failed、時間切れ）があるbは「待ち」（failedの扱いは7節のretry）。`--queue`に同じbのjobがあれば「待ち」。
- 前提の確かめ：全runで2つのコードのSHA-256、manifestのSHA-256、`pip_freeze_sha256`が同じでなければ、何も計画せずexit 1（理由を出す）。
- 値の照合（2026-10-26のレビューで追加）：完了したrunの`final_val_loss_full`と、ledgerの`final_val_loss`（Track 3のlogの5桁）の差が5×10⁻⁶を超えたら、そのbは点にせず「止める条件」（protocol 13.3、実装の不整合）として待ちにする。
### 5.2 定数【決定】
- 目標T＝3.28、σ＝0.0013、余裕m＝0.005、足すときの狙いm2＝0.010、z＝1.96。
- K*(1×)＝3,225。1回目のK：K1(b)＝round25(3,225/b)（1/8×：25,800、1/4×：12,900、1/2×：6,450、2×：1,600、4×：800、8×：400）。1×の1回目はK＝3,000。
- round25(x)：最も近い25の倍数、ちょうど中間なら小さい方、最小25。
- K_max(b)：`--data-dir`のtrain shard（`fineweb_train_*.bin`、名前順）のheaderのtoken数nから、Σ＝Σ floor((n−2)/B)（n≥B＋2のshardだけ）を求め、K_max＝Σを25の倍数に切り捨てた値とする。計画のスクリプトはtorchを読み込まず、headerを#36の46行の規則で自前で数え直し、Σ batchが足り、Σ＋1 batchが足りないことを確かめる（`track3_sweep_common`は先頭でtorchをimportするので使わない）。`shard_plan(Σ)`が通り`shard_plan(Σ＋1)`が`SystemExit`になること（自前の数え方と`shard_plan`の一致）は、テストで作り物のshardを使って確かめる。ジョブの側でも、学習の前に`shard_plan`が足りなければ止まる（TODO2の実装）。（2026-10-25 23:25 EDT、Claude Codeの質問を受けて修正）
- β_README＝−0.14625（READMEの傾き0.0045/100 step×3,250）。
### 5.3 β₁
1×の点（K＝3,000の新しいrunと、K＝3,250の4本、ほかに1×の新しいrunがあればそれも）でL＝α＋β ln Kを最小二乗した傾き。K＝3,000が完了するまで、1×以外のbの2回目は「待ち」。β₁≥0、または|β₁|が|β_README|の0.5〜2倍の外ならβ₁＝β_README（出力に理由）。
### 5.4 各bの判定（規則の順に、1×も同じ。1×の既存4本は本数に数えない）
- 点の集合をP（そのbのrun）、上側＝L＞T、下側＝L≤T。
- 2.と3.は、PのKが2種類以上あるときだけ使う。PのKが1種類だけ（1×の既存4本はすべてK＝3,250で、B_full 3.28046が上側、TODO1の3本が下側）なら当てはめられない（Sxx＝0）ので、1×は次のK＝3,000（1回目）、ほかのbは3.へ（Kが1種類で両側になったときは、そのKの点の平均を1点とみなして3.の向きを決める）。
1. Pが空：次のK＝K1(b)（8×・1/8×は5.6で足すと決まったときだけ）。
2. 上側と下側の両方がある：そのbの全点でL＝α＋β ln Kを最小二乗し、6.1のFieller区間を計算する。
   - β̂≥0：状態「当てはめ不能」、終わり。
   - 有界：状態「終わり（同定）」。
   - 有界でなく、新しいrunが4本未満：外側の点（上側で最大のL、下側で最小のL）のうち|L−T|が小さい方の側に1本足す。L_aim＝T＋m2（上側の点を選んだとき）またはT−m2（下側）、K_ref・L_refはその点、βは下の規則。
   - 有界でなく、4本以上：状態「未同定」、終わり。
3. 片側だけ（上側だけ＝未到達、下側だけ＝到達）：
   - 上側だけで、K_max(b)のrunがすでにある：本数に関わらず状態「打ち切り（K*＞K_max）」、終わり（2-dの届かないの定義。2026-10-26のレビューで追加：これがないと、4本未満でK_maxに着いたときに次のKが出せない）。
   - 新しいrunが4本未満：K_ref・L_ref＝|L−T|が最小の点。L_aim＝T−m（上側だけのとき）、T＋m（下側だけのとき）。
   - 新しいrunが4本で、上側だけ：K_max(b)がまだ走っていなければ次のK＝K_max(b)。走っていれば状態「打ち切り（K*＞K_max）」、終わり。
   - 新しいrunが4本で、下側だけ：次のK＝round25(最小のK/2)。5本目も下側なら状態「打ち切り（K*＜最小のK）」、終わり。
   - 5本目（K_maxまたは半分）を走らせた後も片側だけなら、上の「打ち切り」で終わり。両側になれば2.へ（足す1本は数えない、有界でなければ「未同定」）。
- βの規則：2回目（そのbの点が1つ）はβ₁。点が2つ以上なら、そのbの点の最小二乗の傾きβ_b、ただしβ_b≥0、または|β_b|が|β₁|の1/3〜3倍の外ならβ₁。
- 次のK：K_next＝K_ref×exp((L_ref−L_aim)/|β|)、K_ref/2≤K_next≤2K_refに切り、K_max(b)以下に切り、round25、既存のKと25 step以上離す（近ければL_aimの向き〔Kを増やす向きならK＋25ずつ、減らす向きならK−25ずつ〕にずらす）。
- 出力（bごと）：状態、点の数、新しいrunの本数、次のK（あれば）、使ったβと理由、K_ref・L_ref・L_aim、K_max(b)。
### 5.5 進み方
各bは自分の点とβ₁だけで決める（ほかのbの結果を見ない）。
### 5.6 8×・1/8×【決定 3-c】
- 8×を足す：b＝2と4がともに「終わり（同定）」で、K*(4)/K*(2)≤0.6のとき（K*は6.1の点推定）。
- 1/8×を足す：b＝1/4と1/2がともに「終わり（同定）」で、K*(1/4)/K*(1/2)＜1.6のとき。
- それ以外（どちらかが打ち切り・未同定・当てはめ不能・未完）は、足さないか、まだ判定しない（出力に理由）。足すと決まったbは5.4の規則で進む。

## 6. 当てはめ：`scripts/track3_sweep_fit.py`【決定 2・3】
`python scripts/track3_sweep_fit.py --ledger-dir <dir> --data-dir <fineweb10B> --out-dir <dir>`（`--data-dir`は必須）。入力は5.1と同じ（前提の確かめも同じ）。各bの状態（終わり〔同定〕・未同定・当てはめ不能・打ち切り・途中）は、計画のスクリプトと同じ関数（5.4の判定とK_max）で決める（2026-10-25 23:26 EDT、Claude Codeの質問を受けて修正）。途中のbが1つでもあれば、`todo3_border.json`の主の状態を「途中」とし、Bcrit・B*は参考の値として出す（判定には使わない）。numpyは使ってよい。scipyは使わない（なければ自分で書き、テストで既知の値と比べる）。
### 6.1 各bのK*
- 全点（1×は既存4本を含む）でL＝α＋β ln Kを最小二乗。K*＝exp((T−α̂)/β̂)（丸めない）。runは捨てない。
- 95%区間（Fieller、σ既知）：x＝ln K、x̄、Sxx＝Σ(x−x̄)²、n。{x：(α̂＋β̂x−T)²≤z²σ²(1/n＋(x−x̄)²/Sxx)}をxの2次不等式として解く。β̂²Sxx＞z²σ²のとき有界（区間）、そうでなければ「未同定」。
- se(ln K*)＝(σ/|β̂|)√(1/n＋(x*−x̄)²/Sxx)（7.の重みとχ²に使う）。
- 記録だけ：残差、残差のσ（n≥3）、|残差|＞3σの点、|ln K−ln K*|≤0.3の点だけの当てはめのK*、3.29・3.27のK*（そのbの点で3.29〔3.27〕をはさむときだけ、同じ当てはめから）。
### 6.2 境目（主：Bcrit、protocol 2.2）
- 同定されたbのK*で、ln K*_b＝ln(a＋c/b)を重み1/se(ln K*_b)²の最小二乗で当てはめる（bはbatch tokensで、c/aもtokensで出す。Gauss–Newtonなど、初期値は重みつきの線形の最小二乗）。Bcrit＝c/a。
- 曲線が支持しない（a≤0、c≤0、または残差のχ²＝Σ((ln K*_b−ln(a＋c/b))/se_b)²の自由度(同定されたbの数−2)でのp＜0.05）なら「このモデルではCBSを要約できない」。
- 打ち切りのbが2つ以上、または同定されたbが3つ未満なら「未同定」。打ち切りが1つなら、それを除いた値と、打ち切りの範囲（K*＞K_maxなど）を併記する。
- 副：B*＝c/(5a)＋1.2·b_ref、b_ref＝131,072 tokens（1/4×、1/8×を足しても変えない）。
- 診断：r(b)＝K*(2b)/K*(b)（隣り合う同定されたbの組）と0.6の比較、r(1/4)と0.5の比較、K*(2b)＞K*(b)の組、a＋c/bの残差、全bのrunの残差のχ²（Σ(残差/σ)²、自由度Σ(n_b−2)）、3.29で読んだBcrit（3.29のK*が3つ以上のbで出たときだけ）。
### 6.3 bootstrap【決定 3-a】
- 回数10,000、numpyの`default_rng(20261025)`（seedを出力に書く）。
- 各回：各runの最終lossを「6.1の当てはめの値＋N(0,σ²)」で作り直し、bごとに6.1をやり直してK*、それから6.2のBcrit・B*・rを計算する。
- 区間：2.5%と97.5%の分位点。β̂≥0、a≤0、c≤0、またはbのK*が出なかった回の割合を出し、2.5%を超えたら主の結果を「未同定」。
- 「誤差の範囲で決まらない」：BcritまたはB*の区間が格子の2点以上（隣り合う2つのbの間より広い）にまたがる、またはr(b)の区間が0.6をまたぐ（出力にフラグ）。
### 6.4 出力（`--out-dir`、図Aの元データ。TODO6で図をコードで作る）
- `todo3_runs.csv`：run_id（既存4本は1節の名前）、b、batch tokens、K、最終val loss（全桁）、上側・下側、job、commit。
- `todo3_kstar.csv`：b、batch tokens、点の数、α̂、β̂、K*、区間の下・上、状態、se(ln K*)、残差のσ、窓の当てはめのK*、K*(3.29)、K*(3.27)。
- `todo3_border.json`：Bcrit・B*と区間、a、c、χ²とp、状態、rの表と区間、診断、bootstrapの回数・seed・失敗の割合、入力のSHA-256。
- 各列・各キーの単位（tokens、step）をヘッダーかキー名に入れる。

## 7. 投入：`experiments/exp03_track3_baseline/todo3_submit.sh`【決定 5-b】
- `[DRY_RUN=1] bash …/todo3_submit.sh round1 | next | retry <jobid>`（ログインノード、リポジトリの根から）。
- 共通：ツリーがきれい、`logs/`がある、HEADとgit status・キュー・TODO3のjobのSU（sacct、`exp03-todo3-*`、TODO2と同じ数え方）・投入するjobの上限の合計を表示し、`yes`を求める（`echo yes |`で答えられる形、TODO2と同じ）。CLAUDE.md 4.4の3の比較はユーザーが行う（表示だけ）。
- `round1`：TODO3のledgerが1つもないときだけ。(1/4×、12,900)、(1/2×、6,450)、(1×、3,000)、(2×、1,600)、(4×、800)の5本。
- `next`：`squeue`の出力を一時ファイルにして`track3_sweep_plan.py --queue`を走らせ、出力の「次のK」だけを投入する。表示：bごとの状態、使ったβ、次のK、K_max。計画の出力JSONは、`DRY_RUN`でないときは`$PROJECT/runs/exp03/todo3_plans/plan_<UTCの日時>_<投入したjob idの並び>.json`に残す（上書きしない。Kを規則で決めた記録、2026-10-26のレビューで追加）。`DRY_RUN`のときは残さない。
- `retry <jobid>`：そのjobのledgerが完了していない（時間切れ・nodeの故障など）ときだけ、同じ(B,K)を`RETRY_OF`つきで投入する。値を理由にしない（表示で注意する）。
- 時間の上限：CAP_H＝ceil((1.3×T＋900)/3,600)時間、T＝max_{c∈{0, 0.15}} [K×(b×(1.10−c)＋c)＋614×K×b/3,250]秒、b＝B/524,288。48時間を超えたら止める。sbatchに`--time=<CAP_H>:00:00`。
- キューに同じbのjobがあれば、そのbは投入しない。

## 8. W&B
`scripts/upload_track3_sweep_wandb.py`はledgerの`wandb_group`・`role`を使うので、TODO3のledgerでgroup `exp03-step4-todo3`、`job_type=step4_sweep`、name＝run_idになることをテストで確かめる（必要なら最小の変更）。

## 9. 文書（このブランチに含める）
- `experiments/exp03_track3_baseline/todo/todo3.md`：今の下書きのまま入れる（中身を変えない。誤りを見つけたら変えずに報告する）。状態の行の「commitは未」は、ユーザーがcommitの後に書き換える。
- `experiments/exp03_track3_baseline/README.md`：TODO3の行に「事前登録：[todo/todo3.md](todo/todo3.md)」を足す。
- `CLAUDE.md` 5節：TODO3の名前の例外を足す（W&B group `exp03-step4-todo3`、run `exp03-step4-todo3_muon36_B<batch tokens>_K<steps>_j<jobid>`、spec 10-3、2026-10-25決定）。
- `CLAUDE.md` 10節：Bridges-2の2つ目の作業ツリーを足す（`~/soap-cbs-repro`、#37・#19の1×の再現のジョブだけ、pull only。TODO3のジョブが走っている間、`~/soap-cbs`ではpullしない。2026-10-25決定、spec 10-3）。
- notebook：commitの日の`notebook/YYYY-MM-DD.md`（なければ`TEMPLATE.md`から作る）に「TODO3: setup」の節（目的、変える変数、固定する条件、指標、完成の条件、費用、todo3.mdへのリンク）。

## 10. テスト：`tests/test_todo3_sweep.py`（CPU、ネットワークなし、GPUなし）
1. round25（中間は小さい方、最小25）、K1(b)の値（1/8×〜8×）。
2. K_max：作り物のshard（headerだけ正しいファイル）で、Σが`shard_plan`で通り、Σ＋1で`SystemExit`になる。計画のスクリプトの自前の数え方が`shard_plan`と一致する。25への切り捨て。
3. β₁：既知の直線で回復、β₁≥0や範囲外でβ_README。K＝3,000が未完のとき1×以外の2回目が「待ち」。
4. 5.4の規則を、決まった最終lossの列で1つずつ：1×の既存4本（K＝3,250だけで両側）から次のKが3,000になること、1回目、片側からの次のK（式、×2・÷2の切り、K_maxの切り、round25、25 step離す）、両側で有界なら終わり、有界でなければ外側に足す（L_aim＝T±0.010）、4本で片側ならK_maxまたは半分、その後の打ち切り、β_bの範囲外でβ₁。1×の既存4本を本数に数えないこと。
5. 前提の確かめ：SHA-256（コード・manifest・pip freeze）が違うrunがあるとexit 1。無効のledgerを除く。
6. 8×・1/8×の判定（足す・足さない・まだ判定しない）。
7. Fieller：既知のデータで、格子で数えた{x}と区間が一致。有界でない例。
8. K*：雑音なしの直線で回復。3.29・3.27をはさむときだけ出る。
9. Bcrit：雑音なしのK*＝a＋c/bからa、cを回復、B*の式、rの表。a≤0の例で「要約できない」。打ち切りが2つで「未同定」。
10. χ²のp値：既知の値（例：自由度1・2・3でのχ²＝3.84、5.99、7.81でp≈0.05）。
11. bootstrap：同じseedで同じ結果、失敗の割合の計算。
12. ledger：TODO3のrun_id（64文字以内、最長のB・Kで）、TODO3の設定の確かめ、`final_val_loss_full`の読み取り。TODO2のrun_idと挙動が変わらない（`tests/test_todo2_sweep.py`が全部通る）。
13. `todo3_run.sbatch`と`todo3_submit.sh`の`DRY_RUN=1`：round1の5本のコマンド（環境変数、`--time`、job名）、CAP_Hの値（1/4×・12,900で3、ほかは2）、SHA-256が違うときの拒否、キューに同じbがあるときに投入しない。
15. 2026-10-26のレビューで追加：上側だけで4本未満のときにK_maxのrunがあれば「打ち切り（K*＞K_max）」になる。`final_val_loss_full`とlogの値の差が5×10⁻⁶を超えるrunは点にならず待ちになる。当てはめで、途中（next・wait・cannot_plan）のbが1つでもあれば`todo3_border.json`の主の状態が「途中」になる。`next`が計画のJSONを残し、上書きしない。
14. W&B：TODO3のledgerからgroup・job_type・nameが正しく作られる（ネットワークなし、wandbを呼ばない形で）。

## 11. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文（`tests/test_todo2_sweep.py`と`tests/test_todo3_sweep.py`を含む全部）。
3. `scripts/track3_sweep36.py`と`scripts/track3_sweep_common.py`のSHA-256と、`git diff 8f0e6e6 -- <2つ>`が空であること。
4. `DRY_RUN=1`の`round1`の表示（Macでは`squeue`・`sacct`がないので、テストの中で置き換えた表示でよい）。
5. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
6. CPUのテストでは確かめられないこと（実際のshardのK_max、Bridges-2のsqueue・sacctの形など）。
7. `git status`と`git diff --stat main`。

## 12. 費用【決定、todo3.md】
- 1回目：5本、見込み約11〜12 SU、上限の合計22 SU。
- 見込み：約27〜35 SU。規則で起こりうる最悪の場合：約235 SU。SUの残り2,300（2026-10-25 20:42 EDT）。

## 13. 作業の順序と受け入れ条件
1. ブランチ`feat/10-3-todo3-sweep36`を`main`（`6ceae0a`以降）から作る。todo3.mdとこのspecは作業ツリーに置いてある（まだcommitされていない）ので、そのまま含める。
2. 3→5→6→4→7→8→9の順に実装し、10のテストを書く。
3. 受け入れ条件：テストがすべて通る。2つの学習のコードが`8f0e6e6`と同じ。TODO2のテストが変えずに通る。11の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う。CLAUDE.md 2・3節）。変更はブランチの作業ツリーに置いたままにする。

## 改定3（2026-10-26 10:30 EDT、ユーザーの依頼、結果の後）：TODO3の結果の図をコードで作る
結果の値・判定・記録は変えない。図は結果のファイルだけから作る（数値を手で書かない）。正式な図A（MuonH・KL-SOAP-Hと重ねる図）はTODO6で作る。これはTODO3の結果を示す図。
- スクリプト：`experiments/exp03_track3_baseline/todo3_plot.py`（numpy・matplotlib、torchなし）。`python experiments/exp03_track3_baseline/todo3_plot.py --kstar <todo3_kstar.csv> --border <todo3_border.json> --out <png>`。既定の入力は`experiments/exp03_track3_baseline/results/todo3_kstar.csv`・`todo3_border.json`、既定の出力は`experiments/exp03_track3_baseline/figures/todo3_kstar.png`と同じ名前の`.pdf`。
- 使う点：`todo3_kstar.csv`で`state`が`identified`の行（K*、区間の下・上）。隣り合う比rは`todo3_border.json`の`r`（`pair`と`r`）。図に出す数値はすべてこの2つのファイルから読む。決まった値は、基準のbatch 524,288 tokens、理想の比0.5、目安0.6だけ。
- 図（英語、横に2つ、12.5×5.6 inch、dpi 150、背景`#fcfcfb`、文字`#0b0b0b`・補助`#52514e`、格子`#e4e3df`、実測の線と点`#2a78d6`、0.6を超えた比だけ`#eb6834`の太字、上と右の枠線なし、フォントはmatplotlibの既定）：
  - 全体の題：「MuonW (Track 3 record #36, public settings; only batch size and run length changed): steps to val loss 3.28 by batch size」（左寄せ）。
  - (a) 左、題「(a) Steps to val loss 3.28 and the ratio per batch doubling」：x＝batch（底2の対数軸、目盛りは各batchに1つ、ラベル2行「1/4×」と「0.13M」の形）、xの名前「Batch size (tokens per update; 1× = 524,288)」。y＝K*（対数軸、目盛り1,000・2,000・4,000・8,000・16,000、3桁区切り）、yの名前「Steps to reach val loss 3.28, K* (log scale)」。実測は点と線と95%区間の誤差棒（凡例「Measured K* (95% CI)」）。破線（色`#52514e`）は1×の点を通る傾き−1の線（凡例「Perfect scaling (2× batch → ½ steps), through 1×」）を、x方向に最小のbatch÷1.4から最大のbatch×1.4まで。各点の右上にK*の値（整数、3桁区切り、オフセット(8, 6)ポイント）。隣り合う2点の間（xとyの幾何平均の位置、オフセット(4, 10)ポイント、左寄せ）に「×0.35」の形で比r（小数2桁）。左下に注記2行「×: ratio of K* when the batch doubles; perfect scaling = ×0.50.」「Orange: above ×0.60 (more than 20% above perfect scaling).」。
  - (b) 右、題「(b) Tokens to val loss 3.28 (fewer is more data-efficient)」：xは(a)と同じ。y＝K*×batch tokens÷10⁹（線形軸、0から、上限は最大値の約1.15倍）、yの名前「Tokens to reach val loss 3.28 (billions)」。実測は点と線と誤差棒（区間の下・上×batch）（凡例「Measured (K* × batch, 95% CI)」）。破線は1×の値の水平線（凡例「Same tokens as 1×」）。各点の上に値（小数2桁＋「B」、オフセット(0, 20)ポイント、中央寄せ。2026-10-26 10:50、(0, 12)では「2.01B」と4×へ上がる線のすき間が2.8 pxしかなかったため変更）。
  - 下の注記（1行、小さめ）：「Data: results/todo3_kstar.csv, todo3_border.json (exp03 TODO3, <todo3_border.jsonのgenerated_atの日付>). K* from least squares of final val loss on ln K over runs of different length K. The form S(B) = S∞(1 + Bcrit/B) did not summarize the curve (χ² = <chi2を小数1桁>, <dof> dof, p < 0.05).」（χ²・自由度・日付はファイルから読む）。
  - 文字どうし、文字と線・点が重ならないこと（チャットのClaudeが画像で確かめる）。値・比のラベルの文字と、データの線・点・誤差棒とのすき間は、すべて8 px以上（150 dpi）。8 px未満の所があれば、位置を自分で決めずに報告する。
- テスト（`tests/test_todo3_sweep.py`に追加、CPU）：コミット済みの`results/todo3_kstar.csv`・`todo3_border.json`を入力に、PNGとPDFが一時ディレクトリにできること。図に書く比のラベルが、`todo3_border.json`の`r`から「×0.35」「×0.50」「×0.59」「×0.71」になること。0.6を超えるのが「×0.71」だけであること。
- 図のファイル（PNGとPDF）は`figures/`に置いてcommitする（小さいファイル）。
