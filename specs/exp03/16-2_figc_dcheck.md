# spec 16-2：TODO14（Figure C）DeltaAIの確かめのjob（2026-12-05）

- 状態：承認（ユーザー、2026-12-05 22:12 EST）。決めることの記録は`experiments/exp03_track3_baseline/todo/todo14_design/spec16-2_decisions_2026-12-05.md`（D1〜D7、独立レビューr1への対応R1-M1〜M3・R1-S1〜S7・C1〜C7、N1。2026-12-05 00:52〜21:37 ESTにユーザーが承認）。独立レビューは同じフォルダの`review_spec16-2_r1.md`。13節の項目（E1〜E17）は、このspecを書くときにチャットのClaudeが決め、specの承認とともにユーザーが承認した【決定】。改め1（15節）を2026-12-06 00:27 ESTに承認。
- 背景：TODO14（Figure C）の事前登録（`experiments/exp03_track3_baseline/todo/todo14.md`、commit `1d6c1c2`）11節の「DeltaAIの確かめのjob」（確かめ1〜6）を作り、走らせる。合格は、Anvilへの投入の門（11節の出来事(1)「走らせる前の準備が済んだ」）の一部。起動の道具はspec 16-1（改め1・2）。
- 前提：spec 16-1の改め2（枝`feat/16-1r2-plan-sha-closed`、HEAD `217fb0d`）がmainにmergeされていること。このspecの作業はそのmainから枝を切る。
- 読者：Claude Code（実装）、チャットのClaude（コードのレビュー、CLAUDE.md 2節の手順4）、ユーザー（投入と記録）。
- 使われる場面：DeltaAI（GH200）で1本のjobを走らせ、Figure Cの起動の道具が「変えていない写し」と同じ学習をすること、2つの写しのあいだの差が見込みどおりであること、再生・b̄・別のデータの順の差し替えが正しく効くことを、合否と数だけで確かめる。
- 避けたい失敗：
  1. lossの値（valとtrain）、Aの推定値（probeの値）、段階3のθが、Slurmの標準出力・開いてよいファイル・画面に出ること（todo14.md 10節）。
  2. 比べる2つの側が同じ道具の同じ誤りを共有して、誤りがあるのに合格になること（状態のハッシュの関数の共有など。C4）。
  3. 確かめが、改めの記録なしに事前登録（todo14.md 11節、決定の記録S3・S2・R2-S5・R2-M2・R2-S4）より狭くなること（R1-M1）。
  4. 原因に効かない走らせ直しにDeltaAIの待ち（約2日の例あり）を使うこと（R1-S3）。
  5. 既存のファイル（写し、照合されるファイル、起動の道具、E1のファイル）を変えること。
  6. E1（TODO13）の取り置きを減らすこと（D6）。

## 0. 作るもの（新しいファイルだけ）
1. `scripts/track3_figc_plain.py`：変えていない写しを、seedと決定論のモードだけを置いて起動する道具（以下「plain」。4節）。
2. `scripts/track3_figc_dcheck.py`：sub-runのrun fileを作る命令、記録の状態を出す命令、合否の命令（以下「合否の道具」。5節）。
3. `experiments/exp03_track3_baseline/todo14_deltaai_check.sbatch`：DeltaAIのjob（6節）。
4. `experiments/exp03_track3_baseline/todo14_deltaai_check_submit.sh`：投入の道具（7節）。
5. `experiments/exp03_track3_baseline/todo14_dcheck_plan.json`：確かめ用の計画のJSON（3-4。段階3のθではない、作った値）。
6. `tests/test_figc_dcheck.py`：CPUだけのテスト（9節）。
7. このspec（`specs/exp03/16-2_figc_dcheck.md`）。
8. 決めることの記録`experiments/exp03_track3_baseline/todo/todo14_design/spec16-2_decisions_2026-12-05.md`と、独立レビュー`experiments/exp03_track3_baseline/todo/todo14_design/review_spec16-2_r1.md`（チャットのClaudeが渡すファイルをそのまま入れる）。
- 既存のファイルは1つも変えない。`git diff --stat main`に出るのは、上の9つの新しいファイルだけ。
- 作業の場所：Macの`/Users/issei/Documents/soap-cbs-figc`。枝は`feat/16-2-figc-dcheck`。mainへの`--no-ff`のmergeは、CLAUDE.md 2節の手順4が通った後に、このcloneで行う。
- GPUでは走らせない。jobを出さない（投入は7節の手順でユーザーが行う）。

## 1. 前提（確かめた事実。main `a5568e0`と改め2の枝`217fb0d`）
- 段階3の写し`scripts/track3_sweep37_adapt.py`：境目ごとに`driver.eval_due`（407行）→評価ならval lossをconsoleに出す（422〜423行、`console=True`）→`if read == T: break`（436行）→`driver.before_step`（440行）→1×でないとき勾配に1×÷B_actualを掛ける（457〜459行、決定92）。logは`logs/<uuid>.txt`（263行）、データは`data/fineweb10B/`（285〜286行、371行）で、どちらもcwdからのpath。
- 段階2の写し`scripts/track3_sweep37_tuned.py`：`hooks = cbs.Hooks(...)`（384行）、評価（403行）でval lossをconsoleに出す（418〜419行）、`if step == train_steps: break`（432行）→`hooks.before_step(step)`（436行）。
- `track3_muonh_s3.py`：
  - `fixed`のモード（確かめのjob用）は`MUONH_S3_B`が要り、TはBの倍数、`MUONH_S3_PROBE`の既定はoff（`load_config` 327〜375行）。
  - `ProbeDriver`は`self.model`と`self.optimizers`を持つ（632行）。`before_step`（752〜773行）は、`k_next×I ≤ read < T`ならprobeをしてから、そのstepのbatchを決め、batchが前と違えば`change_steps`にstepを足す。
  - `s3_steps.jsonl`の行（923〜925行）は`step`・`read`・`B_sched`・`B_actual`・`eta`・`betas`・`grad_scale`・`bias_ratio`・`clock_s`・`wall`で、lossを含まない（TRACEのときだけ足す欄があるが、このjobではTRACEを使わない）。
  - `next_batch`（149〜159行）：B_{k+1}＝min(4×, max(B_k, 65,536×ceil(n÷(θ²m)÷64)))。nかmが有限でない、mがNoneか0以下ならB_kのまま。nが0以下でもB_kのまま。
  - probeの点は`k × 131,072,000` tokens（`I_PROBE`）で、`20 read > 3T`かつ`10(T − read) ≥ T`のときだけbatchを変えうる（`eligible`、162〜164行）。
  - `s3_plan_ref.json`（計画のSHA-256、閉じる。692〜694行）を書く。`s3_summary.json`は終わりに書き、`FigcStop`のように途中で止まっても`atexit`で`finished: false`として書く（695・977行）。
  - 閉じるファイル`CLOSED_FILES_S3`（89行）と、開いてよい欄`OPEN_KEYS_S3`（94〜109行。`s3_summary.json`の`probe_status`・`n_usable`・`n_batch_changes`・`batch_change_steps`を含む）。
- `track3_sweep37_cbs.Hooks`は`self.model`とMuonHの`self.opt`だけを持ち、AdamWを持たない（270・283行）。
- `track3_sweep_common.eval_steps(B, K, I)`は`{0, K} ∪ {ceil(m×I÷B) < K}`（184〜186行）。
- 起動の道具（spec 16-1、改め2）：run file（`figc-run/1`）、`check`の`stop_at`・`state_hash`・`save_at`・`patches_off`・`deterministic`、保存は`<run_dir>/figc_saves/step<s:06d>.pt`に`dict(step, model=state_dict, optimizers=[state_dict, …])`、状態のハッシュ`F.state_sha256`（重み・各optimizer・全体）、初期重みのハッシュ`init_weights_sha256`、評価したstep（`figc_evals.json`）、LR・βの行（`figc_lr.jsonl`）、終わり方（`status`）を`figc_launch.json`に書く。止める・保存する包みは、ほかの包みの外側から`before_step`を包む。
- E1のDeltaAIのjob（`experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch`）：期待の値のまとまり（10〜31行）、`module purge`と`CONDA_*`・`PIP_*`・`VIRTUAL_ENV`を外す手順、版とpip freezeのSHA-256とGPUの名前の確かめ、R7の拒む変数。torchrunの出力をSlurmの出力（`#SBATCH --output=logs/%x-%j.out`、7行）にそのまま入れる（406行）。
- 計算した値【計算：run `run_trwznf406fayqckz1dm10hw020`（チャットのClaudeの作業環境、repoの`track3_muonh_s3`・`track3_figc_common`・`track3_sweep_common`の関数を使用）】：
  - T_chk＝301,465,600（13,107,200×23＝131,072×2,300）。probeの点は2つ：k＝1は読んだtoken 131,072,000（1/4×のstep 1,000）、k＝2は262,144,000以上（step 1,000で4×に変わればstep 1,063、変わらなければstep 2,000）。どちらも`eligible`。
  - Aが1つ目の点で4×に変わると：S_A＝1,082、変わったstep 1,000、再生の点の列`0:131072,131072000:2097152`、最後のstepのB_actual 524,288、b̄はb_lo 262,144・b_hi 327,680・n_hi 272・b̄_int 278,619。
  - 2つ目の点で変わると：S_A＝2,019、変わったstep 2,000、点の列`0:131072,262144000:2097152`、b̄はb_lo 131,072・b_hi 196,608・n_hi 562・b̄_int 149,314。
  - 変わらないと：S_A＝2,300、点の列`0:131072`、b̄は131,072（n_hi 0）。
  - S＝1,150のb̄：b_lo 262,144、n_hi 0、b̄_int 262,144。
  - t0＝"0.1"の単純な増加：τ＝[30,146,560, 88,027,956, 145,909,351, 203,790,746]、2倍になるstepは230（→262,144）・451（→524,288）・562（→1,048,576）・617（→2,097,152）、step数664。最初の300 stepで2倍を1回通る。
  - 段階2の写しの元の評価のstep：1/4×・K 400は{0, 400}、1×・K 400は{0, 125, 250, 375, 400}、2×・K 300は{0, 63, 125, 188, 250, 300}、4×・K 300は{0, 32, 63, 94, 125, 157, 188, 219, 250, 282, 300}。

## 2. 確かめと合格の形（todo14.md 11節と、決めることの記録による）
| # | 確かめ | 使うsub-run（3節） | 合格の形（細部は5-3） |
|---|---|---|---|
| 1 | 起動の道具＋写しと、変えていない写し（plain）、同じseed・決定論のモード。段階2の写しは各batch（1/4×・1×・2×・4×）、段階3の写しは適応・単純な増加（決定の記録S3、R1-M1） | `a_300`・`ramp_300`・`q_300`・`x1_300`の各対、`big2_s2`・`big4_s2`の各対 | 比べるstepの状態のハッシュが一致し、両側の保存の全tensorと`param_groups`が`torch.equal`で一致（C4）。起動の道具のrunはすべて、評価したstepが「元の点∪125の倍数」と一致 |
| 2 | 4×と2×で2つの写しを比べる決定論の対（各300 step。R2-S5、D4、R1-S2、R1-M2） | `big2_s2`と`big2_s3`、`big4_s2`と`big4_s3` | step 1の保存で：momentが2の冪の倍率でビット一致、MuonHの行列のparameterがビット一致（4×も2×も）、AdamWのparameterの不一致がすべてepsの効く範囲の中。step 250は記録だけ |
| 3 | 同じseedの初期重みのハッシュが2つの写しで一致（S2） | 起動の道具の同じseedのrunすべて | 1つの値。段階2と段階3の両方を含む |
| 4 | 再生のLR・βをbatchに結びつけ直したrunと、Aがビット単位で同じ学習（S2の3） | `a_after`と`replay_tied`（`a_full`から作る） | 止めたstepの状態のハッシュが一致。`a_after`のbatchの並びが`a_full`と同じ |
| 5 | 再生とb̄の、実際に使ったLR（4つのgroup）とβ（R2-M2、R1-S1） | (1) `bbar_n0`と`bbar_n0_off`、(2) `bbar_full`と`replay_full` | (1) 状態のハッシュが一致、(2) 全stepの`figc_lr.jsonl`の行が一致 |
| 6 | 別のデータの順の組（R2-S4、R1-S4） | `a_300`の対（ずらし0）、`shift_k`と`shift_rot_plain` | ずらし0：確かめ1の`a_300`の対が合格。ずらしk：名前を回したデータでのplainと状態・保存が一致し、評価の行（step 0と500の`step`・`tokens`・`val_loss`）が一致 |

- どれも合否と数（比べたtensor・行の数、等しくなかった数、理由の種類）だけを出す。lossの値・θ・推定値は出さない（todo14.md 10節・11節）。
- 決定の記録S3との違い（C4）：S3は「stepごとのtrain lossの一致」を見るとしたが、lossを閉じるため、状態のハッシュと保存の`torch.equal`に置き換える。S3の比べの相手は「`track3_muonh_s3_check.py det-run`と同じ起動」だったが、plainは状態を見るために`before_step`（段階2の写しでは`cbs.Hooks.__init__`も）を包む（4節）。どちらも12節に限界として書く。

## 3. sub-run
### 3-1. 共通
- seed 0（`rerun_a`の組は1。3-6）、水準`0929`、倍率`1000`、決定論のモード（`check.deterministic: true`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`）、`purpose: "check"`。
- 段階3の写しのrunのTは、確かめ2の`fixed`を除いてT_chk＝301,465,600（R1-S3）。
- runのフォルダ：`<job dir>/<sub-run名>/`。sub-runの写しはこのフォルダをcwdにして走る。中に`data/fineweb10B`（`$PROJECT/data/track3/fineweb10B`へのsymlink。`shift_rot_plain`だけは3-5のフォルダ）を作る。torchrunの標準出力と標準エラーは`<run dir>/console.txt`へ流す（R1-M3）。
- `run_id`は`"<sub-run名>_j<jobid>"`（記録だけ）。ledgerは作らない（R1-S7）。

### 3-2. sub-runの表（`main`の組）
- 道具：L＝起動の道具（`scripts/track3_figc_launch.py`）、P＝plain（4節）。「止める」はrun fileの`check.stop_at`、「保存」は`check.save_at`（Pではplainのrun fileの同じ名前の欄）。ハッシュは`state_hash: true`。

| 段 | 名前 | 道具 | 写し | cond・モード | tokens | steps | 止める | ハッシュ | 保存 | ほか | 確かめ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `a_300` | L | 段階3 | `adapt` | T_chk | null | 300 | ○ | [300] | 計画は3-4 | 1・3・6 |
| 1 | `a_300_plain` | P | 段階3 | `a_300`の環境 | | | 300 | ○ | [300] | | 1・6 |
| 1 | `ramp_300` | L | 段階3 | `ramp` | T_chk | 664 | 300 | ○ | [300] | 計画は3-4、`plan_key: "t0"` | 1・3 |
| 1 | `ramp_300_plain` | P | 段階3 | `ramp_300`の環境 | | | 300 | ○ | [300] | | 1 |
| 1 | `q_300` | L | 段階2 | `q` | 52,428,800 | 400 | 300 | ○ | [300] | | 1・3 |
| 1 | `q_300_plain` | P | 段階2 | `q_300`の環境 | | | 300 | ○ | [300] | | 1 |
| 1 | `bbar_n0` | L | 段階3 | `bbar` | T_chk | 1,150 | 300 | ○ | [] | | 3・5 |
| 1 | `bbar_n0_off` | L | 段階3 | `bbar` | T_chk | 1,150 | 300 | ○ | [] | `patches_off: ["lr"]` | 3・5 |
| 1 | `x1_300` | L | 段階2 | `x1` | 209,715,200 | 400 | 300 | ○ | [300] | | 1・3 |
| 1 | `x1_300_plain` | P | 段階2 | `x1_300`の環境 | | | 300 | ○ | [300] | | 1 |
| 1 | `shift_k` | L | 段階3 | `adapt` | T_chk | null | 800 | ○ | [800] | `start_shard: 25`、計画は3-4 | 3・6 |
| 1 | `shift_rot_plain` | P | 段階3 | `shift_k`の環境 | | | 800 | ○ | [800] | データは3-5 | 6 |
| 1 | `a_full` | L | 段階3 | `adapt` | T_chk | null | なし | × | [] | 計画は3-4。最後まで | 1・3（4・5の元） |
| 2 | `a_after` | L | 段階3 | `adapt` | T_chk | null | s4 | ○ | [] | 3-6 | 3・4 |
| 2 | `replay_tied` | L | 段階3 | `replay` | T_chk | S_A | s4 | ○ | [] | 点の列は3-6、`patches_off: ["lr"]` | 3・4 |
| 2 | `bbar_full` | L | 段階3 | `bbar` | T_chk | S_A | なし | × | [] | 最後まで | 3・5 |
| 2 | `replay_full` | L | 段階3 | `replay` | T_chk | S_A | なし | × | [] | 点の列は3-6。最後まで | 3・5 |
| 3 | `big2_s2` | L | 段階2 | `big2` | 314,572,800 | 300 | なし | × | [1, 250, 299] | 最後まで | 1・2・3 |
| 3 | `big2_s2_plain` | P | 段階2 | `big2_s2`の環境 | | | なし | × | [299] | 最後まで | 1 |
| 3 | `big2_s3` | P | 段階3 | `fixed`、B 1,048,576 | 314,572,800 | | なし | × | [1, 250] | 3-2の注 | 2 |
| 3 | `big4_s2` | L | 段階2 | `big4` | 629,145,600 | 300 | なし | × | [1, 250, 299] | 最後まで | 1・2・3 |
| 3 | `big4_s2_plain` | P | 段階2 | `big4_s2`の環境 | | | なし | × | [299] | 最後まで | 1 |
| 3 | `big4_s3` | P | 段階3 | `fixed`、B 2,097,152 | 629,145,600 | | なし | × | [1, 250] | 3-2の注 | 2 |

- 注：
  - 段階2のcondの`tokens`は`steps`×batchにする（どれも13,107,200の倍数）。`q_300`・`x1_300`のK＝400は、止めるstep 300より長くするため（C7）。
  - 確かめ2の段階3の側（`big2_s3`・`big4_s3`）の写しの環境は、合否の道具がじかに作る：`MUONH_S3_MODE=fixed`、`MUONH_S3_LEVEL=0929`、`MUONH_S3_MULT=1000`、`MUONH_S3_TOKENS`（表のtokens）、`MUONH_S3_B`（表のB）、`MUONH_S3_PROBE=off`、`SWEEP_RECORD=1`、`SWEEP_OUT=<run dir>/sweep`、`TORCHINDUCTOR_CACHE_DIR=<run dir>/inductor_cache`、`TRITON_CACHE_DIR=<run dir>/triton_cache`（T＝300×B。R1-M2）。
  - 確かめ2の段階2の側は、起動の道具のrun（`big2_s2`・`big4_s2`）を兼ねる（R1-M1）。K＝300で最後まで走らせるので、300 stepの後の状態は作れない（止める・保存する包みは`before_step`にあり、写しは最後の境目で`before_step`の前に輪を抜ける。R1-M2）。確かめ1のこの2つの対は、step 299の保存で比べる（13節のE2）。
  - Pのrunの写しの環境は、相手のLのrun fileから`F.copy_env`で作り、`SWEEP_OUT`・`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`だけをPのrunのフォルダに置き換える（R1-S5の2）。
- 走らせる順（C5）：段1の13本を表の順に → 合否の道具の`make-runs --part second`（3-6）→ 段2を表の順に → 段3を表の順に → `verify`。
- 組の最初のsub-run（`main`は`a_300`、`rerun_a`は`a_full`）が3-3の予定どおりに終わらなければ、残りを走らせずに`verify`へ進む（決定論のモードがGH200で動かないなど、残りも同じ理由で落ちる見込みが高いため。13節のE6）。
- それ以外では、1本が予定どおりに終わらなくても、頼らないsub-runは続ける。頼るもの（段2）は3-6の規則で作らない。

### 3-3. 予定どおりの終わり方
- 止めるsub-run：`status`が`stopped_at`で、`stop_step`が表の止めるstep。最後まで走るsub-run：`status`が`finished`。
- 合否での扱い（13節のE8）：
  - 予定どおりに終わった → 比べる。
  - `nonfinite`・`mismatch`・`error`・`copy_exit`（Pでは`error`・`copy_exit`）で終わった → そのsub-runを使う確かめは「不合格」（理由の種類は`subrun <名前> <status>`）。
  - 走らなかった（作られなかった、jobの時間の上限、最初のsub-runの規則で飛ばした）、または時間の上限で止められた → そのsub-runを使う確かめは「未確認」（理由の種類は`subrun <名前> not run`か`time limit`）。

### 3-4. 確かめ用の計画のJSON（D3、D7の4、C7）
- `experiments/exp03_track3_baseline/todo14_dcheck_plan.json`の中身は、次の1行だけ（終わりに改行）：
  `{"theta_muonh_up": "0.001", "t0": "0.1"}`
- θ＝"0.001"：段階3のθではない作った値。n＞0でmが有限・正なら、1つ目のprobeの点で4×（上限）に変わる見込み（x＝n÷(θ²m)÷64が32以上になればよく、n÷mが約0.002以上なら足りる）【推論】。n≦0、mが使えない、probeが`invalid`・`error`なら変わらない（1節）。
- t0＝"0.1"：T_chkで最初の2倍がstep 230（300 stepの中）に来る（1節の計算）。
- 合否の道具は、このファイルの中身が上の1行とバイト単位で同じことを確かめてから使う（違えば止まる）。`plan_path`は、job dirの外のこのファイルの絶対path（`<repoの根>/experiments/exp03_track3_baseline/todo14_dcheck_plan.json`）。

### 3-5. 名前を回したデータ（`shift_rot_plain`、R1-S4の2）
- k＝25（13節のE5）。`<run dir>/data/fineweb10B/`を本物のフォルダとして作り、`$PROJECT/data/track3/fineweb10B`の項目ごとにsymlinkを置く：
  - 学習のshard（`fineweb_train_*.bin`）を名前の順に並べたF[0]…F[102]について、i＜95ならF[i]の名前のlinkはF[(i＋25) mod 95]を指す。95≦iならF[i]自身を指す。
  - それ以外の項目（`fineweb_val_*.bin`など）は同じ名前のものを指す。
  - 学習のshardがちょうど103個でなければ止まる。
- 作った対応（linkの名前→指す先の名前）を`<run dir>/rot_map.json`に書く（開いてよい）。
- 予約のshard（95〜102）とvalは元のファイルを指すので、`cbs.reserved`と`assert_not_reserved`（`resolve()`で比べる）は元のデータと同じに働く【推論：R1-S4の2】。

### 3-6. `a_full`の後に作るsub-run（R1-S6、R1-S3）
- 読むのは`a_full`の開いてよいファイルだけ：`figc_launch.json`の`status`、`sweep/s3_steps.jsonl`の`step`・`read`・`B_sched`・`B_actual`、`sweep/s3_summary.json`の`S3.open_fields`を通った欄。`sweep/summary.json`・`metrics.jsonl`・`s3_alg1.jsonl`・`cbs_probe.jsonl`・`s3_plan_ref.json`・`figc_closed.json`・`logs/`・`console.txt`は開かない。
- 確かめ：`status`が`finished`、`s3_steps.jsonl`の行がstep 0から1つずつで、最後の行の`read`＋`B_actual`がT_chk。どれかが外れたら段2を作らない（確かめ4と5の(2)は3-3の規則で「不合格」か「未確認」）。
- S_A＝行の数。変わったstep＝`B_sched`が前の行と違う最初のstep（step 0を除く）。`s3_summary.json`の`batch_change_steps`の最初の値と同じであること（違えば止まる）。
- 点の列＝`F.replay_points(行)`。s4＝min(変わったstep＋50, S_A−1)。
- 変わったstepがあれば`a_after`と`replay_tied`を作る。なければ作らず、確かめ4は「未確認」で、理由に`s3_summary.json`の`probe_status`（ok・invalid・no_estimate・errorの数）・`n_usable`・`n_batch_changes`を出す（R1-S3の2）。
- `bbar_full`（steps＝S_A）と`replay_full`（点の列、steps＝S_A）は、変わったstepがなくても作る。
- 作ったrun fileのSHA-256を`<job dir>/subruns.json`に足す。画面には、S_A・変わったstep・s4・点の列・作ったsub-runの名前だけを出す（todo14.md 10節で見てよいもの）。
- `rerun_a`の組（R1-S3の3・4）：確かめ4が「未確認」のとき、ユーザーの承認とD6の確かめを経て出す別のjob。sub-runは`a_full`（段1）と`a_after`・`replay_tied`（段2）だけで、seedは1、θは同じ。`verify`は確かめ4と、そのsub-runについての確かめ1（評価のstep）・3（seed 1の組）だけを出す。

## 4. plain（`scripts/track3_figc_plain.py`、D2、R1-S5）
- 呼び方：`torchrun --standalone --nproc_per_node=1 scripts/track3_figc_plain.py --run-file <path>`。引数はこれだけ。
- run file（JSONのobject 1つ。ほかの欄は拒む。読み込んだバイト列のSHA-256を記録する）：

| 欄 | 型 | 規則 |
|---|---|---|
| `schema` | 文字列 | `"figc-plain/1"` |
| `stage` | 整数 | 2か3。写しは段階3なら`scripts/track3_sweep37_adapt.py`、段階2なら`scripts/track3_sweep37_tuned.py` |
| `env` | 文字列→文字列のobject | 写しの変数。鍵は`MUONH_`か`SWEEP_`で始まるものと`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`だけ。`SWEEP_OUT`＝`<run_dir>/sweep`、`TORCHINDUCTOR_CACHE_DIR`＝`<run_dir>/inductor_cache`、`TRITON_CACHE_DIR`＝`<run_dir>/triton_cache`が要る。`SWEEP_SAVE_STEPS`・`SWEEP_SAVE_DIR`・`MUONH_S3_TRACE`・`MUONH_S3_NORMALIZE`は拒む |
| `seed` | 整数 | 0以上2⁶³未満（boolは拒む） |
| `run_dir` | 文字列 | 絶対path。起動の時点であるフォルダで、中に`sweep`・`figc_plain.json`・`figc_saves`がないこと |
| `stop_at` | 整数かnull | 1以上 |
| `state_hash` | bool | `true`なら`stop_at`が要る |
| `save_at` | 整数の並び | 昇順、重なりなし、1以上、`stop_at`があればそれ以下 |
| `deterministic` | bool | |
| `made_from` | objectかnull | 相手の起動の道具のrun fileの`{"run_file": 絶対path, "sha256": …}`。`big2_s3`・`big4_s3`はnull |

- 順：
  1. 引数とrun fileの検査。誤りなら何も作らずに終了コード2。
  2. 環境の確かめ（起動の道具の6-1の3と同じ）：`MUONH_*`・`SWEEP_*`・`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`が環境にあれば拒む。`WORLD_SIZE`が`1`。`deterministic`なら`CUBLAS_WORKSPACE_CONFIG`が`:4096:8`、そうでなければないこと。違えば終了コード2。
  3. `<run_dir>/figc_plain.json`を新しく作り（`"x"`）、`status: "running"`を書く。
  4. `env`を`os.environ`に入れる。ここまでtorchを読み込まない。
  5. torchを読み込み、`deterministic`なら`torch.use_deterministic_algorithms(True, warn_only=False)`、`torch.manual_seed(seed)`。
  6. `scripts/`をpathの先頭に入れ、`track3_muonh_s3`・`track3_sweep_common`・`track3_sweep37_cbs`を読み込む。段階3なら`S3.ProbeDriver`を一度参照して作らせる。
  7. 包み（`stop_at`か`save_at`があるときだけ。ほかの関数・クラスは何も替えない）：
     - 段階3：`S3.ProbeDriver.before_step`を包む。step sの初めに、sが`save_at`にあれば保存し、sが`stop_at`なら（`state_hash`なら状態のハッシュを記録して）止める。そのあと元を呼ぶ。modelとoptimizerは`self.model`・`self.optimizers`から取る。
     - 段階2：`cbs.Hooks.__init__`を包み、元の後に渡された`model`と`optimizers`を持つだけ（R1-S5の1）。`cbs.Hooks.before_step`を段階3と同じように包む。
     - 保存の形・場所・状態のハッシュは起動の道具と同じ（`<run_dir>/figc_saves/step<s:06d>.pt`に`dict(step=s, model=…, optimizers=[…])`、新しいファイルにだけ書き`fsync`、書いた後にSHA-256。ハッシュは`F.state_sha256`）。止める例外は`BaseException`を継ぐ。
  8. `sys.argv = [写しのpath]`、`runpy.run_path(写しのpath, run_name="__main__")`。
  9. 終わり方を受け取り、`figc_plain.json`を書き直す（`os.replace`）。`torch.distributed`が初期化されたままなら`destroy_process_group()`。
- 終わり方と終了コード：写しが最後まで走った→`finished`・0。止めた→`stopped_at`・0。写しの`SystemExit`→`copy_exit`・そのコード（整数でなければ1）。ほかの例外→`error`（型の名前だけ）・1（記録の後に投げ直す）。
- `figc_plain.json`（schema `"figc-plain-record/1"`）：run fileのpath・SHA-256・中身、写しのpathとSHA-256、`track3_figc_plain.py`・`track3_figc_common.py`・`track3_muonh_s3.py`・`track3_sweep_common.py`・`track3_sweep37_cbs.py`・`track3_muonh_hparams.py`・`track3_muonh_composite.py`のSHA-256、入れた変数、入れた包みの一覧、seed、`torch.initial_seed()`、決定論のモード、状態のハッシュ、保存のpathとSHA-256、`status`、`stop_step`、`copy_exit`、`error`、終了コード、torchの版、hostname、始めと終わりの時刻。書く前に`F.dumps_guarded`を通す（lossの鍵・`plan_sha256`の鍵を拒む）。
- 画面に出すのは、状態・step・SHA-256・pathだけ。
- 評価の点・初期重みのハッシュ・有限でないlossでの止め・seed以外の差し替えは入れない（変えていない写しに近づけるため。D2）。

## 5. 合否の道具（`scripts/track3_figc_dcheck.py`）
- 命令は4つ。どれも、lossの値・θ・推定値を、画面・開くファイル・例外の文に出さない（R1-M3の4、C5）。
- `make-runs --job-dir <dir> --set main|rerun_a --seed <n> --part first|second --data <dir>`：
  - `first`：組の段1と段3のsub-runについて、runのフォルダ（`data/fineweb10B`のlinkか3-5のフォルダを含む）とrun file（`<job dir>/runs/<名前>.json`）を作り、`<job dir>/subruns.json`（名前・道具・段・順・run fileのpathとSHA-256・runのフォルダ・使う確かめ）を書く。3-4のファイルを確かめる。`--set main`はseed 0、`rerun_a`はseed 1でなければ止まる。
  - `second`：3-6。
  - 作ったrun fileは、その場で起動の道具の`F.load_run`、plainの検査に通す（通らなければ何も足さずに終了コード2）。
  - 終了コード：0 作った（`second`で変わったstepがなかった場合を含む）、2 検査で止まった、3 `second`で`a_full`が予定どおりに終わっていない（段2は作らない）。
- `list --job-dir <dir> --phase 1|2|3`：その段のsub-runを順に、1行に「名前 道具 run file runのフォルダ」で出す（jobのscriptが読む）。
- `status --run-dir <dir>`：`figc_launch.json`か`figc_plain.json`の`status`と終了コードだけを1行で出す（ないときは`status none`）。
- `verify --job-dir <dir> --out <json> --closed-out <json> --job-id <id> --job-name <name> --commit <hash> --gpu <name> --versions <json> [--tree-changed <note>]`：5-3の合否を出す。

### 5-1. 読んでよいもの・読まないもの
- 読んでよい：起動の道具の`figc_launch.json`・`figc_evals.json`・`figc_lr.jsonl`、plainの`figc_plain.json`、保存（`figc_saves/`）、写しの`s3_steps.jsonl`・`s3_summary.json`（`S3.open_fields`を通った欄だけ）、`rot_map.json`、`subruns.json`、run file。
- 確かめ6の(3)だけ、`shift_k`と`shift_rot_plain`の`sweep/metrics.jsonl`の評価の行を読み、2つが等しいかだけを使う（値は出さない。D5）。
- 読まない：ほかの`metrics.jsonl`、`summary.json`、`s3_alg1.jsonl`、`cbs_probe.jsonl`、`s3_plan_ref.json`、`figc_closed.json`、`logs/`、`console.txt`。

### 5-2. 比べ方の部品
- 状態のハッシュ：`state_sha256`の`model`・`optimizers`・`all`がすべて等しい。
- 保存の比べ（`torch.equal`、C4）：modelの`state_dict`の鍵の並びが同じで全tensorが等しい。optimizerの数・`state`の鍵が同じで、`state`の全tensorが等しく、tensorでない値がJSONとして等しい。`param_groups`がJSON（`sort_keys=True`、数でないものは`repr`）として等しい。`step`が等しい。比べたtensorの数と等しくなかった数を数える。
- 環境の同じ（R1-S5の2）：Pの`env`が、相手のLの記録の`copy_env`と、3つのpathの鍵を除いて等しい。seedと決定論のモードが等しい。
- 評価したstep（確かめ1）：起動の道具の各runの`figc_evals.json`の`eval_steps`が、次の並びと等しい。
  - 段階2：`sorted(set(sweep.eval_steps(B, K, 65,536,000)) ∪ {0, 125, 250, … < K})`のうち、止めたrunは止めたstep以下、最後まで走ったrunはすべて。
  - 段階3：境目のstep s（0から、止めたrunは止めたstepまで、最後まで走ったrunはS_Aまで）ごとに、そのrunの`s3_steps.jsonl`から境目のread（行のreadと、最後の行のread＋B_actual）を求め、`TokenPoints(T, 65,536,000, end=True)`の規則で真になるsか、125の倍数のsを集めたもの。

### 5-3. 確かめごとの合否
- 確かめ1：6つの対（`a_300`・`ramp_300`・`q_300`・`x1_300`は止めるstep 300、`big2_s2`・`big4_s2`は最後まで）。両側が予定どおりに終わり、止める対は状態のハッシュが等しく、比べるstep（止める対は300、最後まで走る対は299）の保存が5-2で等しく、環境が同じ。あわせて、起動の道具のすべてのrunの評価したstepが5-2と等しい。
- 確かめ2（D4、R1-S2、R1-M2）：`big2_s2`と`big2_s3`（c＝1/2）、`big4_s2`と`big4_s3`（c＝1/4）。両側が`finished`。cは段階3の写しが勾配に掛ける1×÷B。step 1の保存で：
  1. momentの倍率：AdamWの`exp_avg`は段階2の値×c、`exp_avg_sq`は×c²、MuonHの`momentum`は×cと`torch.equal`（2の冪の掛け算なので丸めがない）。倍率を掛けた値の絶対値が0より大きく`torch.finfo(dtype).tiny`より小さい要素は別に数え、そこだけの不一致は不合格にしない。
  2. MuonHの行列のparameter（`blocks.`で始まる2次元のtensor）は、4×も2×も`torch.equal`。外れたら不合格で、実装の誤りか計算の前提（bf16の経路）の誤りかを切り分けるまで止める（R1-S2）。
  3. AdamWのparameter（embed・head・1次元のtensor）：等しくない要素が、すべて段階2の側で√v̂＜2×2²⁴×eps_effの中。v̂＝`exp_avg_sq`÷(1−β2)をfloat64で計算し、β2は段階2の保存の`param_groups`から取る。eps_eff＝eps×max(1, 1/c)（epsは段階2の保存の値）。閾値は4×で約1.342×10⁻²、2×で約6.711×10⁻³。等しくない要素の数と割合を出す。
  4. `param_groups`：`betas`・`eps`・`weight_decay`・`mu`・`cooldown_frac`が等しい。AdamWの3つのgroupの`lr`・`initial_lr`が等しい。MuonHのgroupの`lr`・`initial_lr`は、4×で等しく、2×で相対の差δが0＜δ＜2×10⁻⁶（見込み約1.733×10⁻⁶。δは記録する。13節のE10）。`state`の`step`が等しい。
  5. 記録だけ：step 250の保存の、tensorごとの等しくない要素の数（`dcheck.json`）と相対差の最大（閉じたファイル`--closed-out`、権限600。13節のE11）。
- 確かめ3：起動の道具のrunのうち、seedが組のseedで、`init_weights_sha256`が記録されたものすべてで値が1つ。段階2と段階3のrunを1本以上ずつ含む。数を出す。
- 確かめ4：`a_full`が`finished`で変わったstepがあり、`a_after`と`replay_tied`が予定どおりs4で止まった。`a_after`の`s3_steps.jsonl`の行（`step`・`read`・`B_sched`・`B_actual`）が、s4より前で`a_full`の同じ行と等しい（13節のE9）。2つの状態のハッシュが等しい。変わったstepがなければ「未確認」（3-6の理由つき）。
- 確かめ5：(1) `bbar_n0`と`bbar_n0_off`が予定どおりstep 300で止まり、状態のハッシュが等しい。`bbar_n0`の`figc_lr.jsonl`が300行（step 0〜299）で、`bbar_n0_off`にはない。(2) `bbar_full`と`replay_full`が`finished`で、どちらの`figc_lr.jsonl`もS_A行（step 0〜S_A−1）、行がJSON（`sort_keys=True`）として1つずつ等しい。2つの記録の`bbar`の値が等しい。
- 確かめ6：(1) 確かめ1の`a_300`の対が合格（ずらし0。R1-S4の5）。(2) `shift_k`と`shift_rot_plain`が予定どおりstep 800で止まり、状態のハッシュが等しく、step 800の保存が5-2で等しく、環境が同じ。`shift_k`の記録の`start_shard`が25で`n_T`が記録されている。`rot_map.json`が3-5の規則どおりで、各linkの`realpath`がそれと合う。(3) 2つの`metrics.jsonl`の評価の行のうち、step 0と500の行が両側に1つずつあり、`step`・`tokens`・`val_loss`の欄が等しい（`train_time_s`は比べない）。
- まとめの終了コード（D5、C5）：すべて合格なら0。どれかが不合格なら1（未確認があっても1）。不合格がなく、未確認か走らなかったsub-runがあれば2。`--tree-changed`が渡されたら、すべての確かめを「未確認」（理由`tree changed`）にして2。
- 出力：画面にはjob・組・確かめごとに1行（合否、数、理由の種類）。`--out`（`dcheck.json`、schema `"figc-dcheck/1"`）には、job id・job名・組・commit・hostname・GPU・版・始めと終わりの時刻、道具のSHA-256、sub-runごとの名前・道具・run fileのSHA-256・`status`・終了コード・記録の始めと終わりの時刻、3-6の値（S_A・変わったstep・s4・点の列、なければ原因の種類）、確かめごとの合否・数・理由の種類、まとめの合否と終了コード。`--closed-out`（`dcheck_closed.json`）は新しいファイルにだけ、権限600で書く。どちらも`F.dumps_guarded`を通す（閉じたファイルは`F.dumps_closed`）。

## 6. jobのscript（`experiments/exp03_track3_baseline/todo14_deltaai_check.sbatch`、D1）
- E1のjob（1節）と同じ形：`#SBATCH --partition=ghx4`、`--account=bjyc-dtai-gh`、`--gpus-per-node=1`、`--cpus-per-task=16`、`--mem=100g`、`--output=logs/%x-%j.out`、`--no-requeue`、`--signal=B:USR1@1500`。期待の値のまとまりは、E1のjobと同じ値（テストで照らす）。`module purge`、`CONDA_*`・`PIP_*`・`VIRTUAL_ENV`を外す、WANT_PYのbinをPATHの先頭に、`PYTHONNOUSERSITE=1`、`LD_LIBRARY_PATH`・`CC`・`CXX`を外す、を同じ順で行う。
- 入力（`--export`）：`SUBMIT_COMMIT`（40桁）、`CAP_MIN`（分）、`DCHECK_SET`（`main`か`rerun_a`）、`DCHECK_SEED`（`main`は0、`rerun_a`は1）。job名は`main`で`exp03-todo14-dcheck`、`rerun_a`で`exp03-todo14-dcheck-r1`でなければ止まる。
- 拒む変数（E1のR7と同じ）：`TORCHDYNAMO_*`・`TORCH_COMPILE_*`・`TORCHINDUCTOR_*`・`NVIDIA_TF32_OVERRIDE`・`WANDB_MODE`・`PYTHONPATH`。外す変数：投入した端末から来た`SWEEP_*`・`MUONH_*`・`PROBE_*`・`CMP_*`・`CUBLAS_WORKSPACE_CONFIG`・`TRITON_CACHE_DIR`（`TRITON_CACHE_DIR`は改め1。外したときは、外したことと元の値をSlurmの標準出力に1行で書く）。
- 走らせる前の確かめ（どれかが外れたら何も作らずに止まる）：
  1. 木：`$HOME/soap-cbs-figc`の根、clean、HEAD＝`SUBMIT_COMMIT`。
  2. `third_party/modded_nanogpt/SHA256SUMS`、`$PROJECT/data/track3/manifest_103.json`のSHA-256、データのフォルダ。
  3. `$PROJECT`、`uname -m`、`SLURM_CLUSTER_NAME`、`SLURM_CPUS_ON_NODE`、時間の上限＝`CAP_MIN`（`squeue -h -j <job> -o %l`）。
  4. 版（torch・CUDA・cuDNN・NCCL・Triton）、pip freezeのSHA-256、GPUの名前。
  5. job dir `$PROJECT/runs/exp03/figc/<job名>_j<jobid>/`がないこと。`df -Pk $PROJECT`の空きが、`main`で60,000,000,000バイト、`rerun_a`で10,000,000,000バイトより多いこと（13節のE7）。
- 走らせる部分：
  1. job dirを作り、pip freezeを`<job dir>/pip_freeze.txt`に、`nvidia-smi`の記録（30秒ごと）を`<job dir>/gpu_memory.csv`に。
  2. `make-runs --part first`。
  3. 段1・段2・段3を順に。sub-runごとに`(cd <run dir> && exec env CUBLAS_WORKSPACE_CONFIG=:4096:8 <torchrun> --standalone --nproc_per_node=1 <repo>/scripts/<道具> --run-file <run file>) > <run dir>/console.txt 2>&1`（R1-M3の1）。始まりと終わりに、Slurmの標準出力へ「名前、始めの時刻、終わりの時刻、torchrunの終了コード、`status`（合否の道具の`status`）」の行だけを出す。段1の後に`make-runs --part second`（出力の行をそのまま出す）。
  4. 最初のsub-runの規則（3-2）とUSR1：USR1を受けたら、走っているtorchrunの子にSIGTERMを送り、残りのsub-runを走らせず、それぞれ「not run (time limit)」の行を出す。
  5. HEADと木をもう一度確かめる（E1と同じ。変わっていたら`verify`に`--tree-changed`を渡す）。
  6. `verify`。出力の行をそのまま出す。jobの終了コードは`verify`の終了コード。
- Slurmの標準出力に出すのは、sbatch自身の行（環境・版・確かめ・sub-runの始まりと終わり・`status`）と、合否の道具の行だけ（R1-M3の2）。写し・起動の道具・plainの出力は`console.txt`だけに行く。
- `DRY_RUN=1`：ログインノードでも走る。確かめ（GPUがないときの扱いはE1と同じ）と、`make-runs --part first`を一時フォルダに作って検査し、sub-runの表とコマンドを出し、一時フォルダを消して終わる（最後の行は`DRY_RUN: nothing was run`）。job dir・保存・runは作らない。

## 7. 投入の道具（`experiments/exp03_track3_baseline/todo14_deltaai_check_submit.sh`）と予算（D6）
- 呼び方：DeltaAIのログインノードで、`~/soap-cbs-figc`の根から`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo14_deltaai_check_submit.sh main|rerun_a`。
- 拒む（何も出さずに終了コード2）：今のフォルダが`$HOME/soap-cbs-figc`の根でない・cleanでない・HEADが`origin/main`にない、`uname -m`が`aarch64`でない、`PROJECT`がない、端末に拒む変数（6節のR7の変数と`SWEEP_*`・`MUONH_*`・`PROBE_*`・`CMP_*`・`CUBLAS_WORKSPACE_CONFIG`・`TRITON_CACHE_DIR`〔改め1〕・`SUBMIT_COMMIT`・`CAP_MIN`・`DCHECK_*`）がある、同じjob名のjobが待ち行列にある、WANT_PYが走らない。
- `--time`と`CAP_MIN`：`main`は`12:45:00`・765、`rerun_a`は`03:15:00`・195（11節）。
- 出すもの（答えを聞く前）：HEAD、`squeue --me`、`accounts`の`bjyc-dtai-gh`の行、E1の使った量（`sacct -X -n -P -S 2026-12-01 -o JobName,ElapsedRaw`で、名前が`exp03-todo13-`で始まるjobの経過時間の和、GPU時間）、Figure CのDeltaAIの使った量（同じく`-S 2026-12-05`で`exp03-todo14-`）、Figure Cの走っている・待っているjobの時間の上限の和（`squeue --me -h -o "%j %l"`の`exp03-todo14-`）、このjobの`--time`、D6の左辺L＝max(0, 300−E1の使った量)＋Figure Cの使った量＋Figure Cの走っている・待っているjobの上限＋このjobの`--time`（GPU時間）、`sbatch`の行。lossの値は出さない。
- 比べ（D6、C3）：`accounts`の出力の形を確かめていないので【未確認】、道具はLと`accounts`の行を並べて出すだけにし、L≦残りの比べは、ユーザーが`DRY_RUN=1`の出力をチャットに貼り、チャットのClaudeが確かめる（13節のE16）。成り立たないときは出さずにユーザーに聞く。E1の取り置きは減らさない。左辺の「Figure Cの使った量」は`accounts`の残りからすでに引かれているので二重に数える（安全側）。`accounts`の表示が遅れるなら、基準の時点の残り−基準の後のこのaccountの全jobのsacctの和で残りを数える（C3）。
- `DRY_RUN=1`はそこで止まり、何も出さない。そうでなければ1行を読み、`yes`だけが出す。
- `sbatch`の行：`--job-name=exp03-todo14-dcheck`（`rerun_a`は`-r1`）、`--time`、`--comment="<HEAD> figc dcheck <組>"`、`--output=logs/%x-%j.out`、`--export=ALL,SUBMIT_COMMIT=<HEAD>,CAP_MIN=<分>,DCHECK_SET=<組>,DCHECK_SEED=<0か1>`。出す`sbatch`の行を入れる配列の名前に`LINES`・`COLUMNS`を使わない（spec 15-1の13-1）。

## 8. 記録と閉じるもの（D7、R1-M3、R1-S7、C6）
- 閉じるもの（開かない、消さない、DeltaAIのjob dirに残す）：写しの`metrics.jsonl`、`sweep/summary.json`、`s3_alg1.jsonl`・`cbs_probe.jsonl`、`s3_plan_ref.json`、`figc_closed.json`、`logs/<uuid>.txt`、`console.txt`、保存（`figc_saves/`）、`dcheck_closed.json`。例外：sub-runが失敗したときの原因の切り分けでは、そのrun自身の`console.txt`だけを見てよい（todo14.md 10節。誰が・いつ・何を見たかをnotebookに書く）。
- 開いてよいもの：Slurmの標準出力、`dcheck.json`、`subruns.json`、run file、`figc_launch.json`・`figc_evals.json`・`figc_lr.jsonl`・`figc_plain.json`、`s3_steps.jsonl`、`s3_summary.json`の開いてよい欄、`rot_map.json`、`pip_freeze.txt`、`gpu_memory.csv`。
- ledgerは作らない（R1-S7）。確かめのjobの記録は`figc_launch.json`・`figc_plain.json`・`dcheck.json`。前例（spec 11-4a 7.3、決定113：sub-runごとにledger）と違う扱いで、CLAUDE.md 4.4の2（ledgerの必須の欄）は当てはまらない。理由：確かめのrunは合否だけを出し、結果の数を報告しない。Figure Cのledgerの道具（16-3）を待つと、Anvilの保守のあいだに確かめを済ませる計画が崩れる。
- W&Bには送らない（lossを閉じるため。todo14.md 10節。13節のE12）。
- repoに入れるもの：`dcheck.json`を、DeltaAIからMacへ写し（`~/soap-cbs-figc`はpullだけ。C6）、Macで`experiments/exp03_track3_baseline/results/todo14_dcheck.json`（`rerun_a`は`todo14_dcheck_rerun1.json`）としてcommitする。
- notebook：投入・終わり・合否・費用（`sacct`の経過時間）を、その日のnotebookのFigure Cの節に書く（チャットのClaudeが下書き、ユーザーがcommit）。
- Anvilへの投入の門（todo14.md 11節の(1)のうち、この確かめの分）：`main`のjobで確かめ1・2・3・5・6が合格し、確かめ4が合格。`main`の確かめ4が「未確認」（不合格ではない）で、`rerun_a`のjobの確かめ4（とそのsub-runの確かめ1・3）が合格したときも門を通る。どれかが不合格なら、原因を切り分け（CLAUDE.md 9節）、直す案をspecの改めとしてユーザーに出す。直した後のjobは、D6の確かめとユーザーの承認を経て出す。

## 9. CPUのテスト（`tests/test_figc_dcheck.py`）
- GPUを使わない。作り物のshardは`tests/test_muonh_s3.py`、jobのscriptと投入の道具の`DRY_RUN`は`tests/test_e1_deltaai.py`の`Tree`（偽のコマンド）と同じ作り方にならう。
1. `make-runs --part first`（`main`と`rerun_a`）：作るsub-runの名前・順・段が3-2・3-6のとおり。Lのrun fileが`F.load_run`を通り、欄の値が3-2の表のとおり（`tokens`・`steps`・`stop_at`・`save_at`・`patches_off`・`start_shard`・`plan_path`・`plan_key`・seed）。Pのrun fileがplainの検査を通り、`env`が相手の`F.copy_env`とpathの3つの鍵を除いて等しい。`big2_s3`・`big4_s3`の`env`が3-2の注のとおりで、`S3.load_config`（`argv=[…]`、まだない`SWEEP_OUT`）に通すと`fixed`・B・Tが意図どおり。`ramp_300`のsteps 664が`S3.simple_schedule`・`simple_next`で数えた値と同じ。`bbar_n0`のn_hiが0。3-4のファイルの中身が違うと止まる。`rerun_a`でseedが1でないと止まる。
2. `make-runs --part second`：作り物の`a_full`の記録（変わるのがstep 1,000、2,000、変わらない）から、S_A・変わったstep・s4・点の列・作るsub-runが1節の計算と同じ。`a_full`が`finished`でない、行が飛ぶ、最後のreadがT_chkでない、`batch_change_steps`と合わない、のとき段2を作らない（終了コード3か2）。閉じるファイル（`summary.json`・`metrics.jsonl`・`s3_alg1.jsonl`・`cbs_probe.jsonl`・`s3_plan_ref.json`・`figc_closed.json`・`console.txt`）を開かない（`open`を見張って、開こうとしたら失敗させる）。
3. 名前を回したデータ（3-5）：作り物の103個の学習のshardと2つのvalで、linkの対応、`resolve()`の結果、`rot_map.json`。103個でなければ止まる。
4. plain：run fileの規則（拒む欄・型・鍵・path・`stop_at`と`save_at`の規則）、環境の確かめ、包み（段階3の`before_step`で保存してから止める・ハッシュ、段階2の`Hooks.__init__`がoptimizerを受け取るだけ）、包むのが`stop_at`・`save_at`があるときだけで、ほかの属性を替えない（入れる前と後でモジュールとクラスの属性を比べる）、記録にlossの鍵と`plan_sha256`の鍵がない、終了コード。
5. `verify`：作り物のjob dir（小さなtensorの作り物の保存、作り物の記録）ですべて合格。確かめごとに1つずつ壊すと、その確かめだけが不合格になる。3-3の分類（`error`→不合格、走らなかった→未確認）。終了コードの優先（不合格と未確認が両方なら1）。`--tree-changed`で2。
6. 確かめ2の部品：倍率を正しく掛けたmomentが合格、1 ulp違うと不合格、正規の数の下の要素は別に数える。AdamWのepsの範囲の規則。D4の模擬：float32で200万通りの乱数（sを10⁻⁶〜10⁻⁰·⁵の対数一様、mを正規分布）で、fused AdamWのstep 1の更新を、段階2の側（勾配g）と段階3の側（勾配c×g）で計算し、食い違う要素の√v̂がすべて閾値の中にあること（c＝1/2・1/4と、前例のc＝4）。
7. 評価したstepの並び（5-2）：段階2と段階3（作り物の`s3_steps.jsonl`、止めたrunと最後まで走ったrun）。
8. 目印の値（R1-M3の4、前例spec 11-4aの8節の11）：閉じるファイルに目印の値（例：`val_loss`に3.14159265、推定値の欄に2.71828182、`plan_sha256`に作り物のSHA-256）を入れた作り物のjob dirで、`make-runs`・`list`・`status`・`verify`の画面の出力・`dcheck.json`・例外の文に、目印が現れない。確かめ6の(3)で`val_loss`が違うとき、不合格の理由に値が入らない。
9. jobのscript：期待の値のまとまりがE1のjobと同じ値。`DRY_RUN`が計算ノードとログインノードで通り、最後の行が`DRY_RUN: nothing was run`。違うarch・クラスタ名・`$PROJECT`・CPUの数・版・manifest・job名と組の食い違い・組とseedの食い違いで止まる。torchrunのコマンドが`console.txt`へ流す形であること（出力の行で確かめる）。jobの環境に`TRITON_CACHE_DIR`があると、外したことの行を出して先へ進み、sub-runのコマンドの環境に残らないこと（改め1）。
10. 投入の道具：`DRY_RUN`の出力（D6の数、`sbatch`の行1本、`DRY_RUN: nothing was submitted`）、拒むもの（端末の`TRITON_CACHE_DIR`を含む。改め1）、`yes`でないときに何も出さないこと。

## 10. 受け入れの条件と報告
1. `pytest tests/test_figc_dcheck.py`がすべて通る。既存の`tests/test_figc_launch.py`・`tests/test_muonh_s3.py`・`tests/test_sweep37_adapt.py`・`tests/test_sweep37.py`・`tests/test_e1_deltaai.py`も通る。
2. `git diff --stat main`に出るのが0節の9つの新しいファイルだけ。
3. 報告に書くもの：テストの出力（件数と所要時間）、2の出力、新しいファイルのSHA-256、このspecと違うことをした所（あれば理由）、実装の途中で分かった問い。
4. GPUでは走らせない。jobを出さない。pushの前で止まる（ユーザーが「pushしてよい」と言ってから）。

## 11. 時間とディスクの見込み（C2）
- 見込み【計算：run `run_fzmgkbtecvg6yr5bw4h56zzgt1`。前提はどれも【推測】：時間はBridges-2のH100の表（`S3.T_STEP`）、決定論のモードで2倍（前例の仮定）、sub-runごとの起動とcompile 180秒、評価1回15秒、probe 1回120秒、保存1回15秒、`verify` 900秒】：
  - `main`：Aが1つ目の点で変わると約8.9時間、2つ目の点で変わると約9.4時間（決定論の2倍を入れない学習だけでは約3.1時間）。`--time`＝9.44時間×1.3＋15分≒12.5時間→15分単位に切り上げて`12:45:00`（D6）。
  - `rerun_a`：約2.2時間→×1.3＋15分≒3.1時間→`03:15:00`。
- todo14.md 18節の「GPU 1〜3時間【推測】」より長い。R1-M1・S1・S3・S4で足したsub-runと、決定論の2倍の仮定による。D6の確かめで予算に入るかを見る。GH200の速さと決定論の倍率は【未確認】。
- ディスク：保存22回×1.38 GB（E1のjobの1回の値）≒30.4 GB。compileのcacheとlogの分を見て、空き60 GBを求める【推測】。`rerun_a`は保存がなく10 GB。

## 12. 限界（C1、C4）
- GPUを通るのは、batchが1回だけ1/4×→4×に変わる並び（小さいθで1つ目の点で上限へ跳ぶ）、単純な増加の最初の2倍、n_hi＝0のb̄、T_chkの短いrunだけ。途中のbatch（1/2×・1×・2×のAの並び、βの内挿の多くの値）、何回もの変わり目、本当のT（probe 12〜41回、shard 18〜56個、大きいずらしk）は通らない。`bbar_full`・`replay_full`は最後の端数のstepと補助のLRの下がり方を通る。
- 結果はGH200でのビット一致で、AnvilのH100へは移らない（AnvilのH100は、jobごとの短い確かめ〔todo14.md 11節〕が受け持つ）。段階3の写しを決定論のモードでDeltaAIで走らせた記録はない【未確認】。
- 状態のハッシュは、比べる両側が同じ関数（`F.state_sha256`）を使う。関数の抜けは両側で同じに抜けるので、確かめ1と6の対では、比べるstepの保存を`torch.equal`で独立に比べる（C4）。確かめ4と5(1)は起動の道具どうしの比べで、ハッシュだけで比べる。
- 決定の記録S3との違い：stepごとのtrain lossの一致を状態のハッシュと保存の比べに置き換えた。比べる相手は`det-run`ではなく、`before_step`（段階2では`Hooks.__init__`も）を包むplain。包みが学習を変えないことは、16-1のCPUのテストと、確かめ1で起動の道具（多くの差し替えを入れる）とplain（止める・保存するだけ）が一致することで間接に支える【推論】。
- 確かめ2の段階2の側は起動の道具のrunを兼ねる（R1-M1）。確かめ1でこの起動の道具＝plainが示されれば、確かめ2の比べの意味は変わらない【推論：レビューr1】。
- 確かめ5の(2)の行は、作りの上で同じ関数に同じ入力を入れた結果で、上書きが実機の正しいgroupに入ることは(1)で支える（R1-S1）。
- 確かめ4で、Aのprobeの点で推定が使えないとbatchが変わらず「未確認」になりうる（R1-S3）。2つの点のどちらでも変わらなければ、seed 1で1回だけ走らせ直す（3-6）。

## 13. このspecを書くときに決めたこと【決定】（2026-12-05 22:12 EST、specの承認とともにユーザーが承認）
- E1 確かめ1と6の対では、状態のハッシュに加えて、比べるstepの保存を両側で取り、`torch.equal`で独立に比べる（C4の案を採る）。費用は保存22回・約30 GB・数分。採らない案：ハッシュだけで比べる（ディスクは要らないが、関数の抜けを捕まえられない）。
- E2 段階2の2×・4×の確かめ1は、step 299の保存で比べる（K＝300で最後まで走らせるため。300 stepの後の状態は作れない）。起動の道具の側は[1, 250, 299]、plainの側は[299]を保存する。採らない案：step 250で比べる（保存が減るが、事前登録の「300 step」から50 step離れる）。
- E3 `q_300`・`x1_300`のK＝400（tokens 52,428,800・209,715,200）。止めるstep 300より長く、tokensが13,107,200の倍数になる小さい値。
- E4 確かめ用の計画：θ＝"0.001"、t0＝"0.1"、`plan_key`は`theta_muonh_up`と`t0`。1つのJSONにまとめてrepoに置く。
- E5 ずらしk＝25（D3の例。T_chkでn_T＝4【推論：shardが約1億tokens】、25＋4≦95）。
- E6 走らせる順（短い段1を先に、`a_full`を段1の最後、重い段3を最後）と、組の最初のsub-run（`a_300`か`a_full`）が予定どおりに終わらなければ残りを走らせない規則。USR1は時間の上限の25分前（`verify`の時間を残す）。
- E7 `--time`（`main` 12:45:00、`rerun_a` 03:15:00）とディスクの空きの下限（60 GB・10 GB）。
- E8 sub-runの終わり方の分類（3-3）。写しや道具の誤りで終わったら不合格、走らなかった・時間で止められたら未確認。
- E9 確かめ4で、`a_after`のbatchの並びが`a_full`と同じことも確かめる（Aの再現性。違えば再生の比べの前提が崩れる）。
- E10 確かめ2の4で、2×のMuonHの`lr`の相対差を0＜δ＜2×10⁻⁶とする（「δの違い」の読み方。大きな食い違いを捕まえる）。
- E11 確かめ2のstep 250の記録：tensorごとの等しくない数は`dcheck.json`、相対差の最大は閉じた`dcheck_closed.json`（前例spec 11-4aの(i')の5と同じく閉じる）。
- E12 W&Bには送らない。
- E13 走らせ直しの組`rerun_a`の形（`a_full`・`a_after`・`replay_tied`、seed 1、job名`exp03-todo14-dcheck-r1`）と、門の読み方（8節）。
- E14 確かめ3は、組の同じseedの起動の道具のrunすべてで1つの値（段階2・3を1本以上ずつ）。plainは初期重みのハッシュを取らない（D2の最小の差し替え）。
- E15 sub-runのcwdは、それぞれのrunのフォルダ（logとデータのlinkがrunごとに分かれる。前例11-4aは共通のcwd）。
- E16 D6の比べは、投入の道具がLと`accounts`の行を並べて出し、ユーザーとチャットのClaudeが比べる（`accounts`の形が未確認のため）。
- E17 確かめ5の(2)の`bbar_full`・`replay_full`も決定論のモードで走らせる（行の比べには数値は効かないが、jobの中で`CUBLAS_WORKSPACE_CONFIG`を切り替えずに済む）。

## 14. このspecで決めないこと
- Anvilのjobごとの短い確かめのstep数N、記録の道具、状態の道具、Anvilのjob、lossを閉じる方法（16-3）。投入の道具、run fileの書き手、`plan_path`の確かめ、ずらしの値kの計算（16-4）。照らし合わせ・判定の表・図（16-5）。
- 不合格のときの直し方（そのときにspecの改めとして決める）。

## 15. 改め
### 改め1（2026-12-06 00:27 EST、ユーザーが承認）
- 何を：`TRITON_CACHE_DIR`を、jobの外す変数（6節）と、投入の道具が拒む端末の変数（7節）に足す。jobは外したとき、外したことと元の値をSlurmの標準出力に1行で書く。9節のテストの9・10に足す。
- なぜ：起動の道具とplainは、`TRITON_CACHE_DIR`が環境にあると終了コード2で止まる（spec 16-1の6-1の3、このspecの4節の手順2）。承認した形（`a97637d5…`）の6節・7節はこの変数を扱っておらず、端末か計算ノードで置かれていると、最初のsub-runから止まり、最初のsub-runの規則（3-2）で残りも走らず、DeltaAIの待ちが無駄になる。DeltaAIで置かれているかは【未確認】。実装（`fb66baf`）でClaude Codeが挙げた問い。
- 外す（拒まない）理由：sub-runは、run fileから自分のrunのフォルダの中のcache（`<run dir>/triton_cache`）を受け取るので、引き継いだ値を外しても計算は変わらない。誰も選んでいない設定でrunが走ることにはならず、E1のR7の趣旨に反しない。端末で置かれていれば投入の道具が投入の前に止めるので、計算ノードだけで置かれた場合にも待ちを無駄にしない。`TORCHINDUCTOR_*`はE1のR7のとおり拒むまま。
- 影響：jobのscriptと投入の道具とテストだけ。sub-run、合否の道具、合否の形は変わらない。
