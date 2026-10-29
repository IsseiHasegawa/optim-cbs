# spec 11-3a：流れM（MuonH）の1/2×の設定（`dang_interp`）と時間の専用job

- 作成：2026-10-28〜29（流れMのチャットのClaude）。
  - 下書き1（10-28 14:5x EDT）→下書き2（15:1x EDT）：独立レビュー（agentId afd38b653f65eb106）のmust 3・should 7・minor 10を入れた。
  - 下書き3（15:2x EDT）：ユーザーの決定17（15:23 EDT「承認」）で【提案】を【決定】にした。
  - 確定版の案（10-29 02:xx EDT）：spec 11-2の実装（merge `6a84593`、main `29361ea`）に合わせて「11-2に合わせる」の箇所を埋めた。段階0の実測（決定21の前の4本）で見込みを直した。独立レビュー（agentId a9d11479f1063a1a1）のmust 3・should 6・minor 9を入れた。
  - 確定版（10-29 02:3x EDT）：【提案】の4つ（4節の順、7節の時間の上限とSUの上限、6節の走らせ直しと使う表、2節の`UNCHANGED`の直し）を、ユーザーの決定23（02:34 EDT「承認します」）で【決定】にした。
- 決めたことの記録（claude.aiのプロジェクトの資料）：
  - `claude/streamM_decisions_2026-10-28.md`：決定5・7・12・13・14・15・16・17・21。
  - `claude/streamM_blind_walltime_2026-10-28.md`：Aの決まり、Bの時間の定義。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo9.md`の末尾に「段階2の準備：時間の専用job」の節を足す（このspecと同じcommit）。
  - 段階0の節は書き換えない。改定は新しい節の中に時刻つきで書く（todo9の決まり）。
  - specと食い違ったら事前登録が正。
- ブランチ：`feat/11-3a-muonh-time`（main `29361ea`から）。
- ラベル：CLAUDE.md 4.3。

## 0. 目的と範囲
- 目的：
  1. 段階2の曲線の1/2×の点と時間の専用jobのために、1/2×の設定（決定15）を表に入れる。
  2. RQ3の実時間の主の定義（決定13）に使う時間の表を、単独で走らせる1つのjobで測る。測るのは2つ：
     - 5つのbatchの1 stepの時間t(B)。
     - probe 1回の秒c(B)（1/4×・1×・4×）。
  3. 段階3のprobeの間隔のうち、上乗せ10%で決まる部分I_10を、測った値から1回だけ計算する（決定7）。
- 作るもの・変えるもの：
  1. `scripts/track3_muonh_hparams.py`の変更（2節）。
  2. `scripts/track3_muonh_time.py`（5節：時間の表の計算）。
  3. `scripts/track3_muonh_time_ledger.py`（6節：時間のjobのledger。新しいmodule）。
  4. `experiments/exp03_track3_baseline/todo9_time.sbatch`・`todo9_time_submit.sh`（7節）。
  5. `tests/test_todo9_time.py`（8節）。
  6. `tests/test_todo9_s0.py`の2か所（2節の最後）。
  7. CLAUDE.md 5節の流れMの例外の段落に、時間のjobの名前と`muonh_dang_interp`の1行を足す（6節）。
  8. `experiments/exp03_track3_baseline/todo/todo9.md`の末尾に時間の節を足す（`29361ea`の165行はそのまま）。
  9. `notebook/2026-10-29.md`の`setup`の節（CLAUDE.md 4.1。todo9の時間の節から写す）。
- 変わるファイルの基準はmain `29361ea`。11-1・11-2のファイルで変わるのは、表（2節）、`tests/test_todo9_s0.py`の2か所（2節）、CLAUDE.md（1行の追加だけ、6節）、todo9.md（末尾への追加だけ）の4つだけ。
- 範囲に入らないもの：
  - 段階2のrun（spec 11-3b）。段階3の最終の間隔I（11-4）。8枚の計算した時間（段階3の解析）。
  - 段階0の結果の記録（todo9・notebookの結果の節）。11-3aのmergeの後に別のブランチで行う（todo9.mdの末尾の衝突を避けるため）。
  - 共有のコード、11-1のファイル（表を除く）、11-2のファイル（`tests/test_todo9_s0.py`の2か所を除く）の変更。
  - ジョブの投入。

## 1. 前提とする事実
- 写し`scripts/track3_sweep37_tuned.py`（11-1）の時計【照合済：395〜461行】：
  - 評価（`eval_steps`）と保存の間は時計が止まる。probe（`hooks.before_step`、ループの初め）は時計の中。
  - 各更新の後に、同期せずに`step:{n}/{K} train_time:{T_n:.3f}s step_avg:{…}ms`をconsoleにだけ出す（logには書かない。行の末尾に`step_avg`が付く、418〜419・460〜461行）。T_nはn回目の更新の後の時計の累計（秒、1 ms刻み）。最初の更新はcompileを含む。
  - 評価の行`step:{s}/{K} val_loss:… train_time:…s step_avg:…ms`の時計は、`dist.barrier()`の後の累計（405〜418行）。
- Hooks（`scripts/track3_sweep37_cbs.py`）：
  - `MUONH_PROBE=steps`と`MUONH_CBS_STEPS`で、指定したstepの初めにprobeを走らせる（m＝1, 2, …、区画m−1）。probeのないrunで`MUONH_CBS_STEPS`を与えると止まる（110〜111行）。
  - `cbs_events.jsonl`の`kind:"probe_step"`の行の`seconds`は、`before_step`のほぼ全体（データの読み込み、`record_probe`、‖W_l‖_F）の秒で、時計に入るprobeの秒とほぼ同じ【照合済：378〜397行】。eventの書き込みとconsoleの行は含まない。
  - consoleの`muonh_cbs: probe step {s} m {m} block {m−1} {status} {seconds}s`の行も、同じ秒を出す（397行）。推定値は出さない（343〜347行）。
  - `cbs_summary.json`の`probe_seconds_median`は、`record_probe`が記録する秒（データの読み込みを含む）の、`first_call`がFalseの点の中央値【照合済：cbs 350〜354・510行、`track3_cbs_probe.py` 674〜677行】。
  - `cbs_events.jsonl`と`cbs_summary.json`は閉じたファイルではない（決定12）。
  - docstring 8行の「MUONH_SETTING: dang or rec37」は`dang_interp`を挙げていないが、11-1のファイルなので変えない（値は`hparams()`が確かめる）。
- `track3_sweep_common.py`【照合済：9〜15・84〜99・184〜191・286〜356行】：
  - `SWEEP_RECORD`は0か1（既定1）。0のとき、`Recorder`は勾配・更新・学習のlossの記録（`microbatch`・`full_batch`・`after_step`）を書かない。`metrics.jsonl`の`eval`と`lr`の行は書く。
  - `SWEEP_EVAL_TOKENS`で評価の間隔を変えられる（既定65,536,000）。
  - `eval_steps(B, K, I)`＝{0, K}∪{ceil(mI/B)＜K}。I＝K×Bなら{0, K}【計算、確認役：5つのbatchで確かめた】。
- `track3_cbs_probe.choose_interval`【照合済：522〜556行】：
  - `interval_10`は、batchごとの（推定1回の秒、学習のtokens/秒）の積の最大だけで決まる。
  - token予算・開始の点・LRのscheduleに依るのは、`interval`・`rule`（n_min≥10の分岐）だけ。
- 11-2の道具【照合済：main `29361ea`】：
  - `scripts/track3_muonh_ledger.py`は段階0専用。B・K（1×・3,250）、role（`dang`・`rec37`・`det-orig`・`det-copy`・`recheck`）、run_idの正規表現（`exp03-step5-muonh-s0_…`）、`load_all`のglob（`exp03-step5-muonh-s0_*.json`、304〜311行）が段階0に固定されている。時間のjobのledgerは、段階0のglobにも正規表現にも合わない名前なら混ざらない。
  - `scripts/upload_track3_muonh_wandb.py`は、groupを`wandb_group`から、`job_type`を`role`から取る（131〜132行）。読む欄は`run_id`・`wandb_group`・`role`・`role_name`・`status`・`batch_tokens`・`sweep_out`・`final_step`・`final_val_loss(_full)`・`discarded_tokens`・`closed_sha256`・`probe_out`・`track3_log_path`・`pip_freeze_path`・`blind_path`（44〜97行）。段階0に固定した確かめは持たない。historyは`metrics_open.jsonl`から読む。
  - `scripts/track3_muonh_blind_check.py`は、`cbs_events.jsonl`・`cbs_summary.json`・`metrics.jsonl`を読み、`metrics_open.jsonl`を書く（214〜240・332〜350行）。probeを切ったrunでも動く（段階0のrec37でexit 0）。
- 段階0の実測【照合済：ユーザーの貼った出力、2026-10-28〜29】：
  - rec37（1×、通常のモード、probeなし）：1 stepは約1.108秒（consoleの行から、compileの約40秒を除いて読んだ値）。時計の最後の値は約3,640秒【推測：1.108×3,250＋40。ledgerの`final_train_time_s`は見ていない】。ledgerの経過4,048秒との差約410秒が時計の外（評価27回、起動、終わりの処理）。評価1回の秒は【未確認】。
  - dang（1×、通常のモード、probeと学習の小分けの記録を25点）のconsoleの`muonh_cbs:`の行：
    - probe：1回目87.476秒（compileを含む）、2〜25回目は57.057〜62.004秒、中央値57.474秒。statusはm＝1〜23がok、24・25がno_estimate（LRの倍率0.1未満、決定14の4のとおり）。
    - 学習の小分けの記録：20.257〜22.544秒、中央値20.414秒。
    - step 2,875の時計4,963秒から、23点ぶんのprobeと記録の秒（1,835秒）を引くと、1 stepは約1.07〜1.09秒（compileを除くかどうかで）【計算】。
  - sacct：dang 1:39:52、rec37 1:10:37、det 23:11、recheck 9:38。nodeはw002・w009（H100 80GB）。
- 1 stepの時間の見込み【推測】：1/4×から4×で約0.29／0.54／1.108／2.13／4.43秒。1×はrec37の実測、ほかはMuonWの1枚の実測（計画0節V5：0.33／0.61／1.25／2.4／5.0秒）の比を1×に当てた。
- probe 1回の秒は、学習のbatchによらない見込み（8,192系列の固定の計算）【推論】。

## 2. 1/2×の行：`scripts/track3_muonh_hparams.py`（決定15）
- 置き方【決定17の1：(i)】：
  - (i) 採ったもの：同じファイルに、原典の表`TABLE`とは別の辞書`INTERP = {"dang_interp": {262144: Hparams(...)}}`を置く。
    - `hparams(setting, B)`は`TABLE`、なければ`INTERP`から引く。どちらにもなければ今と同じSystemExit。文には"not in the table"を残し、`TABLE`と`INTERP`のsettingを並べる。
    - `TABLE`と、`dang`・`rec37`の行は1文字も変えない。
    - 理由1：原典の値（`TABLE`）と自分たちの補間（`INTERP`）が、コードの形で分かれる（メンター6節の9）。
    - 理由2：`tests/test_sweep37.py` 241〜258行が変えずに通る【照合済、確認役】。対象は`list(HP.TABLE)==["dang","rec37"]`、全欄がfloat（`TABLE`だけを回る）、`("dang", 262144)`がSystemExitの3つ。
  - (ii) 採らなかった候補：`TABLE`に`dang_interp`を足す。`tests/test_sweep37.py`を直す必要があり、そのSHA-256は`tests/test_todo9_s0.py`の`SHA_11_1`で固定されている。
- 行の値（決定15）：
  - 書き方：ほかの行と同じく表示の桁で書き、ここでは計算しない。
  - 値：`muon_lr=0.0127279, muon_mu=0.95, adam_lr_embed=0.424264, adam_lr_head=0.00441942, adam_lr_scalar=0.0141421, adam_beta1=0.831821, adam_beta2=0.98738, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0, ref_steps=6500, ref_val_loss=None, ref_val_loss_alt=None`。
  - 各値の上に閉じた式をコメントで書く：η_M＝0.018×√(1/2)、補助LR＝512Kの値×√(1/2)、β1＝1−0.2·2^(−1/4)、β2＝1−√(0.025·(1−0.95^(1/4))/2)。閉じた式と6桁の相対差は最大2.5×10⁻⁶【計算、確認役】。
- `Hparams.ref_val_loss`の型の注釈を`float | None`にする（`None`は再現の照合をしない印）。注釈は実行に影響しない。
- docstringの「262144 (1/2x) is not in the table」の文を、`INTERP`の説明に置き換える：出所は決定15で、Dangらの値ではなく、再現の照合はしない。
- 新しいコードは`hparams()`を使い、`TABLE`を直接引かない。
- このファイルのSHA-256は変わる。写し・Hooksが`hparams.json`・`muonh_config`に書く`table_sha256`も新しい値になる。`dang`・`rec37`の行の中身が変わらないことは、テストで確かめる（8節の1）。
- `tests/test_todo9_s0.py`の2か所だけを直す【照合済：main `29361ea`の1508〜1531行。11-3aの変更で落ちる既存のテストはこの2か所だけ（確認役が`tests/`を確かめた）】：
  1. `SHA_11_1`の`"scripts/track3_muonh_hparams.py"`の値を、新しい表のSHA-256に変える。上のコメントに「spec 11-3aで表を変えた（元は`b050e4a8…681d`、merge `57fcffd`）」と書く。11-1の改定1と同じ扱い（決定17の1の「その関数だけを直す」）。
  2. 【決定23】`UNCHANGED`から`"CLAUDE.md"`を外す。代わりに、`tests/test_todo9_time.py`が「CLAUDE.mdの`29361ea`との差は、6節で決めた1行の追加だけ（削除の行がない）」を確かめる。決定17の1の文言の外なので、ユーザーが承認した（決定23）。理由：CLAUDE.mdへの追記（決定17の2）を行うと、このテストは必ず落ちる。
  - 報告にこの差分の全文を入れる。ほかの関数は変えない。

## 3. 引き込みの時点と段階0との関係【決定17の3】
- 11-3aのmergeを`~/soap-cbs-muonh`にpullする条件は2つで、どちらも満たした：
  - 段階0のjob（dang・rec37・det・recheck）がすべて終わり、段階0の判定（`track3_muonh_s0_verdict.py`）が出ている（2026-10-29 02:01 EDT、4本とも合格）。
  - 段階0のretryと切り分けの2回目をもうしないと、ユーザーが決めている（決定21、2026-10-29 02:03 EDT）。
- 理由（記録）：
  - 11-2のledgerの`precheck`は、段階0のinvalidでないledgerのコードのSHA-256（表のファイルを含む）がすべて一致することを求める【照合済：11-2 spec 6節、ledgerの`CODE_FILES`】。
  - pullの後は、段階0のどのjobも、表のSHA-256が違うので止まる。
  - CLAUDE.md 10節により、jobの走行中はpullしない。
- pullの後は、段階0の`todo9_submit.sh`を使わない。
- 決定14の4のrun 1の走らせ直しは、段階2の仕組み（spec 11-3b）で行う。
  - 段階0のrun 1のprobeのinvalidは0点で、決定14の4の条件（2点を超える）には当たらない【照合済：dangのblind_checkはexit 0。`reasons`が空のときだけexit 0になる作り、`track3_muonh_blind_check.py` 282〜304行】。
  - ほかにrun 1を走らせ直す筋（設計レビュー：11-3b・11-4で写し・Hooks・共有コードを変えるとき）が出たときも、11-3bの仕組みで行う。
  - 11-2の道具では、completeのunitがあるとprecheckが止める【照合済：ledgerのdocstring 10〜17行】。
- 段階2の`precheck`（11-3b）は、run 1のledgerの表のSHA-256が古い値でも、使った行（`hparams.json`の`row`）が同じなら通す形にする（11-3bで決める）。

## 4. 時間の専用jobのrun【決定13・決定7。細部は決定17の4】
| 順 | batch tokens | setting | K | probe |
|---|---|---|---|---|
| 1 | 524,288（1×） | `dang` | 240 | `MUONH_PROBE=steps`、`MUONH_CBS_STEPS=30,65,100,135,170,205` |
| 2 | 131,072（1/4×） | `dang` | 240 | 1と同じ |
| 3 | 2,097,152（4×） | `dang` | 240 | 1と同じ |
| 4 | 262,144（1/2×） | `dang_interp` | 240 | なし（`MUONH_PROBE=off`、`MUONH_CBS_STEPS`は与えない） |
| 5 | 1,048,576（2×） | `dang` | 240 | なし（4と同じ） |
- 順【決定23】：1×→1/4×→4×→1/2×→2×。理由：batchの大きさの順に走らせると、時刻（混み方・GPUの温度）とbatchが交絡する。単調でない順にしても費用は変わらない。probeのある3本を先に走らせるので、途中で止まってもI_10に要るc(B)が先にそろう。
- 共通の設定：
  - `SWEEP_RECORD=0`【決定17の4：決定13の読み方】。決定13が方式の時間から除くのは、NSの記録と学習の小分けの記録。`Recorder`の勾配の記録も、同じく解析のための記録（メンター10/25「勾配のnoise scaleは全run」）で、方式の部品ではないとして除く。
  - 段階2・3のrunは`SWEEP_RECORD=1`（決定16の1）なので、記録のstepの上乗せはt(B)に入らない。そのことを「言えないこと」に書く。
  - `SWEEP_EVAL_TOKENS`＝K×B：評価はstep 0とKだけ。評価は時計の外なので、測る時間は変わらない。評価をはさむ差がなくなる。
  - 保存なし、`MUONH_TRAIN_CBS=off`、`MUONH_NS=off`、`MUONH_CBS_DETERMINISM=keep`、通常のモード。各runは別の`SWEEP_OUT`と作業ディレクトリ。
- K＝240にする理由：warmupの10 stepを除くと、使える差はprobeのあるrunで218個、ないrunで230個【計算、確認役】。どちらも200以上（protocol 6.2）。probeのstepのLRの倍率は0.875〜0.146で、どれも0.1以上【計算、確認役】。
- 1 stepの計算の中身は、段階2・3のrunと同じ【照合済、確認役】。Kが変えるのはLRの値だけ（写し357〜366行）で、評価は時計の外（403〜424行）。違うのは`Recorder`の有無だけ。
- K＝240の中にshardの切り替えが入る（1×で1回、2×で2回、4×で5回【計算、確認役】）。中央値にはほぼ入らないが、平均には入る。
- 1つのjobで5本を順に走らせる（同じnode・同じGPUで比べる）。batchと時刻が交絡するので、runごとにGPUのSMクロック・温度・電力をnvidia-smiで記録する。
- 見込み【推測。1節の段階0の実測から】：
  - 学習の時計：5本で約34分（1節の見込みの和約8.5秒×240）。compileの約40秒×5本で約3分。
  - probe 18回：約19分（各runで1回目約87秒、2〜6回目約57.5秒。dangの実測）。
  - 時計の外（起動、評価2回、ledger・blind_check・`close`・5.1・5.2）：1本約4〜5分で、5本で約20〜25分。rec37の時計の外約410秒（評価27回を含む）から、評価1回を約7秒と見た【推論：評価1回の秒は未確認】。
  - 5.3の計算とW&B：約3〜5分。
  - 合計T≈80〜88分、約2.7〜2.9 SU。

## 5. 計算：`scripts/track3_muonh_time.py`
### 5.1 `steps <console> --K 240 --probe-steps <s,...> --warmup 10 --out <json>`
- 読む行：consoleの`step:{n}/{K} train_time:{T}s step_avg:{…}ms`の行（行の末尾の`step_avg`まで合わせる。`val_loss`を含む行は別に読む）。n＝1〜Kがちょうど1回ずつあることを確かめる。ほかの行（`muonh_cbs:`など）が混ざっていても読む。
- exit：0（表を出した。「使えない」の印を含む）、2（行の欠け、評価の行の位置など、入力の形の誤り）。
- Δ_n＝T_n−T_{n−1}（n＝2〜K）。
- 除くもの：
  - n≤10（warmup）。
  - probeを走らせた更新とその次の更新。probeのstep sに対し、n＝s＋1とs＋2。
  - 評価はstep 0とKだけなので、評価をはさむ差はない。評価の行がstep 0とK以外にあれば、止める。
- 出すもの：
  - t(B)＝残ったΔ_nの中央値（主、決定13）。90%・99%分位点、最大、使った数（200以上でなければ「使えない」）。
  - 確かめとして、平均の値t_mean＝(T_K^eval−T_10−Σ_s c_s)/(K−10)。T_K^evalはstep Kの評価の行の`train_time`（barrierの後）。c_sは6回すべてのprobeの`seconds`（1回目を含み、statusに依らない。5.2）。
  - t(B)とt_meanの相対差。5%を超えたら印をつける（止めない。t(B)は変えない）。
  - 5%の理由：同期しない時計の端のずれは、230 stepに対して1 step分（約0.43%）以下【計算、確認役】。shardの切り替えとprobeの次のstepの遅れを入れても、5%を超えるのは別の原因（混み方、クロック）と見る【推測】。
- 注【推論】：Δ_nは同期しない時計の差なので、1つずつは揺れる。CPUがGPUの先に進める量は限られるので、中央値は定常の速さを表す見込み。平均との比べはその確かめ。
### 5.2 `probe <SWEEP_OUT> --out <json>`
- probeのある3本（4節の1〜3）だけで走らせる。probeのない2本は、ledgerの`probe_seconds_path`をnullにする。
- `cbs_events.jsonl`の`kind:"probe_step"`の行（6行のはず）の`step`・`status`・`seconds`・`first_call`だけを読む。`cbs_probe.jsonl`は開かない（決定12）。
- exit：0（表を出した。「決まらず」の印を含む）、2（入力の形の誤り）。
- c(B)＝statusがinvalidでもerrorでもなく、`first_call`がFalseの点の`seconds`の中央値。決定13の「1回目を除く」を、compileの初回の印で決める。`first_call`がtrueの行と、欄がない行は除く。
- 使える点が3つ未満なら「決まらず」とする。jobは失敗にせず、印をつける（走らせ直すかはユーザーが決める）。
- あわせて`cbs_summary.json`の`probe_seconds_median`を並べて記録する（1節）。
### 5.3 `table --runs <run dir>... --out <json>`
- 1つの表にするもの：5本のt(B)・t_mean・分位点、3本のc(B)、r(B)＝B/t(B)（tokens/秒）。あわせて、GPUメモリの最大、GPUのクロック・温度・電力の要約、node名、T_10（compileを含む最初の10回の更新の時計）。
- I_10：
  - `choose_interval({B: (c(B), r(B)) for B in 1/4×・1×・4×}, budget_tokens=5_439_488_000, lr_mult_at=lambda t: 1.0, start_tokens=0)`の`interval_10`を出す。
  - I_10での上乗せ（3つのbatchのc(B)×r(B)÷I_10の最大）と、そのbatchは、このスクリプトが自分で計算して出す。`choose_interval`が返す`overhead`は最終のIでの値なので使わない。
  - `budget_tokens`は決定8の上限で、`interval_10`には効かない【照合済】。`interval`・`rule`・`n_points`・`overhead`は出力に入れない。
  - c(B)が1つでも「決まらず」なら、I_10を出さない。
- 出力：`$PROJECT/runs/exp03/exp03-todo9-time_j<jobid>/time_table.json`（値はすべて秒とtokens。推定値を含まない）とそのSHA-256。
- 最終のI（n_min≥10の確かめ）は、11-4が`time_table.json`のc(B)・r(B)だけを、SHA-256で照合して使って計算する【決定17の4：決定7の「間隔Iは測った値で1回だけ計算する」の読み方。測るのは1回で、I_10とIは同じc・rから決まる】。

## 6. 名前、ledger、W&B【決定17の2】
- 名前（a）【決定17の2】：
  - W&Bのgroupは`exp03-step5-muonh-time`。
  - run_idは`exp03-step5-muonh-time_timing_B<batch tokens>_K240_j<jobid>`（最長53文字、W&Bの64文字以内）。
  - `job_type`とledgerのroleは`step5_muonh_time`。ledgerの`role_name`は`timing`。
  - methodは`muonh_dang_tuned`（`dang`）と`muonh_dang_interp`（`dang_interp`）。
  - job名は`exp03-todo9-time`。作業ディレクトリは`$PROJECT/runs/exp03/exp03-todo9-time_j<jobid>/<run_id>/`。
  - CLAUDE.md 5節の流れMの例外の段落（115行、630バイトの1行）に、1行を足す。
    - 115行は1文字も変えない。116行（空行）の前に、新しい行として次の内容を英語で書く（Markdownでは同じ段落になる）。
    - 中身：groupに`exp03-step5-muonh-time`（時間の専用job、spec 11-3a）がある。run名は上のとおり、`job_type`とledgerのroleは`step5_muonh_time`。Stage 0のroleの`timing`は、このgroupで走らせる（段階0のgroupでは走らせない）。methodに`muonh_dang_interp`（決定15の1/2×の行、Dangらの値ではない）がある。
    - diffは追加の1行だけになる（8節8で確かめる）。
  - 理由：段階0（`exp03-step5-muonh-s0`）と段階2（`-s2`）のledgerは、それぞれのglobとprecheckでコードのSHA-256の一致を求める。時間のjobは、どちらとも混ぜない。
- 採らなかった候補（b）：groupを`exp03-step5-muonh-s2`にし、roleを11-3aで決める。段階2のledgerとglobで混ざる。
- ledger：新しいmodule `scripts/track3_muonh_time_ledger.py`（標準のライブラリだけ。login nodeでも読める）。
  - 11-2の`track3_muonh_ledger.py`・`track3_sweep_ledger.py`・`track3_ledger.py`はimportして使い、変えない。11-2のmoduleの定数（`B`・`K`・`ROLES`・`RUN_ID`など）を書き換えない（monkeypatchもしない）。
  - 11-2のmoduleに時間のjobを足さない理由：段階0のB・K・role・globが固定されていて、足すと段階0の記録を読む道具（判定、uploader）の前提を変える。
  - 11-2の関数のうち、段階0の定数に縛られて使えないもの【照合済：確認役、`track3_muonh_ledger.py`】：
    - `ledger_path`（325〜328行）は段階0の`RUN_ID`に合わないrun_idを止める。これを通る`finish`・`record`・`close`・`add_note`・`invalidate`は、時間のrun_idでは使えない。
    - `hparams_values`（549〜558行）はmoduleの`B`＝524,288と比べるので、`finish_run`を呼ぶと1×以外の4本で`hparams_match`がfalseになる。
    - `record`は`RESULT_FIELDS`にない欄を断る。`recorded_files`・`start_record`・`check_env`・`cap_hours`は段階0の表・B・Kに固定されている。
  - そのままimportして使うもの：`closed_keys`・`write`・`start`・`parse_env`・`muonh_config`・`sweep_config`・`code_files`・`code_digest`・`reserved_shards`・`read_json`・`map_status`・`consumed_tokens`、`load_all`（段階0のrunningの確かめだけ）、`CLOSED_KEYS`・`CLOSED_FILES`などの定数、`track3_sweep_ledger`の`finish_path`・`is_invalid`・`add_wandb_tag`。
  - 同じ形で新しく書くもの：`run_id`・`ledger_path`（時間のrun_idの正規表現）、startでの設定の確かめ（4節の表）、`finish`（`finish_path`に渡す後処理`more`で、runのBの表の行と`hparams_match`を出し、`closed_keys`を確かめる）、`record`（下の新しい欄、各欄は1回だけ）、`close`、`add_note`、`invalidate`、`recorded_files`、`precheck`。
  - 1 runに1つ、`$PROJECT/ledger/runs/<run_id>.json`。run_idの正規表現は`^exp03-step5-muonh-time_timing_B(131072|262144|524288|1048576|2097152)_K240_j[0-9]+$`。段階0の`RUN_ID`と`load_all`のglobに合わないことをテストで確かめる。
  - 欄：
    - 11-2のledgerと同じ欄（protocol 13.2の欄、コードのSHA-256〔11-2の`CODE_FILES`〕、記録だけのSHA-256〔11-2の`RECORDED_FILES`に、このspecの新しいファイル4つ＝`scripts/track3_muonh_time.py`・`scripts/track3_muonh_time_ledger.py`・`todo9_time.sbatch`・`todo9_time_submit.sh`を足したもの〕、表の行〔`hparams.json`の`row`、欄名は11-2と同じ`hparams`〕、`muonh_config`、`sweep_config`、版、GPU、`work_dir`・`sweep_out`・`track3_log_path`・`pip_freeze_path`）。
    - `experiment`＝`exp03`、`todo`＝`todo9`、`stage`＝`time`、`wandb_group`＝`exp03-step5-muonh-time`、`role`＝`step5_muonh_time`、`role_name`＝`timing`、`batch_tokens`、`train_steps`＝240、`setting`、`method`。
    - protocol 13.2の値：`horizon_ot`＝`sweep_K240`、`seed_role`＝`repro`、`seed`＝`torch_default`（11-2の`dang`と同じ決め方）、`estimated_gpu_hours`＝4節の見込みT÷5、`hard_gpu_hour_cap`＝7節の上限。
    - `probe_out`・`probe_steps`・`probe_stop_step`はnull（11-2の`probe_out`は決定論モードの`track3_probe.py`の出力で、MuonHのprobeの出力ではない。nullでないと`finish_path`が`probe_status`へ進み、runがfailedになる）。
    - uploaderが読む欄（1節）をすべて持つ。
    - 各runの直後に書き足す欄：`blind_exit`・`blind_path`・`blind_gate_ok`、`steps_exit`・`steps_path`（5.1）、`probe_seconds_exit`・`probe_seconds_path`（5.2、probeのないrunはnull）。jobの終わりに書き足す欄：`time_table_path`・`time_table_sha256`（5.3が出たときだけ）、`tree_clean_at_end`、`other_jobs`（jobの間に走った自分のほかのjob）。
  - 欄とその中のkeyの名前に、閉じた欄の名前（`CLOSED_KEYS`：`estimates`・`matrices`・`ns`・`alg1`・`alg1_terms`・`first_mb_sqsum`・`batch_sqsum`・`reason`・`reasons`・`note`・`corr_note`）を使わない。書くときはいつも、11-2の`closed_keys`で確かめ、あれば何も書かない（11-2の`write`と同じ）。
  - 使う道（11-2の同名の道具と同じ決まり）：
    - `run-id --batch <B> --job-id <job>`、`cap-h`。
    - `precheck [--retry-of <job>]`：時間のledgerにstatusがrunningのものがない。段階0のledger（11-2の`load_all`）にもrunningがない。5本completeで表のあるjob（invalidでない）があれば断る。`--retry-of`は、使える条件を満たさなかった最後のjobを名指す（下の走らせ直し）。
    - `start --batch <B> … --env K=V …`：4節の表の設定であることを確かめ、違えば何も書かない。
    - `finish --run-id <id> --torchrun-exit <code> [--stopped-cap] [--stopped]`：`finish_path`で、complete・failed・stoppedを決める。
    - `record --run-id <id> …`、`close --run-id <id>`（`SWEEP_OUT`の閉じたファイル〔`cbs_probe.jsonl`はprobeのあるrun、`metrics.jsonl`は全run〕を`<run dir>/closed.tgz`にまとめ、SHA-256を`closed_sha256`に書く。11-2の`close`と同じ形）、`add-note`、`invalidate <run_id> --reason <text>`（runningは断る）。
- 推定値を開かない決まり（決定12）：
  - 5本とも同じ手順にする：11-2のblind_check（`--expect-steps`なし）→`close`→`metrics_open.jsonl`。probeのない2本も同じにする（`metrics.jsonl`は閉じたファイル）。
  - blind_checkのexitは記録するが、このjobのstatusと「使える条件」には使わない。理由は2つ：このjobで要るのは秒だけで、粗い範囲はTODO7の点より早い点で外れうる。学習の小分けの記録がない。
- W&B：11-2のuploader `scripts/upload_track3_muonh_wandb.py`を変えずに使う（historyとsummaryは11-2の決まりのまま。`SWEEP_RECORD=0`なのでhistoryはevalとlrだけになる）。
  - 各runに`--attach`で、5.1・5.2の出力と`time_table.json`（あれば）を付ける。出力の名前は、uploaderが送らない名前の型（`metrics.jsonl`・`cbs_*.jsonl`・`closed*.tgz`）に合わないものにする（例：`steps.json`・`probe_seconds.json`）。合うと送信全体が断られる。
  - 送るのはjobの終わりにまとめて行う。途中で止まったときも、startしたrunはすべて送る（11-2の各jobと同じく、自分のrunを必ず送る）。表だけのrunは作らない。
- 止める条件と、後のrunを始める条件：
  - ledgerのstatusは`finish`がTrack 3のlogから決める（complete・failed・stopped）。終わった後のledgerのstatusは変えない。NaN・Infのval lossと写しのSystemExitは、finishでfailedになる。`SWEEP_RECORD=0`なので、学習のlossはstep Kの評価まで見えない（費用は小さいので受け入れる）。
  - 5.1・5.2の結果は、それぞれの欄（`steps_exit`・`probe_seconds_exit`）に書く。consoleの行の欠けは5.1のexit 2で分かる。
  - 後のrunを始める条件：前のrunがcompleteで、5.1のexitが0（probeのあるrunは5.2のexitも0）。満たさなければ、残りのrunは走らせない（理由を`add-note`で書く）。
- 走らせ直しと、使う表【決定23】：
  - 走らせ直すのは、使える条件（todo9の時間の節）を満たさないときだけ。走らせ直すかはユーザーが決める。
  - 11-4が使うのは、最後のinvalidでないjobの`time_table.json`。走らせ直したときは、前のjobのledgerを理由つきでinvalidにする。
  - 使える条件を満たすjobがあれば、`precheck`が新しいjobを断る（表を2つ作って、結果を見てから選ぶことを防ぐ。protocol 7.2）。

## 7. sbatchとsubmit【決定17の4】
- `todo9_time.sbatch`：`todo9_s0_train.sbatch`（11-2）の形。
  - 作業ツリーのパス（`$HOME/soap-cbs-muonh`）、clean、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`、squeueの時間の上限が`cap-h`と同じか、ledgerと作業ディレクトリがまだないか、ledgerの`precheck`。
  - jobの初めにも、自分のほかのjob（流れKを含む）がqueueにないことをsqueueで確かめる。あれば何もせずに止める。
  - 4節の5本を、表の順に走らせる。各runの手順：
    1. ledgerのstart。
    2. 写し：`(cd "$RUN" && exec env … torchrun …) > "$RUN/console.txt" 2>&1 &`で走らせ、`$!`でtorchrunを起こしたsubshellのPIDを取る。USR1のとき、11-2と同じくそのPIDの子へSIGTERMを送る（11-2のsbatchの217〜233行の形）。`| tee`は使わない（`$!`がteeのPIDになり、USR1でtorchrunが止まらない）。process substitutionも使わない（waitの後に書き終わっていない競合がありうる）。torchrunが終わった後に`console.txt`をSlurmのlogへ`cat`で写す。走っている間の進みは`console.txt`で見る。
    3. finish。
    4. blind_check（`--expect-steps`なし）と`close`。
    5. 5.1（全run）と5.2（probeのあるrunだけ）。
    6. 3〜5の結果をそのrunのledgerに`record`する（各runの直後）。
    7. 後のrunを始める条件（6節）を確かめる。満たさなければ、残りのrunは走らせない。
  - GPUの記録：
    - `gpu_memory.csv`は11-2と同じ4欄（`track3_ledger.gpu_memory`が各行ちょうど4欄を求める、195〜215行）で、間隔だけ1秒にする。
    - SMクロック・温度・電力は別のファイル（例：`gpu_clock.csv`）に1秒ごとに書き、5.3はそちらを読む。
    - 1秒ごとにする理由：TODO8の30秒ごとでは、1/4×の学習（約70秒）に足りない。
  - 5本の後（途中で止まったときは、そこまでの後）：5.3（5本がそろったときだけ）、各ledgerへの`time_table_*`・`tree_clean_at_end`・`other_jobs`の`record`、startしたrunすべてのW&B。
  - 終わりに、jobの間に走った自分のほかのjobをsacctで記録する。作業ツリーがcleanかを確かめてledgerに書く。
  - exitは、5本がcomplete・torchrunの0・5.1と5.2のexitの0・5.3の表ができたときだけ0。
- `todo9_time_submit.sh`（`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo9_time_submit.sh`）。投入の前に確かめること：
  - 作業ツリーのパス（`~/soap-cbs-muonh`）、clean、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`。
  - 自分のjobがqueueに1つもない（流れKを含む。単独で走らせるため、決定13）。
  - ledgerの`precheck`（段階0と時間のjobのledgerにrunningがない、使える表がまだない）。
  - 時間の上限とSUの上限（下の決定23）。SUはJobName `^exp03-todo9-time`をsacctで数える。
  - 投入は「yes」の入力で決まる。
- 時間の上限とSUの上限【決定23】：上限3時間、SUの上限は1回6 SU、retryを含めて12 SU。
  - 理由：式ceil((1.3T＋900)/3,600)で、2時間で足りるのはT≲80.8分まで【計算、確認役】。4節の見込みT≈80〜88分はその外で、式では3時間になる。
  - 実際に使うSUは見込みで約2.7〜2.9 SU【推測】。上限は止まらなかったときの費用の天井で、ふだんの費用は変えない。
  - 採らなかった候補：2時間のまま（式の例外）。T≈80〜88分なら2時間の中に収まる見込みだが、余裕は1.4倍弱。時間切れになると、最後のrunのt(B)が欠け、走らせ直しで段階2の投入が遅れる。2時間の方がqueueで早く始まる可能性はある【推測】。
- 投入の前に、jobの見込みT（4節）をユーザーに示す。上限の式の外れがあれば、投入の前に直す。

## 8. テスト：`tests/test_todo9_time.py`（CPU、GPUなし、ネットワークなし、W&Bなし）
1. 表：
   - `TABLE`の`dang`・`rec37`の行がspec 11-1 4節の値のまま。
   - `hparams("dang_interp", 262144)`が2節の値で、`ref_val_loss`がNone。`hparams("dang_interp", 524288)`と`hparams("dang", 262144)`がSystemExit。
   - `TABLE`と`INTERP`のsettingの名前が重ならない。
   - 閉じた式と表示の桁の一致（相対5×10⁻⁶以内）。
2. 写しが`dang_interp`の行で組み立てられる（`tests/test_sweep37.py`の作り物のmodelで、groupのlr・β・cooldown）。
3. 5.1：作り物のconsoleで確かめる。
   - 実際の行の形（末尾の`step_avg:…ms`つき）を読めること。
   - 除く差、中央値・分位点、200個の数の確かめ。
   - 評価をはさむ差と行の欠けでexit 2になること。
   - ほかの行が混ざっても読めること。
   - t_meanが6回すべてのprobeの秒とT_K^evalを使うこと。平均との差の印。
4. 5.2：作り物の`cbs_events.jsonl`で確かめる。
   - `first_call`による除き方、invalid・errorと欄のない行の除き方、3点未満で「決まらず」（exit 0と印）。
   - `cbs_probe.jsonl`を開かないこと（読むと失敗する作り物で）。
5. 5.3：
   - `interval_10`が`choose_interval`と一致し、`interval`・`rule`・`n_points`・`overhead`が出力にないこと。
   - I_10での上乗せと最悪のbatchを、自分で正しく計算すること。
   - c(B)が「決まらず」ならI_10を出さないこと。
6. ledger：
   - 推定値（`CLOSED_KEYS`）が入る書き込みを断ること。
   - run_idが段階0の`RUN_ID`と`load_all`のglobに合わないこと。段階0の道具（`track3_muonh_ledger.load_all`・`latest`、`track3_muonh_s0_verdict.py`）が時間のledgerを読まないこと。
   - 4節の表と違う設定のstartを断ること。
   - `finish`：5つのBと`dang_interp`で`hparams_match`がtrueになること。complete・failed・stoppedの決め方。`probe_out`がnullで`probe_status`へ進まないこと。
   - 新しい欄が1回だけ書けること。`close`が閉じたファイルだけをまとめること。
   - `precheck`：running、使える表のあるjob、`--retry-of`の扱い。
   - uploaderが時間のledgerで動くこと（11-2のテストの`fake_wandb`と同じ作り物で。groupが`exp03-step5-muonh-time`、`job_type`が`step5_muonh_time`、historyがevalとlrだけ、閉じたファイルを送らない、5.1・5.2の出力と表を`--attach`で送れる）。
7. sbatchとsubmit：
   - `bash -n`、パスの強制、DRY_RUNの表示、5本の順と環境変数（4節の表。probeのないrunに`MUONH_CBS_STEPS`がないこと）。
   - 写しの起こし方が`> console.txt 2>&1 &`で、`tee`を使っていないこと。USR1でsubshellの子へSIGTERMを送ること。
   - `gpu_memory.csv`の作り方が4欄であること。
   - queueに自分のjobがあると止まること、段階0・時間のledgerがrunningだと止まること、使える表があると止まること、SUの上限で止まること、時間の上限がちがうと止まること。
8. 変わるファイルの範囲（基準はmain `29361ea`）：
   - CLAUDE.mdの差が、6節の1行の追加だけ（削除の行がなく、115行がそのまま）であること。
   - todo9.mdの先頭165行が`29361ea`と同じで、差が末尾への追加だけであること。
   - 11-1・11-2のファイルのSHA-256が変わらないこと。例外は、表のファイル（2節）、`tests/test_todo9_s0.py`（2節の2か所）、CLAUDE.md、todo9.mdの4つだけ。
   - 既存のテストが全部通ること（`tests/test_todo9_s0.py`は2節の直しの後）。

## 9. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. pytestの全文。
3. 表のファイル、CLAUDE.md、todo9.md、`tests/test_todo9_s0.py`の`git diff`の全文。ほかの11-1・11-2のファイルのSHA-256。
4. 新しいファイルの全文。
5. DRY_RUNの表示。
6. specと違う実装、spec外の判断。
7. CPUのテストで確かめられないこと。
8. `git status`と`git diff --stat main`。
9. 質問。

## 10. 作業の順序と受け入れ条件
1. ブランチ`feat/11-3a-muonh-time`を、main `29361ea`から作る。spec 11-3aとtodo9.mdの追加の節は、作業ツリーに置いてある（未commit）。
   - Macの作業ツリーには、流れW（原稿）の未追跡のファイルがある（`paper/cpal_2027.sty`、`paper/experiments/v3/`、`paper/paper_parts/v3/`、`paper/paper_v3.tex`、`paper/references_v3.bib`など）。触らない、読まない、addしない。流れWのcommitは、11-3aのcommitが済むまで待つ（ユーザー、2026-10-29 02:12 EDT）ので、作業中にブランチは切り替わらない。
2. 2→6→5→7の順に実装し、8節のテストを書く。notebookの`setup`の節（0節の9）を書く。
3. 受け入れ条件：
   - テストがすべて通る。
   - 0節の最後に挙げた4つのほか、11-1・11-2のファイルが変わらない（基準はmain `29361ea`）。
   - 9節の報告がある。
4. commit・merge・pushはしない。

## 改定1（2026-10-29 09:4x EDT、決定25。実装のレビューの後、commitの前。ユーザーの承認 09:46 EDT）
- 背景：実装（ブランチ`feat/11-3a-muonh-time`）のレビューで、チャットのClaudeと確認役2人がmust-fixを見つけなかった。投入の前に、次の7つを入れる。上の本文は書き換えず、ここに書いたことが本文に優先する。
1. consoleの書き方（7節の写しの起こし方を改める）：
   - `(cd "$RUN" && exec env … torchrun …) > "$RUN/console.txt" 2> "$RUN/stderr.txt" &`とする（stdoutとstderrを分ける）。torchrunの後に、両方をSlurmのlogへ`cat`で写す（console.txt、stderr.txtの順。それぞれの前に見出しの1行）。5.1はconsole.txtだけを読む。ledgerに`stderr_path`も書く。
   - 理由：torch 2.14のtorchrunはworkerを`python -u`で起こす（`torch/distributed/run.py` 1063〜1064行）ので、stdoutはまとめ書きされず、行の途中で切れることはない。ただ、別の書き手が行の本文と改行のあいだに入ると、行の末尾に別の文がくっつく。stderrを分けると、console.txtの書き手がstdoutだけになる。
   - `PYTHONUNBUFFERED`は足さない（workerはすでに`-u`で、効果がない）。
2. USR1（7節を改める）：
   - trapは`pkill -TERM -P "$PID"`で子（worker）へSIGTERMを送り、子がいなければ（pkillのexitが0でなければ）`kill -TERM "$PID"`でtorchrun自身へ送る（torch 2.14のtorchrunはSIGTERMをworkerへ送る）。PIDが空なら何も送らない。
   - 各runで、ledgerのstartの直後と写しを起こす前に`STOPPED`を確かめる。1なら、startしたledgerがあればstoppedで閉じ、残りのrunを始めない。写しを起こす前でTrack 3のlogがないときの閉じ方（`finish`の引数や欄）は実装で決めて報告する。
   - 理由：runとrunのあいだ（ledgerのstartの最中、torchrunがworkerを起こす前）にUSR1が来ると、止まらずに次の写しが走り出し、時間の上限でshellごと殺される。そうなると、ledgerがrunningのまま残り、終わりの記録とW&Bが欠ける。
3. nvidia-smiの欄の確かめ（7節に足す）：
   - jobの初めに、メモリの問い合わせ（`gpu_memory.csv`と同じ4欄）と、クロック・温度・電力の問い合わせ（`timestamp,clocks.sm,temperature.gpu,power.draw`）を、`-l`なしで1回ずつ走らせる。
   - それぞれ欄の数が合い、timestampを除く値が数として読めなければ、何も作らずにexit 1で止める（表示に、返った行をそのまま出す）。
   - 理由：欄が読めないまま走ると、記録が欠けたまま表ができる。表があればprecheckが新しいjobを断る（決定23）ので、後から取り直せない。
4. 表の記録（7節を改める）：`time_table_path`・`time_table_sha256`は、5.3の直後に、`other_jobs`・`tree_clean_at_end`とは別の`record`で書く。
   - 理由：1回のrecordにまとめると、sacctの行の形が違うときに表のSHA-256も入らず、6節の「表は1つだけ」の守りが外れる。
5. 表がある、の判定（6節を改める）：invalidでない時間のledgerのどれか1つにでも`time_table_sha256`があれば、precheckは新しいjobを断る（5本すべてにあるとき、ではない）。
6. `hparams_match`（6節に足す）：後のrunを始める条件と、5.3の表を作る条件に、そのrunのledgerの`hparams_match`がtrueであることを足す。falseかnullなら、残りのrunは走らせず（理由を`add-note`で書く）、表は作らない。
7. 小さな守り（7節・8節に足す）：
   - sbatchは`SLURM_JOB_NAME`が`exp03-todo9-time`であることを確かめる（DRY_RUNでは確かめない）。違えば何もせずに止める。
   - jobの初めに`command -v pkill`がなければ止める（USR1の守りが効かないため）。`command -v sacct`がなければ警告だけにする（終わりの`other_jobs`は記録できなかったとnoteに書く）。
   - テスト（8節）に足すもの：
     - 5.1が、行の末尾に別の文がくっつく形（例：`step:150/240 train_time:…s step_avg:…msW1029 …`）でexit 2になること。
     - 1〜6のそれぞれ（console.txtとstderr.txtが分かれること、USR1がrunのあいだに来たときに次のrunが始まらないこと、nvidia-smiの欄が合わないときに何も作らずに止まること、表のSHA-256が別のrecordで書かれること、1本でも表のSHA-256があればprecheckが断ること、`hparams_match`がfalseなら止まること）。
     - jobの名前・pkill・sacctの確かめ。
- 報告：改定1で変えたファイルの`git diff`（改定1の前の版との差）の全文、pytestの全文、DRY_RUNの表示、新しく決めた細部。
- notebook/2026-10-29.mdのsetupの節は、todo9.mdの時間の節に足した1行（改定1、「言えないこと」）に合わせて直す。
