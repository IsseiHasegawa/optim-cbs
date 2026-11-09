# spec 11-4a：MuonHの段階3の学習の写し（Bを学習中に変える）・R_l重みの合成・補助の値・確かめのjob（流れM、todo9の段階3）【確定（2026-10-30 18:2x EDT、ユーザー「承認」）。下書き1〜6と、下書き2〜5への独立レビュー（確認役O・P、Q・R、S・T、U）を経た版。10節のA〜Nは決定100（12:37 EDT）、7.2の(ii)の合否は決定101・103・107、fusedは決定102・104、(i')は決定105・106、計画JSONのSHA-256は決定108。決定の記録はプロジェクトの`claude/streamM_s3_decisions_2026-10-30.md`。本文の`scratchpad/…`はチャットのClaudeの模擬のファイルで、Macにはない（出所の記録）。18:5x EDT：origin/mainが`22541a1`〔流れKのspec 12-2の段階0〕に進んだので、基準のcommitを`22541a1`に、CLAUDE.mdの10節の行を「A sixth」に直した〔10節のM〕。`917183f`→`22541a1`で9節の写し・共有コードは変わっていない【照合済】。流れKのテスト2件が流れMの新しいファイルとCLAUDE.mdの2行で落ちることは決定109のとおり〔流れKがspec 12-2の改定3で直す〕】

## 0. 背景・読者・場面・避けたい失敗
- 背景：段階3（RQ3）は、Algorithm 1（長沼ら arXiv 2602.03001）で学習中にBを動かす適応runと、決めた時点で2倍にする単純な増加scheduleを、段階2の固定batchの曲線と比べる。規則はtodo9 commit 2（515〜642行）・commit 3（644〜723行）と、決定89〜108（`claude/streamM_s3_decisions_2026-10-30.md`、以下「決定文書」）で決まっている。段階2の写し`scripts/track3_sweep37_tuned.py`はtop-levelに処理を書いた写しで、Bが固定（286・367〜369・400行）なので、新しい写しを作る（P2）。
- 使う場面：(1) 確かめのjob（7節）、(2) θ・t0の較正の道具（11-4b）が呼ぶ関数（`next_batch`・合成）、(3) 段階3のrun（11-4c が投入）、(4) 11-3c（保存点からの推定）が使う合成。
- 読者：Claude Code（実装）、チャットのClaude（レビュー）、ユーザー（承認・commit・投入）。
- 避けたい失敗：決定・todo9からずれること。`CODE_FILES_S2`（`scripts/track3_muonh_s2_ledger.py` 103〜105行）のファイルを変えること。θと点ごとのn・m（推定値）がconsole・logファイル・W&B・ledger・`hparams.json`に出ること（決定91・94・96）。Bの列は開いてよいファイル（probeのstep、評価の行、stepごとの時間）から復元できるが、研究上の穴（Bの列からqが見えること）は決定96（11-3cの選択を較正の前にcommit）で閉じている。B＝1×で段階2の写しと計算が変わること（7.2の(i)が壊れる）。

## 1. 範囲
- 作る：`scripts/track3_sweep37_adapt.py`（写し）、`scripts/track3_muonh_composite.py`（R_l重みの合成）、`scripts/track3_muonh_s3.py`（補助の値・schedule・data loader・probeの駆動・記録。10節のA）、`scripts/track3_muonh_s3_check.py`（確かめの判定）、`scripts/track3_muonh_s3_ledger.py`（role `check`だけ。10節のK）、`experiments/exp03_track3_baseline/todo9_s3_check.sbatch`と`todo9_s3_check_submit.sh`、テスト`tests/test_muonh_s3.py`・`tests/test_muonh_composite.py`・`tests/test_sweep37_adapt.py`、CLAUDE.mdの2行（9節）。
- しない：θ・t0の較正の道具（11-4b）、段階3のrunのledger・Tの計画・投入・SUの上限の確かめ（11-4c。確かめのjobのSUの確かめだけはここ）、Dの計算（11-4d）、11-3cの選択の一覧（決定96、別のcommit）、`CODE_FILES_S2`のファイルとtodo9.mdの変更、Bridges-2での作業。ただし11-4b・cが読む記録の形は6節で決める。

## 2. 入力と設定
- 変数（未知の`MUONH_S3_*`・`SWEEP_*`はSystemExit、引数はとらない。10節のB）：
  | 変数 | 値 | 使うrun |
  |---|---|---|
  | `MUONH_S3_MODE` | `adapt`・`simple`・`fixed`・`forced` | `fixed`・`forced`は確かめのjobだけ |
  | `MUONH_S3_LEVEL`・`MUONH_S3_MULT` | `0929|0950|0975`・`0500|0707|1000|1414|2000`（`track3_muonh_hparams.LEVELS`・`MULTS`） | すべて |
  | `MUONH_S3_TOKENS` | T：13,107,200の倍数、5,439,488,000以下（決定51） | すべて |
  | `MUONH_S3_ESTIMATOR` | `muonh_up`（R_l重み、決定69）・`s1_d0`（決定55） | `adapt` |
  | `MUONH_S3_PLAN`・`MUONH_S3_PLAN_KEY` | 計画のJSONのpathと、その中のθ（`adapt`）またはt0（`simple`）の欄の名前。値は10進の文字列 | `adapt`・`simple` |
  | `MUONH_S3_B` | 65,536の倍数（131,072〜2,097,152） | `fixed` |
  | `MUONH_S3_FORCED` | `<tokens>:<B>,...`（tokensは昇順、最初は0） | `forced` |
  | `MUONH_S3_PROBE` | `on`・`off`（`adapt`はon、`simple`・`forced`はoff。決定90） | `fixed`は選べる |
  | `MUONH_S3_NORMALIZE` | `on`（既定）・`off` | `off`は`forced`だけ |
  | `MUONH_S3_TRACE` | `0`（既定）・`1`（stepごとのtrain loss、groupごとの更新のノルム、groupごとの実際の`lr`。正規化の前と後の勾配の二乗和〔tensorごと〕は閉じるファイル`s3_trace.jsonl`へ、決定107） | `1`は`forced`だけ |
  | `MUONH_CBS_DETERMINISM`、`SWEEP_OUT`、`SWEEP_RECORD`、`SWEEP_SAVE_STEPS`・`SWEEP_SAVE_DIR` | 段階2と同じ意味（保存は`fixed`だけ） | |
- θとt0は環境変数で渡さない：投入の道具の`env`の行はledgerに写り、W&Bのconfigに送られる（`track3_muonh_s2_ledger.py`の`env`・`check_env`の形）ため。写しが計画のJSONを読み、θは`next_batch`にだけ渡す。θは`S3.load_config()`が返すConfig（dataclass）に入れない：`sweep.Recorder`は`config=asdict(cfg)`を`config_line`（`track3_sweep_common.py` 156行）・保存（376行）・`summary`（401行）に書くため（下書き3のレビュー、確認役Q）。θは読み込んだ関数の局所の変数と`ProbeDriver`の非公開の属性だけに持たせる。`hparams.json`には計画のJSONのpathと`plan_key`だけを書き、SHA-256は閉じるファイル`s3_plan_ref.json`に書く（決定108：θの候補が数桁の10進なら、SHA-256から総当たりでθを戻せるため）。
- 固定：B_1×＝524,288、I＝131,072,000（決定58）、warm-up＝0.15T（決定53）、LRの床0.1（決定52）、開始1/4×・上限4×（決定54）、d＝0.192（決定64）、MuonHのmu＝水準のβ（`track3_muonh_hparams.LEVELS`の0.929・0.95・0.975。Bによらず一定、段階2の写しの`hp.muon_mu`と同じ）、probeは8,192系列・mb 8系列（決定9、時間の表と同じコード）、世界の大きさ1（`MUONH_S3_*`があるとき1以外はSystemExit）。
- データ：学習のshard 0〜94（`cbs.reserved`・`cbs.guard_train_files`を使う）、作業ディレクトリの`data/fineweb10B`→`$PROJECT/data/track3/fineweb10B`（段階2と同じlink、`todo9_s2_run.sbatch` 285行）。

## 3. 規則の対応表
| 規則 | 出所 |
|---|---|
| 行列のLR＝倍率×0.018×√(B_sched/B_1×)、補助のLR＝lr_1×·min(1, √(B_sched/B_1×))、閉じた形 | 決定89の改め（LRの部分）、決定97、1回目のレビューの8 |
| β1・β2：Dangらの行（1/4×・1×・2×・4×の`dang`、1/2×の`dang_interp`）の1−βの対数をln Bで直線に結ぶ。行のBでは表の値そのもの | 決定97（決定89の改めのβ2の式は使わない） |
| eps 1e-10・wd 0.0・cooldownの割合（補助0.4・行列1.0）は1×の行 | 決定89（`track3_muonh_hparams.py` 53〜55行） |
| MuonHのmu＝水準のβ（Bによらず一定） | `track3_muonh_hparams.py` 16・95行（`LEVELS`）、段階2の写し342行の`mu=hp.muon_mu` |
| 勾配にB_1×/B_actualを掛ける（B＝1×では掛けない）。`Recorder`は掛ける前 | 決定92 |
| bias補正はtorchのfused AdamWのまま。補正の倍率を記録し、1.01を超えるか1/1.01を下回ったら印（両側） | 決定98、決定100 |
| probe：k回目はread≥kIとなった最初のstepの境目（更新の前）、read＜T、区画2k−1（m＝2k） | 決定58（todo9 524〜533行）、P6、2回目のレビューの7 |
| EMAなし（0,0）、B_{k+1}＝max(B(n_k/(θ²m_k)), B_k)、B(x)は65,536 tokensの倍数に切り上げ、上限4×。新しいBはprobeを測った境目のstepから使う | 決定54（todo9 554〜562行）、決定100のC |
| 更新はread＞0.15T（分数で比べる）かつ10(T−read)≥T（倍率0.1以上）の点だけ | 決定52・53、1回目のレビューの8 |
| (0.5,0.5)・(0.9,0.9)で計算したBの列は記録だけ | 決定54の「記録だけ」 |
| 単純な増加：1/4×で始め、τ_i＝⌈(t0＋i·d)T⌉（i＝0〜3）。2倍はread≥τ_iとなる最初のstepの境目で行い、その境目のreadで10(T−read)＜Tなら2倍にしない（以後も2倍にしない）。τ_i≤0は始めから済み | 決定56・64・52（todo9 578〜584行）、下書き2のレビューの8 |
| token基準のLRの進み＝read/T（readとTは整数）。最後のstepはB_actual＝min(B_sched, T−read)でちょうどTで終える。LRはB_schedで、正規化とβはB_actualで計算 | P5、1回目のレビューの8、2回目のレビューの7 |
| 評価：read≥m×65,536,000の最初の境目（read＜T）、read＝0、read＝T | 2回目のレビューの7 |
| R_l＝‖W_l‖_F（float64、`Hooks._norms`と同じ式）、合成はD_up＝ΣR_l(D0_l−√max(ip_A·ip_B,0)·wn_l)、N＝ΣR_lν_l、n＝κ_w N²、m＝D²（D≤0ならm＝None） | 決定68・69（todo9 653〜675行） |
| 名前ごとのR_lの比の確かめ（q・k・v 1、attn.proj 1.25、mlp.fc 3.0、mlp.proj 3.0、±1%） | todo9 659行 |
| 記録：probe、全推定量のn_k・m_k・Bの列。学習の小分けの記録・NSの記録・保存はなし。`Recorder`は段階2のKの規則のrunと同じ（`SWEEP_RECORD=1`、13,107,200 tokensごと） | 決定90 |
| stepごとのB・1 stepの時間・probe・評価・起動・compileの秒、SMクロックと電力。改定5の比べから`Recorder`のstepを除く | P8、todo9 263〜266行、2回目のレビューの7、決定100のE |
| θと点ごとのn・mを画面・W&B・ledger・consoleに出さない | 決定94・96 |

## 4. 写しの差（元：`scripts/track3_sweep37_tuned.py`、main `22541a1`〔`917183f`と同じ〕、SHA-256 `82e25267bf0fc4a1…`）
- D1（1〜18行 docstring）：11-4aの写しであることと、D1〜D11だけが差であることを書く。
- D2（34〜37行 import）：`track3_muonh_s3 as S3`・`track3_muonh_composite as COMP`を足す（`sweep`・`track3_muonh_hparams`・`cbs`は残す）。
- D3（56〜69行 loader）：`distributed_data_generator`は評価のデータにだけ使う（変えない）。学習は`S3.TokenLoader`（`next(B)`でBごとに読む。shardを替える規則`pos + B + 1 >= len(tokens)`、`guard_train_files`、int32/int64への変換は元と同じ。Bが一定なら元と同じ列を出す）。
- D4（277〜288行 設定）：`sweep.load_config`・`cbs.load_config`・`hparams(...)`の代わりに`S3.load_config()`。shardの計画は`S3.shard_bound(T, 2,097,152)`（各shardで最大B_max＋1 tokensを捨てるとして、使うshardの数の上限。T＝5,439,488,000で56【計算、確認役Pも一致】）を`cbs.reserved`に渡す。
- D5（304行と338〜352行 optimizer）：304行の`train_steps = cfg.train_steps`を除き、以後はT（`s3cfg.tokens`）を使う。初めの値は`S3.aux_lrs(B_start)`・`S3.matrix_lr(B_start, mult)`・`S3.betas(B_start)`（tuple）。cooldownの割合は1×の`dang`の行。
- D6（357〜366行 `set_hparams`）：`set_hparams(read, B_sched, B_actual)`：進み＝read/T（`assert 0 <= read < T`）、etaは元と同じ式・同じ順の演算、`group["lr"]＝base(B_sched)×eta`、AdamWの各groupの`group["betas"]＝S3.betas(B_actual)`。B＝1×・T＝K×524,288では、read/T＝step/Kが同じdouble（正しく丸めた割り算で同じ有理数【計算、確認役Pが5つのKで確かめた】）、base＝0.018×1.0×1.0＝0.018・0.6×1.0…、betas＝(0.858579, 0.975)で、元と同じ値になる。
- D7（367〜369・383行 評価・記録・保存のstep）：token基準（3節）。`S3.AdaptRecorder`（`sweep.Recorder`の子。`eval`・`after_step`・`save`・`summary`で、tokensをread、`batch_tokens`をB_actual、`train_loss_batch`を÷B_actualにする）。保存のstepは`fixed`だけ。`save`の`data_position`は`TokenLoader`が数える値：`dict(shard=i, file=f, pos=p)`で、iは最後のbatchを読んだshardの名前の順の番号、fは`str(path)`（`sorted(Path.cwd().glob(pattern))`の要素。`shard_plan`の`file`と同じ書き方）、pはそのbatchの後の位置。batchを読む前（step 0）は`shard=0, pos=0`。shardを使い切った直後は、次のshardではなく使い切ったshardとその位置（`sweep.data_position`の`step <= done + batches`の規則と同じ）。B＝1×では`sweep.data_position(plan, step)`と同じ値になる。
- D8（370〜382行 `hparams.json`）：mode・水準・倍率・T・推定量・計画のpath・`plan_key`・初めのgroupの値・関数のファイルのSHA-256。θの値と計画のJSONのSHA-256は書かない（SHA-256は`s3_plan_ref.json`、決定108）。t0は書く（決定94：t0は人が見てよい）。
- D9（384〜385行 Hooks）：`cbs.Hooks`は使わない（固定のB・Kが前提。1回目のレビューの8）。`S3.ProbeDriver`：probeの日程、`cbs.cbs_determinism`の中で`P.probe_data(..., m=2k)`と`ProbeRecorder.record_probe(model, params, names, tracker, data, step, tokens=read, m=2k, lr_mult=行列のeta, weights=params, beta=mu, K=step+1, mb_seq=8, k=1)`（`Hooks.before_step`と同じ引数。trackerは`E.Alg1Tracker(PROBE_KEYS, 0, 0)`で、記録(C)だけ）、R_l、合成、Bの更新。
- D10（392〜461行 loop）：`for step in range(train_steps + 1)`を、readがTに達するまでのloopにする。境目の順は元と同じ：評価→保存→（read＝Tなら終わり）→probeとBの更新→B_actualを決める→batchを読む→microbatch（数＝B_actual÷65,536。440行の`log_this`はtoken基準の記録のstep、445行の`rec.microbatch(i, loss)`は元のまま呼ぶ）→all_reduce→`rec.full_batch`→（`TRACE=1`なら「正規化の前」の勾配の二乗和：`rec.full_batch`の直後、tensorごと）→正規化（B_actual≠B_1×のとき全`p.grad.mul_(B_1×/B_actual)`）→`set_hparams`→（`TRACE=1`なら「正規化の後」の勾配の二乗和：`opt.step()`の直前、tensorごと。MuonHの`grad.lerp_`が`opt.step()`の中で勾配をその場で書き換えるので、後は必ず`opt.step()`の前に測る。二乗和はtensorごとに`g.float().pow(2).sum()`（float32の和）をとり、float64に変えて記録し、前と後の値を1つのtensorにまとめて1 stepに1回だけGPUから読む。決定107）→`rec.lr`→`opt.step()`→`rec.after_step`→`zero_grad`→console。`hooks.begin_microbatches`・`after_microbatch`・`before_opt_step`は呼ばない（決定90）。consoleの行は10節のH。
- D11（462〜463行 終わり）：`rec.finish()`と`driver.finish()`（6節の`s3_summary.json`）。

## 5. 合成と補助の値のモジュール
### 5.1 `scripts/track3_muonh_composite.py`（torchなし、標準ライブラリだけ）
- `radius_check(names, w_frob)`：blockごとに`attn.q`のR_lで割った比が3節の値の±1%に入るか。返り値は合否と外れた名前の数（値は返さない）。
- `composite_R(mats, w_frob, kappa_w)`：`mats`は`record_probe`の行の`matrices`（`nu`・`D0`・`ip_A`・`ip_B`・`wn`・`invalid`）。N・D_up・n＝κ_w N²・m・note・`invalid`（どれかの行列がinvalid）を返す。D≤0（または有限でない）ならm＝Noneで、noteは`signal <= 0: D = …`（`alg1_terms2`と同じ扱い、`E.SIGNAL_NOTE`と同じ書き出し）。
- `alg1_terms_R(row, w_frob)`：行の`kappa.kappa_w`を使い、`{"muonh_up": (n, m, note)}`を返す。11-4b・11-3cも同じ関数を読み込む。w_frobがnullの点は0 step目の`w_frob`で代える（todo9 658行）。
- `s1_d0`のn・m・noteは、`record_probe`の行の`alg1_terms["s1_d0"]`（`alg1_terms2`が作る、N_s1²とD_S1²）をそのまま使う。記録(C)（c_l重みの`muonh_*`）も同じ行にあるので、ここでは計算しない。
### 5.2 `scripts/track3_muonh_s3.py`（torchは`TokenLoader`・`AdaptRecorder`・`ProbeDriver`だけが使う。ほかは標準ライブラリ）
- `matrix_lr(B_sched, mult)`＝`0.018 * mult * math.sqrt(B_sched / 524288)`、`aux_lrs(B_sched)`＝`lr_1x * min(1.0, math.sqrt(B_sched / 524288))`（embed 0.6・head 0.00625・scalar 0.02、`hparams("dang", 524288)`から読む）。値の例【計算、確認役Pも一致】：1/4×で0.009・0.3・0.003125・0.01（表と同じdouble）、2×の行列のLRは0.0254558441…（表は0.0254558、相対1.73×10⁻⁶）。1/2×は表（`dang_interp`、`track3_muonh_hparams.py` 73〜82行）が表示の桁で書いた値なので、閉じた形と少し違う（行列0.0127279と0.01272792…、embed 0.424264と0.42426407…、head 0.00441942と0.004419417…、scalar 0.0141421と0.01414213…）【照合済：確認役S・U】。どれも段階2の固定batchの曲線との差として無視できる大きさで、この差をdocstringに書く。
- `betas(B)`：(β1, β2)のtupleを返す。行のBでは`hparams("dang"|"dang_interp", B)`の値。行のあいだは`1−exp(lerp(ln(1−β_lo), ln(1−β_hi), (ln B−ln B_lo)/(ln B_hi−ln B_lo)))`。値の例【計算】：3/8×（196,608）(0.81928, 0.990497)、3/4×（393,216）(0.848033, 0.981176)、3/2×（786,432）(0.88453, 0.963051)、3×（1,572,864）(0.9, 0.942014)。1/4×より小さいB（最後のstepだけで起きる）は1/4×の行（10節のD）。1/2×の値はDangらの値ではなく自分たちの補間（決定15）と、docstringと記録に書く。
- `next_batch(n, m, theta, B_k)`＝`min(2097152, max(B_k, 65536 * ceil(n / (theta**2 * m) / 64)))`（n/mは系列の単位、`seq_tok`と同じ）。n・mが有限でない・mがNoneか≤0なら`B_k`。
- `eligible(read, T)`＝`20*read > 3*T and 10*(T-read) >= T`（整数）。
- `simple_schedule(t0_text, T)`：τ_i＝⌈(Fraction(t0_text)＋i·Fraction(192,1000))·T⌉（i＝0〜3）。`simple_next(read, T, done)`：read≥τ_iとなる最初の境目で、そのreadで`10*(T-read) >= T`なら2倍、そうでなければ以後2倍にしない。
- `bias_ratio(beta_hist, t)`＝`(1−Πβ1)/(1−β1_t^t)·√((1−β2_t^t)/(1−Πβ2))`（epsは無視）。決定98の値（1/4×→1/2×をstep 100・260・650・975で切り替え：1.2284・1.089・1.0077・1.001）を再現する【計算：照合済】。
- `TokenLoader`、`shard_bound`、`AdaptRecorder`、`ProbeDriver`（4節）、`load_config`、`config_line`（θを含まない）、`OPEN_KEYS_S3`（6節）。

## 6. 記録と出力（`SWEEP_OUT`の下。11-4b・cが読む形）
- 隠すのはθと点ごとのn・m（推定値）。Bの列は開いてよいファイル（probeのstep、評価の行、stepごとの時間）から復元できるが、研究上の穴は決定96で閉じている。
- 開いてよい（人が見てよい）：`hparams.json`（D8）、`summary.json`（`AdaptRecorder`：finished、mode、T、step数、tokens＝T、評価の点の数、val lossがすべて有限か、最終val loss、shardの使用、コードのSHA-256）、`s3_summary.json`（finished、step数、probeの回数と状態の数〔ok・invalid・no_estimate・error〕、更新に使えた点の数、Bが変わった回数、半径の確かめの合否、bias補正の印〔はい／いいえ〕と倍率の最大・最小、probeの秒の中央値と1回目、評価・起動・compileの秒、Bが一定の区間のΔ_nの比べの印〔10節のE〕、`errors`の数）、`s3_steps.jsonl`（stepごと：step、read、B_sched、B_actual、行列のeta、betas、正規化の係数、bias補正の倍率、1 stepの時計の値〔consoleと同じ同期しない値〕。`TRACE=1`ならtrain loss、groupごとの更新のノルム・実際の`lr`。勾配の二乗和はここに書かない、決定107。更新のノルムはtodo9 69行の「開いてよいもの」〔`update_norm`〕に当たる）、`cbs_events.jsonl`（probeのstep・m・区画・状態・秒、`w_frob`。Hooksと同じ欄）、`gpu_memory.csv`・`gpu_clock.csv`（SMクロック・電力・電力の上限・クロックを下げた理由。段階2の`todo9_s2_run.sbatch`と同じ形）、logファイル（`logs/<uuid>.txt`）とconsole。
- 閉じる（人は見ない。`closed.tgz`にまとめる、段階0の5.2と同じ扱い）：`cbs_probe.jsonl`（`record_probe`の行。記録(C)を含む）、`s3_alg1.jsonl`（probeごと：k、step、read、区画、更新に使えたか、推定量ごとのn・m・note・status、R_l重みの`muonh_up`のn・m・note、駆動の推定量の(0,0)のB_{k+1}と(0.5,0.5)・(0.9,0.9)のBの列）、`metrics.jsonl`（ファイル全体。gradの行を含むため。評価のval lossは`summary.json`とconsoleにある）、`s3_trace.jsonl`（`TRACE=1`のstepごと・tensorごとの正規化の前と後の勾配の二乗和。todo9 69・423行が`Recorder`の`batch_sqsum`を閉じるのと同じ理由：Bの違う点の全batchの二乗和から雑音の規模を計算できる。決定107）、`s3_plan_ref.json`（計画のJSONのpathとSHA-256、決定108）。θは写しのどのファイルにも書かない。
- ledgerとW&Bに通す欄：`S3.OPEN_KEYS_S3`に、通してよい欄の名前だけを並べる（`hparams.json`の上の欄からθのpathの中身を除いたもの、`summary.json`と`s3_summary.json`の上の欄）。ほかの欄は通さない（拒む名前の一覧ではなく、通す一覧）。11-4cの書き込みとW&Bの送信がこの一覧を使い、11-4cのテスト（決定96）が目印のθ・n・mが通らないことを確かめる。
- 11-4b・cが使うもの：窓Wのtokens÷stepsは`s3_steps.jsonl`から、Δ_nは`s3_steps.jsonl`とconsoleから、bias補正の印は`s3_summary.json`から、クロックと電力は`gpu_clock.csv`から。

## 7. 確かめのjob（1つのjob `exp03-todo9-s3-check`、`~/soap-cbs-s3`から。合否は投入の前にこの節で固定）
### 7.1 sub-run（順に走らせる。新しい写しのsub-runはすべて`LEVEL=0950`・`MULT=1000`）
| 名前 | コード | 設定 | 時間【推測】 |
|---|---|---|---|
| `det_s2` | `track3_sweep37_tuned.py`（変えない） | `MUONH_SETTING=dang`、`SWEEP_BATCH_TOKENS=524288`、`SWEEP_TRAIN_STEPS=300`、`MUONH_PROBE=grid`（step 125・250、m＝1・2）、`SWEEP_RECORD=1`、`SWEEP_SAVE_STEPS=250`、決定論（`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True)`、段階0のrun 3と同じ） | 約15分 |
| `det_s3` | 新しい写し | `MODE=fixed`、`B=524288`、`T=157,286,400`（300 step）、`PROBE=on`（step 250、k＝1、m＝2）、`SWEEP_RECORD=1`、`SWEEP_SAVE_STEPS=250`、同じ決定論 | 約15分 |
| `det_q_s2` | `track3_sweep37_tuned.py`（変えない） | `MUONH_SETTING=dang`、`SWEEP_BATCH_TOKENS=131072`、`SWEEP_TRAIN_STEPS=300`、probeなし、`SWEEP_RECORD=1`、`SWEEP_SAVE_STEPS=1,250`、同じ決定論（決定105・106） | 約8分 |
| `det_q_s3` | 新しい写し | `MODE=fixed`、`B=131072`、`T=39,321,600`（300 step）、`PROBE=off`、`SWEEP_RECORD=1`、`SWEEP_SAVE_STEPS=1,250`、同じ決定論（決定105・106） | 約8分 |
| `jump_on`・`jump_off` | 新しい写し | `MODE=forced`、`FORCED=0:131072,131072000:262144,141557760:524288,162529280:1048576,204472320:2097152`、`T=288,358,400`（1/4× 1,000 step、1/2×・1×・2×各40 step、4× 40 step）、`NORMALIZE=on|off`、`TRACE=1`、通常のモード | 各約13分 |
| `one_on`・`one_off` | 新しい写し | `FORCED=0:131072,131072000:2097152`、`T=209,715,200`（1/4× 1,000 step、4× 37 stepと最後の1,048,576 tokensの1 step）、`NORMALIZE=on|off`、`TRACE=1` | 各約10分 |
| `simple_neg` | 新しい写し | `MODE=simple`、`T=131,072,000`、t0＝−0.1（計画のJSONから）：τ＝−13,107,200（始めから済み、1/2×で始まる）・12,058,624・37,224,448・62,390,272【計算】。1/2× 46・1× 48・2× 24・4× 32 stepと最後の1,572,864 tokensの1 step、計151 step | 約8分 |
| `simple_stop` | 新しい写し | `MODE=simple`、`T=131,072,000`、t0＝0.35：τ＝45,875,200・71,041,024・96,206,848・121,372,672【計算】。4つ目の境目のreadは121,372,672≥0.9T（117,964,800）なので4×にしない。1/4× 350・1/2× 96・1× 48・2× 33 stepと最後の262,144 tokensの1 step、計528 step | 約8分 |
| `alg1_up` | 新しい写し | `MODE=adapt`、`ESTIMATOR=muonh_up`、θ＝0.01（10節のJ）、`T=393,216,000`（probeはk＝1・2の2回、どちらもread＞0.15T＝58,982,400、倍率0.667・0.331【計算】）、通常のモード | 約17分 |
| `alg1_s1` | 新しい写し | `alg1_up`と同じで`ESTIMATOR=s1_d0` | 約17分 |
| `fused_beta` | 小さな検査（GPU） | 7.2のfused | 1分 |
- θ・t0の渡し方：sbatchがjobの出力のディレクトリ（`$PROJECT`の下、gitの作業ツリーの外。終わりの「作業ツリーがclean」の確かめを壊さないため）に作り物の計画のJSON `check_plan.json`（`{"theta": "0.01", "t0_neg": "-0.1", "t0_stop": "0.35"}`）を書き、`MUONH_S3_PLAN`にそのpath、`MUONH_S3_PLAN_KEY`に`theta`・`t0_neg`・`t0_stop`を渡す（第1波と同じ読み込みの経路を通す）。θ＝0.01は推定値によらない値なので、このJSONは開いてよい。
- 切り替えをstep 1,000の後に置く理由（`jump_*`・`one_*`）：決定98のbias補正の倍率が1/4×→1/2×で1.0008、1/4×→4×で1.0008【計算】になり、跳ねの測りに補正の効果が混ざらない。`simple_*`は早い切り替えでbias補正の印が出うる（記録だけ、決定98）。
- 時間：確認役Pの約113分（下書き2の9本）＋`simple_*` 2本約16分＋`alg1_s1`約17分＋`det_q_*` 2本約15分＝約161分【推測：時間の表のt(B)、compileを各3分、決定論のrunを通常の2倍と仮定。確認役Rが各sub-runを計算し直して約135分＋評価・probeのcompile・記録の上乗せとし、妥当な範囲とした】。時間の上限ceil((1.3×9,660＋900)/3,600)＝4時間（spec 11-2 6節の式）、確保8 SU、見込み約5.4 SU。段階3の200 SU（決定99）に数える。
### 7.2 合否（`scripts/track3_muonh_s3_check.py`、出すのは合否・数・理由の種類だけ。θ以外の推定値・n・mは出さない）
- (i) 決定論のビット一致（すべて満たして合格）：
  1. step 250の保存：modelの全tensor、AdamWの`exp_avg`・`exp_avg_sq`・`step`、MuonHの`momentum`が`torch.equal`。param_groupsの`lr`・`betas`・`eps`・`weight_decay`・`mu`が等しい。`data_position`が等しい（D7）。
  2. `metrics.jsonl`：eval（step 0・125・250・300のval loss）、lr、grad（step 0〜275の25の倍数）の行が、`train_time_s`以外のすべての欄で等しい（floatはJSONの文字列で）。
  3. step 250のprobeの行（`cbs_probe.jsonl`、m＝2、区画1）：`seconds`・`first_call`・`alg1`（trackerの前の点の有無で違う）以外のすべての欄が等しい。
  4. `det_s2`の行の`matrices`と、`cbs_events.jsonl`のstep 250の`w_frob`から`composite_R`で計算したn・mが、`det_s3`の`s3_alg1.jsonl`のk＝1の値とビット単位で等しい。
- (i') 1/4×の固定batch（決定105・106。`det_q_s2`と`det_q_s3`。すべて満たして合格、外れたら不合格〔exit 1〕）：
  1. step 0の`metrics.jsonl`のgradの行のうち、正規化の前に決まる欄（`tokens`・`batch_tokens`・`first_mb_tokens`・`first_mb_sqsum`・`batch_sqsum`・`train_loss_first_mb`・`train_loss_batch`）と、MuonHのgroupの`update_norm`が等しい。AdamWのgroupの`update_norm`は記録だけ（gradの行は`opt.step()`の後の`after_step`で書かれ〔`track3_sweep_common.py` 350〜362行〕、判定3が許すepsのずれでAdamWの`update_norm`の下位ビットが変わりうるため【照合済：確認役U】）。
  2. step 1の保存で、`det_q_s3`のAdamWの`exp_avg`・MuonHの`momentum`が`det_q_s2`の値の4倍、`exp_avg_sq`が16倍と`torch.equal`（4・16を掛けるのは丸めのない2の冪の掛け算）。MuonHの行列のparameterが`torch.equal`。`step`が等しい。
  3. step 1の保存で、AdamWのparameterの等しくない要素が、すべて`det_q_s2`の側で√v̂＜2×2²⁴×1e-10（≈3.36×10⁻³。v̂＝`exp_avg_sq`/(1−β2)はstep 1でだけ成り立つ式で、β2は`det_q_s2`の保存の`param_groups`から取り、float64で計算する）の要素の中にある。根拠：float32でm/(s＋eps)と4m/(4s＋eps)が食い違うのはs＜2⁻⁹≈1.953×10⁻³の要素だけ【計算：確認役U・チャットのClaude、200万通り】。閾値3.36×10⁻³はこの範囲を約1.72倍の余裕で覆う（判定の道具とkernelの√の丸めの違いの余裕。決定106の記録の「s≲1.68×10⁻³」は分母だけを比べた値で不正確だった）。等しくない要素の数とその割合を出す。
  4. step 1の保存で、param_groupsの`lr`・`betas`・`eps`・`weight_decay`・`mu`と`data_position`が等しい。
  5. 記録だけ（合否に入れない）：step 250の保存のtensorごとの相対差の最大と等しくない要素の数、`metrics.jsonl`のevalの行のval lossの差。epsのずれは1要素でも250 stepで全体に広がり、原因を見分けられないため（決定106）。
- 「切り替えのstep」は、B_schedが変わったstep（`forced`はFORCEDの点、`simple`はscheduleの2倍の点、`adapt`はprobeの境目でのBの更新）。最後のstepでB_actual＜B_schedとなるのは切り替えに数えない（下書き3のレビュー、確認役Q：最後の端数のstepでもB_actualは変わる）。step 0の初めのB（`simple`でτ_0≤0のため1/2×で始まる場合を含む）も切り替えに数えない。
- (ii) Bの切り替え（決定101・103。`jump_on`・`one_on`で合否）：
  1. 全stepのtrain lossとval lossが有限。
  2. 正規化の確かめ（決定103・107）：次のstepで、`model.named_parameters()`のすべてのtensorごとに、勾配の二乗和（`s3_trace.jsonl`）の「正規化の後÷正規化の前」が(B_1×/B_actual)²と相対1e-3以内（前が0のtensorは後も0）、記録した名前の集合が`named_parameters()`の名前の集合と一致。`p.grad`がNoneのtensorがあれば不合格（段階2の写しは全parameterに勾配がある前提で`assert p.grad is not None`、448行）。二乗和はtensorごとに`g.float().pow(2).sum()`（float32の和）をとり、float64に変えてから比を計算する。許容1e-3は係数が2の冪のときだけ使う（下の対象のstepはすべて2の冪。2の冪では比がfloat32・bfloat16ともちょうどc²になる【模擬：確認役T、1,400通り】）。対象のstepは、各切り替えのstep（`jump_on`はstep 1,000・1,040・1,080・1,120、`one_on`はstep 1,000）、最後のstep（`one_on`はB_actual＝1,048,576で係数1/2）、Bが1×でない一定区間の1 step（両方ともstep 500、1/4×で係数4）。抜け・二重・逆向き・一部のtensorの抜け・B_schedとB_actualの取り違えを捕まえる【推論】。正規化は`p.grad.mul_`でtensor全体に掛かるので、tensorの中の一部だけの抜けは起きない【推論】。別の場所でもう一度掛ける誤りは(i')の2で捕まえる。出すのは合否、外れたtensorの数と名前だけ。
  3. 最後のstepでtokensがちょうどT（`one_*`は最後のB_actual＝1,048,576）。
  4. 記録だけ（合否に入れない）：各切り替えのstep sで、正規化の後の全体の勾配の二乗和の比（sの値÷s−10〜s−1の中央値。閉じるファイル`s3_trace.jsonl`から道具が計算し、閉じたファイルに書く。決定107）。見込みは正規化ありで1前後、なしで2以上、4×への一跳びで16以上（模擬で30〜136）【模擬：確認役P・R】。step間の比は、正しい実装でも1.25を約4〜42%で超え、二重の正規化を見逃すので合否に使わない【模擬：確認役R】。ほかに、補助AdamWの3 groupとMuonHの更新のノルムの比÷実際の`lr`の比（記録したgroupの`lr`、eta込み）、s〜s＋9とs−10〜s−1のtrain lossの平均の差、`*_off`の同じ量、bias補正の倍率の最大。lossの跳ねが大きくても止めず、段階3の報告に書く（決定101）。
- (iii) Algorithm 1の経路（`alg1_up`・`alg1_s1`のそれぞれ）：probeが2回（m＝2・4、区画1・3）、各点のstatusの種類、B_schedが少なくとも1回変わった、k回目の後のB_schedが`next_batch`（`s3_alg1.jsonl`のn・mから道具が計算し直す）と等しい、B_schedが減らない・65,536の倍数・131,072〜2,097,152、B_schedが変わるのはprobeの境目だけ、最後のstep以外でB_actual＝B_sched、tokensがちょうどT。B_schedが一度も変わらなければ合否を出さず「未確認」（exit 2）。出すのは合否・probeの回数・statusの数・Bが変わった回数だけ。
- simple（`simple_neg`・`simple_stop`のそれぞれ）：B_schedが変わったstepの境目のreadと新しいB_schedが、`simple_schedule`・`simple_next`を記録したreadの列に当てて計算し直した値と一致（`simple_neg`は1/2×で始まり2倍が3回、`simple_stop`は2倍が3回で4×にならない）、最後のstep以外でB_actual＝B_sched、最後のstepのB_actual（`simple_neg`は1,572,864、`simple_stop`は262,144）、tokensがちょうどT、train lossとval lossがすべて有限。
- fused：(a) 1,000要素のfloat32のparameter 1つ、(b) 写しと同じ作り方のAdamW（3 group：bfloat16の64×32の行列、float32の64×32の行列、float32の長さ64のvector。`fused=True`、eps 1e-10、wd 0.0）。勾配は0.5〜1.5の一様乱数（`torch.Generator`、seed 20261030、CPUで作ってGPUへ）。1 step目を(0.8, 0.993629)で、2 step目の前に全groupの`group["betas"]`を(0.9, 0.934418)に替える。2 step後の`exp_avg`・`exp_avg_sq`を、float64の式（式に入れる勾配はparameterの型に丸めた値）で計算した値とノルムの相対差（‖観測−式‖/‖式‖）で比べる：新しいβの式とfloat32で1×10⁻⁵以下（決定104）・bfloat16で1×10⁻²以下、古いβの式とはfloat32で1×10⁻²以上・bfloat16で1×10⁻¹以上違う。bfloat16の許容は決定102（模擬で新しいβとの差m 0.23%・v 0.37%、古いβとの差m 23%・v 487%。`scratchpad/fused_bf16.py`）。float32の許容は決定104（模擬の最大差2.6e-7【模擬：確認役R】）。さらに(a)のparameter（lr 1e-3、初期値1.0）で、2 step目の更新量Δp（2 step後−1 step後）を、今のβ（2 step目のβ）で補正した式（bias補正1−β1²・1−β2²）とノルムの相対差1×10⁻³以下、1 step目のβで補正した式・使ったβの積（1−0.8·0.9、1−0.993629·0.934418）で補正した式とはそれぞれ0.1以上違うこと（決定104。模擬で今のβの式と8.1e-6、ほかの2つの式とは4.99・0.96〔この節の定義：分母はほかの式のノルム〕。`scratchpad/s113b/bias_param.py`。決定104の記録の「0.83・0.49」は分母を今のβの式にした値で、定義と合っていなかった【計算：確認役T、チャットのClaudeが再計算】）。bfloat16のgroupではΔpを比べず（刻み2⁻⁸が更新量より大きい）、各groupの`exp_avg.dtype`を記録する。
- 全体：(i)・(i')・(ii)の1〜3・(iii)・simple・fusedがすべて合格で合格（exit 0）。どれかが不合格（exit 1）は止める条件（CLAUDE.md 8節）で、段階3の第1波を投入しない（決定95）。(i')の「一致しない」、(iii)の未確認、形が違う・足りない（exit 2）はユーザーに聞く。
### 7.3 sbatchとsubmit
- `todo9_s2_run.sbatch`の形を写す：`SWEEP_*`・`PROBE_*`・`MUONH_*`をunset、作業ツリーが`$HOME/soap-cbs-s3`（`pwd -P`で比べる）、clean、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`、`data/fineweb10B`のlinkの先が`$PROJECT/data/track3/fineweb10B`、版・GPU・`gpu_memory.csv`・`gpu_clock.csv`の記録、USR1とSIGTERM、終わりに作業ツリーがcleanか。sub-runごとに別のtorchrunの過程と別の`SWEEP_OUT`、sub-runごとに1つのledger（10節のK）。submitは、`sacct`のJobName `^exp03-todo9-s3-`の使った量＋走っているjobの上限＋今回の8 SUが200 SU以下か確かめる（決定99）。

## 8. CPUのテスト
1. `betas`・`aux_lrs`・`matrix_lr`：`betas`はすべての表のB（1/4×・1/2×・1×・2×・4×）で表の値と`==`。`aux_lrs`・`matrix_lr`は1/4×・1×・4×で表の値と`==`、1/2×・2×で表の値と相対1e-5以内（表が表示の桁で書いた値のため、5.2）。1×で(0.858579, 0.975)・0.6・0.00625・0.02・0.018と`==`、5.2の例の値（1e-12）、`betas`がtuple、β1・β2はBについて単調非減少・単調非増加（β1は2×・4×とも0.9）。
2. 進み：B＝524,288でK＝300・3,250のすべてのstepで`read/T == step/K`、評価・記録のstepが`sweep.eval_steps`・`record_steps`と同じ、`AdaptRecorder`の`data_position`が`sweep.data_position(plan, step)`と同じ。
3. probe：T＝1,703,936,000でBを1/4×固定のとき12回、更新に使える点はk＝2〜11の10点（todo9 527行）。境目の値（read＝0.15T、read＝0.9T）で`eligible`が整数の規則どおり。T＝5,439,488,000で41回、区画は81以下（83区画）。probeの位置のずれは最大B−65,536（4×で2,031,616 tokens、Iの1.55%【計算】）。
4. `next_batch`：切り上げ、max、上限、n・mが無効・m＝Noneのとき。同じn・mの列で`E.Alg1Tracker(…, 0, 0)`のb_candから作るBと一致（10節のFの確かめ）。
5. 単純な増加：t0＝0.18で2倍が0.18・0.372・0.564・0.756、7.1の`simple_neg`・`simple_stop`の境目とstep数、境目がτ_iをまたぐとき最初の境目で2倍、0.9Tの判定がその境目のread、τが分数どおりの整数。readがτ_iをまたぐ場合は確かめのjob（GPU）では走らない（7.1の`simple_*`はどちらもreadがτにちょうど一致する【計算：確認役R】）ので、このテストだけが見る。
6. 最後のstep：B_actual＝T−read、LRはB_sched、正規化・βはB_actual。判定（7.2）で、最後のstepのB_actualの変化が切り替えに数えられないこと（`one_*`・`simple_*`の形と、(iii)でk＝2に4×になり最後のstepが切られる形）。
7. 正規化：小さなCPUのmodelでmicrobatchの勾配を足した後、正規化した`p.grad`が正規化の前の`p.grad`のちょうどB_1×/B_actual倍（`torch.equal(g_after, g_before * (B_1x / B_actual))`）、B＝1×では`p.grad`が変わらない（決定101）。7.2の(ii)2の判定が、作り物の記録で、抜け・二重・逆向き・1つのtensorだけの抜け（二乗和に占める割合が1e-4のtensorを含む）・tensorの集合の欠けを不合格にし、正しい値を合格にする（決定103・107）。7.2の(ii)2で、前が0で後が0でないtensorと、`p.grad`がNoneのtensorを不合格にする。7.2の(i')の判定が、作り物の保存で、4倍・16倍のビット1つの違い、epsの効かない要素（√v̂≥3.36×10⁻³）のずれを不合格にし、epsの効く要素だけのずれを合格にする。gradの行でAdamWのgroupの`update_norm`だけが違う作り物は合格、正規化の前に決まる欄かMuonHの`update_norm`が違う作り物は不合格（決定106）。
8. 合成：2〜3行列の手計算、D≤0でm＝None、invalid、`radius_check`が#37の初期化の比で合格・名前を入れ替えて不合格、`s1_d0`のn・mが行の`alg1_terms`と同じ。
9. `bias_ratio`：5.2の4つの値（小数4桁）。
10. `TokenLoader`：作り物のshard（.bin）で、Bが一定なら元の`distributed_data_generator`と同じ列、Bを変えたときshardの替わり方が規則どおり、`data_position`がD7の規則どおり。`shard_bound`。
11. 漏れ：目印のθ（例0.123456789）とn・mを入れて、6節で「開いてよい」としたすべてのファイル（`hparams.json`・`summary.json`・`s3_summary.json`・`s3_steps.jsonl`・`cbs_events.jsonl`・保存の`config`・logファイル）、`config_line`、console用の文字列、エラーの文（計画のJSONの読み込みの失敗を含む）、判定の出力、`OPEN_KEYS_S3`で選んだ欄に目印が現れない。`S3.load_config()`が返すConfigの`asdict`にθがない。あわせて、既知の作り物の計画のJSONのSHA-256の16進の文字列と、目印の勾配の二乗和の値（例1234.5678）を入れ、開いてよいすべてのファイル・console・logファイル・ledgerの行・判定の出力をその文字列で検索して現れないことを確かめる（欄の名前だけでなく値で。決定107・108）。
12. 写しの差（`tests/test_sweep37_adapt.py`）：新しい写しと`track3_sweep37_tuned.py`の差が4節のD1〜D11の範囲だけ（10節のN）。
13. 判定：作り物の保存・記録で、ビット1つの違い・欄の違い・閾値の境目・Bが変わらない(iii)のexit 2が7.2どおり。既存のテストは変えずに全部通る。

## 9. 守ること
- 変えない：`CODE_FILES_S2`の10ファイル（`track3_sweep37_tuned.py` `82e25267bf0fc4a1…`、`track3_sweep_common.py` `a2b14edab38b23c2…`、`track3_muonh_hparams.py` `3fc744b2f512cfe9…`、`track3_sweep37_cbs.py` `0eb59aa2ade88ad7…`、`track3_cbs_probe.py` `70503978f486d528…`、`track3_cbs_estimators.py` `ca8270a9005133c3…`、#37 `0e6bec478444692c…`、`track3_muonh_blind_check.py` `613c811a37b0ca6c…`、`track3_muonh_s2_check.py` `f23c873d28f3d344…`、`track3_muonh_check.py` `140ce909a761893a…`）、`RECORDED_FILES_S2`、既存のtests・sbatch・ledger・結果・W&Bのrun、todo9.md。受け入れで`git diff 22541a1 -- <各ファイル>`が空であることを示す。
- ブランチ`feat/11-4a-muonh-s3-adapt`、mainへ`git merge --no-ff`、commitの末尾に会話のattributionの行。commitとpushはユーザーが承認してから。Bridges-2では編集しない。`~/soap-cbs-s3`はこのcommitの後、確かめのjobの前に作る（決定93）。段階2の`~/soap-cbs-muonh`には触れない。
- CLAUDE.md（10節に1行、5節の流れMの例外に1行）：
  - 10節：「A sixth working tree on Bridges-2, `~/soap-cbs-s3` (a separate clone, pull only), is for stream M's stage 3 jobs (specs 11-4a to 11-4c, todo9), the check job included. Pull in it only while no stage 3 job is running or waiting; stage 2 stays in `~/soap-cbs-muonh` (decided 2026-10-30, decision 93).」（置き場所は、流れKの「- A fifth working tree on Bridges-2, `~/soap-cbs-klsoap`」の項目の次〔その項目は1行〕、「- Charging:」の前。番号と置き場所は10節のM）
  - 5節：「Stream M's stage 3 (decided 2026-10-30, spec 11-4a) has the W&B group `exp03-step5-muonh-s3`; a stage 3 run has no fixed B or K, so its runs are named `exp03-step5-muonh-s3_<role>_mu<level>_T<tokens>_j<jobid>` (roles `adapt_up`, `adapt_s1`, `simple`, `nocal_up`, `nocal_s1`, `rep_up`) and the check job's sub-runs `exp03-step5-muonh-s3_check_<sub-run>_j<jobid>`; `job_type` and the ledger role are `step5_muonh_s3_<role>`; ledger `method` is `muonh_s3`. Its jobs are named `exp03-todo9-s3-<role>[-mu<level>-T<tokens>]`.」（較正のrunとAnvilの確かめは10節のL）

## 10. 実装の扱い（決定100：2026-10-30 12:37 EDT、ユーザー「推薦通りでいいです」。下のA〜Nはすべて推薦どおり。H・I・Kの文は下書き2のレビューと決定101で直した）
- A モジュールの分け方：`track3_muonh_s3.py`（補助の値・schedule・loader・probeの駆動・記録）と`track3_muonh_composite.py`の2つ。根拠：写しはtop-levelでimportできず、CPUのテストに要る関数（進み・probeの時点・最後のstep・`next_batch`）はimportできる場所に置く必要がある。11-4bも同じ`next_batch`を読む。
- B 変数名と渡し方：2節の表（θ・t0は計画のJSONから写しが読む）。根拠：環境変数はledgerの`env`に写りW&Bへ送られる（決定94・96に反する）。
- C 「probeの直後のstep」の読み：k回目のprobeを測った境目のstep s（その更新）から新しいBを使う。根拠：probeはstep sの更新の前に測るので、sが直後のstepで、段階2の格子と同じ向き。記録：長沼らのAlgorithm 1より1 step早い（x_sで推定したBをstep sに使う）。
- D 最後のstepのB_actual＜1/4×のβ：1/4×の行の値（外挿しない）、正規化はB_actualのまま。根拠：Dangらの行がなく、1 runに1 stepだけ。
- E 改定5のΔ_nの比べ：Bが一定の区間（n≤10、probeのstepとその次、評価のstep、`Recorder`のstep、Bが変わったstepとその次を除く、残り50以上）のΔ_nの中央値とt(B)の相対差が5%を超えたら印をつけて報告し、主の実時間は表のまま（決定13）。印の原因（クロック・電力か、計算の違いか）を分けるため、区間ごとのSMクロックの中央値と電力の中央値を並べる（段階2と同じ`gpu_clock.csv`）。根拠：時間の表のt_meanの確かめと同じ5%（todo9 196〜197行）。
- F Bの駆動：`S3.next_batch`と`eligible`（整数の比べ）で直接計算し、`Alg1Tracker(0,0)`は`record_probe`の記録(C)にだけ使う。根拠：`Alg1Tracker`はwarm-upを知らず、LRの床をfloatで比べる（read＝0.9Tで1−0.9＝0.09999…＜0.1）。テスト4で同じBになることを確かめる。
- G 半径の確かめの扱い：step 0で外れたらSystemExit（学習の前）、probeの点で外れたらその点を更新に使わず理由を記録。根拠：HyperBallは半径を保つので、外れは名前の取り違えで、学習の前に捕まえられる。probeは学習を止めない決まり（`track3_sweep37_cbs.py` 27〜29行）。
- H consoleの行：stepごとは`step:{n} train_time:… step_avg:…`（tokens・Bなし）、評価の行は`step:{n} tokens:{read}/{T} val_loss:…`。隠すのはθと点ごとのn・m。Bの列は開いてよいファイル（probeのstep、評価の行、stepごとの時間）から復元できるが、研究上の穴は決定96で閉じている。stepごとの行にtokensを出さないのは、Bの列を毎行consoleに出す必要がないため（隠すためではない）。
- I 確かめの閾値（決定101・103・107で改めた）：(ii)の合否は、lossが有限、同じstepの正規化の前と後の勾配の二乗和の比がtensorごとに(B_1×/B_actual)²と相対1e-3以内、最後にtokensがちょうどT。(i')はstep 1の決定的な判定（決定106）。step間の勾配の二乗和の比、補助AdamW・MuonHの更新の跳ね（実際の`lr`の比で割る）、lossの跳ね、正規化ありとなしの比べは記録だけ。fusedは7.2の数（決定102・104）。根拠：補助AdamWの更新の比は正規化の抜けを捕まえず（なしでも0.70〜1.14【模擬：確認役P】）、正しい実装でも止めうる（確認役O）。step間の比は正しい実装でも約4〜42%で1.25を超え、二重の正規化を通す【模擬：確認役R】。同じstepの前と後の比は雑音によらない（決定103）。
- J (iii)のθ：0.01（較正の範囲の下端、決定55）。根拠：0.01ならほぼ確実に1回目の更新で4×に届き、Bの更新の経路を通る。推定値について分かるのは「n/m（tokens）が約203以上」だけ【計算：確認役R】。それでもBが変わらなければ(iii)は未確認（exit 2）。
- K 確かめのjobのledger：11-4aで`scripts/track3_muonh_s3_ledger.py`をrole `check`だけで作り、sub-runごとに1つのledger（run_idは9節の`..._check_<sub-run>_j<jobid>`）。11-4cが他のroleを足す。W&Bには`OPEN_KEYS_S3`の欄と状態だけを送る。根拠：1 run＝1 ledger（protocol 13）、確かめは第1波の前に要る（決定95）。
- L 名前：較正し直しで外したrunは名前を変えずledgerに`calibration_run`の印（11-4c）、Anvilの確かめは`anvil_fixed`。確かめのsub-runは7.1の名前。根拠：投入の時点では較正のrunになるか分からない。
- M CLAUDE.mdの番号：流れKの`~/soap-cbs-klsoap`が「A fifth」として`22541a1`のCLAUDE.mdに入った【照合済】ので「A sixth」とし、その項目の次に置く。5節の行は、流れMの11-3bの行（`Stream M's stage 2 (decided 2026-10-29, spec 11-3b) `で始まる行）のすぐ次に置く（流れMのテスト〔11-3bの改定5〕は流れMの行の後に行が続くことを許す）。流れKの行は変えない（決定109）。
- N 写しの差のテスト：差の範囲をD1〜D11の行の範囲に限るテストを置く（`tests/test_sweep37.py`が#37と写しの差を確かめるのと同じ考え方）。根拠：P2の「最小の差」を機械で守る。

## 11. 報告に書くこと
- 作ったファイルと行数、テストの出力、`git diff 22541a1`が9節のファイルで空であること、新しい写しと元の写しのdiffの要約（D1〜D11ごとの行数）。
- CPUで計算した5.2・7.1の数の確かめ（表の値との`==`、βの例、`bias_ratio`の4つの値、probeの回数、`simple_*`の境目とstep数）。
- 10節のA〜Nをどう実装したかと、実装で見つけた食い違い（このspecと決定・todo9のあいだ）。θ以外の推定値・n・mは報告に書かない。

## 12. 改定1（2026-10-30 22:5x EDT、チャットのClaude。実装の報告〔20:24 EDT〕の後、確かめのjobの前）
1. 7.2の全体の文の「(i')の『一致しない』」を消す。(i')が外れたら不合格（exit 1、止める条件）で、決定106が決定105を改めている。全体の文の該当の句は決定105の直し忘れ。exit 2（ユーザーに聞く）は(iii)の未確認と、形が違う・足りない記録だけ。
2. 決定112（2026-10-30 19:17 EDT）：4つの決定論のsub-run（`det_s2`・`det_s3`・`det_q_s2`・`det_q_s3`）は`scripts/track3_muonh_s3_check.py det-run <写し>`で起動する。順は`scripts/track3_probe.py`のmainと同じ（CUBLAS_WORKSPACE_CONFIG＝`:4096:8`でなければSystemExit→`torch.use_deterministic_algorithms(True, warn_only=False)`→`torch.manual_seed(1)`→`sys.argv=[target]`→`runpy.run_path(target, run_name="__main__")`）で、probeのhookと停止はない。TF32とcuDNNは触らない。exit codeと例外は写しのまま。開いてよい`det_run_meta.json`に、targetのpathとSHA-256、seed、deterministic、CUBLAS、torchの版、backend_settings、時刻を書く。7.1の「段階0のrun 3と同じ」決定論はこの意味（run 3が通った`track3_probe.py`はPROBE_STOPで止まる作りで、300 stepを最後まで走らせると「ended before PROBE_STOP」でexit 1になるため使わない）。
3. 決定113（2026-10-30 19:17 EDT）：`fused_beta`にはledgerを作らない。結果と出所（`track3_muonh_s3_check.py`のSHA-256、torchの版、GPUの名前、seed 20261030、各groupの`exp_avg.dtype`、時刻）を`s3_fused.json`に書き、7.2の全体の合否と確かめの道具の要約に入れる。10節Kの「sub-runごとに1つのledger」は「学習するsub-runごと」（7.1の12本）。
4. 実装で決めた扱い（Claude Codeの報告の10点。チャットのClaudeがコードを読んで確かめ、受け入れた。どれも判定の規則を変えない）：
   1. 12本のsub-runは、jobのディレクトリ（`$PROJECT/runs/exp03/<job名>_j<jobid>`）を共通のcwdにして走らせる。保存の`data_position.file`とprobeの行の`block.file`がcwdからの絶対pathなので、別のcwdでは(i)1・(i)3が一致しないため。出力（sweep・ckpt・console・gpuのcsv・cache）はsub-runごとに分ける。Track 3のlogはconsoleの1行目のpathから見つける。
   2. `track3_muonh_s3.py`のtorchを使う部分（`TokenLoader`・`AdaptRecorder`・`ProbeDriver`）は、モジュールの`__getattr__`で最初に使うときに作る。ledgerとimportは標準ライブラリだけで済む。
   3. 設定：`MUONH_S3_*`と`MUONH_CBS_DETERMINISM`以外の`MUONH_*`も拒む（specより厳しい）。`fixed`ではTがBの倍数であることを求め、`MUONH_S3_PROBE`の既定はoff。`next_batch`で、θ²mが0になる、またはn/(θ²m)が無限になるときは4×（上限）にする（min(4×, ∞)の極限。n・mが有限でない・mがNoneか≤0のときはB_kのまま、5.2のとおり）。
   4. 関数の形：`simple_next`は4つ目の引数としてτの列（`taus`）をとる。`alg1_terms_R`は省略できる`w_first`（0 step目の`w_frob`）をとる。
   5. 10節Eの比べ：t(B)は時間の表の5つのbatchだけに当て、それ以外のBではnull。「n≤10」はrunの最初の10回の更新。評価の秒は評価から次の境目まで（保存を含む）。`s3_steps.jsonl`に時刻（`wall`）を足した。
   6. 記録だけの値（7.2の(i')5・(ii)4）は、各sub-runの`sweep/s3_check_closed.json`（閉じる、`closed.tgz`に入る）に書く。`OPEN_KEYS_S3`に`det_run_meta.json`の欄を足した。
   7. ledgerのprecheckは「走っているcheckのledgerがないこと」だけを見る。startは計画のJSONが7.1の作り物（`{"theta": "0.01", "t0_neg": "-0.1", "t0_stop": "0.35"}`）と同じかを確かめる。uploadは閉じる欄を持つledgerを送らず、W&Bにはhistoryもartifactも送らない。
   8. sbatchは、あるsub-runのstartが失敗したらsub-runのloopを抜け、すでに作ったledgerの判定・close・uploadは続ける。
   9. `KNOWN_S3`の並び順を変えた（pre-commit hookのgitleaksが変数名の並びを鍵と誤検出するため。中身は同じ）。
   10. 10節Hの評価の行（`step:{n} tokens:{read}/{T} val_loss:…`）は#37の形と違い`track3_log`で読めないので、ledgerのfinishは`summary.json`から状態を決める。
5. 4節のD3（56〜69行、`distributed_data_generator`）は変えていない。学習のloaderの差し替えはD7・D10の行で起きる（D6とD7、D7とD9は隣り合う行のhunkにまとまった）。差の範囲は`tests/test_sweep37_adapt.py`の`test_the_copy_differs_only_within_d1_to_d11`で機械で確かめる。
6. 基準のcommit：実装は`22541a1`から始め、`fb632b4`（流れKのspec 12-2の改定3：`tests/test_todo10_s0.py`の2件を、ほかの流れのファイルとCLAUDE.mdの行を許す形にした）をfast-forwardで取り込んだ。`22541a1`→`fb632b4`で変わったのは`specs/exp03/12-2_klsoap_stage0.md`と`tests/test_todo10_s0.py`だけで、`tests/test_todo10_s0.py`（9節の「既存のtests」の1つ）は流れKの改定3で変わった（このブランチは変えていない）。9節と11節の受け入れの`git diff 22541a1`は`git diff fb632b4`と読む。このブランチの追跡しているファイルの`fb632b4`との差はCLAUDE.mdの2行だけ。

## 13. 改定2（2026-11-02 23:23 EST、ユーザー「推薦を承認」。比較実験〔TODO12〕のチャットからの依頼による。確かめのjobの後で、jobと記録には影響しない）
1. 9節のCLAUDE.mdの2行のテスト（`tests/test_muonh_s3.py`の`test_claude_md_gains_the_two_lines_of_sec_9_where_sec_10_m_puts_them`）は、CLAUDE.mdが`22541a1`よりちょうど2行長いことと、10節の行の次の行が`- Charging:`で始まることを求めていた。このため、ほかの流れがCLAUDE.mdに1行足すだけで落ちる（2026-11-02、比較実験のTODO12で起きた）。
2. 確かめを、spec 11-3bの改定5（`tests/test_todo9_s2.py`の`check_claude_md`）と同じ形に改める：(1) `22541a1`のCLAUDE.mdの行がすべて同じ順で残る（消えた・動いた行がない。ほかの流れの行の追加は許す）。(2) 9節の2行がそれぞれちょうど1回ある。(3) 5節の行は5節の中（`## 5.`の見出しと`## 6.`の見出しのあいだ）にあり、すぐ前の行が`Stream M's stage 2 (decided 2026-10-29, spec 11-3b) `で始まる。(4) 10節の行は10節の中（`## 10.`の見出しより後）にあり、すぐ前の行が`- A fifth working tree on Bridges-2, `で始まる。(5) 2行にem dash（U+2014）がない。行の数と、10節の行の次の行は確かめない（10節のMの「その項目の次に置く」と、11-3bの改定5の「流れMの行の後に行が続くことを許す」による）。
3. 作り物のCLAUDE.md（今のCLAUDE.mdをメモリの上で書き換えたもの。ファイルには書かない）で、2の確かめが次のとおり働くテストを足す。通る：今のまま、ほかの流れが5節の流れMの行の後と10節の流れMの行の後に1行ずつ足す。落ちる：5節の行とそのすぐ前の行のあいだに1行入る、10節の行とそのすぐ前の行のあいだに1行入る、流れMの行の1つが消える、流れMの行の1つが2回ある、`22541a1`の行の1つが消える、`22541a1`の隣り合う2行の順が入れ替わる、流れMの行にem dashが入る。
4. このspecの改定で、`test_the_spec_is_the_one_given`の値（全体の行数とSHA-256）を新しい版に改め、改定2の見出しが改定1の節の後にあることを確かめる。先頭173行のSHA-256（`SPEC_SHA`）は変わらない。
5. ほかの流れへの規則：流れMの2行と、それぞれのすぐ前の行のあいだに行を入れない。新しい行は流れMの行の後ろに置く。

## 14. 改定3（2026-11-09 11:52 EST、ユーザー「推薦承認」。流れMのCLAUDE.mdの3つのテストが、ほかの流れの既存の行の書き換えで落ちたため）
1. 2026-11-08のcommit `aa4562e`（CLAUDE.mdの4行目の`Paper target:`の行を、CPAL 2027の締切が1つであることに書き換えた）の後、origin/mainで流れMのテストが7件落ちた（比較実験〔TODO12〕のチャットの報告、2026-11-09）。原因：流れMのCLAUDE.mdの3つの確かめ（`tests/test_todo9_time.py`の`test_8_claude_md_only_gains_one_line`〔基準`29361ea`〕、`tests/test_todo9_s2.py`の`check_claude_md`〔基準`150ece2`〕、`tests/test_muonh_s3.py`の改定2の`check_claude_md_s3`〔基準`22541a1`。mainにある改定2の前の版も同じ〕）は、どれも基準のCLAUDE.mdの行がすべて同じ順で残ることを求めており、4行目はどの基準にもある。改定2を決めたときに挙げた弱点（ほかの流れが既存の行を書き換えると落ちる）が起きた。
2. 3つの確かめから、「基準のCLAUDE.mdの行がすべて同じ順で残る」を外す。流れMがCLAUDE.mdに行を足す変更は11-3a・11-3b・11-4aで済んでおり、この確かめは、ほかの流れの正当な編集だけで落ちるようになっていた。残す確かめ：(1) 11-3aの行（`test_todo9_time.py`）：ちょうど1回あり、すぐ前の行が`29361ea`の115行目（`Exception for stream M (MuonH, todo9`で始まる行）と同じ文字列で、すぐ次の行が`Stream M's stage 2 (decided 2026-10-29, spec 11-3b) `で始まり、その書き出しの行がちょうど1つある。(2) 11-3bの行（`test_todo9_s2.py`の`check_claude_md`）：`S2_PARTS`をすべて含む行がちょうど1つあり、em dash（U+2014）がなく、すぐ前の行が`Stream M's time job (decided 2026-10-28, spec 11-3a)`で始まる。(3) 11-4aの2行（`check_claude_md_s3`）：改定2の2の(2)〜(5)（(1)を外す）。
3. 作り物のCLAUDE.mdのテストを2に合わせて改める。基準の行が消える場合と、隣り合う2行が入れ替わる場合（どちらも流れMの行とそのすぐ前の行に触れないもの）は、落ちる場合から通る場合に移す。通る場合に「流れMと関係ない既存の行（4行目の`Paper target:`の行）が書き換わる」を足す。落ちる場合に「流れMの行のすぐ前の行が書き換わる」（11-3aの行の前の`Exception for stream M`の行、11-4aの10節の行の前の`- A fifth working tree`の行）と「11-3aの行が消える」を足す。流れMの行が消える・動く・2回ある・すぐ前の行とのあいだに行が入る・em dashが入る場合は、今のとおり落ちる。
4. このspecの改定で、`test_the_spec_is_the_one_given`の値（全体の行数とSHA-256）を新しい版に改め、改定3の見出しが改定2の節の後にあることを確かめる。先頭173行のSHA-256（`SPEC_SHA`）は変わらない。
5. 言えないこと：CLAUDE.mdの、流れMと関係ない行が消えたり動いたりしても、流れMのテストは捕まえない。
6. 追記（2026-11-09 13:5x EST、ユーザー承認）：9節の`test_the_files_of_sec_9_are_main_fb632b4s`は、`fb632b4`にある`tests/`の50ファイルがバイトのまま残ることを求めるので、2・3で`tests/test_todo9_s2.py`と`tests/test_todo9_time.py`を変えると落ちる（改定3の作業でClaude Codeが見つけた。チャットのClaudeは改定3を書いたときに見落とした）。この2ファイルをバイトの比較から外し、代わりに、`fb632b4`との差が改定3で変えた関数（`test_todo9_s2.py`の`check_claude_md`・`made_up_claude_md`・`test_8_the_claude_md_checks_on_made_up_files`、`test_todo9_time.py`の`test_8_claude_md_only_gains_one_line`）の中だけにあることを確かめる（`test_todo9_s2.py`の`test_8_the_two_tests_change_only_where_sec_0_says`と同じ考え方）。ほかの48ファイルは今のままバイトで比べる。
7. 追記（2026-11-09 14:4x EST、ユーザー承認）：`fb632b4`の`tests/`のうち、流れKのファイル2つ（`tests/test_todo10_s0.py`〔流れKのspec 12-2、commit `7f0753d`で足した〕と`tests/test_sweep19.py`〔流れKのspec 12-1、commit `d4d0a5a`で足した〕）を、9節のバイトの比較から外す（バイトで比べるのは46ファイル）。流れKのテスト（spec 12-2の改定3の`check_relied_on`）は「流れMのファイルは見ない」としており、流れMも流れKのファイルを見ない。流れKのspec 12-2の改定4が`tests/test_todo10_s0.py`を変える見込みで、外さないと流れKのmergeの後に流れMのこのテストが落ちる【推論：改定3の作業でClaude Codeが指摘】。
