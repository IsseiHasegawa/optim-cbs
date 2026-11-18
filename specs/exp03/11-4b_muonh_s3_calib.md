# spec 11-4b：流れM 段階3のθ・t0の較正の道具（下書き3、2026-11-16 EST、流れMのチャットのClaude）

- 背景：todo9.mdの段階3の再開（merge `4d1b214`）。段階3の適応runはθ（推定量ごと）、単純な増加はt0を使う。θ・t0の較正の規則は todo9 段階2 commit 2の0〜6（決定51〜56・58・60・61・64・65）と、その改定（B13：近い方を選ぶ、10.1節のtodo9の追記）。見せ方は決定91・94・96・108。道具の形は`claude/streamM_spec11-4b_decisions_2026-11-16.md`のB1〜B13。
- 読者：実装するClaude Code（Mac）、独立レビューの確認役、道具を走らせるユーザー（Anvil）。
- 使う場面：(1) 写しの再現の確かめ（`selfcheck`、9節）、(2) 段階3の最初の投入の前に1回の較正（`calib`）、(3) 基準の水準の適応runの1本目が終わった後の±10%の確かめと1回だけの較正し直し（`recheck`、決定65）。
- 避けたい失敗：θ・点ごとのn・m・計画のJSONのSHA-256が、画面・チャット・開いてよいファイル・エラーの文に出ること（決定91・94・108）。写し（spec 11-4a）と違う規則でBの列を計算すること。Bridges-2の写しのフォルダ（`$PROJECT/bridges2_backup_2026-11/`）に書くこと。既存のファイルを変えること。
- しない：ledger・Tの計画・投入・SUの確かめ（11-4c）、Dの計算（11-4d）、11-3c。
- 基準のcommit：origin/main `4d1b214`。`$PROJECT`＝`/anvil/projects/x-cis261753`。

## 1. ファイル
- 新しく作る：`scripts/track3_muonh_s3_calib.py`（標準ライブラリだけ。torchを読まない）、`tests/test_muonh_s3_calib.py`。
- 読み込んで使う（変えない）：`scripts/track3_muonh_s3.py`の`next_batch`・`eligible`・`simple_schedule`・`simple_next`・`I_PROBE`・`B_MIN`・`B_MAX`・`MB_TOKENS`・`DECIMAL`・`ESTIMATORS`・`sha256_file`（このmoduleはtorchを関数の中でだけ読む）、`scripts/track3_muonh_composite.py`の`alg1_terms_R`・`s1_d0_terms`・`radius_check`。
- 写しの該当箇所：`ProbeDriver.before_step`・`_probe`・`_terms`・`_alg1`（`track3_muonh_s3.py` 752〜866行）、`start_batch`（381行）、stepのloopと最後のstep（`scripts/track3_sweep37_adapt.py` 403〜471行）、`s3_steps.jsonl`の行（`track3_muonh_s3.py` 923行）。
- 変えない：`CODE_FILES_S2`・`CODE_FILES_S3`のファイル、CLAUDE.md、ほかのすべてのファイル（todo9.mdの追記は10.1節、別のcommit）。

## 2. 固定の値
- 目標：`experiments/exp03_track3_baseline/results/todo9_s2_bstar.json`（SHA-256 `a74720cca631fd4844b3ec9d1c9db37a7f0e3ca2b64e32a44774561ff2d03ee2`）の`levels`の`level == "0950"`の`calibration_target_decision_61`。`kind`が`"point"`のとき`tokens`（JSONのfloat）を`Fraction(tokens)`（2進の値そのもの）にして目標とする（決定61）。`"point"`でなければ止める。
- T＝1,703,936,000（1本目の予算、決定51）、I＝131,072,000（決定58）、d＝`Fraction(192,1000)`（決定64）。窓は`eligible(read, T)`、すなわち(0.15T, 0.9T]（どちらも65,536の倍数）。
- 使う点：run 1の格子の点m＝4・6・…・22（10点）。再現（5節）でk回目のprobeが`eligible`のとき、点m＝2kの値を使う（決定55・58）。どのθでも`eligible`になるのはk＝2〜11だけ（行き過ぎは最大2,031,616 tokensで境目までの余裕より小さい【計算：確認役AG】）。
- 計画のJSONの欄（11-4cの投入の道具が`MUONH_S3_PLAN_KEY`に渡す名前）：`theta_muonh_up`・`theta_s1_d0`（10進の文字列、有効数字10桁、指数表記なし）、`t0`（10進の文字列、小数10桁）、`version`（整数）、`recalibrated`（推定量→較正のrunのrun_id、初めは空）。

## 3. `calib`の入力と照合（B1）
- 引数：`--run1-dir`（`$PROJECT/bridges2_backup_2026-11/runs/exp03/exp03-todo9-s0-dang_j49993242/dang`）、`--run1-ledger`（`$PROJECT/bridges2_backup_2026-11/ledger/runs/exp03-step5-muonh-s0_dang_B524288_K3250_j49993242.json`）、`--bstar`（2の目標のファイル）、`--selfcheck`（9節の出力の`selfcheck_open.json`）、`--out`（まだない新しいフォルダ）。
- 始めに`umask 077`。pathはすべて`resolve()`してから比べる。
- 照合（どれかが外れたら、何が外れたかの名前だけを書いてexit 1）：
  1. ledgerのrun_idのjobが49993242、B＝524,288、K＝3250、水準0950、倍率1000（ledgerの欄で）。
  2. ledgerの`closed_sha256`が`<run1-dir>/closed.tgz`のSHA-256と一致し、`closed_members`に`sweep/cbs_probe.jsonl`があり、取り出したファイルのSHA-256が`closed_members`のその行の値と一致する。
  3. `--bstar`のSHA-256が2の値。
  4. `--selfcheck`がすべて「一致」で、その中の道具のSHA-256が今の道具のSHA-256と同じ。
  5. `--out`がまだなく、`$PROJECT/bridges2_backup_2026-11/`・`$PROJECT/bridges2_home_backup_2026-11/`の下でなく、gitの作業ツリーの中でない（`git rev-parse --show-toplevel`で確かめる）。
- 読み方：`--out`を作り、`--out/closed/`に`closed.tgz`から`sweep/cbs_probe.jsonl`だけを取り出す。`<run1-dir>/sweep/cbs_events.jsonl`（開いてよいファイル。ledgerはこのファイルのSHA-256を持たないので、SHA-256を記録するだけ）から、step 0の`kind=="radius"`の行の`names`・`w_frob`（w_first）と、各`kind=="probe_step"`の行の`step`・`m`・`status`・`w_frob`を読む。写しのフォルダには書かない。

## 4. 点の値（決定55・69）
- 各点m：`cbs_probe.jsonl`の`kind=="cbs_probe"`かつ`m`の行がちょうど1つで、`tokens`＝m×65,536,000（run 1の固定batchの格子。9節の(iii)では使わない）、`block`がNoneでなければ`block["index"]`＝m−1（`block`は`read_block`の記録のdict、`track3_cbs_probe.py` 472〜490行）、Noneなら`status`がinvalidであること（外れたら止める）。eventsの行とは(step, m)で結ぶ。
- `muonh_up`：`alg1_terms_R(row, w_frob, w_first)`（eventsの`w_frob`がNoneならw_first）。`s1_d0`：`s1_d0_terms(row)`。
- 点の状態：写しの`_alg1`（816〜866行）と同じ理由の名前で、行の`status`がinvalidかerror、`radius_check(names, w)`が外れる、推定量の欄がない、nが有限でない、mが有限で正でない、のどれかなら`no_estimate`、ほかは`ok`。写しは両推定量を1つのtryで計算するので、`alg1_terms_R`・`s1_d0_terms`のどちらかが例外なら、両方の推定量を`no_estimate`とする。
- 開いてよい出力に書くのは、推定量ごとの`ok`・`no_estimate`の数と、推定値によらない理由（invalid・error・行なし・radius・`w_frob`の出所〔probeの行／w_first〕）の数だけ。「nが有限でない」「m≤0」の数は推定値の性質を見せるので閉じたファイルだけ。

## 5. 再現（写しと同じ規則）
- `replay_adapt(points, theta_text, T)`：写しの`before_step`・`_alg1`と同じ規則。
  - θ＝`float(theta_text)`（写しの662行）。B＝`B_MIN`、read＝0、k_next＝1で始める。
  - 各stepの境目で、`k_next·I ≤ read < T`ならprobe k＝k_next（k_nextを1増やす）。`eligible(read, T)`が真で点m＝2kの状態が`ok`なら、B＝`next_batch(n, m, θ, B)`。そうでなければBは変わらない。新しいBはそのstepから効く。
  - そのstepのB_actual＝min(B, T−read)。read＋＝B_actual。read＝Tで終わる。
- `replay_simple(t0_text, T)`：写しのとおり、B＝`B_MIN`、done＝(0, False)、τ＝`simple_schedule(t0_text, T)`で始め、read＝0を含むすべての境目で`n, done = simple_next(read, T, done, τ)`、B＝B·2^n。B_actual＝min(B, T−read)。
- 窓の値：`window_value(steps, T)`＝（`eligible(read, T)`が真のstepのB_actualの和）÷（そのstepの数）を`Fraction`で返す。11-4c・11-4dのqと±10%の確かめも、この関数を使う。

## 6. θの選び方（B3・B13）
- 推定量ごとに：
  1. 単調の確かめ：[10⁻², 10²]を自然対数ln θで等間隔に200点に分けてVを計算する。隣の点でVが上がる所を数え、上がりが相対3e-3以下なら数を記録するだけ、それを超える上がりが1つでもあればexit 3で止め（「単調でない」とだけ書き、格子のθとVは書かない）、ユーザーに諮る。根拠：stepの境目の位置でVは厳密には単調でない。確認役AG・AFの作り物で格子の上の最大は相対7.0e-4〜8.3e-4、格子の間で最大1.04e-3。窓の終わりの行き過ぎから見積もる揺れの大きさはおよそB_MAX/(0.75T)≈1.6e-3【計算、上界の証明はない】で、その約2倍にした。止めても諮るだけなので、閾値は日程を不要に止めない側に置く。
  2. 端：10⁻²でV≤目標なら10⁻²で「下の端」、10²でV＞目標なら10²で「上の端」（どちらも近い方を選ぶ手順は行わない）。
  3. 二分法：ln θの区間[a, b]（V(a)＞目標、V(b)≤目標）を、幅が1e-6以下になるまで二分する（約24回）。V_hi＝V(b)（≤目標）、V_lo＝V(a)（＞目標）。
  4. 選ぶ（B13）：分数で`目標² ≤ V_hi·V_lo`ならb側（|ln(V_hi/目標)|≤|ln(V_lo/目標)|と同じ。引き分けは目標以下の側）、そうでなければa側。
  5. 文字列：b側を選んだらe^bを有効数字10桁で切り上げ、a側を選んだらe^aを有効数字10桁で切り下げる（選んだVの値をとるθの区間の内側へ）。その文字列で`replay_adapt`を走らせ直し、Vが選んだ値と同じであることを確かめる（違えば止める）。
- 開いてよい：V/目標（選んだ側の値）、選んだ側（「目標以下」「目標より上」）、端の印、単調の確かめの上がりの数。

## 7. t0（B4・B13）
- t0の区間[−0.576, 0.9]で、格子200点で単調を6の1と同じ形で確かめ（確認役AGの試しではt0に上がりはなかった）、V≤目標になる最小のt0を二分法で（幅1e-9まで）。6の4と同じく近い方の側を選び、目標以下の側なら小数10桁で切り上げ、目標より上の側なら切り下げ、`Fraction(t0_text)`で走らせ直して確かめる。端なら「較正の端」。
- 注：todo9 580行の「−3d＝−0.577」は丸める前のd（0.19231）の値で、d＝0.192なら−0.576。
- t0、V/目標、選んだ側、端の印は開いてよい（決定94。t0は推定値によらない）。

## 8. 機械的な偏りの期待値（B6・B12）
- 推定量ごと、水準（0.929・0.975）ごと、比rの2つの作り方ごとに：4の点のnをr倍にした点の列で（mはそのまま）、6のθで`replay_adapt`を走らせたV_rを、V₁·r（V₁は6で選んだθの基準の水準のV）で割った値を期待値とする。
  - r：(i) H2の予測(a)のκ_wの比（0.929で1.519、0.975で1/2.190、todo9）、(ii) ρ_obsの点の値（2の目標のファイルの`rho_obs`のlistの、`level`が"0929"・"0975"の要素の`point`。0.929で1.0566、0.975で0.9366。開いている値）。S1にκ_wの比を当てるのは仮定であると、閉じたファイルの中に書く。
- 閉じたファイルにだけ書く。開いてよい出力には「計算した」ことだけ（値1つのファイルのSHA-256は総当たりで戻せるので出さない。`closed.tgz`のSHA-256だけ）。

## 9. 写しの再現の確かめ（`selfcheck`。`calib`の条件）
- 入力：`--check-dir`（`$PROJECT/bridges2_backup_2026-11/runs/exp03/exp03-todo9-s3-check_j50088227`）と`--ledger-dir`（`$PROJECT/bridges2_backup_2026-11/ledger/runs`。`exp03-step5-muonh-s3_check_<sub-run>_j50088227.json`）。sub-runのフォルダはledgerの記録から辿る（見つからなければ止める）。
- (i) `simple_neg`・`simple_stop`：開いてよい`s3_steps.jsonl`のstepごとの(read, B_sched, B_actual)が、`replay_simple`（t0＝"-0.1"・"0.35"、T＝131,072,000）と全stepで一致。
- (ii) `alg1_up`・`alg1_s1`：ledgerの`closed_sha256`を照らし、そのsub-runの`closed.tgz`の`s3_alg1.jsonl`のkごとの、`drive`欄の推定量のn・m・状態を点として、θ＝"0.01"、T＝393,216,000で`replay_adapt`を走らせ、`s3_steps.jsonl`の(read, B_sched, B_actual)と全stepで一致。
- (iii) 点の合成：(ii)の2つのsub-runで、閉じた`cbs_probe.jsonl`と開いた`cbs_events.jsonl`から4節と同じ作り方で両推定量の(n, m, 状態)を作り、`s3_alg1.jsonl`の値と一致するか。行の照合は4節の`tokens`＝m×65,536,000の代わりに、`tokens`がそのkの`s3_alg1.jsonl`の`read`と一致し、m＝2k、`block`の照合は4節と同じ。値の比べはfloatの8バイトそのもの（`struct.pack('<d', x)`の一致。NaNどうしも一致になる）、None同士は一致、状態の文字列は一致。
- 出力：`selfcheck_open.json`（開いてよい）に、(i)〜(iii)のそれぞれの「一致」か「不一致（最初に違ったstepかk）」、道具のSHA-256、ledgerのSHA-256、時刻。n・mは出さない。
- 理由：較正の値の意味は、再現が写しと同じ規則で動き、点の合成が写しと同じ値を出すことに依る。確かめのjobはθ＝0.01で最初の更新で4×に張りつくので、切り上げ・max・窓は(ii)では試されない。それは12節の2（CPUのテストで本物の`ProbeDriver`と比べる）で補う。

## 10. 出力（B2）
- `--out/closed/`：取り出した`cbs_probe.jsonl`、`calib_closed.json`（点ごとのn・m・状態と理由、推定量ごとのθの文字列・V_hi・V_lo・Bの列・V、8の期待値）、`s3_plan_v1.json`（2の欄）、`s3_plan_ref.json`（計画のJSONのSHA-256、決定108）。これらを`--out/closed.tgz`（600）にまとめる。
- `--out/calib_open.json`（開いてよい。画面にも同じものを出す）：t0、推定量ごとのV/目標・選んだ側・端の印・単調の確かめの上がりの数、t0の同じ欄、4の数、3の照合の結果（eventsのSHA-256を含む）、目標の値とその出所のSHA-256、`selfcheck`のSHA-256、8を計算したこと、道具のgit commitとSHA-256、走らせた時刻（ESTとUTC）、`closed.tgz`のSHA-256、計画のJSONのpath（中身とSHA-256は書かない）。
- console・例外の文：閉じたデータを読んだ後は、全体のhandlerで例外の型と段階の名前（例「4 点の値」）だけを出す。θ・n・m・計画のJSONの中身とSHA-256を出さない。

### 10.1 todo9の追記（B13、別のcommit。`calib`の前）
- todo9.mdの末尾に、時刻つきの改定として次を足す：
  - 段階2 commit 2の5（決定55・60）の「log θを[10⁻², 10²]の範囲で二分法にかけ、値が目標以下になる最小のθを求め」を、目標をはさむ2つの値（すぐ下の値と、すぐ上の値）のうち|ln(V/目標)|が小さい方（同じなら目標以下の側）を選ぶ形に改める。6（決定56・60）の「窓Wの中のtokens÷stepsが、5と同じ目標に等しくなるt0を解く」は、Bが64系列刻みのため等しくできないので、同じく近い方を選ぶ。決定65の`recheck`の解き直しも同じ。2026-11-16 10:41 EST、ユーザー承認。
  - 根拠：Bは64系列刻みで、窓の値はとびとびの値しかとらず、前の規則はつねに下の値を選ぶ（確認役AGの作り物でV/目標＜0.95が1〜39%、近い方なら5%超のずれは0〜13%）。
  - 開示：θと推定値はこの改定の前に見ていない。t0の前の規則での結果（V/目標）は、確認役AGの報告（2026-11-16 10:3x EST、この改定の前）でチャットのClaudeが見た（t0の値は見ていない）。t0とその値は推定値によらず、決定94で見てよい。
- spec 11-4bの実装のcommitと同じブランチでよい。

## 11. `recheck`（B5・B11・B13、決定65）
- 引数：`--run-dir`（基準の水準の適応runの1本目、推定量e）、`--run-ledger`、`--plan`（今の計画のJSON）、`--bstar`、`--out`。
- 照合（外れたらexit 1）：`hparams.json`（開いてよい）でmode＝adapt、水準0950、倍率1000、T＝1,703,936,000、推定量e、`plan_key`＝`theta_<e>`。`summary.json`でfinished、`s3_steps.jsonl`のreadが0から切れ目なくTまで続く。ledgerの`closed_sha256`と`closed.tgz`。照らした後の`closed.tgz`の中の`s3_plan_ref.json`（写しの692〜694行：`plan_path`・`plan_key`・`plan_sha256`）の`plan_sha256`の値が`--plan`のSHA-256と一致し、`plan_key`が`theta_<e>`（出すのは一致・不一致だけ）。
- 確かめ（開いたデータだけ）：`window_value`でV_run、比＝V_run/目標。`10·V_run ≥ 9·目標`かつ`10·V_run ≤ 11·目標`（分数で）なら「通った」。比と合否を開いてよい出力に。
- 外れたときだけ：計画のJSONの`recalibrated`にeがあればexit 2（「2回目の較正し直しは決定65にない」）。なければ、そのrunの`closed.tgz`の`s3_alg1.jsonl`のkごとのeのn・m・状態を点とし（`eligible`が真で状態が`ok`のもの。eの欄がない行は`no_estimate`）、6と同じ選び方でθを解き直し、`version`を1増やし`recalibrated[e]`にそのrunのrun_idを書いた新しい計画のJSON（ほかの欄は前のまま）と、そのSHA-256の`s3_plan_ref.json`を`--out/closed/`に書いて`closed.tgz`にまとめる。開いてよい出力：新しいV/目標、選んだ側、端の印、外れたrunのrun_idと「較正のrun（比較に使わない）」。

## 12. テスト（`tests/test_muonh_s3_calib.py`、CPU、作り物のデータだけ）
1. torchを読まない：`import track3_muonh_s3_calib`の後に`"torch" not in sys.modules`（子のprocessで）。
2. 写しと同じ規則：既存の`driver_for`（`tests/test_muonh_s3.py` 159〜185行）で本物の`ProbeDriver`を作り、`COMP.alg1_terms_R`・`COMP.s1_d0_terms`を差し替えて作り物の(n, m)を返させる（既存の`stub_probe`の行には`matrices`・`alg1_terms`・`kappa`がなく、そのままでは全点`no_estimate`でBが変わらないため）。loopは`before_step`が返すBで回し、`replay_adapt`とstepごとのBが一致する。テストの中で、Bが2回以上変わり、4×に張りつかないことも確かめる（何もしないで一致することを防ぐ）。張りつかないθ、行き過ぎ（readがk·Iを越えた境目）、`eligible`の境目（read＝0.15T・0.9Tの前後）、`no_estimate`の点、最後のstepを含む。`replay_simple`もτをまたぐ場合・τ≤0・0.9Tで止まる場合で`start_batch`・`simple_next`と一致。
3. `replay_simple`：spec 11-4aの7.1の`simple_neg`（151 step）・`simple_stop`（528 step）のτとstep数、t0＝0.18で2倍が0.18・0.372・0.564・0.756。
4. 選び方：作り物の点で、V_hi・V_loのうち近い方を選ぶ（`目標² = V_hi·V_lo`の引き分けで目標以下）、端の扱い、単調の確かめ（再現の関数を差し替えて上がりを作り、相対3e-3以下は数えるだけ、超えればexit 3）。`window_value`の境目（read＝0.15Tのstepは入らず、read＝0.9Tのstepは入る）を手計算で照らす。
5. 文字列：θ・t0の文字列が`DECIMAL`に合い、指数表記がなく、切り上げ・切り下げの向きが選んだ側に合い、読み直しでVが同じ。境目のすぐ近くのθで、最も近い値への丸めなら落ちる例を作り、この規則では落ちないこと。
6. 対応：k回目のprobeが点m＝2kの値を使う（kとmを1つずらすと失敗するテスト）。目標は`Fraction(float)`で比べる。
7. 照合：ledgerのjob・B・K・水準・倍率の違い、`closed_sha256`違い、`closed_members`の欠けとSHA-256違い、点の行が0か2つ、tokens・blockの違い、bstarのSHA-256違い、selfcheckが不一致・道具のSHA-256違い、`--out`が写しの下・作業ツリーの中・すでにある、で止まる。
8. 漏れ：作り物で`calib`を走らせ、計画のJSONに書かれたθの文字列、その有効数字3〜9桁の丸め、点のn・mのreprで、`calib_open.json`・`selfcheck_open.json`・console・例外の文（単調の失敗、照合の失敗を含む）・`recheck`の出力を探し、出ないこと。計画のJSONのSHA-256が開いてよい出力にないこと。ファイルの権限（`closed/`は700、中と`closed.tgz`は600）。
9. `recheck`：比0.9・1.1ちょうどで「通った」、外れたとき1回だけ解き直し、2回目はexit 2、ほかの欄が前のまま、runが終わっていない・計画のSHA-256が違うと止まる。
10. 期待値（8）：閉じたファイルにだけ書かれ、r＝κ_wの比とρ_obsの両方がある。手で計算できる場合（nとmが平らな点の列）で、値を手計算と照らす。
11. `selfcheck`：作り物のsub-runで(i)〜(iii)の一致・不一致（最初に違った所）を正しく出す。(iii)でNaN・Noneの比べ、`tokens`と`read`の照合、どちらかの関数が例外のとき両方`no_estimate`になること。
12. 書かない：写しのフォルダ・作業ツリーにファイルを作らない（作り物のpathで）。

## 13. 実装の報告
- 作ったファイルと行数・SHA-256、テストの結果（全体のpytestの足す前と後のfailedの集合の差）、gitleaks、`git status --short`。
- このspecと決定・todo9・spec 11-4aのあいだに見つけた食い違い。
- Claude Codeは本物のデータ（Anvilの写し）を読まない。道具を走らせるのはユーザー（B7：`selfcheck`→`calib`の順）。
