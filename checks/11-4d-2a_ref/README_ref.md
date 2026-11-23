# 参照実装（spec 11-4d-2a、G14）と作り物の写し — README

確認役AI（観点3）、2026-11-22 EST（2026-11-23 EST：付録BのB.8に合わせてT975の照らしを直し、repoの置き場所を書いた）。仕様：`specs/exp03/11-4d-2a_muonh_s3_judge.md`（SHA-256 c49b131e…）と付録B（`spec11-4d-2a_addendum1_rev1.md`、SHA-256 37f3d463…、B.1〜B.8）。

## 0. 目的・読者・場面・避けたい失敗
- 目的：`judge`（Claude Code）と別に、todo9の文と仕様から書いた判定の芯（数えるrun→状態→引き→D→境目→主の結論、環境の確かめ）。作り物の写しで`judge`と突き合わせる（15節の合格の基準、付録A.3）。
- 読者：ユーザー（Macで走らせる）、`judge`を書くClaude Code、チャットのClaude、確認役AH。
- 場面：2026-11-26に、作り物の写しで`judge`と全件の一致を確かめる。t*の後は、本物の写しで両方を走らせて照らす（14節）。
- 避けたい失敗：本物のデータを読むこと（この作業では読んでいない）、写しやrepoのファイルを変えること、`judge`と同じ読み違いを共有すること。

## 1. ファイルとSHA-256（この版）
| ファイル | repoの置き場所（予定） | 役目 | SHA-256 |
|---|---|---|---|
| `track3_muonh_s3_judge_ref.py` | `scripts/track3_muonh_s3_judge_ref.py` | 参照実装。このバイトのとおりに入れる（15節） | 下の「SHA-256の一覧」 |
| `make_judge_cases.py` | `checks/11-4d-2a_ref/` | 作り物の写しを作る（付録A.1・B.1の形、63組と`index.json`） | 同上 |
| `test_judge_ref.py` | `checks/11-4d-2a_ref/` | 参照実装の自分のテスト（関数のテストと63組の期待） | 同上 |
| `compare_summaries.py` | `checks/11-4d-2a_ref/` | 付録A.3の突き合わせ（`out/summary.json`と`out_ref/summary.json`） | 同上 |
| `show_cases.py` | `checks/11-4d-2a_ref/` | 手元の補助（各組の語・未定の原因を並べる）。突き合わせには要らない | 同上 |
| `README_ref.md` | `checks/11-4d-2a_ref/` | この文書 | 報告に書く |

SHA-256の一覧は、このREADMEの最後の節にある（READMEを書いた後に計算した値）。

## 2. 走らせ方（Mac、mainの作業ツリー、`.venv`）
前提：
- 作業ツリーはclean（`judge`の前提と同じ）。参照実装は`scripts/track3_muonh_s3_judge_ref.py`に入っていて、SHA-256が下の一覧の値と同じ。ほかの4つのファイルとこのREADMEは`checks/11-4d-2a_ref/`にある（pytestの`testpaths = tests`の外）。
- 3つの道具は、pytestでなく、下の命令でscriptとして走らせる（`test_judge_ref.py`の中の`test`という名の飾りの関数は、pytestに集めさせると引数`fn`のfixtureがなくて誤りになる。`testpaths = tests`なら集められない）。
- 参照実装は`scripts/`にあるので、`test_judge_ref.py`と`compare_summaries.py`には`--ref scripts`を必ず渡す（`--ref`の既定は、その道具のあるフォルダ`checks/11-4d-2a_ref/`で、そこには参照実装がない）。`--scripts scripts`・`--ref scripts`はrepoの根から見た相対path。
- どの命令も`python -B`で走らせる（`__pycache__`を作らず、作業ツリーをcleanに保つ）。
- 作り物の写しの置き場所`<CASES>`は、作業ツリーの外（例：`~/s3_judge_cases_20261126`）。作業ツリーの中に置くと、cleanでなくなる。`<CASES>`は、まだないフォルダにする（あれば止まる）。
- 値は作り物だけ。段階2の計画のJSONは、各組の`fake_repo/`の作り物を使う（本物は読まない）。4点のJSONは、repoのもの（本物と同じバイト）を写す。

Terminal 1（Mac、repoの根）：
1. 参照実装のバイトを確かめる：
   `shasum -a 256 scripts/track3_muonh_s3_judge_ref.py`
   → 下の一覧の`track3_muonh_s3_judge_ref.py`の値と同じこと。
2. 作り物の写しを作る（何も読まない：repoの道具をimportし、4点のJSONを読むだけ。repoには書かない）：
   `.venv/bin/python -B checks/11-4d-2a_ref/make_judge_cases.py --repo . --out <CASES>`
   → `63 cases in <CASES>`と出る。`<CASES>/index.json`に、組の名前・種類（compare 53、stop 10）・作り物の段階2の計画のSHA-256・手で決めた期待が入る。
3. 参照実装の自分のテスト（写しには書かない。`run()`は一時フォルダの写しで試す）：
   `.venv/bin/python -B checks/11-4d-2a_ref/test_judge_ref.py --cases <CASES> --scripts scripts --ref scripts`
   → 19のテストが`PASS`、最後に`all passed`（手元で約75〜100秒）。scipyがimportできなければ、T975の表との照らしだけ飛ばす（そう表示する）。
4. `judge`を各組で走らせる（`judge`の内部の入口`run(<CASES>/<組>, <CASES>/<組>/fake_repo, index.jsonのs2_plan_sha256)`。付録B.1。`<組>/out/`に書く。止まる組では何も書かない）。この手順は`judge`の側が用意する。
5. 参照実装を各組で走らせて、付録A.3で比べる：
   `.venv/bin/python -B checks/11-4d-2a_ref/compare_summaries.py --cases <CASES> --run-ref --scripts scripts --ref scripts`
   → 各組の`<組>/out_ref/`を書き（止まる組では書かない）、比べる。全件が合えば最後に`63 of 63 cases agree`、終了コード0。合わない組は`DIFF`と欄ごとの差を出す。
   - compare組：付録A.3のすべての欄（`fixed`の`state`・`class`・`ln_kstar`、`configs`の`role_kind`・`state`・`case`・`outcome`・`word`・`n_undetermined`・`n_missing_only`・`D`・`lo`・`hi`・`ln_T_star`・`ln_steps_star`、σ̂の3つ、主の結論、環境の確かめ）。`manifest_sha256`と`schema`も比べる。
   - stop組：`out/`も`out_ref/`もないこと（両方が止まった）。
   - 手順4の前に手順5を走らせると、比べる組53は`missing out/summary.json`（`judge`の出力がない）で`DIFF`、止まる組10は`OK`になる。参照実装の`out_ref/`はできているので、手順4の後に`--run-ref`なしで（ありでもよい：`out_ref/`のある組は走らせ直さない）もう一度走らせる。

この置き場所での確かめ（2026-11-23、Linux x86_64のcontainer、Macではない）：84e6919の`scripts/`の写し＋参照実装＋4点のJSON（本物と同じバイト）で作ったrepoの形の作業用フォルダの根から、上の手順2・3・5の命令をそのまま走らせた。手順2は63組、手順3は`all passed`、手順5は`judge`の出力がない状態で止まる組10だけ`OK`。`out_ref/summary.json`を`out/summary.json`に写して`judge`の代わりにすると`63 of 63 cases agree`。作業用フォルダの中には、新しいファイル（`__pycache__`を含む）ができなかった。

t*の後（本物の写し、Terminal 1、repoの根）：`.venv/bin/python -B scripts/track3_muonh_s3_judge_ref.py <写しのフォルダ>`。命令行の引数は写しのフォルダだけ。時計とmanifestの`snapshot_time_utc`がt*より後、numpy 2.5.3、作業ツリーがclean（`git --no-optional-locks status --porcelain`が空）のときだけ`run()`を呼ぶ。`<写し>/out_ref/`に`summary.json`・`ref_detail.json`・`ref_meta.json`を書く。consoleに主の結論・9構成・U・U′・環境の確かめを出す。

## 3. 作り物の写し（63組）
作り物の世界（W0）：固定batchのK*は、主の2水準で`FIRST_TEN`の2本のKのあいだ（2本で同定）、基準の水準で4点。9構成は2本で同定し、Dを曲線の上で決めて置く（±0.08か0）。繰り返しの3組（σ̂≈0.00047→σ_a＝0.0013、σ̂_steps≈0.0022）。環境の確かめは18組で平均d≈0.00023。値はすべて作り物（Track 3の大きさ）。

比べる組（compare、53）：
| 組 | 確かめる規則 |
|---|---|
| w0_supported | 9構成すべて(a)。語の全種（支持・否定・決まらない・内側・外側・区間が0をまたぐ）、主の結論「RQ3（主）は支持された」、環境「合」(18組) |
| w0_jobs_999_1000 | G3：job id 999と1000（数として並べる）。固定の引きの列の順 |
| mc_support_reject | 主の結論：支持＋否定→「支持されなかった」 |
| mc_across_notdone | 主の結論：決まらない＋行えなかった→「支持されなかった」。(c)のnextで界なし |
| mc_support_notdone | 主の結論：支持＋行えなかった→「2026-12-05までに行えなかった」 |
| mc_both_notdone | 主の結論：2つとも(c)→「2026-12-05までに行えなかった」 |
| mc_reject_bound_notdone | (c)の界の値の「否定」（G4）＋行えなかった→「支持されなかった」 |
| cfg_no_points | 点なし→(c)→行えなかった |
| cfg_censored_above | censored_above(b)：界の値で「界の値で外側」（探索）と、守り(2)で界なし→「決まらない（データの理由）」（副） |
| cfg_unfittable_low_then_high | unfittable(b)：Tの小さい側に3.28以下のrun→界なし→「データの理由（3.2の6）」 |
| cfg_up_down_up | 上・下・上（unfittable(b)）：最初のrunが界→「否定」（副） |
| cfg_all_above_rising | すべて3.28より上でlossがTとともに上がる（next(c)）：守り(1)→行えなかった |
| cfg_steps_not_increasing | stepsがTとともに増えない（next(c)）：守り(2)→行えなかった（記述） |
| cfg_below_only | 3.28以下のrunだけ（next(c)）：界なし→行えなかった |
| cfg_unidentified | unidentified(b)→「データの理由（3.2の6）」 |
| cfg_censored_below | censored_below(b)→「データの理由（3.2の6）」（記述） |
| g4_m_inside | G4のm：固定の点がe^{−m}の境の1e-4内側→「界の値で外側」 |
| g4_m_outside | G4のm：1e-4外側（mの内）→行えなかった |
| fx_missing_interior | 3.2の3：内側の欠けた点（1×）→U′≈0→行えなかった、点の値のDはnull、環境17組 |
| fx_data_interior | 3.2の3：内側のデータの理由の点（1× unidentified）→U′＝100%→「決まらない（未定が2.5%を超えた）」 |
| fx_missing_and_data_same_gap | 同じ両隣のあいだに欠けた点とデータの理由の点→データの側に数える |
| fx_adjacent_missing | 並んだK*が出ない点（1×・2×とも欠けた点）をまとめて飛ばす |
| fx_excluded_neighbour | 負ける点を除いた後の両隣（1×が2×に負け、1/2×が欠けた点）。除く前の両隣なら「出た」になる組 |
| fx_end_missing_small | (ii)小さい側の端の外の欠けた点（基準の1/4×）→行えなかった |
| fx_end_missing_big | (ii)大きい側の端の外の欠けた点（0975の4×）→行えなかった |
| fx_end_data_beyond | (ii)端の外に欠けた点なし（4×はcensored_above＝外す点）→データの理由→出た |
| fx_end_data_then_missing | B.6 a：端の外にデータの理由の点（2×）と欠けた点（4×）→原因は4×→行えなかった |
| fx_diverged_next | G8：発散＋next→データの理由 |
| fx_diverged_after_tstar | t*の後の発散は印にならない→欠けた点 |
| fx_diverged_no_points | G8：発散＋点なし→データの理由（b̄の範囲の外なので語は変わらない） |
| fx_diverged_identified | G8：identified＋発散→曲線の点 |
| fx_cannot_plan_4x | 固定batchのcannot_plan（K_maxを作り物で1,712に）→データの理由 |
| fx_invalid_run | 無効の印のrun（s2_checkの不合格）を数えない |
| g9_missing | G9：曲線の点1＋欠けた点1→行えなかった |
| g9_data | G9：曲線の点1＋欠けた点0→出た（「決まらない（曲線の点が2つ未満）」「データの理由（曲線の点が2つ未満）」） |
| g9_zero_curve | G9：曲線の点0＋欠けた点2→行えなかった |
| f2_one_left | F2：負ける点を除いて1点（除く前は2点：G9でない）→データの理由→出た |
| f1_point_on_curve | F1：点の値のPを曲線の上の格子点のあいだに置く→点の値のDはnull、区間は引きから（決まらない） |
| u_partial_missing | 一部の引きだけ欠けた点で未定（U≈7.9%、U′≈0.01%）→行えなかった |
| u_small_missing | 欠けた点による未定が2.5%以下→出た（支持） |
| u_mixed_causes | 引きごとに原因が欠けた点・データの理由・両方（節の上）に分かれる→U′≈50%→出た |
| sig_missing_pair | σ̂の組が欠ける→(a)すべて行えなかった、Dの点の値は残る、σ̂の3つはnull |
| sig_rep_diverged | 繰り返しのrunの発散→σ̂なし |
| sig_first_adapt_diverged | 組の`adapt_up`の1本目の発散→その構成は点なし＋発散(b)、σ̂なし、主の結論「支持されなかった」 |
| sig_large | σ̂≈0.0024＞0.0013→σ_a＝σ̂ |
| sig_none_g9 | B.4 a：σ̂なし＋G9（データの理由）→行えなかったが先 |
| sig_none_bound_stays | σ̂なしでも(c)の界の値の判定は残る |
| calib_runs | 較正のrun（recheckの外れ、version 2）を数えない、同じラベルでも重複で止まらない、較正のrunの発散は印にならない（B.4 b） |
| time_offsets | end_timeの時差：+00:00でt*ちょうど→数える、+09:00でt*の1秒後→数えない、−05:00でt*ちょうど |
| time_running | end_timeのないrun（t*に走っていた）を数えない |
| env_mismatch | 環境の確かめ「クラスタの不一致」（判定は変えない） |
| env_one_pair | 組が1つ→「判定できない」、mean_dはそのd |
| env_zero_pairs | 組が0→「判定できない」、mean_dはnull |

止まる組（stop、10。B.5・5節・B.4 e。両方が止まることだけを比べる）：
| 組 | 止まる条件 |
|---|---|
| stop_duplicate_label | 同じラベルに数えるrunが2つ（5節） |
| stop_no_offset | end_timeにoffsetがない（5節） |
| stop_no_check_exit | t*以前に完了した固定runに`check_exit`がない（G12、B.5） |
| stop_odd_copy | t*以前に完了したrunが点の条件を満たさず、無効の印も較正でもない（G12、B.5） |
| stop_inputs_after | `added_time_utc`がt*より後の`s3_inputs.json`の行（G12、B.5） |
| stop_env_two_points | 段階2の点が同じ(水準、batch、K)に2つ（B.4 e） |
| stop_env_no_point | 段階2の点が0（B.4 e） |
| stop_manifest_sha | 写しのSHA-256がmanifestと合わない（B.5） |
| stop_check_path_unmapped | `check_path`が`check_path_map`にない（B.5） |
| stop_inputs_sha | `s3_inputs.json`の行の`path`のファイルのSHA-256が合わない（B.5） |

## 4. 自分のテスト（`test_judge_ref.py`）
- 定数：`FIXED_BATCHES`・`T_FIRST`・`K_EQ_MAX`・`BETA1_TODO8`・推定量・t*・seed（3水準の固定20261125〜20261127、適応の例20262036・20262057）。`track3_muonh_s2_bstar`がimportできれば`seed_for`・`ELL`とも照らす。T975の表を、scipyの`t.ppf(0.975, df)`との差の絶対値が表の値の1 ulp（`math.ulp`）以下であることで照らす（付録B.8。判定には表の値だけを使う）。
- 較正のrun：計画の道具の`Runs.is_calibration`と、役割7つ×plan_version 8通り（None、bool、文字列、floatを含む）×新しい版5通りで一致。
- 格子とD：batchの格子の番号、2オクターブの区間、節の値（測ったK）。b̄をはさむ点と節だけの計算が格子全体と(D, Q, 側)まで同じ（作り物56本）。閉じた形との差の最大0.2467h（≤h/4＋10⁻⁹、300本）。A≤0の枝（直線）。内側・外側・節の上（どちらでもない）、同じ値ならln bの小さい方。
- 3.2の3（欠けた点、同じすき間の欠けた点＋データ）、F2、(ii)小さい側の端（欠けた点あり・なし）、F1（格子点のあいだの曲線の上）。
- G4の9つの並び（守り(1)・(2)、1本だけ、3.28ちょうど）、e^{−m}の境の内と外。
- 語と境目：未定250（区間あり）、251でU′の境（250）の両側、区間の上端がちょうど0、探索・記述に「支持」「否定」が付かない、副の語。
- 主の結論の10の組み合わせ。環境の確かめ（0組、1組、18組の区間をT975で、「クラスタの不一致」、段階2の点が2つ・0で止まる）。
- 作り物の53組で手の期待（語・出た／行えなかった・U′の側・Dがnull・主の結論・環境・σ̂・固定の分け方・状態）と、A.2・B.3の形（nullの規則など）。10組の止まる組。
- 同じ写しで2回計算して同じ。引きの番号ごとの作り直し：`w0_jobs_999_1000`の`adapt_up_mu0929`で、引き0・1・777・5000・9999を、seedから列を作り直し、`np.polyfit`で当てはめ直し、格子全体でDを計算して、参照実装の引きと10⁻⁹以内で一致。
- `run()`が`out_ref/`を書き、2回目は止まる。間違ったSHA-256で止まる（計画の道具の定数は元に戻る）。命令行の守りはt*ちょうど・前に止まる。manifestの時刻がt*ちょうどなら止まる。命令行の引数は`snapshot`だけ。
- 結果（Linux x86_64のcontainer、Python 3.13.18、numpy 2.5.3、scipy 1.18.1）：2026-11-23、作り直した写し（2026-11-22の写しとバイトまで同じ）で19のテストすべて通過（11-22の報告とこのREADMEの前の版に「20テスト」と書いたのは数え誤りで、テストは19）。Macでは走らせていない（Macのファイルは作らない・変えない約束のため）。

## 5. 仕様にない点（参照実装の決め）
- Dの計算は、b̄をはさむ格子点（前後3〜4点）と各区間の節だけで行う（付録A.3が許す形。テストで格子全体と同じことを確かめた）。
- 1回の引きの中の順：T*が出ない→3.2の5→F2→D→（どちらでもない：F1→(ii)）か（3.2の3）。データの理由が1つでもあれば欠けた点だけに数えないので、この順で結果は変わらない。
- 止める所（B.5に加えて、守りとして）：manifestの`schema`・`t_star`が違う、写しやJSONが読めない、`s3_inputs.json`の知らない`kind`、外れたrecheckに`version`がない、どのledgerでも`start_time`・`end_time`が読めないかoffsetがない、run_idが読めない、ledgerのbatch・K・tokensがrun_idと違う、構成のrunにstep数がない、4点のJSONのSHA-256が違う、自由度がT975の外。
- B.5の「t*以前に完了した固定runに`check_exit`がない」は、無効の印のあるrunにも当てる（文のとおり。`snapshot`も同じ条件で拒むので、本物の写しでは起きない）。
- σ̂の組の和は`math.fsum`、環境の確かめの平均と分散も`math.fsum`（`judge`が`numpy`で計算しても差は10⁻¹⁵の程度）。ln T*は(3.28−α)/β＋ln 524,288を直接計算する。
- steps*の内挿は、ln Tの並びで右側の区間を使う（runのTちょうどでは同じ値）。
- `ref_detail.json`（記録、比べない）：数えたrunと数えなかったrunと理由、発散の印、較正の版、`base_batches`の写しとrepoの違いの印、固定batchの状態・分け方・K*、各構成の界・未定の原因ごとの数・点の値の原因・外挿の印、環境の組ごとのd、G10の差の区間（D_up−D_S1、D_up−D_simple：両方が(a)で区間が出たときだけ）。summaryの`diff`と`reason`はnull（A.2）。
- `ref_meta.json`：Python・numpyの版、`platform.platform()`、`platform.machine()`、参照実装のSHA-256、manifestと段階2の計画のSHA-256、repo_root、書いた時刻（UTC）。
- 作り物の写しの値（`make_judge_cases.py`の定数）：K*（主の2水準と基準の水準）、batchごとのβ（−0.145〜−0.16）、9構成の(D, b̄)、繰り返しの差、環境の確かめのd、K_max（作り物）、job id、時刻。どれも作り物で、本物の値は見ていない。

## 6. 言えないこと・未確認
- Macでの実行は【未確認】。作り物の写しは、Macで作り直す（libmの違いで作り物のlossの最後の桁が変わりうるが、同じ機械で作って同じ機械で比べるので、比べることには効かない）。
- T975：`judge`の実装者（Claude Code）の報告（2026-11-23 01:03 EST）では、Mac（arm64、Python 3.14.10、numpy 2.5.3、scipy 1.18.1）で`scipy.stats.t.ppf(0.975, df)`が表と自由度6・11・20で1 ulpずれる。私はMacで走らせていないので、報告の値。付録B.8により、テストは1 ulp以内を一致とし、判定には表の値だけを使うので、判定には効かない。
- Pythonの版：仕様の2節はMacの`.venv`をPython 3.14.7と書く（2026-11-21の照合）が、上の報告は3.14.10。どちらが今の`.venv`かは【未確認】。参照実装の判定はPythonの版を照らさず（numpyの版だけを命令行で照らす）、`ref_meta.json`に版を書く。
- `judge`の入口（`run()`の名と引数の並び）は`judge`の側の決め。比べる道具は出力の`summary.json`だけを読む。
- 作り物の組の期待は、作り物の数の設計から手で決めた（例：U′≈0）。期待どおりになることは参照実装で確かめたが、参照実装と期待が同じ読み違いをしている可能性は、`judge`との突き合わせで初めて見える。
- 引きの数がまれにしか起きない場面（1万回に1回ほどの、曲線の端の点が除かれる引き、F1の引き）は、作り物のW0にも含まれる（未定の引きの数で1〜2）。`judge`と食い違えば、この場面の読みの違いを先に疑う。

## SHA-256の一覧（このREADMEを除く。READMEの値は報告に書く）
```
08faec9e1600e5bd93c3f70dbf15d7d572d038044f2c70729ef47a3188f0b2a8  track3_muonh_s3_judge_ref.py
e329d12d9ac5c8faff0250016806a92fb7c2d8a4351624c9357c7bf22c300d2b  make_judge_cases.py
377dc668faaf0c4ac38b4705364d486f0f75b46cd9c25784cd431d3b1a8298f9  test_judge_ref.py
8e64ea73104a676449f0b5642137465ce629968179265bd64dac7f7ebd3a26e1  compare_summaries.py
cd5e466e5b6f980f75339a04382e4f7c981a55802683f20fe52ea1adc17ad0d4  show_cases.py
```
