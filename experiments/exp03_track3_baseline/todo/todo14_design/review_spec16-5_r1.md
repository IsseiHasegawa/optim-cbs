# spec 16-5 下書き1.1 の独立レビュー（1回目、2026-12-07）

- レビューした物：`16-5_figc_open.md`（下書き1.1、SHA-256 `c8593638ae0094803a6c0f1de77a06d913499b7308d397d7d5339bb52d1cb20d`）、`spec16-5_decisions_2026-12-07.md`（`58dca9a6…654a`）、`16-5_reference_values_2026-12-07.md`（`fd7d226e…3484`）、repo main `0d3d8f8`の写し（todo14.md、決定の記録、spec 16-1・16-3・16-4、道具のコード）。
- レビュー役：会話を知らない新しい担当（D12）。読むだけ。`results/`と段階3・TODO12・Q2の出力は開いていない。参考の値の手計算はユーザーのコンピューターのClaude ScienceのVM（run `run_h5g48mh6615d135acd3vydv85e`、入力は作り物の数）。
- 下の「チャットのClaudeの確かめ」は、レビューの後にチャットのClaudeがコードと記録で照らした結果。

## チャットのClaudeの確かめ
| 指摘 | 照らしたもの | 結果 |
|---|---|---|
| M1 | `track3_figc_submit.py` `_attempts`（605〜652行）、`classify`（700〜728行） | 正しい。ledgerのない試みが`no_ledger`・`cancelled`の行とともに残り、`classify`はそれを待たない |
| M2 | `finished_attempt`（670行〜）、`infra`、`is_invalid` | 正しい。`invalid`と途中で終わった試みは数えるrunにならないが、記録は残る |
| M3 | `track3_figc_launch.py` 377行、`track3_sweep37_adapt.py` 351〜354行、`track3_figc_common.py` `RUN_FIELDS` | 正しい。`cooldown_frac`はoptimizerの`param_groups`から読まれ、値は`S3.ROW_1X`の2つの欄 |
| M4 | 決めることD3の3、spec 4-5 | 正しい。D3の3は直すことを許すが、specに道がない |
| M5 | 決めることD3の1の(1)、16-4のE15（`FIGC_SUBMIT_WRAPPER_SHA256`、submit 1530行） | 正しい |
| S1 | submit `Ctx.dir`（518行）・593行 | 正しい（`R/inputs/figc_big_mu<ℓ>.json`） |
| S2 | `finished_attempt` 670行、`failed_final` 708行 | 正しい |
| S3 | launch 453〜459行（`start_shard_check`）、submit `shift_ks`（353〜366行） | 正しい |
| S6 | todo14.md 8節・9節、決めることD5のI6 | 正しい。D5のI6（承認済み）が事前登録より狭い。I6はチャットのClaudeの提案だった |
| S7 | todo14.md 8節の「tokenの観点」 | 正しい。事前登録は「大」を多い側、1/4×を少ない側に決め、平均で決めるのは1×だけ |
| S8 | todo14.md 8節「反対の側の組の数」 | 正しい |
| S10 | common `bbar`（87〜93行） | 正しい（`b_hi＝b_lo＋65,536`） |
| S17 | 決めることD7のT5、describe `run_time`（849行）・`run_time8`（1260行） | 正しい |
| C4 | `tests/test_muonh_s3_describe.py`・`test_muonh_s3_judge.py` | ある |
| F | 参考の値の11行の手計算 | レビュー役の計算はすべて参考の値と一致 |

## レビュー役の報告（そのまま）

### 全体の評価
- 判定の規則（5節）・L_AとS̄_A（6節）・表（7節）・図（9節）は、todo14.md 7〜9・15節とD5〜D8に、2〜3か所を除いて忠実です。参考の値は、選んだ11行をすべて手で計算し直し、どの行も一致しました。
- 一方、`verify`と`open`の門には、このまま実装すると`open`がいつまでも通らない欠陥が2つあります（「飛ばした」の定義と、照らす試みの範囲）。ほかに、V3の`cooldown_fracs`の出どころの誤り、開いた後に道具を直したときの道がないこと、D3(1)の「道具が自分で確かめる」が守られていないことがあります。
- must-fix 5、should-fix 19、consider 9です。must-fixを直してから実装に出すことを勧めます。

### 必ず直す（must-fix）
- M1「飛ばした」の定義で`open`が永久に通らない（3-1 49行、4-1の3 77行、E2）。ledgerが一度も書かれない試み（`record-cancel`で取り消したjob、`record-noledger`のjob）は正常な記録として残り、ledgerは後から増えない（submit 606〜616・619〜641・717〜719行）。直し方：「飛ばした」は、ledgerの`status`が`running`の試みと`classify`が`waiting`のrunの試みだけ。`no_ledger`・`cancelled`の行があってledgerのない試みは「照らす物なし」として別に数え、門を止めない。
- M2 照らす試みの範囲が状態と`invalid`で絞られていない（3-2〜3-5、E3）。基盤の理由で途中まで走った`failed`・`stopped_cap`の試み、`invalid`の試み、発散したq・x1・big（`steps_done`がnull、ledger 777〜779行）でV2〜V4が決まらないか不合格になる。直し方：`complete`は全部、`diverged`は`nonfinite_step`より前、`failed`・`stopped_cap`は前置きの一致だけか照らさない、`invalid`は照らさず数だけ。「数える試み」を定義し（`classify`が`finished`とした最後の試み）、相手側はjobファイルの`submission.a_run_id`がそれと同じことも確かめる。
- M3 V3の`cooldown_fracs`の出どころが誤り（3-4 63行）。run fileにも`figc_launch.json`にも`cooldown_frac`はない（launch 377行、sweep37_adapt 352〜354行、common 52行）。直し方：`[S3.ROW_1X.aux_cooldown_frac]*3 + [S3.ROW_1X.matrix_cooldown_frac]`。`mult`は`figc_launch.json`の`run.mult`。
- M4 開いた後に道具を直す道がない（4-5、E4）。4-3の照らしに落ちて終了コード1になると、直すとSHA-256が変わり4-5で拒まれ、事前登録の束が永久に作れない。D3の3は直すことを許しているのでspec自身と食い違う。直し方（ユーザーが決める）の例：`open --after-fix`（notebookの日付と節、直しのcommitを引数）、`R/open/figc_open_fix<n>.json`、4-1の2〜4の確かめ直し、判定の規則を変える差分なら拒む。
- M5 `open`が自分で門を確かめない（4-1の1、2-3、E1）。cloneがclean・HEADが`origin/main`に含まれるかを包みだけが確かめ、直に呼べば素通り。D3の1は「自分で確かめ」。直し方：道具が自分で確かめるか、16-4のE15と同じく`FIGC_OPEN_WRAPPER_SHA256`の一致を求め、`figc_open.json`に包みのSHA-256を入れる。

### 直したほうがよい（should-fix）
- S1「大」のファイルは`R/inputs/figc_big_mu<ℓ>.json`（1節 20行）。
- S2 1節の行番号：`finished`は670〜678行、`failed_final`は707〜708行。ほかの行番号は合っていた。
- S3 ずらしのn_T：`figc_launch.json`の`n_T`はshard kから数えたn_T(k)、`F.shift_k`が使うのはn_T(0)。どちらも`State.ks[level][seed]["n_T"]`（n_T(0)）と明記し、T4の重なりもn_T(0)で。
- S4 `judge.json`の確かめが門の外（2-2、4-3）。D4の5は「nullかどうかに関わらず写す」。4-1の4で、あることとSHA-256をいつも確かめる。
- S5 4-5の走らせ直しの細部：(a)「同じ」は道具1つのSHA-256でなくHEADのcommitの一致に。(b) `tables.md`と束を書く順（`tables.md`→束）と、片方だけできた後の扱い。
- S6 答えの文(1)が主のデータの順に限られている（5-6、T1）。todo14.md 9節・決定の記録S5はデータの順を限っていない。ずらしの組のAの発散も「（別のデータの順）」と添えて書くか、ユーザーに確かめる。
- S7 1/4×と「大」の側を平均で決め直している（5-4、E5）。事前登録は「大」を多い側、1/4×を少ない側に決め打ちし、平均で決めるのは1×だけ。1/4×と「大」は事前登録の側に固定し、外れたら止めて聞く、と書く。1/4×の「等しい」場合は事前登録にない読み方として明示。
- S8「反対の側」を数える単位：事前登録は「組の数」。比べのn'の組で数える（平均を出す集合とは別）。
- S9 tokenの観点の端：比べが欠け・発散のときのtokenの語、最初の3 seedのAがすべて欠けたときの平均。「その語のまま」、平均とT2の1×の側はnull。
- S10 T3の「`b_lo＝b_hi`」は起きない（`b_hi＝b_lo＋65,536`）。E8の条件だけにする。
- S11 固定値（入力のSHA-256、正本の記録の行の名前）の置き場所。`todo14.md`のSHA-256も門で確かめる。
- S12 束と`tables.md`の鍵・欄・見出し・列の順が決まっていない。参考のJSONの鍵の形に合わせる。
- S13 包みの引数を命令ごとに（`verify`は`--closed-dir`なし、`DRY_RUN`は`open`だけ、`wandb`が閉じた記録を読むか）。
- S14 13の2の`scp`：`$PROJECT`がMacで展開される、上書き。Anvilの絶対pathを書き、`test -e`か一時の名前→`mv -n`、そのうえで`chmod 600`とSHA-256。
- S15 テストの許容が期待値0で働かない。絶対の下限か、0は`==`。
- S16 W&B：評価の行と`s3_steps.jsonl`の行をstepの順に1つにまとめて`log(step=k)`、途中で失敗したrunの送り直し、失敗した試みのsummaryの出どころ。
- S17 T5：sacctの欄、「評価と起動の合計」は「経過−時計−保存」（本番は保存0と書く）、describeの`run_time`・`run_time8`をそのまま呼ぶ。
- S18 誤りの文に中身が出る道：`verify`と`open`の門では誤りをすべて捕まえ、pathと照らしの名前だけを出す。`verify`は何も書かない。
- S19 テストとわざと入れる誤りが足りない（下のE）。

### 考える（consider）
- C1 同じseedで両側が発散した場合、発散と欠けが同じseedで重なった場合の数え方。
- C2 記述として並べる結果にも標準偏差と揺れの印を出すか（n'＝1ならnull）。
- C3 T6の`fixed_mu<ℓ>_*`の鍵をすべて並べる。`ref_steps`の出どころを`HP.hparams(F.setting_s2(level, mult), B).ref_steps`と明記。
- C4 14節の既存のテストに`test_muonh_s3_describe.py`・`test_muonh_s3_judge.py`を足す。
- C5 `open`の時間（78本の閉じたファイルのSHA-256、`inductor_cache`を含む）。時間の見込みとtmuxを手順に。sacctは門の段で先に取る。
- C6 付録の図2（F-8）で、欠けや発散のある比べに何を描くか。
- C7 V2で最初の行の`read`が0、V3で`read_bbar`が`F.bbar_read`と同じことも照らす。
- C8 `wandb`の包みで`WANDB_MODE`を拒む。ログインノードの外向き通信と認証を手順に。
- C9 E6のテストはscipyに頼らず閉じた式で照らせばいつでも走る（n'＝5・6は二分法の端点の取り方で1 ulp違う、許容の中）。

### E. 足すテストとわざと入れる誤り
- 足すテスト：(1) 失敗・`invalid`・`stopped_cap`・ledgerのない取り消し・`no_ledger`の試みがあっても`verify`が合格し`open`の門が通る。(2) n_T(k)とn_T(0)が違うずらしの世界。(3) 発散したrunの前置きの照らし、b̄が発散したときの再生のLRの照らし。(4) 4-5の場合（`tables.md`だけができた後、commitが違う、直した後の道）。(5) 包みを通らない呼び出しを拒む。(6) 誤りの経路・`figc_open.json`・束・`tables.md`・W&Bのconfigに初期重みのハッシュと計画のSHA-256が出ない。(7) |M|＝0、最初の3 seedのAがすべて欠け、同じseedの両側の発散、データの順で語が同じなのに検定を超える場合、S8の注の境目（ちょうど1.3）。
- 足すわざと入れる誤り：n'の代わりに計画した組の数、Aを含まない比べにσ_A、1×の側の平均を6 seedで、ずらしのseedを主の比べに混ぜる、発散したAをL_Aに入れる、反対側の数を`≦`で、`k*S_bar/steps`の順、単純な増加をS_Aで割る（J2の逆）、答えの文(2)の順を入れ替える。

### F. 参考の値の手計算
- S-A 比べ1 0929、S-A 2水準のまとめ1、S-A データの順の差(7, 0929)、S-A 比べ5・6 0975、S-B 比べ2 0975、S-C 比べ4 0975・0929、S-C 水準0929、S-E 比べ2 0975（反対側）、S-F 比べ7 0975、S-F 比べ4 0975、S-F 水準0929：すべて一致。図の下端（3.2352、3.2572）と右端も一致。
- 参考の値の文書とspecの文の食い違いは見つからなかった。S-A比べ6 0975と比べ7 0929はd̄が閾値から相対10⁻³ほどしか離れていない（浮動小数の誤差の影響はない）。

### G. Anvilでの手順と包み
- 道具のcloneを分けるのは、段階3の`~/soap-cbs-s3tools`の前例と同じで安全。直す点：S14、S13、M5、C5、C8。

### H. E1〜E13への意見
| 項 | 意見 | 理由 |
|---|---|---|
| E1 | 条件つき賛成 | 道具の側の包みの確かめを足す（M5）。命令ごとの引数（S13） |
| E2 | 反対（直して賛成） | M1 |
| E3 | 条件つき賛成 | `invalid`の試みを外す（M2） |
| E4 | 条件つき賛成 | 直した後の道を決める（M4） |
| E5 | 条件つき賛成 | 等しい場合だけならよい。1/4×と「大」の側は事前登録どおり固定（S7） |
| E6 | 賛成 | scipyに頼らない照らしを勧める（C9） |
| E7 | 賛成 | 1×の側とT2のnullも書く（S9） |
| E8 | 条件つき賛成 | 「b_lo＝b_hi」を消す（S10） |
| E9 | 賛成 | 見た目は結果の後に変えてよい |
| E10 | 賛成 | ずらしの組のAも同じ形で（S6） |
| E11 | 賛成 | F-5が決めていない場合を結果の前に決めている |
| E12 | 賛成 | 境目のテストが実装の書き方で変わらない |
| E13 | 賛成 | JSONとコードのSHA-256は確かめられなかった |
