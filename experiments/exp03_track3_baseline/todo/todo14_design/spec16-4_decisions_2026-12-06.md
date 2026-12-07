# spec 16-4（Figure Cの投入の道具・予算の確かめ・出す順）の決めることの記録（2026-12-06、Figure Cのチャット）

- 状態：D1〜D12をユーザーが承認した（2026-12-06 15:02〜18:39 EST）。各項に決めた人と時刻を書いた。これをもとにしたspec 16-4（E1〜E15を含む）は、ユーザーが2026-12-06 18:56 ESTに承認した。D2の改め（todo14.md 改定1、spec 16-4 改め2）は、ユーザーが2026-12-06 23:20 ESTに承認した。
- 背景：TODO14（Figure C）の事前登録（`experiments/exp03_track3_baseline/todo/todo14.md`、commit `1d6c1c2`）20節の「投入の道具」と、5節（予算Tと設定の出どころ）・12節（出す順）・13節（予算）・9節（欠けと走らせ直し）・4節（条件と段）の規則を、道具と手順にする。spec 16-3（2026-12-06 14:40 EST承認）は、jobファイルの形（`figc-job/1`）、名前の関数、時間の式、記録の道具と状態の道具を決めた。16-4はjobファイルを書き、`sbatch`を呼ぶ側を作る。
- 読者：ユーザー（承認、Anvilでの操作）、Claude Code（実装）、チャットのClaude（レビュー）。
- 使われる場面：Anvilの保守が終わった後、Figure C用のclone `~/soap-cbs-figc`で、段階3の記録からTとAの計画を読み、最初の予算の確かめで段を決め、Aを出し、Aが終わるたびに相手を出し、計画したrunがすべて終わるまで続ける。
- 避けたい失敗：
  1. 段階3の値のうち、決めた規則で使うもの（T、Aの計画の場所、LRの倍率）以外を開くこと。θ・推定値・lossを画面やファイルに出すこと。
  2. 予算の確かめが通らないまま出すこと。取り置きを超えて出すこと。
  3. 事前登録の順（12節）・「大」の規則・t0の選び方・再生の並び・ずらしの式と違うrunを出すこと。
  4. 値を見てrunを足したり外したりすること（14節）。
  5. 同じrunを2回出すこと。走らせ直しを規則（基盤の理由で1回）より多く出すこと。
- ラベル：【決定】事前登録・決定の記録・spec 16-1〜16-3で決まっている、【提案】チャットのClaudeの案（ユーザーの承認待ち）、【確認】、【計算】、【推論】、【推測】、【未確認】。
- 根拠のコード：main `61130ed`。

## 0. 決まっていること【決定】
- 4節：条件（A・Constant 1/4×・1×・「大」・b̄・単純な増加・再生）、水準0.929・0.975、seed（主211・307・419、足す503・607・701、ずらし809・907・1009）、段（段3＝42本、段2＝54、段1＝60、段0＝78、段4＝段3から外した形）。1×はS_A＞18,050なら走らせない。「大」はその水準の最初の3 seedのS_Aの最大で、4,450以下なら4×、9,025以下なら2×、それより上なら走らせない（Aが欠けたseedがあれば残りの最大。3 seedとも同じbatch）。
- 4節：別のデータの順の組の始めのshard k_j＝j×floor((95−n_T)÷3)、n_Tは写しの`shard_bound(T, 2,097,152)`、seed 809・907・1009がj＝1・2・3。20節：k＋n_T≦95を確かめる。
- 5節：Tの規則（S10）、Aのθは段階3の適応runの記録の`plan_path`・`plan_key`をそのまま（全runで同じことを確かめ、違えば止めて聞く。値は表示しない。R2-S2）、LRの倍率は段階3の適応runと同じ、単純な増加のt0の選び方（C3・R2-C3：総step数がS_Aに最も近くなるt0の区間の中で、小数6桁で表せる最小の値。差が同じなら少ないstep数。Figure C用の計画のJSONに小数6桁の文字列で書く）。正本の`out/`の具体的なpathは、投入の道具が2026-12-01のnotebookの記録と照らして確かめる。
- 9節：基盤の理由の失敗は1回だけ走らせ直す。Aが2回とも失敗か発散なら、そのseedの相手は走らせない。
- 12節：各水準・各seedで、Aが終わりしだい「大」以外の相手（1/4×・1×・b̄・単純な増加・再生）を出す。「大」は最初の3 seedのAがすべて終わってから。足すseedはAが終わりしだいb̄（段1なら再生も）。ずらしの組はb̄と再生。出すたびに13節の2の確かめ。
- 13節：最初の1回の確かめ（T*を開いた後、Figure Cのrunを1本も出す前）で段を決める（段0→1→2→3→4の順に、最初に通った段）。式：使った量（sacct）＋走っている・待っているjobの上限＋計画したすべてのrunの上限＋走らせ直しの分（上限がいちばん大きいrun 1本）＋予備20＋案2の分（Anvilを使う場合）≦残り（`mybalance`）。上限はM2とK_maxを入れ、seedごとに別のS_Aを許して費用が最大になる値。決めた段の量をFigure Cのために取り置き、Figure Cの費用の上限とする。出すたびの確かめ（終わったAのS_Aは実際の値、まだのAは最悪の値）。通らなければ、まだ出していないrunを決めた順で外す。
- 14節：値を見てrunを外したり、走らせ直したり、一部の条件にだけseedを足したりしない。
- spec 16-3：jobファイル`$PROJECT/runs/exp03/figc/jobs/<unit>.json`（`figc-job/1`）、`names`、`job-check`、時間の式（runの上限は`limit_s`）、`status_rows`、ledgerの`steps_done`（AのS_A）。
- 18節：段階3の正本の`out/`は読むだけ。段階3のclone `~/soap-cbs-s3`は使わない。

## 1. 決めること（一覧）
- D1：16-4で作るもの・作らないもの
- D2：段階3から読むもの（T・Aの計画の場所・LRの倍率）と、読み方・見せ方・記録
- D3：最初の予算の確かめと段の決め方
- D4：出すたびの予算の確かめと、通らないときの外し方
- D5：出す順（12節）と、出す単位・出し方（手で1回ずつか、まとめてか）
- D6：runごとの中身の作り方（再生の点の列、ずらしk、b̄、`steps`、seedの組）
- D7：単純な増加のt0の解き方と、Figure C用の計画のファイル
- D8：「大」と1×の規則の当て方、Aが欠けたとき
- D9：走らせ直しの扱い（回数の確かめ、`retry_reason`）
- D10：投入の記録（追記だけのファイル）と、ユーザーの`yes`
- D11：Anvilでの手順（cloneの作り方、保守の終わりの確かめ、`DRY_RUN`、最初の投入）
- D12：テストと受け入れの条件

## 2. 決めること（一つずつ）
### D1：16-4で作るもの・作らないもの【決定】
- 決めた人と時刻：ユーザー、2026-12-06 15:02 EST（推薦を承諾）。
- 案：
  1. 作るもの（新しいファイルだけ）：
     - `scripts/track3_figc_submit.py`：投入の道具。段階3から読む（D2）、最初の予算の確かめと段（D3）、次に出せるrunの一覧（D5）、jobファイルを書く（D6・D7・D8）、出すたびの予算の確かめ（D4）、投入の記録（D10）。torchを読み込まない（ログインnodeで動く）。spec 16-3の`track3_figc_ledger`（`names`・`job-check`の関数・時間の式・`status_rows`）を読み込んで使う。
     - `experiments/exp03_track3_baseline/todo14_anvil_submit.sh`：`sbatch`を呼ぶ唯一の入り口。作業ツリー・環境の確かめ、投入の道具の確かめ、ユーザーの`yes`、`sbatch`（spec 16-3のjobのscriptに`--time`・`--job-name`・`--export`を渡す）、投入の記録。`DRY_RUN=1`で`sbatch`を呼ばずに全部を出す。
     - `tests/test_figc_submit.py`：CPUのテスト。
  2. 既存のファイル（spec 16-1〜16-3の道具を含む）は変えない。
  3. 作らないもの：開く手順、照らし合わせ、W&Bへの送信、判定、図（16-5）。
  4. 手順（D11）はspecの節として書き、別の手順書は作らない。
  5. 作業の場所：Macの`/Users/issei/Documents/soap-cbs-figc`、枝`feat/16-4-figc-submit`。16-3のmergeの後に、その上に切る。
- 理由：
  1. `sbatch`を呼ぶ入り口を1つにすれば、予算の確かめと投入の記録を飛ばして出すことがない（段階3の`todo9_s3_anvil_submit.sh`と同じ形）。
  2. 名前・時間の式・状態は16-3の関数を使うので、16-3と16-4で食い違わない。
- ほかの案：(b) 投入の道具を2つに分ける（段階3から読む道具と、出す道具）。開く操作（T*を開く）を別のファイルにできるが、確かめの関数を2か所から使うことになる。

### D2：段階3から読むもの（T・Aの計画の場所・LRの倍率）と、読み方・見せ方・記録【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:10 EST（推薦を承諾）。正本の`out/`がMacの`~/s3_tstar/20261201T170011Z/out/`であることは、ユーザーの返事がなく【未確認】のまま。道具は写したファイルのSHA-256を正本の記録と照らすので、違うファイルなら止まる。
  - 追記【確認：2026-12-06 18:55 EST、ユーザーのTerminal 1の出力】：今のフォルダ`~/s3_tstar/20261201T170011Z`で`shasum -a 256 out/summary.json`が`15d68711194492423ab85ebe9a7ce3afc544d8eaa9a9dcbd864e7fa0be52c245`（正本の記録と同じ）。上の【未確認】はこれで確かめた。
  - 改め（2026-12-06 23:20 EST、ユーザーが推薦〔道1〕を承認。事前登録todo14.md 改定1、spec 16-4 改め2）：案の1の「Aの計画」の、全runで`plan_path`が同じことと、1つのファイルのSHA-256を各runの`s3_plan_ref.json`と照らすことを改める。較正のrun（ledgerの`calibration_run`がnullでない）を外し、数えるrunについて、runごとに自分のファイルと`s3_plan_ref.json`を照らし、`plan_key`の値の文字列が全runで同じことを照らす（値は出さない）。Aのファイルは、数えるrunのうち`plan_version`の最も大きいrunの`plan_path`。きっかけ：2026-12-06 23:08 ESTの`inputs`が止まり、段階3の`adapt_up`のrunが版1（較正のrun）・版2・版3の3つのファイルを指し、`theta_muonh_up`の文字列は版2と版3で同じと分かった（23:14 EST）。ほかの道（最新の版のrunだけ、版1を含めて全runが同じことを求め続ける）と理由は、todo14.md 改定1。
- 確かめた事実【確認：repoのファイル。値は見ていない（pathとSHA-256だけを取り出した）】：
  - 段階3の正本の記録：`experiments/exp03_track3_baseline/results/todo9_s3_canon_sha256.txt`（commit `0e254a7`、2026-12-01 13:43:53 EST、「the canonical record」）。4行で、`out/summary.json`のSHA-256は`15d68711194492423ab85ebe9a7ce3afc544d8eaa9a9dcbd864e7fa0be52c245`。中身は、最初のjudgeの出力の記録`results/todo9_s3_judge_sha256.txt`（commit `6c62d6a`）と同じ。
  - 写しのフォルダは`snapshot`の時刻`20261201T170011Z`のもの。2026-12-01のnotebookは、正本の`out/`を`~/s3_tstar/20261201T170011Z`（Mac）として書いている（その行の、pathの部分だけを見た）。`judge`はMacで走らせる作り（spec 11-4d-2a 2節）なので、正本の`out/`はMacにある【推論】。Anvilに同じ`out/`があるかは【未確認】。
  - `out/summary.json`の形（spec 11-4d-2a 付録A.2）：`configs["adapt_up_mu<ℓ>"]`に`state`と`ln_T_star`がある。`sigma_a`もある（判定で使う。16-5）。
  - 段階3の適応runのledger（Anvilの`$PROJECT/ledger/runs/`、`track3_muonh_s3_ledger.load_runs`で読める）に`plan_path`・`plan_key`・`lr_mult`・`level`がある。倍率は水準ごとに道具の定数`MULT_OF`で決まり、ledgerの`lr_mult`と照らされていた（`track3_muonh_s3_ledger.py` 678行）。各runの`sweep/s3_plan_ref.json`（閉じるファイル）に、そのrunが使った計画の`plan_path`・`plan_key`・`plan_sha256`がある（`track3_muonh_s3.py` 692〜694行）。
- 案：
  1. 読むもの（これだけ）：
     - T：正本の`out/summary.json`の`configs["adapt_up_mu0929"]`・`configs["adapt_up_mu0975"]`の`state`と`ln_T_star`だけ。5節の規則（S10）でTを決める。`sigma_a`とほかの欄は読まない（判定の16-5で読む）。
     - Aの計画：段階3の適応run（roleが`adapt_up`、無効の印なし）のledgerの`plan_path`・`plan_key`。水準ごとに全runで同じことを確かめる。さらに、計画のファイルの今のSHA-256が、各runの`s3_plan_ref.json`の`plan_sha256`と同じことを確かめる（値は出さない。同じか違うかと、比べたrunの数だけ）。どれかが違えば止めてユーザーに聞く（R2-S2）。
     - LRの倍率：同じledgerの`lr_mult`。水準ごとに全runで同じで、段階3の道具の`MULT_OF`と同じこと。
     - 計画のファイルが、Figure Cのcloneのpythonから絶対pathで読め、JSONとして読め、`plan_key`の鍵があること（値は読まない・出さない。R2-S2の「Figure C用のcloneから読めるか」）。
  2. 正本の`out/summary.json`の受け渡し：ユーザーがMacから1回だけAnvilへ写す（`$PROJECT/runs/exp03/figc/inputs/s3_out_summary.json`）。投入の道具は、そのSHA-256がrepoの`todo9_s3_canon_sha256.txt`の`out/summary.json`の行と同じことを確かめてから読む（違えば止まる）。写す前に、Macでも`shasum`で同じことを確かめる。
  3. 命令：`track3_figc_submit.py inputs`（Anvil、Figure Cのclone）。結果を`$PROJECT/runs/exp03/figc/inputs/figc_inputs.json`に新しいファイルとして書く（上書きしない）。中身：水準ごとのT・Tの決め方（`identified`の式か、決まりの1,703,936,000か）・倍率・`plan_path`・`plan_key`・比べた段階3のrunの数、元のファイルのSHA-256（`s3_out_summary.json`、`todo9_s3_canon_sha256.txt`、ledgerの一覧）。θ・計画のファイルのSHA-256・`ln_T_star`・`sigma_a`は書かない。
  4. 見せ方：画面に出すのは、水準ごとのT・Tの決め方・倍率・`plan_path`・`plan_key`・確かめの合否だけ。`figc_inputs.json`は開いてよいファイル（Figure Cのrunの記録にTが入るので、Tを閉じる理由はない）。
  5. 記録：notebookとproject docには、Tなど段階3から読んだ値を書かず、`figc_inputs.json`のpathとSHA-256だけを書く（段階3の値をnotebookに書かない決まりに合わせる）。
  6. 以後の投入は、すべて`figc_inputs.json`から読む（段階3の記録を何度も読み直さない）。`figc_inputs.json`のSHA-256をjobファイルの`submission`に書く。
- 理由：
  1. 事前登録の5節が使うと決めたものだけを読む。σ_Aは判定のときに読めば足りる（開くものを最小にする）。
  2. 正本のSHA-256はrepoにcommitされているので、写したファイルが正本と同じことを道具が確かめられる。「notebookの記録と照らす」（5節）は、notebookと同じ日の正本の記録（`0e254a7`）との照らしで行う。
  3. 計画のファイルの値を開かずに、段階3が使った計画と同じこと・読めることを確かめられる。
- ほかの案：
  - (b) MacでTを計算し、`figc_inputs.json`だけをAnvilへ写す（段階3の`out/`をAnvilに置かずに済む。ただしAnvilの道具はTの出どころを照らせない）。
  - (c) 正本の`out/`のフォルダ全体（4つのファイル）をAnvilへ写す（判定の16-5でも同じ写しを使える。写すものが増える）。
- 未確認：Anvilに正本と同じ`out/`がすでにあるか。2026-12-01の記録の「正本」がMacの`~/s3_tstar/20261201T170011Z/out/`であること（ユーザーに確かめていただく）。

### D3：最初の予算の確かめと段の決め方【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:15 EST（推薦を承諾）。あわせて、案2はFigure Cの間にAnvilを使わないとユーザーが答えた（18:15 EST）ので、案2の分は0（13節の「Anvilを使う場合」に当たらない）。
- 材料【計算：run `run_4f968mt0ywzdm66kx9413rzg00`。spec 16-3の6節の式で、jobの`--time`（15分単位）を1本の上限とした。S_Aは範囲ceil(T÷(1.23×524,288))〜floor(T÷131,072)の中で、seedごとに別の値を許し、M2（「大」）と1×のK_max（18,050）を入れて合計が最大になる値。2水準の合計、GPU時間＝SU】：
  | T | 段3（42本） | 段2（54本） | 段1（60本） | 段0（78本） | 上限がいちばん大きいjob |
  |---|---|---|---|---|---|
  | 1,703,936,000 | 171.0 | 210.0 | 228.0 | 285.0 | 9.25 |
  | 3,407,872,000 | 217.5 | 285.0 | 316.5 | 415.5 | 9.25 |
  | 5,439,488,000 | 271.5 | 373.5 | 421.5 | 571.5 | 9.25 |
  - どのTでも、最悪はS_A＝9,025（「大」が2×）のとき。S11の表（1本の上限に15分の切り上げがなく、短い確かめを300秒とした）より、段0で最大約18 SU多い。
  - Tが上限（5.44B）なら、段0は571.5＋走らせ直し9.25＋予備20＋案2の18＝618.75 SU。2026-12-03の`mybalance`の632.6 SUに収まるが、余りは約14 SU【計算】。今の残りは【未確認】。
- 案：
  1. いつ：`inputs`（D2）の後、Figure Cのjobを1本も出す前に1回だけ。命令は`track3_figc_submit.py stage`（Anvil、Figure Cのclone）。
  2. 入れるもの：
     - 残り：ユーザーが`mybalance > <file>`で出力をファイルにし、`--mybalance-file`で渡す。あわせて、そのファイルで読んだ`cis261753-ai`の残りの値を`--balance`で打ち込む。道具は、その値がファイルの`cis261753-ai`の行にあることを確かめる（2つの出どころの照らし）。
     - 走っている・待っているjob：`squeue -h -u $USER`（このaccountのjobすべて。Figure C以外も）の時間の上限×GPUの数。
     - 使った量：Figure Cのjob（名前が`exp03-todo14-`で始まる）のsacctの経過×GPUの数。最初は0。
     - 案2の分：`--plan2-su`で渡す（Anvilを使わないなら0。事前登録の見込みは18）。
  3. 計画したrunの上限：各runの上限は、spec 16-3の6節の式による、そのjobの`--time`（`limit_s`）。S_Aは上の材料と同じ最悪の取り方（seedごとに別の値、M2とK_max、範囲は事前登録の決定のとおり）。Aの上限はS_Aに依らない。
  4. 走らせ直しの分：その段の計画したrunのうち、上限がいちばん大きいjob 1本。
  5. 段の決め方：段0→段1→段2→段3→段4の順に、使った量＋走っている・待っているjobの上限＋計画したrunの上限の合計＋走らせ直しの分＋予備20＋案2の分≦残り、を確かめ、最初に通った段に決める。段4は、段3から13節の表の下から（Constant 1/4×→1×→「大」→単純な増加→再生→b̄の順に）条件を6本ずつ外し、最初に通った形。Aだけでも通らなければ「Aだけを先に出す」と決める（決定7-2の3）。
  6. 記録：`$PROJECT/runs/exp03/figc/inputs/figc_stage.json`（新しいファイル、開いてよい）。中身：決めた段、計画したrunの一覧（`unit`）、各runの最悪の上限、確かめの式の各項と残り（`--balance`）、`mybalance`のファイルのpathとSHA-256、`figc_inputs.json`のSHA-256、取り置き（＝計画したrunの上限の合計＋走らせ直しの分。Figure Cの費用の上限）、時刻、道具のcommit。画面には段ごとの合計と判定、決めた段、取り置きを出す。書く前にユーザーが`yes`と打つ。
  7. 取り置きの間：このaccountでFigure C以外のjobを出すときは、残りから「取り置き−Figure Cの使った量」と予備・案2の分を引いた量の中でだけ出す（ユーザーが出す前に確かめる。13節）。
  8. notebookには、決めた段・取り置きの量・`figc_stage.json`のSHA-256を書く（Tは書かない）。
- 理由：
  1. 事前登録の13節の式と段の順をそのまま道具にした。1本の上限は、16-3で決めたとおりjobの`--time`を使う（取っておく時間そのもの）。
  2. 残りを2つの出どころ（ファイルと打ち込み）で照らせば、読み違いで段を誤らない。
  3. 段の決めをファイルに残し、以後の投入がそれを指せば、段を後から変えていないことを示せる。
- ほかの案：
  - (b) 道具が`mybalance`を自分で呼び、表から残りを読み取る（手順が1つ減るが、`mybalance`の出力の形を道具が知っている必要があり、形が変わると読み違える）。
  - (c) 1本の上限を、15分の切り上げの前のcap（cap_run＋cap_chk）で数える（S11に近いが、Slurmが取っておく時間と合わない）。

### D4：出すたびの予算の確かめと、通らないときの外し方【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:16 EST（推薦を承認）。
- 案：
  1. いつ：`submit`（D5）で1本でもjobを出す前に、毎回。jobを1本出すごとに数え直す（まとめて出すときも1本ずつ）。
  2. 基準：最初の確かめ（D3）の`figc_stage.json`の残り（B0）と取り置き（R）を使う。`mybalance`は毎回は読まない（表示が遅れるため。CLAUDE.md 4.2）。
  3. 確かめ1（Figure Cの費用の上限、13節）：Figure Cの使った量＋Figure Cの走っている・待っているjobの上限＋これから出すjobの上限≦R。通らなければ出さずに止め、ユーザーに聞く（自動では外さない）。
  4. 確かめ2（残り、13節の出すたびの式）：使った量＋走っている・待っているjobの上限＋これから出すjobの上限＋まだ出していない計画したrunの上限＋走らせ直しの分（その時点の計画でいちばん大きいjob 1本）＋予備20＋案2の分（0）≦B0。
     - 使った量：`figc_stage.json`の時刻から後に、このaccount（`cis261753-ai`）で走ったjobすべて（Figure C以外も）のsacctの経過×GPUの数。
     - 走っている・待っているjob：このaccountの、あなたのjobすべて。
     - まだ出していないrunの上限：S_Aは、Aが`complete`のseedは実際の値（ledgerの`steps_done`）、まだのseedは最悪の値（D3と同じ取り方。「大」のbatchは、最初の3 seedのAがそろえば実際の規則で決まった値）。
  5. 確かめ2が通らないとき：まだ出していないrunだけを、事前登録の順（別のデータの順の組→再生の追加→Aとb̄の追加→13節の表の下から〔Constant 1/4×→1×→「大」→単純な増加→再生→b̄、条件ごと〕）で、通るまで1かたまりずつ外す。外す案を画面に出し、ユーザーの`yes`で`$PROJECT/runs/exp03/figc/inputs/figc_removed.jsonl`（追記だけ）に書く。外したrunは計画から除き、9節の欠けとして扱う（図と表に「計画のうち走らせなかったrun」と書く）。lossは閉じているので、外し方は値に依らない。
  6. 画面に出すもの：2つの確かめの各項・合計・判定。投入の記録（D10）にも同じものを書く。
- 理由：
  1. 13節の2つの決まり（費用の上限を超えたら聞く、出すたびの式が通らなければ決めた順で外す）を分けて確かめる。
  2. 基準を最初の確かめの残りに固定し、使った量をsacctで数えれば、`mybalance`の表示の遅れに左右されない（CLAUDE.md 4.2「SU is tracked from sacct」）。このaccountのほかのjobも数えるので、取り置きの外のjobで残りが減ったことも分かる。
- ほかの案：(b) 毎回`mybalance`を読み、今の残りと比べる（今の値に近いが、表示の遅れで甘くなる恐れがあり、毎回の手順が増える）。

### D5：出す順と、出す単位・出し方【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:17 EST（推薦を承認）。
- 案：
  1. 次に出せるrunの決め方（`next`。ledgerと投入の記録とsqueueだけを読み、lossを読まない）：
     - A：計画したすべての水準・seedのAは、始めから出せる。出す順は、主のseed（211・307・419）→足すseed（503・607・701）→ずらしのseed（809・907・1009）、それぞれ水準0.929→0.975、seedの小さい順。
     - 相手：その水準・seedのAのledgerが`complete`になったら出せる。主のseedは1/4×・1×（S_A≦18,050のときだけ）・b̄・単純な増加・再生。足すseedはb̄（段1・段0なら再生も）。ずらしのseedはb̄と再生（12節）。
     - 「大」：その水準の主の3 seedのAが、どれも「終わった」（`complete`か、9節で欠けと決まった〔2回とも基盤の失敗、または発散〕）ときに出せる。batchは`complete`のAのS_Aの最大で決める（4,450以下は4×、9,025以下は2×、それより上と、`complete`のAが1つもないときは走らせない）。3 seedとも同じbatch（4節）。
     - Aが発散したseed、Aが2回とも基盤の理由で失敗したseedの相手は出さない（9節。欠けとして記録）。
     - すでに出したrun（jobファイルがあり、そのjobが失敗と記録されていないもの）と、外したrun（D4）は出さない。走らせ直しはD9。
  2. 一覧の中の順（予算が途中で尽きたとき、大事なrunから出ているように）：A→b̄→再生→単純な増加→「大」→1×→1/4×（13節の条件の順）。同じ条件の中は、水準0.929→0.975、seedの小さい順。
  3. 出し方：`submit`は、`next`の一覧をすべて画面に出し、ユーザーの`yes`1回で、一覧の順に1本ずつ出す。1本ごとに、jobファイルを書き（D6）、`job-check`（spec 16-3）と予算の確かめ（D4）を通し、`sbatch`し、投入の記録（D10）を書く。途中で確かめが通らなければ、そこで止まる（残りは出さない）。
  4. 出す時点：ユーザーが状態の道具（spec 16-3の`status`）でAの終わりを見て、`next`→`submit`を走らせる。自動で出し続ける仕組み（定期の実行など）は作らない。
- 理由：
  1. 12節の「Aが終わりしだい相手を出す」「『大』は最初の3 seedのAがそろってから」をそのまま、lossを使わずに（ledgerの状態とS_Aだけで）判定する。
  2. 相手は1つのAにつき最大5本まとめて出せるようになるので、`yes`を一覧ごとに1回にすると手間が少ない。1本ずつの予算の確かめは残す。
  3. 大事な条件から出せば、予算が尽きても13節の外す順と食い違わない。
  4. 自動の投入を作らないのは、投入のたびにユーザーが一覧と予算を見て決められるようにするため（CLAUDE.md 2節の手順5はユーザーが行う）。
- ほかの案：
  - (b) 1本ごとに`yes`を求める（確かめは細かいが、相手が5本ずつ出るたびに5回の`yes`が要る）。
  - (c) Aが終わったら自動で相手を出す（待ち時間は減るが、ユーザーが見ないまま出ていく）。

### D6：runごとの中身の作り方（jobファイルの`run`）【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:18 EST（推薦を承認）。
- 確かめた事実【確認：コード】：spec 16-1の共通の道具に`replay_points(rows)`・`replay_check(points, T, S_A)`・`shard_count(T, files)`・`shift_k(j, n_T)`・`start_shard_check(T, k)`・`bbar_values(T, S_A)`がある（`track3_figc_common.py` 124〜224行）。再生の点の列は、Aの`s3_steps.jsonl`の行から作る（spec 16-1 4-4）。
- 案：
  1. どのcondでも：`schema` `figc-run/1`、`purpose` `production`、`run_id`・`run_dir`・`check`はnull（spec 16-3の3節）。`level`、`mult`（`figc_inputs.json`の水準の倍率）、`seed`、`tokens`（`figc_inputs.json`の水準のT）。
  2. condごと：
     | cond | `steps` | `batch_tokens` | `plan_path`・`plan_key` | `replay_points` | `start_shard` |
     |---|---|---|---|---|---|
     | `adapt` | null | null | `figc_inputs.json`の水準の計画（`plan_key`は`theta_muonh_up`であること） | null | 主・足すseedは0、ずらしのseedはk_j |
     | `ramp` | S_A | null | D7の計画のファイル、`t0` | null | 0 |
     | `bbar` | S_A | null | null | null | Aと同じ |
     | `replay` | S_A | null | null | 同じ水準・seed・ずらしのAの`s3_steps.jsonl`から`replay_points` | Aと同じ |
     | `q`・`x1`・`big2`・`big4` | S_A | 131,072・524,288・1,048,576・2,097,152 | null | null | 0 |
  3. S_Aの出どころ：同じ水準・seed・ずらしのAで、ledgerが`complete`のrun（ちょうど1本であること。2本以上なら止めて聞く）の`steps_done`。そのjob dirの`run/sweep/s3_steps.jsonl`（開いてよいファイル）の行の数と同じこと、Aの`tokens`が今の`figc_inputs.json`のTと同じことを確かめる。
  4. 再生の点の列：上の`s3_steps.jsonl`から`replay_points`で作り、`replay_check(points, T, S_A)`でstep数がS_A・最後のreadがTになることを確かめる（違えば止まる）。`s3_steps.jsonl`のSHA-256をjobファイルの`submission`に書く。
  5. ずらしk：n_T＝`shard_count(T, 学習のshardの並び全体)`（`$PROJECT/data/track3/fineweb10B`のファイルのヘッダだけを読む）、seed 809・907・1009をj＝1・2・3として`shift_k(j, n_T)`。`start_shard_check(T, k)`と同じ規則でk＋n_T(k)≦95を確かめる（違えば止まる。起動の道具も起動の前に確かめる）。kの値と元のn_Tを`submission`に書く。
  6. jobファイルの`submission`：`commit`（`SUBMIT_COMMIT`）、作った時刻、投入の道具のSHA-256、`figc_inputs.json`・`figc_stage.json`のSHA-256、相手のrunでは元のAの`run_id`と`s3_steps.jsonl`のSHA-256、ずらしの組ではjとn_T、「大」ではbatchを決めたS_Aの一覧と規則の結果、予算の確かめの各項（D4）。
  7. 書いた後、spec 16-3の`job-check`（jobファイルの規則・名前・N・相手・時間の式・`load_run`）を通す。通らなければ`sbatch`しない。
- 理由：
  1. 欄の規則はspec 16-1・16-3がすでに決めているので、16-4はどこから値を取るかだけを決める。
  2. 再生の並び・ずらし・b̄は、16-1の関数（DeltaAIの確かめで使った版）を呼ぶので、同じ規則で作られる。
  3. 元のAの`s3_steps.jsonl`のSHA-256を残せば、16-5の照らし合わせで、再生がどのAの並びから作られたかをたどれる。
- ほかの案：(b) S_Aを`s3_steps.jsonl`の行の数だけから取る（ledgerを使わない）。状態（`complete`か）を別に確かめる必要があり、ledgerの`steps_done`との二重の確かめもなくなる。

### D7：単純な増加のt0の解き方と、Figure C用の計画のファイル【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:20 EST（推薦を承認）。あわせて、spec 16-3の改め1（`ramp`のstep数）を承認した（同じ時刻）。
- 確かめた事実【確認：コード】：段階3の写しの単純な増加（`MUONH_S3_MODE=simple`）は、計画のJSONの`t0`（小数の文字列）から、倍にする点τ_i＝ceil((t0＋i×0.192)×T)（i＝0〜3、`simple_schedule`、分数で正確に）を作り、stepの境目でreadがτ_i以上になったときに、10(T−read)≧Tなら倍にし、そうでなければそれ以後は倍にしない（`simple_next`）。step 0のbatchは、τ_i≦0の数だけ1/4×を倍にしたもの（`start_batch`）。B_actual＝min(B, T−read)。どの関数もtorchを読み込まない（`track3_muonh_s3.py` 167〜186・380〜389行）。
- 案：
  1. step数の数え方：t0の文字列を入れ、写しの`simple_schedule`・`simple_next`・`start_batch`の規則（写しの関数を読み込んで使う）でstepを進め、readがTになるまでのstep数c(t0)を数える。
  2. t0の候補：小数6桁で表せる0以上1未満の値（m÷10⁶、m＝0〜999,999）。c(t0)はt0について減らない（倍にする点が後ろへずれるだけなので）【推論】ので、二分探索で、S_A以上になる最小のmと、その1つ前を見る。
  3. 選び方（todo14.md 5節、C3・R2-C3）：S_Aに最も近いstep数c*を選ぶ（差が同じなら少ない方）。t0は、c(t0)＝c*となる最小のm÷10⁶を、小数6桁の文字列（例：`"0.123456"`）で書く。
  4. 確かめ：選んだt0でc(t0)＝c*、1つ前のm（0より上のとき）でc＜c*、をもう一度数えて確かめる（減らないという前提が崩れていれば止まる）。
  5. 計画のファイル：ramp 1本ごとに新しいファイル`$PROJECT/runs/exp03/figc/plans/ramp_mu<level>_s<seed>.json`（中身は`{"t0": "<小数6桁>"}`だけ、上書きしない）。jobファイルの`run`は`plan_path`にこのpath、`plan_key`に`"t0"`。jobファイルの`submission`に、t0・c*・S_A・c*−S_Aを書く。
  6. 画面に出すもの：t0、c*、S_A、c*−S_A（t0は見てよい値。todo14.md 10節）。
  7. 走らせ直し（D9）のときは、同じ計画のファイルを使う（解き直さない）。
- 理由：
  1. 写しの関数で数えるので、道具の数えたstep数と、写しが実際に走るstep数が同じ規則になる。
  2. 1本ごとの新しいファイルにすれば、起動の道具が記録する計画のSHA-256（閉じる）が、runごとに1つのファイルに対応する。
- spec 16-3との関係：単純な増加のrunは、S_Aと同じstep数で終わるとは限らない（c*≠S_Aがありうる）。spec 16-3の8-3は`adapt`以外のrunで「step数がS_Aと同じ」を`complete`の条件にしているので、このままでは`ramp`が`failed`・`steps_differ`になる。spec 16-3の改め1（`ramp`を`adapt`と同じ扱いにし、差を`steps_minus_target`に書く）を別に諮る。
- ほかの案：(b) 計画のファイルを水準ごとに1つにし、seedごとの鍵（`t0_s211`など）を足していく。ファイルの書き換えが要り、先に走ったrunの計画のSHA-256と食い違う。

### D8：「大」と1×の規則の当て方、走らせないrunの記録【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:21 EST（推薦を承認）。
- 決まっていること：D5（「大」を出せる時点、batchの決め方、Aが発散・2回失敗したseedの相手を出さない）。4節（1×はS_A＞18,050なら走らせない、「大」は9,025を超えたら走らせない）。
- 案：
  1. 「大」の決めは、水準ごとに1回だけ行い、`$PROJECT/runs/exp03/figc/inputs/figc_big_mu<level>.json`（新しいファイル、上書きしない、開いてよい）に書く。中身：主の3 seedそれぞれのAの状態（`complete`か欠けか）と`run_id`・S_A、使ったS_Aの最大、規則の結果（`big4`・`big2`・`none`）、時刻。以後の「大」の3本は、このファイルの結果だけで作る（決め直さない）。
  2. 走らせない計画のrunを、追記だけのファイル`$PROJECT/runs/exp03/figc/inputs/figc_not_run.jsonl`に、理由とともに1行ずつ書く（`next`が見つけたとき、ユーザーの`yes`で）：
     - `x1_over_kmax`：そのseedのS_A＞18,050。
     - `big_none`：「大」の決めが`none`（S_Aの最大＞9,025、または`complete`のAがない）。
     - `a_diverged`：そのseedのAが発散（相手すべて）。
     - `a_failed_twice`：そのseedのAが基盤の理由で2回失敗（相手すべて）。
     - `removed_budget`：D4で外したrun（`figc_removed.jsonl`の行を指す）。
     - `partner_failed_twice`：相手が基盤の理由で2回失敗（D9）。
  3. 計画したrunは、どれも次のどれかで終わる：ledgerが`complete`・`diverged`（終わった）、`figc_not_run.jsonl`にある（走らせない）、走らせ直しの後も`failed`（D9）。状態の道具（spec 16-3）とは別に、投入の道具の`plan-status`が、計画したrunごとにこのどれに当たるか、まだのものは何を待っているかを出す。全部がどれかに当たったときに「計画したrunはすべて終わった」（14節・10節の開く門）と出す。
- 理由：
  1. 「大」の決めをファイルに1回だけ残せば、後から決め直していないことを示せ、3本が同じbatchになる（4節）。
  2. 走らせないrunの理由を残せば、16-5の表（「計画のうち走らせなかったrun」、9節の欠け）をそのまま作れる。
  3. 開く門（計画したrunがすべて終わった）を、道具が規則で判定できる（日時ではなく出来事。CLAUDE.md 4.6）。
- ほかの案：(b) 走らせないrunを記録せず、16-5で規則から作り直す（記録が残らず、作り直しの誤りを防げない）。

### D9：走らせ直しの扱い（回数の確かめ、`retry_reason`、止めと止めを解く記録）【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:28 EST（推薦を承諾）。
- 決まっていること：
  1. todo14.md 9節：基盤の理由の失敗は、同じ設定・同じseedで1回だけ走らせ直す。こちらの設定が原因のときは実装の誤りと同じ扱い（直して、値を見ずに走らせ直し、1回の数に入れない）。実装の誤りなら、影響するrunを値によらずすべて走らせ直す。失敗したrunの記録は消さず、印をつけて残す。値を見てrunを走らせ直さない（12節）。
  2. spec 16-3：jobファイルの`rerun`・`retry_of`・`retry_reason`（`infrastructure`か`our_setting`）、`unit`の`-r<n>`。`run-mark`で`failure_class`（`failed`・`stopped_cap`のときだけ）と`invalid`の印。`short_check_mismatch`は自動で走らせ直さない（5-4）。
  3. 16-4 D4：走らせ直しは、出すたびの確かめでは「このjob」として数え、走らせ直しの予備（いちばん大きいjob 1本）はそのまま残す。D7：`ramp`の走らせ直しは同じ計画のファイルを使う。D8：`a_failed_twice`・`partner_failed_twice`。
- 案：
  1. 走らせ直しの候補：計画したrun（cond・水準・seed・ずらし）の最新の試み（`rerun`がいちばん大きいjob）が、(a) `failed`か`stopped_cap`で`failure_class`の印がある、または (b) `invalid: true`の印がある（状態によらない。実装の誤りで、値によらず走らせ直すとき）、のどちらかのときだけ、`next`が走らせ直しの候補に出す。印のない`complete`・`diverged`は走らせ直さない。
  2. `retry_reason`はledgerの印から道具が決める（ユーザーは選ばない）：(b)なら`our_setting`、(a)なら`failure_class`の値。
  3. 番号とつながり：`$PROJECT/runs/exp03/figc/jobs/`のjobファイルをすべて読み、同じ計画のrunの試みを並べる。新しい`rerun`＝最新＋1、`retry_of`＝最新の試みの`run_id`。番号の飛び、同じ番号のjobファイルが2つ、`retry_of`のつながりの切れ、最新の試みにledgerがない、のどれかがあれば止まる。
  4. 回数：`failure_class`が`infrastructure`で`invalid`でない試みの数を数える。1なら`infrastructure`の走らせ直しを出せる。2なら出さず、「基盤の理由で2回失敗」とし、Aならそのseedの相手すべてに`a_failed_twice`、相手ならそのrunに`partner_failed_twice`の行を、`yes`で`figc_not_run.jsonl`に書く（2つの試みの`run_id`を書く）。`our_setting`は数えない。
  5. `our_setting`の走らせ直しでは、何を直したか（`--fix-note`、短い文、lossの値を書かない）と、直した後の`commit`を投入の記録（D10）に書く。前の試みと同じ`commit`なら、そう画面に出す（直しがリポジトリの外のこともあるので止めない）。
  6. 中身：走らせ直しのjobファイルの`run`は、前の試みの`run`とすべての欄で同じであること（道具が作り直して照らし、違えば止まる）。`time`は今の式で計算し直し、前と違えば両方を画面に出す。
  7. 切り分け待ち：最新の試みが`failed`・`stopped_cap`で、`failure_class`も`invalid`もないrunは「切り分け待ち」とし、走らせ直しの候補に出さない（ほかのrunは出せる）。
  8. condの止め（CLAUDE.md 8節のすぐ止める条件。範囲はspec 16-3の5-4と同じくcond）：あるcondのrunが`diverged`、または`failure_reason`が`short_check_mismatch`・`mismatch`・`steps_differ`・`record_mismatch`になったら、道具はそのcond（両方の水準）の新しい投入を出さない。止めを解くのは、ユーザーが原因の切り分けの結果を`release`で書いたときだけ。
  9. `release --run-id R --finding F --note TEXT [--fix-commit C]`：追記だけのファイル`$PROJECT/runs/exp03/figc/inputs/figc_holds.jsonl`に、`yes`の後で1行書く（時刻、`run_id`、止めた理由、`finding`、`note`、`fix_commit`）。`finding`は次のどれか：
     - `diverged`のとき：`genuine_divergence`（学習そのものの発散。Aならそのseedの相手に`a_diverged`を書く。相手なら結果に残し、走らせ直さない）か`implementation_error`。
     - ほかの4つのとき：`implementation_error`か`infrastructure`（ユーザーがそのrunに`run-mark --failure-class infrastructure`を付けてから）。
     - `implementation_error`のとき：`--fix-commit`を要る。影響するrunはユーザーが決め、`run-mark --invalid`を付ける（道具は決めない）。付けたrunは1の(b)で走らせ直しの候補になる。
- 理由：
  1. 走らせ直しの理由をledgerの印だけから決めれば、jobファイルと記録が食い違わない。
  2. 印のない`complete`・`diverged`を走らせ直さないので、値を見て走らせ直すこと（CLAUDE.md 8節・todo14.md 12節）を道具が防ぐ。
  3. 止めを解いた記録が残るので、すぐ止める条件（protocol 13.3）をなぜ解いたかを後から示せる。止めは出来事（切り分けの結果を書いたこと）で解け、日時では解けない（CLAUDE.md 4.6）。
- ほかの案：
  - (b) `submit`のときにユーザーが`retry_reason`を選ぶ：ledgerの印と食い違いうる。
  - (c) condの止めを道具に入れず、ユーザーの注意に任せる：止める条件を見落としたまま次を出しうる。

### D10：投入の記録（追記だけのファイル）と、ユーザーの`yes`【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:30 EST（推薦を承認）。
- 決まっていること：D1（`sbatch`を呼ぶのは`todo14_anvil_submit.sh`だけ、`DRY_RUN=1`）、D4の6（2つの確かめを投入の記録に書く）、D5の3（一覧ごとに`yes`1回、1本ずつ確かめて出し、落ちたらそこで止まる）、D9の5（`our_setting`の`fix_note`と直した後のcommit）。spec 16-3：jobのscriptは`experiments/exp03_track3_baseline/todo14_anvil_run.sbatch`、`--export=ALL,FIGC_JOB_FILE,FIGC_JOB_SHA256,SUBMIT_COMMIT`、`job-check`、jobのscriptの`DRY_RUN=1`（11節の9）。
- 確かめた事実【確認：spec 11-4c 7節】：段階3は`$PROJECT/runs/exp03/s3_submissions.jsonl`に`submitted`・`deferred`・`refused`・`cancelled`・`recovered`の行を足し、`sbatch --comment="<HEAD> s3 <NN>"`とjobファイルのSHA-256から記録を作り直せるようにし、Slurmに記録にないjobがあれば拒み、`yes`は標準入力（`echo yes |`でも可）、答えの後にqueueなどを読み直して変わっていれば止めた。
- 案：
  1. 記録のファイル：`$PROJECT/runs/exp03/figc/inputs/figc_submissions.jsonl`（追記だけ、開いてよい。loss・計画の値・計画のSHA-256・θを書かない。`dumps_guarded`で書く）。どの行も`schema` `figc-submission/1`、`kind`、時刻（UTCとEST）、HEAD、投入の道具のSHA-256、`list_id`（その`submit`の走らせ方ごとのUTC時刻）を持つ。
  2. 行の種類：
     - `listed`：`submit`を走らせるたびに1行（`DRY_RUN`以外）。出した一覧のunit、一覧に出なかった計画のrunと理由（切り分け待ち・condの止め・Aが未完など）、答え（`yes`かそれ以外）。答えによらず書く。
     - `submitted`：jobを1本出すたび。unit、job名、job id、jobファイルのpathとSHA-256、`rerun`・`retry_of`・`retry_reason`、`our_setting`なら`fix_note`と直した後のcommit、`--time`、D4の2つの確かめの各項・合計・判定、`sbatch`の引数。
     - `stopped`：一覧の途中で止まったとき。止まったunit、理由コード（`budget_r`〔D4の確かめ1〕・`budget_b0`〔確かめ2〕・`job_check`・`sbatch_failed`・`changed`〔4〕）、出さなかった残りのunit。
     - `cancelled`：`--record-cancel <jobid>`（ユーザーが`scancel`したjob）。
     - `recovered`：`--record-recover <jobid>`。Slurmに`exp03-todo14-`で始まるjobがあるのに記録にないとき、そのjobの`--comment`（`<HEAD> figc <unit>`）とjobファイル（SHA-256を照らす）から`submitted`の行を作り直す。jobファイルがなければ作らずに止まる。
     - `orphan`：`--record-orphan <unit>`。jobファイルがあるのに`submitted`・`recovered`の行がなく、そのjob名のjobがSlurm（squeueと、`figc_stage.json`の時刻から後のsacct）にもないとき、`yes`の後でjobファイルを`$PROJECT/runs/exp03/figc/jobs_unused/<unit>_<UTC>.json`へ移し（消さない）、この行を書く。同じunitを出し直せるようにするため。
  3. 出す前に止める（`DRY_RUN`でも）：Slurmに記録にない`exp03-todo14-`のjobがある、記録の行がないjobファイル（2の`orphan`の状態）がある、記録の行が読めない・`schema`が違う。
  4. `yes`：出す前に、HEAD、`figc_stage.json`の段・R・B0、一覧（unitごとに、job名、cond・水準・seed・ずらし、走らせ直しなら番号と理由、見てよい値〔batch・S_A・b̄_int・t0・k〕、`--time`、上限のGPU時間）、一覧を全部出したときのD4の2つの確かめ、一覧に出なかったrunと理由を出す。答えは標準入力で`yes`と打つ（`echo yes |`でも答えられる。引数の`--yes`は作らない）。答えの後に、squeue・ledger・一覧を読み直し、答えの前と違えば何も出さずに止まる（`stopped`の`changed`）。ほかの`yes`（`figc_stage.json`・`figc_removed.jsonl`・`figc_not_run.jsonl`・`figc_holds.jsonl`・`figc_big_mu<level>.json`）も同じ形。
  5. 1本ごとの順：(1) D4の確かめ（落ちればjobファイルを書かずに止まる）、(2) jobファイルを新しいファイルとして書く（`O_EXCL`）、(3) `job-check`（`--job-name`・`--limit-s`つき）、(4) `sbatch --job-name=exp03-todo14-<unit> --time=<limit> --comment="<HEAD> figc <unit>" --export=ALL,FIGC_JOB_FILE=…,FIGC_JOB_SHA256=…,SUBMIT_COMMIT=<HEAD> experiments/exp03_track3_baseline/todo14_anvil_run.sbatch`、(5) job idを読んで`submitted`を書く。(3)か(4)で落ちたら`stopped`を書き、jobファイルは残す（次の走らせ方で3に当たり、Slurmを確かめてから`orphan`で移す）。
  6. `DRY_RUN=1`：3と4の表示まで行い、`yes`を求めない。jobファイルを一時フォルダ（`mktemp -d`）に書いて`job-check`を通し、最初のjobについて`todo14_anvil_run.sbatch`を`DRY_RUN=1`で走らせ（spec 16-3の11節の9）、`sbatch`のコマンドを出す。記録・`jobs/`・`jobs_unused/`には何も書かない。一時フォルダは最後に消す。
- 理由：
  1. 段階3の`s3_submissions.jsonl`と同じ形なので、後の読み方（16-5の照らし合わせ）も同じ形にできる。
  2. `listed`を答えによらず書くので、何を出す候補として見て、どう答えたかが残る。`stopped`があれば、一覧のどこで、なぜ止まったかが分かる。
  3. `--comment`とjobファイルのSHA-256があれば、記録の書き損じがあってもjobから記録を作り直せる。使われなかったjobファイルは消さずに移すので、CLAUDE.md 3節（消さない）を守れる。
  4. 答えの後に読み直すので、一覧を見た後に状態が変わったまま出すことがない。
- ほかの案：
  - (b) `submitted`の行だけを書く：単純だが、止まった理由・答え・書き損じの戻し方が残らない。
  - (c) jobファイルを投入の記録として使う（別のファイルを作らない）：jobファイルは`sbatch`の前に書くのでjob idを持てず、書き換えが要る。

### D11：Anvilでの手順（clone、使えることの確かめ、入力、段、`DRY_RUN`、最初の投入）【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:36 EST（推薦を承認。段1の条件の直し〔`idle`・`mix`・`alloc`のどれか〕を含む）。
- 決まっていること：CLAUDE.md 10節（Figure CはAnvilの`~/soap-cbs-figc`〔別のclone、pullだけ〕から走らせ、Figure Cのjobが走る・待つ間はpullしない）。Terminal 3＝Anvil（`claude/14-5_decisions_2026-11-09.md`の決め3）。spec 16-3：Anvilでの`DRY_RUN`は16-4の道具ができた後、最初の投入の前（16-4が決める）。D2（`s3_out_summary.json`の写しと`inputs`）、D3（`stage`）、D5（出す順）、D10（`DRY_RUN=1`、記録）。
- 確かめた事実：
  - 【確認：`claude/anvil_env_2026-11-07.md`】入り方は`ssh -i ~/.ssh/id_ed25519_anvil x-ihasegawa@anvil.rcac.purdue.edu`。GitHubは読むだけのdeploy key（Host `github-soapcbs`、pullのたびにpassphrase）。`$PROJECT`＝`/anvil/projects/x-cis261753`、projectsの上限は5 TB・100万ファイル。account `cis261753-ai`、partition `ai`、GPU 1枚1時間で1 SU、1 job 48時間、1人12枚。Macの`scp`はリモートのpathの`~`を展開しない。
  - 【確認：`claude/streamM_spec11-4d_decisions_2026-11-19.md`】11/19の`scontrol`では、予約`Dec04Outage`は12/04 16:00〜12/11 16:00 EST（全node・login）。アカウント全体で年齢を積めるのは4本（MaxJobsAccruePA）【推論：sprioから】。
  - 【確認：RCACの知らせ https://www.rcac.purdue.edu/news/7958 、取得 2026-12-05 16:20 UTC】12/4〜12/6のAnvilの停止は取り消され、Anvilは動き続ける。新しい日はまだ知らされていない。Slurmの予約`Dec04Outage`が消えたかは【未確認】。
  - 【確認：ユーザーのTerminal 3の出力、2026-12-06 18:35:30 EST、login07】`scontrol show reservation Dec04Outage`は`Reservation Dec04Outage not found`。`sinfo -p ai`はpartition `up`、`mix-` 14台（h001〜006・008〜010・013〜016・020）、`alloc` 3台（h007・011・019）、`drng` 2台（h000・018）、`drain` 1台（h012）、`drain$` 1台（h017）、`idle`なし。Slurmの記号では、`-`はbackfillがより優先度の高いjobのために予定したnode、`$`は保守の予約に入っているnode（https://slurm.schedmd.com/sinfo.html）。
- 案（各段は、前の段が通ったら次へ進む。日時の門は置かない。CLAUDE.md 4.6）：
  0. 前提：16-3と16-4がmainにmergeされ、pushされている（手順4の後）。
  1. Anvilが使えることの確かめ（Terminal 3）：`scontrol show reservation`にpartition `ai`のnode（h000〜h020）を含む今の予約がない、`sinfo -p ai`でpartitionが`up`で、`idle`・`mix`・`alloc`のどれかのnodeがある（AIのnodeが動いている。混み具合は問わない）、`squeue -u $USER`に走る・待つjobがない（D3の案2＝0の前提）、`myquota`のprojectsのファイル数が80%未満。
  2. clone（Terminal 3）：`git clone git@github-soapcbs:IsseiHasegawa/soap-cbs.git ~/soap-cbs-figc`。HEADが16-4のmergeのcommit、`git status --porcelain`が空、`sha256sum -c third_party/modded_nanogpt/SHA256SUMS`がすべてOK。jobのscriptの`--output`の置き場所（16-3の実装で確かめる）を作る。直しが要るのにFigure Cのjobが走る・待つときは、pullせずに止めて諮る（jobが終わるのを待つ、待つjobを取り消す、新しいcloneの規則を改めで決める、のどれか）。
  3. 入力（D2）：Anvilで`$PROJECT/runs/exp03/figc/inputs`を作る（`figc/`は700）。Mac（Terminal 1）から`~/s3_tstar/20261201T170011Z/out/summary.json`を`/anvil/projects/x-cis261753/runs/exp03/figc/inputs/s3_out_summary.json`へ`scp`（絶対path）。Anvilで600にし、SHA-256が`15d68711…c245`であることを確かめる。`inputs`を走らせ、`yes`で`figc_inputs.json`を書く。
  4. 段（D3）：`mybalance`の出力を`$PROJECT/runs/exp03/figc/inputs/mybalance_<UTC>.txt`に保存し、`stage`を走らせ、`yes`で`figc_stage.json`を書く。画面の段・R・B0をチャットに貼る。
  5. `DRY_RUN`（D10）：`~/soap-cbs-figc`の根で`DRY_RUN=1 bash experiments/exp03_track3_baseline/todo14_anvil_submit.sh submit`。出力をすべてチャットに貼り、チャットのClaudeが照らす（拒む確かめに当たらない、一覧の順がD5どおり、`job-check`とjobのscriptの`DRY_RUN`が通る、`sbatch`の引数〔partition・account・`--time`・job名・`--comment`・`--export`〕）。照らしが通ったら次へ。
  6. 最初の投入：`submit --limit 4`（一覧の最初の4本だけを出す。残りは`listed`の行に理由`limit`で書く。この選択肢を足す）。最初の4本は、D5の順で、水準0.929のseed 211・307・419と、水準0.975のseed 211のA。
  7. 残りのA：最初に始まったjobの短い確かめが`pass`で、本番が始まった（状態の道具で`phase production`）ら、`submit`で残りのAを出す。最初に終わったjobで、job dirのファイルの数（`find <job dir> | wc -l`）と、経過時間をe_runと比べた値を記録する。ファイルの数から見て100万の上限に届きうるなら、止めて諮る。
  8. 相手：D5のとおり、Aが`complete`になるたびに、状態の道具→`next`→`submit`。
  9. 記録：その日のnotebookに、cloneのHEAD、`s3_out_summary.json`・`figc_inputs.json`・`figc_stage.json`・`mybalance`の保存のpathとSHA-256、`DRY_RUN`の照らしの結果、最初の4本のjob idを書く。段階3の値・Tは書かない。
- 理由：
  1. Figure Cの起動の道具は、AnvilのGPUではまだ走っていない（16-2の確かめはDeltaAIのGH200）。Anvilだけの問題が短い確かめで出ても、影響は4本で止まる。
  2. 年齢を積めるのが4本なら【推論】、最初に4本より多く出しても早くは始まらない。1本だけにすると、その1本の待ちのあいだ何も進まない。
  3. 各段の門は出来事（前の段の出力を照らした）なので、日時に左右されない。
  4. job dirのファイルの数を最初に測れば、100万ファイルの上限に途中で当たる前に分かる。
- ほかの案：
  - (b) 始めからAをすべて出す：待ちは最短だが、Anvilだけの問題があれば最大18本の短い確かめが落ち、記録と止めの手当てが増える。
  - (c) 最初は1本だけ：最も安全だが、待ちが長いと全体が遅れ、年齢を積む枠の4本を使い切れない。

### D12：テストと受け入れの条件【決定】
- 決めた人と時刻：ユーザー、2026-12-06 18:39 EST（推薦を承認）。
- 決まっていること：D1（`tests/test_figc_submit.py`、CPU）。spec 16-3の12節・13節の形（作り物のファイルと偽のコマンド、目印の値、`git diff --stat main`、節ごとの実装の場所の表、pushは枝まで）。D11の5（Anvilでの`DRY_RUN`をチャットで照らすのが、本物の環境での受け入れ）。
- 案：
  1. CPUのテスト（`tests/test_figc_submit.py`。GPUを使わない。偽のコマンド〔`sbatch`・`squeue`・`sacct`・`scontrol`・`mybalance`・`git`〕は`tests/test_figc_dcheck.py`と同じ作り方）：
     1. 入力（D2）：正式な記録とSHA-256が違えば止まる。`adapt_up_mu<ℓ>`の`state`・`ln_T_star`だけを読み、Tが手で計算した例（作り物の値）と同じ。段階3のAの計画の食い違い（計画のファイルのSHA-256と`s3_plan_ref.json`）で止まる。`lr_mult`＝`MULT_OF`。`figc_inputs.json`は`yes`の後だけ、上書きしない。
     2. 段（D3）：最悪の上限（S_Aの範囲、seedごとに別、M2、x1のK_max）と段の選び方が、チャットのClaudeが別に計算した参考の値（作り物のT、specに書く）と同じ。`mybalance`の行の読み方（正しい行、形の崩れで止まる）、`--balance`の食い違いで止まる。
     3. 出すたびの確かめ（D4）：確かめ1が落ちれば止まって聞く（外さない）。確かめ2が落ちれば、事前登録の順で外す案を出し、`yes`で`figc_removed.jsonl`に書く。使った量はsacctのこのaccountのjobすべて（Figure C以外も）。`complete`のAは実際のS_A。
     4. `next`（D5）：場面ごとの一覧（何も終わっていない、主のAが1本終わった、x1の境〔18,050と18,051〕、「大」の境〔4,450・4,451・9,025・9,026、`complete`のAがない〕、足す・ずらしのseedの組、Aが発散・2回失敗したseed、出した・外した・走らせないrun）と、一覧の中の順。
     5. jobファイルの中身（D6）：8つのcondの欄。S_Aの出どころの食い違い（`complete`が2本、行の数、`tokens`）で止まる。再生の点の列と`replay_check`、ずらしのkと`start_shard_check`。どのcondも`job-check`を通る。
     6. t0（D7）：小さな作り物のTで、総当たりと二分探索の答えが同じ。差が同じときは少ない方、同じc*では最小のm、1つ前のmの確かめ。計画のファイルは新しいファイルだけ、走らせ直しでは同じファイル。
     7. 「大」と走らせないrun（D8）：「大」のファイルは1回だけ書き、決め直さない。`figc_not_run.jsonl`の各理由。`plan-status`の分け方と、計画したrunが1本でも分けられなければ「すべて終わった」と出さないこと。
     8. 走らせ直し（D9）：候補の(a)・(b)、印のない`complete`・`diverged`を出さない、`retry_reason`の決め方、つながりの誤り（番号の飛び、同じ番号、`retry_of`の切れ、ledgerがない）で止まる、基盤の回数（1なら出す、2なら出さずに行を書く）、`our_setting`は数えず`--fix-note`が要る、`run`の食い違いで止まる、condの止め（発散と4つの理由）、`release`の`finding`の許される組と`--fix-commit`、止めはそのcondだけ。
     9. 記録と`yes`（D10）：行の種類と欄、`listed`は答えによらず書く、`stopped`の理由コード、予算で落ちればjobファイルを書かない、`job-check`・`sbatch`で落ちたらjobファイルが残り、次は止まり、`--record-orphan`がSlurmを確かめてから移す（消さない）、`--record-recover`（`--comment`とSHA-256、jobファイルがなければ止まる）、記録にないSlurmのjobで止まる、`yes`は標準入力だけ（`--yes`はない）、答えの後に状態が変われば`changed`、`--limit`、`DRY_RUN`は記録・`jobs/`・`jobs_unused/`・計画のファイル・`inputs/`に何も書かず、jobのscriptの`DRY_RUN`を走らせる。
     10. 包み（`todo14_anvil_submit.sh`）：clusterが`anvil`でない、`$HOME/soap-cbs-figc`の根でない・cleanでない・HEADが`origin/main`にない、拒む環境変数がある、jobの出力の置き場所がない、で何も出さずに止まる。
     11. 閉じる：作り物の閉じるファイル・段階3の記録・計画のファイルに目印の値（lossに3.14159265と2.71828182、偽の計画のSHA-256、偽のθ）を入れ、画面・記録・jobファイル・`figc_inputs.json`のどこにも出ないこと。道具が開くファイルを集め（`open`と`Path.read_text`・`read_bytes`を包む）、開いてよいファイル（ledger、jobファイル、投入の道具の記録、Aの`s3_steps.jsonl`、正式な記録の`summary.json`）だけであること。
     12. 読み込み：投入の道具がtorchと`track3_sweep_common`を読み込まない（別のprocessで`sys.modules`を見る）。道具と包みに`wandb`の語がない。
     - 既存のテスト（`test_figc_launch.py`・`test_figc_dcheck.py`・`test_figc_ledger.py`・`test_muonh_s3.py`・`test_sweep37_adapt.py`・`test_sweep37.py`）がすべて通ること。
  2. 参考の値：specを書く前に、チャットのClaudeが投入の道具とは別に計算し（計算の記録を残す）、specに期待する値として書く。段の表（作り物のT 2つ）、t0（作り物の場面3つ）、`next`の一覧（場面2つ）。テストはこの値と照らす。
  3. 受け入れと報告（Claude Codeが報告し、チャットのClaudeが手順4で確かめる）：
     1. テストの出力（件数・通った数・所要時間）と、既存のテストの出力。
     2. `git diff --stat main`：変わったのがD1の新しいファイルとspecのファイルだけ。既存の道具（16-1〜16-3）のSHA-256が、16-3のmergeのcommitと同じ。
     3. specの節ごとの、実装の場所（関数名か行）の表。
     4. 実装のときに決めた細部の一覧（specが決めていないこと）。
     5. 枝のcommitの一覧。pushは枝まで。mainへのmergeは、手順4の後の別の依頼で行う。
  4. 本物の環境での受け入れ：D11の5（Anvilでの`DRY_RUN`の出力をチャットで照らす）が通るまで、最初の投入をしない。
- 理由：
  1. 16-3と同じ形なので、レビュー（手順4）の見方が同じになる。
  2. 予算・t0・`next`は、誤ると費用か判定に直接効く。別に計算した参考の値と照らせば、道具と同じ誤りをテストが見逃すことを防げる。
  3. lossとθの閉じ方は、目印の値と、開いたファイルの記録で機械的に確かめられる。
- ほかの案：(b) 参考の値を作らず、テストの期待値をClaude Codeが道具と同じ式から作る：作るのは速いが、式の誤りがそのまま期待値に入る。
