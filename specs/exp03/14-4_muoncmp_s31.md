# spec 14-4：TODO12 段階3-1（Dangらの設定でLRを確かめる）の設定の表、段階ごとのコードのSHA-256、世代、選び方、投入

- 作成：2026-11-05（チャットのClaude）。状態：下書き（独立レビュー1回〔`claude/14-4_review1_2026-11-05.md`〕の指摘を反映。D1・D3〜D6とV1〜V9は2026-11-05 10:12 ESTユーザー承認。目的に対する設計の独立チェック〔`claude/14-4_review2_design_2026-11-05.md`〕の後の改めE1〜E6は10:43 ESTユーザー承認）。
- 事前登録：`experiments/exp03_track3_baseline/todo/todo12.md`の「段階3-1」（このspecと同じcommitで入る）。
- 決めたこと：todo12.mdの段階3-1のU1〜U17（2026-11-05 01:27・01:36 EST、ユーザー）、D1・D3〜D6とV1〜V9（10:12 EST）、E1〜E6（10:43 EST）。段階1・2の決定（S1〜S10、P1〜P7、T1〜T18）。全体の計画：Claude Docs「MuonW・MuonH・Muonの比較実験計画書」（rev 103）。
- 前提：段階2は2026-11-05に両方の組が合格（`experiments/exp03_track3_baseline/results/todo12_s2_check.json`、SHA-256 `f92bf8673e9128e5d7e711615c2c062692757794229ba0381e361c30758eb669`、main `005ec12`）。
- このspecとtodo12.mdが食い違ったら、実装を止めてチャットで聞く（CLAUDE.md 1節）。
- 流れM・流れKの結果を開かない（14節）。

## 0. 目的と範囲
- 設定の表に、1/2×のMuonHの行（U3）と、Muon2の1×以外の中心のLR（U2）を足す。テストA2とB0の期待値をやり直す（3節）。
- 学習が読むコードのSHA-256の表を段階ごとに分ける。段階2の表は変えない（U13、4節）。段階2のテストを、段階2の表を置いた木で同じ結果になる形に直す（9節の2）。
- 3-1の世代と止めを条件ごとに数える（V4、6節）。
- 3-1の条件と点（4×のKは1,275、E2。MuonW・MuonHのβの大・小は4×も、E3。照合用の`dref`の2本、E2）、選び方、3-2・3-3のLRの表、E4の確かめが要るバッチ、E5の一覧、E1の切り替えの確かめを作る：`scripts/track3_cmp_s31.py`（5節・7節）。
- 3-1の74本と外側の点の投入：`experiments/exp03_track3_baseline/todo12_s31_submit.sh`（8節）。
- 学習の写し（`track3_cmp_w.py`、`track3_cmp_h.py`）、`track3_cmp_common.py`、共有の3つのファイルは変えない（2節）。
- 3-2・3-3の投入と判定は作らない。jobは投入しない（CLAUDE.md 2節）。commit・merge・pushはしない（13節）。

## 1. 前提とする事実【照合済、main `005ec12`（コードは`807b2e2`と同じ）、2026-11-05】
- `807b2e2`から`005ec12`までに変わったのは、README、todo12.md、`notebook/2026-11-05.md`と、段階2の結果のファイル（`results/todo12_s2_check.json`、`results/todo12_s2_curves.csv`、`results/todo12_s2_curves_outside.json`、`todo12_s2_curves.py`、2つの図）だけ。
- `scripts/track3_cmp_hparams.py`：
  - `TABLE_H`に`("dang", 262144)`がない（コメント「The 1/2x (262144) dang row is not here (proposal P6)」）。
  - `MUON2_BASE_LR = {("rec", 524288): 0.025, ("dang", 524288): 0.025}`。`resolve`は、muon2で`(setting, B)`が`MUON2_BASE_LR`になければ`SystemExit`。
  - `resolve`は`cfg.mu`で`muon_mu`を上書きし、`cfg.lr_mult`を行列の`muon_lr`に掛ける（補助のLRには掛けない）。
  - `RowH`・`HparamsW`の`ref_val_loss`はfloatの欄（型の注記だけで、値は確かめない）。
  - dangの行の`ref_steps`は、pair w・hとも131072で13000、524288で3250、2097152で813。pair wは262144で6500、1048576で1625。
  - `TABLE_W[("dang", 262144)]`（Dangらの256Kの設定）は、4つのLRが両隣の行の値の幾何平均と、`adam_beta2`が1−βの幾何平均と、表の桁で一致する【計算】。`muon_wd`と`cooldown_frac`は一致しない。
- `scripts/track3_cmp_ledger.py`：
  - `TRAIN_CODE_SHA256`（7つ、spec 14-3の1節の値）と比べるのは、`train-code-check`（引数なし、`todo12_train.sbatch` 158行が`|| fail`で呼ぶ）と`scripts/track3_cmp_s2_check.py` 194行だけ。`train_start_record`は`train_code_files(copy)`（`TRAIN_CODE_SHA256`の鍵と写しと`CODE`）のSHA-256を記録するだけで、比べない（1028〜1056行、666〜669行）。506〜507行のコメントは「段階3で表に行を足すときは、段階3のspecでこの値を改める」。
  - `train_start_record`は、どのrunにも`seed_role="repeat"`を書く（1033行）。
  - `train_generation`（R19の数え方）、`counted_invalid`、`train_blocked`は、無効のrunの世代を(stage, test, cmp_method)ごとに数える（914〜976行）。
  - `invalidate`は、学習のledgerについて、同じstage・testのjob名（`exp03-todo12-s<stage>-<test>`）が`squeue -u $USER -h -o %j`にあれば拒む（445〜500行）。
  - `train_env`は`CMP_MU`と`CMP_LR_MULT`を`repr(float)`で渡し、`lr_mult`が1.0なら`CMP_LR_MULT`を渡さない。`TEST_NAME`は英小文字と数字の1〜7文字。`train_run_id`は64文字を超えると止まる。
  - `step_k_state`、`log_state`、`invalid_marks`、`epoch_of`、`started_after`、`train_list`がある。
- `experiments/exp03_track3_baseline/todo12_train.sbatch`：作業ツリーが`$HOME/soap-cbs-muoncmp`でなければ止まる（50〜53行）。`T12_STAGE=3`と、`CMP_MU`・`CMP_LR_MULT`・`T12_SAVE_STEPS`を受け付ける。158行で`train-code-check`を引数なしで呼ぶ。
- `experiments/exp03_track3_baseline/todo12_s2_submit.sh`：段階2の投入。このspecの投入のスクリプトの手本にする（変えない）。
- `scripts/track3_cmp_s2_check.py`の出力の`pairs`：`{"w": {"method": "muonw", "j1": …, "j3": …, "to_stage3": <bool>}, "h": {…}}`（414〜416行）。
- `tests/test_cmp_s1.py`：A2の`H_EXPECTED`と`MUON2_BASE_LR`の期待値（275行）、`assert ("dang", 262144) not in H.TABLE_H`（276行）、B0の条件の数66（1757行。表から数えた`n`とも比べる）。
- `tests/test_cmp_s2.py`：`SEC1`（hparamsを含む7つ、段階2の値）、`test_sec1_files_keep_their_sha256`（58〜60行、ディスクのSHA-256と比べる）、`test_train_code_sha256_is_sec1`（63〜65行、`CL.train_code_check()`を引数なしで呼ぶ）、`KEPT`（68〜72行、`tuple(SEC1)`と`tests/test_cmp_s1.py`を含み、`git status --porcelain`が空であることを求める）、514行（train-startの`code_sha256`をSEC1と比べる）、`Tree`（1066行〜、今のファイルを写す）、`test_sbatch_refusals`（1240〜1262行、段階3の入力の拒否と、muon2・dang・131072の"muon2 has no base lr"を含む）。
- todo12.mdの段階2の「結果の使い道」（`005ec12`）は「`TRAIN_CODE_SHA256`の`track3_cmp_hparams.py`の値は段階3のspecで改める」と書いている。このspecは改めずに段階3の表を別に持つ（4節。事前登録の「計画書と前の決まりとの違い」に書く）。

## 2. 変えてはいけないもの【決定】
- 学習が読むもののうち表を除く6つ：`scripts/track3_cmp_w.py`、`scripts/track3_cmp_h.py`、`scripts/track3_cmp_common.py`、`scripts/track3_sweep_common.py`、`scripts/track3_cbs_probe.py`、`scripts/track3_cbs_estimators.py`（SHA-256はspec 14-3の1節のまま）。
- spec 14-1・14-3の2節の一覧のうち、3・4・6節で変えるもの以外。特に`todo12_s1_check.sbatch`、`todo12_s1_submit.sh`、`scripts/track3_cmp_s1_check.py`、`todo12_s2_submit.sh`、`scripts/track3_cmp_s2_check.py`、`scripts/track3_cmp_run_check.py`、`scripts/upload_track3_cmp_wandb.py`、`todo12_s2_curves.py`。
- `tests/test_cmp_s1.py`は3節に、`tests/test_cmp_s2.py`は9節の2に挙げる変更だけ。
- 段階2の動作：段階2のledger・判定・投入の結果が、このspecの前と同じであること（`TRAIN_CODE_SHA256`の値、段階2での`train_generation`・`train_blocked`・`invalidate`の動作）。
- 既存のledger・W&Bのrun・結果のファイル（段階1・2の`results/`）・log（CLAUDE.md 3節）。CLAUDE.md（spec 14-1のR2・R18）。

## 3. 設定の表に行を足す：`scripts/track3_cmp_hparams.py`（U2・U3）
- `TABLE_H`に足す行（値はこの桁のまま書く。ファイルの中で計算しない。LRは有効数字6桁、βは小数5桁）：
  `("dang", 262144): RowH(batch_tokens=262144, muon_lr=0.0127279, muon_mu=0.95, adam_lr_embed=0.424264, adam_lr_head=0.00441942, adam_lr_scalar=0.0141421, adam_beta1=0.83182, adam_beta2=0.98738, adam_eps=1e-10, adam_wd=0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0, ref_steps=6500, ref_val_loss=None)`
  - コメント：todo12.md 段階3-1のU3。両隣のdangの行（131072、524288）から。LR（行列と補助の3つ）は値の幾何平均、β1・β2は1−βの幾何平均、WD・cooldown・εは両隣で同じ値。pair wの262144の行（Dangらの256Kの設定）と同じ作り方。Dangらの表の値ではないので`ref_val_loss`はNone。`ref_steps`はpair wの262144と同じ6500。
- `MUON2_BASE_LR`に足す（小数7桁）：`("dang", 131072): 0.0125`、`("dang", 262144): 0.0176777`、`("dang", 1048576): 0.0353553`、`("dang", 2097152): 0.05`。
  - コメント：U2。0.025×（DangらのMuonHの行列のLRの1×に対する比）。比は1/4×で1/2、2×で√2（表の0.025456は0.018×√2の丸め）、4×で2、1/2×はU3の幾何平均で1/√2。√2は丸めずに計算し、小数7桁で書く。
- docstringとコメントの「1/2×の行はない（P6）」「他のバッチはない」を、この節の内容に改める。
- `ref_val_loss`がNoneでも、どのコード（写し、`track3_cmp_common.py`、run_check、ledger、upload、解析）も数として使わないことを確かめ、報告する。数として使う箇所があれば止めて聞く。
- `tests/test_cmp_s1.py`で変えるのは次だけ：
  - `H_EXPECTED`に上の行を足す。275行の`MUON2_BASE_LR`の期待値を新しい6つにする。276行の`not in`を、行があることの確かめに変える。
  - 1757行のB0の数66を72にする（理由：pair hの表の行が1つ増え、2手法×3つのKで6条件増える。表から数えた`n`との比較はそのまま）。
  - 足すテスト：上の行が、両隣の行からこの節の規則で計算し、上の桁に丸めた値と一致する。`MUON2_BASE_LR`の4つが、0.025×比を小数7桁に丸めた値と一致する。
- 段階1の結果（`results/todo12_s1_check_j50181561.json`、B0の66条件）は変えない（段階1のjobは前の表で走った）。

## 4. 段階ごとのコードのSHA-256（U13）と`seed_role`
- `scripts/track3_cmp_ledger.py`：
  - `TRAIN_CODE_SHA256`は変えない（段階2の表）。
  - `TRAIN_CODE_SHA256_S3`を足す：`scripts/track3_cmp_hparams.py`だけを3節の後のSHA-256にし、他の6つは同じ。
  - `TRAIN_CODE_BY_STAGE = {2: TRAIN_CODE_SHA256, 3: TRAIN_CODE_SHA256_S3}`。
  - `train_code_check(stage)`（引数は必須）と`train-code-check --stage <2|3>`（`--stage`は必須）。
  - `train_start_record`はSHA-256を比べない（今のまま。比べるのは`train-code-check`と、3-1では7節の選び方）。
  - `train_start_record`の`seed_role`：段階3で、testが5節の`is_s31_test`に当たるrun（条件のrunと照合用のrun）は`"development"`（U8：LRを選ぶrunとその照合、protocol 7.1）、他は今のまま`"repeat"`。
  - 506〜507行のコメントを「段階3の表は`TRAIN_CODE_SHA256_S3`（spec 14-4の4節）。段階2の表は、段階2の判定を同じ形で再現できるよう変えない」に改める。
- `experiments/exp03_track3_baseline/todo12_train.sbatch`：158行を`"${LEDGER[@]}" train-code-check --stage "$STAGE" || fail "<今の文>"`に変える（`|| fail`は残す）。他は変えない。
- `scripts/track3_cmp_s2_check.py`は変えない（段階2の表のまま）。
- 結果として、3節の後の木では`train-code-check --stage 2`が表のSHA-256の違いで落ち、段階2のrunはこの木では走らない（段階2はすべて終わり、両方の組が合格しているので影響はない）。報告に書く。

## 5. 3-1の条件と点：`scripts/track3_cmp_s31.py`（標準ライブラリだけ）
- 読み込むもの：`track3_cmp_ledger`（CL）、`track3_cmp_hparams`（H）。学習のコードは読み込まない。
- 定数：
  - `SETTING = "dang"`、`SEED = 0`（U8）、`RECORD = 1`、保存なし、`CAP_MIN = 150`、`TIME = "02:30:00"`、`STAGE = 3`。
  - `S31_TEST = re.compile(r"lr(95|975|929)(c|n1|p1|n2|p2)")`。3-1の条件のrunかどうかは、testがこれに`fullmatch`するかで決める（job名なら`exp03-todo12-s3-`の後ろ）。3-1のrun全体（条件のrunと照合用のrun）は、`S31_TEST`に当たるか、testが`dref`のもの（`is_s31_test`）。どちらの形も3-1専用（U17、レビューのS5）。ledgerの`seed_role`（4節）、世代と`invalidate`（6節）も、これと同じものを使う（`track3_cmp_ledger.py`に置き、`track3_cmp_s31.py`はそれを読み込む）。
  - `BETAS = {"95": None, "975": 0.975, "929": 0.929}`（`None`は表の0.95で、`CMP_MU`を渡さない）。
  - `BASE_BATCHES = (131072, 524288, 2097152)`、`BETA_BATCH = 524288`、`ALL_BATCHES = (131072, 262144, 524288, 1048576, 2097152)`。
  - K（E2）：`K_S31 = {131072: 13000, 524288: 3250, 2097152: 1275}`。131072と524288は表の`ref_steps`と同じであること（pair w・hとも）を確かめ、違えば止まる。2097152の1,275は、TODO8のMuonWの4×のK*（1,280）を25に丸めた値で、表の`ref_steps`（813）とは違う。
  - 照合用のrun（E2）：`DREF_TEST = "dref"`、手法はmuonwとmuonh、B＝2097152、K＝表の`ref_steps`（813。pair w・hで同じことを確かめる）、基準のβ（`CMP_MU`なし）、倍率1（`CMP_LR_MULT`なし）、seed 0、記録あり、保存なし。選び方に使わない。
  - 点と倍率（文字列で持ち、`float()`にして使う）：`MULT_R2 = {"n2": "0.5", "n1": "0.7071067811865476", "c": "1", "p1": "1.4142135623730951", "p2": "2"}`（muonw・muon1・muonh）、`MULT_2 = {"n2": "0.25", "n1": "0.5", "c": "1", "p1": "2", "p2": "4"}`（muon2）。`START = ("c", "n1", "p1")`。`n1`の外は`n2`、`p1`の外は`p2`。
  - `test_name(beta, point) = f"lr{beta}{point}"`（7文字以内）。
  - `THRESHOLD = Fraction(1, 500)`、`THRESHOLD_CONFIRMED = False`（V1）。
  - `DEADLINE = "2026-11-07T23:59:00-05:00"`（V6）。
  - `PAIR_METHODS = {"w": ("muonw", "muon1"), "h": ("muonh", "muon2")}`。
  - 中心：`center(method, B)`＝muonw・muon1は`TABLE_W[("dang", B)].muon_lr`、muonhは`TABLE_H[("dang", B)].muon_lr`、muon2は`MUON2_BASE_LR[("dang", B)]`。
- 条件：(method, B, beta)。基準のβ（`95`）は4手法とも`BASE_BATCHES`の3つ。`975`・`929`は4手法とも`BETA_BATCH`（524288）で、muonwとmuonhは2097152でも（E3）。組ごとに12条件、全部で24条件。条件の名前`<method>_B<B>_b<beta>`。
- 順（U16）：
  1. 基準のβのB＝524288：muonw、muonh、muon1、muon2。
  2. muonwの131072、muonwの2097152、muonhの131072、muonhの2097152（基準のβ）。その後に照合用のrun（muonw、muonhのdref）。
  3. muonwの975と929（B＝524288）、muonhの975と929（B＝524288）、muonwの975と929（B＝2097152）、muonhの975と929（B＝2097152）。
  4. muon1の131072、muon1の2097152、muon1の975、muon1の929（B＝524288）。
  5. muon2の同じ4条件。
  - 各条件の中は`c`、`n1`、`p1`。合わせて74本（条件の72本と照合用の2本）。`to_stage3`が偽の組の条件とrunは除く。
- サブコマンド（パスはどれも引数で取る）：
  - `plan-all --pairs <w|h|w,h>`：上の順の初めの3点と照合用のrunを、1行に1本（method、B、K、test、mu〔なければ`-`〕、lr_mult〔`train-env`に渡す文字列。中心と照合用は`-`〕）。
  - `check-s2 --verdict <path>`：段階2の判定のJSONを読み、`pairs.<p>.to_stage3`が真の組を出す。ファイルがgitで追跡され（`git ls-files --error-unmatch`）、作業ツリーとHEADで変更がない（`git diff --quiet HEAD -- <path>`）ことを確かめ、違えば止まる。ファイルのSHA-256も出す。`to_stage3`が真の組がなければ止まる。
  - `status --ledger-dir <d> --pairs <…>`：条件ごとの状態（7節の印、または`waiting`・`needs_ext`・`needs_rerun`）と選んだ点を出す。lossの値は出さない（V3）。止めた組があれば、その組の始まっていない3-1のjob（`squeue`のPENDING）のidと、ユーザーが走らせる`scancel`のコマンドを出す（D4。このスクリプトはjobを止めない）。`needs_rerun`の条件があれば、無効にするrunのjob idと、`invalidate`のコマンドの形を出す（D3）。
  - `plan-ext --ledger-dir <d> --pairs <…>`：`needs_ext`の条件のうち、その外側の点の数える点もqueueのjobもないものの外側の点を、`plan-all`と同じ形で出す。止めた組の条件は出さない。値は出さない。
  - `blocked --ledger-dir <d>`：投入しない条件と理由（6節の世代、止めた組）。1行に1つ。
  - `select --ledger-dir <d> --s2-verdict <path> --out <path>`：7節。
  - `switch-check --for <3-2|3-3> --to <commit>`（E1。jobを止めず、pullもしない）：(i)その波が要る条件（3-2：4手法の基準のβの524288。3-3：muonw・muonhの基準のβの3バッチ）の印と、すべて決まったか（`waiting`・`needs_ext`・`needs_rerun`でない）。(ii)始まっていない3-1のjob（PENDING。照合用を含む）のidと、ユーザーが走らせる`scancel`のコマンド。(iii)走っている3-1のjob（照合用を含む）。(iv)`git diff --quiet HEAD <commit> -- <3-1のjobと選び方が読むファイル>`（学習の7つ、`todo12_train.sbatch`、`track3_cmp_ledger.py`、`track3_cmp_run_check.py`、`upload_track3_cmp_wandb.py`、`track3_cmp_s31.py`、`todo12_s31_submit.sh`）。exit 0は(i)がすべて決まり、(ii)(iii)が空で、(iv)に差がないときだけ。`<commit>`は`git fetch`で取ってくる（fetchは作業ツリーとHEADを変えないので、jobがある間でもよい。pullはしない）。

## 6. 3-1の世代と止め（`scripts/track3_cmp_ledger.py`に足す、V4、レビューのN10）
- 新しい関数だけを足し、今の`counted_invalid`・`train_generation`・`train_blocked`は変えない（段階2の動作を変えないため）。
- `s31_condition(rec_or_tid)`：testが`S31_TEST`に当たるrunの条件(cmp_method, setting, batch_tokens, mu)。
- `s31_generation(ledger_dir, tid)`：その条件の3-1のrun（`S31_TEST`に当たるtestのものすべて）のうち、無効でstep Kに届いたか発散したrun（`invalid_marks`）の`invalidated_at`のいちばん遅いものより後に始まったrun（`started_after`）を、今の世代とする。そのようなrunがなければ全部。`invalidated_at`が読めなければ`LedgerError`。
- `train_precheck`：testが`S31_TEST`に当たるidentityでは、R19の数え方（同じ識別は世代の中で全部で3本まで）に`s31_generation`を使う。他のtest（照合用の`dref`を含む）は今のまま（`train_generation`。`dref`はバッチが1つなので、(stage, test, cmp_method)で数えて別の条件が混ざらない）。
- 3-1の条件ごとの止め（`track3_cmp_s31.py blocked`が出す）：その条件に、step Kに届いたか発散した無効のrunがあり、そのいちばん遅い`invalidated_at`より後に始まっていない有効なrunが残っている、または`invalidated_at`が読めない。
- `invalidate`：testが`S31_TEST`に当たるledgerは、同じ条件（手法、B、β）の3-1のjobがqueueにある間は拒む。queueは`squeue -u $USER -h -o "%j|%k"`で読み、job名が`exp03-todo12-s3-`の後ろで`S31_TEST`に当たり、`--comment`（8節）の手法・Bと、testのβが同じjobを同じ条件とする。queueが読めなければ拒む（何も書かない）。段階1・段階2のledgerでの動作は変えない。
- 完了したrunに無効の印を付けてよい場合（D3：実装か環境の誤り、使えない点がある条件の走らせ直し）はコードでは確かめない（`--reason`に書く）。事前登録の規則として守る。

## 7. 選び方とLRの表（`track3_cmp_s31.py`、U4・U9〜U12・D1・D3〜D5・V2・V3・V6・V8・V9）
- 3-1の条件のrun：`todo=todo12`、`stage=3`、testが`S31_TEST`に当たるledger。条件ごとに、6節の今の世代のrunだけを見る。照合用のrun（`dref`）は選び方に使わず、U14・E4だけに使う（数える条件と状態の決め方は条件のrunと同じ。Kは813）。
- 数える点（事前登録の「選び方」の1）：無効の印がなく、今の世代にあり、識別（`setting=dang`、`batch_tokens`、`train_steps`＝`K_S31[B]`、`seed`＝0、`mu`〔基準のβはnull、ほかは0.975・0.929〕、`lr_mult`＝点の倍率〔`float(文字列)`と`==`〕、`record_matrix`が真、`save_steps`が空）が点の定義どおりのrun。
  - 数える点の`cluster`が`bridges2`でないか、`code_sha256`の7つが`TRAIN_CODE_SHA256_S3`と一致しなければ、実装か環境の不整合として、選び方を出さずに止める（ユーザーに諮る）。
  - 同じ点の数える点のうち、step Kに届かず（`CL.step_k_state`）発散もしていない（ledgerの`diverged`が真でなく、`CL.log_state`でNaN・Infもない）runは、同じ点にjob idのより大きい数える点があれば外し、`excluded_runs`に「後のrunがある（走らせ直し・重複）」と書く。残りが2本以上あれば、状態によらずjob idのいちばん小さいrunを使い、他は`excluded_runs`に理由を書く（レビューのS1。2026-11-05 11:0x EST、Claude Codeの質問への答えとしてチャットで決めた）。
- 点の状態（使うrunについて）：
  - `usable`：status `complete`、`run_check_ok`が真、`code_in_log_matches`が真、`matrix_rows`＝K、`tree_changed`が真でない。値は`final_val_loss_text`の`Fraction`。
  - `diverged`：ledgerの`diverged`が真、またはTrack 3のlogの評価の行にNaN・Inf（`CL.log_state`）、かつ`tree_changed`が真でない。
  - `check_failed`：step Kの行が出た（`CL.step_k_state`）のに`run_check_ok`が偽。→ 組を止める（D4）。
  - `unusable`：step Kの行が出たのに、`usable`でも`check_failed`でもない（`tree_changed`、`code_in_log_matches`が偽、train-finishの失敗、出力の欠けなど）。発散したが`tree_changed`が真のものも含む。
  - `waiting`：その条件・点のjobがqueueにある（`--comment`で見分ける）。
  - `retryable`：step Kの行がなく、発散しておらず、jobがqueueになく、同じ識別のrunが世代の中で3本未満。
  - `exhausted`：step Kの行がなく、発散しておらず、jobがqueueになく、世代の中で3本に達した。
  - `absent`：数える点もqueueのjobもない。
  - step Kに届いたか、発散したかが読めない（logが読めないなど）とき：選び方を出さずに止める（ユーザーに諮る）。
- 規則（事前登録の「選び方」の5〜9、V2）：
  - 止めたの判定を先に行う：基準のβのmuonw・muonhの`c`が`diverged`、または、その組のどこかの点が`check_failed`。その組に`pair_stopped`の印を付け、その条件の印を`stopped`にする。
  - はじめの3点がすべて`usable`か`diverged`なら、5のとおり選ぶ（すべて`diverged`なら`unselectable`）。端を選んだら、外側の点の状態で7のとおり。
  - `unusable`がある条件は、締切の前は`needs_rerun`（D3）、締切の後は`incomplete`。`exhausted`がはじめの3点にある条件は`incomplete`（ユーザーに諮る）。外側の点が`exhausted`の条件は、締切の前でも`edge_not_extended`（端の点を使う）とし、`status`にその理由（同じ点が3本とも最後まで走らなかった）を出す（2026-11-05 11:0x EST、Claude Codeの質問への答え）。
  - それ以外で決まらない条件は、締切の前は`waiting`（はじめの3点）か`needs_ext`（外側の点が`retryable`・`absent`・`waiting`）。締切の後で、その条件のjobがqueueにないときは、事前登録の「選び方」の8の表（D1）で印を付ける（外側の点が`unusable`・`exhausted`・`retryable`・`absent`なら`edge_not_extended`）。
  - 印：`inside`、`edge`、`edge_not_extended`、`incomplete`、`stopped`、`unselectable`。途中の状態：`waiting`、`needs_ext`、`needs_rerun`。
  - 記録だけ（V8）：閾値なしでいちばん低かった点、中心がいちばん悪かったか。
- LRの表（事前登録の「3-2・3-3への移し方」）：組・手法・β・バッチ（`ALL_BATCHES`）ごとに、倍率m（`repr(float)`）、LR（中心×m）、中心、作り方（`tested`、`interpolated`〔基準のβの1/2×・2×、muonw・muonhのβの大・小の2×（1×と4×から、E3）〕、`from_beta`〔ほかの試していないβの大・小〕）、引き継いだ印（元にした条件のどれか1つでも`edge`・`edge_not_extended`なら、その印）。元にした条件のどれか1つでも`inside`・`edge`・`edge_not_extended`でなければ`null`と理由。組が`pair_stopped`なら、その組の値は出さない。
- Muon1のLR固定の曲線のバッチ：基準のβのmuon1で、mが1.0でないバッチ。
- E5の一覧：手法ごとに、βの大・小の524288の倍率が、基準のβの524288の倍率と違う条件。
- E4の確かめ：muonw・muonhの、131072（`lr95c`のrun）、524288（`lr95c`のrun）、2097152（`dref`のrun）について、使える点なら`Fraction(final_val_loss_text)`と表の`ref_val_loss`の差dで、d²÷2≧(1/250)²（\|d\|÷√2≧0.004）なら、その組のそのバッチを`dang_check_needed`とする。LRの表の、そのバッチの値と、そのバッチを元にした値（補間・移した値）に`needs_setting_check`の印を付ける（値は出す）。照合用のjobがqueueにある間は`waiting`（`complete`は偽）。runが使える点でなければ`dang_check_unavailable`と理由（2026-11-05 11:0x EST、Claude Codeの質問への答え：`complete`と`switch-check`は照合用のjobも数える）。`dang_check_needed`の一覧（組とバッチ）は、`complete`が偽の出力にも書く（値は書かない）。
- 記録だけ（U14）：基準のβのmuonw・muonhの`c`の値と、表の`ref_val_loss`、差（文字列）。各runの`step_seconds`、`gpu_memory_used_max_mib`、`elapsed_s`、`wandb_status`、`commit`、`cluster`。
- `select`の確かめ（V9、レビューのS3）：使うrunの`commit`のそれぞれについて、`git diff --quiet <commit> HEAD -- scripts/track3_cmp_s31.py`が真で、作業ツリーのそのファイルに変更がないこと（3-1のrunを出したときの閾値と規則で選ぶため）。違えば止まる。
- `select`の出力（JSON、上書きしない）：
  - 入力：ledgerのdir、使ったrunのrun_idとledgerのSHA-256、段階2の判定のJSONのパスとSHA-256、このスクリプトのcommitとSHA-256、`THRESHOLD`、`THRESHOLD_CONFIRMED`、`DEADLINE`、今の時刻。
  - `complete`：3-1のjob（job名が`exp03-todo12-s3-`の後ろで`is_s31_test`に当たる。照合用の`dref`を含む）がqueueになく、`waiting`・`needs_ext`・`needs_rerun`の条件がないときだけ真。
  - 条件ごと：点ごとの状態とrun_id、選んだ点・倍率・印・理由。照合用のrunの状態とrun_id。lossの値（点ごとの値、V8の値、U14の差）は`complete`が真のときだけ書く（V3）。
  - LRの表、Muon1のLR固定のバッチ、E5の一覧、E4の確かめ（`complete`が偽のときは、決まった条件だけから作れる値を出し、`partial`の印を付ける）。
  - 表示：条件ごとの印と選んだ倍率（値は出さない）。
- queueが読めなければ、`status`・`plan-ext`・`blocked`・`select`は止まる（何も書かない）。

## 8. 投入：`experiments/exp03_track3_baseline/todo12_s31_submit.sh`
- 使い方：`[DRY_RUN=1] bash experiments/exp03_track3_baseline/todo12_s31_submit.sh <all|ext|missing|retry <jobid>> --s2-verdict experiments/exp03_track3_baseline/results/todo12_s2_check.json`。リポジトリの根（`~/soap-cbs-muoncmp`）から走らせる。
- 段階2のスクリプトと同じ確かめ：クラスタ名（spec 14-3のR18）、shellの変数（R7）、作業ツリーが`$HOME/soap-cbs-muoncmp`できれい、`logs/`がある、このツリーから走っている・待っているjobが、TODO12の段階3の学習のjob（job名が`exp03-todo12-s3-`で始まる。E1の切り替えの後は3-2・3-3のjobも同じツリーから走る）で`--comment`の最初の語のcommitがHEADと同じもの以外にない。
- 足す確かめ：
  - `THRESHOLD_CONFIRMED`が真（偽なら拒む。`DRY_RUN=1`では拒むことを表示し、残りの表示は続ける。V1）。
  - `check-s2`（V5）。`to_stage3`が真の組だけを投入する。
  - `blocked`の条件と、止めた組の条件は投入しない。
  - `all`以外（`ext`、`missing`、`retry`）は、今が`DEADLINE`より後なら拒む（V6）。
- `all`：3-1の有効なledgerがあるか、3-1のjobがqueueにあれば拒む。`plan-all`の順に投入する（照合用の2本を含む74本）。
- `ext`：`plan-ext`の点をすべて投入する（選ばない。D5）。
- `missing`：`plan-all`の点（照合用のrunを含む）のうち、数える点がなく（D3で無効にした条件は、新しい世代として全点が対象になる）、queueに同じ条件・点のjobがなく、`blocked`にないものを投入する。外側の点は扱わない（`ext`で投入する）。
- `retry <jobid>`：そのjobの3-1のrunだけを、同じ設定で投入する（`train-precheck --retry-of-job`、6節の世代、`blocked`にない、組が止められていない）。
- 各job：`todo12_train.sbatch`、`--export=ALL,T12_STAGE=3,T12_TEST=<test>,CMP_METHOD=<method>,CMP_SETTING=dang,CMP_SEED=0,CMP_RECORD_MATRIX=1,T12_B=<B>,T12_K=<K>,CAP_MIN=150,SUBMIT_COMMIT=<HEAD>,RETRY_OF=<job or 空>`に、βの大・小は`CMP_MU`、中心以外は`CMP_LR_MULT`（どちらも`train-env`が出す文字列と同じ）。job名`exp03-todo12-s3-<test>`、`--time=02:30:00`、`--comment="<HEAD> <method> B<B> <test>"`。
- 投入の前に表示する：git status、HEAD、queue、3-1のledger（条件・点・状態・run_id、lossの値なし）、TODO12のjobのSU（sacct、2026-11-03以降、JobNameが`exp03-todo12-`で始まる行）、3-1のjobのこれまでの数と上限、今回の数と上限（1本5 SU）、3-1全体の上限540 SU（E6）に対する合計、3-1の実際の使用（sacctの3-1のjob名）と300 SUの見張り（超えそうなら警告し、U16の順の後ろから削る案を出してユーザーに諮ると表示する。D5）、`to_stage3`が真の組と判定のJSONのSHA-256、`THRESHOLD`とその確定の状態。そのあと`yes`を求める（`echo yes |`で答えられる）。
- `yes`の後：queue、ledger、`blocked`を読み直し、同じ条件・点のjobがqueueにあるもの、数える点があるもの（`retry`は`train-precheck --retry-of-job`がもう通らないもの）、`blocked`の条件のもの、止めた組のものは投入しない（段階2のR3・R20と同じ）。
- `DRY_RUN=1`：確かめとsbatchのコマンドを表示し、何も投入しない。
- REMINDERの表示：CLAUDE.md 4.4の比較、流れKの予定（案A）、`claude/mentor_messages.md`、3-1のjobがある間は`~/soap-cbs-muoncmp`でpullしない、3-2・3-3はE1の切り替え（`switch-check`がexit 0になってから）。

## 9. CPUのテスト（CPU、ネットワークなし、GPUなし）
1. `tests/test_cmp_s31.py`（新しく作る）：
   1. 表：3節の値。`resolve`が、pair hの262144（muonh・muon2）と、muon2の全dangのバッチで設定を返す。muon2の行列のLRが中心×倍率になる。
   2. コードのSHA-256：`TRAIN_CODE_SHA256`が段階2の値のまま。`TRAIN_CODE_SHA256_S3`は表だけが違い、今の表のSHA-256と一致。`train-code-check --stage 3`が通り、`--stage 2`が表の違いだけで落ち、`--stage`なしは拒む。`seed_role`が3-1のrunで`development`、他で`repeat`。
   3. 条件と点：24条件、74本（照合用の2本を含む）、`K_S31`（4×は1,275、照合用は813）、順（U16、E3の12本は順3）、test名（`S31_TEST`に当たり7文字以内）、8桁のjob idでrun_idが64文字以内、`train-env`の`CMP_MU`・`CMP_LR_MULT`の文字列、K。`S31_TEST`に当たらないtest（例：`lr`、`lr95`、`lr95c1`、`lrx`）を3-1と見なさない。
   4. 選び方（合成のledger）：中心のまま。1段下・上へ動く（差がちょうど0.002なら動かない）。同点（V2）。端→外側の点が要る→外側の点が選ばれる（端）・選ばれない（内側）・発散（内側）。基準のβのmuonw・muonhの中心の発散で`pair_stopped`（止めたが選べないより先）。ほかの条件の中心の発散で端→外側の点。3点の発散（選べない）。`check_failed`で`pair_stopped`。`unusable`で、締切の前は`needs_rerun`、後は`incomplete`。`exhausted`で`incomplete`。走らせ直しの途中（`waiting`）。重複（状態によらずjob idの小さい方）。走らせ直し（元のrunがstep Kに届かず発散もしていなければ、後のrunを使う。`retry_of`のない重複でも同じ）。クラスタ・コードのSHA-256の違いで止まる。`tree_changed`の発散は`unusable`。締切の後のD1の表の4つの行。queueに3-1のjobがあるときの`complete`が偽で値を書かない。`track3_cmp_s31.py`が使うrunのcommitから変わっていれば`select`が止まる。出力を上書きしない。step Kや発散が読めないときに止まる。
   5. 移し方：試した値、補間（muonw・muonhのβの大・小の2×は1×と4×から）、βから移す式（基準のβの1×の倍率が2回掛からない）、印の引き継ぎ（どれか1つでも）、出せない値とその理由、Muon1のLR固定のバッチ、E5の一覧。E4：差がちょうど0.004×√2の境目、`dang_check_needed`の印がそのバッチと、それを元にした値に付くこと、照合用のrunがないときの`dang_check_unavailable`。
   5a. `switch-check`：(i)〜(iv)のそれぞれが満たされないときにexitが0でないこと、PENDINGのjobを止めないこと、`scancel`のコマンドを出すこと。
   6. 世代：3-1の条件ごとの数え方（別のバッチ・別のβのrunを数えない）。段階2の`train_generation`・`train_blocked`の結果が変わらない。`invalidate`が、同じ条件の3-1のjobがqueueにある間は拒み、別の条件なら通し、queueが読めなければ拒む。段階2のledgerの`invalidate`が今までどおり。
   7. 投入のスクリプト：同じツリーの、HEADと同じcommitの3-2・3-3のjob（E1）を拒まないことと、違うcommitのjobを拒むこと。`DRY_RUN=1`の表示（74本の順、環境、`--comment`、`--time`、job名）。`THRESHOLD_CONFIRMED`が偽で拒む。`--s2-verdict`がない・追跡されていない・変更がある・`to_stage3`が偽の組。`ext`・`missing`・`retry`の締切。`ext`が`plan-ext`の点をすべて出す。`missing`の選び方（D3の新しい世代を含む）。`retry`。`yes`の後の読み直し。クラスタ名とshellの変数（段階2と同じ）。
   8. 表示：`status`・`plan-ext`・`complete`でない`select`が、lossの値を出さない（V3）。`status`が止めた組のPENDINGのjobと`scancel`のコマンドを出す。
2. `tests/test_cmp_s2.py`で変えてよいのは次だけ（レビューのM1。段階2の動作を確かめるテストは、段階2の表を置いた木で同じ結果になる）：
   1. `test_sec1_files_keep_their_sha256`：`scripts/track3_cmp_hparams.py`は`CL.TRAIN_CODE_SHA256_S3`の値と比べ、他の6つは今の`SEC1`と比べる。`SEC1`は段階2の値のまま。
   2. `test_train_code_sha256_is_sec1`：`CL.TRAIN_CODE_SHA256 == SEC1`はそのまま。`CL.train_code_check(3)`がすべてOK、`CL.train_code_check(2)`は`scripts/track3_cmp_hparams.py`だけが違う、に変える。
   3. `KEPT`：`scripts/track3_cmp_hparams.py`と`tests/test_cmp_s1.py`を、`git status`の確かめから外す（このspecで変えるため）。他はそのまま。
   4. `Tree`：段階2のrunを走らせるテストでは、`scripts/track3_cmp_hparams.py`に`git show 807b2e2:scripts/track3_cmp_hparams.py`の中身を置く（そのSHA-256が`SEC1`の値と一致することを確かめる）。段階3の入力を走らせるテストでは今のファイルを置く。他の写し方は変えない。514行の比べ方は変えない（段階2の木で通る）。
   5. `test_sbatch_refusals`：段階3の入力の場合は今の表の木で走らせる。muon2・dang・131072の"muon2 has no base lr"の場合は、今の表でも表にない組み合わせ（例：muon2・rec・131072、"(rec, 131072) is not in the table"）に置き換える。
   6. `test_train_start_fields`（514行の比べ方は変えない）：このテストは`Tree`を使わず、`CL.REPO`の下のファイルを読む。テストの中で、pytestの`monkeypatch`で`CL.REPO`を一時の木に差し替えてから`started`を呼ぶ。一時の木には、`train_start_record`が読むファイル（`TRAIN_CODE_SHA256`の7つ、写し、`CL.CODE`）を置き、`scripts/track3_cmp_hparams.py`だけは`git show 807b2e2:scripts/track3_cmp_hparams.py`の中身にする（そのSHA-256が`SEC1`の値と一致することを確かめる）。ほかは今のファイルの写し。同じ形のテスト（`Tree`を使わず、今の`track3_cmp_hparams.py`を読んで段階2の値と比べるもの）がほかにあれば、同じ直し方にし、報告に一覧を書く（2026-11-05 11:0x EST、Claude Codeの質問への答えとしてチャットで決めた）。
   - ほかのテストは変えず、全部が通る。
3. `tests/test_cmp_s1.py`は3節の変更だけ。
- 既存のテストすべて（`tests/`の全部）が通る。

## 10. 文書（このブランチに含める）
- `experiments/exp03_track3_baseline/todo/todo12.md`：作業ツリーの根に置いた`todo12_s31_section.md`の中身を、「段階2」の節の後、「## 改定の記録」の前に、変えずに入れる（誤りを見つけたら変えずに報告する）。冒頭の状態の行の末尾に「段階3-1の事前登録は2026-11-05 <時刻> ESTユーザー承認（「段階3-1」の節）。」を足す（時刻はチャットで伝える）。`todo12_s31_section.md`は入れた後に消す（commitしない）。段階1・2の節は変えない。
- `experiments/exp03_track3_baseline/README.md`：「名前」の節にTODO12の段階3-1の名前（U17）を足す。TODOの一覧の12の行に、段階3-1の事前登録へのリンクを足す。
- notebook：commitの日の`notebook/YYYY-MM-DD.md`に「TODO12 段階3-1: setup」の節（目的、変える変数、固定する条件、指標、選び方の要点、閾値とその確定、完成の条件、費用と上限、投入の前の確認のチェックボックス、todo12.mdへのリンク）。その日のファイルがあれば、節を足す（既存の節は変えない）。
- CLAUDE.md：変えない（spec 14-1のR2・R18）。

## 11. 報告（チャットに出す）
1. 変えたファイルの一覧（パスと行数の増減）。
2. `pytest`の出力の全文（既存のテストを含む全部）。
3. 2節のファイルのSHA-256が変わっていないこと。新しい`track3_cmp_hparams.py`のSHA-256（`TRAIN_CODE_SHA256_S3`の値）。
4. `git diff main`のうち、`track3_cmp_hparams.py`、`track3_cmp_ledger.py`、`todo12_train.sbatch`、`tests/test_cmp_s1.py`、`tests/test_cmp_s2.py`の全文。
5. `DRY_RUN=1`の表示（Macで出せる範囲。`squeue`・`sacct`・`scontrol`がなければその旨）。
6. `ref_val_loss`がNoneで困る箇所がないこと（3節）。
7. specと違う実装にした点、spec外で判断した点（なければ「なし」）。
8. CPUのテストでは確かめられないこと（Bridges-2の`squeue`の`%k`の形、`sacct`、時間など）。
9. `git status`と`git diff --stat main`。

## 12. 費用【推測】
- 実装はGPUを使わない。3-1のrunの費用はtodo12.mdの段階3-1の「費用」：74本で約99 GPU時間・約200 SU（1×は1本約2.1〜2.35 SU、1/4×は約2.5 SU、4×のK＝1,275は約3.5 SU、照合用は約2.4 SU）。外側の点を24本すべて走らせると、さらに約65 SU。上限は1 job 2.5時間（5 SU）、3-1全体で108 job、540 SU（E6）。

## 13. 作業の順序と受け入れ条件
1. Macの作業ツリー`~/Documents/soap-cbs-muoncmp`で、`git switch -c feat/14-4-muoncmp-s31 origin/main`（mainは`005ec12`）の後に`git branch --unset-upstream`。このspec（`specs/exp03/14-4_muoncmp_s31.md`）とtodo12.mdの段階3-1の節（根の`todo12_s31_section.md`）は、チャットのClaudeが作業ツリーに置く（commitされていない）。
2. 3→4→6→5→7→8→9→10の順に実装する。
3. 受け入れ条件：テストがすべて通る。2節のファイルが変わっていない。11節の報告。
4. commit・merge・pushはしない（チャットのレビューの後に、ユーザーが行う）。
5. Bridges-2の`~/soap-cbs-muoncmp`は`807b2e2`のまま。mergeの後、このツリーから走っている・待っているjobがないことを確かめてからpullする（投入の手順。このspecの作業には含まない）。

## 14. 開かないもの（流れM・流れKの結果）
- spec 14-1の16節と同じ。`scripts/track3_muonh_hparams.py`の値、`notebook/`の流れM・流れKの節、`todo/todo9.md`・`todo/todo10.md`の結果の節、流れM・流れKのledger・W&B・`logs/`・`results/`、claude.aiのプロジェクトの`claude/streamM_*`・`claude/streamK_*`・`claude/note_streamM_*`。
- `todo9_*`・`todo10_*`のjobのスクリプトは参考にしない（`todo12_s2_submit.sh`を手本にする）。

## 改定1（2026-11-05 13:03 EST、ユーザー承認、GPUのrunの前・結果を見る前）
- 経緯：実装の後のコードレビュー（経緯を渡さない独立レビュー1回、記録はclaude.aiのプロジェクトの`claude/14-4_review3_code_2026-11-05.md`。must-fixなし）の指摘を、チャットのClaudeがコードで照合し、ユーザーが推薦どおりに決めた。
- R1（D4・U9、止めた組）：止めた組の判定は、使うrunだけでなく、条件と`dref`の今の世代の数える点のrunすべて（重複として外したもの、後のrunがあるとして外したものを含む）を、使うrunと同じ規則で分類して行う。`check_failed`のrun、または基準のβのmuonw・muonhの`c`で`diverged`のrun（`tree_changed`が真のものは`diverged`にしない）が1本でもあれば、その組を止め、理由にそのrunの`run_id`を書く（lossの値は書かない）。jobがqueueにあるrunは分類しない（`waiting`のまま）。
- R2（D5・E6、300 SUの見張り）：sacctの3-1のjobの使用（終わったjobと、走っているjobの経過分）、queueの3-1のjobの残りの見込み（PENDINGは見込みの全額、PENDINGでないものは「見込み−sacctの経過」で0未満にしない）、今回の投入の見込みの和で比べ、3つの内訳と合計を出す。1本の見込みはKで決め（1/4×は2.5、1×は2.35、4×（K 1,275）は3.5、`dref`（K 813）は2.4 SU、ほかのKは上限の5 SU）、queueのjobのKはjob名のtestと`--comment`のBから決める。見込みで比べること（上限で比べない）は承認された。上限（108 job・540 SU）との比べは変えない。
- R3（V6、締切）：投入のスクリプトは、`yes`の答えの後に`consts`を読み直し、`all`でないときに`DEADLINE_PASSED`が`False`でなければ、何も投入せずに止まる（exit 1）。`plan-missing`・`plan-ext`・`plan-retry`も、締切の後は理由を出してexit 2で止まる（二重の守り。今の時刻を変える仕組みは本番のコードに足さず、時刻の差し替えはテストの中だけで行う）。締切の後は、`plan-missing`を通して`all`も拒む（U11）。8節は変えない。
- R4（E1の(3)、切り替えで確かめるファイル）：5節の`switch-check`の(iv)の一覧（`SWITCH_FILES`）を「3-1のjobと選び方が読むリポジトリのファイルすべて」とし、元の13のファイルに次の14を足して、27のファイルとする（一覧の範囲は2026-11-05 13:3x EST、Claude Codeの質問への答えとして決めた）。足すもの：jobと選び方が読み込むモジュール4つ、(a)`train-start`がSHA-256を記録する2つ（`train_code_files`と`code_digest`）、(b)`todo12_train.sbatch`が`sha256sum -c`で確かめる`SHA256SUMS`とそこに挙がる6つ、(c)`check-s2`と`select`が読む段階2の判定。関数の中の読み込み（`track3_sweep_ledger.py`の`tuned()`・`summary_values8()`、`track3_sweep_check.py`の`tuned_row()`）が3-1の道で呼ばれないことは、静的に確かめた。
  - 元の13：学習の7つ（`scripts/track3_cmp_w.py`、`scripts/track3_cmp_h.py`、`scripts/track3_cmp_common.py`、`scripts/track3_cmp_hparams.py`、`scripts/track3_sweep_common.py`、`scripts/track3_cbs_probe.py`、`scripts/track3_cbs_estimators.py`）、`experiments/exp03_track3_baseline/todo12_train.sbatch`、`scripts/track3_cmp_ledger.py`、`scripts/track3_cmp_run_check.py`、`scripts/upload_track3_cmp_wandb.py`、`scripts/track3_cmp_s31.py`、`experiments/exp03_track3_baseline/todo12_s31_submit.sh`。
  - 読み込むモジュール4つ：`scripts/track3_sweep_ledger.py`、`scripts/track3_ledger.py`、`scripts/track3_log.py`、`scripts/track3_sweep_check.py`。
  - (a)：`scripts/track3_probe.py`、`scripts/track3_probe_compare.py`。
  - (b)：`third_party/modded_nanogpt/SHA256SUMS`、`third_party/modded_nanogpt/track3_12_muonw.py`、`third_party/modded_nanogpt/track3_19_klsoap_h.py`、`third_party/modded_nanogpt/cached_fineweb10B.py`、`third_party/modded_nanogpt/LICENSE`、`third_party/modded_nanogpt/track3_36_muon.py`、`third_party/modded_nanogpt/track3_37_muonh.py`。
  - (c)：`experiments/exp03_track3_baseline/results/todo12_s2_check.json`。
  - テスト：新しいインタープリタで`track3_cmp_s31`・`track3_cmp_ledger`・`track3_cmp_run_check`・`upload_track3_cmp_wandb`を読み込んだ後の`sys.modules`のうちファイルがリポジトリの`scripts/`の下にあるもの、`train_code_files()`のkey（両方の写し）、`SHA256SUMS`とテストのときに読んだ`SHA256SUMS`に挙がるファイル、段階2の判定のパスが、すべて`SWITCH_FILES`に入っていることを確かめる。
- R5（D1、締切の後の外側の点）：今の実装（D1の表の4行目どおり、締切の後に外側の点が使えない条件は`edge_not_extended`）を正とする。「選び方」の9とD3の「締切の後は『未完了』」は、はじめの3点に使えない点がある条件に限る（D1の表の1行目）。コードは変えない（テストは`test_after_the_deadline_the_four_rows_of_d1`にある）。
- R6（7節、発散したかが読めないとき）：ledgerの`diverged`が真でなく、発散したかがTrack 3のlogから読めない（logが読めない、またはstep Kに届いたのにlogがない）runは、そのjobがqueueになければ、step Kに届いていても`S31Error`で止める（選び方を出さない、exit 2）。ledgerの`diverged`が真なら、今のまま`diverged`とする。
- R7（nit、発散した点の理由）：`diverged`の点で`run_check_ok`が偽なら、理由に`run_check_note`を足す。`track3_cmp_run_check.py`の理由（`check_saves`の理由を含む）と`train-finish`が足す注記に、lossの値が入らないことを確かめた（V3）。
- R8（D3・V4、走らせ直しが要る条件）：`needs_rerun`の条件の点は、`plan-missing`・`plan-ext`・`plan-retry`で出さず、notesに理由を書く（`plan-retry`は`S31Error`で止まる）。D3の手順でその条件のrunをすべて無効にした後は、新しい世代で`missing`がその条件の3点を出す。
- R9（記録）：次の判断が承認された。発散を`check_failed`より先に判定する。`run_check_ok`が空のrunは`unusable`にする。`dref`の記録の確認の失敗で組を止める。サブコマンド4つ（`plan-missing`、`plan-retry`、`ledgers`、`consts`）を足す。`switch-check`は`git fetch`をしない（READMEの段階3-1の行の近くに、`switch-check`の前に`git fetch origin`すること、commitがなければexit 2で止まることを書いた）。

## 改定2（2026-11-05 14:12 EST、ユーザー承認、GPUのrunの前・結果を見る前）
- R10（V1、閾値）：`THRESHOLD`を0.002（`Fraction(1, 500)`）で確定し、`THRESHOLD_CONFIRMED`を`True`にした（このcommitだけで）。理由と候補はtodo12.mdの改定5。
