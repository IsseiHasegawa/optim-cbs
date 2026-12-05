# spec 16-1（起動の道具とCPUのテスト）の決めること（2026-12-04、Figure Cのチャット）

- 状態：A1〜A8とB1〜B8はすべてユーザーが承認した（時刻は各項）。これを受けたspec 16-1（`specs/exp03/16-1_figc_launch.md`）は2026-12-04 21:55 ESTに承認。

- 位置づけ：TODO14（Figure C）の実装の最初のspec。事前登録 `experiments/exp03_track3_baseline/todo/todo14.md`（commit `1d6c1c2`）の20節の「起動の道具」と、CPUのテストの部分。
- 根拠のコード：main `b1025de`。写しのファイル（`scripts/track3_sweep37_adapt.py`・`track3_sweep37_tuned.py`・`track3_muonh_s3.py`・`track3_sweep_common.py`・`track3_sweep37_cbs.py`）は `8f5f0fa` から変わっていない（`git diff --stat`、チャットのClaudeが確かめた）。行番号はこのcommitのもの。
- ラベル：【決定】事前登録・決定の記録で決まっている、【提案】チャットのClaudeの案（ユーザーの承認待ち）、【確認】コードで確かめた事実、【推論】、【未確認】。
- このspecで扱わないもの：記録・状態の道具とAnvilのjob（16-3）、投入の道具（16-4）、DeltaAIの確かめのjobの中身と合否の許容（16-2）。ここでは、それらが使う起動の道具の機能だけを決める。

---

## A. 決まっていることの作り方（コードの行で確かめた）
- 確認：ユーザー、2026-12-04 14:15 EST（A1〜A8をまとめて確認済みとした。B2への答え「推薦通り」と一緒に受けた）。

| # | 何を | 差し替える点（コードの行） | 作り方 | 出どころ |
|---|---|---|---|---|
| A1 | 段階3の写しの評価の点 | `driver.eval_due(read, step)`（adapt 407行、s3 739〜744行） | 元の`eval_due`を毎回先に呼び（`TokenPoints`の状態を進めるため）、その結果と「`step % 125 == 0`」のどちらかが真なら評価する。元が偽で足した点が真のときも、`eval_steps`と評価の秒の記録を元と同じに扱う | 決定6-1、S3、R2-S6【決定】 |
| A2 | 段階2の写しの評価の点 | `sweep.eval_steps(B, K, I)`（tuned 367行、common 184〜186行） | 元の並びと{125j : 125j＜K}の和集合を、昇順の並びで返す | 決定6-1、S3【決定】 |
| A3 | 初期重みのハッシュ | `S3.ProbeDriver.__init__`（adapt 388行。初期化311〜329行とoptimizerの後）、`cbs.Hooks.__init__`（tuned 384行） | 元の`__init__`の後で、全parameterを名前の順に、名前・dtype・shape・バイト列からSHA-256を作り、開いてよいファイルに書く | 決定4-3、S2、R2-S6【決定】 |
| A4 | 学習の始めのshard（別のデータの順の組） | `S3.TokenLoader`（s3 510〜539行） | 最初の`next`で、`guard_train_files(self.files[k:])`を回す。`self.files`は全体のまま残すので、記録のshardの番号は全体の番号になる。段階2の写しは使わない（別のデータの順の組はA・b̄・再生だけ） | R2-S4【決定】 |
| A5 | 再生のbatchの並び | `forced`のモード（s3 293〜304・762〜766行） | 同じseed・同じ水準のAの`s3_steps.jsonl`（開いてよいファイル）の`B_sched`が変わるstepを、`<そのstepのread>:<B>`の点の列にする。最後のstepの端数は、写しの`B_actual = min(B_sched, T − read)`（adapt 441行）でAと同じになる。probeはしない | 再生のrun、R2-S6【決定】 |
| A6 | 再生のLR・β | `S3.AdaptRecorder`（adapt 372行で`optimizers`を受け取る） | 元の`AdaptRecorder`を継いだクラスに差し替え、各optimizerの`step`を包む。step kで、4つのgroupの`lr`とAdamWの`betas`を、b̄の並びから計算した値で上書きしてから元の`step`を呼ぶ。写しの順は`set_hparams`（461行）→`rec.lr`（463行）→`opt.step()`（465行）なので、上書きは`set_hparams`の後に効く【確認】 | R2-M2【決定】 |
| A7 | Constant b̄（2値）のbatchの並び | `forced`のモード＋`S3.ProbeDriver.before_step`（s3 752〜773行） | `MUONH_S3_FORCED="0:<b(0)>"`で起動し、`before_step`を包んで、step kのbatch b(k)を式（R2-C4）から返す。包む側で、写しの`read`が式から出した読んだtoken数と同じことを毎step確かめる | M3、R2-S6、R2-C4【決定】 |
| A8 | 写しの呼び方 | — | 起動の道具が`scripts/`の`track3_muonh_s3`・`track3_sweep_common`・`track3_sweep37_cbs`を先に読み込み、`S3.AdaptRecorder`などを一度参照して作らせてから差し替える（s3 482〜485行の`__getattr__`）。`sys.argv = [写しのpath]`にして`runpy.run_path(写し, run_name="__main__")`で呼ぶ（写しは`sys.argv`の長さが1でないと止まる。s3 331行、common 79行） | S3、R2-S6【決定】。前例：`scripts/track3_muonh_s3_check.py`の`det_run`（66〜95行） |

- A3の注【推論】：GPUの乱数で作る初期重みは、GPUの種類（DeltaAIのGH200とAnvilのH100）で違う値になりうる（乱数の核の起動の形がSMの数に依る）。初期重みのハッシュは、同じ種類のGPUのrunのあいだだけで比べる。
- A6・A7の注【確認】：写しの`ProbeDriver.after_step`は、`s3_steps.jsonl`の`eta`と`betas`を写しの`read`と`B_actual`から計算する（s3 913〜925行）。再生とb̄では、この2つの欄は実際に使った値と合わない。実際の値は起動の道具が別のファイルに書く（B6）。

---

## B. 新しく決めること（一つずつ）

### B1：Constant b̄（2値）のLR・βの与え方【決定】
- 決めた人と時刻：ユーザー、2026-12-04 14:06 EST（推薦を承認）。
- 確かめた事実【確認】：写しの`set_hparams(read, B_sched, B_actual)`（adapt 359〜370行）は、LRを`B_sched`から、AdamWのβを`B_actual`から決める。b̄（2値）ではbatchがstepごとにb_loとb_hiで変わるので、そのままではLRとβもstepごとに2つの値を行き来する。事前登録（todo14.md 5節）の設定は「同じ関数にb̄を入れた1つの値（LR・β）。下がり方は読んだtoken÷T。b̄は整数のtoken数に丸めて関数に入れる」。
- 案：A6と同じ包み方で、b̄のrun自身にもLR・βを与える。step kで、行列のLR＝`S3.matrix_lr(b̄_int, mult)`×下がり方の係数、補助のLR＝`S3.aux_lrs(b̄_int)`×下がり方の係数、β＝`S3.betas(b̄_int)`。下がり方の係数は写しの`set_hparams`と同じ式（`progress = read_b̄(k) / T`、groupの`cooldown_frac`で区切る）。b̄_intは、T÷S_Aを分数で計算し、最も近い整数に丸めた値（ちょうど半分なら偶数の側。Pythonの`round(Fraction(T, S_A))`）。
- 理由：事前登録の設定をそのまま作れる。再生（A6）と同じ関数で計算するので、R2-M2の「b̄と再生のLR・βが一致する」が作りの上で成り立ち、CPUのテストと確かめのjobで押さえられる。
- 採らない案：b̄のLR・βを、stepごとのb_lo・b_hiから写しのまま決める（事前登録の5節と違う形になる。変えるなら改めの記録が要る）。
- 丸めの影響【計算の見込み】：整数への丸めの差は多くて0.5 tokensで、b̄（約13万〜200万tokens）に対して相対で約4×10⁻⁶以下。

### B2：本番のrunの決定論の設定【決定】
- 決めた人と時刻：ユーザー、2026-12-04 14:15 EST（推薦(a)）。
- 案：(a) 段階2・3の本番と同じにする。`torch.manual_seed(seed)`だけを置き、決定論のモード（`torch.use_deterministic_algorithms(True)`、`CUBLAS_WORKSPACE_CONFIG`）にはしない。決定論のモードは、DeltaAIの確かめのjobとAnvilのjobごとの短い確かめにだけ使う。
- 理由：σ_A・σ_C（0.0013と段階3のσ̂）は、決定論のモードでない繰り返しから出した値なので、本番も同じモードにすると揺れの仮定とそろう。費用の見積もり（13節）も決定論でない時間の表から出している。
- もう1つの案：(b) 本番も決定論のモードで走らせる（同じseedなら同じ結果になるが、遅くなりうる【推論】。段階2・3の本番と違うモードになる）。

### B3：NaN・Infで止めるか（todo14.md 20節）【決定】
- 決めた人と時刻：ユーザー、2026-12-04 14:18 EST（推薦(a)を承認）。
- 確かめた事実【確認】：どちらの写しも、学習の途中でlossが有限かを見て止める処理を持たない（段階3の写しは`val_loss_all_finite`を最後に記録するだけ。s3 613行）。
- 案：(a) 評価の点（125 stepごと以上の細かさ）で、val lossが有限でなければ、起動の道具がそのrunを止める。段階3の写しは`AdaptRecorder.eval`（s3 555行）、段階2の写しは`sweep.Recorder.eval`（common 320行）を包む。止めたstepと「有限でない」という印だけを開いてよいファイルに書き、lossの値は書かない。終了コードを分ける（例：3）。扱いは事前登録のS5（発散したrun）。
- 理由：CLAUDE.md 8節の止める条件（NaN・Inf）に合い、発散したrunがTまで走り続けて予算を使うのを防ぐ。評価の点で見るので、学習の計算に何も足さない。
- ほかの案：(b) 止めない（最後まで走る。費用がかかる）。(c) 毎stepのtrain lossを見る（GPUとCPUの同期が毎stepに入り、遅くなる【推論】）。

### B4：確かめのための機能（stepで止める、状態を書く、差し替えを個別に外す）【決定】
- 決めた人と時刻：ユーザー、2026-12-04 21:39 EST（推薦を承諾）。Nの値は16-3、合否の許容は16-2で決める。
- 必要な理由：DeltaAIの確かめ（todo14.md 11節の1〜6）とAnvilのjobごとの短い確かめ（R2-S6）は、「本番と同じ設定のrunの最初のN stepだけを走らせ、重みとoptimizerの状態を比べる」形。段階3の写しは`fixed`のモードでしか保存できない（s3 314行）ので、起動の道具に機能が要る。
- 案：run fileで、確かめのrunにだけ次を許す（本番のrunでは使えないようにする）。
  1. `stop_at`：step Nの境目（N回の更新の後、`before_step`の初め）で止める。段階3の写しは`S3.ProbeDriver.before_step`、段階2の写しは`cbs.Hooks.before_step`を包む。
  2. `state_hash`：止めたときに、重みとoptimizerの状態の全テンソルのSHA-256（名前の順、dtype・shape込み）を開いてよいファイルに書く（Anvilの短い確かめはこれで比べる。lossは出さない）。
  3. `save_at`：決めたstepで、重みとoptimizerの状態を丸ごと保存する（R2-S5の「step 1の保存でmomentが2の冪の倍率で一致」を比べるため。DeltaAIの確かめだけ）。
  4. 差し替えを1つずつ外す選択：評価の点、b̄・再生のLR・βの上書き（外すと「batchに結びつけ直した再生」になり、確かめ4でAと比べる）。seedは外さない。
  5. 決定論のモード（`det_run`と同じ：`CUBLAS_WORKSPACE_CONFIG=:4096:8`を確かめ、`use_deterministic_algorithms(True)`）。
- 理由：確かめの相手（「変えていない写し＋seedだけを置く起動」「評価の差し替えだけを外した起動」）を、同じ道具の設定の違いとして作れる。止める・保存する処理は学習の計算に入らない（境目で状態を読むだけ）【推論】。確かめのjobで、止めずに走ったrunと同じ状態になることも見られる。

### B5：設定の渡し方【決定】
- 決めた人と時刻：ユーザー、2026-12-04 21:40 EST（推薦(a)を承諾）。
- 案：(a) 1本のrunの設定を、JSONのファイル1つ（run file）で渡す。中身は、条件・seed・水準・倍率・T・S_A・b̄の式の入力・再生の点の列・ずらしk・確かめの選択など。起動の道具は、run fileから写しの`MUONH_*`・`SWEEP_*`の変数を作って環境に入れ、すでに環境にある`MUONH_*`・`SWEEP_*`は拒む（設定の出どころを1つにする）。run fileのSHA-256を記録する。run fileは投入の道具（16-4）が書き、確かめのjob（16-2）は手で書いたものを使う。
- 理由：b̄の並びの入力や再生の点の列は長く、環境変数より1つのファイルの方が、SHA-256で中身を固定しやすい（R2-S6で、並びを環境変数で渡すと長さの上限を超えうるとした）。写しの設定の出どころが1つになり、jobの環境との食い違いが起きない。
- もう1つの案：(b) Figure Cの設定も`FIGC_*`の環境変数で渡す（写しの`MUONH_*`・`SWEEP_*`はjobが置く）。並びは別のファイルで渡す。

### B6：起動の道具が書く記録【決定】
- 決めた人と時刻：ユーザー、2026-12-04 21:40 EST（推薦を承諾）。
- 案：runのフォルダ（`SWEEP_OUT`の中）に、lossを含まないファイルだけを書く。
  - `figc_launch.json`：run fileのSHA-256、道具と写しのSHA-256、seed、条件、水準、倍率、T、S_A、b̄の入力とb̄_int、並びのSHA-256、再生の点の列、ずらしk・始めのshard、効いている差し替えの一覧、初期重みのハッシュ、終わり方（最後まで・`stop_at`・有限でないlossで止めた・その他）と終了コード、時刻。
  - `figc_lr.jsonl`（b̄と再生だけ）：stepごとに実際に使った4つのgroupの`lr`とAdamWの`betas`（R2-M2の3。lossではないので開いてよい）。
  - `figc_evals.json`：評価したstepの一覧（値は書かない）。
- lossを含むのは写し自身のファイル（`metrics.jsonl`、`summary.json`の`final_val_loss`、consoleとlog）で、その閉じ方は16-3で決める。
- 理由：S4（todo14.md 10節）の「見てよいもの」だけを、起動の道具の側で別のファイルにまとめると、状態の道具（16-3）が写しのファイルを開かずに済む。
- 補い（2026-12-04 21:5x EST、spec 16-1の7節）：置き場所は`SWEEP_OUT`の中ではなく、その親の`run_dir`にする。写しは`SWEEP_OUT`がすでにあると止まり（`track3_muonh_s3.py`の`load_config`）、起動の道具は写しより先にファイルを書くため。中身は変えない。

### B7：Macの作業ツリー（CLAUDE.md 10節で「spec 16-xで決める」とした件）【決定】
- 決めた人と時刻：ユーザー、2026-12-04 21:41 EST（推薦(a)を承諾）。
- 案：(a) 新しいclone `/Users/issei/Documents/soap-cbs-figc`（AnvilとDeltaAIの`~/soap-cbs-figc`と同じ形）。Figure Cの`feat/16-<n>-…`の枝はここで作り、mainへの`--no-ff`のmergeとpushもここで行う。ほかの作業ツリー（`soap-cbs-c3`など）は、次に使う前に`git pull`する。
- もう1つの案：(b) 今の`soap-cbs`のworktreeを足す（mainが`soap-cbs-c3`で使われているので、mainへのmergeは`soap-cbs-c3`で行うことになる）。
- 理由（a）：Figure Cの作業がほかの流れの作業ツリーと混ざらず、mainへのmergeまで1つの場所で済む。

### B8：CPUのテスト（todo14.md 20節）【決定】
- 決めた人と時刻：ユーザー、2026-12-04 21:42 EST（推薦を承諾）。
- GPUを使わずに呼べる範囲に限る。写しの学習そのものは、GPUの確かめのjob（16-2）で見る。
1. 2値の並び（R2-C4）：token数がちょうどT、step数がS_A、b_hiのstepの数がn_hi、どの区間でも均等、b̄が65,536の倍数のとき1値になる、b_lo≧131,072。
2. b̄_intの丸め（B1）：T÷S_Aを分数で計算し、最も近い整数（ちょうど半分なら偶数の側）になる。
3. b̄と再生のLR・β（R2-M2、B1）：同じseedの組で、すべてのstepの4つの`lr`とβが相対10⁻¹²以内で一致する。さらに、写しの`set_hparams`（adapt 359〜370行）と同じ演算の順で書いた参照の関数にb̄_intを入れた値とも一致する（写しのSHA-256を固定したうえで比べる）。
4. 評価の点（A1・A2）：2つの写しで、元の点がすべて残り、125 stepごとの点が足される。段階3の写しでは、元の`eval_due`が毎回呼ばれる。
5. ずらし（A4）：k_j＝j×floor((95−n_T)/3)、k＋n_T≦95（n_Tはずらした後のshardの並びで数える）、最初のbatchがshard kの先頭、記録のshardの番号が全体の番号、評価のデータの読み込みが変わらない。
6. 再生の点の列（A5）：Aの`s3_steps.jsonl`の形の作り物から作った点の列で、写しの`forced`の規則がAと同じstepごとのbatchを出す。
7. 初期重みと状態のハッシュ（A3、B4の2）：名前の順で決まり、値を1つ変えるとハッシュが変わり、同じテンソルなら同じハッシュになる。
8. run file（B5）：条件ごとに要る欄がそろっていること、本番のrunで確かめの選択を拒むこと、`MUONH_*`・`SWEEP_*`が環境にあれば拒むこと。run fileから作った環境を写しの`load_config`（段階3は`S3.load_config`、段階2は`sweep.load_config`と`cbs.load_config`）に通すと、意図した設定（モード・水準・倍率・T・batch・step数）になること。
9. 有限でないlossで止まること（B3）：作り物の評価でNaN・Infを渡すと、決めた終了コードで止まり、記録にlossの値が出ないこと。
10. 記録（B6）：`figc_launch.json`・`figc_lr.jsonl`・`figc_evals.json`に、lossの欄（名前に`loss`を含む欄）がないこと。
