# spec 16-1：TODO14（Figure C）起動の道具とCPUのテスト（2026-12-04）

- 状態：承認（ユーザー、2026-12-04 21:55 EST）。改め1（11節）を2026-12-04 23:46 ESTに承認。改め2（11節）を2026-12-05 21:34 ESTに承認。決めることの記録は`experiments/exp03_track3_baseline/todo/todo14_design/spec16-1_decisions_2026-12-04.md`。
- 背景：TODO14（Figure C）の事前登録（`experiments/exp03_track3_baseline/todo/todo14.md`、commit `1d6c1c2`、2026-12-04 13:11:02 EST）の20節は、起動の道具・投入の道具・記録と状態の道具・確かめの道具をspec 16-xで作るとした。このspecは、その最初の部分で、写しを変えずに包んで起動する道具（以下「起動の道具」）と、そのCPUのテストを作る。決めたことは、決めることの下書き（`spec16-1_decisions_draft_2026-12-04.md`、A1〜A8・B1〜B8、2026-12-04 14:15〜21:42 ESTにユーザーが承認）による。
- 読者：Claude Code（実装）、チャットのClaude（コードのレビュー、CLAUDE.md 2節の手順4）、ユーザー。
- 使われる場面：DeltaAIの確かめのjob（16-2）と、Anvilの本番のjob（16-3・16-4）が、1本のrunを走らせるたびにこの道具を呼ぶ。
- 避けたい失敗：
  1. 写し（`scripts/track3_sweep37_adapt.py`・`scripts/track3_sweep37_tuned.py`）と、写しが読み込むファイル（`track3_muonh_s3.py`・`track3_sweep_common.py`・`track3_sweep37_cbs.py`・`track3_muonh_hparams.py`・`track3_muonh_composite.py`ほか）を変えること。どれも段階2・3の結果の出どころで、照合されている。
  2. 起動の道具が、事前登録の差し替え（評価の点・seed・b̄と再生のbatchとLR・β・学習の始めのshard・初期重みのハッシュ）のほかに、学習の計算を変えること。
  3. lossの値が、起動の道具の書くファイルや画面に出ること（todo14.md 10節の目隠し）。
  4. 確かめのための機能（4節の`check`）が本番のrunで効くこと。
  5. 条件のあいだで、調べたい変数（batchの配り方）のほかの違いが生まれること。

## 0. 作るもの（新しいファイルだけ）
1. `scripts/track3_figc_common.py`：Figure Cの式とrun fileの検査（4節・5節）。モジュールを読み込んだだけではtorchを読み込まない（torchが要る関数は、関数の中で読み込む）。16-4の投入の道具も、同じ式をここから使う。
2. `scripts/track3_figc_launch.py`：起動の道具（6節）。`torchrun --standalone --nproc_per_node=1 scripts/track3_figc_launch.py --run-file <path>`で呼ぶ。
3. `tests/test_figc_launch.py`：CPUだけのテスト（8節）。
- 既存のファイルは1つも変えない。`git diff --stat main`に出るのは、この3つの新しいファイルと、このspec（`specs/exp03/16-1_figc_launch.md`）と決めることの記録（`experiments/exp03_track3_baseline/todo/todo14_design/spec16-1_decisions_2026-12-04.md`）の5つだけ。
- 作業の場所（B7）：Macの新しいclone `/Users/issei/Documents/soap-cbs-figc`。枝は`feat/16-1-figc-launch`。mainへの`--no-ff`のmergeとpushもこのcloneで行う（mergeはCLAUDE.md 2節の手順4が通った後）。

## 1. 前提（確かめた事実。origin/main `b1025de`。写しと読み込むファイルは`8f5f0fa`から変わっていない）
- 段階3の写し `scripts/track3_sweep37_adapt.py`：
  - 設定は`S3.load_config()`（279行）。`S3`は`track3_muonh_s3`。
  - 初期重みは311〜329行で、`normal_`などでGPUの乱数から作る。写しはseedを置かない。
  - optimizerを作る（336〜354行）。`set_hparams(read, B_sched, B_actual)`（357〜370行）は、LRを`B_sched`から`S3.aux_lrs`・`S3.matrix_lr`で、AdamWのβを`B_actual`から`S3.betas`で決め、下がり方は`progress = read / T`と各groupの`cooldown_frac`で決める。
  - `train_loader = S3.TokenLoader(...)`（371行）、`rec = S3.AdaptRecorder(s3cfg, optimizers, train_loader, print0)`（372行）、`driver = S3.ProbeDriver(...)`（388行）。
  - 学習の輪（403〜469行）：境目ごとに`driver.eval_due(read, step)`（407行）→評価なら`rec.eval(step, val_loss, training_time, read)`（424行）→`if read == T: break`（436行）→`B_sched = driver.before_step(step, read)`（440行）→`B_actual = min(B_sched, T − read)`（441行）→…→`set_hparams`（461行）→`rec.lr(step)`（463行）→`for opt in optimizers: opt.step()`（464〜465行）→`driver.after_step(...)`（469行）。
- 段階2の写し `scripts/track3_sweep37_tuned.py`：設定は`sweep.load_config()`・`cbs.load_config()`（277〜278行）と`track3_muonh_hparams.hparams(MUONH_SETTING, B)`（279行）。`eval_steps = sweep.eval_steps(B, K, I)`（367行）、`hooks = cbs.Hooks(ccfg, model, optimizers, ...)`（384行）、学習の輪で`if step in eval_steps:`（403行）→`rec.eval(step, val_loss, training_time)`、`hooks.before_step(step)`（各stepの初め）。
- `track3_muonh_s3.py`：
  - `load_config`（327行〜）は、知らない`MUONH_*`・`SWEEP_*`の変数、引数（`sys.argv`の長さが1でない）、`SWEEP_OUT`がすでにあること、を拒む。Tは13,107,200の倍数で5,439,488,000以下。`MUONH_S3_FORCED`は`0:<B>,<tokens>:<B>,...`（tokensは昇順でT未満、Bは65,536の倍数で131,072〜2,097,152）。`MUONH_S3_PROBE`はadaptだけon。保存（`SWEEP_SAVE_STEPS`）は`fixed`のモードだけ（314行）。
  - `matrix_lr`（114行）、`aux_lrs`（118行）、`betas`（124行。Bは整数でなければ`ValueError`）。
  - `TokenLoader`・`AdaptRecorder`・`ProbeDriver`は、モジュールの`__getattr__`（482〜486行）が初めて参照されたときに`_torch_parts`（489行〜）で作る。
  - `ProbeDriver.eval_due`（739〜744行）は、`TokenPoints`の状態を進めるので、境目ごとに1回呼ばれる前提。`before_step`（752〜773行）は、`forced`のモードで点の列から`self.B`を決め、batchの変わったstepを`change_steps`に記録し、`self.B`を返す。
  - `shard_bound(T, B_max)`（215〜225行）は、shard 0から順に、1つのshardを「ヘッダのtoken数−B_max−1」として数える。
- `track3_sweep_common.py`：`eval_steps(B, K, I)`は`{0} ∪ {…} ∪ {K}`の昇順の並び（184〜186行）。`Recorder.eval(step, val_loss, training_time)`（320行）。
- `track3_sweep37_cbs.py`：`reserved(plan)`（136〜160行）、`guard_train_files(files)`（163〜171行。予約のshard〔95〜102〕を渡す前に止まる）。
- 段階3のAnvilのrunが使った環境（`scripts/track3_muonh_s3_ledger.py`の`run_env`〔635〜646行〕と`path_env`〔649〜657行〕）：
  - adapt_up：`MUONH_S3_MODE=adapt`、`MUONH_S3_LEVEL`、`MUONH_S3_MULT`、`MUONH_S3_TOKENS`、`MUONH_S3_ESTIMATOR=muonh_up`、`MUONH_S3_PROBE=on`、`MUONH_S3_PLAN_KEY=theta_muonh_up`、`SWEEP_RECORD=1`、`MUONH_S3_PLAN`、`SWEEP_OUT=<run dir>/sweep`、`TORCHINDUCTOR_CACHE_DIR=<run dir>/inductor_cache`、`TRITON_CACHE_DIR=<run dir>/triton_cache`。
  - simple：上からESTIMATORとPROBEを除き、`MUONH_S3_MODE=simple`、`MUONH_S3_PLAN_KEY=t0`。
  - fixed（段階2の写し）：`SWEEP_BATCH_TOKENS`、`SWEEP_TRAIN_STEPS`、`SWEEP_RECORD=1`、`MUONH_SETTING`、`MUONH_PROBE=off`、`MUONH_TRAIN_CBS=off`、`MUONH_NS=off`、`MUONH_CBS_DETERMINISM=keep`と、同じ3つのpath。
- 前例：`scripts/track3_muonh_s3_check.py`の`det_run`（66〜95行）。`CUBLAS_WORKSPACE_CONFIG`が`:4096:8`かを確かめ、`torch.use_deterministic_algorithms(True, warn_only=False)`、`torch.manual_seed`、`sys.argv = [写し]`、`runpy.run_path(写し, run_name="__main__")`。

## 2. 条件と写し（todo14.md 5節、A5・A7、B1）
| cond | 写し | 写しのモード | batch | LR・β |
|---|---|---|---|---|
| `adapt` | 段階3 | adapt（推定はmuonh_up、probe on。計画は段階3の`plan_path`・`plan_key`） | 写しが決める | 写しのまま |
| `ramp` | 段階3 | simple（計画はFigure Cの計画のJSONの`t0`） | 写しが決める | 写しのまま |
| `bbar` | 段階3 | forced（`MUONH_S3_FORCED=0:<b(0)>`） | 起動の道具がstepごとにb(k)を与える（4-1） | 起動の道具がb̄_intから与える（4-3） |
| `replay` | 段階3 | forced（`MUONH_S3_FORCED`＝run fileの`replay_points`） | 写しが点の列から決める（Aと同じ並び） | 起動の道具がb̄_intから与える（4-3） |
| `q` | 段階2 | `SWEEP_BATCH_TOKENS=131072` | 固定 | 写しのまま（`MUONH_SETTING=s2_mu<level>_x<mult>`） |
| `x1` | 段階2 | `SWEEP_BATCH_TOKENS=524288` | 固定 | 同上 |
| `big2` | 段階2 | `SWEEP_BATCH_TOKENS=1048576` | 固定 | 同上 |
| `big4` | 段階2 | `SWEEP_BATCH_TOKENS=2097152` | 固定 | 同上 |

- 段階2の写しのstep数は`SWEEP_TRAIN_STEPS`＝run fileの`steps`（S_A）。
- 写しのpathは、cond から決める（段階3：`scripts/track3_sweep37_adapt.py`、段階2：`scripts/track3_sweep37_tuned.py`。どちらもrepoの根からのpath）。run fileでは指定しない。

## 3. run file（B5）
- JSONのobject 1つ。起動の道具は、読み込んだバイト列のSHA-256を記録する。
- 欄（ほかの欄があれば拒む）：

| 欄 | 型 | 要る条件 | 規則 |
|---|---|---|---|
| `schema` | 文字列 | すべて | `"figc-run/1"` |
| `purpose` | 文字列 | すべて | `"production"`か`"check"` |
| `run_id` | 文字列か`null` | すべて | 記録するだけ（名前の規則は16-3） |
| `cond` | 文字列 | すべて | 2節の8つのどれか |
| `level` | 文字列 | すべて | `S3.LEVELS`の鍵 |
| `mult` | 文字列 | すべて | `S3.MULTS`の鍵 |
| `seed` | 整数 | すべて | 0以上2⁶³未満（boolは拒む） |
| `tokens` | 整数 | すべて | T。13,107,200の倍数で5,439,488,000以下。段階2の写しには渡さない（記録と4-1・4-3の式に使う） |
| `steps` | 整数か`null` | `adapt`以外は整数、`adapt`は`null` | S_A。1以上 |
| `batch_tokens` | 整数か`null` | 段階2の4つだけ整数、ほかは`null` | 2節の表の値と同じこと |
| `plan_path` | 文字列か`null` | `adapt`・`ramp`だけ文字列 | 絶対path |
| `plan_key` | 文字列か`null` | `adapt`・`ramp`だけ文字列 | `adapt`は`"theta_muonh_up"`、`ramp`は空でない文字列 |
| `replay_points` | 文字列か`null` | `replay`だけ文字列 | `MUONH_S3_FORCED`の形（`S3.load_config`の`_forced`の規則）。4-4の確かめを通る |
| `start_shard` | 整数 | すべて | 0以上。0でないのは`adapt`・`bbar`・`replay`だけ |
| `run_dir` | 文字列 | すべて | 絶対path。起動の時点であるフォルダで、その中に`sweep`・`figc_launch.json`・`figc_closed.json`・`figc_lr.jsonl`・`figc_evals.json`・`figc_saves`がないこと（`figc_closed.json`は改め2） |
| `check` | objectか`null` | `purpose`が`"check"`のときだけobject。`"production"`なら`null` | 下の表 |

- `check`の欄（B4。ほかの欄は拒む）：

| 欄 | 型 | 規則 |
|---|---|---|
| `stop_at` | 整数か`null` | 1以上。`steps`があれば`steps`未満 |
| `state_hash` | bool | `true`なら`stop_at`が要る |
| `save_at` | 整数の並び | 昇順、重なりなし、1以上、`stop_at`があればそれ以下、`steps`があればそれ未満 |
| `patches_off` | 文字列の並び | `"eval"`（評価の点の差し替えを外す）、`"lr"`（`bbar`・`replay`のLR・βの上書きを外す。ほかのcondでは拒む）の部分集合 |
| `deterministic` | bool | `true`なら決定論のモード（6節の5） |

- `bbar`では、b̄＝`tokens`÷`steps`から作る並びのすべてのbatchが131,072以上2,097,152以下であること（b_loが131,072以上、かつ`n_hi`＞0ならb_hi、`n_hi`＝0ならb_loが2,097,152以下）。（改め1）
- 段階2の4つのcondでは、`track3_muonh_hparams.STAGE2`の`s2_mu<level>_x<mult>`の表に、そのcondのbatchの行があること（水準0.950・倍率1.000の組は、Dangらの設定そのものなので、表にその行がない）。（改め1）
- 検査の誤りは、どの欄が何の規則に合わないかだけを言って止まる（終了コード2、何も作らない）。

## 4. 式（`scripts/track3_figc_common.py`）
### 4-1. Constant b̄（2値）の並び（R2-C4）
- N＝T÷65,536（整数）、b_lo＝65,536×floor(N÷S_A)、n_hi＝N mod S_A、b_hi＝b_lo＋65,536。
- step k（0始まり、k＝0…S_A−1）のbatch b(k)は、floor((k＋1)×n_hi÷S_A)−floor(k×n_hi÷S_A)＝1ならb_hi、0ならb_lo（整数の割り算で計算する）。
- step kの前までに読んだtoken数 read_b̄(k)＝k×b_lo＋65,536×floor(k×n_hi÷S_A)（k＝0…S_A）。read_b̄(S_A)＝T。
- 並びのSHA-256：`"<b(0)>,<b(1)>,...,<b(S_A−1)>"`（10進、区切りはコンマ、空白なし）をUTF-8にしたもの。

### 4-2. b̄_int（B1）
- b̄_int＝`round(Fraction(T, S_A))`（最も近い整数。ちょうど半分なら偶数の側）。

### 4-3. b̄と再生のLR・β（A6、B1）
- step kで、`progress = read_b̄(k) / T`（Pythonの`/`、写しの`set_hparams`と同じ）。
- 各groupの係数：`progress < 1 - cooldown_frac`なら`1.0`、そうでなければ`(1 - progress) / cooldown_frac`（写しと同じ演算の順）。`cooldown_frac`は、optimizerのgroupに写しが入れた値を使う（AdamWの3つのgroupは`S3.ROW_1X.aux_cooldown_frac`、MuonHは`S3.ROW_1X.matrix_cooldown_frac`）。
- LR：AdamWの3つのgroup（embed・head・scalarの順）は`S3.aux_lrs(b̄_int)`の各値×係数、MuonHのgroupは`S3.matrix_lr(b̄_int, S3.MULTS[mult])`×係数。
- β：AdamWの3つのgroupとも`S3.betas(b̄_int)`。
- 関数は、k・T・S_A・mult・各groupの`cooldown_frac`から、4つのLRとβを返す。`bbar`と`replay`は同じ関数を使う。

### 4-4. 再生の点の列（A5）
- 作り方（16-4の投入の道具が使う。このspecでは関数とテストだけ）：Aの`s3_steps.jsonl`の行（`step`、`read`、`B_sched`）をstepの順に読み、step 0と、`B_sched`が前のstepと違うstepの`<read>:<B_sched>`をコンマでつなぐ。
- 確かめ（起動の道具も、起動の前に行う）：点の列を`S3`の`_forced`と同じ規則で読み、写しの規則（境目でreadが点のtokens以上になったらそのBにする。`B_actual = min(B_sched, T − read)`）でstepを進めると、step数がちょうど`steps`、最後のreadがちょうどTになること。stepごとの`B_actual`の並びと、その並びの前までのread（`replay_read(k)`）も返す。

### 4-5. 学習の始めのshard（A4、R2-S4）
- `shard_count(T, files)`：`shard_bound`と同じ規則（1つのshardを「ヘッダのtoken数−2,097,152−1」として数える）で、`files`の並びの先頭から何個のshardでTに届くか。`files`を全体にしたとき、`S3.shard_bound(T, S3.B_MAX)["shards_used"]`と同じ値になること。
- `shift_k(j, n_T)`：k_j＝j×floor((95−n_T)÷3)（todo14.md 6節。j＝1・2・3）。
- 起動の前の確かめ（`start_shard`＝k＞0のとき）：学習のshardの並び（`sorted(Path.cwd().glob(S3.TRAIN_PATTERN))`）の`[k:]`で数えたn_T(k)について、k＋n_T(k)≦95。満たさなければ止まる（終了コード2）。

### 4-6. ハッシュ（A3、B4の2）
- テンソル1つの寄与：名前（UTF-8）、`str(dtype)`、`str(tuple(shape))`、要素のバイト列（`t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()`）を、この順に、区切りの`b"\x00"`をはさんで1つのSHA-256に入れる。
- 初期重みのハッシュ：`model.named_parameters()`の順に全parameter。
- 状態のハッシュ：`model.state_dict()`の順に全テンソル（名前はstate_dictの鍵）、続けてoptimizerごとに、`state_dict()["param_groups"]`を`json.dumps(…, sort_keys=True)`（数でないものは`repr`）にしたバイト列と、`state_dict()["state"]`を番号の昇順・鍵の昇順に（テンソルは上の形、テンソルでない値は`json.dumps`）。重み・各optimizer・全体の3種のSHA-256を返す。

### 4-7. 写しの環境（B5）
- `copy_env(run)`：1節の段階3のAnvilのrunの環境と同じ形で、2節の表に従って作る。
  - 段階3の写しの4つ：`MUONH_S3_LEVEL`、`MUONH_S3_MULT`、`MUONH_S3_TOKENS`、`SWEEP_RECORD=1`に加えて、`adapt`は`MUONH_S3_MODE=adapt`・`MUONH_S3_ESTIMATOR=muonh_up`・`MUONH_S3_PROBE=on`・`MUONH_S3_PLAN`・`MUONH_S3_PLAN_KEY`、`ramp`は`MUONH_S3_MODE=simple`・`MUONH_S3_PLAN`・`MUONH_S3_PLAN_KEY`、`bbar`は`MUONH_S3_MODE=forced`・`MUONH_S3_FORCED=0:<b(0)>`、`replay`は`MUONH_S3_MODE=forced`・`MUONH_S3_FORCED=<replay_points>`。
  - 段階2の写しの4つ：`SWEEP_BATCH_TOKENS`、`SWEEP_TRAIN_STEPS`、`SWEEP_RECORD=1`、`MUONH_SETTING=s2_mu<level>_x<mult>`、`MUONH_PROBE=off`、`MUONH_TRAIN_CBS=off`、`MUONH_NS=off`、`MUONH_CBS_DETERMINISM=keep`。
  - すべて：`SWEEP_OUT=<run_dir>/sweep`、`TORCHINDUCTOR_CACHE_DIR=<run_dir>/inductor_cache`、`TRITON_CACHE_DIR=<run_dir>/triton_cache`。
- 決定論・保存・TRACE・NORMALIZEの変数は置かない（保存はB4の`save_at`で起動の道具が行う）。

### 4-8. lossを書かない守り（B6）
- 起動の道具がファイルに書くdictは、書く前に、鍵（入れ子も含む）に文字列`loss`（大文字小文字を問わない）を含むものがないことを確かめ、あれば書かずに止まる（実装の誤り）。
- 開いてよいファイル（`figc_launch.json`・`figc_lr.jsonl`・`figc_evals.json`）に書くdictは、鍵`plan_sha256`を含まないことも確かめる（改め2。計画のファイルのSHA-256は`figc_closed.json`にだけ書く）。

## 5. run fileの検査の関数
- `load_run(path)`：3節の規則をすべて確かめ、SHA-256と、検査済みの設定を返す。b̄の値（b_lo・b_hi・n_hi・b̄_int・並びのSHA-256）と、`replay`の4-4の結果も、このとき計算して返す。

## 6. 起動の道具（`scripts/track3_figc_launch.py`）
### 6-1. 順
1. 引数は`--run-file <path>`だけ（ほかは拒む）。
2. `load_run`。誤りなら止まる（終了コード2）。
3. 環境の確かめ：`MUONH_*`・`SWEEP_*`・`TORCHINDUCTOR_CACHE_DIR`・`TRITON_CACHE_DIR`が環境にあれば拒む（B5）。`WORLD_SIZE`が`1`でなければ拒む。`check.deterministic`が`true`なら`CUBLAS_WORKSPACE_CONFIG`が`:4096:8`であること、そうでなければ（本番を含む）`CUBLAS_WORKSPACE_CONFIG`がないこと（B2）。違えば止まる（終了コード2）。
4. `start_shard`＞0なら4-5の確かめ。
5. `<run_dir>/figc_launch.json`を新しく作り（`"x"`）、7節の最初の内容（`status: "running"`）を書く。`adapt`・`ramp`では、続けて`<run_dir>/figc_closed.json`を新しく作り（`"x"`、権限600）、計画のファイルのSHA-256を書く（改め2）。
6. `copy_env`の変数を`os.environ`に入れる。ここまでtorchを読み込まない。
7. torchを読み込む。`check.deterministic`なら`torch.use_deterministic_algorithms(True, warn_only=False)`。`torch.manual_seed(seed)`（B2：本番は決定論のモードにせず、seedだけを置く）。
8. `scripts/`をpathの先頭に入れ、`track3_muonh_s3`・`track3_sweep_common`・`track3_sweep37_cbs`を読み込む。段階3の写しなら、`S3.TokenLoader`・`S3.AdaptRecorder`・`S3.ProbeDriver`を一度参照して作らせる。
9. 6-2の差し替えを入れる。
10. `sys.argv = [写しのpath]`にして、`runpy.run_path(写しのpath, run_name="__main__")`。
11. 終わり方を受け取り（6-3）、`figc_launch.json`を書き直し（`os.replace`）、`figc_evals.json`を書き、終了コードを返す。`torch.distributed`が初期化されたままなら`destroy_process_group()`を呼ぶ。

### 6-2. 差し替え（どれも、外から包むだけで、元の関数・クラスの中身は変えない）
| 差し替え | 段階3の写し | 段階2の写し | いつ効くか |
|---|---|---|---|
| 評価の点（A1・A2） | `S3.ProbeDriver.eval_due`を包む。元を先に呼び、元が真か`step % 125 == 0`なら真を返す。元が偽で足した点が真のときは、元と同じく`self.eval_steps.add(step)`と`self._eval_open = time.perf_counter()`をする | `sweep.eval_steps`を包み、`sorted(set(元) ∪ {j : j = 0, 125, 250, … < K})`を返す | すべて（`patches_off`に`"eval"`があれば入れない） |
| 初期重みのハッシュ（A3） | `S3.ProbeDriver.__init__`を包み、元の後に4-6の初期重みのハッシュを計算して記録し、`model`と`optimizers`を起動の道具が持つ | `cbs.Hooks.__init__`を同じように包む | すべて |
| 有限でないlossで止める（B3） | 下の`FigcRecorder.eval`：元の`eval`を呼んだ後、`val_loss`が有限でなければ`FigcNonFinite(step)`を投げる。評価したstepを記録する | `sweep.Recorder.eval`を包み、同じ | すべて |
| 記録の差し替え | `S3.AdaptRecorder`を、元を継いだ`FigcRecorder`に置き換える（上の`eval`と、下のLR・βの上書き） | なし | 段階3のすべて |
| b̄のbatch（A7） | `S3.ProbeDriver.before_step`を包む。step kで、`read`がread_b̄(k)と同じことを確かめ（違えば`FigcMismatch`）、`self.B = b(k)`にしてから元を呼び、元の返す値がb(k)であることを確かめる | なし | `bbar` |
| LR・βの上書き（A6・B1） | `FigcRecorder.__init__`で、各optimizerの`step`を包む。k＝`loader.batches − 1`。AdamWの`step`の前に3つのgroupの`lr`と`betas`を、MuonHの`step`の前にそのgroupの`lr`を4-3の値にする。MuonHの`step`の前に、`loader.read`がread_b̄(k＋1)（`bbar`）か`replay_read(k＋1)`（`replay`）と同じことを確かめる（違えば`FigcMismatch`）。MuonHの`step`の後に、4つのgroupの実際の`lr`とβを`figc_lr.jsonl`に1行書く | なし | `bbar`・`replay`（`patches_off`に`"lr"`があれば入れない） |
| 学習の始めのshard（A4） | `S3.TokenLoader`を、元を継いだクラスに置き換える。`next(B)`で`self._iter`がまだないときだけ、`self._iter = iter(cbs.guard_train_files(self.files[k:]))`として`self._load()`を呼び、その後は元の`next(B)`に任せる。`self.files`は全体のまま | なし | `start_shard`＞0のときだけ（0なら置き換えない） |
| stepで止める・保存（B4） | `S3.ProbeDriver.before_step`を、ほかの包みの外側から包む。step sの初めに、sが`save_at`にあれば保存し、sが`stop_at`なら（`state_hash`が`true`なら4-6の状態のハッシュを記録して）`FigcStop(s)`を投げる | `cbs.Hooks.before_step`を同じように包む | `check`があるときだけ |

- `FigcStop`・`FigcNonFinite`・`FigcMismatch`は`BaseException`を継ぐ（写しの中の`except Exception`に捕まらないように）。
- 保存（`save_at`）：`<run_dir>/figc_saves/step<s:06d>.pt`に、`dict(step=s, model=model.state_dict(), optimizers=[o.state_dict() for o in optimizers])`を`torch.save`する（新しいファイルにだけ書く、`fsync`、書いた後にSHA-256）。
- 再生の写しの記録の注【確認】：`rec.lr(step)`（463行）は上書きの前の値を`metrics.jsonl`に書き、`ProbeDriver.after_step`は`s3_steps.jsonl`の`eta`と`betas`を写しの`read`と`B_actual`から計算する。`bbar`と`replay`では、この2つは実際の値と合わない。実際の値は`figc_lr.jsonl`にある。

### 6-3. 終わり方と終了コード
| 終わり方 | `status` | 終了コード |
|---|---|---|
| 写しが最後まで走った | `finished` | 0 |
| `FigcStop` | `stopped_at`（`stop_step`を記録） | 0 |
| `FigcNonFinite` | `nonfinite`（`nonfinite_step`を記録。lossの値は書かない） | 3 |
| `FigcMismatch` | `mismatch`（どの確かめかを記録） | 4 |
| 写しの`SystemExit` | `copy_exit`（コードを記録） | そのコード（整数でなければ1） |
| ほかの例外 | `error`（例外の型の名前だけを記録） | 1（記録の後に例外をそのまま投げ直し、tracebackは標準エラーに出る） |
| 6-1の2〜4で止めた | （`figc_launch.json`を作る前なら作らない） | 2 |

- 起動の道具が画面に出すのは、状態・step・SHA-256・pathだけ。lossの値は出さない。

## 7. 記録（B6）
- 置き場所の補い：B6は「runのフォルダ（`SWEEP_OUT`の中）」としたが、写しは`SWEEP_OUT`がすでにあると止まる（1節）ので、起動の道具のファイルは`run_dir`（`SWEEP_OUT`の親）に置く。
- `figc_launch.json`：`schema`（`"figc-launch/1"`）、run fileのpathとSHA-256、run fileの中身（そのまま）、写しのpathとSHA-256、`track3_figc_launch.py`・`track3_figc_common.py`・`track3_muonh_s3.py`・`track3_sweep_common.py`・`track3_sweep37_cbs.py`・`track3_muonh_hparams.py`・`track3_muonh_composite.py`のSHA-256、`copy_env`で入れた変数、入れた差し替えの一覧、seed、`torch.initial_seed()`、決定論のモード、b̄の値（`bbar`・`replay`：b_lo・b_hi・n_hi・b̄_int・並びのSHA-256）、再生の点の列とstep数（`replay`）、`start_shard`とn_T(k)、計画の`plan_path`・`plan_key`（`adapt`・`ramp`。計画の値もファイルのSHA-256も書かない。改め2）、初期重みのハッシュ、状態のハッシュ（`state_hash`のとき）、保存のpathとSHA-256、`status`、`stop_step`・`nonfinite_step`・`mismatch`の中身、終了コード、torchの版、hostname、始めと終わりの時刻。
- `figc_lr.jsonl`（`bbar`・`replay`で上書きを入れたとき）：1行＝`{"step": k, "read_bbar": read_b̄(k), "lr": {"embed": …, "head": …, "scalar": …, "matrix": …}, "betas": [β1, β2]}`。
- `figc_evals.json`：`{"eval_steps": [評価したstep, …], "n": 数}`（値は書かない）。
- `figc_closed.json`（閉じる。改め2。`adapt`・`ramp`だけ）：`{"schema": "figc-closed/1", "plan_sha256": …}`。新しいファイルにだけ書き、権限は600。中身を画面に出さない。runのあいだで計画が同じかの照らし合わせ（決定の記録R2-S2）は、このファイルを読む道具（16-4か16-5）が「同じ・違う」だけを出す形で行う。
- どれも4-8の守りを通してから書く。

## 8. CPUのテスト（`tests/test_figc_launch.py`、B8）
- GPUを使わない。torchのCPUの版で走る範囲（既存の`tests/test_muonh_s3.py`と同じ環境）。作り物のshardは`tests/test_muonh_s3.py`の作り方にならう。
1. 2値の並び（4-1）：いくつかの(T, S_A)（n_hi＝0、n_hi＝S_A−1、b̄がちょうど65,536の倍数を含む）で、Σb(k)＝T、長さS_A、b_hiの数＝n_hi、b_lo≧131,072、どのkでもread_b̄(k)＝Σ_{j<k} b(j)、どの連続するL stepでもb_hiの数がfloor(L×n_hi÷S_A)かその＋1。
2. b̄_int（4-2）：ちょうど半分の例で偶数の側、それ以外で最も近い整数。
3. LR・β（4-3）：`bbar`と`replay`の関数が同じ値を返す（全step、相対10⁻¹²以内）。さらに、写しの`set_hparams`（357〜370行）を写した参照の関数（`B_sched = B_actual = b̄_int`、`read = read_b̄(k)`）の値とも一致する。この参照の関数を書いたときの写しのSHA-256をテストに書いておき、写しのSHA-256が違えば失敗する。
4. 評価の点（6-2）：段階2の包みで、元の点がすべて残り、{0, 125, …}＜Kが足され、昇順・重なりなし。段階3の包みで、作り物の`ProbeDriver`の代わりに`TokenPoints`を持つ小さな物で、元の`eval_due`が毎回1回呼ばれ、真になるstepが「元の点∪125の倍数」になる。
5. 学習の始めのshard（4-5、6-2）：作り物のshardで、`shard_count`が全体の並びで`S3.shard_bound`と同じ。`shift_k`の式。k＋n_T(k)＞95で止まる。置き換えた`TokenLoader`の最初のbatchがshard kの先頭のtoken、記録（`used`の`index`）が全体の番号、k＝0なら置き換えないこと。
6. 再生の点の列（4-4）：作り物のAの`s3_steps.jsonl`の行（batchが数回変わり、最後のstepが端数）から点の列を作り、4-4の確かめで、step数とstepごとの`B_actual`が元の行と同じになる。step数が合わない点の列は拒む。
7. ハッシュ（4-6）：同じテンソルなら同じ、値を1つ変えると変わる、名前の順を変えると変わる、bfloat16と0次元のテンソルを扱える。
8. run file（3節、4-7）：condごとの正しい例が通り、改め1の2つの規則（`bbar`の`n_hi`＝0でb_lo＞2,097,152を拒む。段階2のcondで`s2_mu0950_x1000`のように表にbatchの行がない組を拒み、どちらも終了コード2で何も作らない）を確かめ、要る欄の欠け・余計な欄・型の誤り・`production`での`check`・`patches_off`の`"lr"`を`bbar`・`replay`以外で使うこと、を拒む。`copy_env`の結果を、写しの`load_config`（段階3は`S3.load_config(env, argv=[…])`、段階2は`sweep.load_config`と`cbs.load_config`）に通すと、モード・水準・倍率・T・batch・step数が意図どおりになる（作り物の計画のJSONと、まだない`SWEEP_OUT`を使う）。`adapt`・`ramp`・段階2の`copy_env`が、段階3のledgerの`run_env`＋`path_env`（`adapt_up`・`simple`・`fixed`）と、pathの違いを除いて同じ。
9. 環境の確かめ（6-1の3）：`MUONH_*`・`SWEEP_*`があれば止まる、本番で`CUBLAS_WORKSPACE_CONFIG`があれば止まる、`deterministic`で`:4096:8`でなければ止まる。
10. 有限でないloss（6-2）：段階3の`FigcRecorder.eval`と段階2の包みに、NaNとInfを渡すと`FigcNonFinite`になり、`figc_launch.json`の内容にlossの値が入らない。有限なら止まらない。
11. lossを書かない守り（4-8）：鍵に`loss`を含むdictを書こうとすると止まる。`figc_launch.json`・`figc_lr.jsonl`・`figc_evals.json`の作り物の内容に、`loss`を含む鍵がない。
12. 計画のファイルのSHA-256（改め2）：`adapt`・`ramp`で、`figc_launch.json`の中身と起動の道具の画面の出力に、計画のファイルのSHA-256の値（作り物の計画で計算した値）が現れず、`figc_closed.json`にだけあり、その権限が600であること。`plan_sha256`の鍵を開くファイルに書こうとすると止まること。ほかのcondでは`figc_closed.json`を作らないこと。

## 9. 受け入れの条件と報告
1. `pytest tests/test_figc_launch.py`がすべて通る。既存の`tests/test_muonh_s3.py`・`tests/test_sweep37_adapt.py`・`tests/test_sweep37.py`も通る（変えていないことの確かめ）。
2. `git diff --stat main`に出るのが0節の5つの新しいファイルだけ。
3. 報告に書くもの：テストの出力（件数と所要時間）、2の出力、写しと読み込むファイルのSHA-256（6-2の記録に入る値）、このspecと違うことをした所（あれば理由）、実装の途中で分かった問い。
4. GPUでは走らせない（GPUの確かめは16-2）。jobを出さない。

## 10. このspecで決めないこと
- 確かめのjobの中身と合否の許容（16-2）。jobごとの短い確かめのstep数N、記録の道具、状態の道具、Anvilのjob、lossを閉じる方法（16-3）。投入の道具、run fileの書き手、A・`s3_steps.jsonl`からの点の列の取り出し、ずらしの値kの計算、`plan_path`の確かめ（16-4）。照らし合わせ・判定の表・図（16-5）。

## 11. 改め
### 改め1（2026-12-04 23:46 EST、ユーザーが承認）
- 何を：3節のrun fileの検査に2つの規則を足し、8節のテストの8に足した。
  1. `bbar`：並びのすべてのbatchが131,072以上2,097,152以下（`n_hi`＝0のときのb_loの上限が書き落ちていた）。
  2. 段階2のcond：`STAGE2`の`s2_mu<level>_x<mult>`の表に、そのbatchの行があること。
- なぜ：どちらも、検査を通っても写しが起動した後に止まる（`S3._forced`の範囲の規則、`track3_muonh_hparams.hparams`）。起動の前に止め、GPUの時間を使わないため。実装（`63fc8e7`）のレビューでClaude Codeが挙げた問い。
- 影響：予定のrun（水準0.929・0.975、b̄は約13万〜65万tokens）は、どちらの規則にも当たらない。変えるのは`load_run`の検査とテストだけで、起動の道具の動きと記録は変わらない。

### 改め2（2026-12-05 21:34 EST、ユーザーが承認）
- 何を：計画のファイルのSHA-256を、開いてよい`figc_launch.json`に書かず、閉じたファイル`figc_closed.json`（権限600）にだけ書く（3節の`run_dir`の規則、4-8、6-1の5、7節、8節の12）。
- なぜ：段階3は、θの入った計画のJSONのSHA-256を開くファイルに書かないと決めていた（決定108。spec 11-4a 62行、11-4c 61行、`track3_muonh_s3.py` 91〜93行）。計画のファイルは短いJSONで、θは小数の文字列なので、SHA-256からθの候補を当てはめて割り出せる恐れがある【推論】。このspecの下書き1は、それを`figc_launch.json`に書くとしていた（spec 16-2の決めることを詰める途中でチャットのClaudeが見つけた。16-2の決めることの記録のN1）。まだどのrunも走っていないので、漏れは起きていない。
- 影響：`figc_launch.json`の計画の欄は`plan_path`と`plan_key`だけになる。学習の計算、ほかの記録、終了コードは変わらない。

