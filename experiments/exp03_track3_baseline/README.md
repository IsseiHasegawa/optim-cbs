# exp03 Track 3ベースライン

状態：準備中（2026-10-24作成）

## 目的
（2026-10-25注記：この節のLR・WDの調整と、SOAP-W・KL-SOAP-Wを主に調べる方針は、長沼さんの指示（2026-10-24夜）で置き換えた。現在の計画はTODOの節を参照。）
・ベースラインの論文の結果と一致する結果が、自分の環境でも得られるかを確認する
・LR・WDを調整して、十分に学習が進み妥当なloss*を得て、信頼できるベースラインを確立する
*目標lossは、全手法でTrack 3の目標の3.28未満。KL-SOAP-Wはさらに3.2761に近いこと。

## 決定事項（2026-10-24）
（2026-10-25注記：この節のLR・WDの調整と、SOAP-W・KL-SOAP-Wを主に調べる方針は、長沼さんの指示（2026-10-24夜）で置き換えた。現在の計画はTODOの節を参照。）
・設定：Modded-NanoGPT Track 3（commit 4ea6b93）。GPT 12層・幅768・約162M、FineWeb 10B（GPT-2 tokenizer）、batch 524,288 tokens、3,250 step（1.70B tokens）、目標val loss 3.28未満。訓練はTrack 3のコードを使い、記録と途中経過の保存だけを足す
・ベースラインの論文：Wenら arXiv 2606.16899。数値の元はTrack 3の公開記録（KL-SOAP-H #19 3.2780、MuonW #12 3.2790）
・weight decay版の比較相手：Dangら arXiv 2610.08975 v2（査読前、コード未公開）。表11の512K：MuonW 3.2774、KL-SOAP-W 3.2761
・補助の参考文献：Semenovら arXiv 2509.01440（NeurIPS 2026）
・主に調べる手法：SOAP-WとKL-SOAP-W。違いは基底の作り方だけ（D1(ii)）。初期化はTrack 3の標準、補助AdamWはDangらの値から始める（D2 C）
・旧pilot（exp01）の結果は条件が違うため参考値として扱う

## 旧設定（exp01）との差分
CLAUDE.md §3（2026-10-24改定）に従い、設定は一括で切り替える。旧設定と新設定の結果の差を、どれか1つの項目のせいにはしない。

| 項目 | 旧設定（exp01） | 新設定（exp03） |
|---|---|---|
| モデル | 8層、幅384、6 heads、SwiGLU 1,024、RMSNorm、RoPE、biasなし、embeddingと出力層を共有、語彙50,257、P＝33,460,992 | Track 3のGPT：12層、幅768、6 heads（head_dim 128）、ReLU²のMLP 3,072、RMSNorm、RoPE、QK-norm、Linearにbias、embeddingと出力層は別、語彙50,304、約162M（ブロック約85M） |
| データ | FineWeb-Edu sample-10BT（revision 87f0914）、GPT-2 tokenizer、scripts/prepare_data.pyで作成 | FineWeb 10B（kjj0/fineweb10B-gpt2、GPT-2 tokenizer） |
| 評価 | dev全体（11,791系列）、1 runに200回、bf16 | Track 3のval先頭10,485,760 tokens（Track 3のコードの評価のまま） |
| batch | 16〜4,096系列の格子 | 524,288 tokens（512系列）に固定（ベースライン） |
| 訓練の長さ | 1×＝20P＝669,219,840 tokensと8× | 3,250 step（1,703,936,000 tokens） |
| 手法 | AdamW、SOAP（nikhilvyas/SOAP@a1e5535）、Muon（KellerJordan/Muon@f98f1ca）、KL-SOAP（KL-Methods@a02e622） | SOAP-W・KL-SOAP-W（Track 3の記録#19・#27のコードにweight decayを足したもの）。MuonWとKL-SOAP-Hは再現の確認 |
| 初期化 | scripts/train.pyの初期化 | Track 3の標準 |
| LR schedule | warmup W step＋一定＋最後の割合fで線形減衰 | WSD（warmup・減衰の割合は調整で決める） |
| weight decay | 各手法のupstreamの既定値（AdamW 0.1、SOAP・Muon・KL-SOAP 0.01） | 調整で決める（出発点はDangらの値） |
| gradient clipping | 全手法共通の閾値（exp01で決定） | なし（Track 3のコードにない） |
| 目標loss | pilotで決める予定だった | val loss 3.28未満（Track 3の規則） |
| 訓練コード | scripts/train.py（独自） | Track 3のtrain_gpt_simple.pyに記録と途中経過の保存だけを足す |

## TODO
終わったら [ ] を [x] にし、行末に（完了：日付、記録の場所）を書き足す。

- [x] 1. データを取得し、Track 3の基準コード（#36、`train_gpt_simple.py`、3,250 step、3.2787 n＝10）を、コードを変えずに再現する（3回。2026-10-24改定1でKL-SOAP-H・MuonWから変更）。事前登録：[todo/todo1.md](todo/todo1.md)（完了：2026-10-25、Track 3の比較式で公開記録と有意な差なし。3回の平均3.278980、todo/todo1.mdの結果の節）
- [x] 2. （改）#36の写しでbatchと学習の長さKを変えられるコード（途中経過の保存を含む）を作り、batch 1×・K＝3,250で元の#36と同じ計算になることを確かめる。データを103 shardまで取得する。事前登録：[todo/todo2.md](todo/todo2.md)（完了：2026-10-25、決定論モードで#36とビット単位で一致（job 49825460）、B_full 3.28046はTrack 3の比較式で公開記録と有意な差なし（job 49826830）。todo/todo2.mdの結果の節）
- [x] 3. #36（MuonW）のbatch別の到達step数K*を測る（固定レシピ、batch 524,288 tokensの1/4〜4倍、目標val loss 3.28）。事前登録：[todo/todo3.md](todo/todo3.md)（完了：2026-10-26、10本、27.09 SU。K*は1/4×〜4×で18,178、6,436、3,236、1,912、1,349 step。batchを2倍にしたときのstepの倍率が0.6を初めて超えたのは2×→4×（0.705）。protocol 2.2節の式では「このモデルではCBSを要約できない」。todo/todo3.mdの結果の節、results/todo3_*）
- [x] 8. MuonWのbatch別K*（Dangらのbatchごとの調整値、調整後）。事前登録：[todo/todo8.md](todo/todo8.md)。実施の順は3→8→4→5（完了：2026-10-27、10本、25.47 SU。再現の確認は5つのbatchすべてで合格。K*は1/4×〜4×で11,882、5,976、3,202、1,953、1,280 step。batchを2倍にしたときのstepの倍率は0.503、0.536、0.610、0.655で、0.6を初めて超えたのは1×→2×だが、その区間が0.6をまたぐ（誤差の範囲で決まらない）。todo/todo8.mdの結果の節、results/todo8_*、figures/todo8_kstar.png）
- [ ] 4. #37（MuonH）を1×で再現し、batch別の到達step数K*を測る（2026-10-28：段階(a)の事前登録は未投入のまま`experiments/archive_2026-10/`へ移した。MuonHはTODO9で行う）
- [ ] 5. #19（KL-SOAP-H）を1×で再現し、batch別の到達step数K*を測る
- [ ] 6. 図A（横軸batch、縦軸3.28に達するstep数）と数表を作り、長沼さんに報告する
- [ ] 7. 曲線に使う調整後のrunで、各optimizerに対応した推定量を測り、実測の折れ曲がりと照合する（2026-10-26 長沼さんの返信で、1×の公開設定のrunだけから変更）（2026-10-26改定、spec 10-5。改定前の文：「各手法の1×の公開設定のrunの途中経過から、batchを変えて短く学習させてCBSを推定する（図B。2026-10-25 長沼さんの返信を受けて追加。長沼さんが承認したのは「1×の公開設定のrunだけで、学習中に8回くらい、checkpointから分岐させて推定する」こと。保存点を全体の8等分にしたのは、こちらの判断（todo/todo2.md）。分岐のやり方はこのTODOで決める）」）。事前登録：[todo/todo7.md](todo/todo7.md)（MuonW分は完了：2026-10-27、TODO8の1回目の5本×8点、約6.6 SU。折れ曲がりは事前登録の規則で決まらず、予想r(b)が実測の95%区間に入る組は普通のGNS（McCandlishら）で4組中1組、核ノルムのGNS（長沼ら）で0組（どのbatchでも予想が出ない）。todo/todo7.mdの結果の節、results/todo7_*、figures/todo7_*。MuonH・KL-SOAP-Hは未実施）
- [x] 11. TODO11（4.2の確認）事前登録：[todo/todo11.md](todo/todo11.md)（完了：2026-10-28、job 49977153、約0.94 SU。主の判定は合格：8,192系列のprobeと65,536系列の参照の𝔅の比が、2点とも合成のモデルの予測の範囲に入った。分子の比は予測の1から外れた（−2.9%・−7.8%。8系列の小分けが近い系列の勾配の相関を取りこぼす、結果を見た後の探索）。実データの分散でもM2・M3は基準を満たす。todo/todo11.mdの結果の節、results/check42_*）
- [ ] 9. MuonH（流れM）：段階0（再現とpilot）・段階2（推定量の検証）・段階3（適応batch）。事前登録：[todo/todo9.md](todo/todo9.md)
- [ ] 10. KL-SOAP-H（流れK）：段階0（再現とpilot、Bridges-2）・段階2（推定量の検証、Bridges-2）・段階3（適応batch、Anvil）。事前登録：[todo/todo10.md](todo/todo10.md)
- [ ] 12. MuonW・MuonH・Muonの比較（WD、Hyperball、momentum）。段階1〜4。事前登録：[todo/todo12.md](todo/todo12.md)（段階1は合格：2026-11-04、job 50181561、ctl・B0〜B7・記録の値・記録の行の番号がすべてpass。todo/todo12.mdの段階1の結果の節、results/todo12_s1_check_j50181561.json。段階2は合格：2026-11-05、job 50255262、50255265〜50255269、MuonW・MuonHとも公開記録と有意な差なし〔統計量0.000095と0.000600、基準0.004〕、J3も合格。todo/todo12.mdの段階2の結果の節、results/todo12_s2_check.json。段階3-1〔Dangらの設定でLRを確かめる〕の事前登録：[todo/todo12.md](todo/todo12.md)の「段階3-1」の節、2026-11-05 10:43 ESTユーザー承認、spec 14-4。段階3-1の案C〔外側の点が要る8条件を、端の点の測り直しとともにAnvil AIで走らせる〕：[todo/todo12.md](todo/todo12.md)の「改定の記録」の改定7と改定8、spec 14-5。段階3-2・3-3〔3-1で選んだLRでの揺れと全バッチの到達step数〕の事前登録：[todo/todo12.md](todo/todo12.md)の「段階3-2・3-3」の節と「改定の記録」の改定10、2026-11-15 22:14 ESTユーザー承認、3-1のselectの前にcommit（c126fb9）。selectの出力のmとLRの照合：scripts/track3_cmp_s33_lr_match.py。段階3-2・3-3をAnvil AIで走らせる実装：spec 14-6〔specs/exp03/14-6_muoncmp_s33_anvil.md〕、todo12.mdの改定11）
- [ ] 13. E1：MuonHのmomentum βを広げる（TODO12の942・945。β＝0・0.8・0.9・0.95・0.99、1×・4×、DeltaAI）。事前登録：[todo/todo13.md](todo/todo13.md)（2026-12-01 11:38 ESTユーザー承認。設計の独立レビュー1回、事前登録の独立レビュー1回）
- [x] 14. Figure C：適応batchの学習曲線（seedつき。A・Constant 1/4×・1×・「大」・b̄（2値）・単純な増加・再生、μ＝0.929・0.975、Anvil）。事前登録：[todo/todo14.md](todo/todo14.md)（2026-12-04 12:42 ESTユーザー承認。設計の独立レビュー2回）（完了：2026-12-16、計画の78本がすべて数えるrunになり〔発散・欠け・走らせ直しなし〕、値は2026-12-16 21:32:23 ESTに開いた〔job 22783841、道具 97982a9〕。事前登録の答えは「この比べでは、Aがstepを減らしたことは検出されなかった」：A − b̄はμ＝0.975でAのlossが低く〔d̄ 0.00430、閾値0.00231〕、μ＝0.929で区別できなかった〔d̄ 0.00081〕。主の比べ〔4・7・8〕は別のデータの順〔9・10・11〕でも同じ語。results/todo14_open/tables.md、figures/todo14_figC.png、notebook 2026-12-16・2026-12-17）

2026-10-25改定：旧TODO2〜8（記録・途中経過の保存・seedの追加、SOAP-WとKL-SOAP-Wの組み込み、Dangらの再現、LR・WD・scheduleの調整、3 seedでの確定）は、長沼さんの指示（2026-10-24夜：#36を基準に固定し、KL-SOAPやMuonHを1つずつ比べ、共通のval lossに達するstep数をbatch別に測る。独自にLR・WDの探索を広げない）と、手順4の計画（2026-10-25 10:14 EDT承認）で置き換えた。

## 名前
・ledger：experiment=exp03
・W&B：entity hasegawa01-allegheny-college、project soap-cbs、group exp03-baseline-<段階>、手順4（TODO2以降）はgroup exp03-step4-todo<N>（CLAUDE.md 5節）
・ブランチ：feat/10-<n>-<内容>
・TODO12（MuonW・MuonH・Muonの比較、spec 14-x、2026-11-02決定）：W&B group exp03-step6-muoncmp-s<段階>、段階1のテストのjobのrun exp03-step6-muoncmp-s1_check_<sub-run>_j<jobid>、学習のrun exp03-step6-muoncmp-s<段階>_<テスト>_<手法>_B<batch tokens>_K<steps>_s<seed>_j<jobid>、job_type・ledgerのrole step6_muoncmp_s<段階>_<テスト>、ledgerのmethod <手法>_rec36・<手法>_rec37・<手法>_dang、job名 exp03-todo12-s<段階>-<テスト>、ブランチ feat/14-<n>-<内容>（CLAUDE.md 5節）
・TODO12 段階2（MuonWとMuonHの再現、spec 14-3、2026-11-04決定 T12）：<テスト>＝repro、run exp03-step6-muoncmp-s2_repro_<手法>_B524288_K3250_s<seed>_j<jobid>（最長61文字）、job名 exp03-todo12-s2-repro、W&B group exp03-step6-muoncmp-s2、ledgerのroleとjob_type step6_muoncmp_s2_repro、ledgerのmethod muonw_rec36・muonh_rec37、stage=2
・TODO12 段階3-1（Dangらの設定でLRを確かめる、spec 14-4、2026-11-05決定 U17）：<テスト>＝lr<β><点>（β：95・975・929、点：c・n1・p1・n2・p2）と照合用のdref（どちらも3-1専用）、run exp03-step6-muoncmp-s3_<テスト>_<手法>_B<batch tokens>_K<steps>_s0_j<jobid>（最長64文字【計算：8桁のjob id】）、job名 exp03-todo12-s3-<テスト>、W&B group exp03-step6-muoncmp-s3、ledgerのroleとjob_type step6_muoncmp_s3_<テスト>、ledgerのmethod <手法>_dang、stage=3、seed_role development
・TODO12 段階3-1の切り替え（E1、spec 14-4の改定1 R9）：`scripts/track3_cmp_s31.py switch-check`の前に`git fetch origin`する（commitがなければexit 2で止まる。`switch-check`は自分ではfetchしない）
・TODO12 段階3-1の案C（Anvil AI、spec 14-5、todo12.mdの改定7・8）：W&B group exp03-step6-muoncmp-s3-anvil。偏りのない確かめの公開記録の設定のrunは<テスト>＝anvrec（run exp03-step6-muoncmp-s3_anvrec_<muonw|muonh>_B524288_K3250_s0_j<jobid>、job名 exp03-todo12-s3-anvrec、ledgerのmethod muonw_rec36・muonh_rec37、seed_role check）。端の点の測り直しAは、Bridges-2の端の点Bと同じテスト名・同じ識別で、ledgerのcluster（anvil）、ledgerの置き場所（Anvilの$PROJECT/ledger/runs）、job idで分ける。Anvilのrunの無効の印は、理由の頭を[caseC:D3a]・[caseC:div]・[caseC:rerun]のどれかにする。job名・run・ledgerのroleとjob_typeのほかの形は段階3-1と同じ（CLAUDE.mdの行はspec 14-5のmergeの後に別のbranchで足す）
・TODO12 段階3-2・3-3（Anvil AI、spec 14-6の3節、todo12.mdの改定10の(7)と改定11の(2)）：

| もの | 本番（6本と再投入） | 確かめのjob |
|---|---|---|
| job名 | `t12s33-<label>`、再投入は`t12s33-<label>r<n>`（label：w1・h1・w2・h2・w3・h3、n≧1） | `t12s33-check` |
| テスト名（`T12_TEST`） | β0.95は`q95`、β0.975は`q975`、β0.929は`q929`（3-2のseed 2・3も`q95`） | `chk` |
| ledger | `$PROJECT/ledger/runs_t12s33` | `$PROJECT/ledger/runs_t12s33_check` |
| driverの記録 | `$PROJECT/ledger/t12s33_plan/<job名>_j<job id>.jsonl` | `$PROJECT/ledger/t12s33_check_plan/…` |
| runの親 | `$PROJECT/runs/exp03/t12s33/<job名>_j<job id>_r<NNN>/` | `$PROJECT/runs/exp03/t12s33_check/…` |
| runのフォルダ | `<runの親>/<job名>_j<job id>/run` | 同じ形 |
| runごとの出力 | `<runの親>/copy.out` | 同じ形 |
| 保存点 | `$PROJECT/checkpoints/<run_id>/step%06d.pt` | 同じ |
| W&B | project `soap-cbs-t12s33`、group `exp03-step6-muoncmp-s33-anvil` | 同じproject、group `exp03-step6-muoncmp-s33-check` |
| 外側のjobのSlurmの出力 | `logs/<job名>-<job id>.out`（cloneの中） | 同じ形 |

　run_idは段階3-1と同じ形（`exp03-step6-muoncmp-s3_<テスト>_<手法>_B<batch tokens>_K<steps>_s<seed>_j<jobid>`、最長63文字【計算：9桁のjob id】）、ledgerのroleとjob_typeは`step6_muoncmp_s3_<テスト>`、ledgerのmethodは`<手法>_dang`、stage=3、ledgerの欄`t12s33`（kind、job_label、resume_n、run_serial、point、purpose、LRの表のcommitとSHA-256、s(b)の表のSHA-256、記録のファイルと行）と`code_sha256_t12s33`。<NNN>はjobの中のrunの通し番号（001から）。人がrunを指すときは、Kを含むrun_idでなく取っ手（job id、通し番号）を使う。
　W&Bの表示の名前は取っ手の`t12s33-<label>[r<n>]-j<job id>-r<NNN>`（Kを含まない）。W&Bのidとledgerの`wandb_run_name`はrun_idのまま（spec 14-6の7節）。artifactの名前も`<run_id>-files`のまま（Kを含む。W&Bのprojectを開かなければ見えない。spec 14-6の20-2 K7）。
　ledgerの`t12s33.purpose`：first、s32（3-2のseed 2・3）、krule、div_retry、fail_retry、stop_retry（`unstop`で解いたrunの枠の走らせ直し、spec 14-6の20-1）、check。3-2の枠（S2・S3）のrunは、`purpose`が`s32`のものだけでなく、その`fail_retry`・`div_retry`・`stop_retry`もある。どの枠のrunかは、driverの記録の「前」の行の`slot`（F、S2、S3、K<n>）で知る（計画のモジュールの`origin_purpose`は`retry_of`で`fail_retry`をたどるだけで、seedの違う`stop_retry`・`div_retry`はたどれない。spec 14-6の21-2）。確かめのjobのseedは、`runs_t12s33_check`にすでにある同じ手法のrunの数＋1（spec 14-6の20-1の1。出し直しても同じ識別にならない）。
　compileのcache：数えるrunと発散したrun（U9の例外を除く）の`inductor_cache`・`triton_cache`は、runの後にdriverが消す（spec 14-6の9-4、2026-11-16 08:03 ESTユーザー承認）。ledgerの`cache_dirs`は、消したフォルダを指したまま残る。
・TODO13（E1、spec 15-x、2026-12-01決定）：W&B group exp03-step7-e1beta、run exp03-step7-e1beta_<テスト>_muonh_B<batch tokens>_K<steps>_s<seed>_j<jobid>、job名 exp03-todo13-<テスト>、ledgerのroleとjob_type step7_e1beta_<テスト>、ledgerのmethod muonh_dang、ブランチ feat/15-<n>-<内容>、Macの作業ツリー ~/Documents/soap-cbs-e1、DeltaAIの作業ツリー ~/soap-cbs-e1（別のclone、pullだけ）。<テスト>の形はspec 15-1で決める（CLAUDE.md 5節）

## DeltaAIの注意（TODO13、spec 15-1）
・作業ツリー：DeltaAIでは`~/soap-cbs-e1`（別のclone、pullだけ）の根から出す。E1のjobが走っているか待っている間はpullしない。Macでは`~/Documents/soap-cbs-e1`で編集する（CLAUDE.md 10節）。テスト名の形（`chkrec`・`chkdref`、`lr<β><点>`、`k<β>`、`sg<β>`、`t<β><点>`）はspec 15-1の2節と`scripts/track3_e1_names.py`。
・`$PROJECT`：DeltaAIでは既定で設定されない。投入するshellで`export PROJECT=/work/hdd/bjyc/ihasegawa`とする（投入のスクリプトは`PROJECT`がなければ拒む。jobには`--export=ALL`で渡る）。
・置き場所：E1のledgerは`$PROJECT/ledger/e1/runs`だけ。`scripts/track3_e1_ledger.py`は、ほかの`--ledger-dir`（TODO12の`$PROJECT/ledger/runs`、`$PROJECT/q2`・`$PROJECT/q2_transfer`の下を含む）をどのsub-commandでも拒み、`invalidate`も拒む（無効の印の規則はspec 15-2で決める）。runのフォルダは`$PROJECT/runs/exp03/e1/<job名>_j<jobid>/`、確かめの値は`$PROJECT/e1/dcheck/`。最初の投入の前に`mkdir -p $PROJECT/wandb $PROJECT/runs/exp03/e1 $PROJECT/ledger/e1/runs $PROJECT/e1/dcheck`。
・投入の前の確かめのjob（spec 15-1の5節）：Terminal 5、`~/soap-cbs-e1`の根、投入するcommitで、`mkdir -p logs`（`logs/`はgitignoreでcloneにない）の後に`sbatch checks/deltaai_e1_job_check/deltaai_job_check.sbatch`。最後の行が`CHECK PASSED`なら通る。ledgerを作らず、判定にも使わない。
・投入（spec 15-1の6節）：同じ所で`DRY_RUN=1 bash experiments/exp03_track3_baseline/todo13_deltaai_submit.sh dcheck`を走らせ、確かめと`sbatch`の行を見てから、`DRY_RUN`なしで走らせて`yes`と答える。HEADがorigin/mainに入っていない、cleanでない、R7の変数か、jobが入力として読む変数（`CMP_*`・`T12_*`など）がshellにあると拒む。E1のjobは投入のスクリプトだけで出し、手で`sbatch`しない。
・判定（spec 15-1の7節）：2本が終わったら、同じ所で`/projects/bjyc/ihasegawa/envs/soap/bin/python scripts/track3_e1_dcheck.py judge --out $PROJECT/e1/dcheck/todo13_dcheck.json`。`status`はledgerの状態だけを出す。`judge`は`INCOMPLETE`なら何も書かず、どのファイルも上書きしない。値のない`todo13_dcheck.json`をMacの`experiments/exp03_track3_baseline/results/todo13_dcheck.json`に写してcommitする（DeltaAIの作業ツリーには書かない）。
・値を出さない決まり（todo13の12節）：DeltaAIの確かめは、合否と食い違った項目の名前だけを見る。`$PROJECT/e1/dcheck/dcheck_values.json`（lossの値とd）は、E1の値を開くまで開かず、commitしない。
・数える条件（版、GPUの名前、pip freezeのSHA-256、`SLURM_CLUSTER_NAME`、manifest）は`todo13_deltaai_train.sbatch`の期待の値のまとまりにあり、判定の道具もそこから読む。GPUのdriverはAnvilと違うが、誤りに数えず記録する（spec 15-1の1-2）。

## Anvil AIの注意（TODO12 段階3-2・3-3、spec 14-6）
・投入はTerminal 4（Anvilのログインノード、`~/soap-cbs-t12s33`の根）で`todo12_s33_anvil_submit.sh`から。Anvilの`~/soap-cbs-t12s33`では、t12s33のjobがqueueにある間はpullしない。
・道具（`scripts/track3_cmp_t12s33.py`の`status`・`unstop`・`invalidate`・`redact-log`・`plan-check`）は、jobを走らせる`~/soap-cbs-t12s33`でなく、道具のclone `~/soap-cbs-t12tools`で走らせる（spec 14-6の18節の6、20-2 K14）。
・道具の第2段（spec 14-6の22節）：`redact-log --job <id> --serial <NNN> [--track3]`はrunの`copy.out`（`--track3`ではTrack 3のlog）を、`redact-log --outer --job <id>`は外側のjobのSlurmの出力を、値を伏せて出す（`loss`を含む行を除き、数字を`<n>`に替え〔`exit`・`exit code`・`returncode`・`signal`の後とtracebackの行番号は残す〕、2回目以後の同じ行を出さない〔tracebackの中は除く〕。最後は「除いた：あり／なし」の2行だけで、行の数は出さない）。同じtracebackのまとまり（数字を替えた後の行の並びが同じもの）が2回目以後に出たら、まとまりを丸ごと出さない（spec 14-6の22-1の4）。`plan-check --label <label>`は、そのlabelのrunごとに、記録・ledger・計画（計画のモジュールと、jobのcommitの13節のJSON・0節のファイル）が合うかを、取っ手と`ok`・`mismatch: <項目>`・`ledger missing`だけで出す。どちらもファイルを書かず、ledgerを変えない。
・解析の道具（spec 14-8、`scripts/track3_cmp_t12s33_fit.py`）：道具のclone `~/soap-cbs-t12tools`（clean）の根で`PROJECT=$PROJECT $PROJECT/envs/soap/bin/python scripts/track3_cmp_t12s33_fit.py --out-dir <作業ツリーの外の、ないか空のフォルダ> [--check-inputs]`。本番は2026-11-26 04:59Z（11/25 23:59 EST）を過ぎ、`squeue -u $USER`に名前が`t12s33-`で始まるjobもcommentの2語目が`t12s33`のjobもないときだけ入力を読み、それ以外は何も開かずに`t12s33 fit: refused: <理由>`の1行でexit 2（todo12.mdの改定13の3）。`--check-inputs`は確かめのjobの記録（`runs_t12s33_check`・`t12s33_check_plan`）だけを読み、いつ走らせてもよい。書くのは`t12s33_runs.csv`・`t12s33_kstar.csv`・`t12s33_result.json`・`t12s33_q2_input.json`（Q2の`aggregate`が読む）。印の一覧は`results/todo12_s33_marks.json`（足すときは改定の記録に書く）。
・Q2の道具（spec 14-7の1部、`scripts/track3_cmp_q2.py`）：`select`は3-3の記録とledgerから14の組を選び、`$PROJECT/q2/select/<組>.json`を書く（画面は組ごとに`<組> selected`か`<組> not yet`だけ）。`check-groups --ledger-dir <dir> --ckpt-dir <dir>`は段階1のB6の4手法の確かめの組`q2chk_<手法>`を書く。`status`は組ごとに`<組>: selected yes|no, points measured <n> of 8, stopped yes|no`だけを出す（確かめの組は`of 1`）。どれもK・値・パスを画面に出さない。driver（`scripts/track3_cmp_q2_probe.py`）の画面は`q2 <組> j<j> ok <秒>`・`q2 <組> stop: <符号>`・`q2 <組> end`だけで、ほかはlog（`$PROJECT/q2/logs/`）とledger（`$PROJECT/ledger/runs_q2/`）に書く。
・Q2の確かめのjob（spec 14-7の2部a）：投入は`$HOME/soap-cbs-q2`の根で`bash experiments/exp03_track3_baseline/todo12_q2_submit.sh <deltaai|anvil> check`、終わりを待つ測り直しは、そのjob idで`… <deltaai|anvil> check2 <job id>`（`--dependency=afterany`。driverが`q2chk_muonh_r1`に書く）。投入の前に、作業ツリー（根・clean）、`uname -m`、`$PROJECT/q2/select/`の組の中身、表のPythonを確かめ、`sbatch`の1行を出して`yes`を待つ（`DRY_RUN=1`は確かめと1行だけ）。jobのスクリプト`todo12_q2_job.sbatch`はDeltaAIとAnvilで同じで、環境（`pip freeze`のSHA-256、torch・CUDA・cuDNN・NCCL・tritonの版、GPU）を照らしてから、組ごとに`torchrun --standalone`でdriverを走らせる（1つの組が止まっても次へ進む）。jobの出力（`logs/q2-check[2]-<job id>.out`）は、`q2 job: …`の行、driverの画面の行、`q2 <組> torchrun exit <n>`だけ。torchrunの標準エラーは`$PROJECT/q2/logs/<組>_j<job id>.torchrun.log`、`module list`などは`$PROJECT/q2/logs/q2job_j<job id>.env.log`へ。
・`check-report`（spec 14-7の2部a、`scripts/track3_cmp_q2.py`）：`$PROJECT/q2/points/q2chk_<手法>[_r<n>]/j1.json`と`$PROJECT/ledger/runs_q2/q2chk_<手法>_j*.json`だけを読み（`q2chk_`で始まらないファイルとフォルダは開かず、数えず、名前も出さない）、組ごとの記録、4組の照らし（行列の名前と形、区画0のSHA-256、1点の時間の最大と25 GPU時間の規則）、`muonh_up`の計算し直し、2回目（`q2chk_muonh_r1`）との差、決めの5-2のP6の(1)〜(4)を出す。4組の記録がそろわなければexit 2（足りない組の名前を出す）、そろえば判定がnoでもexit 0。
・Q2の本番の道具（spec 14-7の2部b、`scripts/track3_cmp_q2.py`）：`select --final`（Anvil、道具のclone）は、2026-11-26 04:59Z（11/25 23:59 EST）を過ぎ、`squeue -u $USER`に3-3のjobがないときだけ、14組を最後まで見て選び（runが変わった組と選べない組は`<組> not selected: <理由>`）、`$PROJECT/q2/select/_final.json`を書く（すでにあれば同じ組かを照らすだけ）。`stage-transfer`（Anvil）は、選ばれた組の中身と`_final.json`を`$PROJECT/q2_transfer/select/`へ写し、保存点を`$PROJECT/q2_transfer/checkpoints/<run_id>/`へhard linkし、`manifest.json`を書く（hard linkが拒まれたら`folders.txt`を書いてexit 1。そのときはGlobusで`q2_transfer`とそのrunのフォルダを写し、DeltaAIで`localize --ckpt-dir $PROJECT/checkpoints`）。`localize --from <dir> [--ckpt-dir <dir>]`（DeltaAI、aarch64）は、組ごとに保存点の大きさとSHA-256を照らし、パスを読み替えた中身（`localized`つき）を`$PROJECT/q2/select/`に書く（すでにある組はハッシュを計算し直さない）。画面は組の名前と`selected`・`staged`・`localized`・`already`・`refused: <理由>`・`not selected`だけ。
・Q2の本番の投入（spec 14-7の2部b）：`$HOME/soap-cbs-q2`の根で`bash experiments/exp03_track3_baseline/todo12_q2_submit.sh deltaai check3`（本番の前の確かめ、job名`q2-check3`、`--time=00:30:00`、門なし）と`… deltaai run`（本番）。どちらもDeltaAIだけ（Q2の場所。anvilは拒む）で、DRY_RUNでないときは`$PROJECT/q2/submit.lock`の鍵を始めから終わりまで持つ（鍵がすでにあれば拒む。2つの端末から同じ組を2本出さないため）。`run`は道具の`submit-plan <cluster>`（読むだけ）が、時期（CUTOFFの後、2026-12-01 04:59Zまで）、`_final.json`と中身（DeltaAIでは`localized`つき）、組の測りとledger、`$PROJECT/q2/submit_log.jsonl`、`sacct`（30 GPU時間の上限、使った時間で数える）から、出す組（job名は組の名前、`--time=01:31:00`、測り直しと飛ばすjも規則だけで決める）と状態（`settled`・`closed`・`open`）を決め、`yes`の1回で順に出し（組ごとのsbatchの前に期限を照らし直す）、出したjobを`submit-log --submitted`で投入の記録に足す。期限の前は、選ばれた組に`localize`でまだ直せるもの（中身がない、`localized`がない、鎖が切れている）があれば状態は`open`のまま。状態が`settled`か`closed`なら`submit-log --settle`がその行を1回だけ書く。jobのスクリプトの`run`は`Q2_GROUP`の1組だけを測る（`Q2_SKIP_J`があれば`--skip-j`）。driverは`localized`のある中身では選び直しをせず、`_final.json`との鎖を照らす（`--cluster deltaai`のときだけ。ledgerに`reselect: "skipped (final)"`）。`BLOCK0_SHA256`は確かめのjobの値。
・Q2の集計（spec 14-7の1部の追加、`scripts/track3_cmp_q2_aggregate.py`）：Anvilのloginノード、道具のclone `~/soap-cbs-t12tools`（clean、14-8の本番の出力をcommitしたmain）の根で`PROJECT=$PROJECT $PROJECT/envs/soap/bin/python scripts/track3_cmp_q2_aggregate.py aggregate --measured $PROJECT/q2_deltaai --t12s33 <14-8の出力をcommitした`results/`の下のフォルダ> --out-dir <作業ツリーの外の、ないか空のフォルダ>`（`--measured`は、DeltaAIの`$PROJECT/q2/`と`$PROJECT/ledger/runs_q2/`をGlobusで戻した、`$PROJECT`と同じ形のフォルダ）。2026-11-26 04:59Zを過ぎ、`squeue -u $USER`に3-3のjobがなく、作業ツリーがcleanで、14-8の2つの出力がHEADで追跡されて同じバイトで、Anvilの`_final.json`と戻した`_final.json`が同じバイトで、戻した`submit_log.jsonl`に`settled`か`closed`の行（deltaai）がちょうど1つあるときだけ、3-3の14組の点の記録と測りのledgerを読む。それ以外は何も開かずに`aggregate: refused: <理由>`の1行でexit 2（todo12.mdの改定14の3）。書くのは`q2_aggregate.json`・`q2_points.csv`・`q2_levels.csv`・`q2_comparisons.csv`・`q2_summary.txt`・`manifest.json`（時刻を入れないので、同じ入力なら同じバイト。最初の出力は`results/todo12_q2/`にcommitする、改定14の13）。`upload --from <aggregateの出力>`（`WANDB_DIR`が要る。出力が`manifest.json`と合わなければ拒む）は、出力のファイルだけを読み、W&Bのproject `soap-cbs-t12q2`に、測りごとのrunとまとめのrunを`resume="never"`で送る（送り終えたrunのidを`$WANDB_DIR/q2_upload_<q2_aggregate.jsonのSHA-256の先頭8>.jsonl`に足し、走らせ直すとそのrunを飛ばして続きから送る。そこにないidのrunがW&Bにすでにあれば止まる）。
・TODO12の図と表（spec 14-9の実装1・2、`scripts/track3_cmp_t12_figures.py`）：Macの図のclone `~/Documents/soap-cbs-figs`（clean）の根で`.venv-figs/bin/python scripts/track3_cmp_t12_figures.py t12s33|all --out-dir <作業ツリーの外の、ないか空のフォルダ> [--s33-run <n>] [--q2-run <n>]`。読むのは`results/`の直下の14-8の4つ（出し直しは`results/t12s33_r<n>/`）だけで、作業ツリーがcleanでない、入力がHEADにない、入力がHEADと違う、14-8の確かめの出力のどれかなら、入力の中身を使わずに`t12 figures: refused: <理由>`の1行でexit 2。書くのは`t12_fig_A`・`t12_fig_F1`〜`t12_fig_F4`（PDF・PNG・`_caption.tex`・記録のJSON）、`t12_table_T1`〜`T6`・`T8`（CSVとLaTeX）、`t12_record_t12s33.json`（出し直しは名前に`_r<n>`）。重なりの確かめ（`scripts/track3_fig_overlap.py`）が1件でも見つければ、図を書いてexit 1。日本語の文字列の訳は`scripts/track3_cmp_t12_strings.py`の表だけから取る。`all`（実装2、spec 14-9 改訂2）は、さらに`results/todo12_q2/`の`aggregate`の6つ（出し直しは`results/todo12_q2_r<n>/`）を読み、`manifest.json`が読む14-8の2つと出力の5つを指していなければ`inputs disagree`、`manifest.json`の`head`の`aggregate`のソースの定数が道具の定数と違えば`aggregate constants differ`（そのcommitがcloneになければ`aggregate constants unknown`）で拒む（`aggregate`は読み込まず、`ast`で読む）。書くのは`t12s33`のすべてに加えて`t12_fig_main`・`t12_fig_F5`〜`F7`（F7は`sigma_hat_tables`があるときだけ）、`t12_table_T7a`〜`T7d`（T7aは`longtable`）とT8のQ2の分、`t12_record_all.json`（出し直しの名前は、`--s33-run <n>`で`_s33r<n>`、`--q2-run <m>`で`_q2r<m>`、spec 14-9 改訂2.1）。
・3-3のrunの無効の印と止めの解除は、道具（`invalidate`・`unstop`、取っ手で指す）だけで行う。凍結したledgerの`invalidate`（jobのrunをすべて印す）と`scripts/track3_cmp_ledger_anvil.py invalidate`は使わない。無効の印の理由の頭は`[t12s33:A]`で、そのrunのjobか同じlabelのjobがqueueにある間は拒まれる。
・区分Aの無効の印を付けたrunを`unstop`で解くと、`resume`はその枠を新しいseed（11〜20）の`stop_retry`で走らせる。todo12.md 707行の「同じ計画で走らせ直し」とseedが違う点は、区分Aの改定のときに扱う（spec 14-6の21-2）。
・`unstop`は、組の止め（D4・U9）のrunと、jobを止めたrun（logが読めない・treeが変わった・そのほか、9-4の分け方2・5・9）を受け付け、記録の行に種類を書く。解いていないrunがある間、その組（D4・U9）かそのlabel（2・5・9）の`resume`は始まらない（`resume-summary`では「止めで終えた・解除待ち」）。解いた後の`resume`は、そのrunの枠を同じK・次のseed（11〜20）・同じ保存点で走らせ直す（`stop_retry`）。解いたrunは数えない（spec 14-6の20-1の2、改定11の(12)）。
・`resume-summary`（投入のスクリプトの`resume`が出す）の種類は5つ（spec 14-6の21-3、2026-11-16 15:05 ESTユーザー承認）：「落ちたrunの走らせ直し」、「止めで終えた・解除待ち」、「未完了」（障害で同じ識別の3本が落ちた・`train_precheck`が拒んだ）、「確かめ未了」、「そのほか（続き・済み）」（Kの規則で続く点、`decide`の終わりの状態で終えた点、時間で終えた点、発散〔seedを使い切った〕で終えた点、まだKの規則に入っていない点）。時間で終えたかどうかと`decide`で終えたかどうかは、lossから作ったKや判定によるので、点ごとに見せない（todo12.md 866行）。
・`status`でjobの終わりが`job_stop`なのに「runs that stopped a job」が`none`のとき（続けて2本落ちた、lockを別のjobが持っていた、`unstop`の記録が読めない、driverの例外など）は、道具の第2段の`redact-log`で`copy.out`の理由を見てから`resume`する（spec 14-6の21-2）。USR1・打ち切りの後に終わったstep K未満のrunは「時間」なので、この一覧に出ない（21-2 K4）。
・`all`の6本の`sbatch`が途中で失敗したとき（spec 14-6の21-1の3、2026-11-16 12:15 ESTユーザー承認。投入のスクリプトは変えない）：
  1. `all`の前に、`~/soap-cbs-t12s33`の根で`DRY_RUN=1 bash experiments/exp03_track3_baseline/todo12_s33_anvil_submit.sh all 2>&1 | tee ~/t12s33_all_dry_run.txt`とし、出力をcloneの外のファイルに保存しておく（6本の`DRY_RUN: sbatch …`の行が入る。cloneの中に置くと作業ツリーがcleanでなくなり、`all`が拒まれる）。
  2. 途中で失敗したら、`squeue -u $USER -o "%i %j %T"`で出たjobを確かめ、チャットに諮る。
  3. 諮った後に、`git log -1`でHEADが1のファイルの`SUBMIT_COMMIT=`と同じことを確かめてから、1のファイルの残りのlabelの行を、その順に、`~/soap-cbs-t12s33`の根で、頭の`DRY_RUN: `を除いて手で出す。
・3-3のjobがすべてqueueからなくなるまで、ledger（`runs_t12s33`）、driverの記録（`t12s33_plan/`）、runの親とrunのフォルダ、`copy.out`、`$PROJECT/checkpoints/`の一覧、`$PROJECT/wandb/`の3-3のrun、本番の外側のjobのSlurmの出力（`logs/t12s33-*`）、W&Bのproject `soap-cbs-t12s33`を開かない（todo12.md 866行、spec 14-6の19節）。見るのは道具の`status`の出力だけ。
・W&Bの送り直し：送れなかったrun（ledgerの`wandb_status`が`ok`でない）は、3-3のjobがすべてqueueからなくなった後に、`~/soap-cbs-t12s33`の根で`WANDB_DIR=$PROJECT/wandb $PROJECT/envs/soap/bin/python scripts/track3_cmp_t12s33_upload.py $PROJECT/ledger/runs_t12s33/<run_id>.json`を1本ずつ走らせる（`ok`のrunは送り直さない、exit 2）。

## Anvil AIの注意（TODO12 段階3-1の案C、spec 14-5）
・AnvilではGPU1枚・1時間で1 SU（CLAUDE.md 4.2節の「H100は経過×2」はBridges-2の値）。
・Anvilの~/soap-cbs-muoncmpでは、案Cのjobがqueueにある間はpullしない。
・Anvilの3-1のrunの無効の印は、包み（`scripts/track3_cmp_ledger_anvil.py invalidate`）だけで付ける。元の`scripts/track3_cmp_ledger.py invalidate`は理由の頭を確かめないので使わない。
・Bridges-2に残った8本（job 50331360〜50331366、50331394）：Bridges-2が戻ってqueueに残っていれば時間の理由でscancelする。走っていたら、記録を消さずに「案Cで置き換えたため3-1に使わない」の印を付ける。そのOとAnvilのOの比較は記録だけに使ってよい（改定7の(8)）。

## 出典
・Track 3：https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_3_optimization
・Wenら：https://arxiv.org/abs/2606.16899
・Dangら：https://arxiv.org/abs/2610.08975
・Semenovら：https://arxiv.org/abs/2509.01440
