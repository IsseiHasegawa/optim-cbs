# exp03 Track 3ベースライン

状態：準備中（2026-10-24作成）

## 目的
・ベースラインの論文の結果と一致する結果が、自分の環境でも得られるかを確認する
・LR・WDを調整して、十分に学習が進み妥当なloss*を得て、信頼できるベースラインを確立する
*目標lossは、全手法でTrack 3の目標の3.28未満。KL-SOAP-Wはさらに3.2761に近いこと。

## 決定事項（2026-10-24）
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
- [ ] 2. Modded-NanoGPTのコードに記録・途中経過の保存・LR scheduleの設定・seedを足し、計算が変わらないことを確かめる
- [ ] 3. KL-SOAP-WとSOAP-Wを組み込み、テストで正しさを確かめる
- [ ] 4. DangらのMuonW（3.2774）とKL-SOAP-W（3.2761）を再現し、SOAP-Wの出発点と1 runの時間を確かめる
- [ ] 5. LRを調整する
- [ ] 6. weight decayを調整する
- [ ] 7. LR schedule（WSDの減衰の割合）、warmup、SOAP-Wのβを調整する
- [ ] 8. 選んだ設定を3 seedで確定し、長沼さんに報告する

## 名前
・ledger：experiment=exp03
・W&B：entity hasegawa01-allegheny-college、project soap-cbs、group exp03-baseline-<段階>
・ブランチ：feat/10-<n>-<内容>

## 出典
・Track 3：https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_3_optimization
・Wenら：https://arxiv.org/abs/2606.16899
・Dangら：https://arxiv.org/abs/2610.08975
・Semenovら：https://arxiv.org/abs/2509.01440
