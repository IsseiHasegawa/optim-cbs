# todo11/：TODO11（4.2の確認）の予測の計算一式（事前登録の一部、2026-10-28）

この中のファイルは、実データ（8,192系列のprobe）を測る前に作り、`todo11.md`と同じcommitで入れる。commitの日付が、予測と判定の規則が結果より前にあったことの証拠になる（CLAUDE.md 4.1）。中身は変えない。

| ファイル | 中身 | 作った環境・コマンド |
|---|---|---|
| `select_point.py` | 足す点の選び方（Q4の`q4_nc.py`と同じ定義で、35点のN-C 1024×D0の偏りを計算） | ユーザーのMacの共有VM（Python 3.10.12、numpy 2.2.6）。`python3 -I select_point.py logs/q4_2026-10-27 random select_random.json`（alignedも同じ）。入力はMacの`logs/q4_2026-10-27/`（gitignore）の合成の出力 |
| `select_random.json`・`select_aligned.json` | 35点の偏りと最大の点。要約（M1・最小・中央値・最大）が`logs/q4_2026-10-27/results/nc_<向き>.json`と全桁で一致することを確かめてある | 同上 |
| `rmodel42.py` | 合成のモデルで、2点の8,192系列のprobeと65,536系列の参照の値をシミュレーションする | クラウドのコンテナ（Python 3.13.18、numpy 2.5.3、1スレッド）。`python3 -I rmodel42.py <calib_<向き>.json> <向き> <batch tokens> <j> <TODO7のpoint json> 2 4 2026102803 rm_<向き>_B<batch>_j<j>.jsonl`（2回の繰り返し、Diは1回目の4つのprobe、乱数の種2026102803） |
| `rm_*.jsonl` | 上の出力（1行が1回の繰り返し） | 同上。`run_chainA.log`・`run_chainB.log`が実行の記録 |
| `analyze42.py` | 予測の比、範囲、変動係数、偏りの絶対値、Rの点検、外挿の予想をまとめる | 同上。`python3 -I analyze42.py <rm_*.jsonlのdir> select_random.json <1×のj=7のTODO7のjson> <4×のj=1のTODO7のjson> check42_predictions.json` |
| `check42_predictions.json` | 事前登録の予測（`todo11.md`の表の値の出所） | 同上 |

- 合成のモデル（`calib_<向き>.json`）は、Q4の文書4.1節（2026-10-27 20:41 EDT改定）の当てはめ。Gの向きの乱数（`default_rng(20261027)`）は、当てはめ（`calib.py`）と同じ順で引くので、同じGになる。
- 2つの繰り返しの差は0.05%以内（`rm_*.jsonl`の`d0_p*`）。
