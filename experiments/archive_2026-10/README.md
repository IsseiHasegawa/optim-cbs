# archive_2026-10：使わなかった事前登録とspec（2026-10-28に移動）

- 何か：2026-10-26の午前（11:27〜11:29 EDT）に書いた、TODO4（MuonH、Track 3の記録#37）とTODO5（KL-SOAP-H、#19）の段階(a)（元のコードで1×を3本ずつ走らせ、公開記録と照合する）の事前登録と、その実装spec。
- 使わなかった理由：同じ日のメンターの返信（2026-10-26）で、まずMuonWのbatchごとの調整を行うことになり、保留した。2026-10-27に研究の前提が更新され（v2のドラフトとメンターの10/27の方針）、MuonHは流れM（todo9、spec 11-x）、KL-SOAP-Hは流れK（todo10、spec 12-x）で進めることになった。
- 一度もcommitされず、jobも投入していない。Bridges-2の作業ツリー`~/soap-cbs-repro`も作られていない（2026-10-28 10:04 EDTに確かめた）。
- 中の「事前登録」「決定」は2026-10-26時点のもので、今は効力がない。照合済みの事実（#37のコードのpathとSHA-256、公開logの値など）を引用するときは、このフォルダのcommitを書き、引用する側で照合し直す。
- 移したもの（中身は変えていない。SHA-256は移す前と同じ）：

| ファイル | 元の場所 | SHA-256 |
|---|---|---|
| `todo4.md` | `experiments/exp03_track3_baseline/todo/todo4.md` | `bc97a84479458e180a1ab00aa7d889a529994b4fe244eddcd6d3d3d70ecc4c4b` |
| `todo5.md` | `experiments/exp03_track3_baseline/todo/todo5.md` | `42e3d62001e1d28b829aed25234bb555cee6e39c962e9b8ecf8cdeb2e5f60bdc` |
| `10-4_repro37_19.md` | `specs/exp03/10-4_repro37_19.md` | `c747f44922332ab17d21fb4cbe9ef69bb6e7014526dec571b9e927f5e46f39e5` |

- 決定：2026-10-28 10:08 EDT、ユーザー（流れMのチャット）。
