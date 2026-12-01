# spec 11-4d-2a 付録D：正本の決め方（14節・G14・G15）とt*の後の順は、todo9.mdの節を正とする【2026-11-24 19:44 EST、ユーザーの承認。流れMのチャットのClaude】

- 位置づけ：確定の仕様`specs/exp03/11-4d-2a_muonh_s3_judge.md`（SHA-256 c49b131e…、ユーザーの承認 2026-11-22 18:41 EST）の付録。付録A（仕様の中）、付録B（`specs/exp03/11-4d-2a_muonh_s3_judge_addendum1.md`、SHA-256 37f3d463…）、付録C（`specs/exp03/11-4d-2a_muonh_s3_judge_addendum2.md`、SHA-256 71e704c2…）は変えない。
- 決め：14節の正本（170行）、G14（173・224行）・G15の当てはめ方と、t*の後の順・守ること・記録は、`experiments/exp03_track3_baseline/todo/todo9.md`の節「t*の後の判定の手順と正本の決め方」を正とする。正本の決め方は、比較実験の`todo12.md`の改定17の5・6（main 244f502）の日付と事実の規則にそろえた。spec 11-4d-2b（`specs/exp03/11-4d-2b_muonh_s3_describe.md`）の17節（246行）の順も、その節の2のとおりに改める。
- 変えないもの：`judge`（`scripts/track3_muonh_s3_judge.py`）と参照実装、付録A〜C、数えるrun・D・区間・判定・主の結論の規則、t*。
- 理由：14節とG14は、正しく動かないことの判断の基準、食い違ったときの正本、例外の期限、参照実装と正本の記録の順を書いていない。段階3は比較実験のMuonHのQ3でもあるので、正本の決め方を2つの事前登録で1つにし、決めをtodo9.mdの1か所に置いて、仕様からはそこを指す。
- 指し先（2026-12-01）：t*の後の正本の決め方・照らしの手順・値を開く時期は、`experiments/exp03_track3_baseline/todo/todo9.md`の節「正本の決め方と照らしの手順の日時の門」（merge a61b58f）による。
