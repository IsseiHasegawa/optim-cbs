"""exp03 TODO12, spec 14-9 sec. 3 and 3-2 (revision 1): the Japanese strings of the 14-8 and aggregate outputs and
their English forms for the figures and tables. The tables are fixed before the values are seen; a string they do not
cover is written "other (see record)" and listed as unmapped in the record, never translated after the fact.

Inserted values (sec. 3-2): {X} a pair name (r(1/4) or r(1/4x), written ¼×→½×); {pairs} pair names joined by ", "
(each written so; なし is "none"); {n} a whole number; {job} a job id; {q} a quantity name (kept); {m} a method
(written MuonW, Muon1, MuonH, Muon2); {b} the digits of a beta (975 is written 0.975); {s} and {slot} English names
(kept; なし is "none"); {rest} kept as it is; {tr} translated by these tables (if it cannot be, the whole string is
"other (see record)"); {name} a comparison name; {kind} a kind of the list of marks (translated).

The ways of reading (sec. 3-2): 1. a string without Japanese is kept; 2. a pair name alone is written ¼×→½×; 3. a
leading run handle "(job <id>, serial <n>) " is kept and the rest translated; 4. sentences joined by 「。」 are
translated one by one and joined by "; "; 5. parts joined by "; " likewise; 6. a reason "<batch>x <state>" is
"¼× <state>" and "<method>_<beta>_<tokens> <state>" is "MuonW β 0.975 ¼× <state>" (the state by sec. 3's table);
7. reasons of rule 6 joined by ", " are translated one by one and joined by ", ". In 4, 5 and 7 one part that
cannot be translated makes the whole string "other (see record)".

Sec. 3-3 (revision 2) adds aggregate's words and forms, the inserted values {g} (a group q2_<method>_<beta>_s<n>,
written "MuonH β 0.975 seed 1"), {dir} and {mag} (the five words of the direction and the two of the factor only) and
{k} (a count, 1 or 2), and two ways of reading: 8. inside 出ない（…）, the items are cut only at a 、 followed by q2_
(one or two items, each "{g}を使わない：{tr}"); 9. the counts in the brackets of 向き and 倍率 are one or two items.

Spec 14-9 revision 3 and 3.1 (sec. 16) add, apart from these tables, the words of the figures and their captions:
FIG_WORDS (old English -> new), the word steps applied after it, the Terms with the names that put each in, and the
one-liners of † and ‡. The translation tables above are not changed by them.
"""
import re
from fractions import Fraction

OTHER = "other (see record)"
X1_TOKENS = 524288
METHOD = {"muonw": "MuonW", "muon1": "Muon1", "muonh": "MuonH", "muon2": "Muon2"}
HOW = {"tested": "LR tested", "interpolated": "LR interpolated", "from_beta": "LR from β"}

# Sec. 3's table, one row per Japanese form (a row of the spec with "/" is split into its forms)
ROWS = (
    ("同定", "identified"),
    ("未同定", "unidentified (unbounded CI)"),
    ("当てはめ不能", "fit not possible (slope ≥ 0)"),
    ("はさめず", "not bracketed"),
    ("はさめず（届かず）", "not bracketed (did not reach 3.28)"),
    ("誤りで無効", "invalid (error)"),
    ("時間で走らず", "not run (time)"),
    ("発散", "diverged"),
    ("確かめ未了", "check pending"),
    ("止めた組の点", "pair stopped"),
    ("未完了", "incomplete"),
    ("出ない", "not available"),
    ("範囲の外", "out of range"),
    ("決まる", "decided"),
    ("決まらない（小さいバッチの組が欠けている）", "undetermined (smallest-batch pair missing)"),
    ("決まらない（{X}より上の組が欠けている）", "undetermined (pairs above {X} missing)"),
    ("誤差の範囲で決まらない", "undetermined within error (a CI crosses 0.6)"),
    ("誤差の範囲で決まらない（区間が作れない組がある）", "undetermined within error (a pair has no CI)"),
    ("測った範囲（4×まで）で0.6を超えない", "no pair above 0.6 up to 4× (rule result)"),
    ("{X}までの組は0.6以下", "pairs up to {X} are ≤ 0.6"),
    ("区別できない", "not distinguishable"),
    ("区別できない（区間なし）", "not distinguishable (no CI)"),
    ("区別できるが格子の偏りの範囲", "distinguishable, within LR-grid band"),
    ("区別できる（帯の上）", "distinguishable (above band)"),
    ("区別できる（帯の下）", "distinguishable (below band)"),
    ("{name}の効果（帯の上）", "{name} effect (above band)"),
    ("{name}の効果（帯の下）", "{name} effect (below band)"),
    ("バッチによって向きが変わる", "direction changes with batch"),
    ("点推定が区間の外", "point estimate outside its CI"),
    ("seedのずれ", "seed shifted"),
    ("afterの行がない", "no 'after' record"),
    ("LRの表の版が違う", "LR table version differs"),
    ("K*のexpが溢れた（{rest}）", "K* overflow"),
    ("Fiellerの区間の端が溢れた", "Fieller CI end overflow"),
    ("区分B", "category B"),
    ("再現しなかった", "not reproduced"),
    ("誤りで走らせ直した（3-1の誤り）", "rerun after an error (3-1)"),
    ("誤りで走らせ直した（3-2・3-3の誤り）", "rerun after an error (3-2/3-3)"),
    ("無効", "invalid"),
    ("null", "null"),
    ("値あり", "value"),
    ("使う", "used"),
    ("使わない", "not used"),
    ("確かめの組（段階1のB6）", "check group (stage 1, B6)"),
    ("12/5までに行えなかった（GPU時間の上限）", "not done (30 GPU-hour cap)"),  # revision 1 (todo12.md revision 17)
    ("12/5までに行えなかった（期限）", "not done (deadline 2026-11-30)"),
    ("期限の後の測り", "measured after the deadline"),
    ("使う測りの前の測り", "earlier measurement"),
    ("選ばれていない", "not selected"),
    ("記録が測りの一覧と合わない", "records disagree with the list"),
    ("測り直しの規則と合わない：{rest}", "rerun rule not met: {rest}"),
    ("出ない（入る点が4未満）", "not available (fewer than 4 points)"),
    ("出ない（共通のjが4未満）", "not available (fewer than 4 common checkpoints)"),
    ("出ない（平均が0以下）", "not available (mean ≤ 0)"),
    ("出ない（比が0以下のjがある）", "not available (a ratio ≤ 0)"),
    ("出ない（比が定まらないjがある）", "not available (an undefined ratio)"),
    ("出ない（nかmのない点がある）", "not available (a point without n or m)"),
    ("出ない（クラスタが混ざる）", "not available (clusters mixed)"),
    ("集め方によって判定が変わる（頑健でない）", "verdict depends on aggregation (not robust)"),
    ("σ̂で判定が変わる", "verdict changes with σ̂"),
    ("σ̂の表に行がない", "no σ̂ row"),
    ("測りのcommitが組で違う", "measurement commits differ"),
    ("LRの倍率が出せない点がある", "a point without an LR multiplier"),
    ("probeの大きさに敏感（偏りの恐れ）", "sensitive to probe size (possible bias)"),
    ("向きが合う", "direction agrees"),
    ("向きが逆", "direction opposite"),
    ("実測の向きが決まらない", "measured direction undetermined"),
    ("実測の向きが決まらない（区間がない）", "measured direction undetermined (no CI)"),
    ("推定の向きがない", "no estimated direction"),
    ("2倍以内で合う", "within 2×"),
    ("2倍を超えてずれる", "off by more than 2×"),
    ("桁が合う", "within 10×"),
    ("桁が合わない", "off by more than 10×"),
    ("組がない", "no pair"),
    ("𝔅_MuonHは、βを変えたときの実測（ρ_meas）の向きを予測した",
     "𝔅_MuonH predicted the direction of the measured change with β"),
    ("倍率も2倍以内で予測した", "and the factor within 2×"),
    ("𝔅_MuonH（muonh_up）の方がβの変化をよく表した", "𝔅_MuonH (muonh_up) tracked the β change better"),
    ("S1（s1_d0）の方がβの変化をよく表した", "S1 GNS (s1_d0) tracked the β change better"),
)

# Sec. 3-2 (revision 1): the words and short sentences of the 14-8 code
WORDS = (
    ("上側", "upper side"), ("下側", "lower side"), ("両側", "both sides"),
    ("上", "above"), ("下", "below"),
    ("試した", "tested"), ("補間", "interpolated"), ("βから移した", "from β"),
    ("{how}（{howja}）", "{how}"),
    ("約27〜52%", "about 27–52%"), ("約17〜37%", "about 17–37%"),
    ("なし", "none"),
    ("値", "value"),
    ("区別できる", "distinguishable"),
    ("帯の上", "above band"), ("帯の下", "below band"),
    ("表にない", "not in the table"),
    ("収束しない", "did not converge"),
    ("自由度が0", "zero degrees of freedom"),
    ("(読めない最後の行)", "(unreadable last line)"),
    ("anvil（すべて）", "anvil (all)"),
    ("ledgerがない", "no ledger"),
    ("seedが1でない", "seed is not 1"),
    ("job_endの行がない", "no job_end record"),
    ("案Cの注記（Anvilで広げた）", "extended on Anvil (case C)"),
    ("確かめ未了（LRの表のcheck_status）", "check pending (LR table check_status)"),
    ("4×のLRがβから移した値", "4× LR taken from another β"),
    ("R14の点推定が(1/4, 1)の外", "R14 point estimate outside (1/4, 1)"),
    ("r(1/4)の点推定が0.6を超える", "r(¼×→½×) point estimate above 0.6"),
    ("4つの組がすべて0.6以下", "all four pairs ≤ 0.6"), ("4つの組はすべて0.6以下", "all four pairs ≤ 0.6"),
    ("このバッチのref_stepsはDangらの表の値でなく計画の値",
     "ref_steps at this batch is the planned value, not Dang et al.'s"),
    ("このバッチの長さはDangらの表の値でない（計画の値）", "length at this batch is not Dang et al.'s (planned value)"),
    ("nが3でない手法がある（式は√(1/n₁＋1/n₂)）", "a method has n ≠ 3 (formula √(1/n₁ + 1/n₂))"),
    ("区間が1を含む・含まないは記述で、判定ではない（todo12.md 798）",
     "whether the CI contains 1 is descriptive, not a test (todo12.md 798)"),
    ("3-3のLは`final_val_loss_text`（5桁）", "L of 3-3 is final_val_loss_text (5 digits)"),
    ("TODO3・TODO8の照合は`final_val_loss_full`", "TODO3/TODO8 matched on final_val_loss_full"),
    ("(2)・(3)は値を開いた後に人が確かめる（上のrunの取っ手）",
     "(2) and (3) are checked by a person after the values are open (run handles above)"),
    ("fit_batchのexpが溢れたので、この道具で作った", "made by this tool (fit_batch exp overflow)"),
    ("driverのdecideは3-2の枠を入れない", "driver's decide excludes the 3-2 slots"),
    ("driverの最後の状態ではない", "not the driver's final state"),
    ("点の状態", "point state"), ("実測CBSの場合・状態・組", "measured CBS case, state, pair"),
    ("副の組", "secondary pairs"), ("S6の組", "S6 pairs"), ("比べ方の状態", "comparison state"),
    ("効果の文", "effect sentence"),
)

# Sec. 3-2 (revision 1): the forms with inserted values
TEMPLATES = (
    ("区分A：{rest}", "category A: {rest}"),
    ("表にない組み合わせ：point_end {s}, job_end {s2}", "unlisted combination: point_end {s}, job_end {s2}"),
    ("またいだ組：{pairs}", "pairs whose CI crosses 0.6: {pairs}"),
    ("区間が0.6をまたぐ組：{pairs}", "pairs whose CI crosses 0.6: {pairs}"),
    ("区間が作れない組：{pairs}", "pairs without a CI: {pairs}"),
    ("最初に超えた組：{X}", "first pair above 0.6: {X}"),
    ("参考：{pairs}", "reference: {pairs}"),
    ("TODO8の形の印（すべての組）は{pairs}がまたぐ", "TODO8-style mark (all pairs): CI crosses 0.6 at {pairs}"),
    ("主の結果は場合{n}の範囲の組だけを見る（改定13の1）",
     "the main result uses only the pairs of case {n} (revision 13 (1))"),
    ("差がなくても9項目のどれかが「区別できる」になる見込みは{tr}（todo12.md 799）",
     'chance that one of the 9 items is "distinguishable" with no true difference: {tr} (todo12.md 799)'),
    ("βの側（0.{b}）：{tr}", "β side ({b}): {tr}"),
    ("基準のβの側（0.{b}）：{tr}", "base β side ({b}): {tr}"),
    ("実測CBSの主の結果が場合{n}（{tr}）", "main measured-CBS result is case {n} ({tr})"),
    ("範囲の外（{tr}）", "out of range ({tr})"),
    ("nが3でない（{n}）", "n ≠ 3 ({n})"),
    ("{m}のnが0", "n = 0 for {m}"),
    ("{q}の「出ない」「範囲の外」", "{q}: not available / out of range"),
    ("{q}の区間が1を含むか", "{q}: whether the CI contains 1"),
    ("同定のバッチが{n}つ", "{n} identified batches"),
    ("枠Fの数えるrunが{n}本ある（記録で最も早いものを使う）",
     "{n} counted runs in slot F (the earliest in the records is used)"),
    ("記録の最後の行が読めない（job {job}）", "last record line unreadable (job {job})"),
    ("LRの表の版が違う（job {job}のjob_start）", "LR table version differs (job_start of job {job})"),
    ("K_maxが違う（job {job}のjob_start）", "K_max differs (job_start of job {job})"),
    ("始めなかった枠：{slot}（{rest}）", "slot not started: {slot} ({rest})"),
    ("{kind}：{rest}（{rest2}）", "{kind}: {rest} ({rest2})"),
    ("driverのdecideの状態 {s} が主の状態と違う（{tr}）", "driver's decide state {s} differs from the main state ({tr})"),
)

# Sec. 3-3 (revision 2), table 1: aggregate's words and short sentences. The row 投入の記録にないjobがあった（そのjobの
# 測りは使わない） replaces sec. 3's 投入の記録にないjobがあった（{rest}）, which would match first.
AGG_WORDS = (
    ("確かめの組", "check group"),
    ("読めない", "unreadable"),
    ("終わりの時刻が期限の前と分からない測り（値を並べない）",
     "measurement whose end time is not known to be before the deadline (values not listed)"),
    ("出ない（バッチの系列数がない）", "not available (no batch size in sequences)"),
    ("出ない（組を使わない）", "not available (group not used)"),
    ("実測がない", "no measured record"),
    ("実測の値がない", "measured value not positive and finite"),
    ("B̂の値がない", "B̂ not positive and finite"),
    ("Anvilの中身がない", "Anvil selection record missing"),
    ("Anvilの中身が_final.jsonと合わない", "Anvil selection record does not match _final.json"),
    ("選び直しができない", "re-selection failed"),
    ("選び直したrunが中身のrunと違う", "re-selected run differs from the selection record's run"),
    ("測ったクラスタの中身がない", "measured cluster's selection record missing"),
    ("測ったクラスタの中身にlocalizedがない", "measured cluster's selection record has no localized entry"),
    ("測ったクラスタの中身のlocalizedがAnvilの中身・_final.jsonと合わない",
     "measured cluster's localized entry does not match Anvil's selection record or _final.json"),
    ("測ったクラスタの中身のrunがAnvilの中身と違う", "measured cluster's selection record has a different run from Anvil's"),
    ("測ったクラスタの中身の8点がAnvilの中身と違う",
     "measured cluster's selection record has different 8 points from Anvil's"),
    ("使う測りのledgerがcompleteでない", "ledger of the measurement used is not complete"),
    ("ledgerの中身のSHA-256が測ったクラスタの中身と違う",
     "ledger's selection-record SHA-256 differs from the measured cluster's selection record"),
    ("ledgerのrunがAnvilの中身と違う", "ledger's run differs from Anvil's selection record"),
    ("ledgerの選び直しの記録が_final.jsonと合わない", "ledger's re-selection entry does not match _final.json"),
    ("ledgerの区画0のSHA-256がdriverの定数と違う", "ledger's block-0 SHA-256 differs from the driver constant"),
    ("ledgerのmeasure_halvesが真でない", "ledger's measure_halves is not true"),
    ("ledgerのtree_cleanが真でない", "ledger's tree_clean is not true"),
    ("ledgerのクラスタがdeltaaiでない", "ledger's cluster is not deltaai"),
    ("ledgerのdriverのSHA-256がHEADのdriverと違う", "ledger's driver SHA-256 differs from HEAD's driver"),
    ("点の記録がj1〜j8の8つでない", "point records are not exactly j1–j8"),
    ("点の記録が読めない", "point records unreadable"),
    ("点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う",
     "point records' group, run, j, s or checkpoint SHA-256 differ from Anvil's selection record"),
    ("点の記録のjob idがledgerと違う", "point records' job id differs from the ledger"),
    ("飛ばした点の記録が無効でない", "a skipped point's record is not marked invalid"),
    ("飛ばした点の記録のdriver・commit・クラスタがledgerと違う",
     "a skipped point's driver, commit or cluster differs from the ledger"),
    ("点の記録のdriver・commit・クラスタがledgerと違う", "point records' driver, commit or cluster differ from the ledger"),
    ("飛ばした点のjがledgerのskip_jと違う", "skipped js differ from the ledger's skip_j"),
    ("使う測りのledgerがない", "no ledger for the measurement used"),
    ("使う測りの終わりの時刻が読めない", "end time of the measurement used unreadable"),
    ("投入の記録にないjobがあった（そのjobの測りは使わない）",
     "a job not in the submission record (its measurements are not used)"),
)

# Sec. 3-3 (revision 2), table 2: aggregate's forms with inserted values (the specific forms before β0.{b}：{tr})
AGG_TEMPLATES = (
    ("選ばれていない：{rest}", "not selected: {rest}"),
    ("記録の鎖：{tr}", "record chain: {tr}"),
    ("12/5までに行えなかった（期限）：{rest}", "not done (deadline 2026-11-30): {rest}"),
    ("測ったクラスタの中身の_final.jsonへの鎖が通らない（{rest}）",
     "measured cluster's selection record does not chain to _final.json ({rest})"),
    ("実測が出ない：{tr}", "measured value not available: {tr}"),
    ("実測が範囲の外：{tr}", "measured value out of range: {tr}"),
    ("組を使わない：{tr}", "group not used: {tr}"),
    ("B̂が出ない：{tr}", "B̂ not available: {tr}"),
    ("B̂が範囲の外：{tr}", "B̂ out of range: {tr}"),
    ("向き：β0.{b} {dir}、β0.{b2} {dir2}（{dir3} {k}）", "direction: β {b} {dir}, β {b2} {dir2} ({dir3} {k})"),
    ("向き：β0.{b} {dir}、β0.{b2} {dir2}（{dir3} {k}、{dir4} {k2}）",
     "direction: β {b} {dir}, β {b2} {dir2} ({dir3} {k}, {dir4} {k2})"),
    ("倍率：β0.{b} {mag}、β0.{b2} {mag2}（{mag3} {k}）", "factor: β {b} {mag}, β {b2} {mag2} ({mag3} {k})"),
    ("倍率：β0.{b} {mag}、β0.{b2} {mag2}（{mag3} {k}、{mag4} {k2}）",
     "factor: β {b} {mag}, β {b2} {mag2} ({mag3} {k}, {mag4} {k2})"),
    ("β0.{b}：ρ_measが出ない", "β {b}: ρ_meas not available"),
    ("β0.{b}：ρ_measが範囲の外", "β {b}: ρ_meas out of range"),
    ("β0.{b}：ρ_measがない", "β {b}: ρ_meas missing"),
    ("β0.{b}：ρ_estが出ない", "β {b}: ρ_est not available"),
    ("β0.{b}：{tr}", "β {b}: {tr}"),
)

PAIR = re.compile(r"r\((?P<b>[0-9]+(?:/[0-9]+)?)x?\)")
P = r"r\([0-9]+(?:/[0-9]+)?x?\)"
HANDLE = re.compile(r"(?P<h>\(job [0-9]+, serial [0-9A-Za-z]+\)) (?P<rest>.+)", re.S)
JAPANESE = re.compile(r"[　-ヿ㐀-䶿一-鿿＀-￯]")
KINDS = ("区分B", "再現しなかった", "誤りで走らせ直した（3-1の誤り）", "誤りで走らせ直した（3-2・3-3の誤り）")
# Sec. 3-3: a group of track3_cmp_q2 (118-119), the five words of the direction and the two of the factor
GROUP = r"q2_(?:muonw|muon1|muonh|muon2)_(?:95|975|929)_s[1-3]"
GROUP_PARTS = re.compile(r"q2_(?P<m>muonw|muon1|muonh|muon2)_(?P<b>95|975|929)_s(?P<s>[1-3])")
DIRECTIONS = ("実測の向きが決まらない（区間がない）", "実測の向きが決まらない", "向きが合う", "向きが逆", "推定の向きがない")
MAGNIFICATIONS = ("2倍以内で合う", "2倍を超えてずれる")
_DIR = "|".join(re.escape(w) for w in DIRECTIONS)
_MAG = "|".join(re.escape(w) for w in MAGNIFICATIONS)
SLOTS = {"X": P, "pairs": rf"なし|{P}(?:, {P})*", "n": r"[0-9]+", "job": r"[0-9]+",
         "q": r"r14|b_hat|rho_meas|b_c_ratio|b_c", "m": "|".join(METHOD), "b": r"[0-9]+", "s": r"[^ ,]+",
         "s2": r".+", "slot": r"[A-Za-z0-9_]+", "rest": r".+", "rest2": r"[^（）]*", "tr": r".+",
         "name": r"WD|Hyperball", "kind": "|".join(re.escape(k) for k in KINDS), "how": "|".join(HOW),
         "howja": r"試した|補間|βから移した", "g": GROUP, "b2": r"[0-9]+", "dir": _DIR, "dir2": _DIR, "dir3": _DIR,
         "dir4": _DIR, "mag": _MAG, "mag2": _MAG, "mag3": _MAG, "mag4": _MAG, "k": r"[12]", "k2": r"[12]"}
FRACTION = {"1/4": "¼", "1/2": "½"}
BATCH_REASON = re.compile(r"(?P<b>[0-9]+(?:/[0-9]+)?)x (?P<st>.+)")
POINT_REASON = re.compile(rf"(?P<m>{'|'.join(METHOD)})_(?P<beta>[0-9]+)_(?P<tok>[0-9]+) (?P<st>.+)")


def batch_label(b):
    """A batch as a multiple of 1x (text such as '1/4' or a Fraction): ¼×, ½×, 1×, 2×, 4×."""
    f = Fraction(b)
    text = str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    return FRACTION.get(text, text) + "×"


def group_label(name):
    """q2_muonh_975_s1 -> MuonH β 0.975 seed 1 (sec. 3-3's {g}); None if it is not a group of the 14."""
    m = GROUP_PARTS.fullmatch(name or "")
    if m is None:
        return None
    return f"{METHOD[m['m']]} β 0.{m['b']} seed {m['s']}"


def pair_label(name):
    """r(1/4) or r(1/4x) -> ¼×→½× (the pair (b, 2b) by its smaller batch); None if it is not a pair name."""
    m = PAIR.fullmatch(name or "")
    if m is None:
        return None
    b = Fraction(m["b"])
    return f"{batch_label(b)}→{batch_label(2 * b)}"


def _compile(template):
    parts = re.split(r"\{(" + "|".join(SLOTS) + r")\}", template)
    out = ""
    for i, p in enumerate(parts):
        out += f"(?P<{p}>{SLOTS[p]})" if i % 2 else re.escape(p)
    return re.compile(out, re.S)


def _value(slot, v):
    """The English of an inserted value; None if a {tr} or {kind} cannot be translated."""
    if slot == "X":
        return pair_label(v)
    if slot == "pairs":
        return "none" if v == "なし" else ", ".join(pair_label(p) for p in v.split(", "))
    if slot == "m":
        return METHOD[v]
    if slot in ("b", "b2"):
        return f"0.{v}"
    if slot in ("s", "s2"):
        return "none" if v == "なし" else v
    if slot in ("tr", "kind") or slot.startswith(("dir", "mag")):
        return lookup(v)
    if slot == "how":
        return HOW[v]
    if slot == "g":
        return group_label(v)
    return v


COMPILED = tuple((_compile(ja), en) for ja, en in ROWS + WORDS + TEMPLATES + AGG_WORDS + AGG_TEMPLATES)
STATES = tuple((_compile(ja), en) for ja, en in ROWS)


def _one(text, table=COMPILED):
    """A whole-string match against a table, or None."""
    for rx, en in table:
        m = rx.fullmatch(text)
        if not m:
            continue
        got = {k: _value(k, v) for k, v in m.groupdict().items() if v is not None}
        if any(v is None for v in got.values()):
            continue
        return en.format(**{k: got.get(k, "") for k in SLOTS})
    return None


def _reason(text):
    """Rule 6: '<batch>x <state>' or '<method>_<beta>_<tokens> <state>', the state by sec. 3's table."""
    m = BATCH_REASON.fullmatch(text)
    if m:
        st = _one(m["st"], STATES)
        return None if st is None else f"{batch_label(m['b'])} {st}"
    m = POINT_REASON.fullmatch(text)
    if m:
        st = _one(m["st"], STATES)
        if st is None:
            return None
        return f"{METHOD[m['m']]} β 0.{m['beta']} {batch_label(Fraction(int(m['tok']), X1_TOKENS))} {st}"
    return None


def _missing_pairs(text):
    """欠けた組：{X}（{tr}）, {X}（{tr}）… -> missing pairs: {X} ({tr}), … (the reason may hold its own brackets)."""
    head = "欠けた組："
    if not text.startswith(head):
        return None
    s, i, items = text, len(head), []
    while i < len(s):
        m = re.compile(P + "（").match(s, i)
        if not m:
            return None
        depth, j = 1, m.end()
        while j < len(s) and depth:
            depth += {"（": 1, "）": -1}.get(s[j], 0)
            j += 1
        if depth:
            return None
        why = lookup(s[m.end():j - 1])
        if why is None:
            return None
        items.append(f"{pair_label(m.group()[:-1])} ({why})")
        if s.startswith(", ", j):
            j += 2
        elif j != len(s):
            return None
        i = j
    return "missing pairs: " + ", ".join(items) if items else None


def _joined(text, sep, each, joiner):
    """Rules 4, 5 and 7: every part translated, or None."""
    parts = [p for p in text.split(sep) if p]
    done = [each(p) for p in parts]
    return joiner.join(done) if parts and all(d is not None for d in done) else None


NO_N = ((_compile("{m}のnが0"), "n = 0 for {m}"),)  # sec. 3-2: this form is listed with ", "
GROUP_UNUSED = re.compile(rf"(?P<g>{GROUP})を使わない：(?P<tr>.+)", re.S)


def _groups_not_used(text):
    """Rule 8 (sec. 3-3): 出ない（{g}を使わない：{tr}） with one or two items, cut only at a 、 followed by q2_ (a reason
    may hold its own 、 and brackets); every item translated, or None."""
    if not (text.startswith("出ない（") and text.endswith("）")):
        return None
    items = re.split(r"、(?=q2_)", text[len("出ない（"):-1])
    if not 1 <= len(items) <= 2:
        return None
    out = []
    for it in items:
        m = GROUP_UNUSED.fullmatch(it)
        why = lookup(m["tr"]) if m else None
        if why is None:
            return None
        out.append(f"{group_label(m['g'])} not used: {why}")
    return "not available (" + "; ".join(out) + ")"


def lookup(text):
    """The English form of an output string, or None if the tables and rules do not cover it (sec. 3, 3-2)."""
    if text is None:
        return None
    text = str(text)
    if PAIR.fullmatch(text):
        return pair_label(text)
    if not JAPANESE.search(text):
        return text
    got = _one(text)
    if got is not None:
        return got
    got = _groups_not_used(text)  # before rules 4 and 5: a reason inside may hold 。 or "; "
    if got is not None:
        return got
    m = HANDLE.fullmatch(text)
    if m:
        rest = lookup(m["rest"])
        return None if rest is None else f"{m['h']} {rest}"
    if "。" in text:
        return _joined(text, "。", lookup, "; ")
    if "; " in text:
        return _joined(text, "; ", lookup, "; ")
    got = _reason(text) or _missing_pairs(text)
    if got is not None:
        return got
    if ", " in text:
        return _joined(text, ", ", _reason, ", ") or _joined(text, ", ", lambda p: _one(p, NO_N), ", ")
    return None


# ----------------------------------------------------------------------------- spec 14-9 revision 3 and 3.1 (sec. 16)
# The words of the figure faces and the captions only. The tables above, the tables T1-T8 and the translated strings
# of the records keep their English; a figure's record lists what was used here (figure_words).

# Sec. 16-3, 16-5 and 16-9 (3), (4): old -> (new, short form or None). A key in brackets is a legend that had no
# words before. "{...}" is a value put in.
FIG_WORDS = {
    # 16-3.1, every figure (the optimizers' long forms are the legends' entries; elsewhere the names stay)
    "MuonW": ("MuonW (with weight decay)", None),
    "Muon1": ("Muon1 (MuonW without matrix weight decay)", "Muon1 (no matrix weight decay)"),
    "MuonH": ("MuonH (with Hyperball)", None),
    "Muon2": ("Muon2 (MuonH without Hyperball)", "Muon2 (no Hyperball)"),
    "LR tested / LR interpolated / LR from β": ("Learning rate:", None),
    "LR tested": ("searched at this batch size", "searched"),
    "LR interpolated": ("interpolated between searched batch sizes", "interpolated"),
    "LR from β": ("carried over from β = 0.95", "from β = 0.95"),
    "Compared: WD pair (orange) and Hyperball pair (blue) only.":
        ("Pairs compared: weight decay (orange: Muon1 vs MuonW) and Hyperball (blue: Muon2 vs MuonH) only.", None),
    "Steps to val loss 3.28, K*": ("Steps to reach validation loss 3.28 (K*)", None),
    "† extended on Anvil (case C)": ("† learning-rate search widened on a second cluster", None),
    "‡ 4× LR taken from another β": ("‡ learning rate at 4× carried over from β = 0.95", None),
    "Not drawn: {n} (caption)": ("Not drawn: {n} (see caption)", None),
    "Rule result: {n} (caption)": ("Rule result: {n} (see caption)", None),  # 16-9 (4)
    # 16-3.2 A
    "first pair (b, 2b) with K*(2b)/K*(b) > 0.6": (
        "Measured critical batch size: first doubling (b → 2b) needing more than 20% more steps than perfect scaling",
        None),
    "[A's dotted lines]": ("perfect scaling (steps halve when the batch doubles)", None),
    # B
    "B. Evolution of Estimated Critical Batch Size": ("B. Evolution of Estimated Noise Scale", None),  # 16-17 (1)
    "Training progress (fraction of K)": ("Training progress (fraction of total steps)", None),
    "𝔅MuonH as implemented (muonh_up)": ("𝔅_MuonH as implemented", None),
    "S1 GNS (baseline; no κ)": ("spectral noise scale (baseline; no momentum factor κ)", None),
    "excluded from level mean (LR mult < 0.1)": ("excluded from the average (learning rate below 10% of its peak)", None),
    # C
    "C. Estimated vs. Measured Critical Batch Size": ("C. Estimated Noise Scale vs. Two-Point Conversion", None),
    "Estimated noise scale, level mean (tokens)": ("Estimated noise scale, average over checkpoints (tokens)", None),
    "B̂ (tokens): two-point conversion from K* at 1× and 4× (not a measurement of B_noise)":
        ("B̂: two-point conversion from steps at 1× and 4× (tokens; not a direct measurement)", None),
    "y = x": ("estimate = B̂", None),
    "×1/10 and ×10": ("10 times larger or smaller", None),
    "MuonH seeds 1–3 range (n = {n})": ("MuonH: range over seeds 1–3 (n = {n})", None),
    "[B̂'s horizontal bar]": ("horizontal bar: 95% interval of B̂", None),
    # D
    "Does the estimate predict how the CBS changes with β? (ratio to β = 0.95)":
        ("Does the estimate predict how the critical batch size changes with β? (ratio to β = 0.95)", None),
    "1 − β ← larger β": ("1 − β (larger momentum β to the left)", None),
    "Draft formula: κ ratio (other factors fixed)":
        ("draft formula: ratio of the momentum factor κ (other factors fixed)", None),
    "1 (no change)": ("no change (ratio 1)", None),
    "Measured (95% CI)": ("measured: ratio of B̂ (95% confidence interval)", None),
    "Within 2× of MuonH measured": ("within a factor of 2 of MuonH's measured ratio", None),
    "Bold: main test (MuonH)": ("Bold: MuonH, the pre-registered main test", None),
    # 16-3.3 F1 (with 16-9 (4))
    "[F1a's title]": ("Weight decay comparison (β = 0.95)", None),  # revision 3.4 (sec. 16-13 (1)): F1 in two
    # revision 3 (2026-12-01): D and F7 put †, ‡ and ¶ on some points only (sec. 15-3), so their captions say where
    "[F7's marks drawn]": ("drawn only on MuonH's 𝔅_MuonH and measured points", None),
    "[F1b's title]": ("Hyperball comparison (β = 0.95)", None),
    "WD: K* ratio": ("Weight decay: steps ratio Muon1 ÷ MuonW", None),
    "Hyperball: K* ratio": ("Hyperball: steps ratio Muon2 ÷ MuonH", None),
    "WD: r(b) difference": ("Weight decay: difference in batch-doubling ratio r(b)", None),
    "Hyperball: r(b) difference": ("Hyperball: difference in batch-doubling ratio r(b)", None),
    "K* ratio {b}": ("Steps ratio at {b}", None),
    "r(b) difference {b}": ("r(b) difference at {b}", None),
    "within LR-grid band": ("within the learning-rate-grid band", None),
    "not distinguishable (no CI)": ("not distinguishable (no interval)", None),
    "Effect: ": ("Rule result: ", None),
    "WD effect": ("weight-decay effect", None),
    "[F1's band]": ("band: difference expected from the coarse learning-rate grid (assumed)", None),
    "WD: Muon1 vs MuonW": ("Weight decay: Muon1 vs MuonW", None),
    "Multiple comparisons: … (todo12.md 799)": ("Multiple comparisons: the chance shown is a pre-registered estimate.",
                                                None),
    # F2
    "Spread of 3-2: final val loss at K = {K} (β = 0.95, 1×, slots F, S2, S3)":
        ("Run-to-run spread: final validation loss after {K} steps (β = 0.95, 1× batch, three repeated runs)", None),
    "Final val loss at K = {K}": ("Final validation loss after {K} steps", None),
    "WD: {verdict}": ("Weight decay: {verdict}", None),
    "Same tokens (K = 3,250); a different question from F1.":
        ("All runs see the same tokens (3,250 steps); this asks a different question from F1.", None),
    # F3
    "Momentum: K* at β = 0.95, 0.975 and 0.929":
        ("Momentum: steps to reach validation loss 3.28 (K*) at β = 0.95, 0.975 and 0.929", None),
    "Ratio to β = 0.95": ("Steps ratio to β = 0.95", None),  # F3's lower row only; D's axis keeps its name
    # F4 (with 16-9 (4): every state under a panel)
    "r(b) = K*(2b) / K*(b) of the 12 conditions":
        ("Batch-doubling ratio r(b) = K*(2b) ÷ K*(b), for each optimizer and β", None),
    "0.6": ("0.6 (more than 20% above perfect scaling)", None),
    "0.5": ("0.5 (perfect scaling)", None),
    "Main: decided ({X})": ("Measured critical batch size: {X}", None),
    "Main: undetermined within error (a CI crosses 0.6)":
        ("Measured critical batch size: not determined (an interval crosses 0.6)", None),
    "Main: ": ("Measured critical batch size: ", None),
    "undetermined": ("not determined", None),
    "(a CI crosses 0.6)": ("(an interval crosses 0.6)", None),
    "no CI": ("no interval", None),
    "Values of F4": ("Values from the main analysis (σ = {sigma:g}).", None),
    # F5
    "{m} s1_d0": ("{m}: spectral noise scale", None),
    "MuonH muonh_up": ("MuonH: 𝔅_MuonH as implemented", None),
    # F6
    "Estimated vs. measured CBS at every condition (seed 1)":
        ("Estimated noise scale vs. two-point conversion B̂, every optimizer and β (seed 1)", None),
    # 16-5: the disclosures said otherwise (the others keep their words, with the word steps)
    "Order-of-magnitude check only; chosen after 3-1 values were seen (todo12).":
        ("Order-of-magnitude check only; this comparison was chosen after the values of the learning-rate search "
         "(stage 3-1) were seen.", None),
    "S1 GNS has no κ factor.": ("The spectral noise scale has no κ factor.", None),
    "Inputs: …": ("Inputs: outputs at commit {head}; file hashes in the figure's record (JSON).", None),
    # 16-9 (3): the sentences kept (or left out) of the captions of revision 2.1
    "Across-pair differences are not tested; WD/Hyperball states: Fig. F1.":
        ("Across-pair differences are not tested; Weight decay and Hyperball comparisons: Figs. F1a and F1b.", None),
    "Dotted lines: perfect scaling through each optimizer's 1× K*.":
        ("Dotted lines: perfect scaling through each optimizer's K* at 1×.", None),
    "Band: first pair (b, 2b) with K*(2b)/K*(b) > 0.6; band color is the pair color, gray when the pairs are mixed.":
        ("Band color is the pair color, gray when the pairs are mixed.", None),
    "K*: fitted steps to reach val loss 3.28, with 95% Fieller CI.": ("", None),
}

# Sec. 16-9 (2): the word steps, applied after FIG_WORDS to the translated strings and the item names that go on a
# figure or into a caption, in this order and at word boundaries: (rule, old, new, pattern). Rule 9 is for item
# names only. Never applied to the Terms (their code names stay).
_B, _E = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"


def _w(text):
    return _B + re.escape(text) + _E


WORD_STEPS = (
    (1, "measured CBS band", "measured critical batch size", _w("measured CBS band")),
    (1, "measured CBS", "measured critical batch size", _w("measured CBS")),
    (1, "CBS", "critical batch size", _w("CBS")),
    (2, "WD effect", "weight-decay effect", _w("WD effect")),
    (2, "WD", "weight decay", _w("WD")),
    (3, "K* ratio", "steps ratio", _B + re.escape("K* ratio") + _E),
    # revision 3.2 (sec. 16-11 (5)): before rule 4, the article with it
    (4, "an LR multiplier", "a learning-rate multiplier", _w("an LR multiplier")),
    (4, "an LR", "a learning rate", _w("an LR")),
    (4, "LR-grid", "learning-rate-grid", _w("LR-grid")),
    (4, "LR mult", "learning-rate multiplier", _w("LR mult")),
    (4, "LR", "learning rate", _w("LR")),
    (5, "95% CI", "95% confidence interval", _w("95% CI")),
    (5, "(no CI)", "(no interval)", re.escape("(no CI)")),
    (5, "a CI crosses", "an interval crosses", _w("a CI crosses")),
    (5, "CI", "interval", _w("CI")),
    (6, "val loss", "validation loss", _w("val loss")),
    (7, "S1 GNS", "spectral noise scale", _w("S1 GNS")),
    (7, "𝔅 vs S1", "𝔅_MuonH vs spectral noise scale", re.escape("𝔅 vs S1") + _E),
    (7, "S1", "spectral noise scale", _w("S1")),
    (8, "s1_d0", "spectral noise scale", _w("s1_d0")),
    (8, "muonh_up", "𝔅_MuonH as implemented", _w("muonh_up")),
    # revision 3.2 (sec. 16-11 (5)): before rule 9, a range of checkpoints
    (9, "j<a>–j<b>", "checkpoints <a>–<b>", _B + r"j(?P<a>[0-9]+)–j(?P<b>[0-9]+)" + _E),
    (9, "j<n>", "checkpoint <n>", _B + r"j(?P<n>[0-9]+)" + _E),
    (10, "level mean", "average over checkpoints", _w("level mean")),
    (11, "(todo12) / (todo12.md <n>)", "", r" ?\(todo12(?:\.md [0-9]+)?\)"),
    # revision 3.2 (sec. 16-11 (5)): rules 12 and 13
    (12, "undetermined within error", "not determined", _w("undetermined within error")),
    (13, "3-2 runs", "repeated runs", _w("3-2 runs")),
    (13, "3-2 verdict", "repeated-run verdict", _w("3-2 verdict")),
)
_STEPS = tuple((rule, old, new, re.compile(rx)) for rule, old, new, rx in WORD_STEPS)


def word_steps(text, item=False):
    """Sec. 16-9 (2) with 16-11 (5) on a string: (the string, [(rule, old, new, count)] of the steps that changed it).
    Rule 9 is for item names only."""
    out, used = str(text), []
    for rule, old, new, rx in _STEPS:
        if rule == 9 and not item:
            continue
        if old == "j<a>–j<b>":
            rep = lambda m: f"checkpoints {m['a']}–{m['b']}"  # noqa: E731
        elif old == "j<n>":
            rep = lambda m: f"checkpoint {m['n']}"  # noqa: E731
        else:
            rep = (lambda m, new=new: new)
        out, n = rx.subn(rep, out)
        if n:
            used.append((rule, old, new, n))
    return out, used


# Sec. 16-4: the one-liners of the Terms (independently reviewed). Since revision 3.3 (sec. 16-12 (2)) they are
# kept whole in table T9, not in the captions: its 15 rows, in its order, † and ‡ among them.
SYMBOL_LINES = {
    "†": "The learning-rate search of this setting, or of a setting its learning rate was interpolated or carried over "
         "from, was widened with extra runs on a second cluster (Anvil), because the first choice was at the edge of "
         "the grid.",
    "‡": "The learning rate at 4× was carried over from β = 0.95.",
}
LONG_TERMS = (
    ("MuonW, MuonH", "Track 3 record optimizers: MuonW uses weight decay (record #36); MuonH uses Hyperball "
                     "normalization (record #37)."),
    ("Muon1, Muon2", "Muon1 is MuonW without the matrix weight decay. Muon2 is MuonH without the Hyperball step, with "
                     "its own learning rate."),
    ("Steps to reach validation loss 3.28 (K*)", "The run length at which the final validation loss, fitted across "
     "runs of different lengths (L = α + β ln K), equals 3.28; 95% Fieller interval."),
    ("Batch-doubling ratio r(b)", "K*(2b) ÷ K*(b): 0.5 means doubling the batch halves the steps (perfect scaling); "
                                  "1 means no benefit."),
    ("Measured critical batch size", "The first doubling b → 2b with r(b) > 0.6, i.e. more than 20% more steps than "
     "perfect scaling (a pairwise version of Zhang et al.'s definition)."),
    ("Learning rate searched / interpolated / carried over", "Searched: chosen by a learning-rate search at that batch "
     "size. Interpolated: between searched batch sizes. Carried over: the β = 0.95 learning rate at that batch size, "
     "rescaled by the ratio of the two β's learning rates at 1×."),
    ("†", SYMBOL_LINES["†"]),
    ("‡", SYMBOL_LINES["‡"]),
    ("Noise scale", "A batch size estimated from gradient statistics at a checkpoint; it is plotted as estimated, not "
                    "converted to the bound-based critical batch size 𝔅/(1−√τ)²."),
    ("𝔅_MuonH as implemented", "The draft's noise-scale quantity for MuonH, in the form implemented in our code (code "
     "name muonh_up); it includes the momentum factor κ. Differences from the draft's theorem are listed in the "
     "methods."),
    ("Spectral noise scale (baseline)", "The noise scale in the spectral (nuclear) norm, 𝔅_S1, computed without "
     "optimizer state, so it has no momentum factor κ (code name s1_d0). It is not McCandlish et al.'s B_simple."),
    ("κ", "The momentum factor in the draft formula; it depends on β."),
    ("Average over checkpoints", "Arithmetic mean of the checkpoint estimates, leaving out checkpoints where the "
     "learning rate is below 10% of its peak, invalid points and points without a value."),
    ("B̂", "Two-point conversion: McCandlish et al.'s relation K*(b) = S_min(1 + B/b) applied to the steps at 1× and "
          "4×. It is read as a conversion, not as a measurement of B_noise. Bar: 95% bootstrap interval."),
    ("Ratio to β = 0.95 (D, F7)", "For the same optimizer: measured = B̂(β) ÷ B̂(0.95); estimates = average(β) ÷ "
                                  "average(0.95) of each estimator; line = κ(β) ÷ κ(0.95)."),
)
# Sec. 16-12 (2): T9's last row, the code names and the words of T8's item names
T9_LAST = ("Names in Table T8", "muonh_up: 𝔅_MuonH as implemented; s1_d0: spectral noise scale (baseline); j<n>: "
                                "checkpoint n.")

# Sec. 16-12 (1) with 16-9 (8): the Terms of a caption, in this order: (term, its short phrase, the names and signs
# whose presence on the figure or in the caption puts it in, whether they are matched without case, the figures it
# may go to or None for any). The optimizers' names and the learning rate's three words are not Terms (the legends
# say them in words).
TERMS = (
    ("K*", "K*: steps at which the final validation loss, fitted across run lengths, reaches 3.28 (95% Fieller "
           "interval).", ("K*",), False, None),
    ("r(b)", "r(b) = K*(2b) ÷ K*(b); 0.5 is perfect scaling.", ("r(b)",), False, None),
    ("Measured critical batch size", "Measured critical batch size: the first doubling with r(b) > 0.6.",
     ("measured critical batch size",), True, ("t12_fig_F3", "t12_fig_F4")),  # A's legend says it
    ("Noise scale", "Noise scale: a batch size estimated from gradient statistics at a checkpoint, plotted as "
                    "estimated (not converted to the bound-based critical batch size).", ("noise scale",), True, None),
    ("𝔅_MuonH as implemented", "𝔅_MuonH as implemented: the draft's noise-scale quantity for MuonH as coded (code "
                               "name muonh_up); includes κ.", ("𝔅_MuonH",), False, None),
    ("Spectral noise scale", "Spectral noise scale: the noise scale in the spectral norm without optimizer state, so "
                             "no κ (code name s1_d0); not McCandlish et al.'s B_simple.", ("spectral noise scale",),
     True, None),
    ("κ", "κ: the draft formula's momentum factor; depends on β.", ("κ",), False, None),
    ("Average over checkpoints", "Average over checkpoints: mean of the checkpoint estimates with learning rate at "
                                 "least 10% of its peak.", ("average over checkpoints",), True, None),
    ("B̂", "B̂: two-point conversion of the steps at 1× and 4× via K*(b) = S_min(1 + B/b), not a measurement of "
          "B_noise; bar: 95% bootstrap interval.", ("B̂",), False, None),
    ("Ratio to β = 0.95", "Ratio to β = 0.95: for the same optimizer, the measured B̂, each estimator's average and κ, "
                          "each divided by its value at β = 0.95.", ("Ratio to β = 0.95",), False, None),
)
TERMS_END = "Full definitions: Table T9."  # sec. 16-12 (1): the Terms' last words
TERMS_NONE = "Full definitions of terms: Table T9."  # sec. 16-13 (4): instead of the Terms when there is none


def terms_in(texts, figure=None):
    """Sec. 16-9 (8), 16-12 (1): the Terms whose names or signs are in the texts, in TERMS's order (a Term kept to
    some figures only on those)."""
    joined = "\n".join(texts)
    low = joined.lower()
    return [t for t, _, keys, nocase, only in TERMS if (only is None or figure in only)
            and any((k.lower() in low) if nocase else (k in joined) for k in keys)]


class Translator:
    """Translates and keeps the strings the tables do not cover (for the record's unmapped list)."""

    def __init__(self):
        self.unmapped = set()

    def __call__(self, text):
        if text is None:
            return ""
        got = lookup(text)
        if got is None:
            self.unmapped.add(str(text))
            return OTHER
        return got

    def comparison_state(self, state, direction):
        """14-8 writes 区別できる and the side apart; the table names them together."""
        if state == "区別できる" and direction in ("帯の上", "帯の下"):
            return self(f"{state}（{direction}）")
        return self(state)

    def unmapped_list(self):
        return sorted(self.unmapped)
