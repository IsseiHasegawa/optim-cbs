"""exp03 TODO12, spec 14-9 sec. 3: the Japanese strings of the 14-8 and aggregate outputs and their English forms for
the figures and tables. The table is fixed before the values are seen; a string it does not cover is written
"other (see record)" and listed as unmapped in the record, never translated after the fact.

A template's {X} is a pair name as the outputs write it (r(1/4), or r(1/4x)) and is written ¼×→½×; {name} is a
comparison name (WD, Hyperball); {rest} is kept as it is. A pair name alone is written ¼×→½× as well. Three ways of
reading a string besides a whole-string match: a string without Japanese is already English and is kept; a leading run
handle "(job <id>, serial <n>) " is a
value and is kept in front of the translated rest; a text of several sentences joined by 「。」 is translated sentence
by sentence and joined by "; " (the table has sentence templates such as 「{X}までの組は0.6以下」 that only occur
inside such texts). If any sentence is not covered, the whole text is "other (see record)".
"""
import re
from fractions import Fraction

OTHER = "other (see record)"

# Spec 14-9 sec. 3's table, one row per Japanese form (a row of the spec with "/" is split into its forms)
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
    ("12/5までに行えなかった（GPU時間の上限）", "not done by 12/5 (GPU-hour cap)"),
    ("12/5までに行えなかった（期限）", "not done by 12/5 (deadline)"),
    ("期限の後の測り", "measured after the deadline"),
    ("使う測りの前の測り", "earlier measurement"),
    ("選ばれていない", "not selected"),
    ("記録が測りの一覧と合わない", "records disagree with the list"),
    ("測り直しの規則と合わない：{rest}", "rerun rule not met: {rest}"),
    ("記録の鎖：{rest}", "record chain: {rest}"),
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
    ("投入の記録にないjobがあった（{rest}）", "a job outside the submission record"),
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

PAIR = re.compile(r"r\((?P<b>[0-9]+(?:/[0-9]+)?)x?\)")
HANDLE = re.compile(r"(?P<h>\(job [0-9]+, serial [0-9A-Za-z]+\)) (?P<rest>.+)", re.S)
JAPANESE = re.compile(r"[　-ヿ㐀-䶿一-鿿＀-￯]")
SLOTS = {"X": PAIR.pattern.replace("(?P<b>", "(?:"), "name": r"WD|Hyperball", "rest": r".+"}
FRACTION = {"1/4": "¼", "1/2": "½"}


def batch_label(b):
    """A batch as a multiple of 1x (text such as '1/4' or a Fraction): ¼×, ½×, 1×, 2×, 4×."""
    f = Fraction(b)
    text = str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    return FRACTION.get(text, text) + "×"


def pair_label(name):
    """r(1/4) or r(1/4x) -> ¼×→½× (the pair (b, 2b) by its smaller batch); None if it is not a pair name."""
    m = PAIR.fullmatch(name or "")
    if m is None:
        return None
    b = Fraction(m["b"])
    return f"{batch_label(b)}→{batch_label(2 * b)}"


def _compile(template):
    parts = re.split(r"\{(X|name|rest)\}", template)
    out = ""
    for i, p in enumerate(parts):
        out += f"(?P<{p}>{SLOTS[p]})" if i % 2 else re.escape(p)
    return re.compile(out, re.S)


COMPILED = tuple((_compile(ja), en) for ja, en in ROWS)


def _one(text):
    """A whole-string match against the table, or None."""
    for rx, en in COMPILED:
        m = rx.fullmatch(text)
        if m:
            got = m.groupdict()
            return en.format(X=pair_label(got["X"]) if got.get("X") else "", name=got.get("name") or "",
                             rest=got.get("rest") or "")
    return None


def lookup(text):
    """The English form of an output string, or None if the table does not cover it (sec. 3)."""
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
    m = HANDLE.fullmatch(text)
    if m:
        rest = lookup(m["rest"])
        return None if rest is None else f"{m['h']} {rest}"
    if "。" in text:
        parts = [p for p in text.split("。") if p]
        done = [lookup(p) for p in parts]
        if parts and all(d is not None for d in done):
            return "; ".join(done)
    return None


class Translator:
    """Translates and keeps the strings the table does not cover (for the record's unmapped list)."""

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
