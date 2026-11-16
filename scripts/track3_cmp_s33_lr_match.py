"""exp03 TODO12 stages 3-2 and 3-3 (todo/todo12.md "段階3-2・3-3", "`select`の後の照合"): checks the multiplier m and
the matrix lr of every method, beta and batch in the lr table of stage 3-1's select output (`scripts/track3_cmp_s31_anvil.py
select --out <path>`, spec 14-5 sec. 7-9) against the table of that section. Standard library only. Run on an Anvil login
node in ~/soap-cbs-muoncmp with $PROJECT/envs/soap/bin/python:

    track3_cmp_s33_lr_match.py <select output> [--todo <todo12.md>]

Only the key lr_table of the output is read (its partial, withheld and entries; of an entry, method, beta, batch, m and
lr). The loss values elsewhere in the file are never read nor shown, so the check can run before anyone opens 3-1's
values. The section's table (m per condition and batch) and its centres are read from todo12.md, so a corrected table
(case 1 of the section) is checked without changing this file.

Output: 「一致」 when the 60 points agree; otherwise one line per point that differs, with both m (exit 1). A state in
which nothing can be compared (an output that is not complete, an entry that cannot be read) stops with ERROR (exit 2).
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TODO = REPO / "experiments" / "exp03_track3_baseline" / "todo" / "todo12.md"
SECTION = "## 段階3-2・3-3：揺れと全バッチの到達step数"
TABLE_HEAD = "| 条件 | 1/4× | 1/2× | 1× | 2× | 4× | 案Cの注記が付くバッチ |"
CENTRE_HEAD = "- 中心（1/4×・1/2×・1×・2×・4×の順）："
BATCHES = (131072, 262144, 524288, 1048576, 2097152)
BATCH_TEXT = {131072: "1/4×", 262144: "1/2×", 524288: "1×", 1048576: "2×", 2097152: "4×"}
METHODS = {"MuonW": "muonw", "Muon1": "muon1", "MuonH": "muonh", "Muon2": "muon2"}
BETAS = {"0.95": "95", "0.975": "975", "0.929": "929"}  # the beta text of track3_cmp_s31.py
# The m written in the section's table, as powers of two in quarter steps (2^(q/4))
M_TEXT = {"1/2": -4, "1/√2": -2, "2^(−1/4)": -1, "1": 0, "2^(1/4)": 1, "√2": 2, "2": 4}
REL = 1e-9  # far below the smallest step between two multipliers (2^(1/4)) and far above float rounding


class MatchError(Exception):
    """What stops the check with nothing compared."""


def section_lines(text):
    lines = text.split("\n")
    if lines.count(SECTION) != 1:
        raise MatchError(f"todo12.md has {lines.count(SECTION)} lines '{SECTION}' (1 expected)")
    start = lines.index(SECTION) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def read_table(text):
    """{(method, beta text): {batch: (m text, m)}} and {method: {batch: centre}} from the section of todo12.md."""
    sec = section_lines(text)
    if sec.count(TABLE_HEAD) != 1:
        raise MatchError(f"the section has {sec.count(TABLE_HEAD)} tables of m (1 expected)")
    i = sec.index(TABLE_HEAD)
    if sec[i + 1] != "|---|---|---|---|---|---|---|":
        raise MatchError("the table of m has no separator line after its head")
    table = {}
    for row in sec[i + 2:]:
        if not row.startswith("| "):
            break
        cells = [c.strip() for c in row.strip("|").split("|")]
        name, ms = cells[0], cells[1:6]
        if len(cells) != 7 or name.count(" β") != 1:
            raise MatchError(f"a row of the table of m cannot be read: {name}")
        method, beta = name.split(" β")
        if method not in METHODS or beta not in BETAS:
            raise MatchError(f"a row of the table of m names an unknown condition: {name}")
        key = (METHODS[method], BETAS[beta])
        if key in table:
            raise MatchError(f"the table of m has two rows for {name}")
        if any(m not in M_TEXT for m in ms):
            raise MatchError(f"the row {name} has an m that is not one of {', '.join(M_TEXT)}")
        table[key] = {b: (m, 2.0 ** (M_TEXT[m] / 4)) for b, m in zip(BATCHES, ms)}
    want = {(m, b) for m in METHODS.values() for b in BETAS.values()}
    if set(table) != want:
        raise MatchError(f"the table of m has {len(table)} conditions; the 12 of the section expected")
    centre_lines = [x for x in sec if x.startswith(CENTRE_HEAD)]
    if len(centre_lines) != 1:
        raise MatchError(f"the section has {len(centre_lines)} lines of centres (1 expected)")
    return table, read_centres(centre_lines[0][len(CENTRE_HEAD):])


def read_centres(text):
    """'MuonW・Muon1 a、b、c、d、e。MuonH ...。Muon2 ...（U2・U3）。' -> {method: {batch: centre}}."""
    out = {}
    for part in [p for p in text.split("。") if p]:
        names, _, values = part.partition(" ")
        values = values.split("（")[0]
        nums = values.split("、")
        if len(nums) != len(BATCHES):
            raise MatchError(f"the centres of {names} are not 5 values")
        for name in names.split("・"):
            if name not in METHODS:
                raise MatchError(f"the line of centres names an unknown method: {name}")
            out[METHODS[name]] = {b: float(v) for b, v in zip(BATCHES, nums)}
    if set(out) != set(METHODS.values()):
        raise MatchError("the line of centres does not give the 4 methods")
    return out


def read_entries(lr_table):
    """{(method, beta text, batch): (m text or None, lr or None)} of the select output's lr table."""
    if not isinstance(lr_table, dict) or not {"partial", "entries", "withheld"} <= set(lr_table):
        raise MatchError("the select output has no lr_table with partial, entries and withheld (spec 14-5 sec. 7-9)")
    if lr_table["partial"] is not False:
        raise MatchError("the lr table is partial: the select output is not complete (the section takes the lrs from "
                         "the complete output)")
    out = {}
    for e in lr_table["entries"]:
        try:
            key = (e["method"], e["beta"], e["batch"])
            m, lr = e["m"], e["lr"]
        except (TypeError, KeyError):
            raise MatchError("an entry of the lr table has no method, beta, batch, m or lr") from None
        if key[0] not in METHODS.values() or key[1] not in BETAS.values() or key[2] not in BATCHES:
            raise MatchError(f"an entry of the lr table names an unknown point: {key[0]} {key[1]} {key[2]}")
        if key in out:
            raise MatchError(f"the lr table has two entries for {key[0]} {key[1]} {key[2]}")
        if (m is not None and not isinstance(m, str)) or (lr is not None and not isinstance(lr, (int, float))):
            raise MatchError(f"the m or lr of {key[0]} {key[1]} {key[2]} is not a text or a number")
        out[key] = (m, lr)
    return out


def compare(table, centres, entries):
    """The lines of the points that differ (empty when all agree)."""
    lines = []
    for (method, beta), row in sorted(table.items()):
        for b in BATCHES:
            m_text, m = row[b]
            got_m, got_lr = entries.get((method, beta, b), (None, None))
            label = f"{method} β0.{beta} {b}（{BATCH_TEXT[b]}）"
            if got_m is None or not math.isclose(float(got_m), m, rel_tol=REL, abs_tol=0.0):
                lines.append(f"食い違い {label}：表のm {m_text}、selectのm {got_m if got_m is not None else 'なし'}")
            elif got_lr is None or not math.isclose(got_lr, centres[method][b] * m, rel_tol=REL, abs_tol=0.0):
                lines.append(f"食い違い {label}：表のm {m_text}、selectのm {got_m}（LRが違う）")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("select_output")
    ap.add_argument("--todo", default=str(TODO))
    args = ap.parse_args(argv)
    try:
        table, centres = read_table(Path(args.todo).read_text(encoding="utf-8"))
        with open(args.select_output, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "lr_table" not in data:
            raise MatchError("the select output has no lr_table (spec 14-5 sec. 7-9)")
        lines = compare(table, centres, read_entries(data["lr_table"]))
    except (MatchError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print("\n".join(lines) if lines else "一致")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
