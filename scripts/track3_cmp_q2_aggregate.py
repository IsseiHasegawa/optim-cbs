"""exp03 TODO12 Q2 (todo/todo12.md revision 12 "Q2の事前登録", revision 13 (9) and revision 14 "Q2の集計の読み方と細部";
spec 14-7 part 1 addition with its revisions 1 and 2): aggregate, the judgments of Q2 from the records of the measured
cluster once its submit record is settled or closed, and upload, the outputs of aggregate to W&B.

    PROJECT=<Anvil's PROJECT> python scripts/track3_cmp_q2_aggregate.py aggregate --measured <dir> --t12s33 <dir>
        --out-dir <dir>
    PROJECT=<Anvil's PROJECT> WANDB_DIR=<dir> python scripts/track3_cmp_q2_aggregate.py upload --from <dir>

aggregate's gate (sec. 2) is checked in order, and nothing of the 14 groups' point records, driver logs or measurement
ledgers is opened before it passes (revision 14 item 3): PROJECT; the time after PL.CUTOFF and squeue without a 3-3
job (main() reads the clock and squeue once each and only the arguments replace them; a replaced one never with a
production place); a clean working tree with a HEAD; the two 14-8 outputs in --t12s33, under results/, tracked and
the same bytes as HEAD's; their content (12 conditions, the sigma-hat table None or with its 12 R14 rows, no "-inf",
includes_1 as the interval gives it, B-hat in units of 1x); the out-dir (14-8's check_out_dir); Anvil's _final.json;
exactly one settled or closed row of deltaai in the measured cluster's submit record, with the 14 groups and no
submission after it; the measured cluster's _final.json the same bytes as Anvil's. A refusal is the one line
"aggregate: refused: <reason>" on the standard error, exit 2, nothing written.

After the gate, the returned records are checked first (sec. 20-2: every measurement the row lists has its folder
and, but a no-ledger one, its ledger; a complete one is complete there with j1-j8; else exit 1 with nothing written).
Then per group in Q.ORDER (sec. 3, 20-1): selected, the row's measurements checked again with
Q.measurement_sequence, the measurement to use, its deadline (ledger end_time in UTC after Q.DEADLINE: not used, its
values neither computed nor listed) and the chain Anvil's select -> _final.json -> the measured cluster's content ->
the ledger -> the point records (sec. 3-5 with revision 1); a group that fails is "not used" with the reason and the
others go on. Then the points (sec. 4), G0 by the shared level_mean and G1-G5 (sec. 5), the note of the first half
(sec. 6), comparisons 1-3 (sec. 7-9), the main judgment (sec. 10), B_MuonH against S1 (sec. 11), the seeds and the
clusters (sec. 12). The six files (sec. 13) are written exclusively to --out-dir once everything is computed, and hold
no time of the run (the same inputs give the same bytes); the screen gets about 30 lines (sec. 14). A failure after
the gate is one line, "aggregate: failed: <reason>" or "aggregate: error: <type>", exit 1, nothing written.

upload (sec. 15) has the same gate of the clock and squeue, needs WANDB_DIR, checks outputs 1-5 against manifest.json
and reads only --from's files: one run per measurement of the points table (id <folder>-<first 8 of the SHA-256 of
q2_aggregate.json>) and one summary run (q2-aggregate-<the same 8>), all with resume="never" in the project
soap-cbs-t12q2; a measurement after the deadline gets its config and marks only. Each run sent (after run.finish()
returns) is added to $WANDB_DIR/q2_upload_<the same 8>.jsonl, and a run listed there is not sent again (sec. 20-4).

The refusals and failures name no number but j and no path.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cbs_probe as P  # noqa: E402  (level_mean)
import track3_cmp_q2 as Q  # noqa: E402
import track3_cmp_q2_probe as D  # noqa: E402  (lr_mult, BLOCK0_SHA256)
import track3_cmp_t12s33_fit as FIT  # noqa: E402  (squeue_text, queue_has_t12s33, check_out_dir)
import track3_cmp_t12s33_plan as PL  # noqa: E402  (CUTOFF)

REPO = Path(__file__).resolve().parent.parent
TOOL = "scripts/track3_cmp_q2_aggregate.py"
SPEC = "14-7 part 1 addition (aggregate, upload), revision 2"
RESULTS = ("experiments", "exp03_track3_baseline", "results")
DRIVER = "scripts/track3_cmp_q2_probe.py"
Q2_INPUT, RESULT = "t12s33_q2_input.json", "t12s33_result.json"
OUT_FILES = ("q2_aggregate.json", "q2_points.csv", "q2_levels.csv", "q2_comparisons.csv", "q2_summary.txt",
             "manifest.json")
WANDB_ENTITY, WANDB_PROJECT, ARTIFACT_TYPE = "hasegawa01-allegheny-college", "soap-cbs-t12q2", "q2-aggregate"
CLUSTER = "deltaai"  # revision 12 item 14: Q2 is measured on DeltaAI (spec 14-7 part 2b sec. 12 item 7)
BASE = "95"
LEVELS = ("975", "929")
SEQ = 1024  # tokens per sequence
X1 = 524288
ETA_MIN = 0.1  # level_mean's default
MIN_POINTS = 4  # revision 12 item 9
HALF_LIMIT = 0.10  # revision 12 item 6
PARTS = ("whole", "first_half", "second_half")
# Sec. 4: where each form's B (sequences) is in estimates.<part>
VALUE_AT = {"muonh_up": ("muonh_up", "b_seq"), "s1_d0": ("s1", "d0", "b_s1_seq"), "s1_di": ("s1", "di", "b_s1_seq"),
            "muonh.up": ("muonh", "up", "b_muonh_seq"), "muonh.lo": ("muonh", "lo", "b_muonh_seq"),
            "muonh.d0t0": ("muonh", "d0t0", "b_muonh_seq"), "muonh.dit0": ("muonh", "dit0", "b_muonh_seq")}
FORMS = tuple(VALUE_AT)
NM_AT = {"muonh_up": ("muonh_up",), "s1_d0": ("s1", "d0")}  # the n and m of the main forms (G3)
RECORDED = ("simple", "radial", "width", "kappa_w", "kappa_stationary")  # sec. 7: listed in the JSON only
AGGS = ("G0", "G1", "G2", "G3", "G4", "G5")
GROUP_AGGS = AGGS[:-1]  # G5 is a ratio only
KAPPA = "kappa"
MEASURED = ("rho_meas", "b_c_ratio")
NA, OUT = "出ない", "範囲の外"  # the 14-8 outputs' words

# Words of the outputs
INVALID, NULL, VALUE = "無効", "null", "値あり"
USED, UNUSED, CHECK = "使う", "使わない", "確かめの組"
NOT_SELECTED = "選ばれていない"
MISMATCH = "記録が測りの一覧と合わない"
CAP = "12/5までに行えなかった（GPU時間の上限）"
DEADLINE_TEXT = "12/5までに行えなかった（期限）"
RULES = "測り直しの規則と合わない："
CHAIN = "記録の鎖："
BEFORE_USED = "使う測りの前の測り"
LATE = "期限の後の測り"
UNKNOWN_END = "終わりの時刻が期限の前と分からない測り（値を並べない）"
CHECK_MARK = "確かめの組（段階1のB6）"
FEW = "出ない（入る点が4未満）"
FEW_COMMON = "出ない（共通のjが4未満）"
NONPOS = "出ない（平均が0以下）"
NONPOS_RATIO = "出ない（比が0以下のjがある）"
UNDEF_RATIO = "出ない（比が定まらないjがある）"
NO_NM = "出ない（nかmのない点がある）"
MIXED = "出ない（クラスタが混ざる）"
NOT_ROBUST = "集め方によって判定が変わる（頑健でない）"
SIGMA_CHANGES = "σ̂で判定が変わる"
SIGMA_NO_ROW = "σ̂の表に行がない"
COMMIT_MARK = "測りのcommitが組で違う"
HALF_NOTE = "probeの大きさに敏感（偏りの恐れ）"
AGREE, OPPOSITE, UNDETERMINED, NO_INTERVAL, NO_DIRECTION = (
    "向きが合う", "向きが逆", "実測の向きが決まらない", "実測の向きが決まらない（区間がない）", "推定の向きがない")
WITHIN, BEYOND = "2倍以内で合う", "2倍を超えてずれる"
ORDER_OK, ORDER_NG = "桁が合う", "桁が合わない"
MAIN_DIRECTION = "𝔅_MuonHは、βを変えたときの実測（ρ_meas）の向きを予測した"
MAIN_FACTOR = "倍率も2倍以内で予測した"
NO_PAIR = "組がない"
BETTER = {"muonh_up": "𝔅_MuonH（muonh_up）の方がβの変化をよく表した", "s1_d0": "S1（s1_d0）の方がβの変化をよく表した"}
NOT_IN_RECORD_MARK = "投入の記録にないjobがあった（そのjobの測りは使わない）"
NO_LR = "LRの倍率が出せない点がある"
WAIT_WHYS = ("a job is waiting or running", "a submitted job is not in sacct")
NOT_IN_RECORD_WHY = "a job not in the submit record"
REL = 1e-9  # sec. 20-7: a value within this relative difference of a bound is the bound
GPU_CAP_REASON = "not submitted: GPU hours cap"
DEADLINE_REASON = "not submitted: after the deadline"


# ----------------------------------------------------------------------------- small helpers

def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def num(x):
    """A number of a 14-8 output or a record: "+inf" is +inf; anything that is not an int or a float is None."""
    if x == "+inf":
        return math.inf
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def parse_utc(text):
    """An ISO time with its offset, in UTC; None without an offset or if it cannot be read."""
    try:
        t = datetime.datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return t.astimezone(datetime.timezone.utc) if t.tzinfo is not None else None


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def git(repo, *args, text=True):
    return subprocess.run(["git", "-C", str(repo), "--no-optional-locks", *args], capture_output=True, text=text)


def near(x, bound):
    """Sec. 20-7: x is the bound when it is within REL of it (relative)."""
    return abs(x - bound) <= REL * abs(bound)


def within(x, lo, hi):
    """lo <= x <= hi with both ends in, an end within REL counted as the end (sec. 20-7)."""
    return (lo <= x or near(x, lo)) and (x <= hi or near(x, hi))


def main_forms(method):
    """Sec. 4: MuonH's groups use muonh_up and s1_d0, the others s1_d0."""
    return ("muonh_up", "s1_d0") if method == "muonh" else ("s1_d0",)


def kappa(beta):
    """Sec. 9: kappa^Nes_beta = (1 - beta^2)^2 + (1 - beta) beta^4 / (1 + beta)."""
    return (1 - beta ** 2) ** 2 + (1 - beta) * beta ** 4 / (1 + beta)


def kappa_ratio(beta):
    return kappa(Q.BETA_VALUE[beta]) / kappa(Q.BETA_VALUE[BASE])


def s1_name(method, beta):
    return f"q2_{method}_{beta}_s1"


# ============================================================================= sec. 2: the gate

def gate_clock(project, measured, now, queue, substituted):
    """Sec. 2-2: a replaced clock or queue never with a production place; after PL.CUTOFF; squeue read, no 3-3 job."""
    if substituted and any(p is not None and Q.is_production(p) for p in (project, measured)):
        raise Q.Refused("a replaced clock or queue with a production place")
    if now is None or not now > PL.CUTOFF:
        raise Q.Refused("before the cutoff")
    if queue is None:
        raise Q.Refused("squeue failed")
    got = FIT.queue_has_t12s33(queue)
    if got is None:
        raise Q.Refused("squeue failed")
    if got:
        raise Q.Refused("a 3-3 job is in the queue")


def head_of(repo):
    """Sec. 2-3: git status --porcelain empty and a HEAD of 40 hex digits."""
    st = git(repo, "status", "--porcelain")
    if st.returncode != 0 or st.stdout.strip():
        raise Q.Refused("the working tree is not clean")
    res = git(repo, "rev-parse", "HEAD")
    head = res.stdout.strip() if res.returncode == 0 else ""
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise Q.Refused("the working tree has no commit")
    return head


def t12s33_files(folder, repo):
    """Sec. 2-4: {name: (path relative to the repository, bytes)} of the two 14-8 outputs in folder, each under
    results/, tracked (git ls-files --error-unmatch) and the same bytes as git show HEAD:<path>."""
    top = Path(repo).resolve()
    out = {}
    for name in (Q2_INPUT, RESULT):
        path = Path(folder) / name
        if not path.is_file():
            raise Q.Refused("the 14-8 outputs are not in the folder given")
        try:
            rel = path.resolve().relative_to(top)
        except ValueError:
            raise Q.Refused("the 14-8 outputs are not in the repository")
        if rel.parts[:len(RESULTS)] != RESULTS or len(rel.parts) <= len(RESULTS):
            raise Q.Refused("the 14-8 outputs are not under the results folder")
        rel = rel.as_posix()
        if git(top, "ls-files", "--error-unmatch", "--", rel).returncode != 0:
            raise Q.Refused("the 14-8 outputs are not tracked")
        data = (top / rel).read_bytes()
        shown = git(top, "show", f"HEAD:{rel}", text=False)
        if shown.returncode != 0 or shown.stdout != data:
            raise Q.Refused("the 14-8 outputs are not the bytes of HEAD")
        out[name] = (rel, data)
    return out


def _no_constant(x):
    raise ValueError(x)


def has_minus_inf(x):
    if isinstance(x, dict):
        return any(k == "-inf" or has_minus_inf(v) for k, v in x.items())
    if isinstance(x, list):
        return any(has_minus_inf(v) for v in x)
    return x == "-inf"


def twelve(rows):
    """The rows are 12 records whose (method, beta) are the 4 methods x the 3 betas once each."""
    want = sorted((m, b) for m in Q.METHODS for b in Q.BETAS)
    return (isinstance(rows, list) and len(rows) == len(want) and all(isinstance(r, dict) for r in rows)
            and sorted((r.get("method"), r.get("beta")) for r in rows) == want)


def interval_of(iv):
    """[low, high] of an interval written by 14-8 ("+inf" read as +inf), or None if it is not two numbers."""
    if not isinstance(iv, list) or len(iv) != 2:
        return None
    lo, hi = num(iv[0]), num(iv[1])
    return None if lo is None or hi is None else (lo, hi)


def check_rows(rows):
    """Sec. 2-5 for the rows of the Q2 input or of the sigma-hat table's R14: the measured ratios are records whose
    includes_1 is what the interval gives when there is an interval; B-hat is in units of 1x when it has a value."""
    for r in rows:
        if not isinstance(r.get("b_hat"), dict):
            raise Q.Refused("a row of a 14-8 output has no B-hat")
        bh = r["b_hat"]
        if ("unit_tokens" in bh or bh.get("value") != NA) and bh.get("unit_tokens") != X1:
            raise Q.Refused("B-hat of a 14-8 output is not in the base batch's units")
        for key in MEASURED:
            if r.get("beta") == BASE and key not in r:
                continue
            q = r.get(key)
            if not isinstance(q, dict):
                raise Q.Refused("a measured ratio of a 14-8 output is not a record")
            if q.get("interval") is None:
                continue
            iv = interval_of(q["interval"])
            if iv is None:
                raise Q.Refused("an interval of a 14-8 output is not two numbers")
            if q.get("includes_1") is not (iv[0] <= 1 <= iv[1]):
                raise Q.Refused("includes_1 of a 14-8 output is not what its interval gives")


def read_14_8(files):
    """Sec. 2-5: (Q2 input, result, {(method, beta): condition}, {(method, beta): sigma-hat R14 row} or None)."""
    try:
        q2 = json.loads(files[Q2_INPUT][1].decode(), parse_constant=_no_constant)
        res = json.loads(files[RESULT][1].decode(), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError):
        raise Q.Refused("the 14-8 outputs cannot be read")
    if not isinstance(q2, dict) or q2.get("value") == NA:
        raise Q.Refused("the Q2 input is the output of check inputs")
    conds = q2.get("conditions")
    if not twelve(conds):
        raise Q.Refused("the Q2 input does not have each condition once")
    if not isinstance(res, dict) or "sigma_hat_tables" not in res:
        raise Q.Refused("the 14-8 result has no sigma_hat_tables")
    tab = res["sigma_hat_tables"]
    if tab is not None and not (isinstance(tab, dict) and twelve(tab.get("r14"))):
        raise Q.Refused("the sigma-hat table does not have each row of R14 once")
    if has_minus_inf(q2) or has_minus_inf(tab):  # sec. 20-5: what aggregate reads
        raise Q.Refused('a 14-8 output has "-inf"')
    for r in conds:
        if not isinstance(r.get("cbs"), dict):
            raise Q.Refused("a condition of the Q2 input has no measured CBS")
    check_rows(conds)
    if tab is not None:
        check_rows(tab["r14"])
    by_key = {(r["method"], r["beta"]): r for r in conds}
    sig = None if tab is None else {(r["method"], r["beta"]): r for r in tab["r14"]}
    return q2, res, by_key, sig


def settled_row(rows):
    """Sec. 2-8: the one settled or closed row (deltaai, the 14 groups, no submitted row after it)."""
    idx = [i for i, r in enumerate(rows) if r.get("outcome") in ("settled", "closed")]
    if not idx:
        raise Q.Refused("the submit record has no settled or closed row")
    if len(idx) > 1:
        raise Q.Refused("the submit record has more than one settled or closed row")
    row = rows[idx[0]]
    if row.get("cluster") != CLUSTER:
        raise Q.Refused("the settled or closed row is not of deltaai")
    groups = row.get("groups")
    if not isinstance(groups, dict) or set(groups) != set(Q.ORDER) or not all(
            isinstance(v, dict) for v in groups.values()):
        raise Q.Refused("the settled or closed row does not have the groups of the order")
    if any(r.get("outcome") == "submitted" for r in rows[idx[0] + 1:]):
        raise Q.Refused("a submission follows the settled or closed row")
    return row


class Inputs:
    """What the gate read, and the record of every input read after it (sec. 13)."""

    def __init__(self):
        self.list = []
        self.seen = set()

    def add(self, what, path, data):
        key = (what, str(path))
        if key not in self.seen:
            self.seen.add(key)
            self.list.append(dict(what=what, path=str(path), sha256=sha_bytes(data)))


def gate(project, measured, t12s33, out_dir, now, queue, substituted, repo):
    """Sec. 2, in order; returns what the gate read. Nothing of the 14 groups' points, logs or ledgers is opened."""
    if not project:
        raise Q.Refused("PROJECT is not set")
    gate_clock(project, measured, now, queue, substituted)
    head = head_of(repo)
    files = t12s33_files(t12s33, repo)
    q2, res, conds, sig = read_14_8(files)
    try:
        FIT.check_out_dir(out_dir, repo)
    except FIT.Refused as e:
        raise Q.Refused(str(e))
    anvil, meas = Q.places(project), Q.places(measured)
    final_path, final = Q.read_final(anvil["select"], Q.Refused)
    final_bytes = final_path.read_bytes()
    log_path = Q.submit_log_path(measured)
    log = Q.read_submit_log(log_path)
    row = settled_row(log)
    m_final = meas["select"] / Q.FINAL_NAME
    if not m_final.is_file() or m_final.read_bytes() != final_bytes:
        raise Q.Refused("the measured cluster's final file is not Anvil's")
    inputs = Inputs()
    for name in (Q2_INPUT, RESULT):
        inputs.add(f"14-8 {name}", files[name][0], files[name][1])
    inputs.add("Anvil _final.json", final_path.resolve(), final_bytes)
    inputs.add("measured _final.json", m_final.resolve(), final_bytes)
    log_bytes = log_path.read_bytes()
    inputs.add("submit_log.jsonl", log_path.resolve(), log_bytes)
    return dict(head=head, files=files, q2=q2, res=res, conds=conds, sig=sig, anvil=anvil, meas=meas,
                final=final, final_sha=sha_bytes(final_bytes), log=log, log_sha=sha_bytes(log_bytes), row=row,
                inputs=inputs, closed=row["outcome"] == "closed")


# ============================================================================= sec. 3: the measurement of a group

def read_json_file(path, inputs, what):
    """(bytes, the JSON) of a file, recorded as an input; (None, None) when there is no file, (bytes, None) when it is
    not JSON."""
    path = Path(path)
    if not path.is_file():
        return None, None
    data = path.read_bytes()
    inputs.add(what, path.resolve(), data)
    try:
        return data, json.loads(data.decode(), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError):
        return data, None


def record_ledgers(c, name):
    """Every ledger <group>_j<id>.json of the group (Q.ledger_of_points reads them all), recorded as inputs."""
    folder = c["meas"]["ledger"]
    if Path(folder).is_dir():
        for p in sorted(Path(folder).glob(f"{name}_j*.json")):
            if re.fullmatch(re.escape(name) + r"_j[0-9]+\.json", p.name):
                c["inputs"].add("measurement ledger", p.resolve(), p.read_bytes())


SAME_ALWAYS = ("dir", "n", "job_id")
SAME_ENDED = ("state", "stop_code", "stop_j", "skip_j", "end_time")


def same_measurements(got, row):
    """Sec. 3-2: the same number of measurements, each with the row's dir, n and job_id, and those the row does not
    list as running with its state, stop, skip and end time."""
    if len(got) != len(row):
        return False
    for a, b in zip(got, row):
        if any(a.get(k) != b.get(k) for k in SAME_ALWAYS):
            return False
        if b.get("state") != "running" and any(a.get(k) != b.get(k) for k in SAME_ENDED):
            return False
    return True


def not_used_reason(row, last, closed):
    """Sec. 3-3 with 20-1: why the group has no measurement to use."""
    reason = row.get("reason")
    reason = reason if isinstance(reason, str) else str(reason)
    if reason == GPU_CAP_REASON:
        return CAP
    if closed and row.get("next") == "wait" and row.get("why") in WAIT_WHYS + (NOT_IN_RECORD_WHY,):
        return f"{DEADLINE_TEXT}：{row.get('why')}"
    if (reason == DEADLINE_REASON or (closed and last is not None and last.get("state") == "running")
            or (closed and (reason in Q.FIXABLE or reason.startswith("chain: ")))):
        return f"{DEADLINE_TEXT}：{reason}"
    if row.get("ok") is not True:
        return f"{RULES}{row.get('why')}"
    return reason


def same_points(mp, ap):
    """Sec. 3-5: the measured cluster's 8 points have the j, s and sha256 of Anvil's (bytes too when both have it)."""
    if not isinstance(mp, list) or not isinstance(ap, list) or len(ap) != Q.N_POINTS or len(mp) != len(ap):
        return False
    for x, y in zip(mp, ap):
        if not isinstance(x, dict) or not isinstance(y, dict):
            return False
        if any(x.get(k) != y.get(k) for k in ("j", "s", "sha256")):
            return False
        if "bytes" in x and "bytes" in y and x["bytes"] != y["bytes"]:
            return False
    return True


def read_points(c, folder_path):
    """{j: record or None} of a measurement folder's point records (Q.measured), recorded as inputs."""
    out = {}
    for j in Q.measured(folder_path):
        _, rec = read_json_file(Path(folder_path) / f"j{j}.json", c["inputs"], "point record")
        out[j] = rec if isinstance(rec, dict) else None
    return out


def chain(g, c, a_bytes, a, led, folder, m_bytes, m):
    """Sec. 3-5 with revision 1: (the failed check's name or None, the point records)."""
    entry = c["final"]["groups"].get(g.name)
    if a is None:
        return "Anvilの中身がない", None
    if not (isinstance(entry, dict) and entry.get("selected") is True and sha_bytes(a_bytes) == entry.get(
            "select_sha256") and a.get("run_id") == entry.get("run_id")):
        return "Anvilの中身が_final.jsonと合わない", None
    try:
        got = Q.choose(g, c["anvil"]["plan"], c["anvil"]["runs"])
    except Exception:  # noqa: BLE001 - a failure to choose again fails the chain of this group only
        return "選び直しができない", None
    if got is None or get(got[1], "run_id") != a.get("run_id"):
        return "選び直したrunが中身のrunと違う", None
    if m is None:
        return "測ったクラスタの中身がない", None
    loc = m.get("localized")
    if not isinstance(loc, dict):
        return "測ったクラスタの中身にlocalizedがない", None
    if loc.get("from_sha256") != sha_bytes(a_bytes) or loc.get("final_sha256") != c["final_sha"]:
        return "測ったクラスタの中身のlocalizedがAnvilの中身・_final.jsonと合わない", None
    if m.get("run_id") != a.get("run_id"):
        return "測ったクラスタの中身のrunがAnvilの中身と違う", None
    if not same_points(m.get("points"), a.get("points")):
        return "測ったクラスタの中身の8点がAnvilの中身と違う", None
    try:
        Q.final_chain(g.name, m, c["meas"]["select"])
    except Q.ToolError as e:
        return f"測ったクラスタの中身の_final.jsonへの鎖が通らない（{e}）", None
    for ok, why in (
            (led.get("status") == "complete", "使う測りのledgerがcompleteでない"),
            (led.get("select_sha256") == sha_bytes(m_bytes), "ledgerの中身のSHA-256が測ったクラスタの中身と違う"),
            (led.get("run_id") == a.get("run_id"), "ledgerのrunがAnvilの中身と違う"),
            (led.get("reselect") == "skipped (final)" and led.get("final_sha256") == c["final_sha"],
             "ledgerの選び直しの記録が_final.jsonと合わない"),
            (get(led, "block", "sha256") == D.BLOCK0_SHA256 and led.get("block0_sha256_constant") == D.BLOCK0_SHA256,
             "ledgerの区画0のSHA-256がdriverの定数と違う"),
            (led.get("measure_halves") is True, "ledgerのmeasure_halvesが真でない"),
            (led.get("tree_clean") is True, "ledgerのtree_cleanが真でない"),
            (led.get("cluster") == CLUSTER, "ledgerのクラスタがdeltaaiでない"),
            (led.get("driver_sha256") == c["driver_sha"], "ledgerのdriverのSHA-256がHEADのdriverと違う")):
        if not ok:
            return why, None
    path = c["meas"]["points"] / folder
    if Q.measured(path) != list(range(1, Q.N_POINTS + 1)):
        return "点の記録がj1〜j8の8つでない", None
    recs = read_points(c, path)
    if any(r is None for r in recs.values()):
        return "点の記録が読めない", None
    a_pts = {p.get("j"): p for p in a.get("points") or [] if isinstance(p, dict)}
    skipped = []
    for j, r in recs.items():
        p = a_pts.get(j) or {}
        if not (r.get("group") == g.name and r.get("run_id") == a.get("run_id") and r.get("j") == j
                and r.get("s") == p.get("s") and get(r, "save", "sha256") == p.get("sha256")):
            return "点の記録の組・run・j・s・保存点のSHA-256がAnvilの中身と違う", None
        if r.get("job_id") != led.get("job_id"):
            return "点の記録のjob idがledgerと違う", None
        if r.get("skipped") is True:
            skipped.append(j)
            if r.get("invalid") is not True:
                return "飛ばした点の記録が無効でない", None
            if any(k in r and r[k] != led.get(k) for k in ("driver_sha256", "commit", "cluster")):
                return "飛ばした点の記録のdriver・commit・クラスタがledgerと違う", None
        elif any(r.get(k) != led.get(k) for k in ("driver_sha256", "commit", "cluster")):
            return "点の記録のdriver・commit・クラスタがledgerと違う", None
    sk = led.get("skip_j")
    if not isinstance(sk, list) or sorted(skipped) != sorted(sk):
        return "飛ばした点のjがledgerのskip_jと違う", None
    return None, recs


def check_returned(c):
    """Sec. 20-2, before any value is computed: every measurement the row lists has its folder and (but a no-ledger
    one) its ledger <group>_j<job id>.json in the measured cluster's copy; a complete one has a complete ledger there
    and exactly the records j1-j8. Q.ToolError (exit 1, nothing written) names the first group that lacks one."""
    pl = c["meas"]
    for name in Q.ORDER:
        listed = c["row"]["groups"][name].get("measurements")
        for m in listed if isinstance(listed, list) else []:
            if not isinstance(m, dict):
                continue  # not a measurement: the group does not match its row (sec. 3-2)
            folder = pl["points"] / m["dir"] if isinstance(m.get("dir"), str) and m["dir"] else None
            ok = folder is not None and folder.is_dir()
            if ok and m.get("state") != "no-ledger":
                led_path = pl["ledger"] / f"{name}_j{m.get('job_id')}.json"
                ok = m.get("job_id") is not None and led_path.is_file()
                if ok and m.get("state") == "complete":
                    try:
                        led = json.loads(led_path.read_text())
                    except (OSError, ValueError):
                        led = None
                    ok = (isinstance(led, dict) and led.get("status") == "complete"
                          and Q.measured(folder) == list(range(1, Q.N_POINTS + 1)))
            if not ok:
                raise Q.ToolError(f"the returned records are incomplete: {name}")


def content_config(content):
    """Sec. 15: the content's fields W&B's config takes."""
    if not isinstance(content, dict):
        return None
    return {k: content.get(k) for k in ("run_id", "method", "beta", "seed", "K_run", "batch_tokens")}


def group_result(name, c):
    """Sec. 3 for one group: {group, ..., used, reason, measurement, ...}; the used group's point records under
    "_recs", its measurements under "_measurements"."""
    g = Q.BY_NAME[name]
    row = c["row"]["groups"][name]
    res = dict(group=name, method=g.method, beta=g.beta, seed=g.seed, selected=row.get("selected") is True,
               used=False, reason=None, measurement=None, job_id=None, cluster=None, commit=None, content=None,
               marks=[])
    a_bytes, a = read_json_file(c["anvil"]["select"] / f"{name}.json", c["inputs"], "Anvil content")
    # sec. 20-8: every measured content there is is recorded, whether the group reaches the chain or not
    m_bytes, m = read_json_file(c["meas"]["select"] / f"{name}.json", c["inputs"], "measured content")
    res["content"] = content_config(a)
    res["_content"] = a
    res["_measurements"] = Q.measurements_of(c["meas"], name)
    record_ledgers(c, name)
    mine = [r for r in c["log"] if r.get("outcome") == "submitted" and r.get("group") == name]
    row_meas = row.get("measurements")
    listed = row_meas if isinstance(row_meas, list) else []
    compared = res["_measurements"]
    # sec. 20-1: in a closed row, the measurements after the row's list were made after it (after the deadline):
    # not compared, listed as after the deadline; a job of them not in the submit record marks the group
    if c["closed"] and len(compared) > len(listed):
        jobs = {str(r.get("job_id")) for r in mine}
        if any(not isinstance(x, dict) or str(x.get("job_id")) not in jobs for _, _, x in compared[len(listed):]):
            res["marks"].append(NOT_IN_RECORD_MARK)
        compared = compared[:len(listed)]
    if row.get("why") == NOT_IN_RECORD_WHY and NOT_IN_RECORD_MARK not in res["marks"]:
        res["marks"].append(NOT_IN_RECORD_MARK)

    def unused(reason):
        res["reason"] = reason
        return res

    # 1. selected
    if row.get("selected") is not True:
        entry = c["final"]["groups"].get(name)
        why = entry.get("reason") if isinstance(entry, dict) else None
        return unused(f"{NOT_SELECTED}：{why}" if why else NOT_SELECTED)
    # 2. the measurements checked again (in a closed row, those of its list only)
    if not isinstance(row_meas, list) or not all(isinstance(x, dict) for x in row_meas):
        return unused(MISMATCH)
    skips = {}
    for r in mine:
        skips.setdefault(str(r.get("job_id")), r.get("skip"))
    running = {str(x.get("job_id")) for x in row_meas if x.get("state") == "running"}
    seq = Q.measurement_sequence(name, compared, [r.get("job_id") for r in mine],
                                 lambda job: job not in running, (), skips)
    if not same_measurements(seq["measurements"], row_meas):
        return unused(MISMATCH)
    # 3. the measurement to use
    last = row_meas[-1] if row_meas else None
    if not (row.get("ok") is True and last is not None and last.get("state") == "complete"):
        return unused(not_used_reason(row, last, c["closed"]))
    folder = last["dir"]
    led = next((x for _, f, x in res["_measurements"] if f == folder), None)
    if not isinstance(led, dict):
        return unused(f"{CHAIN}使う測りのledgerがない")
    # 4. the deadline
    end = parse_utc(led.get("end_time"))
    if end is None:
        return unused(f"{CHAIN}使う測りの終わりの時刻が読めない")
    if end > Q.DEADLINE:
        return unused(DEADLINE_TEXT)
    # 5. the chain
    why, recs = chain(g, c, a_bytes, a, led, folder, m_bytes, m)
    if why is not None:
        return unused(f"{CHAIN}{why}")
    # sec. 20-6: a point whose LR multiplier cannot be made (no lr_mult in its record, no cooldown_frac in the ledger)
    points = [point_of(recs[j], get(a, "K_run"), led.get("cooldown_frac")) for j in sorted(recs)]
    if any(num(p["lr_mult"]) is None for p in points):
        return unused(f"{CHAIN}{NO_LR}")
    res.update(used=True, measurement=folder, job_id=led.get("job_id"), cluster=led.get("cluster"),
               commit=led.get("commit"), _recs=recs, _led=led, _points=points)
    return res


# ============================================================================= sec. 4: the points

def form_state(rec, form, part):
    """(state, value) of a form in a part (sec. 4): invalid (the record's invalid, or the value's place in
    nonfinite_fields; in a half also the half's invalid, and the whole's invalid), null, or a value."""
    path = VALUE_AT[form]
    nf = set(rec.get("nonfinite_fields") or [])

    def bad(p):
        return f"estimates.{p}." + ".".join(path) in nf
    whole_invalid = rec.get("invalid") is True or rec.get("skipped") is True or bad("whole")
    invalid = whole_invalid if part == "whole" else (
        whole_invalid or get(rec, "estimates", part, "invalid") is True or bad(part))
    if invalid:
        return INVALID, None
    v = get(rec, "estimates", part, *path)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return NULL, None
    return VALUE, float(v)


def point_of(rec, K_run, cf):
    """The normalised point of a record (sec. 4, 7): its values in every part and form, the n and m of the main forms,
    the LR multiplier (the record's, or the driver's lr_mult with the ledger's cooldown_frac for a point without one)
    and what sec. 7 lists."""
    s = rec.get("s")
    lr = num(rec.get("lr_mult"))
    if lr is None and type(s) is int and type(K_run) is int and num(cf) is not None:
        lr = D.lr_mult(s, K_run, num(cf))
    progress = num(rec.get("progress"))
    if progress is None and type(s) is int and type(K_run) is int and K_run > 0:
        progress = s / K_run
    values = {part: {form: form_state(rec, form, part) for form in FORMS} for part in PARTS}
    nm = {part: {form: (num(get(rec, "estimates", part, *NM_AT[form], "n")),
                        num(get(rec, "estimates", part, *NM_AT[form], "m"))) for form in NM_AT} for part in PARTS}
    sec = rec.get("seconds") if isinstance(rec.get("seconds"), dict) else None
    return dict(j=rec.get("j"), s=s, progress=progress, lr_mult=lr, skipped=rec.get("skipped") is True,
                invalid=rec.get("invalid") is True, invalid_reason=rec.get("invalid_reason"),
                null_forms=rec.get("null_forms"), values=values, nm=nm, loss_mean=get(rec, "probe", "loss_mean"),
                measured_at=rec.get("measured_at"), cluster=rec.get("cluster"), gpu_name=rec.get("gpu_name"),
                seconds=sec, recorded={part: {k: get(rec, "estimates", part, k) for k in RECORDED}
                                       for part in PARTS if isinstance(get(rec, "estimates", part), dict)})


def level_input(p, form):
    """Sec. 4: a point as the shared level_mean reads it (every form through muonh.up, as muonh_up is not one of its
    LEVEL_FORMS)."""
    st, v = p["values"]["whole"][form]
    return {"lr_mult": p["lr_mult"], "status": "invalid" if st == INVALID else "ok",
            "estimates": {"muonh": {"up": {"b_muonh_seq": v}}}}


def g0_mean(points, form):
    """Sec. 4: the shared level_mean, called as it is."""
    return P.level_mean([level_input(p, form) for p in points], "up")


# ============================================================================= sec. 5: the aggregations

def included(points, form, agg):
    """[(j, b, point)] of an aggregation: G1 every point with a whole value (no LR rule); the others G0's points (LR
    multiplier >= 0.1 too)."""
    out = []
    for p in points:
        st, v = p["values"]["whole"][form]
        if st != VALUE or (agg != "G1" and not p["lr_mult"] >= ETA_MIN):
            continue
        out.append((p["j"], v, p))
    return out


def plain_value(agg, items, form, batch_seq):
    """(value, reason) of G1 to G4 over items: the mean, the weighted mean with w = 1 / (1 + b / B), sum n / sum m,
    the median."""
    bs = [b for _, b, _ in items]
    if agg == "G1":
        return sum(bs) / len(bs), None
    if agg == "G2":
        if type(batch_seq) not in (int, float) or not batch_seq > 0:
            return None, "出ない（バッチの系列数がない）"
        w = [1 / (1 + b / batch_seq) for b in bs]
        return sum(x * b for x, b in zip(w, bs)) / sum(w), None
    if agg == "G3":
        nm = [p["nm"]["whole"][form] for _, _, p in items]
        if any(n is None or m is None for n, m in nm):
            return None, NO_NM
        total_m = sum(m for _, m in nm)
        if not total_m > 0:
            return None, NONPOS
        return sum(n for n, _ in nm) / total_m, None
    return statistics.median(bs), None


def group_level(points, form, agg, batch_seq):
    """One aggregation of a group (sec. 5): value, the points in, the points left out by reason, and why it is not
    given (fewer than 4 points or a mean <= 0, as the group's value of comparison 2)."""
    if agg == "G0":
        lm = g0_mean(points, form)
        items = included(points, form, "G0")
        if lm["n"] != len(items):
            raise Q.ToolError("level_mean and the points of the main aggregation differ")
        out = dict(n=lm["n"], n_below_eta_min=lm["n_below_eta_min"], n_invalid=lm["n_invalid"], n_null=lm["n_null"])
        value, why = lm["mean"], None
    else:
        items = included(points, form, agg)
        states = [p["values"]["whole"][form][0] for p in points]
        if agg == "G1":
            out = dict(n=len(items), n_below_eta_min=None, n_invalid=states.count(INVALID), n_null=states.count(NULL))
        else:
            lm = g0_mean(points, form)
            out = dict(n=len(items), n_below_eta_min=lm["n_below_eta_min"], n_invalid=lm["n_invalid"],
                       n_null=lm["n_null"])
        value, why = plain_value(agg, items, form, batch_seq) if items else (None, None)
    if len(items) < MIN_POINTS:
        value, why = None, FEW
    elif why is None and not value > 0:
        value, why = None, NONPOS
    elif why is not None:
        value = None
    out.update(value_seq=value, value_tokens=None if value is None else value * SEQ, reason=why,
               js=[j for j, _, _ in items])
    if agg == "G0":
        bs = [b for _, b, _ in items]
        out["max_share"] = max(bs) / sum(bs) if bs and sum(bs) > 0 else None
    return out


def ratio(agg, px, pb, form, bx, bb):
    """Sec. 5: rho_est of one aggregation from the js both groups have in it (fewer than 4: not given); G0 by
    level_mean over those points; G5 the geometric mean of the per-j ratios. {value, reason, common}."""
    which = "G1" if agg == "G1" else "G0"
    ix = {j: (b, p) for j, b, p in included(px, form, which)}
    ib = {j: (b, p) for j, b, p in included(pb, form, which)}
    common = sorted(set(ix) & set(ib))
    if len(common) < MIN_POINTS:
        return dict(value=None, reason=FEW_COMMON, common=common)
    if agg == "G5":
        logs, nonpos, undefined = [], False, False
        for j in common:
            x, b = ix[j][0], ib[j][0]
            if not b > 0:
                undefined = True
                continue
            r = x / b
            if not r > 0:
                nonpos = True
                continue
            logs.append(math.log(r))
        if nonpos:
            return dict(value=None, reason=NONPOS_RATIO, common=common)
        if undefined:
            return dict(value=None, reason=UNDEF_RATIO, common=common)
        return dict(value=math.exp(sum(logs) / len(logs)), reason=None, common=common)
    if agg == "G0":
        num_ = g0_mean([ix[j][1] for j in common], form)["mean"]
        den = g0_mean([ib[j][1] for j in common], form)["mean"]
        why = None
    else:
        num_, why1 = plain_value(agg, [(j, ix[j][0], ix[j][1]) for j in common], form, bx)
        den, why2 = plain_value(agg, [(j, ib[j][0], ib[j][1]) for j in common], form, bb)
        why = why1 or why2
    if why is not None:
        return dict(value=None, reason=why, common=common)
    if not (num_ > 0 and den > 0):
        return dict(value=None, reason=NONPOS, common=common)
    return dict(value=num_ / den, reason=None, common=common)


# ============================================================================= sec. 6: the note of the first half

def half_note(points, form):
    """Sec. 6: the median of first half / whole over the points whose whole and first half both have a value (no LR
    rule; a whole of 0 has no ratio), the note when |median - 1| > 0.10; the second half recorded the same way."""
    out = {}
    for part in ("first_half", "second_half"):
        rs = []
        for p in points:
            (sw, w), (sh, h) = p["values"]["whole"][form], p["values"][part][form]
            if sw == VALUE and sh == VALUE and w != 0:
                rs.append(h / w)
        out[part] = dict(median=statistics.median(rs) if rs else None, n=len(rs))
    med = out["first_half"]["median"]
    out["note"] = NA if med is None else (None if within(med, 1 - HALF_LIMIT, 1 + HALF_LIMIT) else HALF_NOTE)
    return out


# ============================================================================= sec. 8, 9: the judgments

def judge(rho, rho_reason, meas, mixed):
    """Sec. 9 for one rho_est against one measured ratio: no judgment when the measured ratio is not given or out of
    range, when rho_est is not given or when the clusters are mixed; else the direction (revision 14 item 9) and the
    factor rho_est / measured within [1/2, 2]."""
    reasons = []
    v = meas.get("value") if isinstance(meas, dict) else None
    if not isinstance(meas, dict):
        reasons.append("実測がない")
    elif v == NA:
        reasons.append(f"実測が出ない：{meas.get('reason')}")
    elif v == OUT:
        reasons.append(f"実測が範囲の外：{meas.get('reason')}")
    elif num(v) is None or not 0 < num(v) < math.inf:
        reasons.append("実測の値がない")
    if rho is None:
        reasons.append(rho_reason)
    if mixed:
        reasons.append(MIXED)
    if reasons:
        return dict(judged=False, direction=None, magnification=None, factor=None, reasons=reasons)
    inc, iv = meas.get("includes_1"), interval_of(meas.get("interval"))
    if inc is None or iv is None:
        direction = NO_INTERVAL
    elif inc is True:
        direction = UNDETERMINED
    elif near(rho, 1):
        direction = NO_DIRECTION
    elif (iv[0] > 1 and rho > 1) or (iv[1] < 1 and rho < 1):
        direction = AGREE
    else:
        direction = OPPOSITE
    factor = rho / num(v)
    return dict(judged=True, direction=direction, magnification=WITHIN if within(factor, 0.5, 2) else BEYOND,
                factor=factor, reasons=[])


def verdict_key(j):
    return j["judged"], j["direction"], j["magnification"]


def measured_marks(meas):
    """Revision 14 item 11: the bootstrap's failed mark, the undefined draws counted as 1 and the point outside its
    interval."""
    if not isinstance(meas, dict):
        return {}
    return {k: meas[k] for k in ("failed_mark", "undefined_counted_as_1", "mark") if k in meas}


def condition_marks(cond):
    """The 14-8 row's marks and the states and marks of its 1x and 4x points."""
    return dict(marks=cond.get("marks"), points=cond.get("points"))


class Groups:
    """The groups' results with their points (used groups only) and batches in sequences."""

    def __init__(self, results):
        self.r = {x["group"]: x for x in results}
        self.points = {name: x["_points"] for name, x in self.r.items() if x["used"]}
        commits = {self.r[n]["commit"] for n in self.points}
        self.commit_mark = COMMIT_MARK if len(commits) > 1 else None

    def batch_seq(self, name):
        bt = get(self.r[name], "_content", "batch_tokens")
        return bt / SEQ if type(bt) is int else None

    def rho(self, agg, form, num_name, den_name):
        """(value, reason, common js) of rho_est between two groups."""
        miss = [n for n in (num_name, den_name) if n not in self.points]
        if miss:
            return None, "出ない（" + "、".join(f"{n}を使わない：{self.r[n]['reason']}" for n in miss) + "）", None
        got = ratio(agg, self.points[num_name], self.points[den_name], form, self.batch_seq(num_name),
                    self.batch_seq(den_name))
        return got["value"], got["reason"], got["common"]

    def marks(self, *names):
        """The marks of the groups (sec. 20-1), each once."""
        out = []
        for n in names:
            for mark in self.r.get(n, {}).get("marks") or []:
                if mark not in out:
                    out.append(mark)
        return out

    def mixed(self, a, b):
        return a in self.points and b in self.points and self.r[a]["cluster"] != self.r[b]["cluster"]


def comparison2(groups, conds):
    """Sec. 8: seed 1's 12 conditions x the main forms, the estimate in tokens against B-hat."""
    rows = []
    for m in Q.METHODS:
        for b in Q.BETAS:
            name, cond = s1_name(m, b), conds[(m, b)]
            bh, cbs = cond["b_hat"], cond["cbs"]
            for form in main_forms(m):
                reasons = []
                level = None
                if name not in groups.points:
                    reasons.append(f"組を使わない：{groups.r[name]['reason']}")
                else:
                    level = group_level(groups.points[name], form, "G0", groups.batch_seq(name))
                    if level["value_seq"] is None:
                        reasons.append(level["reason"])
                est = None if level is None else level["value_tokens"]
                bv = bh.get("value")
                if bv == NA:
                    reasons.append(f"B̂が出ない：{bh.get('reason')}")
                elif bv == OUT:
                    reasons.append(f"B̂が範囲の外：{bh.get('reason')}")
                b_tokens = num(bh.get("tokens"))
                if not reasons and not (b_tokens is not None and 0 < b_tokens < math.inf):
                    reasons.append("B̂の値がない")
                iv = interval_of(bh.get("interval"))
                unit = bh.get("unit_tokens")
                row = dict(comparison=2, method=m, beta=b, group=name, estimator=form, estimate_tokens=est,
                           b_hat_tokens=bh.get("tokens"), b_hat_value=bv, b_hat_reason=bh.get("reason"),
                           b_hat_interval_tokens=None if iv is None or unit != X1 else [x * X1 for x in iv],
                           ratio=None, verdict=None, reasons=reasons)
                if not reasons:
                    row["ratio"] = est / b_tokens
                    row["verdict"] = ORDER_OK if within(row["ratio"], 0.1, 10) else ORDER_NG
                # recorded: the value over the js shared with the base beta's group
                if b != BASE:
                    row["base_common"] = base_common(groups, form, name, s1_name(m, BASE))
                pair = cbs.get("pair_tokens")
                if isinstance(pair, list) and len(pair) == 2 and num(pair[0]):
                    pb = num(pair[0])
                    row["pair"] = dict(pair_tokens=pair, status=cbs.get("status"),
                                       over_pair=None if est is None else [est / (2 * pb), est / pb],
                                       over_geometric=None if est is None else est / (math.sqrt(2) * pb))
                else:
                    row["pair"] = dict(pair_tokens=None, status=cbs.get("status"), text=NO_PAIR)
                row["marks"] = dict(condition_marks(cond), b_hat=measured_marks(bh),
                                    commit=groups.commit_mark, group=groups.marks(name))
                rows.append(row)
    return rows


def base_common(groups, form, name, base):
    """Sec. 8's record: the G0 value of a non-base beta's group over the js it shares with the base beta's group."""
    if name not in groups.points or base not in groups.points:
        return dict(value_tokens=None, reason="出ない（組を使わない）", common=None)
    ix = {j: p for j, _, p in included(groups.points[name], form, "G0")}
    ib = {j for j, _, _ in included(groups.points[base], form, "G0")}
    common = sorted(set(ix) & ib)
    if len(common) < MIN_POINTS:
        return dict(value_tokens=None, reason=FEW_COMMON, common=common)
    mean = g0_mean([ix[j] for j in common], form)["mean"]
    if not mean > 0:
        return dict(value_tokens=None, reason=NONPOS, common=common)
    return dict(value_tokens=mean * SEQ, reason=None, common=common)


def comparison3(groups, conds, sig):
    """Sec. 9: method x beta (0.975, 0.929) x predictor (the main forms and kappa) x measured (rho_meas, b_c_ratio)."""
    rows = []
    for m in Q.METHODS:
        for b in LEVELS:
            num_name, den_name = s1_name(m, b), s1_name(m, BASE)
            cond = conds[(m, b)]
            base_cond = conds[(m, BASE)]
            mixed = groups.mixed(num_name, den_name)
            for pred in main_forms(m) + (KAPPA,):
                if pred == KAPPA:
                    rhos = {"G0": (kappa_ratio(b), None, None)}
                else:
                    rhos = {agg: groups.rho(agg, pred, num_name, den_name) for agg in AGGS}
                for key in MEASURED:
                    meas = cond.get(key)
                    g0 = rhos["G0"]
                    main = judge(g0[0], g0[1], meas, mixed and pred != KAPPA)
                    marks = []
                    by_agg = None
                    if pred != KAPPA:
                        by_agg = {}
                        for agg in AGGS[1:]:
                            v, why, common = rhos[agg]
                            by_agg[agg] = dict(rho_est=v, reason=why, common=common,
                                               judgment=judge(v, why, meas, mixed))
                        if any(verdict_key(x["judgment"]) != verdict_key(main) for x in by_agg.values()):
                            marks.append(NOT_ROBUST)
                    sigma = None
                    if sig is not None:
                        srow = sig.get((m, b))
                        if srow is None:
                            marks.append(SIGMA_NO_ROW)
                        else:
                            sj = judge(g0[0], g0[1], srow.get(key), mixed and pred != KAPPA)
                            sigma = dict(measured=srow.get(key), judgment=sj)
                            if verdict_key(sj) != verdict_key(main):
                                marks.append(SIGMA_CHANGES)
                    if groups.commit_mark:
                        marks.append(groups.commit_mark)
                    marks += [x for x in groups.marks(num_name, den_name) if x not in marks]
                    rows.append(dict(
                        comparison=3, method=m, beta=b, group=num_name, base_group=den_name, predictor=pred,
                        measured=key, rho_est=g0[0], rho_est_reason=g0[1], common=g0[2],
                        measured_value=get(meas, "value"), measured_reason=get(meas, "reason"),
                        measured_interval=get(meas, "interval"), includes_1=get(meas, "includes_1"),
                        judgment=main, by_aggregation=by_agg, sigma_hat=sigma, marks=marks,
                        marks_14_8=dict(condition=condition_marks(cond), base_condition=condition_marks(base_cond),
                                        measured=measured_marks(meas))))
    return rows


def find(rows, m, b, pred, key):
    return next(r for r in rows if (r["method"], r["beta"], r["predictor"], r["measured"]) == (m, b, pred, key))


def main_judgment(rows):
    """Sec. 10: MuonH x {0.975, 0.929} x muonh_up x rho_meas."""
    two = [find(rows, "muonh", b, "muonh_up", "rho_meas") for b in LEVELS]
    notes = []
    for mark in (NOT_ROBUST, SIGMA_CHANGES, SIGMA_NO_ROW, COMMIT_MARK, NOT_IN_RECORD_MARK):
        if any(mark in r["marks"] for r in two):
            notes.append(mark)
    per = {f"0.{r['beta']}": dict(judged=r["judgment"]["judged"], direction=r["judgment"]["direction"],
                                  magnification=r["judgment"]["magnification"], factor=r["judgment"]["factor"],
                                  reasons=r["judgment"]["reasons"]) for r in two}
    if not all(r["judgment"]["judged"] for r in two):
        text = NA
        counts = None
    elif all(r["judgment"]["direction"] == AGREE for r in two):
        text = MAIN_DIRECTION + ("。" + MAIN_FACTOR if all(r["judgment"]["magnification"] == WITHIN for r in two)
                                 else "")
        counts = None
    else:
        dirs = [r["judgment"]["direction"] for r in two]
        mags = [r["judgment"]["magnification"] for r in two]
        counts = dict(direction={d: dirs.count(d) for d in (AGREE, OPPOSITE, UNDETERMINED, NO_INTERVAL, NO_DIRECTION)
                                 if d in dirs},
                      magnification={x: mags.count(x) for x in (WITHIN, BEYOND) if x in mags})
        text = ("向き：" + "、".join(f"β0.{r['beta']} {r['judgment']['direction']}" for r in two)
                + "（" + "、".join(f"{k} {v}" for k, v in counts["direction"].items()) + "）。倍率："
                + "、".join(f"β0.{r['beta']} {r['judgment']['magnification']}" for r in two)
                + "（" + "、".join(f"{k} {v}" for k, v in counts["magnification"].items()) + "）")
    return dict(text=text, notes=notes, rows=per, counts=counts)


def s1_comparison(rows, groups):
    """Sec. 11: B_MuonH against S1 at the two levels, written only when every condition holds."""
    levels, why = [], []
    for b in LEVELS:
        up, s1 = find(rows, "muonh", b, "muonh_up", "rho_meas"), find(rows, "muonh", b, "s1_d0", "rho_meas")
        rm = num(up["measured_value"]) if up["measured_value"] not in (NA, OUT) else None
        if up["measured_value"] in (NA, OUT) or rm is None:
            why.append(f"β0.{b}：ρ_measが{up['measured_value'] if up['measured_value'] in (NA, OUT) else 'ない'}")
            continue
        if up["rho_est"] is None or s1["rho_est"] is None:
            why.append(f"β0.{b}：ρ_estが出ない")
            continue
        if groups.mixed(s1_name("muonh", b), s1_name("muonh", BASE)):
            why.append(f"β0.{b}：{MIXED}")
            continue
        lu, ls = abs(math.log2(up["rho_est"] / rm)), abs(math.log2(s1["rho_est"] / rm))
        g = math.sqrt(up["rho_est"] * s1["rho_est"])
        iv = interval_of(up["measured_interval"])
        levels.append(dict(beta=b, abs_log2={"muonh_up": lu, "s1_d0": ls},
                           smaller="muonh_up" if lu < ls else "s1_d0" if ls < lu else None,
                           geometric_mean=g, interval_has_geometric_mean=None if iv is None else iv[0] <= g <= iv[1],
                           direction={"muonh_up": up["judgment"]["direction"], "s1_d0": s1["judgment"]["direction"]}))
    if why:
        return dict(written=False, text=None, reason=why, levels=None)
    smaller = {x["smaller"] for x in levels}
    best = smaller.pop() if len(smaller) == 1 else None
    ok = (best is not None and all(x["direction"][best] == AGREE for x in levels)
          and all(x["interval_has_geometric_mean"] is False for x in levels))
    return dict(written=True, text=BETTER[best] if ok else None, reason=None, levels=levels)


def seeds(groups):
    """Sec. 12: MuonH's base beta, seeds 1-3, G0 of muonh_up and s1_d0 and the range of the values given."""
    out = {}
    for form in main_forms("muonh"):
        per = {}
        for s in (1, 2, 3):
            name = f"q2_muonh_{BASE}_s{s}"
            if name not in groups.points:
                per[name] = dict(value_tokens=None, reason=f"組を使わない：{groups.r[name]['reason']}")
                continue
            lv = group_level(groups.points[name], form, "G0", groups.batch_seq(name))
            per[name] = dict(value_tokens=lv["value_tokens"], reason=lv["reason"])
        vals = [x["value_tokens"] for x in per.values() if x["value_tokens"] is not None]
        out[form] = dict(seeds=per, range_tokens=[min(vals), max(vals)] if vals else None)
    return out


# ============================================================================= sec. 7: comparison 1 (the points table)

def late_mark(folder, led, row_by_dir, closed):
    """Sec. 7 (revision 14 item 5): a measurement whose values are neither computed nor listed: running in a closed
    row, or ended after the deadline; one whose end time is not known to be before the deadline is treated the same
    way (an ended-running measurement of a settled row ended before that row, which is before the deadline)."""
    rm = row_by_dir.get(folder)
    if closed and (rm is None or rm.get("state") == "running"):
        return LATE
    end = parse_utc(led.get("end_time")) if isinstance(led, dict) else None
    if end is not None:
        return LATE if end > Q.DEADLINE else None
    if rm is not None and not closed and rm.get("state") == "ended-running":
        return None
    return UNKNOWN_END


def ledger_summary(led):
    if not isinstance(led, dict):
        return None
    return dict(status=led.get("status"), cluster=led.get("cluster"), gpu_name=led.get("gpu_name"),
                commit=led.get("commit"), driver_sha256=led.get("driver_sha256"),
                block_sha256=get(led, "block", "sha256"), end_time=led.get("end_time"), skip_j=led.get("skip_j"),
                stop_code=get(led, "stop", "code"), stop_j=get(led, "stop", "j"), tree_clean=led.get("tree_clean"))


def point_entry(p):
    """A point of the points table: what sec. 7 lists (values per part and form in sequences and tokens)."""
    vals = {part: {form: dict(state=st, seq=v, tokens=None if v is None else v * SEQ)
                   for form, (st, v) in p["values"][part].items()} for part in PARTS}
    return dict(j=p["j"], s=p["s"], progress=p["progress"], lr_mult=p["lr_mult"], skipped=p["skipped"],
                invalid=p["invalid"], invalid_reason=p["invalid_reason"], null_forms=p["null_forms"], values=vals,
                loss_mean=p["loss_mean"], measured_at=p["measured_at"], cluster=p["cluster"], gpu_name=p["gpu_name"],
                seconds=p["seconds"], recorded=p["recorded"])


def listed_points(c, folder_path, recs, K_run, cf):
    out = []
    for j, rec in (recs if recs is not None else read_points(c, folder_path)).items():
        if rec is None:
            out.append(dict(j=j, unreadable=True))
        else:
            out.append(point_entry(point_of(rec, K_run, cf)))
    return out


def measurement_entries(c, results, commit_mark):
    """Sec. 7: every measurement of the 14 groups (with the mark of the commits, sec. 3, when there is one) and of the
    check groups."""
    out = []
    for x in results:
        name = x["group"]
        row = c["row"]["groups"][name]
        row_by_dir = {m.get("dir"): m for m in row.get("measurements") or [] if isinstance(m, dict)}
        for n, folder, led in x["_measurements"]:
            used = x["used"] and folder == x["measurement"]
            mark = late_mark(folder, led, row_by_dir, c["closed"])
            e = dict(group=name, folder=folder, n=n, job_id=get(led, "job_id") or get(row_by_dir.get(folder), "job_id"),
                     role=USED if used else UNUSED,
                     reason=None if used else x["reason"] if not x["used"] else mark or BEFORE_USED, marks=[],
                     content=x["content"])
            if mark is not None:
                e.update(marks=[mark], late=True)
                out.append(e)
                continue
            if commit_mark:
                e["marks"].append(commit_mark)
            e["marks"] += x["marks"]
            e.update(late=False, ledger=ledger_summary(led),
                     points=listed_points(c, c["meas"]["points"] / folder, x.get("_recs") if used else None,
                                          get(x, "_content", "K_run"), get(led, "cooldown_frac")))
            out.append(e)
    for m in Q.METHODS:
        name = f"q2chk_{m}"
        _, content = read_json_file(c["meas"]["select"] / f"{name}.json", c["inputs"], "check content")
        record_ledgers(c, name)
        for n, folder, led in Q.measurements_of(c["meas"], name):
            out.append(dict(group=name, folder=folder, n=n, job_id=get(led, "job_id"), role=CHECK, reason=None,
                            marks=[CHECK_MARK], content=content_config(content), late=False,
                            ledger=ledger_summary(led),
                            points=listed_points(c, c["meas"]["points"] / folder, None, get(content, "K_run"),
                                                 get(led, "cooldown_frac"))))
    return out


# ============================================================================= sec. 13: the outputs

def clean(x):
    """For JSON: +inf as "+inf"; a NaN or -inf is a failure (allow_nan=False, revision 13 (9))."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        if x == math.inf:
            return "+inf"
        raise Q.ToolError("a value is NaN or -inf")
    return x


def dumps(obj):
    return (json.dumps(clean(obj), indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()


def cell(x):
    if x is None:
        return ""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float):
        if x == math.inf:
            return "+inf"
        if not math.isfinite(x):
            raise Q.ToolError("a value is NaN or -inf")
        return repr(x)
    if isinstance(x, (list, tuple)):
        return "; ".join(cell(v) for v in x)
    if isinstance(x, dict):
        return json.dumps(clean(x), ensure_ascii=False, allow_nan=False)
    return str(x)


def csv_bytes(cols, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([cell(r.get(k)) for k in cols])
    return buf.getvalue().encode()


POINT_COLS = ("group", "folder", "n", "job_id", "role", "reason", "marks", "j", "s", "progress", "lr_mult", "skipped",
              "invalid", "part", "form", "state", "b_seq", "b_tokens", "loss_mean", "measured_at", "cluster",
              "gpu_name")
LEVEL_COLS = ("group", "used", "reason_not_used", "form", "aggregation", "value_seq", "value_tokens", "n",
              "n_below_eta_min", "n_invalid", "n_null", "reason", "max_share", "first_half_median",
              "first_half_n", "half_note", "second_half_median", "second_half_n")
COMP_COLS = ("comparison", "method", "beta", "group", "base_group", "estimator", "measured", "aggregation", "value",
             "reason", "reference", "reference_interval", "includes_1", "factor", "verdict", "direction",
             "magnification", "reasons", "robust", "sigma_hat_direction", "sigma_hat_magnification",
             "sigma_hat_reasons", "marks", "marks_14_8")


def point_rows(measurements):
    rows = []
    for e in measurements:
        head = dict(group=e["group"], folder=e["folder"], n=e["n"], job_id=e["job_id"], role=e["role"],
                    reason=e["reason"], marks=e["marks"])
        if e["late"]:
            rows.append(head)
            continue
        for p in e["points"]:
            if p.get("unreadable"):
                rows.append(dict(head, j=p["j"], state="読めない"))
                continue
            for part in PARTS:
                for form in FORMS:
                    v = p["values"][part][form]
                    rows.append(dict(head, j=p["j"], s=p["s"], progress=p["progress"], lr_mult=p["lr_mult"],
                                     skipped=p["skipped"], invalid=p["invalid"], part=part, form=form,
                                     state=v["state"], b_seq=v["seq"], b_tokens=v["tokens"], loss_mean=p["loss_mean"],
                                     measured_at=p["measured_at"], cluster=p["cluster"], gpu_name=p["gpu_name"]))
    return rows


def level_rows(results, groups):
    rows = []
    for x in results:
        name = x["group"]
        for form in main_forms(x["method"]):
            if name not in groups.points:
                rows.append(dict(group=name, used=False, reason_not_used=x["reason"], form=form))
                continue
            pts = groups.points[name]
            hn = half_note(pts, form)
            for agg in GROUP_AGGS:
                lv = group_level(pts, form, agg, groups.batch_seq(name))
                r = dict(group=name, used=True, form=form, aggregation=agg, **{
                    k: lv.get(k) for k in ("value_seq", "value_tokens", "n", "n_below_eta_min", "n_invalid",
                                           "n_null", "reason", "max_share")})
                if agg == "G0":
                    r.update(first_half_median=hn["first_half"]["median"], first_half_n=hn["first_half"]["n"],
                             half_note=hn["note"], second_half_median=hn["second_half"]["median"],
                             second_half_n=hn["second_half"]["n"])
                rows.append(r)
    return rows


def comparison_rows(c2, c3):
    rows = []
    for r in c2:
        rows.append(dict(comparison=2, method=r["method"], beta=r["beta"], group=r["group"], estimator=r["estimator"],
                         measured="b_hat", aggregation="G0", value=r["estimate_tokens"], reference=r["b_hat_tokens"]
                         if r["b_hat_value"] not in (NA, OUT) else r["b_hat_value"],
                         reference_interval=r["b_hat_interval_tokens"], factor=r["ratio"], verdict=r["verdict"],
                         reasons=r["reasons"], marks=([r["marks"]["commit"]] if r["marks"]["commit"] else [])
                         + r["marks"]["group"],
                         marks_14_8=dict(condition=r["marks"]["marks"], points=r["marks"]["points"],
                                         b_hat=r["marks"]["b_hat"])))
    for r in c3:
        j, s = r["judgment"], r["sigma_hat"]
        rows.append(dict(comparison=3, method=r["method"], beta=r["beta"], group=r["group"],
                         base_group=r["base_group"], estimator=r["predictor"], measured=r["measured"],
                         aggregation="G0" if r["predictor"] != KAPPA else KAPPA, value=r["rho_est"],
                         reason=r["rho_est_reason"], reference=r["measured_value"],
                         reference_interval=r["measured_interval"], includes_1=r["includes_1"], factor=j["factor"],
                         direction=j["direction"], magnification=j["magnification"], reasons=j["reasons"],
                         robust=None if r["by_aggregation"] is None else NOT_ROBUST not in r["marks"],
                         sigma_hat_direction=None if s is None else s["judgment"]["direction"],
                         sigma_hat_magnification=None if s is None else s["judgment"]["magnification"],
                         sigma_hat_reasons=None if s is None else s["judgment"]["reasons"], marks=r["marks"],
                         marks_14_8=r["marks_14_8"]))
        for agg, x in (r["by_aggregation"] or {}).items():
            jj = x["judgment"]
            rows.append(dict(comparison=3, method=r["method"], beta=r["beta"], group=r["group"],
                             base_group=r["base_group"], estimator=r["predictor"], measured=r["measured"],
                             aggregation=agg, value=x["rho_est"], reason=x["reason"], reference=r["measured_value"],
                             reference_interval=r["measured_interval"], includes_1=r["includes_1"],
                             factor=jj["factor"], direction=jj["direction"], magnification=jj["magnification"],
                             reasons=jj["reasons"]))
    return rows


def fmt(v):
    return format(v, ".4g") if isinstance(v, float) else str(v)


def summary_lines(c, results, c3, mj, sigma_none):
    files = c["files"]
    lines = [f"aggregate: input {Q2_INPUT} {sha_bytes(files[Q2_INPUT][1])}",
             f"aggregate: input {RESULT} {sha_bytes(files[RESULT][1])}",
             f"aggregate: input Anvil {Q.FINAL_NAME} {c['final_sha']}",
             f"aggregate: input {Q.SUBMIT_LOG} {c['log_sha']}",
             f"aggregate: the submit record is {c['row']['outcome']}; the sigma-hat table "
             f"{'none' if sigma_none else 'present'}"]
    for x in results:
        if not x["used"]:
            lines.append(f"aggregate: not used: {x['group']}: {x['reason']}")
    for r in c3:
        if r["measured"] != "rho_meas":
            continue
        j = r["judgment"]
        verdict = f"{j['direction']}、{j['magnification']}" if j["judged"] else "判定なし"
        lines.append(f"aggregate: comparison 3: {r['method']} β0.{r['beta']} {r['predictor']} ρ_est "
                     f"{fmt(r['rho_est']) if r['rho_est'] is not None else NA} ρ_meas {fmt(r['measured_value'])} "
                     f"{verdict} marks {'yes' if r['marks'] else 'no'}")
    lines.append(f"aggregate: main judgment: {mj['text']}" + (f"（{'、'.join(mj['notes'])}）" if mj["notes"] else ""))
    return lines


def _write_bytes(f, data):
    f.write(data)


def write_outputs(out, data):
    """Sec. 13 with 20-8: the six files, each created exclusively; if one cannot be written, the files this run wrote
    (and the out-dir if this run made it) are removed and Q.ToolError is raised (exit 1)."""
    made = not out.exists()
    written = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        for name in OUT_FILES:
            with open(out / name, "xb") as f:
                written.append(out / name)
                _write_bytes(f, data[name])
    except Exception as e:  # noqa: BLE001 - whatever stops the writing, no part of the outputs is left
        for path in written:
            path.unlink(missing_ok=True)
        if made:
            try:
                out.rmdir()
            except OSError:
                pass
        raise Q.ToolError(f"writing the outputs failed ({type(e).__name__}); the files written are removed")


def aggregate(project, measured, t12s33, out_dir, now, queue, substituted=True, repo=REPO):
    """Sec. 2 to 14: the lines of the screen (the gate raises Q.Refused, a failure after it Q.ToolError)."""
    c = gate(project, measured, t12s33, out_dir, now, queue, substituted, repo)
    # after the gate: the points, ledgers and logs of the 14 groups may be read
    shown = git(repo, "show", f"HEAD:{DRIVER}", text=False)
    if shown.returncode != 0:
        raise Q.ToolError("the driver is not at HEAD")
    c["driver_sha"] = sha_bytes(shown.stdout)
    c["inputs"].add("HEAD's driver", f"HEAD:{DRIVER}", shown.stdout)
    check_returned(c)
    results = [group_result(name, c) for name in Q.ORDER]
    groups = Groups(results)
    measurements = measurement_entries(c, results, groups.commit_mark)
    c2 = comparison2(groups, c["conds"])
    c3 = comparison3(groups, c["conds"], c["sig"])
    mj = main_judgment(c3)
    s1 = s1_comparison(c3, groups)
    sd = seeds(groups)
    lv = level_rows(results, groups)
    marks = [groups.commit_mark] if groups.commit_mark else []
    group_out = [{k: v for k, v in x.items() if not k.startswith("_")} for x in results]
    row = c["row"]
    doc = dict(tool=TOOL, spec=SPEC, head=c["head"], inputs=c["inputs"].list,
               submit_record=dict(outcome=row["outcome"], at=row.get("at"), cluster=row.get("cluster"),
                                  commit=row.get("commit"), gpu_hours=row.get("gpu_hours")),
               sigma_hat_tables="none" if c["sig"] is None else "present",
               groups=group_out, clusters={x["group"]: x["cluster"] for x in results},
               commits={x["group"]: x["commit"] for x in results}, marks=marks, measurements=measurements,
               levels=lv, comparison2=c2, comparison3=c3, main_judgment=mj, s1_comparison=s1, seeds=sd)
    data = {OUT_FILES[0]: dumps(doc), OUT_FILES[1]: csv_bytes(POINT_COLS, point_rows(measurements)),
            OUT_FILES[2]: csv_bytes(LEVEL_COLS, lv), OUT_FILES[3]: csv_bytes(COMP_COLS, comparison_rows(c2, c3))}
    lines = summary_lines(c, results, c3, mj, c["sig"] is None)
    data[OUT_FILES[4]] = ("\n".join(lines) + "\n").encode()
    manifest = dict(tool=TOOL, spec=SPEC, head=c["head"], inputs=c["inputs"].list,
                    outputs={n: sha_bytes(data[n]) for n in OUT_FILES[:5]})
    data[OUT_FILES[5]] = dumps(manifest)
    write_outputs(Path(out_dir), data)
    return lines + [f"aggregate: wrote {name} {sha_bytes(data[name])}" for name in OUT_FILES]


# ============================================================================= sec. 15: upload

def upload_gate(project, from_dir, now, queue, wandb_dir, substituted):
    """Sec. 15: PROJECT, the clock and squeue as sec. 2-2, WANDB_DIR a folder, outputs 1-5 the manifest's."""
    if not project:
        raise Q.Refused("PROJECT is not set")
    gate_clock(project, None, now, queue, substituted)
    if not wandb_dir or not Path(wandb_dir).is_dir():
        raise Q.Refused("WANDB_DIR is not a folder")
    folder = Path(from_dir)
    try:
        manifest = json.loads((folder / OUT_FILES[5]).read_text())
        data = {n: (folder / n).read_bytes() for n in OUT_FILES[:5]}
    except (OSError, ValueError):
        raise Q.Refused("the outputs or the manifest cannot be read")
    outs = manifest.get("outputs") if isinstance(manifest, dict) else None
    if not isinstance(outs, dict) or any(outs.get(n) != sha_bytes(data[n]) for n in OUT_FILES[:5]):
        raise Q.Refused("an output's hash is not the manifest's")
    try:
        doc = json.loads(data[OUT_FILES[0]].decode())
    except (UnicodeDecodeError, ValueError):
        raise Q.Refused("the outputs or the manifest cannot be read")
    return doc, sha_bytes(data[OUT_FILES[0]])[:8], data


def flat_point(p):
    """One W&B step of a point: s, progress, the LR multiplier, B per part and form (nulls not sent), the marks and
    the seconds."""
    out = {k: p[k] for k in ("s", "progress", "lr_mult") if num(p.get(k)) is not None}
    out["invalid"] = int(bool(p.get("invalid")))
    out["skipped"] = int(bool(p.get("skipped")))
    for part, forms in (p.get("values") or {}).items():
        for form, v in forms.items():
            for unit in ("seq", "tokens"):
                if num(v.get(unit)) is not None:
                    out[f"{part}/{form}/b_{unit}"] = v[unit]
    for k, v in (p.get("seconds") or {}).items():
        if num(v) is not None:
            out[f"seconds/{k}"] = v
    return out


def sent_ids(path):
    """Sec. 20-4: the ids of the runs a previous upload of the same outputs sent ({"id": ...} per line)."""
    if not path.exists():
        return set()
    try:
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        raise Q.Refused("the record of the runs sent cannot be read")
    if not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows):
        raise Q.Refused("the record of the runs sent cannot be read")
    return {r["id"] for r in rows}


def upload(project, from_dir, now, queue, wandb_dir, substituted=True):
    """Sec. 15 with 20-4: the lines of the screen. wandb is imported here only."""
    doc, short, data = upload_gate(project, from_dir, now, queue, wandb_dir, substituted)
    record = Path(wandb_dir) / f"q2_upload_{short}.jsonl"
    sent = sent_ids(record)
    import wandb
    lines = []

    def done(name, run_id):
        with open(record, "a") as f:
            f.write(json.dumps(dict(id=run_id, name=name)) + "\n")
        lines.append(f"upload: {name} sent")

    def start(name, run_id, config, job_type):
        try:
            return wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, id=run_id, resume="never",
                              config=config, job_type=job_type, dir=wandb_dir)
        except Exception as e:  # noqa: BLE001 - a run with the same id (resume="never") or another failure
            raise Q.ToolError(f"{name}: wandb.init failed ({type(e).__name__}); nothing more sent")

    for e in doc["measurements"]:
        run_id = f"{e['folder']}-{short}"
        if run_id in sent:
            lines.append(f"upload: {e['folder']} already sent")
            continue
        config = dict(content=e.get("content"), group=e["group"], folder=e["folder"], n=e["n"], job_id=e["job_id"],
                      role=e["role"], reason=e["reason"], marks=e["marks"], late=e["late"], aggregate_sha256_8=short)
        if not e["late"]:
            led = e.get("ledger") or {}
            config["measurement"] = {k: led.get(k) for k in ("cluster", "gpu_name", "commit", "driver_sha256",
                                                             "block_sha256")}
        run = start(e["folder"], run_id, config, "q2-measurement")
        if not e["late"]:
            for p in sorted((p for p in e["points"] if not p.get("unreadable")), key=lambda p: p["j"]):
                run.log(flat_point(p), step=p["j"])
        run.finish()
        done(e["folder"], run_id)
    name = f"q2-aggregate-{short}"
    if name in sent:
        lines.append(f"upload: {name} already sent")
        return lines
    run = start(name, name, dict(aggregate_sha256_8=short, head=doc.get("head")), "q2-aggregate")
    mj = doc["main_judgment"]
    run.summary["main_judgment"] = mj["text"]
    run.summary["main_judgment_notes"] = "、".join(mj["notes"])
    rows = list(csv.DictReader(io.StringIO(data[OUT_FILES[3]].decode())))
    for which in ("2", "3"):
        part = [r for r in rows if r["comparison"] == which]
        run.log({f"comparison{which}": wandb.Table(columns=list(COMP_COLS), data=[[r[k] for k in COMP_COLS]
                                                                                   for r in part])})
    art = wandb.Artifact(name, type=ARTIFACT_TYPE)
    for n in OUT_FILES:
        art.add_file(str(Path(from_dir) / n), name=n)
    run.log_artifact(art)
    run.finish()
    done(name, name)
    return lines


# ============================================================================= main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ag = sub.add_parser("aggregate")
    ag.add_argument("--measured", required=True)
    ag.add_argument("--t12s33", required=True)
    ag.add_argument("--out-dir", required=True)
    up = sub.add_parser("upload")
    up.add_argument("--from", dest="from_dir", required=True)
    args = ap.parse_args(argv)
    now = utc_now()  # the one reading of the clock
    queue = FIT.squeue_text()  # the one reading of squeue (14-8's)
    project = os.environ.get("PROJECT")
    try:
        if args.cmd == "aggregate":
            lines = aggregate(project, args.measured, args.t12s33, args.out_dir, now, queue, substituted=False,
                              repo=REPO)
        else:
            lines = upload(project, args.from_dir, now, queue, os.environ.get("WANDB_DIR"), substituted=False)
    except Q.Refused as e:
        print(f"{args.cmd}: refused: {e}", file=sys.stderr)
        return 2
    except Q.ToolError as e:
        print(f"{args.cmd}: failed: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - the text of other errors may hold a path or a value
        print(f"{args.cmd}: error: {type(e).__name__}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
